"""Research MAPDL exporter: linear materials, unilateral joints and ligaments.

No work is performed on import. This module neither constructs patient anatomy
nor validates an 18-solid ligament model. It accepts explicit simplified-model
arrays/priors, exports independent load cases, and exposes a separate launcher.

Units: N, mm, MPa. All supplied node indices are physical, global, zero-based.
Required model: points, cells(tet4), materials(per tet), fixed, load_faces,
load_material. Optional: links, ties, contacts, remote_attachments, bodies.
Every contact/remote face set includes its underlying material ID so pressure
node copies can be mapped without coupling pressures across material boundaries.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import time

import numpy as np

VERSION = "rom106-unilateral-linear-materials-v1"
REFERENCES = {
    "LINK180": "https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_elem/Hlp_E_LINK180.html",
    "SECCONTROL": "https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cmd/Hlp_C_SECCONTROL.html",
    "SOLID285": "https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_elem/Hlp_E_SOLID285.html",
    "contact": "https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/ans_ctec/Hlp_ctec_realkey.html",
    "surface_constraint": "https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/ans_ctec/Hlp_ctec_surfcon.html",
    "rigid_beam": "https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_elem/Hlp_E_MPC184link.html",
}
DEFAULT_CONTROLS = {
    "large_deflection": False, "initial_substeps": 10, "maximum_substeps": 200,
    "minimum_substeps": 1, "maximum_equilibrium_iterations": 50,
    "force_convergence_relative": 0.001, "line_search": True,
    "force_reference_n":None,"moment_reference_nmm":None,
    "moment_convergence_relative":None,"characteristic_length_mm":None,
    "out_of_core": False, "cores": 4, "memory_mb": 6500,
    "timeout_seconds": 3600,
}
FACE_PATTERN = np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _default(value):
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    if isinstance(value,Path): return str(value)
    raise TypeError(type(value).__name__)


def _json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,default=_default),encoding="utf-8")
    temp.replace(path)


def _sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""): digest.update(chunk)
    return digest.hexdigest()


def _array(value,columns,dtype=float):
    result=np.asarray(value,dtype=dtype)
    _require(result.ndim==2 and result.shape[1]==columns and len(result)>0,"Expected nonempty Nx%d array"%columns)
    _require(np.isfinite(result).all(),"Nonfinite model array")
    return result


def _ids(value,count):
    ids=np.asarray(value,dtype=int).ravel()
    _require(len(ids)>0 and ids.min()>=0 and ids.max()<count,"Node IDs outside physical mesh")
    return ids


def _materials(protocol):
    result={}
    for key,value in protocol["materials"].items():
        mid=int(key)
        _require(mid>0 and mid not in result,"Invalid/duplicate material ID")
        if isinstance(value,dict):
            _require(value.get("law","linear_elastic") in ("linear_elastic","isotropic linear elastic"),"Only linear elastic material laws are allowed")
            young,poisson=float(value["young_mpa"]),float(value["poisson"])
            mixed=bool(value.get("mixed_u_p",poisson>=.45))
        else:
            young,poisson=float(value[0]),float(value[1])
            mixed=bool(value[2]) if len(value)>2 else poisson>=.45
        _require(np.isfinite([young,poisson]).all() and young>0 and -1<poisson<.5,"Invalid E/nu")
        _require(mixed or poisson<=.499,"Nearly incompressible material requires mixed u-P")
        result[mid]={"young_mpa":young,"poisson":poisson,"mixed_u_p":mixed,"law":"isotropic linear elastic"}
    return result


def _oriented_faces(points,cells,materials,faces,material):
    """Recover winding from the actual positive-volume host tetrahedron."""
    faces=_array(faces,3,int);_ids(faces,len(points))
    keys=[tuple(sorted(int(n) for n in face)) for face in faces]
    _require(len(set(keys))==len(keys),"Duplicate surface triangle")
    wanted=set(keys);owners={key:[] for key in keys}
    nodes=np.unique(faces)
    candidates=np.flatnonzero((materials==material)&(np.isin(cells,nodes).sum(axis=1)>=3))
    for cell_index in candidates:
        for face in cells[cell_index][FACE_PATTERN]:
            key=tuple(sorted(int(n) for n in face))
            if key in wanted:owners[key].append(face)
    _require(all(len(owners[key])==1 for key in keys),"Each surface triangle must be one boundary face of its specified material")
    oriented=np.asarray([owners[key][0] for key in keys],dtype=int)
    xyz=points[oriented]
    areas=np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),axis=1)/2
    _require(np.all(areas>1e-12),"Degenerate boundary triangle")
    return oriented


def _surface_faces(points,cells,materials,faces,material,rigid_members):
    if material is not None:
        return _oriented_faces(points,cells,materials,faces,int(material))
    faces=_array(faces,3,int);_ids(faces,len(points))
    _require(len({tuple(sorted(int(n) for n in f)) for f in faces})==len(faces),"Duplicate rigid boundary triangle")
    owners=[name for name,members in rigid_members.items() if set(np.unique(faces)).issubset(members)]
    _require(len(owners)==1,"A no-tet surface must belong to one explicitly declared rigid body")
    tri=points[faces]
    _require(np.all(np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)>1e-12),"Degenerate rigid boundary triangle")
    # No underlying tetrahedron exists to infer the outward normal. The caller
    # must supply actual outward-oriented bone boundary faces, not a point band.
    return faces


def area_wrench(points,faces,force,moment):
    """Tributary-area surface loading with exactly the requested resultants."""
    points=np.asarray(points);faces=np.asarray(faces,dtype=int)
    tri=points[faces];areas=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    _require(areas.sum()>0,"Empty load surface")
    ids=np.unique(faces);weights=np.zeros(len(points))
    for column in range(3):np.add.at(weights,faces[:,column],areas/3)
    weights=weights[ids];weights/=weights.sum()
    center=np.einsum("i,ij->j",weights,points[ids]);r=points[ids]-center
    inertia=np.eye(3)*np.einsum("i,ij,ij",weights,r,r)-np.einsum("i,ij,ik->jk",weights,r,r)
    _require(np.linalg.matrix_rank(inertia)==3,"Load surface cannot transmit all moment components")
    force=np.asarray(force,dtype=float);moment=np.asarray(moment,dtype=float)
    spin=np.linalg.solve(inertia,moment)
    forces=weights[:,None]*(force+np.cross(spin,r))
    _require(np.max(np.abs(forces.sum(axis=0)-force))<1e-7,"Force resultant mismatch")
    _require(np.max(np.abs(np.cross(r,forces).sum(axis=0)-moment))<1e-6,"Moment resultant mismatch")
    return ids,forces,center,float(areas.sum())


def _split_pressures(points,cells,materials,mixed_ids):
    mapped=cells.copy();used=np.zeros(len(points),dtype=bool);copies=[];ties=[];maps={}
    for mid in sorted(mixed_ids):
        mask=materials==mid;ids=np.unique(cells[mask]);mapping=np.arange(len(points))
        common=ids[used[ids]]
        if len(common):
            new=np.arange(len(points)+len(copies),len(points)+len(copies)+len(common))
            mapping[common]=new;copies.extend(points[common]);ties.extend(zip(new,common))
        mapped[mask]=mapping[cells[mask]];maps[mid]=mapping;used[ids]=True
    return np.vstack([points,np.asarray(copies).reshape(-1,3)]),mapped,ties,maps


def _ce(stream,slave,masters,weights):
    for dof in ("UX","UY","UZ"):
        terms=[(int(slave),dof,1.)]+[(int(n),dof,-float(w)) for n,w in zip(masters,weights) if abs(w)>1e-15]
        for start in range(0,len(terms),3):
            prefix="CE,NEXT,0" if start==0 else "CE,HIGH,0"
            stream.write(prefix+","+",".join("%d,%s,%.15g"%(n+1,d,v) for n,d,v in terms[start:start+3])+"\n")


def rigid_ce_terms(pilot,node,offset):
    """Three small-rotation equations, dependent translation first.

    u(node) = u(pilot) + theta(pilot) cross (x(node)-x(pilot)).
    Keeping the member translation first retains the six pilot coordinates.
    This is the UXYZ rigid-region relation documented for CERIG; unlike
    MPC184 it must never be used with NLGEOM,ON.
    """
    x,y,z=np.asarray(offset,dtype=float)
    return [
        [(node,"UX",1.),(pilot,"UX",-1.),(pilot,"ROTY",-z),(pilot,"ROTZ",y)],
        [(node,"UY",1.),(pilot,"UY",-1.),(pilot,"ROTX",z),(pilot,"ROTZ",-x)],
        [(node,"UZ",1.),(pilot,"UZ",-1.),(pilot,"ROTX",-y),(pilot,"ROTY",x)],
    ]


def _rigid_ce(stream,pilot,node,offset):
    for row in rigid_ce_terms(pilot,node,offset):
        terms=[term for term in row if abs(term[2])>1e-15]
        for start in range(0,len(terms),3):
            prefix="CE,NEXT,0" if start==0 else "CE,HIGH,0"
            stream.write(prefix+","+",".join("%d,%s,%.15g"%(n+1,d,v) for n,d,v in terms[start:start+3])+"\n")


def _validate_ties(points,ties):
    result=[];slaves=set()
    for entry in ties:
        _require(entry.get("kind","bonded")=="bonded","Fixed no-separation equations are not a joint law in this solver")
        slave=int(entry["slave"]);masters=_ids(entry["masters"],len(points));weights=np.asarray(entry["weights"],float)
        _ids([slave],len(points))
        _require(slave not in slaves and slave not in masters,"Duplicate/self-dependent anchor tie")
        _require(weights.shape==masters.shape and np.isfinite(weights).all() and weights.min()>=-1e-10 and abs(weights.sum()-1)<1e-10,"Invalid anchor interpolation")
        error=float(np.linalg.norm(weights@points[masters]-points[slave]))
        _require(error<=1e-6,"Anchor tie must reconstruct the same physical point; project geometry before exporting")
        slaves.add(slave);result.append(dict(entry,slave=slave,masters=masters,weights=weights,reconstruction_error_mm=error))
    # Dependent chains can be valid; a directed cycle cannot.
    dependencies={r["slave"]:set(int(n) for n in r["masters"] if n in slaves) for r in result}
    ready=[n for n,d in dependencies.items() if not d];removed=set()
    while ready:
        node=ready.pop();removed.add(node)
        for dependent,hosts in dependencies.items():
            if node in hosts:
                hosts.remove(node)
                if not hosts and dependent not in removed:ready.append(dependent)
    _require(len(removed)==len(dependencies),"Cyclic anchor constraints")
    return result


def convergence_commands(controls):
    """Explicit references carry model force/moment units: N and N mm.

    No scale is inferred from the computed ROM. A caller may record a fixed
    geometric characteristic length used to select the optional references.
    Unspecified references preserve the previous program-calculated behavior.
    """
    force_ref=controls.get("force_reference_n")
    moment_ref=controls.get("moment_reference_nmm")
    force_tol=float(controls["force_convergence_relative"])
    moment_tol=controls.get("moment_convergence_relative")
    lines=["CNVTOL,F,%s,%.15g,2\n"%("" if force_ref is None else "%.15g"%force_ref,force_tol)]
    if moment_ref is not None or moment_tol is not None:
        tolerance=force_tol if moment_tol is None else float(moment_tol)
        lines.append("CNVTOL,M,%s,%.15g,2\n"%("" if moment_ref is None else "%.15g"%moment_ref,tolerance))
    return "".join(lines)


def prepare(model,protocol):
    """Validate without changing the supplied model; return solver mapping data."""
    points=_array(model["points"],3);cells=_array(model["cells"],4,int);_ids(cells,len(points))
    materials=np.asarray(model["materials"],dtype=int)
    _require(materials.shape==(len(cells),),"Each tetrahedron needs one material")
    definitions=_materials(protocol)
    _require(set(np.unique(materials)).issubset(definitions),"Missing solid material definition")
    vertices=points[cells]
    det=np.linalg.det(np.stack([vertices[:,1]-vertices[:,0],vertices[:,2]-vertices[:,0],vertices[:,3]-vertices[:,0]],axis=-1))
    _require(np.isfinite(det).all() and det.min()>1e-10,"Every source tet must have positive nondegenerate orientation")
    rigid_bodies=[];rigid_members={};claimed=set();pilots=set()
    for source in model.get("rigid_bodies",[]):
        name=str(source["name"]);pilot=int(source["pilot_node"]);_ids([pilot],len(points))
        nodes=np.unique(_ids(source["nodes"],len(points)))
        _require(name not in rigid_members and pilot not in pilots,"Duplicate rigid body/pilot")
        members=set(int(n) for n in nodes);members.add(pilot)
        _require(not claimed.intersection(members),"A node cannot belong to two rigid vertebrae")
        _require(pilot not in cells,"A rigid pilot cannot be a deformable solid node")
        claimed.update(members);pilots.add(pilot);rigid_members[name]=members
        rigid_bodies.append(dict(source,name=name,pilot_node=pilot,nodes=np.asarray(sorted(members-{pilot}),dtype=int)))
    fixed_rigid_names=list(model.get("fixed_rigid_bodies",[]))
    _require(set(fixed_rigid_names).issubset(rigid_members),"Unknown fixed rigid body")
    fixed_rigid_pilots=[r["pilot_node"] for r in rigid_bodies if r["name"] in fixed_rigid_names]
    supplied_fixed=np.asarray(model.get("fixed",[]),dtype=int).ravel()
    if len(supplied_fixed):_ids(supplied_fixed,len(points))
    _require(not set(supplied_fixed).intersection(claimed-pilots),"Fix only the rigid body's pilot, never its dependent nodes")
    fixed=np.unique(np.r_[supplied_fixed,fixed_rigid_pilots]).astype(int)
    _require(len(fixed)>0,"At least one translational or rigid-pilot support is required")
    constraints=[];constraint_dofs=set()
    remote_pilots={int(r["pilot_node"]) for r in model.get("remote_attachments",[])}
    for source in model.get("constraints",[]):
        node=int(source["node"]);_ids([node],len(points));dof=str(source["dof"]).upper();value=float(source.get("value",0.))
        _require(dof in ("UX","UY","UZ","ROTX","ROTY","ROTZ") and np.isfinite(value),"Invalid explicit support DOF")
        _require(value==0.,"Put nonzero prescribed displacements in the explicit load case, not the initial model")
        _require(node not in claimed-pilots,"Do not constrain a rigid-body dependent node")
        _require(not dof.startswith("ROT") or node in pilots|remote_pilots,"Rotational support needs an explicit 6DOF pilot")
        _require((node,dof) not in constraint_dofs,"Duplicate explicit support DOF")
        constraint_dofs.add((node,dof));constraints.append({"node":node,"dof":dof,"value":value})
    load_material=model.get("load_material")
    if load_material is not None:load_material=int(load_material)
    load_faces=_surface_faces(points,cells,materials,model["load_faces"],load_material,rigid_members)
    _require(not np.intersect1d(fixed,np.unique(load_faces)).size,"Load and support overlap")
    ties=_validate_ties(points,model.get("ties",[]))
    _require(not {tie["slave"] for tie in ties}.intersection(claimed),"A rigid member/pilot cannot also be an external CE dependent")
    controls=dict(DEFAULT_CONTROLS,**protocol.get("solver_controls",{}))
    for key in ("force_reference_n","moment_reference_nmm","characteristic_length_mm"):
        if controls[key] is not None:
            controls[key]=float(controls[key])
            _require(np.isfinite(controls[key]) and controls[key]>0,"Optional convergence references/length must be finite and positive")
    for key in ("force_convergence_relative","moment_convergence_relative"):
        if controls[key] is not None:
            controls[key]=float(controls[key])
            _require(np.isfinite(controls[key]) and 0<controls[key]<1,"Convergence relative tolerance must be between zero and one")
    rigid_formulation=str(protocol.get("rigid_formulation","mpc184"))
    _require(rigid_formulation in ("mpc184","linear_ce"),"Unknown rigid-body formulation")
    _require(rigid_formulation!="linear_ce" or not controls["large_deflection"],"linear_ce rigid kinematics support NLGEOM,OFF only; use MPC184 for large rotation")
    _require(1<=int(controls["minimum_substeps"])<=int(controls["initial_substeps"])<=int(controls["maximum_substeps"]),"Invalid substep controls")
    _require(controls["force_convergence_relative"]>0 and int(controls["maximum_equilibrium_iterations"])>=5,"Invalid nonlinear controls")
    method=protocol.get("load_method","deformable_remote")
    _require(method in ("deformable_remote","surface_tributary_wrench","rigid_surface_wrench","rigid_pilot_face_moment"),"Unknown distributed load method")
    load_rigid_name=model.get("load_rigid_body",protocol.get("load_rigid_body"))
    if method in ("rigid_surface_wrench","rigid_pilot_face_moment"):
        _require(load_rigid_name in rigid_members and set(np.unique(load_faces)).issubset(rigid_members[load_rigid_name]),"Every loaded face node must belong to the stated rigid vertebra")
    load_rigid_pilot=next((body["pilot_node"] for body in rigid_bodies if body["name"]==load_rigid_name),None)
    if method=="rigid_pilot_face_moment":
        _require(bool(rigid_bodies) and load_rigid_pilot is not None,"Equivalent face moment requires an explicitly declared six-DOF rigid body pilot")
        for case in protocol.get("loads",{}).values():
            force=np.asarray(case["force_n"],dtype=float)
            _require(force.shape==(3,) and np.isfinite(force).all() and np.count_nonzero(force)==0,"rigid_pilot_face_moment accepts a pure moment only; force_n must be exactly zero")
    if rigid_bodies:
        _require(method in ("rigid_surface_wrench","rigid_pilot_face_moment"),"Do not overlay a second remote MPC on a rigid-body surface")
        _require(not model.get("remote_attachments"),"Rigid bones already supply the anchor kinematics; do not stack remote MPCs")
    _,_,load_center,load_area=area_wrench(points,load_faces,[0,0,0],[0,0,0])
    contacts=[]
    for index,source in enumerate(model.get("contacts",[])):
        kind=source.get("kind","frictionless")
        _require(kind=="frictionless","Supply permanent bonds through same-coordinate ties; joints must open/close")
        slave_mid,master_mid=source.get("slave_material"),source.get("master_material")
        physical_kn=source.get("normal_stiffness_mpa_per_mm")
        if physical_kn is not None:
            physical_kn=float(physical_kn)
            _require(np.isfinite(physical_kn) and physical_kn>0,"Physical foundation stiffness must be positive and finite in MPa/mm")
            _require(slave_mid is None and master_mid is None,"Equivalent facet foundation uses two rigid owned surfaces and no cartilage volume host")
            _require(rigid_formulation=="mpc184","Foundation shell carrier needs full six-DOF MPC184 rigid kinematics, not translation-only linear_ce")
            _require("normal_stiffness_factor" not in source,"Choose physical foundation stiffness or a numerical contact stiffness factor, not both")
        _require(slave_mid is not None or physical_kn is not None,"A hostless contact slave requires explicit physical absolute stiffness; automatic FKN is forbidden")
        if slave_mid is not None:slave_mid=int(slave_mid)
        if master_mid is not None:master_mid=int(master_mid)
        slave=_surface_faces(points,cells,materials,source["slave_faces"],slave_mid,rigid_members)
        master=_surface_faces(points,cells,materials,source["master_faces"],master_mid,rigid_members)
        _require(not np.intersect1d(slave,master).size,"A shared-node joint cannot open; provide separate surface meshes")
        pinball=float(source.get("pinball_mm",1.0));tolerance=float(source.get("normal_tolerance_mm",.01))
        stiffness=None if physical_kn is not None else float(source.get("normal_stiffness_factor",1.0))
        detection=str(source.get("detection_method","gauss"))
        algorithm=str(source.get("contact_algorithm","penalty" if physical_kn is not None else "augmented_lagrange"))
        _require(detection in ("gauss","surface_projection"),"Unknown contact detection method")
        _require(algorithm in ("augmented_lagrange","penalty"),"Unknown frictionless contact algorithm")
        _require(physical_kn is None or algorithm=="penalty","Physical compression foundation requires pure penalty, without augmented enforcement")
        _require(np.isfinite([pinball,tolerance]).all() and pinball>0 and tolerance>0,"Invalid joint contact controls")
        _require(stiffness is None or np.isfinite(stiffness) and stiffness>0,"Invalid numerical stiffness factor")
        thickness=source.get("foundation_thickness_mm")
        if thickness is not None:
            thickness=float(thickness)
            _require(physical_kn is not None and np.isfinite(thickness) and thickness>0,"Foundation reference thickness must be positive and belong to the physical foundation")
        contacts.append(dict(source,name=source.get("name","joint_%d"%index),kind=kind,
            slave_faces=slave,master_faces=master,slave_material=slave_mid,master_material=master_mid,
            pinball_mm=pinball,normal_tolerance_mm=tolerance,normal_stiffness_factor=stiffness,
            detection_method=detection,contact_algorithm=algorithm,
            normal_stiffness_mpa_per_mm=physical_kn,foundation_thickness_mm=thickness))
        if physical_kn is not None:
            slave_owners=[body for body in rigid_bodies if set(np.unique(slave)).issubset(rigid_members[body["name"]])]
            target_owners=[body for body in rigid_bodies if set(np.unique(master)).issubset(rigid_members[body["name"]])]
            _require(len(slave_owners)==1 and len(target_owners)==1 and slave_owners[0]["name"]!=target_owners[0]["name"],"Foundation faces must belong to two distinct declared rigid bodies")
            contacts[-1]["slave_rigid_body"]=slave_owners[0]["name"]
        if master_mid is None:
            owners=[r for r in rigid_bodies if set(np.unique(master)).issubset(rigid_members[r["name"]])]
            _require(len(owners)==1,"Rigid target needs exactly one owning rigid pilot")
            pilot=int(source.get("target_pilot_node",owners[0]["pilot_node"]))
            matching=[r for r in rigid_bodies if r["pilot_node"]==pilot and set(np.unique(master)).issubset(rigid_members[r["name"]])]
            _require(master_mid is None and len(matching)==1,"Explicit target pilot must own the complete rigid target surface")
            contacts[-1]["target_pilot_node"]=pilot
    if protocol.get("require_frictionless_contact",False):_require(bool(contacts),"Protocol requires actual opening joints")
    links=[]
    for index,source in enumerate(model.get("links",[])):
        nodes=_ids(source["nodes"],len(points));_require(len(nodes)==2 and nodes[0]!=nodes[1],"LINK180 needs two distinct nodes")
        young,area=float(source["young_mpa"]),float(source["area_mm2"])
        _require(np.isfinite([young,area]).all() and young>0 and area>0,"Invalid link E/area")
        _require(np.linalg.norm(points[nodes[1]]-points[nodes[0]])>1e-6,"Zero-length link")
        _require(float(source.get("slack_extension_mm",0.))==0 and float(source.get("initial_strain",0.))==0,"Minimal LINK exporter does not silently implement slack/prestrain")
        tension=bool(source.get("tension_only",True))
        _require(source.get("kind","ligament") not in ("ligament","collagen","fiber") or tension,"Ligament/collagen links must be explicitly tension-only in this protocol")
        links.append(dict(source,name=source.get("name","link_%d"%index),nodes=nodes,young_mpa=young,area_mm2=area,tension_only=tension))
    policy=protocol.get("link_policy",{})
    ligament_links=[link for link in links if link.get("kind","ligament")=="ligament"]
    if "ligament_count" in policy:_require(len(ligament_links)==int(policy["ligament_count"]),"Ligament bundle count disagrees with explicit research policy")
    if "allowed_ligament_types" in policy:_require(all(link.get("type") in policy["allowed_ligament_types"] for link in ligament_links),"A ligament type is outside the research policy")
    if "ligament_type_counts" in policy:
        actual={kind:sum(link.get("type")==kind for link in ligament_links) for kind in policy["ligament_type_counts"]}
        _require(actual=={k:int(v) for k,v in policy["ligament_type_counts"].items()} and sum(actual.values())==len(ligament_links),"Ligament type counts disagree with research policy")
    if any(link.get("type")=="CL" for link in ligament_links):
        _require(bool(policy.get("allow_capsular_links",False)),"Capsular line bundles need explicit research-only policy; CAD omission is unchanged")
    remotes=[]
    for index,source in enumerate(model.get("remote_attachments",[])):
        pilot=int(source["pilot_node"]);_ids([pilot],len(points));mid=int(source["material"])
        faces=_oriented_faces(points,cells,materials,source["faces"],mid)
        _require(pilot not in cells and pilot not in faces and pilot not in {t["slave"] for t in ties},"Remote pilot cannot simultaneously be a solid node or external CE dependent")
        remotes.append(dict(source,name=source.get("name","anchor_remote_%d"%index),pilot_node=pilot,faces=faces,material=mid))
    mixed={mid for mid,value in definitions.items() if value["mixed_u_p"]}
    # A rigid target with an explicit PILO supplies its own internal rigid
    # kinematics. Do not overlay either MPC184 beams or external rigid CEs on
    # the same target-node DOFs; metadata still retains anatomical membership.
    target_managed_nodes=set()
    for contact in contacts:
        if contact["master_material"] is None and not contact.get("external_rigid_target"):
            target_managed_nodes.update(int(n) for n in np.unique(contact["master_faces"]))
    for contact in contacts:
        if contact["normal_stiffness_mpa_per_mm"] is not None:
            _require(not set(np.unique(contact["slave_faces"])).intersection(target_managed_nodes),"Foundation shell nodes need their exclusive external MPC184 six-DOF constraints, not target-only internal kinematics")
    active_translations=set(int(n) for n in np.unique(cells))
    for link in links:active_translations.update(int(n) for n in link["nodes"])
    activation_nodes=sorted(claimed-pilots-target_managed_nodes-active_translations) if rigid_formulation=="linear_ce" else []
    solver_points,solver_cells,pressure_ties,maps=_split_pressures(points,cells,materials,mixed)
    load_pilot=None
    if method=="deformable_remote":
        load_pilot=len(solver_points);solver_points=np.vstack([solver_points,load_center])
    return {"physical_points":points,"physical_cells":cells,"materials":materials,"definitions":definitions,
        "points":solver_points,"cells":solver_cells,"pressure_ties":pressure_ties,"material_maps":maps,
        "fixed":fixed,"load_faces":load_faces,"load_material":load_material,"load_pilot":load_pilot,
        "load_center":load_center,"load_area_mm2":load_area,"load_method":method,
        "contacts":contacts,"links":links,"ties":ties,"remotes":remotes,"controls":controls,
        "rigid_bodies":rigid_bodies,"fixed_rigid_pilots":fixed_rigid_pilots,"load_rigid_body":load_rigid_name,
        "load_rigid_pilot":load_rigid_pilot,
        "rigid_formulation":rigid_formulation,
        "target_managed_nodes":target_managed_nodes,"translation_activation_nodes":activation_nodes,
        "constraints":constraints,"rigid_pilots":pilots,"rigid_dependent_nodes":claimed-pilots,
        "minimum_source_tet_volume_mm3":float(det.min()/6)}


def _mapped_faces(state,faces,material):
    mapping=state["material_maps"].get(material)
    return mapping[faces] if mapping is not None else faces


def _contact_fkn(pair):
    physical_kn=pair.get("normal_stiffness_mpa_per_mm")
    return -physical_kn if physical_kn is not None else pair["normal_stiffness_factor"]


def export_model(model,protocol,out):
    """Write a fresh model.inp + mapping/audits; never launch MAPDL."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    _require(not (out/"model.inp").exists(),"Use a fresh export directory")
    state=prepare(model,protocol)
    stream=io.StringIO()
    stream.write("/BATCH\n/CLEAR,START\n/FILNAME,initial\n/NOPR\n/PREP7\nET,1,285\nET,2,285\nKEYOPT,2,1,1\nET,3,180\n")
    if state["rigid_bodies"]:
        if state["rigid_formulation"]=="mpc184":
            stream.write("ET,4,184\nKEYOPT,4,1,1\nKEYOPT,4,2,0\nKEYOPT,4,5,0\n")
        else:
            # Static-only DOF activation: this point mass adds no static
            # stiffness or load (no ACEL/OMEGA/IRLF is exported). Unit mass
            # and inertia are bookkeeping values, not patient mass data.
            stream.write("ET,4,21\nKEYOPT,4,1,0\nKEYOPT,4,3,0\nR,999,1,1,1,1,1,1\n")
            if state["translation_activation_nodes"]:
                stream.write("ET,5,21\nKEYOPT,5,1,0\nKEYOPT,5,3,2\nR,998,1\n")
    for mid,value in state["definitions"].items():
        stream.write("MP,EX,%d,%.15g\nMP,PRXY,%d,%.15g\n"%(mid,value["young_mpa"],mid,value["poisson"]))
    for nid,point in enumerate(state["points"],1):stream.write("N,%d,%.15g,%.15g,%.15g\n"%(nid,*point))
    previous=None
    for eid,(cell,mid) in enumerate(zip(state["cells"],state["materials"]),1):
        if mid!=previous:
            stream.write("MAT,%d\nTYPE,%d\n"%(mid,1 if state["definitions"][int(mid)]["mixed_u_p"] else 2));previous=mid
        stream.write("EN,%d,"%eid+",".join(str(int(n)+1) for n in cell)+"\n")
    for tie in state["ties"]:_ce(stream,tie["slave"],tie["masters"],tie["weights"])
    for slave,host in state["pressure_ties"]:_ce(stream,slave,[host],[1.])
    eid=len(state["cells"]);next_mid=max(state["definitions"])+1;link_rows=[]
    sections={}
    for link in state["links"]:
        key=(link["young_mpa"],link["area_mm2"],link["tension_only"])
        if key not in sections:
            section=len(sections)+1;mid=next_mid;next_mid+=1;sections[key]=(section,mid)
            stream.write("MP,EX,%d,%.15g\nMP,PRXY,%d,.3\nSECTYPE,%d,LINK\nSECDATA,%.15g\nSECCONTROL,,%d\n"%(mid,key[0],mid,section,key[1],1 if key[2] else 0))
        section,mid=sections[key];eid+=1
        stream.write("TYPE,3\nMAT,%d\nSECNUM,%d\nEN,%d,%d,%d\n"%(mid,section,eid,link["nodes"][0]+1,link["nodes"][1]+1))
        link_rows.append(dict(link,element_id=eid,material_id=mid,section_id=section))
    stream.write("SECNUM,0\n")
    rigid_rows=[]
    if state["rigid_bodies"]:
        if state["translation_activation_nodes"]:
            stream.write("TYPE,5\nREAL,998\nMAT,%d\n"%min(state["definitions"]))
            for node in state["translation_activation_nodes"]:
                eid+=1;stream.write("EN,%d,%d\n"%(eid,node+1))
        stream.write("TYPE,4\n")
        for body in state["rigid_bodies"]:
            first=eid+1
            external_nodes=[int(node) for node in body["nodes"] if int(node) not in state["target_managed_nodes"]]
            if state["rigid_formulation"]=="mpc184":
                for node in external_nodes:
                    eid+=1;stream.write("EN,%d,%d,%d\n"%(eid,body["pilot_node"]+1,node+1))
                metadata={"first_element":first,"rigid_beams":len(external_nodes),"law":"MPC184 rigid beam; KEYOPT1=1, KEYOPT2=0 direct elimination, KEYOPT5=0"}
            else:
                stream.write("REAL,999\nMAT,%d\n"%min(state["definitions"]))
                eid+=1;stream.write("EN,%d,%d\n"%(eid,body["pilot_node"]+1))
                pilot=body["pilot_node"]
                for node in external_nodes:
                    _rigid_ce(stream,pilot,int(node),state["physical_points"][node]-state["physical_points"][pilot])
                metadata={"first_element":first,"rigid_beams":0,"linear_constraint_equations":3*len(external_nodes),
                    "pilot_activation_element":"MASS21; unit bookkeeping mass/inertia; static no inertial loading",
                    "law":"explicit CERIG UXYZ-equivalent small-rotation CE; NLGEOM OFF only"}
            metadata["target_native_PILO_managed_nodes"]=[int(node) for node in body["nodes"] if int(node) in state["target_managed_nodes"]]
            rigid_rows.append(dict(metadata,name=body["name"],pilot_node_zero_based=body["pilot_node"],member_nodes=body["nodes"]))
    foundation_hosts=[]
    physical_contacts=[]
    for contact in state["contacts"]:
        if contact["normal_stiffness_mpa_per_mm"] is None:continue
        physical_contacts.append(contact)
        if contact.get("external_rigid_target"):
            target_host=dict(contact,slave_faces=contact["master_faces"],slave_rigid_body=next(b["name"] for b in state["rigid_bodies"] if set(np.unique(contact["master_faces"])).issubset(set(b["nodes"]))))
            target_host["name"]+="_target_host"
            physical_contacts.append(target_host)
    if physical_contacts:
        # A genuine shell host satisfies CONTA174's underlying-surface
        # requirement. Every shell node belongs to its lower six-DOF rigid
        # body, so the carrier has no deformational freedom. It is explicitly
        # auxiliary, not cartilage, and contact ignores its thickness.
        host_mid=next_mid;next_mid+=1
        stream.write("ET,6,181\nMP,EX,%d,1\nMP,PRXY,%d,.3\nSECTYPE,5000,SHELL\nSECDATA,.001,%d,0,3\nTYPE,6\nMAT,%d\nSECNUM,5000\n"%(host_mid,host_mid,host_mid,host_mid))
        for contact in physical_contacts:
            first=eid+1
            for face in contact["slave_faces"]:
                eid+=1;stream.write("EN,%d,"%eid+",".join(str(int(n)+1) for n in [*face,face[-1]])+"\n")
            foundation_hosts.append({"name":contact["name"],"first_element":first,"element_count":eid-first+1,
                "material_id":host_mid,"element_type":6,"element_name":"SHELL181","thickness_mm":.001,
                "young_mpa":1.,"poisson":.3,"rigid_body":contact["slave_rigid_body"],
                "role":"auxiliary kinematic surface host; all six DOFs of every node follow MPC184; no tissue stress meaning; contact KEYOPT11=0 ignores thickness"})
        stream.write("SECNUM,0\n")
    contact_rows=[];remote_rows=[];et_next=10;real_next=1000
    for contact in state["contacts"]:
        target_et,contact_et=et_next,et_next+1;et_next+=2;real=real_next;real_next+=1
        interaction_mid=next_mid;next_mid+=1
        stream.write("ET,%d,170\nKEYOPT,%d,2,%d\nET,%d,174\nMP,MU,%d,0\n"%(target_et,target_et,int(contact["master_material"] is None and not contact.get("external_rigid_target")),contact_et,interaction_mid))
        detection=3 if contact["detection_method"]=="surface_projection" else 0
        algorithm=1 if contact["contact_algorithm"]=="penalty" else 0
        physical=contact["normal_stiffness_mpa_per_mm"] is not None
        for key,value in [(2,algorithm),(4,detection),(5,0),(9,0),(12,0),(18,0)]:stream.write("KEYOPT,%d,%d,%d\n"%(contact_et,key,value))
        if physical:
            stream.write("KEYOPT,%d,3,0\nKEYOPT,%d,10,1\nKEYOPT,%d,11,0\n"%(contact_et,contact_et,contact_et))
        # R1 R2 FKN FTOLN ICONT PINB. Negative FTOLN/PINB are absolute mm.
        stream.write("R,%d,,,%.15g,%.15g,,%.15g\nREAL,%d\nMAT,%d\nTYPE,%d\nTSHAP,TRIA\n"%(real,_contact_fkn(contact),-contact["normal_tolerance_mm"],-contact["pinball_mm"],real,interaction_mid,target_et))
        if contact.get("target_pilot_node") is not None and not contact.get("external_rigid_target"):
            stream.write("TSHAP,PILO\n");eid+=1
            stream.write("EN,%d,%d\nTSHAP,TRIA\n"%(eid,contact["target_pilot_node"]+1))
        for face in _mapped_faces(state,contact["master_faces"],contact["master_material"]):
            eid+=1;stream.write("EN,%d,"%eid+",".join(str(int(n)+1) for n in face)+"\n")
        stream.write("TYPE,%d\n"%contact_et);first=eid+1
        for face in _mapped_faces(state,contact["slave_faces"],contact["slave_material"]):
            eid+=1;nodes=[*face,face[-1]];stream.write("EN,%d,"%eid+",".join(str(int(n)+1) for n in nodes)+"\n")
        contact_rows.append({"name":contact["name"],"kind":"frictionless_open_close","target_type":target_et,"contact_type":contact_et,
            "real_id":real,"first_contact_element":first,"contact_elements":eid-first+1,
            "initial_gap_policy":"retain actual geometric gap/penetration; no adjust-to-touch or offset",
            "normal_stiffness_factor":contact["normal_stiffness_factor"],"normal_tolerance_mm":contact["normal_tolerance_mm"],
            "normal_stiffness_mpa_per_mm":contact["normal_stiffness_mpa_per_mm"],"FKN_input":_contact_fkn(contact),
            "normal_stiffness_units":"MPa/mm = N/mm^3" if physical else "dimensionless factor",
            "normal_compliance_model":"physical_compliance" if physical else "numeric_penalty",
            "pressure_law":"p_MPa = kn_MPa_per_mm * max(physical_closure_mm, 0)" if physical else None,
            "foundation_thickness_mm":contact["foundation_thickness_mm"],"KEYOPT3":0,"KEYOPT10":1 if physical else 0,
            "physical_compression_acceptance":"reject closure >= actual local layer thickness; independently verify pressure/closure = prescribed kn; numerical 0.01mm penetration gate is inapplicable" if physical else None,
            "slave_host":"fully rigid constrained auxiliary SHELL181 surface, 0.001 mm; not cartilage volume" if physical else "actual deformable solid host",
            "pinball_mm":contact["pinball_mm"],"algorithm":"penalty function" if algorithm else "augmented Lagrange",
            "contact_algorithm":contact["contact_algorithm"],"KEYOPT2":algorithm,"sliding":"finite sliding",
            "detection_method":contact["detection_method"],"KEYOPT4":detection,
            "penetration_tolerance_enforcement":"post-solve quality gate required; pure penalty has no augmentation penetration check" if algorithm else "augmented Lagrange tolerance plus post-solve quality gate"})
        contact_rows[-1]["target_pilot_node_zero_based"]=contact.get("target_pilot_node")
    remotes=list(state["remotes"])
    if state["load_pilot"] is not None:
        remotes.append({"name":"LOAD_DISTRIBUTED_SURFACE","pilot_node":state["load_pilot"],"faces":state["load_faces"],"material":state["load_material"]})
    for remote in remotes:
        target_et,contact_et=et_next,et_next+1;et_next+=2;real=real_next;real_next+=1
        stream.write("ET,%d,170\nKEYOPT,%d,2,1\nKEYOPT,%d,4,111111\nKEYOPT,%d,7,0\nKEYOPT,%d,10,%d\nET,%d,174\n"%(target_et,target_et,target_et,target_et,target_et,int(bool(state["controls"]["large_deflection"])),contact_et))
        for key,value in [(2,2),(4,1),(12,5)]:stream.write("KEYOPT,%d,%d,%d\n"%(contact_et,key,value))
        stream.write("R,%d\nREAL,%d\nTYPE,%d\nTSHAP,PILO\n"%(real,real,target_et));eid+=1
        stream.write("EN,%d,%d\nTYPE,%d\n"%(eid,remote["pilot_node"]+1,contact_et))
        for face in _mapped_faces(state,remote["faces"],remote["material"]):
            eid+=1;stream.write("EN,%d,"%eid+",".join(str(int(n)+1) for n in [*face,face[-1]])+"\n")
        remote_rows.append({"name":remote["name"],"pilot_node_zero_based":remote["pilot_node"],"faces":len(remote["faces"]),"law":"deformable force-distributed MPC surface constraint; area weighting"})
    for node in state["fixed"]:stream.write("D,%d,UX,0\nD,%d,UY,0\nD,%d,UZ,0\n"%(node+1,node+1,node+1))
    for pilot in state["fixed_rigid_pilots"]:
        for dof in ("ROTX","ROTY","ROTZ"):stream.write("D,%d,%s,0\n"%(pilot+1,dof))
    for support in state["constraints"]:stream.write("D,%d,%s,0\n"%(support["node"]+1,support["dof"]))
    stream.write("ALLSEL,ALL\nFINISH\nSAVE,initial,db\n")
    state.update(link_rows=link_rows,contact_rows=contact_rows,remote_rows=remote_rows,rigid_rows=rigid_rows,foundation_hosts=foundation_hosts)
    text=stream.getvalue();audit=audit_input(text,state=state)
    temporary=out/"model.inp.tmp";temporary.write_text(text,encoding="ascii");temporary.replace(out/"model.inp")
    np.savez_compressed(out/"solver_mapping.npz",points=state["points"],cells=state["cells"],physical_points=state["physical_points"],physical_cells=state["physical_cells"],materials=state["materials"],fixed=state["fixed"],pressure_translation_ties=np.asarray(state["pressure_ties"],dtype=int).reshape(-1,2))
    manifest={"version":VERSION,"material_laws_linear":True,"globally_linear":False,
        "kinematics":"large_displacement" if state["controls"]["large_deflection"] else "small_displacement",
        "nonlinear_sources":["frictionless joint opening/closing","tension-only link recruitment"]+(["large displacement geometry"] if state["controls"]["large_deflection"] else []),
        "physical_nodes":len(state["physical_points"]),"solver_nodes":len(state["points"]),"solid_elements":len(state["cells"]),
        "links":link_rows,"contacts":contact_rows,"remotes":remote_rows,"load_method":state["load_method"],"load_reference_point_mm":state["load_center"],
        "auxiliary_foundation_shell_hosts":foundation_hosts,
        "load_face_equivalent_moment":{"enabled":state["load_method"]=="rigid_pilot_face_moment",
            "rigid_body":state["load_rigid_body"],"pilot_node_zero_based":state["load_rigid_pilot"],
            "validated_load_face_triangles":len(state["load_faces"]),"load_surface_area_mm2":state["load_area_mm2"],
            "path":"actual declared load face belongs to the whole rigid vertebra; apply its statically equivalent pure couple to the existing six-DOF pilot; no added remote MPC and no force on an elastic bone node",
            "moment_axes":"fixed global Cartesian nodal axes; no nodal coordinate rotation is exported",
            "surface_force_couple_exported":state["load_method"]!="rigid_pilot_face_moment"},
        "rigid_bodies":rigid_rows,"bone_stress_available":not bool(rigid_rows),"rigid_bone_ROM_simplification":bool(rigid_rows),
        "rigid_formulation":state["rigid_formulation"],
        "translation_DOF_activation_mass21_nodes":state["translation_activation_nodes"],
        "explicit_partial_supports":state["constraints"],
        "convergence_controls":{"commands":convergence_commands(state["controls"]),
            "force_reference_n":state["controls"]["force_reference_n"],"moment_reference_nmm":state["controls"]["moment_reference_nmm"],
            "characteristic_length_mm":state["controls"]["characteristic_length_mm"],
            "policy":"explicit preselected reference if supplied; otherwise program-calculated; references do not replace independent force/moment/penetration quality checks"},
        "materials":state["definitions"],"pressure_dof_cross_material_coupled":False,"pressure_translation_equations":3*len(state["pressure_ties"]),
        "ligament_solid_geometry_validated":False,"ROM_validated":False,"references":REFERENCES,"model_sha256":_sha(out/"model.inp"),"protocol":protocol}
    _json(out/"model_manifest.json",manifest);_json(out/"input_audit.json",audit)
    state["model_directory"]=out;state["manifest"]=manifest
    return state


def audit_input(model_text,case_text=None,state=None):
    _require(not re.search(r"(?im)^(TB,|TBDATA,|ET,\d+,39$|INISTATE,)",model_text),"Nonlinear material, legacy ligament curve or undeclared initial state present")
    _require("ET,3,180\n" in model_text,"LINK180 definition missing")
    _require("SECCONTROL,,-1" not in model_text,"Compression-only research ligament is forbidden")
    if state is not None:
        for pair in state.get("contact_rows",[]):
            et=pair["contact_type"]
            for key,value in [(2,pair["KEYOPT2"]),(5,0),(9,0),(12,0),(18,0)]:
                _require(model_text.count("KEYOPT,%d,%d,%d\n"%(et,key,value))==1,"Joint contact law is missing or changed")
            _require(model_text.count("KEYOPT,%d,4,%d\n"%(et,pair["KEYOPT4"]))==1,"Joint contact detection differs from the declared method")
            if pair["normal_stiffness_mpa_per_mm"] is not None:
                _require("ET,6,181\n" in model_text and bool(state["foundation_hosts"]),"Physical foundation requires a genuine auxiliary shell host")
                for key,value in ((3,0),(10,1),(11,0)):
                    _require(model_text.count("KEYOPT,%d,%d,%d\n"%(et,key,value))==1,"Physical foundation must use N/mm^3 and fixed absolute stiffness")
            real="R,%d,,,%.15g,%.15g,,%.15g\n"%(pair["real_id"],_contact_fkn(pair),-pair["normal_tolerance_mm"],-pair["pinball_mm"])
            _require(model_text.count(real)==1,"Contact stiffness/tolerance/pinball differs from the declared controls")
        expected_sections=len({(l["young_mpa"],l["area_mm2"],l["tension_only"]) for l in state["links"] if l["tension_only"]})
        _require(model_text.count("SECCONTROL,,1\n")==expected_sections,"A tension-only section was lost")
    if case_text is not None:
        _require("KUSE," not in case_text and "RESUME," not in case_text,"Each direction must start from a fresh initial model/contact state")
        _require("AUTOTS,ON\n" in case_text and "NROPT,FULL\n" in case_text,"Unilateral response requires iterative solution controls")
        expected="ON" if state and state["controls"]["large_deflection"] else "OFF"
        _require("NLGEOM,"+expected+"\n" in case_text,"Declared kinematics disagree with input")
        if state:
            for line in convergence_commands(state["controls"]).splitlines():
                _require(case_text.count(line+"\n")==1,"Convergence controls differ from the declared references/tolerances")
        if state and state["load_method"]=="rigid_pilot_face_moment":
            loads=re.findall(r"(?im)^F,(\d+),(F[XYZ]|M[XYZ]),([^\r\n]+)$",case_text)
            _require(all(int(node)==state["load_rigid_pilot"]+1 and dof in ("MX","MY","MZ") for node,dof,value in loads),"Equivalent face moment must be applied only as MX/MY/MZ on its existing rigid pilot")
    return {"version":VERSION,"material_laws_linear":True,"joint_open_close_allowed":True,"ligaments_tension_only":True,
        "legacy_22_ligament_requirement":False,"fixed_noseparation_joint_equations":False,"automatic_gap_closure":False,
        "large_deflection":bool(state and state["controls"]["large_deflection"]),"global_linearity_claim":False,"solver_run":False,
        "contact_controls":[{key:pair[key] for key in ("name","contact_algorithm","KEYOPT2","detection_method","KEYOPT4",
            "normal_stiffness_factor","normal_stiffness_mpa_per_mm","normal_compliance_model","normal_stiffness_units","FKN_input",
            "KEYOPT3","KEYOPT10","foundation_thickness_mm","normal_tolerance_mm","pinball_mm")} for pair in (state or {}).get("contact_rows",[])]}


def export_case(state,protocol,case_name,out=None):
    """Independent initial-state case; no KUSE, no state inherited from another direction."""
    _require(bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,25}",case_name)),"Use a short ASCII load-case name")
    case=protocol["loads"][case_name]
    force=np.asarray(case["force_n"],dtype=float);moment=np.asarray(case["moment_nmm"],dtype=float)
    _require(force.shape==moment.shape==(3,) and np.isfinite([force,moment]).all(),"Invalid force/moment")
    out=Path(out) if out else state["model_directory"]/"cases"/case_name
    out.mkdir(parents=True,exist_ok=True)
    _require(not (out/"solve.inp").exists(),"Existing load-case files are preserved")
    shutil.copy2(state["model_directory"]/"model.inp",out/"model.inp")
    c=state["controls"];large=bool(c["large_deflection"])
    text="/INPUT,model,inp\nFINISH\n/FILNAME,result\n/SOLU\nANTYPE,STATIC\nNLGEOM,%s\nNROPT,FULL\nEQSLV,SPARSE\n"%("ON" if large else "OFF")
    text+="BCSOPTION,,%s\n"%("OUTOFCORE" if c["out_of_core"] else "INCORE")
    text+="AUTOTS,ON\nNSUBST,%d,%d,%d\nNEQIT,%d\n"%(c["initial_substeps"],c["maximum_substeps"],c["minimum_substeps"],c["maximum_equilibrium_iterations"])
    text+=convergence_commands(c)+"KBC,0\nOUTRES,ALL,LAST\n"
    if c["line_search"]:text+="LNSRCH,ON\n"
    prescribed=[]
    for source in case.get("prescribed_displacements",[]):
        node=int(source["node"]);_ids([node],len(state["physical_points"]));dof=str(source["dof"]).upper();value=float(source["value"])
        _require(dof in ("UX","UY","UZ","ROTX","ROTY","ROTZ") and np.isfinite(value),"Invalid prescribed DOF")
        _require(node not in state["rigid_dependent_nodes"],"Prescribe only the rigid pilot, never a dependent node")
        _require(not dof.startswith("ROT") or node in state["rigid_pilots"]|{r["pilot_node"] for r in state["remotes"]},"Prescribed rotation needs a 6DOF pilot")
        _require(node not in state["fixed"] and (node,dof) not in {(r["node"],r["dof"]) for r in state["constraints"]},"Prescribed DOF conflicts with an existing support")
        _require((node,dof) not in {(r["node"],r["dof"]) for r in prescribed},"Duplicate prescribed DOF")
        prescribed.append({"node":node,"dof":dof,"value":value})
        text+="D,%d,%s,%.15g\n"%(node+1,dof,value)
    pilot_moment=state["load_method"]=="rigid_pilot_face_moment"
    if pilot_moment:
        _require(np.count_nonzero(force)==0,"rigid_pilot_face_moment force_n must be exactly zero")
        ids=np.unique(state["load_faces"]);forces=np.zeros((len(ids),3));center=state["load_center"];area=state["load_area_mm2"]
        for dof,value in zip(("MX","MY","MZ"),moment):
            if value!=0.:text+="F,%d,%s,%.15g\n"%(state["load_rigid_pilot"]+1,dof,value)
    else:
        ids,forces,center,area=area_wrench(state["physical_points"],state["load_faces"],force,moment)
    if state["load_method"]=="deformable_remote":
        for dof,value in zip(("FX","FY","FZ","MX","MY","MZ"),np.r_[force,moment]):
            if abs(value)>1e-14:text+="F,%d,%s,%.15g\n"%(state["load_pilot"]+1,dof,value)
    elif not pilot_moment:
        for node,values in zip(ids,forces):
            for dof,value in zip(("FX","FY","FZ"),values):
                if abs(value)>1e-14:text+="F,%d,%s,%.15g\n"%(node+1,dof,value)
    text+="TIME,1\nSOLVE\nFINISH\n/POST1\nSET,LAST\nALLSEL,ALL\n*GET,RESULTTIME,ACTIVE,0,SET,TIME\n*CFOPEN,result_time,txt\n*VWRITE,RESULTTIME\n(E24.16)\n*CFCLOS\n"
    if pilot_moment:
        pilot=state["load_rigid_pilot"]
        for var,dof in zip(("LFX","LFY","LFZ","LMX","LMY","LMZ"),("FX","FY","FZ","MX","MY","MZ")):
            text+="*GET,%s,NODE,%d,F,%s\n"%(var,pilot+1,dof)
        text+="*CFOPEN,pilot_applied_wrench,csv\n*VWRITE,%d,LFX,LFY,LFZ,LMX,LMY,LMZ\n(F12.0,6(',',E24.16))\n*CFCLOS\n"%pilot
    n=len(state["points"])
    text+="*DIM,UDATA,ARRAY,%d,3\n"%n
    for column,dof in enumerate(("X","Y","Z"),1):text+="*VGET,UDATA(1,%d),NODE,1,U,%s\n"%(column,dof)
    text+="*CFOPEN,displacement,csv\n*VLEN,%d\n*VWRITE,UDATA(1,1),UDATA(1,2),UDATA(1,3)\n(E24.16,',',E24.16,',',E24.16)\n*CFCLOS\n"%n
    text+="*CFOPEN,reaction,csv\n"
    reaction_nodes=sorted(set(int(n) for n in state["fixed"])|{r["node"] for r in state["constraints"]+prescribed})
    for node in reaction_nodes:
        for var,dof in zip(("RX","RY","RZ"),("FX","FY","FZ")):text+="*GET,%s,NODE,%d,RF,%s\n"%(var,node+1,dof)
        if node in state["rigid_pilots"]:
            for var,dof in zip(("RMX","RMY","RMZ"),("MX","MY","MZ")):text+="*GET,%s,NODE,%d,RF,%s\n"%(var,node+1,dof)
        else:
            text+="RMX=0\nRMY=0\nRMZ=0\n"
        text+="*VWRITE,%d,RX,RY,RZ,RMX,RMY,RMZ\n(F12.0,6(',',E24.16))\n"%node
    text+="*CFCLOS\n"
    if state["rigid_bodies"]:
        text+="*CFOPEN,rigid_pilot_state,csv\n"
        for body in state["rigid_bodies"]:
            pilot=body["pilot_node"]
            for var,item,dof in [("PUX","U","X"),("PUY","U","Y"),("PUZ","U","Z"),
                                 ("PRX","ROT","X"),("PRY","ROT","Y"),("PRZ","ROT","Z")]:
                text+="*GET,%s,NODE,%d,%s,%s\n"%(var,pilot+1,item,dof)
            text+="*VWRITE,%d,PUX,PUY,PUZ,PRX,PRY,PRZ\n(F12.0,6(',',E24.16))\n"%pilot
        text+="*CFCLOS\n"
        # Independent interface-force cross-check: do not assume that direct
        # elimination guarantees all support RF at the nominal pilot. Sum only
        # deformable solids/links at each rigid body's physical member nodes,
        # also including translation-tied mixed-pressure node copies.
        text+="*CFOPEN,rigid_interface_fsum,csv\n"
        for body in state["rigid_bodies"]:
            node_ids=set(int(n) for n in body["nodes"])
            for mapping in state["material_maps"].values():node_ids.update(int(n) for n in mapping[body["nodes"]])
            pilot=body["pilot_node"];point=state["physical_points"][pilot]
            text+="ESEL,S,TYPE,,1,3\nNSEL,NONE\n"
            for node in sorted(node_ids):text+="NSEL,A,NODE,,%d\n"%(node+1)
            text+="SPOINT,0,%.15g,%.15g,%.15g\nFSUM\n"%tuple(point)
            for var,item in [("SFX","FX"),("SFY","FY"),("SFZ","FZ"),("SMX","MX"),("SMY","MY"),("SMZ","MZ")]:
                text+="*GET,%s,FSUM,0,ITEM,%s\n"%(var,item)
            text+="*VWRITE,%d,SFX,SFY,SFZ,SMX,SMY,SMZ\n(F12.0,6(',',E24.16))\n"%pilot
        text+="*CFCLOS\nALLSEL,ALL\n"
    if state["link_rows"]:
        first=state["link_rows"][0]["element_id"];count=len(state["link_rows"])
        text+="ESEL,S,TYPE,,3\nETABLE,ERAS\nETABLE,LFOR,SMISC,1\n*DIM,LFORCES,ARRAY,%d\n*VGET,LFORCES(1),ELEM,%d,ETAB,LFOR\n*CFOPEN,link_force,csv\n*VLEN,%d\n*VWRITE,LFORCES(1)\n(E24.16)\n*CFCLOS\n"%(count,first,count)
        text+="ETABLE,LENE,SENE\n*DIM,LENERGY,ARRAY,%d\n*VGET,LENERGY(1),ELEM,%d,ETAB,LENE\n*CFOPEN,link_energy,csv\n*VLEN,%d\n*VWRITE,LENERGY(1)\n(E24.16)\n*CFCLOS\n"%(count,first,count)
    count=len(state["cells"])
    text+="ALLSEL,ALL\nESEL,S,ELEM,,1,%d\nETABLE,ERAS\nETABLE,SENE,SENE\n*DIM,SENERGY,ARRAY,%d\n*VGET,SENERGY(1),ELEM,1,ETAB,SENE\n*CFOPEN,solid_energy,csv\n*VLEN,%d\n*VWRITE,SENERGY(1)\n(E24.16)\n*CFCLOS\n"%(count,count,count)
    if state["foundation_hosts"]:
        first=state["foundation_hosts"][0]["first_element"];count=sum(host["element_count"] for host in state["foundation_hosts"])
        text+="ALLSEL,ALL\nESEL,S,TYPE,,6\nETABLE,ERAS\nETABLE,HSENE,SENE\n*DIM,HENERGY,ARRAY,%d\n*VGET,HENERGY(1),ELEM,%d,ETAB,HSENE\n*CFOPEN,foundation_shell_host_energy,csv\n*VLEN,%d\n*VWRITE,HENERGY(1)\n(E24.16)\n*CFCLOS\n"%(count,first,count)
    for index,pair in enumerate(state["contact_rows"]):
        text+="ESEL,S,TYPE,,%d\nETABLE,ERAS\n"%pair["contact_type"]
        labels=[("CP","PRES"),("CG","GAP"),("CS","STAT"),("CPEN","PENE"),("CSL","SLIDE")]
        for label,item in labels:
            text+="ETABLE,%s,CONT,%s\n*DIM,%s%d,ARRAY,%d\n*VGET,%s%d(1),ELEM,%d,ETAB,%s\n"%(label,item,label,index,pair["contact_elements"],label,index,pair["first_contact_element"],label)
        text+="*CFOPEN,contact_%d,csv\n*VLEN,%d\n*VWRITE,"%(index,pair["contact_elements"])+",".join("%s%d(1)"%(label,index) for label,_ in labels)+"\n(4(E24.16,','),E24.16)\n*CFCLOS\n"
        if pair["normal_stiffness_mpa_per_mm"] is not None:
            labels=[("KN%d"%i,25+i) for i in range(4)]
            for label,sequence in labels:
                text+="ETABLE,%s,NMISC,%d\n*DIM,%sP%d,ARRAY,%d\n*VGET,%sP%d(1),ELEM,%d,ETAB,%s\n"%(label,sequence,label,index,pair["contact_elements"],label,index,pair["first_contact_element"],label)
            text+="*CFOPEN,contact_%d_foundation_kn,csv\n*VLEN,%d\n*VWRITE,"%(index,pair["contact_elements"])+",".join("%sP%d(1)"%(label,index) for label,_ in labels)+"\n(3(E24.16,','),E24.16)\n*CFCLOS\n"
    if protocol.get("write_solid_stress",False):
        count=len(state["cells"])
        text+="ALLSEL,ALL\nESEL,S,ELEM,,1,%d\nETABLE,ERAS\n"%count
        for label,item,component in [("SX","S","X"),("SY","S","Y"),("SZ","S","Z"),("VM","S","EQV")]:
            text+="ETABLE,%s,%s,%s\n*DIM,%sDATA,ARRAY,%d\n*VGET,%sDATA(1),ELEM,1,ETAB,%s\n"%(label,item,component,label,count,label,label)
        text+="*CFOPEN,solid_stress,csv\n*VLEN,%d\n*VWRITE,SXDATA(1),SYDATA(1),SZDATA(1),VMDATA(1)\n(3(E24.16,','),E24.16)\n*CFCLOS\n"%count
    text+="ALLSEL,ALL\nFINISH\n/EXIT,NOSAVE\n"
    audit=audit_input((out/"model.inp").read_text(encoding="ascii"),text,state)
    (out/"solve.inp").write_text(text,encoding="ascii")
    _json(out/"case_manifest.json",{"case":case_name,"force_n":force,"moment_nmm":moment,
        "force_reference_point_mm":center,"load_surface_area_mm2":area,"load_method":state["load_method"],
        "tributary_wrench_check_force_n":forces.sum(axis=0),"tributary_wrench_check_moment_nmm":np.cross(state["physical_points"][ids]-center,forces).sum(axis=0),
        "surface_force_couple_exported":not pilot_moment,"actual_applied_moment_nmm":moment if pilot_moment else None,
        "moment_vector_policy":"constant prescribed global pilot moment; statically equivalent to a pure couple on the declared rigid-body face" if pilot_moment else "tributary nodal forces preserve the prescribed moment in the initial configuration",
        "pilot_applied_wrench_csv_columns":["pilot_node_zero_based","FX_N","FY_N","FZ_N","MX_Nmm","MY_Nmm","MZ_Nmm"] if pilot_moment else None,
        "load_rigid_pilot_node_zero_based":state["load_rigid_pilot"],
        "independent_initial_contact_and_ligament_state":True,"large_deflection":large,
        "convergence_commands":convergence_commands(c),"characteristic_length_mm":c["characteristic_length_mm"],
        "reaction_csv_columns":["node_zero_based","FX_N","FY_N","FZ_N","MX_Nmm","MY_Nmm","MZ_Nmm"],
        "rigid_pilot_csv_columns":["node_zero_based","UX_mm","UY_mm","UZ_mm","ROTX_rad","ROTY_rad","ROTZ_rad"],
        "rigid_interface_fsum_csv_columns":["pilot_node_zero_based","FX_N","FY_N","FZ_N","MX_Nmm","MY_Nmm","MZ_Nmm"],
        "rigid_interface_fsum_scope":"deformable SOLID285/LINK180 elements only; all physical member nodes plus mixed-material translation-tied copies; moment about undeformed pilot. Contact-only target transfers require separate contact forces.",
        "loaded_rigid_body":state["load_rigid_body"],
        "prescribed_displacements":prescribed,"reaction_node_ids_zero_based":reaction_nodes,
        "kinematics":"large_displacement" if large else "small_displacement","material_laws_linear":True,"globally_linear":False,
        "model_sha256":_sha(out/"model.inp"),"solve_sha256":_sha(out/"solve.inp"),"solver_run":False})
    _json(out/"input_audit.json",audit)
    return out


def export_all(model,protocol,out):
    state=export_model(model,protocol,out)
    cases={name:export_case(state,protocol,name) for name in protocol["loads"]}
    return state,cases


_DISTORTION_TAIL=("Excessive distortion of elements is usually a symptom indicating the need for corrective action elsewhere. "
    "Try incrementing the load more slowly (increase the number of substeps or decrease the time step size). "
    "You may need to improve your mesh to obtain elements with better aspect ratios. "
    "Also consider the behavior of materials, contact pairs, and/or constraint equations. "
    "Please rule out other root causes of this failure before attempting rezoning or nonlinear adaptive solutions. "
    "If this message appears in the first iteration of first substep, be sure to perform element shape checking.")


def _error_cutbacks(output):
    """Recognize only the measured MAPDL v241 SOLID285 distortion template."""
    lines=output.splitlines();records=[]
    for index,line in enumerate(lines):
        if "*** ERROR ***" not in line:
            continue
        end=index+1
        while end<len(lines) and lines[end].strip() and not lines[end].lstrip().startswith("***"):
            end+=1
        body=" ".join(" ".join(lines[index+1:end]).split())
        match=re.fullmatch(r"Element (\d+) \(type = (\d+), SOLID285\) \(and maybe other elements\) has become highly distorted\. "+re.escape(_DISTORTION_TAIL),body)
        following=end
        while following<len(lines) and not lines[following].strip():following+=1
        failed=re.fullmatch(r"\s*\*\*\* LOAD STEP\s+(\d+)\s+SUBSTEP\s+(\d+)\s+NOT COMPLETED\.\s+CUM ITER\s*=\s*(\d+)\s*",lines[following]) if following<len(lines) else None
        next_line=following+1
        while next_line<len(lines) and not lines[next_line].strip():next_line+=1
        bisect=re.fullmatch(r"\s*\*\*\* BEGIN BISECTION NUMBER\s+(\d+)\s+NEW TIME INCREMENT=\s*([+\-0-9.EeDd]+)\s*",lines[next_line]) if next_line<len(lines) else None
        increment=float(bisect[2].replace("D","E").replace("d","e")) if bisect else None
        accepted=bool(match and failed and bisect and increment is not None and np.isfinite(increment) and increment>0)
        records.append({"line":index+1,"text": "\n".join(lines[index:end]),"recognized_SOLID285_distortion":bool(match),
            "element_id":int(match[1]) if match else None,"element_type":int(match[2]) if match else None,
            "failed_substep":int(failed[2]) if failed else None,"bisection_number":int(bisect[1]) if bisect else None,
            "new_time_increment":increment,"immediately_followed_by_failed_substep_and_bisection":accepted,
            "following_evidence":"\n".join(lines[following:next_line+1])})
    return records


def inspect_completed_case(case_directory,exit_code=None,mapping_path=None):
    """Read-only completion classifier, independent of ROM/physical validity.

    A recovered status is narrowly limited to the exact SOLID285 distortion
    message followed immediately by a failed substep and bisection. Full-load
    completion, finite complete payloads, unchanged input hashes, and positive
    final mapped tetrahedron Jacobians are mandatory even for exit code zero.
    This function never writes or changes an existing execution/result file.
    """
    case=Path(case_directory).resolve();reasons=[]
    result={"status":"failed","completed":False,"case_directory":str(case),"read_only":True,
        "scientific_quality_certified":False,"postprocess_quality_required":True,"failure_reasons":reasons}
    try:
        if exit_code is None:
            execution=json.loads((case/"execution.json").read_text(encoding="utf-8"))
            exit_code=execution.get("exit_code")
        result["exit_code"]=exit_code
        if exit_code not in (0,1):reasons.append("Exit code is missing or outside the explicitly accepted 0/1 MAPDL completion codes")
        output=(case/"result.out").read_text(errors="replace")
        result["result_out_sha256"]=_sha(case/"result.out")
        errors=_error_cutbacks(output);result["error_count"]=len(errors);result["original_error_blocks"]=errors
        if re.search(r"\*\*\*\s*FATAL\s*\*\*\*",output):reasons.append("Native fatal error is never recoverable by this classifier")
        footer=re.findall(r"NUMBER OF ERROR\s+MESSAGES ENCOUNTERED=\s*(\d+)",output)
        result["reported_error_count"]=int(footer[-1]) if footer else None
        if not footer or int(footer[-1])!=len(errors):reasons.append("Missing or inconsistent native error-count footer")
        if errors and not all(error["immediately_followed_by_failed_substep_and_bisection"] for error in errors):
            reasons.append("At least one ERROR is not the exact recoverable SOLID285 distortion-plus-immediate-cutback event")
        if not errors and exit_code!=0:reasons.append("A nonzero exit without the recognized recoverable error is not accepted")
        completions=list(re.finditer(r"\*\*\*\s+LOAD STEP\s+(\d+)\s+SUBSTEP\s+(\d+)\s+COMPLETED\.\s+CUM ITER\s*=\s*(\d+)\s*\r?\n\s*\*\*\*\s+TIME\s*=\s*([+\-0-9.EeDd]+)",output))
        last=completions[-1] if completions else None
        log_time=float(last[4].replace("D","E").replace("d","e")) if last else None
        result["last_completed_substep"]={"load_step":int(last[1]),"substep":int(last[2]),"cumulative_iterations":int(last[3]),"time":log_time} if last else None
        if last is None or log_time is None or not np.isfinite(log_time) or abs(log_time-1)>1e-7:
            reasons.append("Last truly COMPLETED load substep is not full load TIME=1")
        if last is not None:
            last_line=output[:last.start()].count("\n")+1
            if any(error["line"]>=last_line for error in errors):reasons.append("An ERROR occurs after the last completed load substep")
            if re.search(r"\*\*\* LOAD STEP[^\r\n]+NOT COMPLETED|\*\*\* BEGIN BISECTION|unconverged solution",output[last.end():],re.IGNORECASE):
                reasons.append("An incomplete/unconverged attempt occurs after the final completed load substep")
            if "FINISH SOLUTION PROCESSING" not in output[last.end():]:reasons.append("No normal solution finish after the final completed substep")
        time_values=np.loadtxt(case/"result_time.txt",ndmin=1)
        full_time=bool(time_values.size==1 and np.isfinite(time_values).all() and abs(float(time_values[0])-1)<1e-7)
        result["result_time"]=float(time_values[0]) if time_values.size==1 else None
        result["reached_full_load_time_1"]=full_time
        if not full_time:reasons.append("Result payload time is not exactly full load TIME=1")
        manifest=json.loads((case/"case_manifest.json").read_text(encoding="utf-8"))
        for filename,key in (("model.inp","model_sha256"),("solve.inp","solve_sha256")):
            actual=_sha(case/filename);result[key]=actual
            if not manifest.get(key) or manifest[key]!=actual:reasons.append("Input SHA mismatch or missing: "+filename)
        if mapping_path is None:
            candidates=[parent/"solver_mapping.npz" for parent in [case,*list(case.parents)[:4]]]
            mapping_path=next((path for path in candidates if path.is_file()),None)
        if mapping_path is None:raise ValueError("Missing solver_mapping.npz for final-Jacobian verification")
        mapping_path=Path(mapping_path).resolve()
        model_manifest=json.loads((mapping_path.parent/"model_manifest.json").read_text(encoding="utf-8"))
        if model_manifest.get("model_sha256")!=result["model_sha256"]:reasons.append("Mapping context model manifest does not match the case input SHA")
        mapping=np.load(mapping_path,allow_pickle=False)
        points=np.asarray(mapping["points"],dtype=float);cells=np.asarray(mapping["cells"],dtype=int)
        _require(points.ndim==2 and points.shape[1]==3 and cells.ndim==2 and cells.shape[1]==4 and len(cells)>0,"Invalid solver mapping arrays")
        _require(np.isfinite(points).all() and cells.min()>=0 and cells.max()<len(points),"Nonfinite/out-of-range solver mapping")
        _require(len(points)==int(model_manifest["solver_nodes"]) and len(cells)==int(model_manifest["solid_elements"]),"Mapping counts differ from the model manifest")
        expected={"displacement.csv":(len(points),3),"reaction.csv":(len(manifest["reaction_node_ids_zero_based"]),7),"solid_energy.csv":(len(cells),1)}
        links=model_manifest.get("links",[]);rigids=model_manifest.get("rigid_bodies",[])
        if links:expected.update({"link_force.csv":(len(links),1),"link_energy.csv":(len(links),1)})
        if rigids:expected.update({"rigid_pilot_state.csv":(len(rigids),7),"rigid_interface_fsum.csv":(len(rigids),7)})
        if manifest["load_method"]=="rigid_pilot_face_moment":expected["pilot_applied_wrench.csv"]=(1,7)
        if model_manifest.get("protocol",{}).get("write_solid_stress",False):expected["solid_stress.csv"]=(len(cells),4)
        for index,pair in enumerate(model_manifest.get("contacts",[])):
            expected["contact_%d.csv"%index]=(int(pair["contact_elements"]),5)
            if pair.get("normal_stiffness_mpa_per_mm") is not None:
                expected["contact_%d_foundation_kn.csv"%index]=(int(pair["contact_elements"]),int(pair.get("kn_output_columns",4)))
        hosts=model_manifest.get("auxiliary_foundation_shell_hosts",[])
        if hosts:expected["foundation_shell_host_energy.csv"]=(sum(int(host["element_count"]) for host in hosts),1)
        payload={};displacement=None
        for filename,shape in expected.items():
            try:
                array=np.loadtxt(case/filename,delimiter=",",ndmin=2)
                finite=bool(np.isfinite(array).all())
                payload[filename]={"shape":list(array.shape),"expected_shape":list(shape),"finite":finite}
                if array.shape!=shape or not finite:reasons.append("Incomplete or nonfinite payload: "+filename)
                if filename=="displacement.csv":displacement=array
            except Exception as error:
                reasons.append("Missing/unreadable payload "+filename+": "+str(error))
        for path in case.glob("*.csv"):
            if path.name not in expected:
                array=np.loadtxt(path,delimiter=",",ndmin=2)
                finite=bool(np.isfinite(array).all());payload[path.name]={"shape":list(array.shape),"finite":finite,"additional_payload":True}
                if not finite:reasons.append("Nonfinite additional payload: "+path.name)
        result["payloads"]=payload
        result["mapping_path"]=str(mapping_path);result["mapping_sha256"]=_sha(mapping_path)
        if displacement is None or displacement.shape!=points.shape or not np.isfinite(displacement).all():
            reasons.append("Cannot verify final Jacobians without complete finite displacement mapping")
        else:
            minimum_initial=float("inf");minimum_final=float("inf");minimum_ratio=float("inf");bad_initial=0;bad_final=0
            for start in range(0,len(cells),50000):
                batch=cells[start:start+50000];reference=points[batch];current=reference+displacement[batch]
                initial=np.linalg.det(reference[:,1:]-reference[:,:1]);final=np.linalg.det(current[:,1:]-current[:,:1])
                bad_initial+=int(np.count_nonzero(~np.isfinite(initial)|(initial<=0)))
                bad_final+=int(np.count_nonzero(~np.isfinite(final)|(final<=0)))
                minimum_initial=min(minimum_initial,float(np.min(initial)));minimum_final=min(minimum_final,float(np.min(final)))
                if np.all(initial>0):minimum_ratio=min(minimum_ratio,float(np.min(final/initial)))
            result["final_tetrahedra"]={"count":len(cells),"nonpositive_or_nonfinite_initial":bad_initial,"nonpositive_or_nonfinite_final":bad_final,
                "minimum_initial_J_mm3":minimum_initial if np.isfinite(minimum_initial) else None,
                "minimum_final_J_mm3":minimum_final if np.isfinite(minimum_final) else None,
                "minimum_final_to_initial_J_ratio":minimum_ratio if np.isfinite(minimum_ratio) else None,
                "scope":"all mapped SOLID285 tetrahedra; does not certify physical foundation compression or ROM reliability"}
            if bad_initial or bad_final:reasons.append("Nonpositive or nonfinite mapped tetrahedron Jacobian")
        for error in errors:
            if error["recognized_SOLID285_distortion"] and (error["element_type"] not in (1,2) or not 1<=error["element_id"]<=len(cells)):
                reasons.append("Recovered distortion element is not one of the mapped SOLID285 tetrahedra")
    except Exception as error:
        reasons.append(type(error).__name__+": "+str(error))
    if not reasons:
        result["status"]="completed_with_recovered_cutback" if result["error_count"] else "passed"
        result["completed"]=True
    return result


def run_case(case_directory,executable,controls=None):
    """Explicit, separate launcher. The exporter never calls this function."""
    controls=dict(DEFAULT_CONTROLS,**(controls or {}));case_directory=Path(case_directory).resolve();executable=Path(executable).resolve()
    _require(str(case_directory).isascii() and executable.is_file(),"MAPDL needs an ASCII working path and an existing executable")
    _require((case_directory/"solve.inp").is_file() and not (case_directory/"result.out").exists(),"Use a prepared unsolved case directory")
    import psutil
    active=[p.pid for p in psutil.process_iter(["name"]) if "ansys241" in (p.info["name"] or "").lower()]
    _require(not active,"Another MAPDL solver is active; do not launch a concurrent case")
    temp=case_directory/"temp";temp.mkdir(exist_ok=True)
    environment=dict(os.environ,TEMP=str(temp),TMP=str(temp))
    command=[str(executable),"-b","-np",str(int(controls["cores"])),"-smp","-m",str(int(controls["memory_mb"])),"-j","result","-i","solve.inp","-o","result.out"]
    started=time.perf_counter();execution={"status":"running","command":command,"started_utc":datetime.now(timezone.utc).isoformat(),"working_directory":str(case_directory)}
    with (case_directory/"launcher.log").open("w",encoding="utf-8") as log:
        process=subprocess.Popen(command,cwd=case_directory,env=environment,stdout=log,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
        execution["pid"]=process.pid;_json(case_directory/"execution.json",execution)
        try:
            code=process.wait(timeout=float(controls["timeout_seconds"]))
        except BaseException:
            if os.name=="nt":subprocess.run(["taskkill","/PID",str(process.pid),"/T","/F"],stdout=log,stderr=subprocess.STDOUT)
            else:process.kill()
            process.wait();execution.update(status="interrupted_or_timeout",elapsed_seconds=time.perf_counter()-started)
            _json(case_directory/"execution.json",execution);raise
    classification=inspect_completed_case(case_directory,exit_code=code)
    execution.update(status=classification["status"],exit_code=code,elapsed_seconds=time.perf_counter()-started,
        reached_full_load_time_1=classification.get("reached_full_load_time_1",False),completion_classification=classification,
        finished_utc=datetime.now(timezone.utc).isoformat())
    _json(case_directory/"execution.json",execution)
    _require(classification["completed"],"MAPDL did not complete the requested full load with valid mapped results; inspect result.out and execution classification")
    return execution
