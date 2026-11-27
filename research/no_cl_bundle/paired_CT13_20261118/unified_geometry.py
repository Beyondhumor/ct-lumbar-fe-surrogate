"""Reference geometry operations replayed on each patient's own CT anatomy."""
from pathlib import Path
import hashlib,importlib.util
import numpy as np
import trimesh
import run200 as fe

def native_facet(old,contact,out):
    from spinefe.facet_cartilage import pad_geometry,projected_bone,_mesh_pad
    from spinefe.facet_overlay import visible_faces
    from rom106_research.facet_rebuild import _audit_pad,_native_upper_face_mesh
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    candidate=pad_geometry(old,contact,size=.65,align_bone_edges=False,
        upper_bone_faces=True,visible_sheet=True,diagnostics_path=out/'footprint_search.json')
    template=_audit_pad(candidate,contact,old)['report']
    lower=old['bodies'][contact['master_body']];upper=old['bodies'][contact['slave_body']]
    lf=contact['master_faces']-lower['node_offset'];uf=contact['slave_faces']-upper['node_offset']
    t=lower['points'][lf];cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    normal=cross.sum(0);normal/=np.linalg.norm(normal)
    center=np.average(t.mean(1),weights=np.linalg.norm(cross,axis=1),axis=0)
    first=np.array([0.,0.,1.])-normal[2]*normal;first/=np.linalg.norm(first)
    basis=np.column_stack([first,np.cross(normal,first),normal])
    fe.require(np.allclose(center,template['frame_center_ras_mm'],atol=1e-10,rtol=0)
        and np.allclose(basis,template['frame_axes'],atol=1e-10,rtol=0),'Native facet frame mismatch')
    lb=projected_bone(lower,center,basis);ub=projected_bone(upper,center,basis)
    lf,lv=visible_faces(lb,lf,upper=False);uf,uv=visible_faces(ub,uf,upper=True)
    visibility={'lower':lv,'upper':uv}
    lb=trimesh.Trimesh(lb.vertices,lf,process=False);ub=trimesh.Trimesh(ub.vertices,uf,process=False)
    c=np.asarray(template['footprint_center_local_mm']);radii=np.asarray(template['footprint_radii_mm'])
    xy,tri,native=_native_upper_face_mesh(lb,ub,uf,c,radii,0)
    result=_mesh_pad(contact,.65,False,True,True,lb,ub,lf,uf,normal,center,basis,visibility,c,radii,footprint=(xy,tri))
    block=_audit_pad(result,contact,old)
    block['report'].update(native_upper_mesh=native,upper_subdivisions_explicit=0,
        same_reference_native_upper_algorithm=True,ROM_or_proxy_used_for_geometry=False)
    gap=block['report']['interface_checks']['upper']
    fe.require(gap['gap_max_mm']<1e-8 and gap['triangle_centroid_gap_max_mm']<1e-8,'Upper native facet coincidence failed')
    fe.write(out/'native_facet_audit.json',block['report']);return block

def load_patch(mesh,vertebra,out):
    """Same superior disk and OCC filling; CT bone remains unchanged.

    STEP contains only the load face, not a replacement whole-bone CAD solid.
    """
    import gmsh
    helper=Path('external_data/cad_patches.py')
    spec=importlib.util.spec_from_file_location('reference_cad_patches',helper)
    cad=importlib.util.module_from_spec(spec);spec.loader.exec_module(cad)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cache=out/'load_patch.npz';report_path=out/'load_patch_audit.json'
    if cache.exists() and report_path.exists():
        record=fe.read(report_path);fe.require(record['passed'],'Cached load patch failed')
        with np.load(cache) as data:return data['points'],data['faces'],record
    ids,boundary,source,selection=cad._patch_disk(mesh,vertebra,'superior')
    source.export(out/'source_selected_patch.stl')
    record={'passed':False,'selection':selection,'same_reference_selection_and_surface_filling':True,
        'helper_source_sha256':hashlib.sha256(helper.read_bytes()).hexdigest(),
        'scope':'separate superior load face only; original patient bones retained',
        'ROM_or_proxy_used_for_geometry':False,'attempts':[]}
    gmsh.initialize();gmsh.option.setNumber('General.Terminal',0);gmsh.option.setNumber('General.NumThreads',2)
    gmsh.option.setString('Geometry.OCCTargetUnit','MM');accepted=False
    try:
        for count in (16,32,64):
            gmsh.clear();gmsh.model.add('patient_superior_load_face');pmap={}
            def point(i):
                i=int(i)
                if i not in pmap:pmap[i]=gmsh.model.occ.addPoint(*mesh.vertices[i])
                return pmap[i]
            lines=[gmsh.model.occ.addLine(point(a),point(b)) for a,b in zip(boundary[:-1],boundary[1:])]
            loop=gmsh.model.occ.addCurveLoop(lines)
            internal=[gmsh.model.occ.addPoint(*p) for p in cad._constraint_samples(mesh,ids,boundary,count)]
            attempt={'constraint_count':count};record['attempts'].append(attempt)
            try:
                face=gmsh.model.occ.addSurfaceFilling(loop,pointTags=internal,degree=2,numPointsOnCurves=15,
                    numIter=3,tol3d=1e-5,maxDegree=8,maxSegments=16)
                gmsh.model.occ.remove([(0,t) for t in internal],recursive=False);gmsh.model.occ.synchronize()
                fe.require('spline' in gmsh.model.getType(2,face).lower(),'Load face must be B-spline')
                gmsh.option.setNumber('Mesh.MeshSizeMin',.2);gmsh.option.setNumber('Mesh.MeshSizeMax',.35)
                gmsh.model.mesh.generate(2);surface=cad._gmsh_mesh(gmsh,face)
                deviation=cad.sampled_deviation(source,surface);attempt['sampled_fit']=deviation
                fe.require(deviation['p95_mm']<.2 and deviation['max_mm']<.5,'Load-face fit exceeds reference gates')
                area=float(gmsh.model.occ.getMass(2,face));surface.export(out/'load_patch.stl')
                gmsh.write(str(out/'L3_superior_load_face.step'))
                gmsh.model.mesh.clear();gmsh.option.setNumber('Mesh.MeshSizeMin',.4);gmsh.option.setNumber('Mesh.MeshSizeMax',.7)
                gmsh.model.mesh.generate(2);surface=cad._gmsh_mesh(gmsh,face)
                xyz=np.asarray(surface.vertices);faces=np.asarray(surface.faces)
                cross=np.cross(xyz[faces[:,1]]-xyz[faces[:,0]],xyz[faces[:,2]]-xyz[faces[:,0]])
                if cross[:,2].sum()<0:faces=faces[:,[0,2,1]]
                numerical=float(np.linalg.norm(cross,axis=1).sum()/2)
                fe.require(abs(numerical/area-1)<.005,'Load tessellation area error >0.5%')
                record.update(passed=True,area_mm2=area,tessellation_area_mm2=numerical,
                    triangles=len(faces),surface_type=gmsh.model.getType(2,face),fit=deviation,
                    boundary_disk_radius_fraction=selection[-1]['radius_fraction'])
                accepted=True;break
            except Exception as exc:attempt['rejection']=str(exc)
            fe.write(report_path,record)
    finally:gmsh.finalize()
    fe.write(report_path,record);fe.require(accepted,'No reference-method superior load patch passed')
    np.savez_compressed(cache,points=xyz,faces=faces);return xyz,faces,record
