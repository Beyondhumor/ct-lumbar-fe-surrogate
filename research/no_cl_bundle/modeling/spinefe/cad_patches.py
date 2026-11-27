"""One smooth CAD loading patch replacing a disk in an otherwise faceted bone.

Only this module's own Gmsh model is created. No CAD application, inference,
volume meshing, or solver is invoked. All quality limits are measured gates.
"""
from pathlib import Path
import json,re,time,hashlib
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from spinefe.common import require,write_json
from spinefe.surface import sampled_deviation


def _patch_disk(mesh,vertebra,side):
    sign=1. if side=='superior' else -1.
    center=np.asarray(vertebra['center_xy'],float);radii=np.asarray(vertebra['radii_xy'],float)
    plane=np.asarray(vertebra[side+'_plane'],float)
    triangles=mesh.triangles_center;normal=mesh.face_normals[:,2]*sign
    z=triangles[:,:2]@plane[:2]+plane[2]
    attempts=[]
    for fraction in [.35,.30,.25,.20]:
        radius=radii*fraction
        mask=(np.sum(((triangles[:,:2]-center)/radius)**2,axis=1)<=1.)&(normal>.2)&(abs(triangles[:,2]-z)<4.)
        adjacency=mesh.face_adjacency[np.all(mask[mesh.face_adjacency],axis=1)]
        components=trimesh.graph.connected_components(adjacency,nodes=np.flatnonzero(mask),min_len=1)
        if not len(components):continue
        ids=max(components,key=lambda q:mesh.area_faces[q].sum());selected=mesh.faces[ids]
        directed=np.vstack([selected[:,[0,1]],selected[:,[1,2]],selected[:,[2,0]]])
        edges,counts=np.unique(np.sort(directed,axis=1),axis=0,return_counts=True)
        outer=set(map(tuple,edges[counts==1]));ordered=[(int(a),int(b)) for a,b in directed if tuple(sorted((int(a),int(b)))) in outer]
        outgoing={};incoming={}
        for a,b in ordered:outgoing.setdefault(a,[]).append(b);incoming.setdefault(b,[]).append(a)
        valid=len(ids)>=12 and all(len(v)==1 for v in outgoing.values()) and all(len(v)==1 for v in incoming.values()) and set(outgoing)==set(incoming)
        loop=[]
        if valid:
            start=ordered[0][0];loop=[start];current=start
            for _ in range(len(ordered)):
                current=outgoing[current][0];loop.append(current)
                if current==start:break
            valid=len(loop)==len(ordered)+1 and loop[-1]==loop[0]
        vertices=np.unique(selected);euler=len(vertices)-len(edges)+len(ids)
        valid=valid and euler==1
        attempts.append({'radius_fraction':fraction,'radii_mm':radius.tolist(),'faces':len(ids),'boundary_edges':len(outer),'patch_euler':int(euler),'single_simple_boundary':bool(valid)})
        if valid:
            raw=trimesh.Trimesh(mesh.vertices,selected,process=False);raw.remove_unreferenced_vertices()
            return np.asarray(ids,dtype=int),np.asarray(loop,dtype=int),raw,attempts
    raise ValueError('Central endplate patch is not a supported single disk: '+str(attempts))


def _constraint_samples(mesh,ids,boundary,count):
    candidates=np.setdiff1d(np.unique(mesh.faces[ids]),boundary)
    points=mesh.vertices[candidates]
    if not len(points):return points
    clearance=cKDTree(mesh.vertices[boundary]).query(points)[0]
    points=points[clearance>.35]
    if len(points)<=count:return points
    selected=[int(np.argmax(np.min(np.linalg.norm(points[:,None,:]-mesh.vertices[boundary][None,:,:],axis=2),axis=1)))]
    distance=np.linalg.norm(points-points[selected[0]],axis=1)
    for _ in range(count-1):
        i=int(np.argmax(distance));selected.append(i);distance=np.minimum(distance,np.linalg.norm(points-points[i],axis=1))
    return points[selected]


def _gmsh_mesh(gmsh,surface=None):
    tags,xyz,_=gmsh.model.mesh.getNodes();tags=np.asarray(tags);order=np.argsort(tags);xyz=np.asarray(xyz).reshape(-1,3)
    types,_,lists=gmsh.model.mesh.getElements(2,-1 if surface is None else surface)
    require(all(t==2 for t in types),'Expected only linear triangles on CAD boundaries')
    faces=np.vstack([order[np.searchsorted(tags[order],np.asarray(nodes))].reshape(-1,3) for nodes in lists])
    mesh=trimesh.Trimesh(xyz,faces,process=True);mesh.remove_unreferenced_vertices();mesh.fix_normals()
    return mesh


def _name_single_bspline_step(path,name):
    """Name the genuine ADVANCED_FACE, preserving all references/geometry."""
    text=Path(path).read_text(encoding='utf-8');splines=set();faces=[]
    for match in re.finditer(r'#(\d+)\s*=\s*(.*?);',text,re.S):
        body=match.group(2)
        if 'B_SPLINE_SURFACE' in body:splines.add(int(match.group(1)))
        if body.lstrip().startswith('ADVANCED_FACE'):
            compact=re.sub(r'\s+','',body)
            reference=re.search(r',#(\d+),\.[TF]\.\)$',compact)
            if reference:faces.append((match,int(reference.group(1))))
    candidates=[match for match,reference in faces if reference in splines]
    require(len(candidates)==1,'STEP does not contain exactly one B-spline ADVANCED_FACE')
    match=candidates[0];body=match.group(2)
    named=re.sub(r"(ADVANCED_FACE\s*\(\s*)'[^']*'",lambda q:q.group(1)+"'"+name.replace("'","''")+"'",body,count=1)
    require(named!=body,'STEP face naming did not change the representation-item name')
    text=text[:match.start(2)]+named+text[match.end(2):]
    Path(path).write_text(text,encoding='utf-8')
    return {'advanced_face_step_id':int(match.group(1)),'name':name,'single_bspline_face':True}


def export_bone_with_patch(mesh,vertebra_dict,side,patch_name,path,diagnostics_dir):
    import gmsh
    path=Path(path);diagnostics_dir=Path(diagnostics_dir);diagnostics_dir.mkdir(parents=True,exist_ok=True);path.parent.mkdir(parents=True,exist_ok=True)
    require(side in ('superior','inferior'),'side must be superior or inferior')
    require(not path.exists(),'目标已存在，请使用新的输出路径。')
    require(mesh.is_volume and mesh.body_count==1,'Source bone must be a single closed positive volume')
    require(not gmsh.isInitialized(),'This function owns the Gmsh lifecycle; another model is already active')
    started=time.time();mesh=mesh.copy();mesh.remove_unreferenced_vertices()
    source_digest=hashlib.sha256()
    source_digest.update(np.ascontiguousarray(mesh.vertices,dtype=np.float64).tobytes())
    source_digest.update(np.ascontiguousarray(mesh.faces,dtype=np.int64).tobytes())
    ids,boundary,source_patch,selection=_patch_disk(mesh,vertebra_dict,side)
    source_patch.export(diagnostics_dir/'original_selected_patch.stl')
    retained=np.setdiff1d(np.arange(len(mesh.faces)),ids)
    report={'status':'building_patch','source_volume_mm3':float(mesh.volume),'original_faces':len(mesh.faces),
        'source_mesh_sha256':source_digest.hexdigest(),
        'source_mesh_hash_definition':'SHA256(C-contiguous float64 vertices bytes followed by C-contiguous int64 faces bytes, after copy/remove_unreferenced_vertices)',
        'removed_patch_triangles':len(ids),'untouched_retained_triangle_faces':len(retained),'boundary_vertices':len(boundary)-1,
        'patch_selection':selection,'attempts':[],'no_bone_decimation':True,'only_selected_patch_geometry_replaced':True}
    write_json(diagnostics_dir/'diagnostics.json',report)
    accepted=False;gmsh.initialize();gmsh.option.setNumber('General.Terminal',0);gmsh.option.setNumber('General.NumThreads',2)
    gmsh.option.setString('Geometry.OCCTargetUnit','MM');gmsh.logger.start()
    try:
        for count in [16,32,64]:
            gmsh.clear();gmsh.model.add('bone_patch_prototype')
            pmap={};emap={}
            def point(i):
                i=int(i)
                if i not in pmap:pmap[i]=gmsh.model.occ.addPoint(*mesh.vertices[i])
                return pmap[i]
            def edge(a,b):
                a,b=int(a),int(b);key=tuple(sorted((a,b)))
                if key not in emap:emap[key]=gmsh.model.occ.addLine(point(key[0]),point(key[1]))
                return emap[key]*(1 if a<b else -1)
            loop=gmsh.model.occ.addCurveLoop([edge(a,b) for a,b in zip(boundary[:-1],boundary[1:])])
            constraints=_constraint_samples(mesh,ids,boundary,count)
            internal=[gmsh.model.occ.addPoint(*p) for p in constraints]
            attempt={'internal_constraint_count':len(internal),'requested_constraint_count':count};report['attempts'].append(attempt)
            try:
                patch=gmsh.model.occ.addSurfaceFilling(loop,pointTags=internal,degree=2,numPointsOnCurves=15,numIter=3,
                    tol3d=1e-5,maxDegree=8,maxSegments=16)
                gmsh.model.occ.remove([(0,tag) for tag in internal],recursive=False)
                gmsh.model.occ.synchronize();attempt['geometry_type']=gmsh.model.getType(2,patch)
                require('spline' in attempt['geometry_type'].lower(),'Filled CAD face is not a B-spline surface')
                gmsh.option.setNumber('Mesh.MeshSizeMin',.2);gmsh.option.setNumber('Mesh.MeshSizeMax',.35)
                gmsh.model.mesh.generate(2);patch_mesh=_gmsh_mesh(gmsh,patch)
                deviation=sampled_deviation(source_patch,patch_mesh);attempt['sampled_fit']=deviation
                if deviation['p95_mm']<.2 and deviation['max_mm']<.5:
                    accepted=True;attempt['accepted']=True;patch_mesh.export(diagnostics_dir/'actual_bspline_patch.stl');break
                attempt['rejected']='sampled patch fit exceeds P95 0.2 mm or max 0.5 mm'
            except Exception as error:attempt['rejected']=str(error)
            write_json(diagnostics_dir/'diagnostics.json',report)
        require(accepted,'No smooth filling candidate met geometry type and unchanged fit gates')
        report['status']='building_closed_bone';write_json(diagnostics_dir/'diagnostics.json',report)
        gmsh.model.mesh.clear();faces=[patch]
        for tri in mesh.faces[retained]:
            wire=gmsh.model.occ.addCurveLoop([edge(a,b) for a,b in zip(tri,np.roll(tri,-1))])
            faces.append(gmsh.model.occ.addPlaneSurface([wire]))
        shell=gmsh.model.occ.addSurfaceLoop(faces,sewing=False);volume_tag=gmsh.model.occ.addVolume([shell]);gmsh.model.occ.synchronize()
        volume=float(gmsh.model.occ.getMass(3,volume_tag));change=abs(volume/mesh.volume-1)
        require(volume>0 and change<.01,'Patched bone CAD volume differs by 1% or is nonpositive')
        owned={abs(t) for dim,t in gmsh.model.getBoundary([(3,volume_tag)],oriented=False) if dim==2}
        require(patch in owned and len(owned)==len(faces),'Patch is not a unique boundary face of the closed bone')
        require({t for dim,t in gmsh.model.getEntities(2)}==owned,'There are floating surfaces outside the bone boundary')
        gmsh.model.setEntityName(2,patch,patch_name);group=gmsh.model.addPhysicalGroup(2,[patch]);gmsh.model.setPhysicalName(2,group,patch_name)
        gmsh.model.setEntityName(3,volume_tag,path.stem)
        patch_info={'name':patch_name,'area_mm2':float(gmsh.model.occ.getMass(2,patch)),
            'centroid_ras_mm':list(gmsh.model.occ.getCenterOfMass(2,patch)),
            'bounds_ras_mm':list(gmsh.model.occ.getBoundingBox(2,patch)),
            'surface_type':gmsh.model.getType(2,patch),'surface_count':1,'belongs_to_solid_boundary':True}
        gmsh.write(str(path));name_info=_name_single_bspline_step(path,patch_name)
        report.update(volume_mm3=volume,relative_volume_change=change,patch=patch_info,step_face_name=name_info,
            resulting_cad_boundary_faces=len(faces),patch_sampled_fit=deviation,status='verifying_step')
        write_json(diagnostics_dir/'diagnostics.json',report)
    except Exception as error:
        report.update(status='failed',error=str(error),gmsh_log=gmsh.logger.get()[-100:]);write_json(diagnostics_dir/'diagnostics.json',report);raise
    finally:gmsh.logger.stop();gmsh.finalize()

    gmsh.initialize();gmsh.option.setNumber('General.Terminal',0);gmsh.option.setNumber('General.NumThreads',2);gmsh.option.setString('Geometry.OCCTargetUnit','MM')
    try:
        gmsh.model.occ.importShapes(str(path));gmsh.model.occ.synchronize();solids=gmsh.model.getEntities(3)
        require(len(solids)==1,'STEP reimport must contain exactly one solid')
        restored=float(gmsh.model.occ.getMass(*solids[0]));require(restored>0 and abs(restored/volume-1)<1e-6,'STEP reimport changed the bone volume')
        curved=[tag for dim,tag in gmsh.model.getEntities(2) if 'spline' in gmsh.model.getType(dim,tag).lower()]
        require(len(curved)==1,'STEP reimport does not preserve the one B-spline face')
        load_face=curved[0];owned={abs(t) for dim,t in gmsh.model.getBoundary(solids,oriented=False) if dim==2}
        require(load_face in owned,'Reimported B-spline is not a boundary of the solid')
        bounds=gmsh.model.getParametrizationBounds(2,load_face);u=np.linspace(bounds[0][0],bounds[1][0],5);v=np.linspace(bounds[0][1],bounds[1][1],5)
        curvature=gmsh.model.getCurvature(2,load_face,np.array([(a,b) for a in u for b in v]).ravel())
        gmsh.model.setEntityName(2,load_face,patch_name)
        gmsh.option.setNumber('Mesh.MeshSizeMin',.5);gmsh.option.setNumber('Mesh.MeshSizeMax',2.)
        gmsh.model.mesh.generate(2);whole=_gmsh_mesh(gmsh);curved_mesh=_gmsh_mesh(gmsh,load_face)
        require(whole.is_volume and whole.body_count==1,'Reimported CAD boundary tessellation is not a closed single positive volume')
        reread_fit=sampled_deviation(source_patch,curved_mesh)
        require(reread_fit['p95_mm']<.2 and reread_fit['max_mm']<.5,'STEP reimport patch fit exceeds original limits')
        whole.export(diagnostics_dir/'patched_bone_reimport.stl');curved_mesh.export(diagnostics_dir/'named_patch_reimport.stl')
        report.update(status='passed',step_reimport={'solid_count':1,'volume_mm3':restored,'bspline_faces':1,
            'patch_belongs_to_solid_boundary':True,'cad_boundary_faces':len(owned),'boundary_tessellation_watertight':bool(whole.is_watertight),
            'boundary_tessellation_body_count':whole.body_count,'patch_fit':reread_fit,'maximum_bspline_curvature_per_mm':float(np.nanmax(abs(curvature)))},
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),step_path=str(path.resolve()),wall_seconds=time.time()-started)
        write_json(diagnostics_dir/'diagnostics.json',report)
        return report
    except Exception as error:
        report.update(status='failed_reimport',error=str(error));write_json(diagnostics_dir/'diagnostics.json',report);raise
    finally:gmsh.finalize()
