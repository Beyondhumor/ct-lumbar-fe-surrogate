"""Body-core / outer-bone CAD partition for the standalone geometry exporter.

The core is a faceted B-rep, never NURBS. Posterior bone is deliberately retained
entirely in the outer-bone solid using the app's bodyfit y boundary. This is a
geometric material simplification, not measured cortical thickness.
"""
from pathlib import Path
import json,time,hashlib,traceback
import numpy as np
import trimesh
import pyvista as pv
import vtk
import gmsh
from vtk.util.numpy_support import vtk_to_numpy,numpy_to_vtk
from .cad_sampling import distance_inside,verify_against_trimesh


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def mesh_array_sha(mesh):
    digest=hashlib.sha256()
    digest.update(np.ascontiguousarray(mesh.vertices,dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(mesh.faces,dtype=np.int64).tobytes())
    return digest.hexdigest()


def dump(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


def check(condition,message):
    if not condition:raise ValueError(message)


def gmsh_start(name):
    check(not gmsh.isInitialized(),'Another Gmsh model is already active')
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal',0)
    gmsh.option.setString('Geometry.OCCTargetUnit','MM')
    gmsh.option.setNumber('Geometry.OCCBoundsUseStl',0)
    gmsh.model.add(name)


def poly(mesh):
    return pv.PolyData(mesh.vertices,np.c_[np.full(len(mesh.faces),3),mesh.faces].ravel())


def stats(values):
    values=np.asarray(values)
    if not len(values):return {'count':0}
    return dict(count=len(values),min=float(values.min()),p05=float(np.percentile(values,5)),median=float(np.median(values)),p95=float(np.percentile(values,95)),max=float(values.max()))


def extract_core(outer,anatomy_v,thickness,folder,spacing=.8):
    check(thickness>spacing*.625,'Thickness too small for this fixed resolution and .5mm safety gate')
    bounds=outer.bounds
    lo=bounds[0]-2*spacing
    dims=np.ceil((bounds[1]+2*spacing-lo)/spacing).astype(int)+1
    hi=lo+spacing*(dims-1)
    source=poly(outer)
    implicit=vtk.vtkImplicitPolyDataDistance();implicit.SetInput(source)
    sample=vtk.vtkSampleFunction();sample.SetImplicitFunction(implicit)
    sample.SetModelBounds(lo[0],hi[0],lo[1],hi[1],lo[2],hi[2])
    sample.SetSampleDimensions(*map(int,dims));sample.ComputeNormalsOff();sample.CappingOff()
    print('Sampling signed distance:',dims.tolist(),int(np.prod(dims)),flush=True)
    sample.Update()
    grid=sample.GetOutput()
    values=vtk_to_numpy(grid.GetPointData().GetScalars()).copy().reshape(tuple(dims),order='F')
    cy=float(anatomy_v['center_xy'][1]);ry=float(anatomy_v['radii_xy'][1])
    y_boundary=cy-.55*ry
    y=lo[1]+spacing*np.arange(dims[1])
    values=np.maximum(values+thickness,(y_boundary-y)[None,:,None])
    grid.GetPointData().SetScalars(numpy_to_vtk(values.ravel(order='F'),deep=True))
    contour=vtk.vtkFlyingEdges3D();contour.SetInputData(grid);contour.SetValue(0,0);contour.ComputeNormalsOff();contour.Update()
    out=pv.wrap(contour.GetOutput()).triangulate().clean()
    raw=trimesh.Trimesh(np.asarray(out.points),np.asarray(out.faces).reshape(-1,4)[:,1:],process=True)
    pieces=list(raw.split(only_watertight=False));pieces.sort(key=lambda m:abs(m.volume),reverse=True)
    check(bool(pieces),'No eroded vertebral-body core survived')
    core=pieces[0];core.remove_unreferenced_vertices();core.fix_normals()
    check(core.is_volume and core.body_count==1 and core.volume>0,'Core is not one closed positively oriented solid')
    raw_core=core.copy()
    reduction={'attempted':False,'selected':'original','raw_faces':len(raw_core.faces)}
    if len(core.faces)>6000:
        reduction['attempted']=True
        try:
            decimator=vtk.vtkDecimatePro();decimator.SetInputData(poly(core));decimator.SetTargetReduction(1.-6000./len(core.faces))
            decimator.PreserveTopologyOn();decimator.SplittingOff();decimator.BoundaryVertexDeletionOff()
            decimator.SetErrorIsAbsolute(1);decimator.SetAbsoluteError(.1);decimator.AccumulateErrorOn();decimator.Update()
            candidate_poly=pv.wrap(decimator.GetOutput())
            candidate=trimesh.Trimesh(np.asarray(candidate_poly.points),np.asarray(candidate_poly.faces).reshape(-1,4)[:,1:],process=True)
            candidate.remove_unreferenced_vertices();candidate.fix_normals()
            reduction['candidate_faces']=len(candidate.faces)
            check(candidate.is_volume and candidate.body_count==1 and candidate.volume>0,'Reduced core not one closed positive body')
            volume_change=abs(candidate.volume/raw_core.volume-1)
            reduction['volume_relative_change']=float(volume_change)
            check(volume_change<.01,'Reduced core volume changed >=1%')
            raw_points=np.vstack([raw_core.vertices,raw_core.triangles_center])
            candidate_points=np.vstack([candidate.vertices,candidate.triangles_center])
            reduced_to_raw=distance_inside(raw_core,candidate_points)[0]
            raw_to_reduced=distance_inside(candidate,raw_points)[0]
            reduction['bidirectional_sample_error_mm']={'reduced_to_raw':stats(reduced_to_raw),'raw_to_reduced':stats(raw_to_reduced)}
            check(max(float(reduced_to_raw.max()),float(raw_to_reduced.max()))<.2,'Reduced core bidirectional deviation >=.2mm')
            clearance,contained=distance_inside(outer,candidate_points)
            reduction['actual_bone_distance_mm']=stats(clearance)
            reduction['all_samples_inside_original_bone']=bool(contained.all())
            check(contained.all() and clearance.min()>.5,'Reduced core fails true bone containment or .5mm clearance')
            core=candidate;reduction['selected']='bounded_preserve_topology_reduction'
        except Exception as exc:
            reduction['fallback_reason']=str(exc)
            core=raw_core
    dump(folder/'core_reduction.json',reduction)
    points=np.vstack([core.vertices,core.triangles_center])
    print('Validating original-mesh containment for',len(points),'core samples',flush=True)
    distance,inside=distance_inside(outer,points)
    check(bool(inside.all()),'Core has samples outside actual smoothed bone')
    check(float(distance.min())>.5,'Core original-bone clearance is not strictly >.5mm')
    crosscheck=verify_against_trimesh(outer,points,distance,inside)
    core.export(folder/'core.stl')
    near_roi=np.abs(points[:,1]-y_boundary)<spacing*1.1
    offset_area=~near_roi
    diagnostic={
      'method':'vtkImplicitPolyDataDistance regular-grid negative nominal-thickness offset intersected with bodyfit anterior/body halfspace; largest connected component',
      'spacing_mm':spacing,'grid_dimensions':dims.tolist(),'grid_origin_mm':lo.tolist(),'grid_max_mm':hi.tolist(),
      'nominal_offset_mm':thickness,'body_posterior_boundary_y_mm':y_boundary,
      'body_rule':'RAS y > center_xy[1] - .55*radii_xy[1]',
      'roi_matches_bodyfit':True,'xy_ellipse_added':False,
      'components_before_largest':len(pieces),'discarded_component_volumes_mm3':[float(abs(p.volume)) for p in pieces[1:]],
      'core_volume_mm3':float(core.volume),'core_vertices':len(core.vertices),'core_triangles':len(core.faces),
      'bounded_core_reduction':reduction,
      'core_watertight':bool(core.is_watertight),'core_winding_consistent':bool(core.is_winding_consistent),'core_body_count':int(core.body_count),
      'validation_samples':'all core vertices AND all triangle centroids against original actual smoothed STL; no random subsampling',
      'sample_count':len(points),'all_samples_inside_original_bone':bool(inside.all()),'actual_bone_distance_mm':stats(distance),
      'sampling_backend':'VTK compiled triangle distance and enclosed-point classification on every sample',
      'independent_trimesh_crosscheck':crosscheck,
      'offset_surface_away_from_roi_cut_distance_mm':stats(distance[offset_area]),
      'near_posterior_roi_cut_distance_mm':stats(distance[near_roi]),
      'geometry_simplification':'Only vertebral-body cancellous core is separated. All posterior structures and the ROI-truncated posterior part remain in the outer-bone solid. This outer solid is NOT a uniform full-vertebral cortical shell; nominal offset '+str(float(thickness))+' mm is a geometry input, not patient-measured cortex.',
      'core_representation':'closed triangle STL / planar-faceted B-rep, not NURBS',
    }
    dump(folder/'core_validation.json',diagnostic)
    return core,diagnostic


def add_faceted_shell(mesh):
    points=[gmsh.model.occ.addPoint(*map(float,v)) for v in mesh.vertices]
    edges={};faces=[]
    for tri in mesh.faces:
        loop=[]
        for a,b in zip(tri,np.roll(tri,-1)):
            key=tuple(sorted((int(a),int(b))))
            if key not in edges:edges[key]=gmsh.model.occ.addLine(points[key[0]],points[key[1]])
            loop.append(edges[key]*(1 if a<b else -1))
        faces.append(gmsh.model.occ.addPlaneSurface([gmsh.model.occ.addCurveLoop(loop)]))
    return gmsh.model.occ.addSurfaceLoop(faces),faces


def body_signature(tag):
    return {'volume_mm3':float(gmsh.model.occ.getMass(3,tag)),'center_mm':list(map(float,gmsh.model.occ.getCenterOfMass(3,tag))),
            'bbox_mm':list(map(float,gmsh.model.getBoundingBox(3,tag))),'boundary_faces':len(gmsh.model.getBoundary([(3,tag)],oriented=False))}


def face_signature(tag):
    return tuple(np.round([gmsh.model.occ.getMass(2,tag),*gmsh.model.occ.getCenterOfMass(2,tag),*gmsh.model.getBoundingBox(2,tag)],7))


def triangle_face_keys(faces):
    """Exact planar-triangle geometry keys; no per-face mass integration."""
    coordinates={};keys=set()
    for face in faces:
        check(gmsh.model.getType(2,int(face)).lower()=='plane','Core interface is not a planar facet')
        vertices=[tag for dim,tag in gmsh.model.getBoundary([(2,int(face))],oriented=False,recursive=True) if dim==0]
        check(len(vertices)==3,'Core interface face does not have exactly three vertices')
        for vertex in vertices:
            if vertex not in coordinates:coordinates[vertex]=tuple(np.round(gmsh.model.getValue(0,vertex,[]),7))
        keys.add(tuple(sorted(coordinates[v] for v in vertices)))
    check(len(keys)==len(faces),'Duplicate core interface triangle geometry')
    return keys


def audit_partition_step(combined,original_mass,core_mass):
    gmsh_start('verify_partition_step')
    try:
        gmsh.model.occ.importShapes(str(combined));gmsh.model.occ.synchronize()
        print('Combined STEP reimported; checking bodies and triangle interface keys',flush=True)
        vols=gmsh.model.getEntities(3);check(len(vols)==2,'Combined STEP reread is not two bodies')
        sigs=[body_signature(t) for _,t in vols]
        shells=[gmsh.model.occ.getSurfaceLoops(int(t)) for _,t in vols]
        ci=[i for i,s in enumerate(shells) if len(s[0])==1]
        ki=[i for i,s in enumerate(shells) if len(s[0])==2]
        check(len(ci)==1 and len(ki)==1,'Expected one single-shell core and one two-shell cortical solid')
        ci=ci[0];ki=ki[0]
        check(abs(sigs[ci]['volume_mm3']/core_mass-1)<1e-6,'Reimported core volume differs from original core')
        core_faces=list(map(int,shells[ci][1][0]));core_keys=triangle_face_keys(core_faces)
        candidates=[list(map(int,group)) for group in shells[ki][1] if len(group)==len(core_faces)]
        matching=[group for group in candidates if triangle_face_keys(group)==core_keys]
        check(len(matching)==1,'STEP roundtrip inner interface triangle geometry mismatch')
        cortical_faces={int(f) for group in shells[ki][1] for f in group}
        relative=abs(sum(s['volume_mm3'] for s in sigs)/original_mass-1)
        check(all(s['volume_mm3']>0 for s in sigs) and relative<1e-6,'Combined STEP reread volume preservation failed')
        return {'bodies':2,'all_positive':True,'signatures':{'cortical_outer_bone':sigs[ki],'cancellous_body_core':sigs[ci]},
          'volume_sum_relative_error':relative,'topologically_shared_inner_faces':len(cortical_faces&set(core_faces)),
          'geometrically_matching_inner_faces':len(core_keys),'all_inner_interface_face_geometry_matches':True,
          'interface_comparison':'Every core interface facet is Plane with exactly 3 vertices. Complete triangle vertex-coordinate sets sorted and rounded to 1e-7 mm agree with exactly one cortical inner shell; no per-face area integration.',
          'ANSYS_shared_topology_confirmed':False,'ANSYS_mesh_or_material_assignment_tested':False,
          'topology_note':'Standard STEP export/reimport duplicates interface face topology. Coincident interface geometry is verified; ANSYS contact/shared topology must be assigned and checked during meshing.'}
    finally:gmsh.finalize()


def tessellated_outer_check(volume,sample_points,folder):
    """Independent actual CAD boundary sampling, never a volume FE mesh.

    OCC's batch volume classifier rebuilds expensive state for thousands of
    samples on a faceted bone. Diagnostic surface triangulation is much faster.
    """
    gmsh.option.setNumber('General.NumThreads',2)
    gmsh.option.setNumber('Mesh.MeshSizeMin',.7);gmsh.option.setNumber('Mesh.MeshSizeMax',.7)
    gmsh.option.setNumber('Mesh.MeshSizeFromCurvature',24)
    gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary',0)
    gmsh.option.setNumber('Mesh.MaxNumThreads2D',2)
    gmsh.model.mesh.generate(2)
    tags,xyz,_=gmsh.model.mesh.getNodes();kinds,_,connections=gmsh.model.mesh.getElements(2)
    order=np.argsort(tags);tags=tags[order];xyz=np.asarray(xyz).reshape(-1,3)[order]
    faces=[]
    for kind,nodes in zip(kinds,connections):
        check(kind==2,'Diagnostic CAD boundary has a non-triangle element')
        faces.append(np.searchsorted(tags,np.asarray(nodes).reshape(-1,3)))
    boundary=trimesh.Trimesh(xyz,np.vstack(faces),process=True);boundary.fix_normals()
    check(boundary.is_volume and boundary.body_count==1,'Actual CAD diagnostic boundary is not one closed positive surface')
    cad_mass=gmsh.model.occ.getMass(3,volume)
    relative=abs(boundary.volume/cad_mass-1)
    check(relative<1e-4,'Actual CAD boundary tessellation volume error >=.01%')
    distance,inside=distance_inside(boundary,sample_points)
    check(inside.all(),'Core samples outside actual CAD boundary tessellation')
    check(distance.min()>.5,'Core actual CAD boundary tessellation clearance <=.5mm')
    crosscheck=verify_against_trimesh(boundary,sample_points,distance,inside)
    boundary.export(folder/'actual_outer_CAD_diagnostic.stl')
    report={'actual_CAD_boundary_source':True,'diagnostic_surface_triangles_only':True,'FE_volume_mesh_generated':False,
      'surface_size_target_mm':.7,'curvature_points_per_circle':24,'surface_faces':len(boundary.faces),
      'watertight_single_positive_surface':True,'tessellated_volume_vs_CAD_relative_error':float(relative),
      'sample_count':len(sample_points),'all_samples_inside':True,'distance_mm':stats(distance),
      'sampling_backend':'VTK compiled triangle distance and enclosed-point classification on every sample',
      'independent_trimesh_crosscheck':crosscheck,
      'scope':'All core vertices and triangle centroids compared with an independently triangulated boundary of the actual supplied STEP. This is a CAD boundary sampling check, not an exact Boolean proof or ANSYS validation.'}
    gmsh.model.mesh.clear()
    return report


def extract_one_step(combined,path,wanted_mass):
    gmsh_start('separate_partition')
    try:
        gmsh.model.occ.importShapes(str(combined));gmsh.model.occ.synchronize()
        volumes=gmsh.model.getEntities(3)
        selected=min(volumes,key=lambda t:abs(gmsh.model.occ.getMass(*t)-wanted_mass))
        gmsh.option.setNumber('Geometry.OCCExportOnlyVisible',1)
        gmsh.model.setVisibility(gmsh.model.getEntities(),0)
        gmsh.model.setVisibility([selected],1,recursive=True)
        owned={t for dim,t in gmsh.model.getBoundary([selected],oriented=False) if dim==2}
        visible={t for dim,t in gmsh.model.getEntities(2) if gmsh.model.getVisibility(dim,t)}
        check(owned==visible,'Separate STEP visible selection contains orphan faces')
        check([v for v in volumes if gmsh.model.getVisibility(*v)]==[selected],'Separate STEP visible selection is not exactly one body')
        check(abs(gmsh.model.occ.getMass(*selected)/wanted_mass-1)<1e-6,'Separate STEP mass changed')
        gmsh.write(str(path))
    finally:gmsh.finalize()
    gmsh_start('verify_separate_partition')
    try:
        gmsh.model.occ.importShapes(str(path));gmsh.model.occ.synchronize()
        volumes=gmsh.model.getEntities(3)
        check(len(volumes)==1,'Separate STEP reread is not one body')
        owned={t for dim,t in gmsh.model.getBoundary(volumes,oriented=False) if dim==2}
        check(owned=={t for dim,t in gmsh.model.getEntities(2)},'Separate STEP reread contains orphan faces')
        mass=gmsh.model.occ.getMass(*volumes[0])
        check(mass>0 and abs(mass/wanted_mass-1)<1e-6,'Separate STEP reread volume failed')
        return {'path':str(path),'sha256':sha(path),'reimport_positive_single_body':True,'no_orphan_faces':True,'volume_mm3':float(mass),'export_selection_method':'OCCExportOnlyVisible: exactly one visible volume and all visible surfaces owned by that volume; all reread surfaces owned by the single body'}
    finally:gmsh.finalize()


def preview(outer,core,folder,y_cut,thickness):
    """True geometric sections make body restriction and thickness visible."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,5),dpi=160)
    centers=[np.array(core.center_mass),np.array(core.center_mass),np.array(core.center_mass)]
    for ax,normal,axes_xy,label,center in zip(axes,[[0,0,1],[1,0,0],[0,1,0]],[(0,1),(1,2),(0,2)],['Axial core mid-height','Sagittal core centre','Coronal core centre'],centers):
        for mesh,color,name in [(outer,'#606770','Smoothed outer bone'),(core,'#d28a00','Cancellous core')]:
            section=mesh.section(plane_origin=center,plane_normal=normal)
            if section is not None:
                for i,curve in enumerate(section.discrete):ax.plot(curve[:,axes_xy[0]],curve[:,axes_xy[1]],color=color,lw=1.3,label=name if i==0 else None)
        if normal[2]==1:ax.axhline(y_cut,color='#a21c45',ls='--',lw=.8,label='Body/posterior ROI limit')
        ax.set_aspect('equal');ax.set_title(label);ax.grid(alpha=.2)
        ax.set_xlabel('RAS '+'XYZ'[axes_xy[0]]+' (mm)');ax.set_ylabel('RAS '+'XYZ'[axes_xy[1]]+' (mm)');ax.legend(fontsize=7)
    fig.suptitle('Vertebral body core: '+str(float(thickness))+' mm nominal offset; posterior bone stays in outer solid (geometric simplification)',fontsize=10)
    fig.tight_layout();fig.savefig(folder/'partition_sections.png');plt.close(fig)


def partition_bone(outer_step,outer_mesh,anatomy_v,thickness,folder):
    """Return cortex/core STEP + combined STEP + signatures/report paths.

    The two solids share the inner shell in the generating OCC model. The STEP
    round-trip may duplicate interface topology; exact matching interface geometry
    is verified separately. ANSYS shared topology/contact is not claimed.
    """
    start=time.time();folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    mesh_path=Path(outer_mesh) if isinstance(outer_mesh,(str,Path)) else None
    outer=trimesh.load_mesh(mesh_path,process=True) if mesh_path else outer_mesh.copy()
    outer.remove_unreferenced_vertices();outer.fix_normals()
    array_digest=mesh_array_sha(outer)
    report={'state':'running','function':'partition_bone','outer_step':str(outer_step),'outer_step_sha256':sha(outer_step),
            'outer_mesh':str(mesh_path) if mesh_path else 'in-memory mesh','outer_mesh_sha256':sha(mesh_path) if mesh_path else array_digest,
            'outer_mesh_file_sha256':sha(mesh_path) if mesh_path else None,'outer_mesh_array_sha256':array_digest,
            'outer_mesh_array_hash_format':'contiguous float64 vertices bytes followed by contiguous int64 faces bytes, in supplied mesh order after duplicate/unreferenced processing and normal validation',
            'outer_mesh_sha256_kind':'file_sha256' if mesh_path else 'float64_vertices_int64_faces_sha256',
            'thickness_mm':float(thickness),'source_module_sha256':sha(__file__),'anatomy_v':anatomy_v,
            'no_neural_inference':True,'no_COM':True,'no_FE':True}
    dump(folder/'partition_report.json',report)
    try:
        check(outer.is_volume and outer.body_count==1,'Outer source STL is not one positive closed solid')
        core,core_report=extract_core(outer,anatomy_v,thickness,folder)
        report['core']=core_report
        preview(outer,core,folder,core_report['body_posterior_boundary_y_mm'],thickness)
        gmsh_start('cortical_cancellous_partition')
        try:
            imported=gmsh.model.occ.importShapes(str(outer_step));gmsh.model.occ.synchronize()
            volumes=gmsh.model.getEntities(3);check(len(volumes)==1,'Outer STEP must have exactly one solid')
            original=int(volumes[0][1]);original_mass=float(gmsh.model.occ.getMass(3,original))
            outer_volume_change=abs(original_mass/outer.volume-1)
            check(outer_volume_change<.01,'Outer STEP changed volume >=1% from supplied original STL')
            loops,surfaces=gmsh.model.occ.getSurfaceLoops(original)
            check(len(loops)==1,'Outer STEP has internal shells already; unsupported by this prototype')
            outerloop=int(loops[0]);original_signature=body_signature(original)
            sample_points=np.vstack([core.vertices,core.triangles_center])
            print('Actual outer CAD independent boundary tessellation check:',len(sample_points),'samples',flush=True)
            actual_boundary=tessellated_outer_check(original,sample_points,folder)
            nonplanar=[int(t) for _,t in gmsh.model.getBoundary([(3,original)],oriented=False) if gmsh.model.getType(2,abs(t)).lower()!='plane']
            cad_patch_distances=[]
            for face in nonplanar:
                bounds=np.asarray(gmsh.model.occ.getBoundingBox(2,abs(face)),dtype=float)
                delta=np.maximum(np.maximum(bounds[:3]-sample_points,sample_points-bounds[3:]),0.)
                lower_bound=np.linalg.norm(delta,axis=1);near=lower_bound<=.5
                # A conservative CAD bounding box gives a rigorous distance
                # lower bound to the trimmed face. Project only points for
                # which that bound alone cannot establish the same clearance.
                if near.any():
                    projected,_=gmsh.model.getClosestPoint(2,abs(face),sample_points[near].ravel().tolist())
                    projected=np.asarray(projected,dtype=float).reshape(-1,3)
                    check(len(projected)==int(near.sum()),'Actual CAD nonplanar surface projection returned wrong sample count')
                    lower_bound[near]=np.linalg.norm(sample_points[near]-projected,axis=1)
                check(np.isfinite(lower_bound).all() and lower_bound.min()>.5,'Core actual nonplanar CAD surface clearance <=.5mm')
                cad_patch_distances.append({'face':int(abs(face)),'type':gmsh.model.getType(2,abs(face)),
                    'distance_lower_bound_mm':stats(lower_bound),'bounding_box_screened_samples':int((~near).sum()),
                    'underlying_surface_projected_samples':int(near.sum()),
                    'projection':'Conservative trimmed-face bounding-box lower bound; where <=0.5mm, project to underlying surface (also a lower bound to trimmed-face distance). Same >0.5mm gate for every core sample.'})
            report['actual_outer_CAD_core_check']={'all_samples_inside_sampled_actual_CAD_boundary':True,'sample_count':len(sample_points),
                'outer_CAD_vs_source_STL_volume_relative_change':float(outer_volume_change),'nonplanar_surface_clearances':cad_patch_distances,
                'actual_CAD_boundary_sampling':actual_boundary,
                'minimum_original_STL_clearance_mm':core_report['actual_bone_distance_mm']['min'],
                'scope':'All core vertices and triangle centers inside the independently tessellated actual supplied CAD boundary; each nonplanar underlying surface projected separately. This is a geometry sampling check, not an exact Boolean proof.',
                'ANSYS_or_FE_validated':False}
            dump(folder/'partition_report.json',report)
            print('Building planar core shell from',len(core.faces),'faces; outer faces',original_signature['boundary_faces'],flush=True)
            innerloop,inner_faces=add_faceted_shell(core)
            gmsh.model.occ.remove([(3,original)],recursive=False)
            cortex=gmsh.model.occ.addVolume([outerloop,innerloop]);cancellous=gmsh.model.occ.addVolume([innerloop])
            gmsh.model.occ.synchronize()
            cortex_sig=body_signature(cortex);core_sig=body_signature(cancellous)
            cface={t for _,t in gmsh.model.getBoundary([(3,cortex)],oriented=False)}
            kface={t for _,t in gmsh.model.getBoundary([(3,cancellous)],oriented=False)}
            relative=abs((cortex_sig['volume_mm3']+core_sig['volume_mm3'])/original_mass-1)
            check(cortex_sig['volume_mm3']>0 and core_sig['volume_mm3']>0,'Partition is not two positive solids')
            check(relative<1e-6,'Cortex+core does not preserve original CAD volume')
            check(cface&kface==kface and kface,'Generating OCC model does not share complete internal interface')
            check(abs(core_sig['volume_mm3']/core.volume-1)<1e-6,'Core CAD volume differs from closed core STL')
            combined=folder/'partition_two_solids.step';gmsh.write(str(combined))
            print('Combined two-solid STEP written',flush=True)
            report['cad_generation']={'original':original_signature,'cortical_outer_bone':cortex_sig,'cancellous_body_core':core_sig,
               'volume_sum_relative_error':relative,'shared_inner_face_tags':len(cface&kface),'all_inner_faces_shared':True,
               'global_boolean_used':False,'method':'retain outer surface loop, build inner planar shell, remove original volume nonrecursively, addVolume([outer,inner]) and addVolume([inner])',
               'outer_shell_preserved':True,'core_NURBS':False}
            dump(folder/'partition_report.json',report)
        finally:gmsh.finalize()
        report['step_reimport']=audit_partition_step(combined,original_mass,core_sig['volume_mm3'])
        rel=report['step_reimport']['volume_sum_relative_error']
        report['separate_step']={
           'cortical_outer_bone':extract_one_step(combined,folder/'cortical_outer_bone.step',cortex_sig['volume_mm3']),
           'cancellous_body_core':extract_one_step(combined,folder/'cancellous_body_core.step',core_sig['volume_mm3'])}
        report.update(state='passed',wall_seconds=time.time()-start,combined_step=str(combined),combined_step_sha256=sha(combined),
                      geometric_partition_only=True,patient_measured_cortical_thickness=False)
        dump(folder/'partition_report.json',report)
        dump(folder/'signatures.json',{'units':'RAS mm','bodies':report['step_reimport']['signatures'],'partition_scope':core_report['geometry_simplification']})
        print('PARTITION PASSED',json.dumps({'wall_seconds':report['wall_seconds'],'outer_volume':original_mass,'core_volume':core_sig['volume_mm3'],'outer_bone_volume':cortex_sig['volume_mm3'],'sum_relative_error':rel}),flush=True)
        return {'cortical':dict(report['separate_step']['cortical_outer_bone'],step_path=str(folder/'cortical_outer_bone.step')),
                'cancellous':dict(report['separate_step']['cancellous_body_core'],step_path=str(folder/'cancellous_body_core.step')),
                'cortical_step':str(folder/'cortical_outer_bone.step'),'cancellous_step':str(folder/'cancellous_body_core.step'),
                'combined_step':str(combined),'report':str(folder/'partition_report.json'),'signatures':str(folder/'signatures.json')}
    except Exception as exc:
        report.update(state='failed',wall_seconds=time.time()-start,error=str(exc),traceback=traceback.format_exc())
        dump(folder/'partition_report.json',report)
        raise


