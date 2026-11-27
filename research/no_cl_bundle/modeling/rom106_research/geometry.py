"""Explicit research simplification: rigid bones, conformal discs, joint pads.

The patient-facing CAD mode is not changed. Bones retain their measured shape
for contact/landmarks but cannot provide bone stresses in this FE mode.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

APP = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def _compact(points, faces):
    ids, inverse=np.unique(np.asarray(faces,int),return_inverse=True)
    return np.asarray(points)[ids], inverse.reshape(-1,3)


def actual_loading_patch(source):
    """Read only the true exported superior B-spline boundary of L3."""
    import gmsh
    source=Path(source)
    latest=json.loads((source/'latest_ansys_export.json').read_text(encoding='utf-8'))
    require(latest.get('status')=='passed','Export and verify the ANSYS assembly first')
    package=Path(latest['package']);path=package/'parts/L3/cortical_outer_bone.step'
    require(path.is_file(),'Missing audited L3 cortical outer STEP')
    require(not gmsh.isInitialized(),'An existing Gmsh session must not be disturbed')
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.Terminal',0);gmsh.option.setNumber('General.NumThreads',2)
        gmsh.option.setString('Geometry.OCCTargetUnit','MM')
        gmsh.model.occ.importShapes(str(path));gmsh.model.occ.synchronize()
        volumes=gmsh.model.getEntities(3);require(len(volumes)==1,'L3 outer is not one solid')
        owned={abs(t) for dim,t in gmsh.model.getBoundary(volumes,oriented=False) if dim==2}
        patches=[t for t in owned if 'spline' in gmsh.model.getType(2,t).lower()]
        require(len(patches)==1,'L3 outer does not own one unique superior B-spline load face')
        face=patches[0];area=gmsh.model.occ.getMass(2,face)
        gmsh.model.setVisibility(gmsh.model.getEntities(),0)
        gmsh.model.setVisibility([(2,face)],1,recursive=True)
        gmsh.option.setNumber('Mesh.MeshOnlyVisible',1)
        gmsh.option.setNumber('Mesh.MeshSizeMin',.4);gmsh.option.setNumber('Mesh.MeshSizeMax',.7)
        gmsh.model.mesh.generate(2)
        tags,xyz,_=gmsh.model.mesh.getNodes();order=np.argsort(tags)
        types,_,conn=gmsh.model.mesh.getElements(2,face)
        require(list(types)==[2],'Load patch must have triangle surface elements')
        faces=order[np.searchsorted(np.asarray(tags)[order],conn[0])].reshape(-1,3)
        xyz,faces=_compact(np.asarray(xyz).reshape(-1,3),faces)
        cross=np.cross(xyz[faces[:,1]]-xyz[faces[:,0]],xyz[faces[:,2]]-xyz[faces[:,0]])
        if cross[:,2].sum()<0:faces=faces[:,[0,2,1]]
        numerical=np.linalg.norm(cross,axis=1).sum()/2
        require(abs(numerical/area-1)<.005,'Actual patch tessellation area error >0.5%')
        return xyz,faces,{'source_STEP':str(path),'source_STEP_sha256':sha(path),
                          'area_mm2':float(area),'tessellation_area_mm2':float(numerical),
                          'true_superior_Bspline_face':True}
    finally:gmsh.finalize()


def build(source, *, verified_geometry_cache=None, mesh_options=None,
          anatomy=None, bone_transforms=None, ligament_geometry=None,
          facet_mode='legacy',facet_size_mm=.65,collision_tolerance_mm=0.,
          facet_subdivisions=0,facet_cache=None,facet_representation='volume',
          facet_young_mpa=35.,facet_poisson=.4,
          facet_clearance_mm=0.,foundation_thickness_mm=None):
    """Build, with no writes. Source must already have a complete auxiliary mesh.

    A separately audited cache may supply the actual loading patch. Otherwise
    callers must first export and audit the B-spline patch; a z-band selection
    is intentionally not substituted here.
    """
    import pickle
    from disc_mesh import build_disc
    source=Path(source)
    if str(APP) not in sys.path:sys.path.insert(0,str(APP))
    from spinefe.bodyfit import load
    old=load(source/'mesh')
    reference=json.loads((source/'anatomy.json').read_text(encoding='utf-8'))
    anatomy=anatomy or reference
    old_ras=old['points']+old['ras_origin_mm']
    origin=np.asarray(old['ras_origin_mm'])
    if verified_geometry_cache is not None:
        cached=pickle.load(Path(verified_geometry_cache).open('rb'))
        require('geometry_preparation' in cached and len(cached['load_faces'])>0,
                'Loading face cache lacks its geometry audit')
        require(cached['anatomy']==reference,'Loading-face cache is not for this source anatomy')
        cached_ras=cached['points']+cached['ras_origin_mm']
        load_xyz,load_tri=_compact(cached_ras,cached['load_faces'])
        load_report={'audited_cache':str(verified_geometry_cache),'sha256':sha(verified_geometry_cache)}
    else:
        load_xyz,load_tri,load_report=actual_loading_patch(source)
    shifts={level:np.zeros(3) for level in ('L3','L4','L5')}
    if bone_transforms:
        for level,transform in bone_transforms.items():
            if isinstance(transform,dict):transform=transform.get('matrix4_ras_mm',transform.get('translation_ras_mm'))
            array=np.asarray(transform,float)
            shifts[level]=array[:3,3] if array.shape==(4,4) else array
            require(shifts[level].shape==(3,) and np.allclose(shifts[level][:2],0),
                    'This prototype accepts only declared RAS-z bone translations')
    # Volume pads follow actual bone poses. A foundation instead defines a
    # fixed baseline equivalent layer: transport it rather than refit the gap.
    require(facet_mode in ('legacy','conformal_upper','native_upper'),'Unknown facet geometry mode')
    require(facet_representation in ('volume','foundation'),'Unknown facet representation')
    foundation=facet_representation=='foundation'
    pad_shifts={level:np.zeros(3) for level in shifts} if foundation else shifts
    if facet_mode=='legacy' and not foundation:
        for disc in anatomy['discs']:
            require(np.allclose(shifts[disc['upper']],shifts[disc['lower']]),
                    'DHI variant requires rebuilt facet pads/collision audit before FE')
    facet_report=None;pad_blocks=[]
    if facet_mode=='native_upper':
        if facet_cache:
            require(foundation or all(np.allclose(t,0) for t in shifts.values()),'Own baseline cache cannot be used after a pose change')
            rebuilt=pickle.load(Path(facet_cache).open('rb'));rr=rebuilt['report']
            require(Path(rr['source']).resolve()==source.resolve() and rr['passed'] is True,
                    'Facet cache belongs to another source or failed reconstruction')
            require(rr['original_facets_quality_sha256']==sha(source/'mesh_base/quality.json') and
                    rr['original_facets_connectivity_sha256']==sha(source/'mesh_base/contacts.npz'),
                    'Source facet provenance changed since cache creation')
            require(rr['upper_subdivisions_explicit']==facet_subdivisions and
                    rr['collision_tolerance_mm_explicit']<=collision_tolerance_mm+1e-12,
                    'Facet cache refinement or declared bone collision tolerance mismatch')
            if foundation:
                cached_shifts=rr.get('bone_translations_ras_mm',{})
                require(set(cached_shifts)==set(shifts) and
                        all(np.allclose(t,0,atol=1e-12,rtol=0) for t in cached_shifts.values()),
                        'Foundation cache must describe the untransformed baseline source pose')
        else:
            from facet_rebuild import rebuild_native_facets
            rebuilt=rebuild_native_facets(source,old,pad_shifts,upper_subdivisions=facet_subdivisions,
                                          collision_tolerance_mm=collision_tolerance_mm)
        facet_report=rebuilt['report'];pad_blocks=rebuilt['pads']
    elif facet_mode=='conformal_upper':
        from facet_rebuild import rebuild_facets
        rebuilt=rebuild_facets(source,old,pad_shifts,size=facet_size_mm,
                               collision_tolerance_mm=collision_tolerance_mm,upper_bone_faces=True)
        facet_report=rebuilt['report'];pad_blocks=rebuilt['pads']
    else:
        for name,body in old['bodies'].items():
            if body['kind']!='facet_cartilage':continue
            disc=next(d for d in anatomy['discs'] if d['name']==body['disc'])
            bottom=next(c for c in old['contacts'] if c['slave_body']==name and c['kind']=='bonded')
            upper=next(c for c in old['contacts'] if c['slave_body']==name and c['kind']=='no_separation')
            xyz,tri=_compact(old_ras,upper['master_faces'])
            pad_blocks.append({'name':name,'disc':disc['name'],'lower':disc['lower'],'upper':disc['upper'],
                'points':body['points']+pad_shifts[disc['lower']],'cells':body['cells'],
                'bottom_faces':np.asarray(bottom['slave_faces'])-body['node_offset'],
                'top_faces':np.asarray(upper['slave_faces'])-body['node_offset'],
                'upper_target_points':xyz+pad_shifts[disc['upper']],'upper_target_faces':tri,
                'report':{'shape':'legacy nonconformal inferred-gap pad; dense upper-face penetration approximately .04-.06mm in case02, not a zero-gap interface',
                          'initial_vertex_gap_p95_mm':upper['gap_p95_mm']}})
    if foundation:
        from facet_rebuild import audit_posterior_collision
        actual_collision=audit_posterior_collision(old,shifts,tolerance_mm=collision_tolerance_mm)
        require(actual_collision['passed'],'Actual transformed posterior bone penetration exceeds the declared geometry tolerance')
        facet_report={**(facet_report or {}),
            'foundation_layer_reference':'fixed untransformed source/mesh baseline; footprint, inferred thickness and clearance are not refitted for DHI variants',
            'actual_pose_bone_translations_ras_mm':{k:v.tolist() for k,v in shifts.items()},
            'actual_pose_posterior_bone_collision':actual_collision,
            'raw_bone_penetration_not_removed':True,
            'foundation_slave_transport':'baseline layer surface + lower-host rigid translation',
            'foundation_target_transport':'baseline actual upper-bone patch + upper-host rigid translation'}
    points=[];cells=[];materials=[];count=0
    members={level:[] for level in shifts};components=[];contacts=[];reports={}
    def add(xyz, conn=None, mid=None):
        nonlocal count
        xyz=np.asarray(xyz,float);offset=count;points.append(xyz);count+=len(xyz)
        if conn is not None:
            cells.append(np.asarray(conn,int)+offset)
            materials.append(np.full(len(conn),mid,int) if np.isscalar(mid) else np.asarray(mid,int))
        return offset
    for disc in anatomy['discs']:
        block=build_disc(disc,**(mesh_options or {}))
        off=add(block['points'],block['cells'],block['materials'])
        members[disc['lower']].extend((block['bottom_nodes']+off).tolist())
        members[disc['upper']].extend((block['top_nodes']+off).tolist())
        components.append({'name':disc['name'],'kind':'disc','node_offset':off,
                           'node_count':len(block['points']),'element_count':len(block['cells'])})
        reports[disc['name']]=block['report']
    for body in pad_blocks:
        name=body['name']
        local_bottom=np.asarray(body['bottom_faces']);local_upper=np.asarray(body['top_faces'])
        require(not np.intersect1d(local_bottom,local_upper).size,name+': upper/lower pad nodes overlap')
        if facet_representation=='volume':
            off=add(body['points'],body['cells'],7)
            slave_faces=local_upper+off
            members[body['lower']].extend((np.unique(local_bottom)+off).tolist())
        else:
            slave_xyz,slave_tri=_compact(body['points'],local_upper)
            require(np.isfinite(facet_clearance_mm) and facet_clearance_mm>=0,'Negative or nonfinite idealized joint clearance is forbidden')
            if 'frame_axes' in body['report']:
                normal=np.asarray(body['report']['frame_axes'],float)[:,2]
            else:
                t=np.asarray(body['points'])[local_upper]
                normal=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]).sum(0)
                normal/=np.linalg.norm(normal)
            require(np.isfinite(normal).all() and abs(np.linalg.norm(normal)-1)<1e-10,
                    name+': invalid baseline equivalent-layer frame normal')
            if facet_clearance_mm:
                # Declared reference-joint idealization; no automatic CNOF or
                # source bone adjustment. Apply once in the baseline frame,
                # then transport this same layer surface with the lower bone.
                slave_xyz=slave_xyz-normal*facet_clearance_mm
            if np.any(shifts[body['lower']]!=0):
                slave_xyz=slave_xyz+shifts[body['lower']]
            off=add(slave_xyz);slave_faces=slave_tri+off
            members[body['lower']].extend(range(off,off+len(slave_xyz)))
        xyz,tri=body['upper_target_points'],body['upper_target_faces']
        if foundation and np.any(shifts[body['upper']]!=0):
            xyz=np.asarray(xyz)+shifts[body['upper']]
        target=add(xyz);members[body['upper']].extend(range(target,target+len(xyz)))
        # Normals are preserved from real, positive-volume bone tetrahedra.
        vertices=body['points'][body['cells']]
        volume=np.linalg.det(np.stack([vertices[:,1]-vertices[:,0],vertices[:,2]-vertices[:,0],
                                      vertices[:,3]-vertices[:,0]],axis=-1))/6
        require(volume.min()>0,name+': invalid retained cartilage reference mesh')
        contact={'name':name,'kind':'frictionless','slave_faces':slave_faces,
                 'master_faces':tri+target,'slave_material':7 if facet_representation=='volume' else None,
                 'master_material':None,'pinball_mm':2.,'normal_tolerance_mm':.01}
        if facet_representation=='volume':contact['normal_stiffness_factor']=1.
        else:
            triangle=np.asarray(body['points'])[local_upper]
            area=float(np.linalg.norm(np.cross(triangle[:,1]-triangle[:,0],triangle[:,2]-triangle[:,0]),axis=1).sum()/2)
            inferred=float(volume.sum()/area)
            thickness=float(foundation_thickness_mm) if foundation_thickness_mm is not None else inferred
            require(thickness>.05 and facet_young_mpa>0 and -1<facet_poisson<.5,'Invalid physical foundation parameters')
            modulus=facet_young_mpa*(1-facet_poisson)/((1+facet_poisson)*(1-2*facet_poisson))
            relative=shifts[body['upper']]-shifts[body['lower']]
            nominal_gap_change=float(relative@normal)
            contact.update(normal_stiffness_mpa_per_mm=modulus/thickness,foundation_thickness_mm=thickness,
                contact_algorithm='penalty',physical_compliance={
                    'kind':'linear elastic normal foundation; unilateral compression only',
                    'young_mpa':facet_young_mpa,'poisson':facet_poisson,
                    'effective_normal_modulus_mpa':modulus,
                    'modulus_assumption':'oedometric constrained-compression modulus, an explicit upper-bound equivalent-layer assumption',
                    'thickness_mm':thickness,'thickness_source':'fixed baseline reference pad volume / actual top area, or explicit fixed override; not segmented cartilage',
                    'inferred_gap_layer_mean_thickness_mm':inferred,
                    'declared_thickness_override_mm':foundation_thickness_mm,
                    'initial_gap_mm':float(facet_clearance_mm)+nominal_gap_change,
                    'initial_gap_value_scope':'nominal gap along fixed baseline facet-frame normal; spatially varying actual contact gaps come from transported surfaces',
                    'reference_initial_clearance_mm':float(facet_clearance_mm),
                    'reference_facet_frame_normal_ras':normal.tolist(),
                    'nominal_gap_change_mm':nominal_gap_change,
                    'slave_lower_host_translation_ras_mm':shifts[body['lower']].tolist(),
                    'target_upper_host_translation_ras_mm':shifts[body['upper']].tolist(),
                    'initial_gap_policy':'fixed baseline equivalent layer/clearance; slave follows lower bone and target follows upper bone; relative motion changes actual gap without re-zeroing, offset or footprint/thickness refit',
                    'tangential_response':'frictionless; no shear foundation',
                    'cartilage_volume_stress_available':False,
                    'penetration_meaning':'physical compression of equivalent layer, not a numerical hard-contact penetration error'})
        contacts.append(contact)
        components.append({'name':name,'kind':'facet_cartilage','node_offset':off,
                           'node_count':len(body['points']) if facet_representation=='volume' else len(slave_xyz),
                           'element_count':len(body['cells']) if facet_representation=='volume' else 0,
                           'representation':facet_representation})
        reports[name]={**body['report'],'nodes':len(body['points']),'elements':len(body['cells']),
                       'volume_mm3':float(volume.sum()),'minimum_tet_volume_mm3':float(volume.min()),
                       'lower':'rigid bonded to '+body['lower'],'upper':'frictionless open/close to '+body['upper']}
        if foundation:
            reports[name].update(reference_pad_mesh_scope='baseline inference only; its volume tetrahedra are not active FE elements',
                equivalent_layer_surface_status='virtual layer follows lower rigid bone; it may lie inside source bone and is not claimed to be patient-native cartilage',
                actual_cartilage_volume_mesh_included=False,
                foundation_transport=contact['physical_compliance'])
    xyz,tri=load_xyz,load_tri
    off=add(xyz+shifts['L3']);load_faces=tri+off;members['L3'].extend(range(off,off+len(xyz)))
    # Distinct noncoplanar marker nodes support a rotation-matrix ROM check.
    pilot_ids={};marker_ids={}
    for level,v in anatomy['vertebrae'].items():
        center=np.asarray(v['centroid'],float)
        off=add(center[None,:]);pilot_ids[level]=off
        marker=np.vstack([np.eye(3)*10,-np.eye(3)*10])+center
        off=add(marker);marker_ids[level]=np.arange(off,off+6)
        members[level].extend(marker_ids[level].tolist())
    ligs=ligament_geometry
    if ligs is None:ligs=json.loads((source/'ligaments/solids.json').read_text(encoding='utf-8'))
    counts=Counter((lig['disc'],lig['type']) for lig in ligs)
    # E: Choi 2016; A: separate Cho 2024 prior. LF E/A is separately
    # taken from Wei 2021 Table 1; its disc law is not adopted here.
    young={'ALL':20.,'PLL':20.,'CL':32.9,'ITL':58.7,'ISL':11.6,'SSL':15.,'LF':15.}
    total_area={'ALL':63.7,'PLL':20.,'CL':60.,'ITL':3.6,'ISL':40.,'SSL':30.,'LF':40.}
    links=[]
    for lig in ligs:
        kind=lig['type'];anchors=np.asarray(lig['anchors_ras_mm'],float).copy()
        # Source anchors are only surface landmarks; solid envelopes are not reused.
        if ligament_geometry is None:
            anchors+=np.asarray([shifts[level] for level in lig['levels']])
        off=add(anchors)
        for index,level in enumerate(lig['levels']):members[level].append(off+index)
        links.append({'name':lig['name'],'type':kind,'kind':'ligament','disc':lig['disc'],
                      'nodes':[off,off+1],'young_mpa':young[kind],
                      'area_mm2':total_area[kind]/counts[(lig['disc'],kind)],'tension_only':True,
                      'area_policy':'total type area per level divided equally across registered bundles',
                      'anchor_source':'heuristic surface landmarks; review required',
                      'LF_parameter_source':'https://doi.org/10.3390/app112110486' if kind=='LF' else None})
    points=np.vstack(points);points-=origin
    rigid=[{'name':level,'pilot_node':pilot_ids[level],
            'nodes':np.unique(members[level]).astype(int)} for level in shifts]
    report={'source':str(source),'source_anatomy_sha256':sha(source/'anatomy.json'),
            'reference_mesh_sha256':sha(source/'mesh/mesh.npz'),
            'current_pose_bone_translations_ras_mm':{k:v.tolist() for k,v in shifts.items()},
            'actual_loading_face':load_report,
            'simplifications':['rigid vertebrae; bone stress unavailable',
                'homogeneous linear AF without explicit collagen fibers (Choi-style prior)',
                'unstrained tension-only straight links; no solid ligament attachment claim',
                'existing inferred-gap cartilage pads, lower bonded and upper free opening contact'],
            'components':components,'geometry':reports,'ligament_bundles':len(links),
            'facet_mode':facet_mode,'facet_representation':facet_representation,'facet_rebuild_report':facet_report,
            'area_totals_per_level':total_area,'LF_prior_status':'Wei 2021 Table1 E15MPa/A40mm2 total; separate ligament prior',
            'original_production_CAD_modified':False,'ROM_validated':False}
    model={'points':points,'cells':np.vstack(cells),'materials':np.concatenate(materials),'fixed':[],
           'load_faces':load_faces,'load_material':None,'links':links,'ties':[],
           'contacts':contacts,'rigid_bodies':rigid,'fixed_rigid_bodies':['L5'],'load_rigid_body':'L3',
           'marker_nodes':marker_ids,'ras_origin_mm':origin,'geometry_report':report,
           'anatomy':anatomy,'components':components}
    return model


def literature_protocol():
    loads={name:{'force_n':[0,0,0],'moment_nmm':moment} for name,moment in {
        'flexion':[-10000,0,0],'extension':[10000,0,0],
        'left_bending':[0,-10000,0],'right_bending':[0,10000,0],
        'left_rotation':[0,0,10000],'right_rotation':[0,0,-10000]}.items()}
    return {'name':'composite literature-prior rigid-bone prototype; not an exact paper reproduction',
            'references':{'material_method':'https://doi.org/10.3340/jkns.2016.59.2.91',
                          'ligament_area_prior':'https://doi.org/10.14245/ns.2347216.608',
                          'LF_prior':'https://doi.org/10.3390/app112110486',
                          'ROM_reference':'https://pubmed.ncbi.nlm.nih.gov/2603060/'},
            'materials':{3:{'young_mpa':2.,'poisson':.45,'mixed_u_p':True},
                         4:{'young_mpa':1.,'poisson':.499,'mixed_u_p':True},
                         5:{'young_mpa':24.,'poisson':.4,'mixed_u_p':False},
                         7:{'young_mpa':10.,'poisson':.4,'mixed_u_p':False}},
            'facet_cartilage_material_status':'E10MPa/nu.4 exploratory retained prior; not given by Choi table',
            'loads':loads,'load_method':'rigid_surface_wrench','require_frictionless_contact':True,
            'link_policy':{'ligament_count':22,'allow_capsular_links':True,
                           'allowed_ligament_types':['ALL','PLL','LF','CL','ISL','SSL','ITL']},
            'solver_controls':{'large_deflection':False,'initial_substeps':10,
                               'maximum_substeps':200,'minimum_substeps':1,
                               'cores':4,'memory_mb':6500,'timeout_seconds':1800}}
