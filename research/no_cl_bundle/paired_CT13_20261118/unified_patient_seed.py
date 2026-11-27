"""Patient CT geometry with exactly the frozen surrogate's research priors.

Patient bones/disc fields/anchors are never replaced by the reference anatomy.
Planar facet idealization and material/link constants match the reference family.
No measured patient cartilage or ligament material properties are inferred.
"""
from pathlib import Path
from collections import Counter
import copy, json, pickle, shutil, sys
import numpy as np
import trimesh
import run200 as fe
from disc_mesh import build_disc
from spinefe.bodyfit import boundary
from spinefe.ligament_priors import revised

def compact(points,faces):
    ids,inv=np.unique(np.asarray(faces,int),return_inverse=True)
    return points[ids],inv.reshape(-1,3)

def bounded_polynomial_endplates(anatomy):
    """Degree4 source-surface approximation; fixed geometry-error gates only."""
    from spinefe.components import evaluate,POWERS
    reports=[]
    for disc in anatomy['discs']:
        original=copy.deepcopy(disc)
        sample=build_disc(original,theta=96);validation=build_disc(original,theta=144)
        for side,key in [('top','top_nodes'),('bottom','bottom_nodes')]:
            field=original[side+'_surface'];points=sample['points'][sample[key]];check=validation['points'][validation[key]]
            center=np.asarray(field['center_xy']);radii=np.asarray(field['radii_xy'])
            uv=(points[:,:2]-center)/radii
            matrix=np.column_stack([uv[:,0]**i*uv[:,1]**j for i,j in POWERS])
            coefficient=np.linalg.lstsq(matrix,points[:,2],rcond=None)[0]
            fitted={'basis':'polynomial','degree':4,'center_xy':center.tolist(),'radii_xy':radii.tolist(),'coefficients':coefficient.tolist(),
                'source':'bounded fourth-degree approximation of this patient CT-derived endplate field; no ROM or proxy objective'}
            error=evaluate(fitted,check[:,:2])-check[:,2]
            report={'disc':disc['name'],'side':side,'rms_error_mm':float(np.sqrt(np.mean(error**2))),
                'maximum_absolute_error_mm':float(np.abs(error).max()),'validation_points':len(check),
                'rms_gate_mm':.1,'maximum_gate_mm':.3,'passed':bool(np.sqrt(np.mean(error**2))<=.1 and np.abs(error).max()<=.3)}
            fe.require(report['passed'],'Patient endplate smoothing exceeds fixed geometric approximation error gates: '+repr(report))
            disc[side+'_surface']=fitted;reports.append(report)
    return reports

def build(entry,out):
    source=Path(entry['source_mesh']);quality=fe.read(source/'quality.json')
    anatomy=fe.read(source/'anatomy.json');oldligs=fe.read(source/'ligament_geometry.json')
    from dhi_geometry import _field_from_plane
    for disc in anatomy['discs']:
        for side in ('bottom','top'):
            fe.require(side+'_plane' in disc,'Patient source lacks fitted endplate plane')
            disc[side+'_surface']=_field_from_plane(disc[side+'_plane'],disc)
    fe.write(out/'reference_planar_disc_anatomy.json',anatomy)
    endplate_fit=[]
    if entry.get('endplate_approximation')=='degree4_bounded':
        endplate_fit=bounded_polynomial_endplates(anatomy)
        fe.write(out/'endplate_approximation_quality.json',{'passed':True,'reports':endplate_fit,
            'policy':'same polynomial surface family as training, fitted only to own original endplates; no response/ROM/proxy fitting'})
        fe.write(out/'anatomy_for_FE.json',anatomy)
    archive=np.load(source/'mesh.npz',allow_pickle=False)
    origin=archive['ras_origin_mm'];oldras=archive['points']+origin
    arrays={k:archive[k] for k in ('cells',)}
    bones={};assets=out/'geometry';assets.mkdir(parents=True,exist_ok=True)
    for level in ('L3','L4','L5'):
        layout=quality['body_layout'][level];offset=layout['node_offset'];start=layout['element_offset']
        xyz=oldras[offset:offset+layout['nodes']]
        cells=arrays['cells'][start:start+layout['elements']]-offset
        skin=boundary(xyz,cells)
        closed=skin.copy();closed.remove_unreferenced_vertices()
        fe.require(closed.is_watertight and closed.is_volume and closed.body_count==1,level+' patient bone mesh is not one oriented solid')
        closed.export(assets/(level+'.stl'))
        bones[level]={**layout,'points':xyz,'cells':cells,'skin':skin}
    old={'anatomy':anatomy,'ras_origin_mm':origin,'bodies':bones,'ligament_geometry':oldligs}
    ligs=revised(old,{'ssl_engagement_angle_deg':3.})+[copy.deepcopy(l) for l in oldligs if l['type']=='CL']
    template=fe.geom.seed(fe.ROOT,24)
    prototypes={l['name']:l for l in template['links']}
    fe.require({l['name'] for l in ligs}==set(prototypes),'Patient bundle names do not match the frozen22-link prior')
    points=[];cells=[];materials=[];components=[];members={v:[] for v in bones};count=0
    def add(xyz):
        nonlocal count
        xyz=np.asarray(xyz,float);offset=count;points.append(xyz);count+=len(xyz);return offset
    reports={}
    for disc in anatomy['discs']:
        disc['endplate_thickness_mm']=.5
        block=build_disc(disc,theta=24);offset=add(block['points'])
        cells.append(block['cells']+offset);materials.append(block['materials'])
        members[disc['upper']].extend((block['top_nodes']+offset).tolist())
        members[disc['lower']].extend((block['bottom_nodes']+offset).tolist())
        components.append({'name':disc['name'],'kind':'disc','node_offset':offset,'node_count':len(block['points']),'element_count':len(block['cells'])})
        reports[disc['name']]=block['report']
    native=np.load(source/'contacts.npz',allow_pickle=False);contacts=[]
    for i,oldc in enumerate(quality['contacts']):
        if oldc['kind']!='facet':continue
        disc=next(d for d in anatomy['discs'] if oldc['name'].startswith(d['name']))
        from unified_geometry import native_facet
        actual={**oldc,'master_faces':native[f'master_{i}'],'slave_faces':native[f'slave_{i}']}
        block=native_facet(old,actual,out/'facet_preparation'/oldc['name'])
        normal=np.asarray(block['report']['frame_axes'])[:,2]
        lower,lf=compact(block['points'],block['top_faces']);lower=lower-.4*normal
        upper,uf=block['upper_target_points'],block['upper_target_faces']
        lo=add(lower);hi=add(upper)
        members[disc['lower']].extend(range(lo,lo+len(lower)))
        members[disc['upper']].extend(range(hi,hi+len(upper)))
        canonical=oldc['name']+'_cartilage'
        prototype=next(c for c in template['contacts'] if c['name']==canonical)
        gap=float(prototype['reference_surface_simplification']['neutral_gap_mm'])
        compliance={k:copy.deepcopy(v) for k,v in prototype['physical_compliance'].items() if k in ('kind','young_mpa','poisson','effective_normal_modulus_mpa','thickness_mm')}
        compliance.update(reference_initial_clearance_mm=gap,thickness_mm=.6,kind='fixed reference equivalent normal foundation; not segmented patient cartilage')
        contacts.append({'name':canonical,'kind':'frictionless','slave_faces':lf+lo,'master_faces':uf+hi,
            'slave_material':None,'master_material':None,'pinball_mm':2.,'normal_tolerance_mm':.01,
            'normal_stiffness_mpa_per_mm':125.,'foundation_thickness_mm':.6,'contact_algorithm':'penalty',
            'detection_method':'gauss','numeric_stiffness_update':1,'physical_compliance':compliance})
        components.append({'name':canonical,'kind':'facet_cartilage','node_offset':lo,'node_count':len(lower),'element_count':0})
    fe.require(len(contacts)==4,'Patient must have four independently located facet footprints')
    from unified_geometry import load_patch
    body=bones['L3'];v=anatomy['vertebrae']['L3'];skin=body['skin'].copy();skin.remove_unreferenced_vertices()
    loadxyz,loadtri,load_audit=load_patch(skin,v,out/'load_preparation');loadarea=load_audit['area_mm2']
    fe.require(len(loadtri)>20 and loadarea>20,'Patient L3 superior B-spline load surface is insufficient')
    lo=add(loadxyz);load_faces=loadtri+lo;members['L3'].extend(range(lo,lo+len(loadxyz)))
    pilots={};markers={}
    for level,v in anatomy['vertebrae'].items():
        center=np.asarray(v['centroid']);pilots[level]=add(center[None,:])
        lo=add(center+np.vstack([np.eye(3)*10,-np.eye(3)*10]));markers[level]=np.arange(lo,lo+6);members[level].extend(markers[level].tolist())
    links=[]
    for lig in ligs:
        xyz=np.asarray(lig['anchors_ras_mm']);lo=add(xyz)
        for j,level in enumerate(lig['levels']):members[level].append(lo+j)
        prototype=prototypes[lig['name']]
        record={k:copy.deepcopy(prototype[k]) for k in ('name','type','kind','disc','young_mpa','area_mm2','tension_only','generalized_stiffness_n_per_mm','solver_law','original_E_area_retained_for_provenance_only','k_prior') if k in prototype}
        record.update(nodes=[lo,lo+1],anchor_source='this patient CT-derived anatomical heuristic; unchanged frozen material/area prior')
        links.append(record)
    shifts={v:0. for v in bones}
    report={'source':str(source),'source_anatomy_sha256':fe.sha(source/'anatomy.json'),
        'source_mesh_sha256':fe.sha(source/'mesh.npz'),'source_contacts_sha256':fe.sha(source/'contacts.npz'),
        'original_CT_bone_shifts_z_mm':shifts,'DHI_morph':{'bone_translation_z_mm':shifts,'scope':'identity; actual patient neutral anatomy, no DHI fit or reference-bone substitution'},
        'actual_loading_face':{'source':'own CT superior B-spline; reference selection and filling algorithm',
            'triangles':len(loadtri),'area_mm2':loadarea,'audit':load_audit,
            'resultant_compression_n':500,'load_application':'area-weighted nodes on the full selected superior surface; moment about upper rigid pilot'},
        'geometry':reports,'components':components,'patient_CT_case':entry['case_id'],
        'DHI_measurement_vs_geometry_policy':'measured DHI is predictor input; CT geometry is independently rebuilt without forcing it to reference dimensions',
        'fixed_prior_template_sha256':fe.sha(fe.ROOT/'assets/reference_full_t4.pkl'),
        'bounded_endplate_approximation':endplate_fit,
        'patient_specific_bone_shapes':True,'same_frozen_material_and_link_constants':True,
        'same_reference_native_upper_facet_and_load_patch_pipeline':True,
        'same_reference_disc_surface_mode':'planes; no smoothing fit to ROM or surrogate',
        'scope':'rigid patient bones; idealized inferred discs, planar facets and heuristic ligament links; not measured patient soft tissues'}
    model={'points':np.vstack(points)-origin,'cells':np.vstack(cells),'materials':np.concatenate(materials),'fixed':[],
        'load_faces':load_faces,'load_material':None,'links':links,'ties':[],'contacts':contacts,
        'rigid_bodies':[{'name':level,'pilot_node':pilots[level],'nodes':np.unique(members[level]).astype(int)} for level in bones],
        'fixed_rigid_bodies':['L5'],'load_rigid_body':'L3','marker_nodes':markers,'ras_origin_mm':origin,
        'geometry_report':report,'anatomy':anatomy,'components':components}
    model=fe.analysis.fe.planar_facets(model,target_scale=2.)
    from rom108_capsular_gauge import install
    model=install(model,6.54)
    model=fe.geom.calibrate_level(model,1.)
    model=fe.analysis.fe.quadratic.elevate(model)
    fe.require(fe.analysis.fe.quadratic.jacobian_check(model,np.zeros_like(model['points']))['passed'],'Patient quadratic mesh fails reference-J check')
    return model

def presentation(model,out):
    if (out/'model_preview.png').exists():return
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import meshio
    origin=model['ras_origin_mm'];xyz=model['points']+origin
    meshio.write(out/'geometry/L3_L5_disc_mesh.vtu',meshio.Mesh(xyz,[('tetra10',model['quadratic_cells'])],cell_data={'material':[model['materials']]}))
    fig=plt.figure(figsize=(10,6));ax=fig.add_subplot(111,projection='3d')
    clouds=[]
    for level in ('L3','L4','L5'):
        skin=trimesh.load(out/'geometry'/(level+'.stl'),force='mesh');clouds.append(skin.vertices)
        ax.add_collection3d(Poly3DCollection(skin.triangles,facecolor='#c9cbd1',edgecolor='none',alpha=.25,rasterized=True))
    for disc,color in zip(model['anatomy']['discs'],('#407bb5','#3b9a8f')):
        component=next(c for c in model['components'] if c['name']==disc['name']);lo=component['node_offset'];hi=lo+component['node_count']
        cells=model['cells'][np.all((model['cells']>=lo)&(model['cells']<hi),axis=1)]
        skin=boundary(xyz,cells);ax.add_collection3d(Poly3DCollection(skin.triangles,facecolor=color,edgecolor='none',alpha=.85,rasterized=True))
    for link in model['links']:
        p=xyz[link['nodes']];ax.plot(*p.T,color='#b64b48',linewidth=1.2)
    allpoints=np.vstack(clouds);center=(allpoints.max(0)+allpoints.min(0))/2;half=(allpoints.max(0)-allpoints.min(0)).max()/2
    ax.set_xlim(center[0]-half,center[0]+half);ax.set_ylim(center[1]-half,center[1]+half);ax.set_zlim(center[2]-half,center[2]+half)
    ax.set_box_aspect((1,1,1));ax.view_init(16,-64);ax.set_xlabel('RAS X [mm]');ax.set_ylabel('RAS Y [mm]');ax.set_zlabel('RAS Z [mm]')
    ax.set_title(f'Patient CT {model["geometry_report"]["patient_CT_case"]}: own bones, rebuilt discs and links')
    fig.tight_layout();fig.savefig(out/'model_preview.png',dpi=150);plt.close(fig)

def prepare_source(entry,out):
    out=Path(out)
    # Same geometric descriptor, evaluated on the patient's actual fitted
    # surface basis. The frozen training extractor supports polynomials only.
    if not getattr(fe.bulge,'external_surface_evaluator_installed',False):
        from spinefe.components import evaluate
        original=fe.bulge.surface_height
        def surface_height(field,xy):
            if field.get('basis')=='polynomial':return original(field,xy)
            xy=np.asarray(xy,float)
            return evaluate(field,xy.reshape(-1,2)).reshape(xy.shape[:-1])
        fe.bulge.surface_height=surface_height
        fe.bulge.external_surface_evaluator_installed=True
        original_centers=fe.field.fields.centers
        def centers(disc,origin):
            if all(disc[side+'_surface'].get('basis')=='polynomial' for side in ('top','bottom')):
                return original_centers(disc,origin)
            xy=np.asarray(disc['center_xy'],float)
            return [np.r_[xy,float(surface_height(disc[side+'_surface'],xy[None,:])[0])]-origin for side in ('top','bottom')]
        fe.field.fields.centers=centers
    if (out/'research_model.pkl').exists():
        with (out/'research_model.pkl').open('rb') as f:model=pickle.load(f)
        presentation(model,out)
        base=out.parent/'linear_base'
        if (base/'manifest.json').exists():shutil.copy2(out/'model_preview.png',base/'model_preview.png')
        return
    out.mkdir(parents=True,exist_ok=True)
    print(entry['group_id']+' independent patient CT geometry',flush=True)
    model=build(entry,out)
    # The review receives the patient assets, never the training patient's bones.
    review_root=out/'review_assets';(review_root/'assets').mkdir(parents=True,exist_ok=True)
    for level in ('L3','L4','L5'):shutil.copy2(out/'geometry'/(level+'.stl'),review_root/'assets'/(level+'.stl'))
    geometry=fe.geometry_review.review(review_root,model)
    fe.write(out/'geometry_review.json',geometry)
    fe.require(geometry['passed'],'Patient neutral geometry/contact review failed')
    fe.write(out/'geometry_report.json',model['geometry_report'])
    fe.write(out/'initial_mesh_quality.json',fe.analysis.fe.quadratic.jacobian_check(model,np.zeros_like(model['points'])))
    protocol=fe.analysis.protocol(fe.ROOT,model,'validation',['extension']);protocol['solve_neutral_equilibrium']=False
    fe.analysis.export(model,protocol,out/'FE')
    with (out/'research_model.pkl').open('wb') as f:pickle.dump(model,f,protocol=5)
    presentation(model,out)
    fe.write(out/'patient_geometry_provenance.json',{'case_id':entry['case_id'],'source_mesh':entry['source_mesh'],
        'source_anatomy_sha256':fe.sha(Path(entry['source_mesh'])/'anatomy.json'),
        'source_mesh_sha256':fe.sha(Path(entry['source_mesh'])/'mesh.npz'),
        'model_sha256':fe.sha(out/'research_model.pkl'),'reference_patient_bones_reused':False,
        'analysis_role':entry['analysis_role'],'model_refitted':False})
