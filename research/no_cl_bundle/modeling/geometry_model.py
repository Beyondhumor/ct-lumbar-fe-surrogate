"""DHI-only reference morph: rigid bone translation and regenerated two-disc FE.

The clinical measurements parameterize a surrogate of one reference geometry.
They are not represented as newly registered patient-specific 3D landmarks.
"""
from pathlib import Path
import copy,pickle,json
import numpy as np
import rom108_engine as fe
from disc_mesh import build_disc
from dhi_geometry import make_variant

DISCS=('L3_L4','L4_L5')
BASE_MEASURE={'L3_L4':{'a':10.,'c':8.,'n':35.,'o':35.},'L4_L5':{'a':12.,'c':8.,'n':34.,'o':34.}}

def dhi(values):
    assert set(values)=={'a','c','n','o'},'Each disc requires a,c,n,o in mm'
    v={k:float(x) for k,x in values.items()}
    if not all(np.isfinite(x) and x>0 for x in v.values()):raise ValueError('DHI measurements must be positive finite millimetres')
    result=(v['a']+v['c'])/(v['n']+v['o'])
    if not 0<result<1:raise ValueError('DHI ratio must be between 0 and 1; enter lengths, not a percentage')
    return result

def remesh(model,theta):
    """Rebuild both disjoint contiguous disc blocks, preserve all bone landmarks."""
    m=copy.deepcopy(model);blocks=[c for c in m['components'] if c['kind']=='disc']
    assert [c['name'] for c in blocks]==list(DISCS)
    prefix=0
    for c in blocks:assert c['node_offset']==prefix;prefix+=c['node_count']
    assert np.max(m['cells'])<prefix
    points=[];cells=[];materials=[];new=[];offset=0
    for disc in m['anatomy']['discs']:
        b=build_disc(disc,theta=int(theta));points.append(b['points']-m['ras_origin_mm'])
        cells.append(b['cells']+offset);materials.append(b['materials']);new.append((disc,b,offset))
        offset+=len(b['points']);m['geometry_report']['geometry'][disc['name']]=b['report']
    delta=offset-prefix
    def mapping(ids):
        ids=np.asarray(ids,int);assert np.all(ids>=prefix),'Only non-disc point IDs may be shifted'
        return ids+delta
    m['points']=np.vstack([*points,m['points'][prefix:]])
    m['cells']=np.vstack(cells);m['materials']=np.concatenate(materials)
    for body in m['rigid_bodies']:
        ids=np.asarray(body['nodes']);keep=mapping(ids[ids>=prefix]);boundary=[]
        for d,b,o in new:
            if body['name']==d['upper']:boundary.extend((b['top_nodes']+o).tolist())
            if body['name']==d['lower']:boundary.extend((b['bottom_nodes']+o).tolist())
        body['nodes']=np.r_[keep,boundary].astype(int);body['pilot_node']=int(mapping([body['pilot_node']])[0])
    for link in m['links']:link['nodes']=mapping(link['nodes']).tolist()
    for c in m['contacts']:
        for k in ['slave_faces','master_faces']:c[k]=mapping(c[k])
        if 'target_pilot_node' in c:c['target_pilot_node']=int(mapping([c['target_pilot_node']])[0])
    m['load_faces']=mapping(m['load_faces']);m['marker_nodes']={k:mapping(v) for k,v in m['marker_nodes'].items()}
    for c in m['components']:
        if c['kind']=='disc':
            _,b,o=next(x for x in new if x[0]['name']==c['name'])
            c.update(node_offset=o,node_count=len(b['points']),element_count=len(b['cells']))
        else:c['node_offset']+=delta
    return m

def seed(root,theta=24):
    root=Path(root);m=pickle.load((root/'assets/reference_full_t4.pkl').open('rb'))
    for d in m['anatomy']['discs']:d['endplate_thickness_mm']=.5
    m=remesh(m,theta)
    m=fe.planar_facets(m,target_scale=2.)
    m=fe.configure(m,cl_stiffness=36.)
    from rom108_capsular_gauge import install
    m=install(m,6.54)
    for l in m['links']:
        if l['type']=='ALL':l['young_mpa']=80.
        if l['type'] in ('PLL','LF','ISL','SSL'):l['young_mpa']*=.25
    for c in m['contacts']:
        c['foundation_thickness_mm']=.6;c['normal_stiffness_mpa_per_mm']=125.
        c['physical_compliance'].update(thickness_mm=.6,effective_normal_modulus_mpa=75.,young_mpa=35.,poisson=.4)
        c.update(detection_method='gauss',numeric_stiffness_update=1)
    return m

def morph(base,measurements,theta=24):
    if set(measurements)!=set(DISCS):raise ValueError('Both L3_L4 and L4_L5 measurements are required')
    ratios={d:dhi(measurements[d])/dhi(BASE_MEASURE[d]) for d in DISCS}
    variant=make_variant(base['anatomy'],{}, {d:{'height_ratio':ratios[d]} for d in DISCS},min_soft_height_mm=.5)
    m=copy.deepcopy(base);m['anatomy']=variant['anatomy'];shift=variant['report']['bone_translation_z_mm']
    # All appended facet, loading, marker and real/virtual ligament nodes follow
    # their declared host. New disc interiors are generated from moved fields.
    owners={}
    for b in m['rigid_bodies']:
        for n in [b['pilot_node'],*b['nodes']]:
            if int(n) in owners:assert owners[int(n)]==b['name']
            owners[int(n)]=b['name']
    for n,level in owners.items():m['points'][n,2]+=shift[level]
    m=remesh(m,theta)
    previous=base['geometry_report'].get('original_CT_bone_shifts_z_mm',{'L3':0.,'L4':0.,'L5':0.})
    m['geometry_report']['original_CT_bone_shifts_z_mm']={level:previous[level]+shift[level] for level in previous}
    m['geometry_report']['DHI_morph']=variant['report']
    m['geometry_report']['DHI_inputs']={d:{'measurements_mm':measurements[d],'target_DHI':dhi(measurements[d]),
        'reference_DHI':dhi(BASE_MEASURE[d]),'height_ratio':ratios[d]} for d in DISCS}
    m['geometry_report']['DHI_mapping_scope']='clinical DHI ratio relative to reference; 3D mean height scaled, original wedge height difference retained; target a/c not independently registered'
    m['geometry_report']['ligament_rest_policy']='variant neutral geometry is stress-free; explicit unmeasured physiological prestress is not inferred; same E/A or generalized k'
    # No facet re-fit, gap zeroing or thickness changes after this transport.
    for c in m['contacts']:c['DHI_gap_policy']='transport baseline surfaces with their host bones; retain resulting gap and physical thickness'
    return m

def build(root,measurements,theta=24,reference_L45_offset_mm=0.):
    offset=float(reference_L45_offset_mm)
    if not 0<=offset<=3:raise ValueError('Reference neutral pose offset must be 0..3 mm')
    base=seed(root,theta)
    if offset:
        identity=morph(base,BASE_MEASURE,theta)
        mean=identity['geometry_report']['DHI_morph']['disc_parameters']['L4_L5']['baseline_geometry']['mean_height_mm']
        adjusted=copy.deepcopy(BASE_MEASURE)
        for k in ['a','c']:adjusted['L4_L5'][k]*=1+offset/mean
        base=morph(identity,adjusted,theta)
    base['geometry_report']['reference_neutral_pose']={'additional_L45_separation_z_mm':offset,
        'scope':'explicit reference-neutral rigid pose adjustment to avoid loaded posterior bone overlap; bone shapes and slopes preserved',
        'clinical_baseline_DHI_used_for_relative_parameterization_only':True,'exact_CT_neutral_pose':offset==0}
    return morph(base,measurements,theta)

def calibrate_level(model,factor=1.):
    """Explicit level-wise reference calibration, fixed across DHI variants."""
    factor=float(factor)
    if not .4<=factor<=1.2:raise ValueError('L45 reference stiffness scale outside declared .4..1.2 development range')
    m=copy.deepcopy(model);m['tissue_roles']=np.array(m['materials']).copy()
    if factor!=1:
        comp=next(c for c in m['components'] if c['name']=='L4_L5');lo=comp['node_offset'];hi=lo+comp['node_count']
        own=np.all((m['cells']>=lo)&(m['cells']<hi),axis=1);m['materials'][own]+=10
        for l in m['links']:
            if l['disc']=='L4_L5':
                l['young_mpa']*=factor
                if 'generalized_stiffness_n_per_mm' in l:l['generalized_stiffness_n_per_mm']*=factor
        for c in m['contacts']:
            if c['name'].startswith('L4_L5'):
                c['normal_stiffness_mpa_per_mm']*=factor
                for k in ['effective_normal_modulus_mpa','young_mpa']:c['physical_compliance'][k]*=factor
    m['geometry_report']['level_reference_calibration']={'L3_L4_stiffness_scale':1.,'L4_L5_stiffness_scale':factor,
        'scope':'explicit common multiplier on all L45 disc/EP E, ligament E or k, and facet normal modulus; NOT a measured patient material table',
        'DHI_dependent':False,'independent_validation':False}
    return m
