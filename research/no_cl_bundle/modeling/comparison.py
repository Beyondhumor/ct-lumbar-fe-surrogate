"""Paired same-reference DHI geometry comparison, without clinical inference."""
from pathlib import Path
import csv,pickle
import analysis_engine as a

METRICS=['posterior_AF_peak_von_mises_mpa','NP_reference_volume_weighted_mean_von_mises_mpa',
 'NP_reference_volume_weighted_mean_hydrostatic_compression_mpa','posterior_nonaffine_bulge_mm','AF_max_principal_elastic_strain_percent']
METRIC_LABELS=dict(zip(METRICS,['后方AF峰值VM应力 / MPa','NP平均VM应力 / MPa','NP平均静水压缩应力 / MPa','后方非仿射外突量 / mm','AF最大主弹性应变 / %']))

def compare(reference,target):
    reference=Path(reference);target=Path(target)
    rp=a.read(reference/'protocol.json');tp=a.read(target/'protocol.json')
    assert rp['study_mode']==tp['study_mode']=='study','Compare only matching study load cases'
    assert set(tp['loads']).issubset(rp['loads']),'The reference lacks requested target cases'
    assert all(rp['loads'][case]==load for case,load in tp['loads'].items()) and rp['materials']==tp['materials'],'Loads and material definitions differ'
    assert rp.get('compression_method')==tp.get('compression_method'),'Compression load paths differ'
    assert rp.get('level_reference_calibration')==tp.get('level_reference_calibration'),'Reference calibration differs'
    assert rp.get('reference_neutral_pose')==tp.get('reference_neutral_pose'),'Reference neutral pose differs'
    r=a.read(reference/'results.json');t=a.read(target/'results.json')
    assert r['all_computed_quality_passed'] and t['all_computed_quality_passed'],'Both complete result sets must pass QA'
    rm=a.read(reference/'provenance.json')['asset_hashes'];tm=a.read(target/'provenance.json')['asset_hashes']
    for name in ['reference_full_t4.pkl','L3.stl','L4.stl','L5.stl']:assert rm[name]==tm[name],'Reference anatomy differs'
    rc=a.read(reference/'configuration.json');tc=a.read(target/'configuration.json')
    assert rc['theta']==tc['theta'],'Mesh resolution differs'
    defaults={'bone_two_sided_contacts':False,'bone_contact_proxy_cleanup':False,
              'bone_external_rigid_targets':False,'bone_split_feature_normals':False,
              'bone_unified_detection':False,'bone_contact_detection':'inherited',
              'bone_contact_algorithm':'augmented_lagrange','bone_contact_penalty_n_per_mm3':300.,
              'bone_contact_pinball_mm':3.,'bone_contact_slave_refinement_mm':0.}
    for key,default in defaults.items():
        assert rc.get(key,default)==tc.get(key,default),'Contact construction or numerical method differs: '+key
    source=[{name.replace('\\','/'):digest for name,digest in a.read(folder/'provenance.json')['source_sha256'].items()} for folder in [reference,target]]
    for name in ['geometry_model.py','bone_stops.py','rom108_engine.py','rom108_capsular_gauge.py','rom106_research/disc_mesh.py','rom106_research/dhi_geometry.py']:
        assert source[0][name]==source[1][name],'Geometry or connector construction code differs: '+name
    if tp.get('compression_method')=='disc_center_follower':
        assert source[0]['follower_loading.py']==source[1]['follower_loading.py'],'Follower loading construction differs'
    models=[pickle.load((folder/'research_model.pkl').open('rb')) for folder in [reference,target]]
    def constitutive(model):
        return {'links':[(r['name'],r['young_mpa'],r['area_mm2'],r.get('generalized_stiffness_n_per_mm'),r.get('tension_only')) for r in model['links']],
                'contacts':[(r['name'],r['normal_stiffness_mpa_per_mm'],r.get('foundation_thickness_mm'),r.get('normal_response'),r.get('contact_algorithm'),r.get('detection_method'),r.get('initial_penetration_keyopt9')) for r in model['contacts']],
                'loading_actuators':[(r['name'],r['force_n'],r['axial_stiffness_n_per_mm'],r['hosts']) for r in model.get('follower_actuators',[])]}
    assert constitutive(models[0])==constitutive(models[1]),'Ligament or contact laws differ; this is not DHI geometry alone'
    rg=a.read(reference/'geometry_report.json');tg=a.read(target/'geometry_report.json');rows=[]
    for case in tp['loads']:
        rv=r['cases'][case]
        tv=t['cases'][case]
        for disc in ['L3_L4','L4_L5']:
            ro=rv['outcomes'][disc];to=tv['outcomes'][disc]
            for definition in ['posterior_region','bulge_definition','field_definition']:assert ro[definition]==to[definition],'Metric definition differs'
            for metric in METRICS:
                old=float(ro[metric]);new=float(to[metric])
                rows.append({'case':case,'disc':disc,'metric':metric,'reference_DHI':rg['DHI_inputs'][disc]['target_DHI'],
                    'target_DHI':tg['DHI_inputs'][disc]['target_DHI'],'reference_value':old,'target_value':new,
                    'difference':new-old,'difference_percent':100*(new-old)/old if abs(old)>1e-9 else None})
    report={'scope':'paired DHI geometry sensitivity of one calibrated reference, not a patient-cohort trend or clinical risk model',
        'reference_folder':str(reference),'target_folder':str(target),'compared_cases':list(tp['loads']),
        'common_loads_and_materials_verified':True,'rows':rows}
    a.write(target/'DHI_comparison.json',report)
    with (target/'DHI_comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return report
