"""ROM and solver-quality audit, distinguishing priors from validation."""
from pathlib import Path
import hashlib
import json
import pickle
import numpy as np
from scipy.spatial.transform import Rotation
ANALYSIS_SOURCE_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

REF={'L3_L4':{'flexion':7.5,'extension':3.7,'left_bending':5.7,'right_bending':5.7,'left_rotation':2.6,'right_rotation':2.6},
     'L4_L5':{'flexion':8.9,'extension':5.8,'left_bending':5.7,'right_bending':5.7,'left_rotation':2.2,'right_rotation':2.2}}

def fit_rotation(x,y):
    a=x-x.mean(0);b=y-y.mean(0)
    u,s,vt=np.linalg.svd(a.T@b)
    correct=np.eye(3);correct[-1,-1]=np.linalg.det(vt.T@u.T)
    r=vt.T@correct@u.T
    err=np.linalg.norm(a@r.T-b,axis=1)
    return r,float(err.max())

def analyze(out):
    out=Path(out);model=pickle.load((out/'research_model.pkl').open('rb'))
    protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    manifest=json.loads((out/'FE/model_manifest.json').read_text(encoding='utf-8'))
    mapping=np.load(out/'FE/solver_mapping.npz')
    points=np.asarray(model['points']);cells=np.asarray(model['cells'])
    p=points[cells];base=np.linalg.det(np.stack([p[:,1]-p[:,0],p[:,2]-p[:,0],p[:,3]-p[:,0]],-1))
    data={};rows=[]
    for name,load in protocol['loads'].items():
        folder=out/'FE/cases'/name
        if not (folder/'result_time.txt').is_file():
            execution_path=folder/'execution.json'
            execution=json.loads(execution_path.read_text(encoding='utf-8')) if execution_path.is_file() else {'status':'not_started'}
            data[name]={'completed':False,'solver_execution':execution,'partial_load_results_used':False};continue
        from solver import inspect_completed_case
        completion=inspect_completed_case(folder)
        if not completion['completed']:
            data[name]={'completed':False,'solver_completion_audit':completion};continue
        result_time=float((folder/'result_time.txt').read_text())
        if abs(result_time-1)>1e-8:
            data[name]={'completed':False,'result_time':result_time};continue
        disp=np.loadtxt(folder/'displacement.csv',delimiter=',',ndmin=2)
        if len(disp)!=len(mapping['points']) or not np.isfinite(disp).all():raise ValueError(name+': invalid displacement')
        disp=disp[:len(points)]
        rotations={};residuals={}
        for level,ids in model['marker_nodes'].items():
            rotations[level],residuals[level]=fit_rotation(points[ids],points[ids]+disp[ids])
        pilot=np.loadtxt(folder/'rigid_pilot_state.csv',delimiter=',',ndmin=2)
        pilot_by_name={body['name']:pilot[np.flatnonzero(pilot[:,0]==body['pilot_node'])[0],4:7] for body in model['rigid_bodies']}
        axis=int(np.argmax(np.abs(load['moment_nmm'])))
        case_rom={};comparable=abs(float(protocol.get('requested_moment_nm',10.))-10.)<1e-9
        for disc in model['anatomy']['discs']:
            upper,lower=disc['upper'],disc['lower']
            relative=rotations[lower].T@rotations[upper]
            angles=np.rad2deg(Rotation.from_matrix(relative).as_rotvec())
            infinitesimal=np.rad2deg(pilot_by_name[upper]-pilot_by_name[lower])
            primary=abs(float(angles[axis]));reference=REF[disc['name']][name]
            error=(primary/reference-1)*100 if comparable else None
            row={'case':name,'level':disc['name'],'ROM_deg':primary,'reference_mean_deg':reference if comparable else None,
                 'error_percent':error,'rotation_vector_deg':angles.tolist(),
                 'small_rotation_pilot_difference_deg':infinitesimal.tolist(),
                 'screen_within_20_percent':abs(error)<=20 if comparable else None}
            case_rom[disc['name']]=row;rows.append(row)
        reaction=np.loadtxt(folder/'reaction.csv',delimiter=',',ndmin=2)
        applied_f=np.asarray(load['force_n']);applied_m=np.asarray(load['moment_nmm'])
        center=np.asarray(manifest['load_reference_point_mm'])
        rf=reaction[:,1:4].sum(0)
        rm=(np.cross(points[reaction[:,0].astype(int)]-center,reaction[:,1:4])+reaction[:,4:7]).sum(0)
        scale=max(float(np.linalg.norm(applied_m)),1.)
        equilibrium={'force_residual_n':(rf+applied_f).tolist(),'moment_residual_nmm':(rm+applied_m).tolist(),
                     'relative_moment_residual':float(np.linalg.norm(rm+applied_m)/scale),
                     'passed':bool(np.linalg.norm(rf+applied_f)<.05 and np.linalg.norm(rm+applied_m)/scale<.01)}
        host_energy_path=folder/'foundation_shell_host_energy.csv'
        host_energy_max=float(np.max(np.abs(np.loadtxt(host_energy_path,delimiter=',',ndmin=1)))) if host_energy_path.is_file() else 0.
        pilot_load_path=folder/'pilot_applied_wrench.csv'
        pilot_load_error=0.
        if pilot_load_path.is_file():
            actual=np.loadtxt(pilot_load_path,delimiter=',',ndmin=2)
            pilot_load_error=float(np.max(np.abs(actual[0,1:7]-np.r_[applied_f,applied_m])))
        q=(points+disp)[cells]
        deformed=np.linalg.det(np.stack([q[:,1]-q[:,0],q[:,2]-q[:,0],q[:,3]-q[:,0]],-1))
        ratio=deformed/base
        link=np.loadtxt(folder/'link_force.csv',delimiter=',',ndmin=1)
        link_rows=[]
        for item,force in zip(model['links'],link):
            ids=np.asarray(item['nodes'],int);vector=points[ids[1]]-points[ids[0]]
            length=float(np.linalg.norm(vector));direction=vector/length
            delta=float((disp[ids[1]]-disp[ids[0]])@direction)
            link_rows.append({'name':item['name'],'type':item['type'],'force_n':float(force),
                              'length_mm':length,'linear_extension_mm':delta,
                              'area_mm2':item['area_mm2'],'young_mpa':item['young_mpa'],
                              'linear_strain_energy_nmm':.5*float(force)*delta})
        contact=[]
        for i,pair in enumerate(manifest['contacts']):
            values=np.loadtxt(folder/('contact_%d.csv'%i),delimiter=',',ndmin=2)
            original=model['contacts'][i]
            entry={'name':pair['name'],'elements':len(values),
                'pressure_max_mpa':float(values[:,0].max()),
                'raw_ANSYS_gap_min_max_mm':[float(values[:,1].min()),float(values[:,1].max())],
                'opening_gap_max_mm':float(max(0.,-values[:,1].min())),
                'element_averaged_status_counts':{str(k):int(v) for k,v in zip(*np.unique(values[:,2],return_counts=True))},
                'penetration_max_mm':float(values[:,3].max()),'slide_max_mm':float(values[:,4].max())}
            if 'normal_stiffness_mpa_per_mm' in original:
                kn=float(original['normal_stiffness_mpa_per_mm']);thickness=float(original['foundation_thickness_mm'])
                error=values[:,0]-kn*np.maximum(0.,values[:,3])
                relative=float(np.max(np.abs(error))/max(float(np.max(values[:,0])),1e-8))
                entry.update(physical_linear_foundation=True,physical_compression_max_mm=entry['penetration_max_mm'],
                    foundation_thickness_mm=thickness,max_equivalent_compression_strain=entry['penetration_max_mm']/thickness,
                    pressure_closure_law_relative_error=relative,
                    quality_passed=bool(entry['penetration_max_mm']/thickness<=.2 and relative<.02),
                    quality_policy='predeclared research small-compression screen <=20% of equivalent thickness and pressure=kn*closure within 2%; not a hard-contact numerical penetration criterion',
                    large_compression_warning=entry['penetration_max_mm']/thickness>.2)
            else:entry.update(physical_linear_foundation=False,quality_passed=entry['penetration_max_mm']<=.011)
            contact.append(entry)
        pressure_ties=mapping['pressure_translation_ties']
        tie_residual=float(np.linalg.norm(np.loadtxt(folder/'displacement.csv',delimiter=',')[pressure_ties[:,0]]-
                           np.loadtxt(folder/'displacement.csv',delimiter=',')[pressure_ties[:,1]],axis=1).max()) if len(pressure_ties) else 0.
        contact_quality=all(c['quality_passed'] and c['pressure_max_mpa']>=-1e-8 for c in contact)
        data[name]={'completed':True,'result_time':result_time,'solver_completion_audit':completion,'ROM':case_rom,'equilibrium':equilibrium,
                    'marker_finite_rigid_fit_max_residual_mm':residuals,
                    'small_motion_warning':max(residuals.values())>.1,
                    'minimum_deformed_tet_determinant_ratio':float(ratio.min()),
                    'deformed_inverted_tets':int((ratio<=0).sum()),
                    'tension_only_link_min_force_n':float(link.min()),'tension_only_link_max_force_n':float(link.max()),
                    'links_in_compression_over_tolerance':int((link<-.01).sum()),
                    'pressure_copy_displacement_residual_mm':tie_residual,'contacts':contact,'ligaments':link_rows,
                    'foundation_shell_host_max_abs_energy_nmm':host_energy_max,
                    'pilot_applied_wrench_max_abs_error':pilot_load_error,
                    'contact_penetration_gate_mm':None if any(c['physical_linear_foundation'] for c in contact) else .011,
                    'contact_quality_passed':contact_quality,
                    'quality_passed':bool(equilibrium['passed'] and ratio.min()>0 and link.min()>=-.01 and tie_residual<1e-6 and contact_quality and host_energy_max<1e-6 and pilot_load_error<1e-7)}
    all_six=len(data)==6 and all(v.get('completed') for v in data.values())
    for row in rows:
        row['numerical_quality_passed']=data[row['case']]['quality_passed']
    quality=all_six and all(v.get('quality_passed') for v in data.values())
    within=all_six and all(r['screen_within_20_percent'] is True for r in rows)
    errors=[abs(r['error_percent']) for r in rows if r['error_percent'] is not None]
    accepted_errors=[abs(r['error_percent']) for r in rows
                     if r['error_percent'] is not None and r['numerical_quality_passed']]
    return {'source':str(out),'analysis_source_sha256':ANALYSIS_SOURCE_SHA256,'reference_url':'https://pubmed.ncbi.nlm.nih.gov/2603060/',
            'reference_load':'pure 10 Nm; no compression; engineering comparison to published cadaver means',
            'reference_scope_limit':'patient L3-L5 rigid-bone submodel differs from full cadaver boundary and individual anatomy; mean values are not patient-specific ground truth',
            'comparison_metric':'proper relative Kabsch rotation of rigid marker coordinates; pilot small-rotation differences also reported',
            'all_six_directions_completed':all_six,'solver_quality_passed':quality,
            'completed_direction_count':sum(bool(v.get('completed')) for v in data.values()),
            'numerically_acceptable_direction_count':sum(bool(v.get('quality_passed')) for v in data.values()),
            'all_ROM_within_project_20_percent_screen':within,
            'ROM_validated':False,
            'published_mean_screen_and_numerical_gates_passed':bool(quality and within and not any(v.get('small_motion_warning') for v in data.values())),
            'validation_status':'research comparison, not independent patient validation',
            'mean_absolute_percent_error':float(np.mean(errors)) if errors else None,
            'mean_error_scope':'diagnostic values from completed directions only, including numerical-quality failures; never a six-direction validation score when incomplete',
            'numerically_accepted_mean_absolute_percent_error':float(np.mean(accepted_errors)) if accepted_errors else None,
            'materials_linear_elastic':True,'globally_linear':False,'large_deflection':protocol['solver_controls']['large_deflection'],
            'cases':data,'rows':rows}
