"""Audited L3-L5 research runner. Materials remain linear elastic."""
from pathlib import Path
import copy,json,pickle,re,os,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
import geometry_model as geom
import rom108_engine as fe

LABEL={'standing':'站立压缩','flexion':'前屈','extension':'后伸','left_bending':'左侧弯','right_bending':'右侧弯'}
MOMENTS={'standing':[0,0,0],'flexion':[-1,0,0],'extension':[1,0,0],'left_bending':[0,-1,0],'right_bending':[0,1,0]}
REFERENCE={'L3_L4':{'flexion':7.5,'extension':3.7,'left_bending':5.7,'right_bending':5.7},
           'L4_L5':{'flexion':8.9,'extension':5.8,'left_bending':5.7,'right_bending':5.7}}

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):fe.write(Path(p),v)

def load_fractions(time,load,neutral_solved=True):
    """Map native static pseudo-time to actual force/moment ramp fractions."""
    has_f=bool(np.any(load['force_n']));has_m=bool(np.any(load['moment_nmm']))
    start=.25 if neutral_solved else 0.
    force_end=.5 if has_m else 1.
    moment_start=.5 if has_f else start
    f=float(np.clip((time-start)/(force_end-start),0.,1.)) if has_f else 0.
    m=float(np.clip((time-moment_start)/(1.-moment_start),0.,1.)) if has_m else 0.
    return f,m

def protocol(root,model,mode='study',directions=None):
    p=read(Path(root)/'assets/reference_protocol.json');p['name']='DHI-driven L3-L5 single-reference research model'
    p['link_policy']['ligament_count']=len(model['links']);p['solid187_pressure_formulation']=2
    calibration=model['geometry_report'].get('level_reference_calibration',{});scale=calibration.get('L4_L5_stiffness_scale',1.)
    if scale!=1:
        for mat in [3,4,5]:
            p['materials'][str(mat+10)]=copy.deepcopy(p['materials'][str(mat)])
            p['materials'][str(mat+10)]['young_mpa']*=scale
    p['level_reference_calibration']=calibration
    p['reference_neutral_pose']=model['geometry_report'].get('reference_neutral_pose',{})
    p['research_alternatives'].update(ROM_fitted_parameters=True,
        training_directions=['flexion','extension','left_bending','right_bending'],
        all_6_directions_used_in_model_development=True,
        DHI_material_regression_used=False,level_L45_reference_stiffness_scale=scale)
    names=directions or (list(LABEL) if mode=='study' else list(REFERENCE['L3_L4']))
    magnitude=7500. if mode=='study' else 10000.
    p['loads']={n:{'force_n':[0,0,-500.] if mode=='study' else [0,0,0],
        'moment_nmm':(np.array(MOMENTS[n])*magnitude).tolist()} for n in names}
    p['solver_controls'].update(initial_substeps=50,maximum_substeps=10000,minimum_substeps=10,
        timeout_seconds=1800,force_reference_n=500. if mode=='study' else 200.8032128514051,
        moment_reference_nmm=24900. if mode=='study' else 10000.,force_convergence_relative=.00005)
    p['study_mode']=mode;p['load_method']='rigid_face_force_pilot_moment'
    p['DHI_material_policy']='hold calibrated reference linear E/nu and ligament E/A/k fixed; no invented DHI-material regression'
    p['requested_moment_nm']=magnitude/1000.;p['research_alternatives']['whole_L3_L5']=True
    p['stress_recovery']='ERESX,NO before solution; PRESOL unaveraged integration-point-copy element-node values in global coordinates'
    p['strain_measure']='native ANSYS elastic strain under NLGEOM finite rotation; material linear elastic'
    p['acceptance_scope'].update(full_L3_L5_requires_new_verification=True)
    p['acceptance_scope']['ROM_target_is_acceptance_gate']=False
    p['acceptance_scope']['ROM_policy']='user prioritizes original bone shape and anatomical stops; healthy ROM mean comparison is informational, not a fitting target'
    return p

def fields_commands(count,manifest):
    text='ALLSEL,ALL\nRSYS,0\n/GRAPHICS,FULL\n/FORMAT,8,E,18,10\n/HEADER,OFF,OFF,OFF,OFF,OFF,OFF\nESEL,S,ELEM,,1,%d\n'%count
    for name,item in [('solid_s','S'),('solid_e','EPEL')]:
        text+='/OUTPUT,%s,txt\nPRESOL,%s,COMP\n/OUTPUT\n'%(name,item)
    # Every native integration slot; averages cannot hide a local overclosure.
    for i,c in enumerate(manifest['contacts']):
        text+='ALLSEL,ALL\nESEL,S,TYPE,,%d\nETABLE,ERAS\n'%c['contact_type'];variables=[]
        for family,item,start in [('GP','SMISC',1),('GD','NMISC',9),('GK','NMISC',25)]:
            for j in range(4):
                label=family+str(j);v=label+'G'+str(i);variables.append(v)
                text+='ETABLE,%s,%s,%d\n*DIM,%s,ARRAY,%d\n*VGET,%s(1),ELEM,%d,ETAB,%s\n'%(label,item,start+j,v,c['contact_elements'],v,c['first_contact_element'],label)
        text+='*CFOPEN,contact_%d_integration,csv\n*VLEN,%d\n*VWRITE,'%(i,c['contact_elements'])+','.join(v+'(1)' for v in variables)+"\n(11(E24.16,','),E24.16)\n*CFCLOS\n"
        vars=[]
        for j in range(4):
            label='ST'+str(j);v=label+'V'+str(i);vars.append(v)
            text+='ETABLE,%s,NMISC,%d\n*DIM,%s,ARRAY,%d\n*VGET,%s(1),ELEM,%d,ETAB,%s\n'%(label,1+j,v,c['contact_elements'],v,c['first_contact_element'],label)
        text+='*CFOPEN,contact_%d_status,csv\n*VLEN,%d\n*VWRITE,'%(i,c['contact_elements'])+','.join(v+'(1)' for v in vars)+"\n(3(E24.16,','),E24.16)\n*CFCLOS\n"
    return text+'ALLSEL,ALL\n'

def export(m,p,out):
    out=Path(out);internal=copy.deepcopy(p);internal['load_method']='rigid_pilot_face_moment'
    for load in internal['loads'].values():load['force_n']=[0,0,0]
    state,cases=fe.export(m,internal,out);manifest=read(out/'model_manifest.json');manifest['protocol']=p
    # Explicit selections and a complete neutral FE archive for manual review.
    original=(out/'model.inp').read_text(encoding='ascii');named='/PREP7\n';roles=m.get('tissue_roles',m['materials'])
    follower=bool(m.get('follower_actuators'))
    if follower:
        from follower_loading import commands
        first=max(map(int,re.findall(r'(?m)^EN,(\d+),',original)))+1
        extra,actuators=commands(m,first);named+=extra;manifest['follower_actuators']=actuators
    for source,row in zip(m['contacts'],manifest['contacts']):
        if source.get('unified_contact_detection'):
            token='KEYOPT,%d,4,0\n'%row['contact_type'];assert original.count(token)==1
            original=original.replace(token,'KEYOPT,%d,4,5\n'%row['contact_type'])
            row.update(KEYOPT4=5,detection_method='unified Gauss/nodal/standard projection',
                output_sampling_scope='four native reported CONTA174 slots; independent full-bone geometric sampling also required')
        elif source.get('target_normal_nodal_detection'):
            token='KEYOPT,%d,4,0\n'%row['contact_type'];assert original.count(token)==1
            original=original.replace(token,'KEYOPT,%d,4,2\n'%row['contact_type'])
            row.update(KEYOPT4=2,detection_method='nodal normal to target surface')
        bone_stop=source['name'].endswith('_posterior_bone_stop')
        if bone_stop:
            token='KEYOPT,%d,9,0\n'%row['contact_type'];assert original.count(token)==1
            initial=int(source.get('initial_penetration_keyopt9',2))
            original=original.replace(token,'KEYOPT,%d,9,%d\n'%(row['contact_type'],initial))
            penalty=source.get('normal_response')=='rigid_bone_penalty_stop'
            row.update(normal_compliance_model='numerical '+('pure penalty' if penalty else 'augmented Lagrange')+' for actual bone nonpenetration',
                cartilage_deformation_included=False,physical_compression_acceptance=None,
                normal_stiffness_units='N/mm^3 numerical penalty, not tissue elastic modulus',
                numerical_penetration_gate_mm=.002,KEYOPT9=initial,
                initial_contact_policy=source.get('initial_contact_policy','ignore initial minor CT overlap only after full-bone screen below0.075mm; standard unilateral contact retains open gaps; no bone node movement; final full-bone physical intrusion screen remains0.075mm' if initial==1 else 'include initial geometric penetration; retain initial open gaps'),
                pressure_law='numeric p=kn*max(closure,0); actual closed-bone geometric screen also required' if penalty else 'augmented unilateral nonpenetration constraint; actual closed-bone geometric screen also required')
    component_names=[]
    def component(name,kind,ids):
        nonlocal named
        ids=np.asarray(ids,int);assert len(ids)>0
        prefix='N' if kind=='NODE' else 'E';named+=prefix+'SEL,NONE\n'
        for n in ids:named+=prefix+'SEL,A,'+kind+',,%d\n'%(n+1)
        named+='CM,%s,%s\nALLSEL,ALL\n'%(name,kind);component_names.append(name)
    for d in m['anatomy']['discs']:
        block=next(c for c in m['components'] if c['name']==d['name']);lo=block['node_offset'];hi=lo+block['node_count'];own=np.all((m['cells']>=lo)&(m['cells']<hi),axis=1)
        for mat,label in [(3,'AF'),(4,'NP'),(5,'EP')]:component(d['name'].replace('_','')+'_'+label,'ELEM',np.flatnonzero(own&(roles==mat)))
    component('LOAD_L3_TOP','NODE',np.unique(m['load_faces']))
    for b in m['rigid_bodies']:
        component(b['name']+'_RIGID_MEMBERS','NODE',b['nodes']);component(b['name']+'_PILOT','NODE',[b['pilot_node']])
    for link in manifest['links']:component(link['name'],'ELEM',[link['element_id']-1])
    for i,c in enumerate(m['contacts'],1):
        component('C%02d_SLAVE'%i,'NODE',np.unique(c['slave_faces']));component('C%02d_MASTER'%i,'NODE',np.unique(c['master_faces']))
    named+='CDWRITE,DB,neutral_model,cdb\nFINISH\n'
    token='ALLSEL,ALL\nFINISH\nSAVE,initial,db\n';assert original.count(token)==1
    updated=original.replace(token,'ALLSEL,ALL\nFINISH\n'+named+'SAVE,initial,db\n')
    (out/'model.inp').write_bytes(updated.encode('ascii'));digest=fe.sha(out/'model.inp')
    manifest.update(model_sha256=digest,named_components=component_names,neutral_FE_archive='cases/<direction>/neutral_model.cdb; full mesh/materials/links/contact/support; load commands remain in solve.inp')
    for folder in cases.values():
        (folder/'model.inp').write_bytes(updated.encode('ascii'));cm=read(folder/'case_manifest.json');cm['model_sha256']=digest;write(folder/'case_manifest.json',cm)
    manifest['distributed_force_policy']='500N constant-tension load actuators at disc endplate-centre points rigidly coupled to the vertebrae; no concentrated force on L3 pilot' if follower else 'constant global vertical force, area tributary nodes on actual L3 upper face; pure couple on existing rigid L3 pilot'
    manifest['material_laws_linear']=True;manifest['load_method']=p['load_method']
    for name,folder in cases.items():
        load=p['loads'][name];f=np.array(load['force_n']);moment=np.array(load['moment_nmm'])
        face_force=np.zeros(3) if follower else f
        ids,forces,center,area=fe.solver.area_wrench(m['points'],m['load_faces'],face_force,[0,0,0])
        txt=(folder/'solve.inp').read_text(encoding='ascii')
        txt=txt.replace('KBC,0\n','KBC,0\nERESX,NO\n',1)
        txt=txt.replace('OUTRES,ALL,LAST\n','OUTRES,ALL,LAST\nRESCONTROL,DEFINE,ALL,1,-1,,5\n',1)
        force_text=''
        for node,values in zip(ids,forces):
            for dof,value in zip(('FX','FY','FZ'),values):
                if value!=0:force_text+='F,%d,%s,%.16g\n'%(node+1,dof,value)
        # Both steps start from this case's own neutral state.
        moment_lines=''.join('F,%d,%s,%.15g\n'%(state['load_rigid_pilot']+1,d,v) for d,v in zip(('MX','MY','MZ'),moment) if v)
        if moment_lines:
            assert txt.count(moment_lines)==1;txt=txt.replace(moment_lines,'',1)
        controls=p['solver_controls']
        equilibrium=p.get('solve_neutral_equilibrium',True)
        replacement=('NSUBST,1,%d,1\nTIME,0.25\nSOLVE\nNSUBST,%d,%d,%d\n'%(controls['maximum_substeps'],controls['initial_substeps'],controls['maximum_substeps'],controls['minimum_substeps']) if equilibrium else '')+force_text
        if np.any(f) and np.any(moment):replacement+='TIME,0.5\nSOLVE\n'
        replacement+=moment_lines+'TIME,1\nSOLVE\n'
        assert txt.count('TIME,1\nSOLVE\n')==1;txt=txt.replace('TIME,1\nSOLVE\n',replacement,1)
        proof='*CFOPEN,face_applied_force,csv\n'
        for node in ids:
            for var,dof in zip(('QFX','QFY','QFZ'),('FX','FY','FZ')):proof+='*GET,%s,NODE,%d,F,%s\n'%(var,node+1,dof)
            proof+="*VWRITE,%d,QFX,QFY,QFZ\n(F12.0,3(',',E24.16))\n"%node
        proof+='*CFCLOS\n'
        # All selected result data are at the final complete load step.
        token='ALLSEL,ALL\nFINISH\n/EXIT,NOSAVE\n';assert txt.count(token)==1
        extra=proof+fields_commands(len(m['cells']),manifest)
        if follower:
            from follower_loading import output_commands
            extra+=output_commands(actuators).replace('ALLSEL,ALL\n*CFOPEN,','ALLSEL,ALL\nESEL,S,TYPE,,90\n*CFOPEN,',1)
        n=len(m['points']);extra+=('SET,1,LAST\n' if equilibrium else '')+'*DIM,UNEU,ARRAY,%d,3\n'%n
        extra+=("*GET,NEUTIME,ACTIVE,0,SET,TIME\n" if equilibrium else 'NEUTIME=0\n')+"*CFOPEN,neutral_result_time,txt\n*VWRITE,NEUTIME\n(E24.16)\n*CFCLOS\n"
        if equilibrium:
            for j,d in enumerate(('X','Y','Z'),1):extra+='*VGET,UNEU(1,%d),NODE,1,U,%s\n'%(j,d)
        extra+="*CFOPEN,neutral_displacement,csv\n*VLEN,%d\n*VWRITE,UNEU(1,1),UNEU(1,2),UNEU(1,3)\n(E24.16,',',E24.16,',',E24.16)\n*CFCLOS\nSET,LAST\n"%n
        if np.any(f) and np.any(moment):
            n=len(m['points']);extra+='SET,%d,LAST\n*DIM,UPRE,ARRAY,%d,3\n'%(2 if equilibrium else 1,n)
            extra+="*GET,PRETIME,ACTIVE,0,SET,TIME\n*CFOPEN,preload_result_time,txt\n*VWRITE,PRETIME\n(E24.16)\n*CFCLOS\n"
            for j,d in enumerate(('X','Y','Z'),1):extra+='*VGET,UPRE(1,%d),NODE,1,U,%s\n'%(j,d)
            extra+="*CFOPEN,preload_displacement,csv\n*VLEN,%d\n*VWRITE,UPRE(1,1),UPRE(1,2),UPRE(1,3)\n(E24.16,',',E24.16,',',E24.16)\n*CFCLOS\nSET,LAST\n"%n
        txt=txt.replace(token,extra+token,1);(folder/'solve.inp').write_bytes(txt.encode('ascii'))
        cm=read(folder/'case_manifest.json');cm.update(force_n=f.tolist(),moment_nmm=moment.tolist(),
            solve_sha256=fe.sha(folder/'solve.inp'),load_method=p['load_method'],
            force_application='actual L3 face tributary forces, NOT a concentrated point force',
            face_force_csv_columns=['node_zero_based','FX_N','FY_N','FZ_N'],
            face_force_ids_zero_based=ids.tolist(),face_force_expected_n=forces.tolist(),
            tributary_wrench_check_force_n=forces.sum(0).tolist(),
            loading_stages=(2 if np.any(f) and np.any(moment) else 1)+int(equilibrium),
            native_restart_policy='save each converged substep; keep latest5 rolling multiframe restart files',
            neutral_equilibration_solved=equilibrium,
            neutral_reference_policy='native zero-load equilibrium result' if equilibrium else 'analytical undeformed stress-free state: no prestress, neutral ligament rest lengths, open cartilage gaps, bone initial micro-overlap pressure excluded; not an additional native solution',
            neutral_equilibration_time=.25 if equilibrium else 0.,compression_preload_time=.5 if np.any(f) and np.any(moment) else None,
            gravity_load_policy='global -RAS-z dead load; not a follower load',
            field_recovery='ERESX,NO; no nodal averaging; original PRESOL tensors retained')
        write(folder/'case_manifest.json',cm)
        commands=[(int(n)-1,d,float(v)) for n,d,v in re.findall(r'(?m)^F,(\d+),(F[XYZ]|M[XYZ]),([^\r\n]+)$',txt)]
        expected_commands=[(int(n),d,float(v)) for n,row in zip(ids,forces) for d,v in zip(['FX','FY','FZ'],row) if v!=0]
        expected_commands.extend((state['load_rigid_pilot'],d,float(v)) for d,v in zip(['MX','MY','MZ'],moment) if v!=0)
        actual_commands=sorted(commands);expected_commands=sorted(expected_commands)
        assert len(actual_commands)==len(expected_commands) and all(x[:2]==y[:2] and abs(x[2]-y[2])<1e-8 for x,y in zip(actual_commands,expected_commands))
        old=read(folder/'input_audit.json')
        write(folder/'input_audit.json',{'passed':True,'final_solve_sha256':fe.sha(folder/'solve.inp'),
            'final_applied_load_commands':actual_commands,'final_distributed_force_and_pure_couple_checked':True,
            'skeleton_audit_before_face_force_extension':old,'extension_scope':'explicit constant-tension loading devices and output commands; same spine tissue and contact laws' if follower else 'actual face-force commands and postprocessing only; same mesh, constitutive laws and connections'})
        write(folder/'load_application_audit.json',{'expected_face_force_n':forces.sum(0),'requested_force_n':f,
            'requested_face_force_n':face_force,'nominal_compression_n':float(np.linalg.norm(f)),
            'load_path':'disc_endplate_centre_load_actuators' if follower else 'global_vertical_face_tributary_forces',
            'force_sum_error_n':float(np.linalg.norm(forces.sum(0)-face_force)),'loaded_area_mm2':area,
            'pilot_has_zero_concentrated_force':True,'pure_moment_nmm':moment,'finite_balance_required':True})
        if follower:
            cm.update(force_application='constant-tension load actuators on corresponding endplate-centre rigid couplings; actual L3 top-face nodal forces zero',
                compression_method='disc_center_follower',gravity_load_policy='segmental centre-connector follower approximation; not global vertical dead load',
                neutral_reference_policy='analytical undeformed stress-free state at zero actuator-load fraction; COMBIN14 loading-device IFORCE is ramped in the first load step, not tissue prestress; not an additional native solution',
                follower_actuators=actuators)
            write(folder/'case_manifest.json',cm)
    write(out/'model_manifest.json',manifest);return cases

def tensor(a,engineering_shear=False):
    q=np.zeros((*a.shape[:-1],3,3));q[...,0,0]=a[...,0];q[...,1,1]=a[...,1];q[...,2,2]=a[...,2]
    scale=.5 if engineering_shear else 1.
    for j,(x,y) in enumerate([(0,1),(1,2),(0,2)],3):q[...,x,y]=q[...,y,x]=a[...,j]*scale
    return q

def parse_presol(path,model):
    """Parse element-node tensors; corners identify integration-point copies.

    ERESX,NO copies Gauss results to adjacent nodes. The four corner rows are
    kept separately; no nearest-node averaging across element boundaries.
    """
    rows={};eid=None;node=None;values=[]
    number=r'[-+]?(?:\d+\.\d*|\.\d+)(?:[EeDd][-+]?\d+)?'
    for line in Path(path).read_text(encoding='ascii',errors='replace').splitlines():
        match=re.search(r'ELEMENT\s*=\s*(\d+)',line)
        if match:eid=int(match[1]);rows.setdefault(eid,{});node=None;values=[];continue
        start=re.match(r'^\s*(\d+)\s+([-+]?\d*\.)',line)
        if start and eid:
            node=int(start[1])-1;values=[];body=line[start.end(1):]
        elif node is not None:body=line
        else:continue
        values.extend(float(t.replace('D','E').replace('d','e')) for t in re.findall(number,body))
        if len(values)==6:rows[eid][node]=values;node=None;values=[]
        elif len(values)>6:raise ValueError('Ambiguous native tensor line: '+line)
    result=[]
    for i,c in enumerate(model['cells'],1):
        if i not in rows or any(int(n) not in rows[i] for n in c):raise ValueError('Native tensor rows missing for element %d in %s'%(i,path))
        result.append([rows[i][int(n)] for n in c])
    a=np.asarray(result);assert a.shape==(len(model['cells']),4,6) and np.isfinite(a).all()
    return a

def kinematics(m,u):
    x=np.asarray(m['points']);rot={};shift={};fit={}
    for level,ids in m['marker_nodes'].items():
        rot[level],fit[level]=fe.previous.fit_rotation(x[ids],x[ids]+u[ids]);shift[level]=(x[ids]+u[ids]).mean(0)-rot[level]@x[ids].mean(0)
    return rot,shift,fit

def assess(folder):
    folder=Path(folder);m=pickle.load((folder/'research_model.pkl').open('rb'));p=read(folder/'protocol.json')
    manifest=read(folder/'FE/model_manifest.json');result={'scope':'same-reference DHI surrogate; full L3-L5 requires separate ROM verification',
        'analysis_source':str(Path(__file__).resolve()),'analysis_source_sha256':fe.sha(__file__),'cases':{}}
    x=np.asarray(m['points'])
    for name,load in p['loads'].items():
        case=folder/'FE/cases'/name;audit=fe.inspect(folder,name,m);v={'completed':audit['completed'],'completion_audit':audit};result['cases'][name]=v
        if not audit['completed']:continue
        cm=read(case/'case_manifest.json');u=np.loadtxt(case/'displacement.csv',delimiter=',',ndmin=2)
        rot,shift,fit=kinematics(m,u);axis=0 if name in ('flexion','extension','standing') else 1
        neutral=np.loadtxt(case/'neutral_displacement.csv',delimiter=',',ndmin=2)
        neutral_ok=neutral.shape==u.shape and np.isfinite(neutral).all() and abs(float(np.loadtxt(case/'neutral_result_time.txt'))-cm.get('neutral_equilibration_time',.25))<1e-8
        if not cm.get('neutral_equilibration_solved',True):neutral_ok=neutral_ok and bool(np.all(neutral==0)) and cm.get('neutral_reference_policy','').startswith('analytical undeformed stress-free state')
        rneutral,_,_=kinematics(m,neutral)
        pre=np.loadtxt(case/'preload_displacement.csv',delimiter=',',ndmin=2) if (case/'preload_displacement.csv').exists() else neutral
        preload_ok=True
        if cm.get('compression_preload_time') is not None:
            preload_ok=pre.shape==u.shape and np.isfinite(pre).all()
            timepath=case/'preload_result_time.txt'
            preload_ok=preload_ok and timepath.exists() and abs(float(np.loadtxt(timepath))-.5)<1e-8
        rpre,_,_=kinematics(m,pre);rom={}
        for d in m['anatomy']['discs']:
            rr=rot[d['lower']].T@rot[d['upper']];r0=rpre[d['lower']].T@rpre[d['upper']]
            rn=rneutral[d['lower']].T@rneutral[d['upper']]
            original=np.rad2deg(Rotation.from_matrix(rr).as_rotvec());angles=np.rad2deg(Rotation.from_matrix(rn.T@rr).as_rotvec());increment=np.rad2deg(Rotation.from_matrix(r0.T@rr).as_rotvec())
            ref=REFERENCE[d['name']].get(name)
            rom[d['name']]={'ROM_deg':abs(float(angles[axis])),'rotation_vector_deg':angles.tolist(),
                'rotation_from_original_CT_deg':original.tolist(),
                'ROM_from_compression_preload_deg':abs(float(increment[axis])),
                'pure_10Nm_reference_deg':ref,'ROM_reference_applicable':p['study_mode']=='validation',
                'reference_band_passed':bool(ref and abs(angles[axis])>=.8*ref and abs(angles[axis])<=1.2*ref) if p['study_mode']=='validation' else None}
        rf=fe.external_reactions(np.loadtxt(case/'reaction.csv',delimiter=',',ndmin=2),m,load)
        actual=np.loadtxt(case/'face_applied_force.csv',delimiter=',',ndmin=2);expected=np.array(cm['face_force_expected_n'])
        assert np.array_equal(actual[:,0].astype(int),cm['face_force_ids_zero_based'])
        force_error=float(np.max(np.abs(actual[:,1:]-expected)));center=np.array(manifest['load_reference_point_mm'])
        resultant=rf[:,1:4].sum(0)+actual[:,1:].sum(0)
        support_m=(np.cross((x+u)[rf[:,0].astype(int)]-center,rf[:,1:4])+rf[:,4:7]).sum(0)
        face_m=np.cross((x+u)[actual[:,0].astype(int)]-center,actual[:,1:]).sum(0)
        follower_audit=None
        if manifest.get('follower_actuators'):
            from follower_loading import assess as assess_loads
            follower_audit=assess_loads(m,manifest,u,case/'follower_actuator_state.csv')
            resultant+=follower_audit['forces_n'].sum(0)
            face_m+=np.cross(follower_audit['positions_mm']-center,follower_audit['forces_n']).sum(0)
            v['follower_loading']={k:value.tolist() if isinstance(value,np.ndarray) else value for k,value in follower_audit.items()}
        moment=support_m+face_m+np.array(load['moment_nmm']);scale=max(np.linalg.norm(load['moment_nmm']),np.linalg.norm(load['force_n'])*49.8,1.)
        merr=float(np.linalg.norm(moment)/scale);member={}
        for b in m['rigid_bodies']:
            meta=next(q for q in manifest['rigid_bodies'] if q['name']==b['name']);ids=np.setdiff1d(b['nodes'],meta.get('target_native_PILO_managed_nodes',[]))
            predicted=x[ids]@rot[b['name']].T+shift[b['name']];member[b['name']]=float(np.max(np.linalg.norm(x[ids]+u[ids]-predicted,axis=1)))
        native=np.loadtxt(case/'pilot_applied_wrench.csv',delimiter=',',ndmin=2)
        pilotok=bool(native.shape==(1,7) and np.allclose(native[0,1:4],0,atol=1e-9) and np.allclose(native[0,4:],load['moment_nmm'],atol=1e-6))
        contacts=[]
        for i,c in enumerate(m['contacts']):
            raw=np.loadtxt(case/('contact_%d_integration.csv'%i),delimiter=',',ndmin=2);assert raw.shape==(manifest['contacts'][i]['contact_elements'],12) and np.isfinite(raw).all()
            cp,delta,k=raw[:,:4],raw[:,4:8],raw[:,8:];kn=c['normal_stiffness_mpa_per_mm'];active=cp>1e-8
            if c.get('normal_response') in ('rigid_hard_contact','rigid_bone_penalty_stop'):
                statuses=np.loadtxt(case/('contact_%d_status.csv'%i),delimiter=',',ndmin=2)
                assert statuses.shape==delta.shape and np.isfinite(statuses).all()
                closed=statuses>=2;penetration=max(float(delta[closed].max()),0.) if closed.any() else 0.
                penalty=c.get('normal_response')=='rigid_bone_penalty_stop'
                law=float(np.abs(cp[closed]-kn*np.maximum(delta[closed],0)).max()/max(float(cp.max()),1e-8)) if closed.any() else 0.
                kerr=float(np.abs(k[active]-kn).max()/kn) if active.any() else 0.
                contacts.append({'name':c['name'],'kind':'actual rigid bone numerical contact stop','max_contact_pressure_mpa':float(cp.max()),
                    'max_numerical_penetration_mm':penetration,'penetration_gate_mm':.002,'passed':penetration<=.002 and float(cp.min())>=-1e-8 and (not penalty or (law<.02 and kerr<1e-6)),
                    'minimum_contact_pressure_mpa':float(cp.min()),
                    'penalty_law_error':law if penalty else None,'active_kn_error':kerr if penalty else None,
                    'raw_unpaired_open_penetration_max_mm':float(delta[~closed].max()) if (~closed).any() else 0.,
                    'pressure_scope':'constraint contact pressure, not validated tissue stress'})
                continue
            strain=max(float(delta.max()),0.)/c['foundation_thickness_mm'];law=float(np.abs(cp-kn*np.maximum(delta,0)).max()/max(float(cp.max()),1e-8))
            kerr=float(np.abs(k[active]-kn).max()/kn) if active.any() else 0.
            contacts.append({'name':c['name'],'max_pressure_mpa':float(cp.max()),'max_compression_strain':strain,'law_error':law,
                'active_kn_error':kerr,'passed':strain<=.2 and law<.02 and kerr<1e-6})
        springs=[];states=np.loadtxt(case/'spring_state.csv',delimiter=',',ndmin=2)
        for s in manifest.get('generalized_springs',[]):
            row=states[states[:,0]==s['element_id']][0];ids=m['links'][s['link_row_zero_based']]['nodes']
            ext=np.linalg.norm((x+u)[ids[1]]-(x+u)[ids[0]])-np.linalg.norm(x[ids[1]]-x[ids[0]])
            f=s['k_n_per_mm']*max(ext,0.);ok=abs(row[2]-f)<max(1e-4,f*1e-4) and abs(row[1]-ext)<1e-5
            springs.append({'name':s['name'],'force_n':float(row[2]),'extension_mm':float(ext),'passed':bool(ok)})
        minlink=float(np.min(np.loadtxt(case/'link_force.csv',delimiter=',')));host=float(np.max(np.abs(np.loadtxt(case/'foundation_shell_host_energy.csv',delimiter=','))))
        checks={'complete':True,'face_force':force_error<1e-8,'pilot_moment':pilotok,'neutral_reference_saved_and_declared':bool(neutral_ok),'compression_preload_saved':bool(preload_ok),'force_balance':float(np.linalg.norm(resultant))<.05,
            'finite_moment_balance':merr<.01,'rigid_members':max(member.values())<=.001,'positive_J':audit['quadratic_sampling']['passed'],
            'contacts':all(c['passed'] for c in contacts),'springs':all(s['passed'] for s in springs),'tension_only':minlink>=-.01,'rigid_host_energy':host<1e-6}
        if follower_audit is not None:checks['follower_actuator_force_and_kinematics']=follower_audit['passed']
        try:
            from geometry_review import loaded_review
            screen=loaded_review(folder.parent.parent,m,u);v['loaded_bone_screen']=screen;checks['loaded_bones_no_confirmed_intrusion']=screen['passed']
            nscreen=loaded_review(folder.parent.parent,m,neutral);v['unloaded_equilibrium_bone_screen']=nscreen;checks['unloaded_bones_no_confirmed_intrusion']=nscreen['passed']
        except Exception as error:
            v['loaded_bone_screen_error']=str(error);checks['loaded_bones_no_confirmed_intrusion']=False
        v.update(ROM=rom,force_residual_n=float(np.linalg.norm(resultant)),moment_residual_nmm=moment.tolist(),moment_residual_fraction=merr,
            rigid_member_max_error_mm=member,contacts=contacts,springs=springs,checks=checks,quality_passed=all(checks.values()))
        try:v['outcomes']=outcomes(m,u,case)
        except Exception as ex:v['outcome_error']=str(ex);v['quality_passed']=False
        if v.get('outcomes'):
            try:
                from field_preview import export as export_fields
                export_fields(case,m,u)
            except Exception as ex:v['field_preview_error']=str(ex)
    result['all_computed_quality_passed']=bool(result['cases']) and all(v.get('quality_passed',False) for v in result['cases'].values())
    result['full_L3_L5_ROM_band_passed']=p['study_mode']=='validation' and result['all_computed_quality_passed'] and len(result['cases'])==4 and all(r['reference_band_passed'] for v in result['cases'].values() for r in v['ROM'].values())
    result['ROM_target_is_acceptance_gate']=False
    write(folder/'results.json',result);return result

def outcomes(m,u,case,*,save_native_fields=True,field_components=None):
    roles=m.get('tissue_roles',m['materials'])
    if field_components is None:
        stress=parse_presol(case/'solid_s.txt',m);strain=parse_presol(case/'solid_e.txt',m)
    else:
        stress,strain=field_components
        assert stress.shape==strain.shape==(len(m['cells']),4,6)
    st=tensor(stress);ev=np.linalg.eigvalsh(st);vm=np.sqrt(((ev[...,0]-ev[...,1])**2+(ev[...,1]-ev[...,2])**2+(ev[...,2]-ev[...,0])**2)/2)
    principal=np.linalg.eigvalsh(tensor(strain,True))[...,-1];pressure=-np.trace(st,axis1=-2,axis2=-1)/3
    x=np.array(m['points']);corners=x[m['cells']];volume=np.linalg.det(np.stack([corners[:,i]-corners[:,0] for i in [1,2,3]],axis=-1))/6
    centers=corners.mean(1)+m['ras_origin_mm'];result={}
    rot,shift,_=kinematics(m,u)
    for d in m['anatomy']['discs']:
        comp=next(c for c in m['components'] if c['name']==d['name']);lo=comp['node_offset'];hi=lo+comp['node_count'];own=np.all((m['cells']>=lo)&(m['cells']<hi),axis=1)
        af=own&(roles==3);np_mask=own&(roles==4);posterior=(centers[:,1]-d['center_xy'][1])/d['radii_xy'][1]<=-1/3
        assert np.any(af&posterior) and np.any(np_mask)
        meanvm=float(np.average(vm[np_mask].mean(1),weights=volume[np_mask]));meanp=float(np.average(pressure[np_mask].mean(1),weights=volume[np_mask]))
        # Exterior AF faces only; include all quadratic midside nodes.
        pattern=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]]);faces=m['cells'][own][:,pattern].reshape(-1,3)
        ownerids=np.repeat(np.flatnonzero(own),4);_,first,counts=np.unique(np.sort(faces,axis=1),axis=0,return_index=True,return_counts=True)
        keep=first[counts==1];faces=faces[keep[roles[ownerids[keep]]==3]]
        edges={tuple(sorted((int(row[i]),int(row[j])))):int(row[4+k]) for row in m['quadratic_cells'][own] for k,(i,j) in enumerate(fe.quadratic.EDGES)}
        ids=np.unique(np.r_[faces.ravel(),[edges[tuple(sorted((int(f[i]),int(f[j]))))] for f in faces for i,j in [(0,1),(1,2),(0,2)]]])
        globalx=x[ids]+m['ras_origin_mm'];ids=ids[(globalx[:,1]-d['center_xy'][1])/d['radii_xy'][1]<=-1/3];globalx=x[ids]+m['ras_origin_mm']
        from spinefe.components import evaluate
        bottom=evaluate(d['bottom_surface'],globalx[:,:2]);top=evaluate(d['top_surface'],globalx[:,:2]);f=np.clip((globalx[:,2]-bottom)/(top-bottom),0,1)
        lower=x[ids]@rot[d['lower']].T+shift[d['lower']];upper=x[ids]@rot[d['upper']].T+shift[d['upper']]
        ref=lower*(1-f[:,None])+upper*f[:,None];direction=(1-f[:,None])*(rot[d['lower']]@np.array([0.,-1,0]))+f[:,None]*(rot[d['upper']]@np.array([0.,-1,0]));direction/=np.linalg.norm(direction,axis=1)[:,None]
        bulge=np.einsum('ij,ij->i',x[ids]+u[ids]-ref,direction)
        result[d['name']]={'posterior_AF_peak_von_mises_mpa':float(vm[af&posterior].max()),
            'NP_reference_volume_weighted_mean_von_mises_mpa':meanvm,'NP_reference_volume_weighted_mean_hydrostatic_compression_mpa':meanp,
            'AF_max_principal_elastic_strain_percent':float(principal[af].max()*100),
            'posterior_AF_max_principal_elastic_strain_percent':float(principal[af&posterior].max()*100),
            'posterior_nonaffine_bulge_mm':max(float(bulge.max()),0.),'posterior_region':'stress/strain elements selected by centroid normalized RAS Y <= -1/3; bulge nodes by their own normalized Y',
            'bulge_definition':'outer AF displacement along interpolated posterior direction after removing interpolated endplate rigid motion',
            'field_definition':'unaveraged ERESX,NO native element-node integration-point copies; four corner records per tetrahedron; reference-volume weighting',
            'bone_stress_available':False}
    if save_native_fields:
        np.savez_compressed(case/'native_fields.npz',stress_mpa=stress,elastic_strain=strain,vm_mpa=vm,principal_elastic_strain=principal)
    return result

def solve(folder,executable=None):
    folder=Path(folder);p=read(folder/'protocol.json');exe=Path(executable or p.get('ansys_executable',fe.previous.EXE))
    if not exe.is_file():raise FileNotFoundError('ANSYS executable unavailable: '+str(exe))
    import psutil,subprocess,threading
    if any((z.info['name'] or '').lower()=='ansys241.exe' for z in psutil.process_iter(['name'])):raise RuntimeError('Another native ANSYS solver is active; wait for it to finish')
    from contextlib import contextmanager
    @contextmanager
    def lock():
        path=folder.parent.parent/'native_solver.lock'
        if path.exists():
            owner=int(path.read_text().strip())
            if psutil.pid_exists(owner):raise RuntimeError('Another DHI worker owns the solver lock')
            path.unlink()
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL)
        with os.fdopen(fd,'w') as f:f.write(str(os.getpid()))
        try:yield
        finally:
            if path.exists() and path.read_text().strip()==str(os.getpid()):path.unlink()
    with lock():
        for name in p['loads']:
            case=folder/'FE/cases'/name
            if (case/'execution.json').exists():
                if not fe.quadratic.inspect_completed(case,fe.solver)['completed']:raise RuntimeError('A failed/incomplete case is preserved: '+str(case))
                continue
            print('[ANSYS] '+LABEL[name],flush=True)
            manifest=read(case/'case_manifest.json')
            print('[加载] 材料线弹性；整体为含接触的非线性静力求解；%d个载荷阶段。自动子步处理接触开闭、韧带只拉及有限转动；TIME是加载进度，不是物理时间。'%manifest['loading_stages'],flush=True)
            stop_monitor=threading.Event()
            def monitor(case=case,name=name):
                previous=None
                while not stop_monitor.wait(30):
                    try:
                        rows=[r.split() for r in (case/'result.mntr').read_text(errors='replace').splitlines() if re.match(r'^\s*\d+\s+\d+\s+\d+\s+\d+\s+\d+\s+',r)]
                        if not rows:continue
                        row=rows[-1];t=float(row[6]);key=(row[0],row[1],row[4])
                        if key==previous:continue
                        previous=key;load=p['loads'][name]
                        fscale,mscale=load_fractions(t,load,p.get('solve_neutral_equilibrium',True))
                        force=np.linalg.norm(load['force_n'])*fscale;moment=np.linalg.norm(load['moment_nmm'])*mscale/1000
                        has_f=bool(np.any(load['force_n']));has_m=bool(np.any(load['moment_nmm']))
                        stage=('压缩阶段' if has_f and (not has_m or t<=.5) else '保持压缩并加载弯矩' if has_f else '纯力矩阶段')
                        print('[进度] '+LABEL[name]+' / '+stage+'：已收敛载荷 %.1f N，%.3f N·m；累计迭代 %s'%(force,moment,row[4]),flush=True)
                    except (OSError,ValueError,IndexError):pass
            observer=threading.Thread(target=monitor,daemon=True);observer.start()
            try:fe.solver.run_case(case,exe,p['solver_controls'])
            except (ValueError,TimeoutError,subprocess.TimeoutExpired) as error:
                write(case/'worker_completion_note.json',{'native_driver_message':str(error),
                    'original_outputs_preserved':True,'quadratic_full_load_review_follows':True})
            finally:stop_monitor.set();observer.join(timeout=1)
            strict=fe.quadratic.inspect_completed(case,fe.solver)
            print('[ANSYS] completed='+str(strict['completed']),flush=True)
            result=assess(folder)
            from dhi_report import render
            render(folder)
            if not result['cases'][name].get('quality_passed',False):
                print('[ANSYS] 当前工况未通过质量检查，停止后续工况，保留原始证据。',flush=True)
                return result
        return assess(folder)
