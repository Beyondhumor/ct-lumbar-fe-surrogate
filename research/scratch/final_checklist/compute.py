"""Additive, independently cached sensitivity checks; never overwrite parent labels."""
from pathlib import Path
import os,sys,json,pickle,time
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor,as_completed
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
R=Path(__file__).resolve().parent;BASE=R.parents[1]
sys.path[:0]=[str(BASE),str(R.parent/'cmpb_submission_revision')]
import recompute as rc
import parameterized as pb
import numpy as np
ATLAS=None

def job(j):
    global ATLAS
    path=R/'labels'/(j['id']+'.json')
    if path.exists():return json.loads(path.read_text())
    t=time.perf_counter();a=rc.PAIRED[j['case']];v=deepcopy(a['inputs'])
    if ATLAS is None:ATLAS=pb.study.geom.seed(pb.BUNDLE,24)
    if j['kind']=='scan':
        p=rc.height_profile(a['landmarks'],j['level'],j['ratio']/v['DHI_ratio'+j['suffix']])
        if j['mode']=='inverse':
            for tissue in ('AF','NP'):v[f'{tissue}_E{j["suffix"]}_mpa']*=v['DHI_ratio'+j['suffix']]/j['ratio']
        v['DHI_ratio'+j['suffix']]=j['ratio'];m=pb.make_model(p,ATLAS)
    elif j['arm']=='reference':
        with (pb.BUNDLE/f'paired_CT13_20261118/cases/{j["case"]}/own_ct/research_model.pkl').open('rb') as f:m=pickle.load(f)
    elif j['arm']=='landmark':m=pb.make_model(a['landmarks'],ATLAS)
    else:m=pb.fe.new_model(v)
    if j['kind'] in ('mesh','mesh3d'):
        # remesh() accepts T4; discard old T10 midside nodes before regeneration.
        cut=int(np.min(m['quadratic_cells'][:,4:]));m['points']=m['points'][:cut]
        for body in m['rigid_bodies']:body['nodes']=np.asarray(body['nodes'])[np.asarray(body['nodes'])<cut]
        del m['quadratic_cells']
        if j['kind']=='mesh3d':
            original_builder=pb.study.geom.build_disc
            def refined_builder(disc,theta):return original_builder(disc,theta=theta,np_rings=j['rings'],af_rings=j['rings'],soft_layers=j['soft_layers'],ep_layers=j['ep_layers'])
            pb.study.geom.build_disc=refined_builder
            try:m=pb.study.geom.remesh(m,j['theta'])
            finally:pb.study.geom.build_disc=original_builder
        else:m=pb.study.geom.remesh(m,j['theta'])
        m=pb.study.geom.calibrate_level(m,1.)
        m=pb.study.quad.elevate(m)
    f=j.get('stiffness_factor',1.)
    for l in m['links']:
        if 'generalized_stiffness_n_per_mm' in l:l['generalized_stiffness_n_per_mm']*=f
        else:l['young_mpa']*=f
    gate=pb.study.quad.jacobian_check(m,np.zeros_like(m['points']))
    if not gate['passed']:raise ValueError((j['id'],gate))
    y=pb.fe.fe(v,m)
    r={**j,'inputs':v,'outputs':y,'mesh_nodes':len(m['points']),'mesh_elements':len(m['cells']),'jacobian_passed':True,'elapsed_s':time.perf_counter()-t}
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(r,allow_nan=False),encoding='utf8')
    return r

def plan(mode):
    if mode=='probe':return [dict(id=f'probe_P11_{f:g}',kind='stiffness',case='P11',arm='landmark',stiffness_factor=f) for f in (.5,1.,2.,4.,8.,16.,32.)]
    if mode=='robustness':return [dict(id=f'lig_{c}_{a}_{f:g}',kind='stiffness',case=c,arm=a,stiffness_factor=f) for c in rc.ca.APPROVED for a in ('reference','landmark','dhi') for f in (.5,1.,2.)]
    if mode=='mesh':return [dict(id=f'mesh_P11_{theta}',kind='mesh',case='P11',arm='landmark',theta=theta) for theta in (24,36,48)]
    if mode=='mesh3d':return [dict(id=f'mesh3d_P11_{theta}',kind='mesh3d',case='P11',arm='landmark',theta=theta,rings=rings,soft_layers=layers,ep_layers=ep) for theta,rings,layers,ep in [(24,3,4,1),(36,4,6,2),(48,5,8,2)]]
    if mode=='scan':return [dict(id=f'scan_{c}_{l}_{mode}_{i:02}',kind='scan',case=c,level=l,suffix=s,mode=mode,ratio=float(v)) for c in ('P06','P22') for l,s in zip(rc.ca.LEVELS,('34','45')) for mode in ('fixed','inverse') for i,v in enumerate(np.linspace(.9,1.44,49))]
    raise ValueError(mode)

if __name__=='__main__':
    mode=sys.argv[1];jobs=plan(mode);R.mkdir(exist_ok=True)
    (R/f'{mode}_plan.json').write_text(json.dumps(jobs,indent=2))
    out=[]
    with ProcessPoolExecutor(max_workers=2 if mode=='mesh3d' else 4) as pool:
        futures={pool.submit(job,j):j for j in jobs}
        for future in as_completed(futures):
            r=future.result();out.append(r)
            if mode=='probe':print(r['id'],{k:round(v,3) for k,v in r['outputs'].items() if '/rom_' in k and k.endswith('ROM_deg') and 'summary' not in k},flush=True)
            elif len(out)%8==0 or len(out)==len(jobs):print(mode,len(out),'/',len(jobs),flush=True)
    (R/f'{mode}_completed.json').write_text(json.dumps(dict(n_designs=len(out),n_loads=9*len(out),all_meshes_passed=True)))
