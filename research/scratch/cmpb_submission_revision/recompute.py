"""Geometry-controlled FE trajectories and known-anatomy material propagation."""
from pathlib import Path
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
import os, sys, json, time, pickle
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
R=Path(__file__).resolve().parent
BASE=R.parents[1]
OLD=BASE/'scratch/r1_r2_ethics13_20261125'
sys.path[:0]=[str(BASE),str(OLD)]
import numpy as np
import parameterized as pb
import cohort13_analysis as ca
from inverse13_demo import encode, full_predictions, material_values
from scipy.stats import spearmanr, qmc
PAIRED=pb.load_json(BASE/'validation_14.json')['cases']
ATLAS=None

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def constants():
    return {f'{t}_E{s}_mpa':float(pb.fe.FROZEN['disc_E_scale'][i])*(3 if t=='AF' else 1)
            for i,s in enumerate(('34','45')) for t in ('AF','NP')}

def height_profile(profile,level,factor):
    """Scale disc separation; preserve lower endplate and translate superior anatomy.

    Facet centres interpolate the superior translation by their neutral height;
    footprint, facet normals/area/gap and the neighbouring disc height stay fixed.
    """
    p=deepcopy(profile); d=p['discs'][level]
    bottom=np.asarray(d['bottom_z_mm']); top=np.asarray(d['top_z_mm'])
    change=(factor-1)*(top-bottom); delta=float(change[0])
    d['top_z_mm']=(top+change).tolist()
    if level=='L4_L5':
        for side in ('bottom_z_mm','top_z_mm'):
            p['discs']['L3_L4'][side]=(np.asarray(p['discs']['L3_L4'][side])+delta).tolist()
    z0,z1=float(bottom[0]),float(top[0])
    for facet in p['facets'].values():
        f=np.clip((facet['center_mm'][2]-z0)/(z1-z0),0,1)
        facet['center_mm'][2]+=float(f*delta)
    p['load_center_mm'][2]+=delta
    return p

def task(job):
    global ATLAS
    key=job['id']; path=R/'fe_labels'/(key+'.json')
    if path.exists(): return pb.load_json(path)
    start=time.perf_counter(); case=job['case']; row=PAIRED[case]
    values=deepcopy(row['inputs'])
    if job['kind']=='fixed_reference':
        with (pb.BUNDLE/f'paired_CT13_20261118/cases/{case}/own_ct/research_model.pkl').open('rb') as f:model=pickle.load(f)
        values.update(constants())
    else:
        if ATLAS is None: ATLAS=pb.study.geom.seed(pb.BUNDLE,24)
        profile=row['landmarks']
        if job['kind']=='trajectory':
            level=job['level']; suffix='34' if level=='L3_L4' else '45'
            factor=job['ratio']/row['inputs']['DHI_ratio'+suffix]
            profile=height_profile(profile,level,factor)
            values['DHI_ratio'+suffix]=job['ratio']
            if job['coupling']=='inverse':
                for tissue in ('AF','NP'): values[f'{tissue}_E{suffix}_mpa']/=factor
        elif job['kind']=='material_spot':
            values=material_values(values,job['factors'])
        model=pb.make_model(profile,ATLAS)
    check=pb.study.quad.jacobian_check(model,np.zeros_like(model['points']))
    if not check['passed']: raise ValueError(f'{key}: invalid mesh')
    output=pb.fe.fe(values,model)
    result={**job,'inputs':values,'outputs':output,'jacobian_passed':True,'elapsed_s':time.perf_counter()-start}
    write(path,result)
    print(key,round(result['elapsed_s'],2),flush=True)
    return result

def jobs():
    out=[]
    for level in ca.LEVELS:
        for coupling in ('fixed','inverse'):
            for i,ratio in enumerate(np.linspace(.90,1.44,49)):
                out.append(dict(id=f'scan_P11_{level}_{coupling}_{i:02d}',kind='trajectory',case='P11',level=level,coupling=coupling,ratio=float(ratio)))
    out.extend(dict(id=f'fixed_reference_{case}',kind='fixed_reference',case=case) for case in ca.APPROVED)
    for i,case in enumerate(('P11','P22','P19')):
        scales=np.vstack([np.ones(4),.8+.4*qmc.Sobol(4,scramble=True,seed=261125+i).random_base2(3)])
        for j,f in enumerate(scales):out.append(dict(id=f'material_spot_{case}_{j:02d}',kind='material_spot',case=case,factors=f.tolist()))
    return out

def sensitivity_jobs():
    out=[]
    for case in ('P06','P11','P22'):
        for level in ca.LEVELS:
            suffix='34' if level=='L3_L4' else '45'
            for j,factor in enumerate((.99,1.,1.01)):
                out.append(dict(id=f'sensitivity_{case}_{level}_{j}',kind='trajectory',case=case,level=level,coupling='fixed',ratio=PAIRED[case]['inputs']['DHI_ratio'+suffix]*factor))
    return out

def associations():
    tests=[]
    for mode in ('fixed','coupled'):
        rows=[]
        for level in ca.LEVELS:
            for metric,label,unit in ca.METRICS:
                x=[]; y=[]
                for case in ca.APPROVED:
                    a=PAIRED[case]; m=a['measurements'][level]
                    x.append((m['a']+m['c'])/(m['n']+m['o']))
                    output=pb.load_json(R/'fe_labels'/f'fixed_reference_{case}.json')['outputs'] if mode=='fixed' else a['own_ct']
                    y.append(output[f'{level}/study_summary/{metric}'])
                rho,p=spearmanr(x,y)
                rows.append(dict(mode=mode,level=level,metric=metric,rho=float(rho),p=float(p),DHI=x,response=y))
        order=np.argsort([a['p'] for a in rows]);running=1.
        for k in range(len(order)-1,-1,-1):
            index=int(order[k]); running=min(running,rows[index]['p']*len(rows)/(k+1));rows[index]['q_BH']=running
        tests.extend(rows)
    write(R/'dhi_associations.json',dict(n_patients=13,tests_per_family=12,correction='BH separately within each 12-test modulus family',tests=tests))

def domain():
    bounds=dict(zip(pb.fe.FEATURES,pb.fe.BOUNDS)); rows=[]
    for case in ca.APPROVED:
        vals=PAIRED[case]['inputs']; violations={k:dict(value=vals[k],bounds=list(limits)) for k,limits in bounds.items() if not limits[0]<=vals[k]<=limits[1]}
        rows.append(dict(case=case,inside_box=not violations,violations=violations,inputs=vals))
    write(R/'domain_audit.json',dict(original_six_input_bounds=bounds,cases=rows,n_inside=sum(x['inside_box'] for x in rows)))

def uncertainty():
    records,x,y,heads,cases,inputs=ca.load_surrogate_data()
    base_mask=ca.baseline_mask(records,inputs)
    # Verify the baseline detector against the actual patient material inputs.
    for case in ca.APPROVED:
        i=np.flatnonzero(base_mask&(cases==case))[0]
        assert all(np.isclose(inputs[i][k],v,rtol=1e-10) for k,v in PAIRED[case]['inputs'].items())
    train=[];valid=[];test=[]
    for case in ca.APPROVED:
        indices=np.flatnonzero(cases==case).tolist();b=next(i for i in indices if base_mask[i]);v=next(i for i in indices if i!=b)
        test.append(b);valid.append(v);train.extend(i for i in indices if i not in (b,v))
    selected,candidates=ca.fit_select(x[train],y[train],x[valid],y[valid])
    models={}
    for name in sorted(set(selected)):
        m=candidates[name];m.fit(x[train+valid],y[train+valid]);models[name]=m
    result=dict(training='known anatomy; all 13 patient baseline material states withheld',n_fitting=len(train+valid),n_test=13,samples_per_case=16384,cases={})
    for k,case in enumerate(('P11','P22','P19')):
        f=.8+.4*qmc.Sobol(4,scramble=True,seed=251125+k).random_base2(14)
        vals=PAIRED[case]['inputs']; profile=PAIRED[case]['landmarks']
        features=np.asarray([encode(profile,material_values(vals,a)) for a in f])
        t=time.perf_counter();p=full_predictions(features,selected,models,heads);elapsed=time.perf_counter()-t
        bp=full_predictions(encode(profile,vals)[None,:],selected,models,heads)[0]
        spot=[pb.load_json(R/'fe_labels'/f'material_spot_{case}_{i:02d}.json') for i in range(9)]
        sp=full_predictions(np.asarray([encode(profile,a['inputs']) for a in spot]),selected,models,heads)
        endpoints={}
        for level in ca.LEVELS:
            for metric in ('np_mean_compression_mpa','posterior_bulge_mm'):
                key=f'{level}/study_summary/{metric}';j=heads.index(key);truth=np.asarray([a['outputs'][key] for a in spot])
                endpoints[key]=dict(p05=float(np.quantile(p[:,j],.05)),median=float(np.median(p[:,j])),p95=float(np.quantile(p[:,j],.95)),baseline_surrogate=float(bp[j]),baseline_parent=float(truth[0]),spot_MAE=float(np.abs(sp[:,j]-truth).mean()),spot_max_abs=float(np.abs(sp[:,j]-truth).max()),spot_fe=truth.tolist(),spot_surrogate=sp[:,j].tolist())
        result['cases'][case]=dict(elapsed_s=elapsed,endpoints=endpoints)
    write(R/'known_anatomy_uncertainty.json',result)

if __name__=='__main__':
    if '--summarize' in sys.argv:
        associations();domain();uncertainty()
    else:
        all_jobs=sensitivity_jobs() if '--sensitivity' in sys.argv else jobs();write(R/('sensitivity_plan.json' if '--sensitivity' in sys.argv else 'fe_plan.json'),all_jobs)
        with ProcessPoolExecutor(max_workers=4) as pool: results=list(pool.map(task,all_jobs))
        write(R/'fe_completed.json',dict(n_designs=len(results),n_load_solutions=9*len(results),all_meshes_passed=all(a['jacobian_passed'] for a in results)))
