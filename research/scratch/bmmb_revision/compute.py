"""Additive BMMB ablations. Raw archived labels and patient identifiers stay unchanged."""
from pathlib import Path
import sys,os,json,pickle,time
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor,as_completed
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
R=Path(__file__).resolve().parent;BASE=R.parents[1]
sys.path[:0]=[str(BASE),str(R.parent/'cmpb_submission_revision')]
import recompute as rc
import parameterized as pb
import measurement_prior as prior
import numpy as np
CASES=rc.ca.APPROVED
PAIRED=rc.PAIRED
ATLAS=None
METRICS=[a[0] for a in rc.ca.METRICS]

def extra_rows(model,carriers,rm,compression):
    output=pb.fe.output_rows_original(model,carriers,rm,compression)
    anatomy={d['name']:d for d in model['anatomy']['discs']}
    for load,(direction,force,moment) in pb.fe.LOADS.items():
        if not load.startswith('study_'):continue
        state=rm.solve(pb.fe.SOLVER_PARAMS,direction if direction!='standing' else 'extension',moment_nm=moment,force=force*compression+1000*moment*pb.fe.MOMENTS[direction])
        assert state['mechanical_equilibrium_checks_passed']
        for level,c in zip(pb.fe.DISCS,carriers):
            _,eps,sig=pb.fe.fields(c,np.asarray(state['q12']))
            ids=c['ids'];corners=(model['points']+model['ras_origin_mm'])[model['cells'][ids]]
            d=anatomy[level]
            # Match the peak endpoint's posterior AF element selection, then
            # give its four Gauss points equal reference-volume weights.
            y=(corners[:,:,1]-d['center_xy'][1])/d['radii_xy'][1]
            mask=(c['role']==3)&(y.mean(1)<=-1/3)
            assert mask.any(),(level,model['ras_origin_mm'],d['center_xy'])
            vm=pb.fe.vm(sig[mask]);weights=np.broadcast_to(c['vol'][mask,None]/4,vm.shape)
            flat=vm.ravel();w=weights.ravel();order=np.argsort(flat)
            p95=float(np.interp(.95,np.cumsum(w[order])/w.sum(),flat[order]))
            output[load][level]['af_posterior_mean_vm_mpa']=float(np.average(vm,weights=weights))
            output[load][level]['af_posterior_p95_vm_mpa']=p95
    return output

pb.fe.output_rows_original=pb.fe.output_rows
pb.fe.output_rows=extra_rows

def job(j):
    global ATLAS
    dest=R/'labels'/(j['id']+'.json')
    if dest.exists():return json.loads(dest.read_text())
    t=time.perf_counter();row=PAIRED[j['case']];v=deepcopy(row['inputs'])
    if ATLAS is None:ATLAS=pb.study.geom.seed(pb.BUNDLE,24)
    if j['arm']=='reference':
        with (pb.BUNDLE/f'paired_CT13_20261118/cases/{j["case"]}/own_ct/research_model.pkl').open('rb') as f:model=pickle.load(f)
    elif j['arm']=='landmark':model=pb.make_model(row['landmarks'],ATLAS)
    elif j['arm']=='four':
        fitted=prior.fit([PAIRED[c] for c in CASES if c!=j['case']])
        model=pb.make_model(prior.predict(row['measurements'],fitted),ATLAS)
    else:model=pb.fe.new_model(v)
    if j['mode']=='fixed':v.update(rc.constants())
    if 'theta' in j:
        cut=int(np.min(model['quadratic_cells'][:,4:]));model['points']=model['points'][:cut]
        for b in model['rigid_bodies']:b['nodes']=np.asarray(b['nodes'])[np.asarray(b['nodes'])<cut]
        del model['quadratic_cells'];original_builder=pb.study.geom.build_disc
        def builder(disc,theta):return original_builder(disc,theta=theta,np_rings=j['rings'],af_rings=j['rings'],soft_layers=j['layers'],ep_layers=j['ep'])
        pb.study.geom.build_disc=builder
        try:model=pb.study.geom.remesh(model,j['theta'])
        finally:pb.study.geom.build_disc=original_builder
        model=pb.study.quad.elevate(pb.study.geom.calibrate_level(model,1.))
    gate=pb.study.quad.jacobian_check(model,np.zeros_like(model['points']))
    assert gate['passed'],(j,gate)
    y=pb.fe.fe(v,model)
    # flatten() keeps directional extras; add five-posture maxima explicitly.
    for level in pb.fe.DISCS:
        for m in ('af_posterior_mean_vm_mpa','af_posterior_p95_vm_mpa'):
            y[f'{level}/study_summary/{m}']=max(y[f'{level}/study_{d}/{m}'] for d in rc.ca.MOTIONS)
    r={**j,'inputs':v,'outputs':y,'nodes':len(model['points']),'elements':len(model['cells']),'jacobian_passed':True,'elapsed_s':time.perf_counter()-t}
    dest.parent.mkdir(exist_ok=True);dest.write_text(json.dumps(r,allow_nan=False))
    return r

def summarize():
    summary={'cases':CASES,'four_training':'12 remaining evaluation anatomies per held-out patient; no atlas patient added','n_per_endpoint':130,'modes':{},'mesh':[],'replay':[]}
    metrics=METRICS+['af_posterior_mean_vm_mpa','af_posterior_p95_vm_mpa']
    for mode in ('coupled','fixed'):
        rows={a:{c:json.loads((R/'labels'/f'{mode}_{c}_{a}.json').read_text())['outputs'] for c in CASES} for a in ('reference','dhi','four','landmark')}
        out={}
        for m in metrics:
            keys=[f'{l}/study_{d}/{m}' for l in pb.fe.DISCS for d in rc.ca.MOTIONS]
            ref=np.array([[rows['reference'][c][k] for k in keys] for c in CASES]);den=float(ref.mean());v={}
            for a in ('dhi','four','landmark'):
                pred=np.array([[rows[a][c][k] for k in keys] for c in CASES]);err=abs(pred-ref)
                v[a]={'MAE':float(err.mean()),'P95':float(np.quantile(err,.95)),'NMAE_percent':float(100*err.mean()/den)}
            for a in v:v[a]['reduction_percent']=100*(1-v[a]['MAE']/v['dhi']['MAE'])
            out[m]={'reference_mean':den,**v}
        summary['modes'][mode]=out
        for c in CASES:
            for a,old in [('reference','own_ct'),('dhi','dhi_reference'),('landmark','landmark_reference')]:
                original=PAIRED[c][old] if mode=='coupled' else (json.loads((R.parent/'cmpb_submission_revision/fe_labels'/f'fixed_reference_{c}.json').read_text())['outputs'] if a=='reference' else None)
                if original:summary['replay'].append({'case':c,'mode':mode,'arm':a,'max_abs_delta':max(abs(rows[a][c][k]-v) for k,v in original.items())})
    for c in ('P11','P22'):
        fine=json.loads((R/'labels'/f'mesh_{c}_48.json').read_text())
        for theta in (24,36,48):
            row=json.loads((R/'labels'/f'mesh_{c}_{theta}.json').read_text())
            for l in pb.fe.DISCS:
                for m in metrics+['sROM_deg']:
                    k=f'{l}/study_summary/{m}';value=row['outputs'][k];target=fine['outputs'][k]
                    summary['mesh'].append(dict(case=c,theta=theta,level=l,metric=m,value=value,percent_from_fine=100*abs(value-target)/abs(target),nodes=row['nodes'],elements=row['elements']))
    assert max(r['max_abs_delta'] for r in summary['replay'])<1e-7
    (R/'results.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('SUMMARY',json.dumps(summary['modes']),flush=True)

if __name__=='__main__':
    jobs=[dict(id=f'{mode}_{c}_{arm}',case=c,arm=arm,mode=mode) for mode in ('coupled','fixed') for c in CASES for arm in ('reference','dhi','four','landmark')]
    if '--mesh' in sys.argv:
        jobs=[dict(id=f'mesh_{c}_{t}',case=c,arm='landmark',mode='coupled',theta=t,rings=r,layers=l,ep=e) for c in ('P11','P22') for t,r,l,e in [(24,3,4,1),(36,4,6,2),(48,5,8,2)]]
    if '--summarize' in sys.argv:summarize();sys.exit()
    if '--probe' in sys.argv:
        r=job(jobs[0]);print(r['id'],r['elapsed_s'],list(r['outputs'].items())[-2:]);sys.exit()
    with ProcessPoolExecutor(max_workers=2 if '--mesh' in sys.argv else 4) as pool:
        for i,f in enumerate(as_completed([pool.submit(job,j) for j in jobs]),1):
            r=f.result()
            if i%8==0 or i==len(jobs):print(i,'/',len(jobs),r['id'],round(r['elapsed_s'],2),flush=True)
