"""Verbatim regional posterior-AF definitions used in the manuscript."""
import numpy as np

def add_regional_outputs(pb,model,carriers,rm,compression):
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
