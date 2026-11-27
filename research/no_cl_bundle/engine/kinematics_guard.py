"""Reusable small-deformation applicability screen (not a clinical criterion).

No solver and no material fitting. Reports exact determinant volume change
alongside infinitesimal strain. Flags require a separate finite-motion check;
passing does not establish clinical or constitutive validity.
"""
import argparse,json,pickle
from pathlib import Path
import numpy as np

EDGES=((0,1),(1,2),(0,2),(0,3),(1,3),(2,3))
GAUSS=np.full((4,4),.1381966011250105);np.fill_diagonal(GAUSS,.5854101966249685)

def assess(model,U):
    x=np.asarray(model['points']);cells=np.asarray(model['cells']);q=np.asarray(model['quadratic_cells'])
    u=np.asarray(U)[:len(x)]
    assert q.shape==(len(cells),10) and np.array_equal(q[:,:4],cells)
    assert u.shape==x.shape and np.isfinite(u).all()
    coords=np.concatenate((np.ones((len(cells),4,1)),x[cells]),axis=-1)
    grad=np.linalg.inv(coords)[:,1:,:].transpose(0,2,1)
    shape=np.empty((len(cells),4,10,3));shape[:,:,:4]=(4*GAUSS[None,:,:,None]-1)*grad[:,None]
    for k,(a,b) in enumerate(EDGES):shape[:,:,4+k]=4*(GAUSS[None,:,a,None]*grad[:,None,b,:]+GAUSS[None,:,b,None]*grad[:,None,a,:])
    H=np.einsum('eni,egnj->egij',u[q],shape)
    J=np.linalg.det(np.eye(3)+H);eps=(H+H.swapaxes(-2,-1))/2
    principal=np.max(abs(np.linalg.eigvalsh(eps)),axis=-1);vol=np.linalg.det(np.transpose(x[cells[:,1:]]-x[cells[:,:1]],(0,2,1)))/6
    assert np.all(vol>0)
    roles=np.asarray(model['tissue_roles'] if 'tissue_roles' in model else model['materials']);result=[]
    def wp(v,w,f):
        order=np.argsort(v);return float(v[order][np.searchsorted(np.cumsum(w[order]),f*w.sum())])
    for disc in model['anatomy']['discs']:
        comp=next(c for c in model['components'] if c['name']==disc['name']);lo=comp['node_offset'];hi=lo+comp['node_count']
        own=np.all((cells>=lo)&(cells<hi),axis=1)
        for role,name in ((3,'AF'),(4,'NP')):
            mask=own&(roles==role);weights=np.repeat(vol[mask]/4,4)
            exact=J[mask].ravel()-1;linear=np.trace(H[mask],axis1=-2,axis2=-1).ravel()
            difference=exact-linear
            mean_exact=float(np.average(exact,weights=weights));mean_linear=float(np.average(linear,weights=weights))
            strain95=wp(principal[mask].ravel(),weights,.95);nonpositive=int(np.count_nonzero(J[mask]<=0))
            flags=[]
            if nonpositive:flags.append('nonpositive_deformed_J')
            if strain95>.15:flags.append('principal_strain_P95_above_engineering_screen')
            if name=='NP' and abs(mean_exact-mean_linear)>.005:flags.append('mean_nucleus_volume_linearization_difference_above_0p5_percentage_point')
            if name=='NP' and wp(abs(difference),weights,.95)>.02:flags.append('local_nucleus_volume_linearization_difference_P95_above_2_percentage_points')
            result.append({'disc':disc['name'],'tissue':name,'strain_absolute_principal_P95':strain95,
                'actual_volume_change_percent':100*mean_exact,'linearized_volume_change_percent':100*mean_linear,
                'volume_linearization_difference_percentage_points':100*(mean_exact-mean_linear),
                'local_volume_difference_absolute_P95_percentage_points':100*wp(abs(difference),weights,.95),
                'nonpositive_J_samples':nonpositive,'requires_finite_motion_verification':bool(flags),'flags':flags})
    return {'requires_finite_motion_verification':any(r['requires_finite_motion_verification'] for r in result),
        'rows':result,'thresholds_are_engineering_screen_not_clinical_limits':True,
        'thresholds':{'principal_absolute_strain_P95':.15,'NP_mean_J_trace_difference':.005,'NP_local_J_trace_absolute_difference_P95':.02},
        'volume_definition':'Exact determinant volume implied by the computed displacement field, not an observed patient measurement.',
        'passing_screen_is_not_validation':True,'automatic_parameter_adjustment':False,'clinical_validation':False}

def self_test():
    # Exact quadratic affine gradients; the finite determinant must obey rigid
    # motion invariance and a uniform 1% compression gives J=0.99.
    from scipy.spatial.transform import Rotation
    corners=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
    x=np.vstack((corners,[(corners[a]+corners[b])/2 for a,b in EDGES]))
    def sample(A):
        C=np.concatenate((np.ones((4,1)),corners),axis=1);g=np.linalg.inv(C)[1:,:].T
        shape=np.empty((4,10,3));shape[:,:4]=(4*GAUSS[:,:,None]-1)*g[None]
        for k,(a,b) in enumerate(EDGES):shape[:,4+k]=4*(GAUSS[:,a,None]*g[b]+GAUSS[:,b,None]*g[a])
        H=np.einsum('ni,gnj->gij',x@A.T-x,shape)
        return np.linalg.det(np.eye(3)+H)
    R=Rotation.from_rotvec([.3,.4,-.2]).as_matrix()
    rigid=float(np.max(abs(sample(R)-1)));compression=float(np.max(abs(sample(np.diag([1.,1.,.99]))-.99)))
    assert rigid<1e-12 and compression<1e-12
    return {'passed':True,'rigid_J_error':rigid,'uniform_compression_J_error':compression}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--model',type=Path);parser.add_argument('--fields',type=Path)
    parser.add_argument('--output',type=Path);parser.add_argument('--self-test',action='store_true');a=parser.parse_args()
    if a.self_test:print(json.dumps(self_test(),indent=2));raise SystemExit(0)
    if any(v is None for v in (a.model,a.fields,a.output)):parser.error('--model --fields --output required')
    with a.model.open('rb') as stream:m=pickle.load(stream)
    with np.load(a.fields,allow_pickle=False) as values:result=assess(m,values['U'])
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps({'requires_finite_motion_verification':result['requires_finite_motion_verification'],'output':str(a.output)},ensure_ascii=False))
