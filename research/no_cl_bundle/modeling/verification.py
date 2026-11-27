"""Executable checks of DHI transformation and native tensor interpretation."""
from pathlib import Path
import copy,json,pickle,subprocess,os,time
import numpy as np
import geometry_model as g
import analysis_engine as a

def geometry_checks(root):
    base=g.seed(root);identity=g.morph(base,g.BASE_MEASURE);checks={}
    checks['identity_points_exact']=np.array_equal(base['points'],identity['points'])
    checks['identity_cells_exact']=np.array_equal(base['cells'],identity['cells'])
    cfg=copy.deepcopy(g.BASE_MEASURE)
    for k in ['a','c']:cfg['L3_L4'][k]*=1.1
    varied=g.morph(base,cfg);sh=varied['geometry_report']['DHI_morph']['bone_translation_z_mm']
    checks['independent_upper_disc_translation']=sh['L4']==0 and sh['L5']==0 and sh['L3']>0
    for b,b2 in zip(base['rigid_bodies'],varied['rigid_bodies']):
        ids=np.r_[b['pilot_node'],b['nodes']];expected=np.zeros(3);expected[2]=sh[b['name']]
        checks[b['name']+'_all_attached_points_follow_host']=bool(np.allclose(varied['points'][ids]-base['points'][ids],expected,atol=1e-12))
    for name in g.DISCS:
        p=varied['geometry_report']['DHI_morph']['disc_parameters'][name]
        checks[name+'_height_ratio_exact']=abs(p['achieved_area_weighted_height_ratio']-(1.1 if name=='L3_L4' else 1))<1e-12
    checks['ligament_properties_preserved']=all((x['young_mpa'],x['area_mm2'],x.get('generalized_stiffness_n_per_mm'))==(y['young_mpa'],y['area_mm2'],y.get('generalized_stiffness_n_per_mm')) for x,y in zip(base['links'],varied['links']))
    checks['reject_zero_input']=False
    try:g.dhi({'a':0,'c':8,'n':35,'o':35})
    except ValueError:checks['reject_zero_input']=True
    checks['reject_collapsed_disc']=False
    tiny=copy.deepcopy(g.BASE_MEASURE)
    for d in tiny:
        for k in ['a','c']:tiny[d][k]*=.01
    try:g.morph(base,tiny)
    except ValueError:checks['reject_collapsed_disc']=True
    from geometry_review import review
    checks['baseline_collision_screen']=review(root,identity)['passed']
    variant=copy.deepcopy(g.BASE_MEASURE)
    for d in variant:
        for k in ['a','c']:variant[d][k]*=1.1
    checks['raised_DHI_collision_screen']=review(root,g.morph(base,variant))['passed']
    return {'checks':checks,'passed':all(checks.values()),'scope':'geometry transport, exact ratio preservation, invalid input rejection; not ROM validation'}

def native_tensor_patch(root):
    import psutil
    assert not any((p.info['name'] or '').lower()=='ansys241.exe' for p in psutil.process_iter(['name']))
    from datetime import datetime
    dest=Path(root)/'verification'/('native_tensor_patch_'+datetime.now().strftime('%Y%m%d_%H%M%S'));dest.mkdir(parents=True,exist_ok=False)
    corners=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float);edges=a.fe.quadratic.EDGES
    x=np.vstack([corners,corners[edges].mean(1)])
    grad=np.array([[.01,.02,0],[0,-.003,0],[0,0,-.003]]);u=x@grad.T
    text='/BATCH\n/CLEAR,START\n/PREP7\nET,1,187\nKEYOPT,1,6,0\nMP,EX,1,100\nMP,PRXY,1,.3\n'
    for i,p in enumerate(x,1):text+='N,%d,%.16g,%.16g,%.16g\n'%tuple([i,*p])
    text+='TYPE,1\nMAT,1\nEN,1,1,2,3,4,5,6,7,8\nEMORE,9,10\n'
    for i,row in enumerate(u,1):
        for d,v in zip(['UX','UY','UZ'],row):
            if i==5 and d=='UZ':continue
            text+='D,%d,%s,%.16g\n'%(i,d,v)
    text+='FINISH\n/SOLU\nANTYPE,STATIC\nNLGEOM,OFF\nERESX,NO\nOUTRES,ALL,ALL\nTIME,1\nSOLVE\nFINISH\n/POST1\nSET,LAST\nRSYS,0\n/GRAPHICS,FULL\n/FORMAT,8,E,18,10\n'
    for name,item in [('solid_s','S'),('solid_e','EPEL')]:text+='/OUTPUT,%s,txt\nPRESOL,%s,COMP\n/OUTPUT\n'%(name,item)
    text+='FINISH\n/EXIT,NOSAVE\n';(dest/'patch.inp').write_bytes(text.encode('ascii'));(dest/'temp').mkdir()
    cmd=[str(a.fe.previous.EXE),'-b','-np','1','-smp','-m','1024','-j','patch','-i','patch.inp','-o','patch.out']
    start=time.perf_counter()
    with (dest/'launcher.log').open('w') as log:
        proc=subprocess.Popen(cmd,cwd=dest,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,env=dict(os.environ,TEMP=str(dest/'temp'),TMP=str(dest/'temp')))
        try:code=proc.wait(timeout=120)
        except BaseException:
            subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=log,stderr=subprocess.STDOUT);raise
    native=(dest/'patch.out').read_text(errors='replace');assert code==0 and '*** ERROR ***' not in native
    m={'cells':np.array([[0,1,2,3]])};s=a.parse_presol(dest/'solid_s.txt',m);e=a.parse_presol(dest/'solid_e.txt',m)
    strain=(grad+grad.T)/2;young=100.;nu=.3;mu=young/(2*(1+nu));lam=young*nu/((1+nu)*(1-2*nu));expected=2*mu*strain+lam*np.trace(strain)*np.eye(3)
    serr=float(np.max(np.abs(a.tensor(s)-expected)));eerr=float(np.max(np.abs(a.tensor(e,True)-strain)))
    stol=2*np.finfo(np.float32).eps*max(float(np.abs(expected).max()),1e-9)
    etol=2*np.finfo(np.float32).eps*max(float(np.abs(strain).max()),1e-9)
    report={'passed':serr<=stol and eerr<=etol,'stress_max_error_mpa':serr,'strain_tensor_max_error':eerr,
        'stress_tolerance_mpa':stol,'strain_tolerance':etol,
        'precision_basis':'two float32 machine-epsilon times tensor maximum; native RST component storage is single precision, printed with higher decimal precision; no ROM or physical QA thresholds changed',
        'expected_stress_mpa':expected,'expected_strain_tensor':strain,'elastic_modulus_mpa':young,'poisson':nu,
        'elapsed_seconds':time.perf_counter()-start,'native_input_sha256':a.fe.sha(dest/'patch.inp'),
        'purpose':'independent affine normal+shear strain patch; verify tensor parsing, component order and engineering shear conversion'}
    a.write(dest/'verification.json',report);return report

if __name__=='__main__':
    import sys
    root=Path(__file__).resolve().parent.parent;(root/'verification').mkdir(exist_ok=True)
    r=native_tensor_patch(root) if '--native' in sys.argv else geometry_checks(root)
    a.write(root/'verification'/('tensor_patch.json' if '--native' in sys.argv else 'geometry_checks.json'),r)
    print(json.dumps(r,ensure_ascii=False,default=lambda x:x.tolist(),indent=2))
    if not r['passed']:raise SystemExit(1)
