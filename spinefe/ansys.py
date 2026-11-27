import json
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from .common import require,write_json


def nodal_wrench(points,force,moment):
    """Minimum norm nodal forces matching the six requested resultants exactly."""
    r=points-points.mean(0);n=len(r)
    a=np.zeros((6,3*n))
    for k,(x,y,z) in enumerate(r):
        a[:3,3*k:3*k+3]=np.eye(3)
        a[3:,3*k:3*k+3]=[[0,-z,y],[z,0,-x],[-y,x,0]]
    b=np.r_[force,moment]
    require(np.linalg.matrix_rank(a)==6,'Load patch cannot transmit all wrench components')
    f=np.linalg.lstsq(a,b,rcond=None)[0].reshape(-1,3)
    require(np.allclose(f.sum(0),force,atol=1e-6),'Force resultant mismatch')
    require(np.allclose(np.cross(r,f).sum(0),moment,atol=1e-5),'Moment resultant mismatch')
    return f


def write_component(f,name,ids,entity='ELEM'):
    f.write(f'{entity[0]}SEL,NONE\n')
    for k in ids:f.write(f'{entity[0]}SEL,A,{entity},,{int(k)+1}\n')
    f.write(f'CM,{name},{entity}\nALLSEL,ALL\n')


def export(model,cfg,out):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    linear=cfg.get('analysis_type','linear_elastic')=='linear_elastic'
    points,cells=model['points'],model['cells'];n=len(points)
    with (out/'model.inp').open('w',encoding='ascii') as f:
        f.write('/BATCH\n/CLEAR,START\n/FILNAME,model\n/NOPR\n/PREP7\n')
        f.write('ET,1,'+{'tet10':'187','tet4':'285','hex8':'185'}[model['element']]+'\n')
        if model['element']!='tet4':f.write('KEYOPT,1,6,1\n')
        f.write('ET,2,180\n')
        for mat,v in cfg['materials'].items():
            f.write(f'MP,EX,{mat},{v["young_mpa"]}\nMP,PRXY,{mat},{v["poisson"]}\n')
        for i,p in enumerate(points,1):f.write(f'N,{i},{p[0]:.10g},{p[1]:.10g},{p[2]:.10g}\n')
        f.write('TYPE,1\n')
        previous=None
        for i,(c,mat) in enumerate(zip(cells,model['materials']),1):
            if mat!=previous:f.write(f'MAT,{mat}\n');previous=mat
            f.write('EN,'+str(i)+','+','.join(str(k+1) for k in c[:8])+'\n')
            if len(c)>8:f.write('EMORE,'+','.join(str(k+1) for k in c[8:])+'\n')
        # Material/region node sets remain traceable in MAPDL and Mechanical imported meshes.
        for region,info in model['region_info'].items():
            write_component(f,info['name'].upper(),np.flatnonzero(model['regions']==region))
        write_component(f,'FIXED_ENDPLATE',model['fixed'],'NODE')
        write_component(f,'LOAD_ENDPLATE',model['load'],'NODE')
        for k,lig in enumerate(model['ligaments'],1):
            mat=100+k;section=k
            f.write(f'MP,EX,{mat},{lig["young_mpa"]}\nMP,PRXY,{mat},0.3\nSECTYPE,{section},LINK\nSECDATA,{lig["area_mm2"]}\nSECCONTROL,,{0 if linear else 1}\nTYPE,2\nMAT,{mat}\nSECNUM,{section}\n')
            f.write(f'EN,{len(cells)+k},{lig["nodes"][0]+1},{lig["nodes"][1]+1}\n')
        f.write('CMSEL,S,FIXED_ENDPLATE\nD,ALL,UX,0\nD,ALL,UY,0\nD,ALL,UZ,0\nALLSEL,ALL\nFINISH\nSAVE,model,db\nCDWRITE,DB,model,cdb\n')
    checks={}
    controls=cfg.get('solver_controls',{})
    large=False if linear else bool(controls.get('large_deflection',True))
    initial=int(controls.get('initial_substeps',5));iterations=int(controls.get('max_iterations',20))
    require(1<=initial<=100 and 5<=iterations<=100,'Invalid solver substep/iteration controls')
    write_json(out/'solver_controls.json',{'analysis_type':'linear_elastic' if linear else 'nonlinear','initial_substeps':1 if linear else initial,'maximum_substeps':1 if linear else 100,'max_iterations':None if linear else iterations,'large_deflection':large,'line_search':not linear})
    with (out/'solve.inp').open('w',encoding='ascii') as f:
        f.write('/INPUT,model,inp\n')
        for case,v in cfg['loads'].items():
            require(case.isascii() and case.isidentifier(),'Case names must be ASCII identifiers')
            forces=nodal_wrench(points[model['load']],v['force_n'],v['moment_nmm'])
            checks[case]={'force_n':forces.sum(0),'moment_nmm':np.cross(points[model['load']]-points[model['load']].mean(0),forces).sum(0)}
            f.write(f'FINISH\n/CLEAR,NOSTART\nRESUME,model,db\n/FILNAME,{case}\n/SOLU\nANTYPE,STATIC\nNLGEOM,{"ON" if large else "OFF"}\n')
            f.write('AUTOTS,OFF\nNSUBST,1,1,1\n' if linear else f'NROPT,FULL\nLNSRCH,ON\nAUTOTS,ON\nNSUBST,{initial},100,1\nNEQIT,{iterations}\n')
            f.write('KBC,0\nOUTRES,ALL,LAST\n')
            f.write('FDELE,ALL,ALL\n')
            for node,load in zip(model['load'],forces):
                for dof,value in zip(['FX','FY','FZ'],load):
                    if abs(value)>1e-12:f.write(f'F,{node+1},{dof},{value:.10g}\n')
            f.write('TIME,1\nSOLVE\nFINISH\n/POST1\nSET,LAST\n')
            f.write(f'*GET,solvetime,ACTIVE,0,SET,TIME\n*CFOPEN,{case}_time,txt\n*VWRITE,solvetime\n(E22.14)\n*CFCLOS\n')
            for axis in ['X','Y','Z']:
                f.write(f'*DIM,DU{axis}ARR,ARRAY,{n}\n*VGET,DU{axis}ARR(1),NODE,1,U,{axis}\n')
            f.write(f'*CFOPEN,{case}_displacement,csv\n*VLEN,{n}\n*VWRITE,DUXARR(1),DUYARR(1),DUZARR(1)\n(E22.14,",",E22.14,",",E22.14)\n*CFCLOS\n')
            # Element stresses without averaging between different materials.
            f.write('ALLSEL,ALL\nESEL,S,TYPE,,1\nETABLE,SX,S,X\nETABLE,SY,S,Y\nETABLE,SZ,S,Z\nETABLE,SEQV,S,EQV\n')
            for var,label in [('SXARR','SX'),('SYARR','SY'),('SZARR','SZ'),('VMARR','SEQV')]:
                f.write(f'*DIM,{var},ARRAY,{len(cells)}\n*VGET,{var}(1),ELEM,1,ETAB,{label}\n')
            f.write(f'*CFOPEN,{case}_stress,csv\n*VLEN,{len(cells)}\n*VWRITE,SXARR(1),SYARR(1),SZARR(1),VMARR(1)\n(E22.14,",",E22.14,",",E22.14,",",E22.14)\n*CFCLOS\n')
            f.write(f'ALLSEL,ALL\n*CFOPEN,{case}_reaction,csv\n')
            for node in model['fixed']:
                f.write(f'*GET,RX,NODE,{node+1},RF,FX\n*GET,RY,NODE,{node+1},RF,FY\n*GET,RZ,NODE,{node+1},RF,FZ\n*VWRITE,RX,RY,RZ\n(E22.14,",",E22.14,",",E22.14)\n')
            f.write('*CFCLOS\nFINISH\n')
        f.write('/EXIT,NOSAVE\n')
    write_json(out/'load_resultants.json',checks)


def solve(model,cfg,out,timeout=3600):
    stage_root=Path(cfg.get('solver_work_root','external_data/legacy_staging'));stage_root.mkdir(exist_ok=True,parents=True)
    out=Path(out);stage=Path(tempfile.mkdtemp(prefix='spinefe_',dir=stage_root))
    # ASCII directory avoids MAPDL's legacy path/encoding limitations.
    for name in ['model.inp','solve.inp']:shutil.copy2(out/name,stage/name)
    write_json(out/'solver_execution.json',{'working_directory':str(stage),'status':'running'})
    executable=Path(cfg['ansys_executable']);require(executable.is_file(),'ANSYS executable missing')
    cmd=[str(executable),'-b','-np',str(cfg.get('cores',4)),'-smp','-m',str(cfg.get('solver_memory_mb',7000)),'-j','pipeline','-i','solve.inp','-o','solver.out']
    print('ANSYS:',stage,flush=True)
    try:
        with (stage/'launcher.log').open('w') as log:
            p=subprocess.Popen(cmd,cwd=stage,stdout=log,stderr=subprocess.STDOUT)
            try:p.wait(timeout=timeout)
            except (subprocess.TimeoutExpired,KeyboardInterrupt):
                # ANSYS241.exe is a launcher; terminating only it leaves its solver
                # child running. Kill only this invocation's process tree.
                import os
                if os.name=='nt':subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],stdout=log,stderr=subprocess.STDOUT)
                else:p.kill()
                p.wait()
                raise
    except subprocess.TimeoutExpired:
        write_json(out/'solver_execution.json',{'working_directory':str(stage),'status':'timeout'})
        raise
    for path in stage.iterdir():
        if path.is_file() and path.suffix.lower() in ['.out','.err','.log','.txt','.csv','.cdb','.db','.rst']:
            shutil.copy2(path,out/path.name)
    text=(stage/'solver.out').read_text(errors='replace') if (stage/'solver.out').exists() else ''
    write_json(out/'solver_execution.json',{'working_directory':str(stage),'exit_code':p.returncode,'status':'finished'})
    require(p.returncode==0,'ANSYS failed (exit '+str(p.returncode)+'); inspect solver.out and launcher.log')
    require('*** ERROR ***' not in text,'ANSYS reported errors; inspect solver.out')
    return summarize(model,cfg,out)


def summarize(model,cfg,out):
    import pyvista as pv
    out=Path(out);summary={};points=model['points'];centers=points[model['cells'][:,:4]].mean(1) if model['element']=='tet10' else points[model['cells']].mean(1)
    for case,load in cfg['loads'].items():
        time=float((out/(case+'_time.txt')).read_text().strip())
        require(abs(time-1)<1e-6,case+': did not reach full load')
        u=np.loadtxt(out/(case+'_displacement.csv'),delimiter=',');s=np.loadtxt(out/(case+'_stress.csv'),delimiter=',');reaction=np.loadtxt(out/(case+'_reaction.csv'),delimiter=',',ndmin=2)
        require(u.shape==points.shape and np.isfinite(u).all(),case+': invalid displacement result')
        require(s.shape==(len(model['cells']),4) and np.isfinite(s).all(),case+': invalid element stress result')
        force_error=np.linalg.norm(reaction.sum(0)+np.array(load['force_n']))/max(np.linalg.norm(load['force_n']),1)
        # Reactions also checked for moment equilibrium about the load patch centroid in reference coordinates.
        reference=points[model['load']].mean(0)
        rm=np.cross(points[model['fixed']]-reference,reaction).sum(0)
        moment_error=np.linalg.norm(rm+np.array(load['moment_nmm']))/max(np.linalg.norm(load['moment_nmm']),500.)
        force=nodal_wrench(points[model['load']],load['force_n'],load['moment_nmm'])
        deformed_rm=np.cross(points[model['fixed']]+u[model['fixed']]-reference,reaction).sum(0)
        external_moment=np.cross(points[model['load']]+u[model['load']]-reference,force).sum(0)
        deformed_error=np.linalg.norm(deformed_rm+external_moment)/max(np.linalg.norm(external_moment),500.)
        require(force_error<.02,case+': reaction force equilibrium failed')
        large=False if cfg.get('analysis_type','linear_elastic')=='linear_elastic' else bool(cfg.get('solver_controls',{}).get('large_deflection',True))
        require((deformed_error if large else moment_error)<.02,case+': moment equilibrium failed')
        item={'geometric_nonlinearity':large,'max_displacement_mm':np.linalg.norm(u,axis=1).max(),'reaction_force_n':reaction.sum(0),'force_balance_relative_error':force_error,'reference_moment_balance_relative_error':moment_error,'deformed_moment_balance_relative_error':deformed_error,'full_load_reached':True,'discs':{}}
        for name in sorted({v.get('disc') for v in model['region_info'].values() if v.get('disc')}):
            ann=[k for k,v in model['region_info'].items() if v.get('disc')==name and v['kind']=='annulus'];nuc=[k for k,v in model['region_info'].items() if v.get('disc')==name and v['kind']=='nucleus']
            am=np.isin(model['regions'],ann);nm=np.isin(model['regions'],nuc)
            center=centers[am].mean(0);posterior=am & (centers[:,1]<center[1])
            nodes=np.unique(model['cells'][am]);rad=points[nodes,:2]-center[:2];rad/=np.maximum(np.linalg.norm(rad,axis=1)[:,None],1e-9)
            radial_displacement=np.sum(u[nodes,:2]*rad,axis=1)
            item['discs'][name]={'posterior_annulus_max_element_von_mises_mpa':s[posterior,3].max(),'nucleus_mean_compressive_stress_mpa':(-s[nm,:3].sum(1)/3).mean(),'max_annulus_radial_displacement_mm':radial_displacement.max()}
        grid=pv.read(out.parent/'mesh'/'model.vtu');grid.point_data['displacement_mm']=u;grid.cell_data['von_mises_mpa']=s[:,3];grid.save(out/(case+'_result.vtu'))
        summary[case]=item
    write_json(out/'summary.json',summary)
    return summary
