"""Read-only native result extraction: every CONTA174 integration-point slot.

No SOLVE, no changed load/material/geometry, no overwritten RST or initial DB.
The four pressure, penetration and KN slots are interpreted explicitly; original
element-average payloads remain unchanged for comparison and traceability.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,os,subprocess,time
import numpy as np
import psutil
import rom108_engine as e

def extract(folder,direction):
    folder=Path(folder).resolve();case=folder/'FE/cases'/direction
    if (case/'gauss_review/audit.json').exists():
        old=json.loads((case/'gauss_review/audit.json').read_text(encoding='utf8'))
        assert old['result_rst_sha256']==e.sha(case/'result.rst')
        return old
    model=__import__('pickle').load((folder/'research_model.pkl').open('rb'))
    strict=e.inspect(folder,direction,model);assert strict['completed'],'Only complete valid full-load results may be reviewed'
    active=[p.pid for p in psutil.process_iter(['name']) if 'ansys241' in (p.info['name'] or '').lower()]
    assert not active,'Do not interfere with an existing native solver'
    manifest=json.loads((folder/'FE/model_manifest.json').read_text(encoding='utf8'))
    out=case/'gauss_review';out.mkdir(exist_ok=False);tmp=out/'temp';tmp.mkdir()
    rst=case/'result.rst';db=case/'initial.db';before={str(p):e.sha(p) for p in [rst,db,case/'model.inp',case/'solve.inp']}
    src="/BATCH\n/CLEAR,START\n/NOPR\nRESUME,'%s',db\n/FILNAME,gaussqa\n/POST1\nFILE,'%s',rst\nSET,LAST\nALLSEL,ALL\n*GET,QTIME,ACTIVE,0,SET,TIME\n*CFOPEN,qa_time,txt\n*VWRITE,QTIME\n(E24.16)\n*CFCLOS\n"%(str(db.with_suffix('')).replace('\\','/'),str(rst.with_suffix('')).replace('\\','/'))
    for i,c in enumerate(manifest['contacts']):
        assert c.get('element','CONTA174')=='CONTA174' and c['KEYOPT2']==1 and c['KEYOPT3']==0
        src+='ESEL,S,TYPE,,%d\nETABLE,ERAS\n'%c['contact_type'];variables=[]
        for family,item,start in [('GP','SMISC',1),('GD','NMISC',9),('GK','NMISC',25)]:
            for j in range(4):
                label=family+str(j);var=label+'V'+str(i);variables.append(var)
                src+='ETABLE,%s,%s,%d\n*DIM,%s,ARRAY,%d\n*VGET,%s(1),ELEM,%d,ETAB,%s\n'%(label,item,start+j,var,c['contact_elements'],var,c['first_contact_element'],label)
        src+='*CFOPEN,contact_%d_integration,csv\n*VLEN,%d\n*VWRITE,'%(i,c['contact_elements'])+','.join(v+'(1)' for v in variables)+"\n(11(E24.16,','),E24.16)\n*CFCLOS\n"
    src+='ALLSEL,ALL\nFINISH\n/EXIT,NOSAVE\n'
    (out/'extract.inp').write_bytes(src.encode('ascii'))
    command=[str(e.previous.EXE),'-b','-np','1','-smp','-m','1024','-j','gaussqa','-i','extract.inp','-o','extract.out']
    start=time.perf_counter();record={'command':command,'started_utc':datetime.now(timezone.utc).isoformat(),'postprocess_only':True,'source_hashes_before':before}
    with (out/'launcher.log').open('w',encoding='utf8') as log:
        proc=subprocess.Popen(command,cwd=out,env=dict(os.environ,TEMP=str(tmp),TMP=str(tmp)),stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        record['pid']=proc.pid;e.write(out/'execution.json',record)
        try:code=proc.wait(timeout=120)
        except BaseException:
            subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=log,stderr=subprocess.STDOUT);raise
    output=(out/'extract.out').read_text(encoding='utf8',errors='replace')
    assert code==0 and '*** ERROR ***' not in output,'Native postprocessor error; preserve raw output'
    assert abs(float(np.loadtxt(out/'qa_time.txt'))-1)<1e-7
    unchanged=all(e.sha(p)==h for p,h in before.items());assert unchanged,'Source solve files must remain unchanged'
    report={'direction':direction,'result_rst_sha256':before[str(rst)],'source_solve_files_unchanged':unchanged,
        'result_time':1.,'contacts':[],'scope':'native contact integration slots; equivalent layer physical compliance, not measured cartilage validation'}
    for i,c in enumerate(model['contacts']):
        raw=np.loadtxt(out/('contact_%d_integration.csv'%i),delimiter=',',ndmin=2)
        assert raw.shape==(manifest['contacts'][i]['contact_elements'],12) and np.isfinite(raw).all()
        p,d,k=raw[:,:4],raw[:,4:8],raw[:,8:12];expected=float(c['normal_stiffness_mpa_per_mm']);active=p>1e-8
        penetration=max(float(d.max()),0.);strain=penetration/c['foundation_thickness_mm']
        law=float(np.max(np.abs(p-expected*np.maximum(d,0)))/max(float(p.max()),1e-8))
        kerr=float(np.max(np.abs(k[active]-expected))/expected) if active.any() else 0.
        item={'name':c['name'],'integration_slots_per_element':4,'contact_elements':len(raw),
            'maximum_pressure_mpa':float(p.max()),'maximum_compression_mm':penetration,'compression_strain_max':strain,
            'pressure_closure_law_error_relative':law,'active_stiffness_error_relative':kerr,
            'passed':strain<=.2 and law<.02 and kerr<1e-6}
        report['contacts'].append(item)
    report['passed']=all(x['passed'] for x in report['contacts']);e.write(out/'audit.json',report)
    record.update(exit_code=code,elapsed_seconds=time.perf_counter()-start,source_files_unchanged=unchanged,passed=report['passed'])
    e.write(out/'execution.json',record);return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('direction');a=p.parse_args()
    print(json.dumps(extract(a.folder,a.direction),ensure_ascii=False,indent=2),flush=True)
