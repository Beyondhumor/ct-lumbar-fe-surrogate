"""Read the exported neutral CDB in a separate native ANSYS job, no solve."""
from pathlib import Path
from datetime import datetime
import json,pickle,os,subprocess,time,re
import numpy as np
import psutil
import analysis_engine as a

def verify(run):
    run=Path(run);model=pickle.load((run/'research_model.pkl').open('rb'));manifest=a.read(run/'FE/model_manifest.json')
    first=next((run/'FE/cases').glob('*/neutral_model.cdb'));before=a.fe.sha(first)
    assert not any((p.info['name'] or '').lower()=='ansys241.exe' for p in psutil.process_iter(['name']))
    out=run.parent.parent/'verification'/('cdb_readback_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True)
    text="/BATCH\n/CLEAR,START\n/NOPR\n/PREP7\nCDREAD,DB,'%s',cdb\nALLSEL,ALL\n"%str(first.with_suffix('')).replace('\\','/')
    expected=[('all_nodes','NODE',manifest['solver_nodes']),('all_elements','ELEM',len(re.findall(r'(?m)^EN,', (run/'FE/model.inp').read_text(encoding='ascii'))))]
    components=[('LOAD_L3_TOP','NODE',len(np.unique(model['load_faces'])))]
    roles=model.get('tissue_roles',model['materials'])
    for d in model['anatomy']['discs']:
        c=next(c for c in model['components'] if c['name']==d['name']);lo=c['node_offset'];hi=lo+c['node_count'];own=np.all((model['cells']>=lo)&(model['cells']<hi),axis=1)
        for mat,label in [(3,'AF'),(4,'NP'),(5,'EP')]:components.append((d['name'].replace('_','')+'_'+label,'ELEM',int(np.count_nonzero(own&(roles==mat)))))
    for b in model['rigid_bodies']:components.extend([(b['name']+'_RIGID_MEMBERS','NODE',len(np.unique(b['nodes']))),(b['name']+'_PILOT','NODE',1)])
    for l in manifest['links']:components.append((l['name'],'ELEM',1))
    for row in manifest.get('follower_actuators',[]):components.append((row['component'],'ELEM',1))
    for i,c in enumerate(model['contacts'],1):
        components.extend([('C%02d_SLAVE'%i,'NODE',len(np.unique(c['slave_faces']))),('C%02d_MASTER'%i,'NODE',len(np.unique(c['master_faces'])))])
    text+='*CFOPEN,counts,csv\n'
    for i,(name,kind,count) in enumerate(expected+components):
        text+='ALLSEL,ALL\n'
        if i>=2:text+='CMSEL,S,%s\n'%name
        text+='*GET,CT,%s,0,COUNT\n*VWRITE,%d,CT\n(F12.0,\',\',F16.0)\n'%(kind,i)
    text+='*CFCLOS\nALLSEL,ALL\n*CFOPEN,links,csv\n'
    for l in manifest['links']:
        eid=l['element_id']
        text+='*GET,TP,ELEM,%d,ATTR,TYPE\n*GET,N1,ELEM,%d,NODE,1\n*GET,N2,ELEM,%d,NODE,2\n'%(eid,eid,eid)
        text+='*VWRITE,%d,TP,N1,N2\n(4(F12.0,\',\'))\n'%eid
    text+='*CFCLOS\nALLSEL,ALL\n*CFOPEN,contacts,csv\n'
    contact_expected=[]
    for i,c in enumerate(manifest['contacts']):
        ct=c['contact_type'];tt=c['target_type']
        wanted=[174,170,c['KEYOPT2'],c['KEYOPT4'],c.get('KEYOPT9',0),c['FKN_input']]
        commands=[('ETYP',ct,'ATTR,ENAM'),('ETYP',tt,'ATTR,ENAM'),('ETYP',ct,'ATTR,KOP2'),('ETYP',ct,'ATTR,KOP4'),('ETYP',ct,'ATTR,KOP9'),('RCON',c['real_id'],'CONST,3')]
        for j,(entity,eid,item) in enumerate(commands):text+='*GET,V%d,%s,%d,%s\n'%(j,entity,eid,item)
        text+='*VWRITE,%d,V0,V1,V2,V3,V4,V5\n(F12.0,6(\',\',E24.16))\n'%i
        contact_expected.append(wanted)
    text+='*CFCLOS\nALLSEL,ALL\n*CFOPEN,actuators,csv\n'
    for row in manifest.get('follower_actuators',[]):
        eid=row['element_id'];rid=row['real_id'];et=row['element_type']
        for label,command in [('A0',f'ETYP,{et},ATTR,ENAM'),('A1',f'ELEM,{eid},NODE,1'),('A2',f'ELEM,{eid},NODE,2'),('A3',f'RCON,{rid},CONST,1'),('A4',f'RCON,{rid},CONST,7')]:
            text+='*GET,%s,%s\n'%(label,command)
        text+="*VWRITE,%d,A0,A1,A2,A3,A4\n(F12.0,5(',',E24.16))\n"%eid
    text+='*CFCLOS\nALLSEL,ALL\n*CFOPEN,actuator_hosts,csv\n'
    for row in manifest.get('follower_actuators',[]):
        for node in row['nodes']:
            text+='ALLSEL,ALL\nNSEL,S,NODE,,%d\nESLN,S,0\nESEL,R,TYPE,,4\n*GET,ACOUNT,ELEM,0,COUNT\n*GET,AEID,ELEM,0,NUM,MIN\n*GET,AN1,ELEM,AEID,NODE,1\n*GET,AN2,ELEM,AEID,NODE,2\n'% (node+1)
            text+="*VWRITE,%d,ACOUNT,AN1,AN2\n(4(F12.0,','))\n"%(node+1)
    text+='*CFCLOS\nFINISH\n/EXIT,NOSAVE\n';(out/'readback.inp').write_bytes(text.encode('ascii'));(out/'temp').mkdir()
    exe=a.read(run/'protocol.json').get('ansys_executable',str(a.fe.previous.EXE))
    cmd=[str(exe),'-b','-np','1','-smp','-m','1024','-j','readback','-i','readback.inp','-o','readback.out'];start=time.perf_counter()
    with (out/'launcher.log').open('w') as f:
        proc=subprocess.Popen(cmd,cwd=out,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,env=dict(os.environ,TEMP=str(out/'temp'),TMP=str(out/'temp')))
        try:code=proc.wait(timeout=120)
        except BaseException:
            subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=f,stderr=subprocess.STDOUT);raise
    native=(out/'readback.out').read_text(errors='replace');assert code==0 and '*** ERROR ***' not in native
    counts=np.loadtxt(out/'counts.csv',delimiter=',',ndmin=2);checks={name:int(counts[i,1])==count for i,(name,kind,count) in enumerate(expected+components)}
    links=np.genfromtxt(out/'links.csv',delimiter=',',ndmin=2)[:,:4]
    for l,row in zip(manifest['links'],links):
        kind=7 if l.get('generalized_stiffness_n_per_mm') is not None else 3
        checks[l['name']+'_type_and_endpoints']=bool(row[0]==l['element_id'] and row[1]==kind and np.array_equal(row[2:].astype(int),np.array(l['nodes'])+1))
    contacts=np.loadtxt(out/'contacts.csv',delimiter=',',ndmin=2)
    for i,(c,wanted,row) in enumerate(zip(manifest['contacts'],contact_expected,contacts)):
        for j,label in enumerate(['CONTA174','TARGE170','algorithm_KEYOPT2','detection_KEYOPT4','initial_KEYOPT9','absolute_FKN']):
            checks[c['name']+'_'+label]=bool(row[0]==i and abs(row[j+1]-wanted[j])<1e-8)
    if manifest.get('follower_actuators'):
        actuators=np.loadtxt(out/'actuators.csv',delimiter=',',ndmin=2)
        hosts=np.genfromtxt(out/'actuator_hosts.csv',delimiter=',',ndmin=2)[:,:4]
        for row,native in zip(manifest['follower_actuators'],actuators):
            wanted=[row['element_id'],14,*[n+1 for n in row['nodes']],0.,row['force_n']]
            checks[row['name']+'_type_endpoints_K0_force']=bool(np.allclose(native,wanted,atol=1e-8,rtol=0))
            for level,node in zip(row['hosts'],row['nodes']):
                native=hosts[hosts[:,0]==node+1][0]
                pilot=next(b['pilot_node'] for b in model['rigid_bodies'] if b['name']==level)
                checks[row['name']+'_'+level+'_rigid_host']=bool(native[1]==1 and set(native[2:].astype(int))=={pilot+1,node+1})
    checks['source_CDB_unchanged']=a.fe.sha(first)==before
    report={'passed':all(checks.values()),'checks':checks,'source_CDB':str(first),'source_CDB_sha256':before,
        'native_post_only':True,'elapsed_seconds':time.perf_counter()-start}
    a.write(out/'verification.json',report);return report

if __name__=='__main__':
    import sys
    print(json.dumps(verify(sys.argv[1]),ensure_ascii=False,indent=2))
