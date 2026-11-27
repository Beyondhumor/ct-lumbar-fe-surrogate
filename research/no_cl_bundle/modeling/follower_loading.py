"""Explicit research load actuators through idealized disc endplate centres.

The actuator has K=0 and constant tension; it is external loading equipment,
not an added anatomical spring. Its two forces compress each disc. This is a
centre-connector follower approximation, not an optimized cadaver cable path.
"""
import copy
from pathlib import Path
import numpy as np
from spinefe.components import evaluate

def install(model,force_n=500.):
    m=copy.deepcopy(model);m['follower_actuators']=[]
    for d in m['anatomy']['discs']:
        ids=[]
        for side,level in [('top',d['upper']),('bottom',d['lower'])]:
            xy=np.asarray(d['center_xy'],float).reshape(1,2)
            point=np.r_[xy[0],float(evaluate(d[side+'_surface'],xy)[0])]-m['ras_origin_mm']
            node=len(m['points']);m['points']=np.vstack([m['points'],point]);ids.append(node)
            body=next(b for b in m['rigid_bodies'] if b['name']==level)
            body['nodes']=np.r_[body['nodes'],node]
        assert np.linalg.norm(m['points'][ids[1]]-m['points'][ids[0]])>1.
        m['follower_actuators'].append({'name':d['name']+'_LOAD_ACTUATOR','disc':d['name'],
            'nodes':ids,'force_n':float(force_n),'axial_stiffness_n_per_mm':0.,
            'hosts':[d['upper'],d['lower']],
            'role':'external constant-tension loading device; not anatomical tissue'})
    m['geometry_report']['compression_load_path']={
        'method':'constant-tension connectors between idealized disc upper/lower endplate centres',
        'actuators':m['follower_actuators'],
        'reference':'https://doi.org/10.1186/s13018-022-03143-z',
        'scope':'centre-connector approximation on simplified discs; not an optimized patient-specific follower path'}
    return m

def commands(model,first):
    text='ET,90,14\nKEYOPT,90,2,0\n';rows=[]
    for i,row in enumerate(model.get('follower_actuators',[])):
        eid=first+i;rid=7000+i;name=row['name'].replace('_','')[:32]
        text+='R,%d,0,0,0,0,0,0\nRMORE,%.15g,0\nTYPE,90\nREAL,%d\nMAT,3\nEN,%d,%d,%d\n'%(rid,row['force_n'],rid,eid,row['nodes'][0]+1,row['nodes'][1]+1)
        text+='ESEL,S,ELEM,,%d\nCM,%s,ELEM\nALLSEL,ALL\n'%(eid,name)
        rows.append(dict(row,element_id=eid,element_type=90,element_name='COMBIN14',real_id=rid,component=name))
    return text,rows

def output_commands(rows,filename='follower_actuator_state'):
    text='ALLSEL,ALL\n*CFOPEN,%s,csv\n'%filename
    for row in rows:
        text+='ETABLE,FLFORCE,SMISC,1\nETABLE,FLSTRET,NMISC,1\n*GET,FLFV,ELEM,%d,ETAB,FLFORCE\n*GET,FLSV,ELEM,%d,ETAB,FLSTRET\n'%(row['element_id'],row['element_id'])
        text+="*VWRITE,%d,FLFV,FLSV\n(F12.0,2(',',E24.16))\n"%row['element_id']
    return text+'*CFCLOS\nALLSEL,ALL\n'

def assess(model,manifest,u,path):
    raw=np.loadtxt(Path(path),delimiter=',',ndmin=2);x=np.asarray(model['points']);records=[];forces=[];positions=[]
    for row in manifest['follower_actuators']:
        native=raw[raw[:,0]==row['element_id']];assert len(native)==1
        force,stretch=native[0,1:];a,b=row['nodes'];v=(x+u)[b]-(x+u)[a];length=np.linalg.norm(v)
        initial=np.linalg.norm(x[b]-x[a]);error=abs(stretch-(length-initial))
        records.append({'name':row['name'],'force_n':float(force),'target_n':row['force_n'],
            'length_change_mm':float(stretch),'length_check_error_mm':float(error),
            'passed':bool(abs(force-row['force_n'])<.001 and error<1e-5 and row['axial_stiffness_n_per_mm']==0.)})
        pair=np.array([force*v/length,-force*v/length]);forces.extend(pair);positions.extend((x+u)[[a,b]])
    return {'passed':all(r['passed'] for r in records),'actuators':records,
            'forces_n':np.asarray(forces),'positions_mm':np.asarray(positions)}
