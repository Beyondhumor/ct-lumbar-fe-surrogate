"""Verify a reduced, unilateral spring equilibrium in one native linear solve.
The connection active state is determined before native solve. This is a
piecewise-linear overall model, not a single globally fixed K model.
"""
from pathlib import Path
import json,shutil,pickle,sys
import numpy as np
import strict_linear_trial as base

ROOT=Path(__file__).resolve().parent.parent;BASE=ROOT/'linear_trial/reference_fixed_K'
CONDENSED=ROOT/'linear_trial/disc_condensation'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):base.write(p,v)

def make(out,params,active_ids):
    assert not out.exists(),out
    out.mkdir(parents=True);info=read(BASE/'manifest.json');x=np.load(BASE/'points.npy')
    text=(BASE/'model.inp').read_text(encoding='ascii')
    text='\n'.join(s for s in text.splitlines() if not s.startswith(('SAVE,','CDWRITE,')))+'\n/PREP7\nALLSEL,ALL\n'
    links=[];facets=[]
    for family,rows in [('ligament',info['links']),('facet',info['facet_springs'])]:
        for i,old in enumerate(rows):
            row=dict(old);eid=row['element_id']
            if eid not in active_ids:text+=f'EDELE,{eid}\n';continue
            disc='_'.join(row['name'].split('_')[:2]);di=0 if disc=='L3_L4' else 1
            if family=='ligament':
                rid=row.get('real_id',80000+i)
                scale=(params['ALL_E_mpa'][di]/80) if row['name'].endswith('_ALL') else 1.
                gap=0.
            else:
                ci=i//240;ti=i%240;rid=row.get('real_id',81000+ci*1000+ti);scale=params['facet_scale']
                a,b=row['nodes'];gap=float(row.get('gap_mm',np.linalg.norm(x[b]-x[a])))
                assert gap>1e-6,'Initial signed facet gap must be positive'
            row['k_n_per_mm']*=scale;row['preload_force_n']=row['k_n_per_mm']*gap;row['gap_mm']=gap
            text+=f"RMODIF,{rid},1,{row['k_n_per_mm']:.16g}\nRMODIF,{rid},7,{row['preload_force_n']:.16g}\n"
            (links if family=='ligament' else facets).append(row)
    m=pickle.load((Path(info['source'])/'research_model.pkl').open('rb'))
    for di,d in enumerate(m['anatomy']['discs']):
        c=next(c for c in m['components'] if c['name']==d['name']);lo=c['node_offset'];hi=lo+c['node_count']
        own=np.all((m['cells']>=lo)&(m['cells']<hi),axis=1)
        for role,E,nu in [(3,3.,.45),(4,1.,.499),(5,24.,.4)]:
            mid=100+di*10+role;value=E*params['disc_E_scale'][di]
            text+=f'MP,EX,{mid},{value:.16g}\nMP,PRXY,{mid},{nu}\n'
            for eid in np.flatnonzero(own&(m['tissue_roles']==role))+1:text+=f'EMODIF,{eid},MAT,{mid}\n'
    text+='ALLSEL,ALL\nCDWRITE,DB,linear_model,cdb\nSAVE,linear_model,db\nFINISH\n'
    (out/'model.inp').write_text(text,encoding='ascii');shutil.copy2(BASE/'points.npy',out/'points.npy')
    info.update(links=links,facet_springs=facets,material_E_nu_unchanged=False,
        linear_model_sha256=base.sha(out/'model.inp'),global_same_stiffness_across_directions=False,
        overall_model='piecewise linear; unilateral spring states determined by a separate reduced equilibrium solve, not incremental native loading',
        calibration_parameters=params,facet_policy='compression-only equivalent foundation with retained neutral gap; active-state IFORCE=k*gap; no tension when active state is valid',
        ligament_policy='tension-only reference spring; active connections frozen for this load case; original neutral length',
        bone_collision_enforced=False,clinical_validation=False)
    write(out/'manifest.json',info);return info

def verify(out,name,params,record,load):
    info=make(out,params,set(record['active_element_ids']))
    compression=bool(load.get('compression_n',0))
    base.CASES[name]=(compression,load['moment_nmm'])
    r=base.solve(out,name,info)
    r.pop('material_and_mesh_unchanged',None);r['disc_mesh_unchanged']=True;r['materials_calibrated']=True
    pilots=np.loadtxt(out/name/'pilots.csv',delimiter=',');q=pilots[:2,1:7].reshape(-1)
    expected=np.asarray(record['q12']);error=np.abs(q-expected)
    qerr={'maximum_translation_error_mm':float(error.reshape(2,6)[:,:3].max()),'maximum_rotation_error_rad':float(error.reshape(2,6)[:,3:].max())}
    assert qerr['maximum_translation_error_mm']<1e-5 and qerr['maximum_rotation_error_rad']<1e-7,qerr
    rows=read(CONDENSED/'spring_rows.json')
    if isinstance(rows,dict):rows=rows['rows']
    active=set(record['active_element_ids']);bad=[];compression_depth=[]
    for row in rows:
        ext=float(np.asarray(row['b'])@q)
        eid=row.get('element_id',row.get('eid'));kind=row.get('kind',row.get('family'))
        if kind=='ligament':valid=(ext>=-1e-6 if eid in active else ext<=1e-6)
        else:
            closure=-ext-float(row['gap_mm']);valid=(closure>=-1e-6 if eid in active else closure<=1e-6)
            if eid in active:compression_depth.append(closure)
        if not valid:bad.append({'element_id':eid,'extension_mm':ext})
    assert not bad,bad[:5]
    r.update(reduced_native_agreement=qerr,active_state_consistent=True,invalid_active_states=bad,
       max_equivalent_cartilage_compression_mm=max(compression_depth,default=0),
       interpretation='Piecewise-linear research model, one native linear substep after reduced active-state solution; ROM fit is calibration, not independent validation.')
    write(out/name/'result.json',r);write(out/'verified_result.json',r)
    write(out/'reduced_solution.json',record)
    return r
