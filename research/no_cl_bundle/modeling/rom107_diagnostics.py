"""One-factor component isolation; fixed patient geometry and material priors."""
from pathlib import Path
import argparse,copy,hashlib,json,pickle,shutil,sys,time
import numpy as np

CODE=Path(__file__).resolve().parent/'rom106_research'
sys.path.insert(0,str(CODE))
from solver import export_all,run_case,inspect_completed_case
from postprocess import fit_rotation
from scipy.spatial.transform import Rotation
import solver

SOURCE=Path(__file__).resolve().parent.parent/'reference/model'
EXE=Path('external_data/ANSYS241.exe')

def write(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,
    default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def analyze(out):
    out=Path(out);m=pickle.load((out/'research_model.pkl').open('rb'))
    p=json.loads((out/'protocol.json').read_text(encoding='utf8'))
    manifest=json.loads((out/'FE/model_manifest.json').read_text(encoding='utf8'))
    result={'scope':'component isolation only, not ROM validation','ROM_validated':False,'cases':{}}
    for name,load in p['loads'].items():
        folder=out/'FE/cases'/name
        if 'quadratic_cells' in m:
            from rom107_quadratic import inspect_completed
            audit=inspect_completed(folder,solver)
        else:audit=inspect_completed_case(folder)
        item={'completed':audit['completed'],'completion_audit':audit};result['cases'][name]=item
        if not audit['completed']:continue
        u=np.loadtxt(folder/'displacement.csv',delimiter=',',ndmin=2)
        rot={};fits={}
        for level,ids in m['marker_nodes'].items():rot[level],fits[level]=fit_rotation(m['points'][ids],m['points'][ids]+u[ids])
        angle=np.rad2deg(Rotation.from_matrix(rot['L4'].T@rot['L3']).as_rotvec())
        axis=int(np.argmax(np.abs(load['moment_nmm'])))
        reaction=np.loadtxt(folder/'reaction.csv',delimiter=',',ndmin=2)
        center=np.array(manifest['load_reference_point_mm'])
        rf=reaction[:,1:4].sum(0)
        rm=(np.cross(m['points'][reaction[:,0].astype(int)]-center,reaction[:,1:4])+reaction[:,4:7]).sum(0)
        moment_res=float(np.linalg.norm(rm+load['moment_nmm'])/np.linalg.norm(load['moment_nmm']))
        quality=bool(np.linalg.norm(rf)<.05 and moment_res<.01)
        item.update(ROM={'L3_L4':abs(float(angle[axis]))},rotation_vector_deg=angle.tolist(),
            rigid_fit_residuals_mm=fits,moment_residual_fraction=moment_res,force_residual_n=float(np.linalg.norm(rf)))
        pilot=np.loadtxt(folder/'rigid_pilot_state.csv',delimiter=',',ndmin=2)
        by_name={body['name']:pilot[np.flatnonzero(pilot[:,0]==body['pilot_node'])[0],4:7] for body in m['rigid_bodies']}
        item['pilot_rotation_difference_deg']=np.rad2deg(by_name['L3']-by_name['L4']).tolist()
        item['small_rotation_kinematic_warning']=max(fits.values())>.1
        quality=quality and not item['small_rotation_kinematic_warning']
        if 'quadratic_cells' in m:
            from rom107_quadratic import jacobian_check
            item['quadratic_jacobians']=jacobian_check(m,u)
            quality=quality and item['quadratic_jacobians']['passed']
        contacts=[]
        for i,contact in enumerate(m['contacts']):
            v=np.loadtxt(folder/('contact_%d.csv'%i),delimiter=',',ndmin=2)
            strain=float(v[:,3].max()/contact['foundation_thickness_mm'])
            law=float(np.max(np.abs(v[:,0]-contact['normal_stiffness_mpa_per_mm']*np.maximum(v[:,3],0)))/max(v[:,0].max(),1e-8))
            contacts.append({'name':contact['name'],'compression_strain':strain,'law_error':law})
            quality=quality and strain<=.2 and law<.02
        if m['links']:
            forces=np.loadtxt(folder/'link_force.csv',delimiter=',',ndmin=1)
            item['minimum_link_force_n']=float(forces.min());quality=quality and forces.min()>=-.01
        item.update(contacts=contacts,quality=bool(quality))
    return result

def isolate(original,stage):
    m=copy.deepcopy(original)
    disc=next(d for d in m['anatomy']['discs'] if d['name']=='L3_L4')
    component=next(d for d in m['components'] if d['name']=='L3_L4')
    a=component['node_offset'];b=a+component['node_count']
    mask=np.all((m['cells']>=a)&(m['cells']<b),axis=1)
    cells=m['cells'][mask]
    assert len(cells)==component['element_count']
    links=[x for x in m['links'] if x['disc']=='L3_L4'] if stage!='bare' else []
    contacts=[x for x in m['contacts'] if x['name'].startswith('L3_L4')] if stage=='full' else []
    bodies=[x for x in m['rigid_bodies'] if x['name'] in ('L3','L4')]
    keep=set(cells.ravel())|set(m['load_faces'].ravel())
    for body in bodies:
        keep.add(body['pilot_node']);keep.update(m['marker_nodes'][body['name']])
    for link in links:keep.update(link['nodes'])
    for contact in contacts:
        keep.update(np.asarray(contact['slave_faces']).ravel());keep.update(np.asarray(contact['master_faces']).ravel())
    ids=np.asarray(sorted(keep),int);mapping=np.full(len(m['points']),-1,int);mapping[ids]=np.arange(len(ids))
    m['points']=m['points'][ids];m['cells']=mapping[cells];m['materials']=m['materials'][mask]
    m['load_faces']=mapping[m['load_faces']]
    for body in bodies:
        body['nodes']=mapping[np.asarray([i for i in body['nodes'] if i in keep],int)]
        body['pilot_node']=int(mapping[body['pilot_node']])
    for link in links:link['nodes']=mapping[np.asarray(link['nodes'])].tolist()
    for contact in contacts:
        for key in ('slave_faces','master_faces'):contact[key]=mapping[np.asarray(contact[key])]
        if 'target_pilot_node' in contact:contact['target_pilot_node']=int(mapping[contact['target_pilot_node']])
    m.update(links=links,contacts=contacts,rigid_bodies=bodies,fixed_rigid_bodies=['L4'],
             marker_nodes={k:mapping[v] for k,v in m['marker_nodes'].items() if k in ('L3','L4')},
             components=[component],ties=[],fixed=[])
    m['anatomy']['discs']=[disc]
    m['anatomy']['vertebrae']={k:v for k,v in m['anatomy']['vertebrae'].items() if k in ('L3','L4')}
    m['geometry_report'].update(diagnostic_scope='isolated L3-L4; no material or disc mesh change',
        diagnostic_components=stage,original_full_model_sha256=sha(SOURCE/'research_model.pkl'))
    return m

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['bare','ligaments','full'],required=True)
    p.add_argument('--directions',nargs='+',default=['extension','flexion'])
    p.add_argument('--small',action='store_true')
    p.add_argument('--quadratic',action='store_true')
    p.add_argument('--force-relative',type=float)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--solve',action='store_true')
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    m=isolate(pickle.load((SOURCE/'research_model.pkl').open('rb')),args.stage)
    if args.quadratic:
        from rom107_quadratic import elevate
        m=elevate(m)
    protocol=json.loads((SOURCE/'protocol.json').read_text(encoding='utf8'))
    protocol['loads']={k:protocol['loads'][k] for k in args.directions}
    protocol['require_frictionless_contact']=args.stage=='full'
    protocol['link_policy']['ligament_count']=len(m['links'])
    protocol['solver_controls']['timeout_seconds']=600
    if args.force_relative is not None:
        assert 0<args.force_relative<=.001
        protocol['solver_controls']['force_convergence_relative']=args.force_relative
        protocol['diagnostic_convergence_change']='Stricter force convergence to meet the unchanged 0.05N equilibrium acceptance gate; no material change'
    if args.small:
        protocol['solver_controls']['large_deflection']=False
    protocol['diagnostic_scope']='Component isolation, same E/nu/areas and reference mesh; not ROM fitting or independent validation'
    with (args.out/'research_model.pkl').open('wb') as f:pickle.dump(m,f,protocol=5)
    write(args.out/'protocol.json',protocol);write(args.out/'geometry_report.json',m['geometry_report'])
    snapshot=args.out/'executed_source';snapshot.mkdir()
    for name in ('solver.py','postprocess.py'):shutil.copy2(CODE/name,snapshot/name)
    shutil.copy2(__file__,snapshot/Path(__file__).name)
    if args.quadratic:
        import rom107_quadratic
        shutil.copy2(rom107_quadratic.__file__,snapshot/'rom107_quadratic.py')
        state,cases=rom107_quadratic.export(m,protocol,args.out/'FE',solver)
    else:state,cases=export_all(m,protocol,args.out/'FE')
    print('Prepared',args.stage,'nodes',len(m['points']),'tets',len(m['cells']),'links',len(m['links']),'contacts',len(m['contacts']),flush=True)
    statuses={}
    if args.solve:
        for name,folder in cases.items():
            print('Solving',name,flush=True)
            try:
                result=run_case(folder,EXE,protocol['solver_controls'])
                statuses[name]={'status':result['status'],'elapsed_seconds':result['elapsed_seconds']}
            except Exception as ex:statuses[name]={'status':'failed','reason':str(ex)}
            write(args.out/'run_status.json',statuses)
            print(name,statuses[name],flush=True)
        a=analyze(args.out);write(args.out/'analysis.json',a)
        print(json.dumps({'cases':{name:{'completed':v.get('completed'),'quality':v.get('quality'),
            'ROM':v.get('ROM',{})} for name,v in a['cases'].items()}},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
