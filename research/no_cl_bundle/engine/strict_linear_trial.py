"""Independent fixed-K L3-L5 experiment. No nonlinear contact or tension-only law.

Uses the source run's unchanged disc mesh, original CT pose, and material E/nu.
Does not overwrite the source run or the installed modeling application.
"""
from pathlib import Path
import argparse, json, pickle, hashlib, shutil, re, subprocess, os, time, sys
from datetime import datetime, timezone
import numpy as np
import psutil

ROOT=Path(__file__).resolve().parent.parent
DEFAULT=ROOT/'reference/model'
CORES=4
EXE=Path(json.loads((ROOT/'settings.json').read_text(encoding='utf-8-sig'))['ansys_executable'])
def write(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare(source,out):
    assert not out.exists(),out
    out.mkdir(parents=True);shutil.copy2(__file__,out/'strict_linear_trial.py')
    m=pickle.load((source/'research_model.pkl').open('rb'))
    manifest=json.loads((source/'FE/model_manifest.json').read_text(encoding='utf-8'))
    x=np.asarray(m['points']);n=len(x)
    text=(source/'FE/model.inp').read_text(encoding='ascii')
    text='\n'.join(line for line in text.splitlines() if not line.startswith(('SAVE,','CDWRITE,')))+'\n/PREP7\nALLSEL,ALL\n'
    # Delete all active contact/target elements, old unilateral ligaments,
    # and external follower devices. Retain disc solids and rigid hosting.
    deleted=[]
    for c in manifest['contacts']:
        for tp in [c['contact_type'],c['target_type']]:
            text+=f'ESEL,S,TYPE,,{tp}\nEDELE,ALL\nALLSEL,ALL\nETDELE,{tp}\n'
            deleted.append(tp)
    for l in manifest['links']:text+=f"EDELE,{l['element_id']}\n"
    for a in manifest.get('follower_actuators',[]):text+=f"EDELE,{a['element_id']}\n"
    text+='ETDELE,3\nETDELE,7\nETDELE,90\nET,91,14\nKEYOPT,91,1,0\nKEYOPT,91,2,0\nKEYOPT,91,3,0\n'
    links=[]
    for i,l in enumerate(manifest['links']):
        p,q=l['nodes'];length=float(np.linalg.norm(x[q]-x[p]))
        k=float(l.get('generalized_stiffness_n_per_mm',l['young_mpa']*l['area_mm2']/length))
        rid=80000+i;eid=l['element_id']
        text+=f'R,{rid},{k:.16g},0,0,0,0,0\nRMORE,0,0\nTYPE,91\nREAL,{rid}\nMAT,3\nEN,{eid},{p+1},{q+1}\nESEL,S,ELEM,,{eid}\nCM,{l["name"]},ELEM\nALLSEL,ALL\n'
        links.append({'name':l['name'],'element_id':eid,'real_id':rid,'nodes':[p,q],'k_n_per_mm':k,'reference_length_mm':length,'law':'bilateral fixed-direction linear spring, stress-free neutral length'})
    maxeid=max(map(int,re.findall(r'(?m)^EN,(\d+),',text)));eid=maxeid+1
    maxnode=n;facet_rows=[];new_points=[]
    for ci,c in enumerate(m['contacts'][:4]):
        assert c['name'].endswith('_cartilage')
        upper,lower=c['name'].split('_')[:2]
        pa=next(b['pilot_node']+1 for b in m['rigid_bodies'] if b['name']==lower)
        pb=next(b['pilot_node']+1 for b in m['rigid_bodies'] if b['name']==upper)
        master=x[np.unique(c['master_faces'])];center=master.mean(0)
        normal=np.linalg.svd(master-center,full_matrices=False)[2][-1]
        first=x[np.asarray(c['slave_faces'])[0]]
        slave_outward=np.cross(first[1]-first[0],first[2]-first[0]);slave_outward/=np.linalg.norm(slave_outward)
        declared=np.array(c.get('reference_surface_simplification',{}).get('fitted_normal_ras',slave_outward),float)
        declared/=np.linalg.norm(declared)
        assert declared@slave_outward>0,'Facet winding disagrees with its declared baseline normal'
        if normal@declared<0:normal=-normal
        assert np.max(np.abs((master-center)@normal))<1e-5,'Equivalent master facet is not planar'
        faceids=[];area_sum=0.;ksum=0.
        for ti,tri in enumerate(c['slave_faces']):
            pts=x[tri];a=pts.mean(0);gap=float(np.dot(center-a,normal))
            assert gap>1e-6,'Facet surfaces overlap or touch in the input neutral pose; do not turn signed overlap into a positive gap'
            b=a+gap*normal
            area=float(np.linalg.norm(np.cross(pts[1]-pts[0],pts[2]-pts[0]))/2)
            k=area*c['normal_stiffness_mpa_per_mm'];rid=81000+ci*1000+ti
            na=maxnode+1;nb=maxnode+2;maxnode+=2;new_points.extend([a,b])
            for node,pt in [(na,a),(nb,b)]:text+=f'N,{node},'+','.join(f'{v:.16g}' for v in pt)+'\n'
            text+=f'TYPE,4\nREAL,0\nMAT,3\nEN,{eid},{pa},{na}\nEN,{eid+1},{pb},{nb}\n'
            eid+=2
            text+=f'R,{rid},{k:.16g},0,0,0,0,0\nRMORE,0,0\nTYPE,91\nREAL,{rid}\nMAT,3\nEN,{eid},{na},{nb}\n'
            faceids.append(eid);facet_rows.append({'name':c['name'],'element_id':eid,'real_id':rid,'nodes':[na-1,nb-1],'area_mm2':area,'k_n_per_mm':k,'hosts':[lower,upper],
                'gap_mm':gap,'normal_slave_to_master':normal.tolist(),'gap_policy':'signed transported source surface clearance, normal aligned with declared baseline normal; initial overlap rejected; never reset to baseline .4mm'})
            eid+=1;area_sum+=area;ksum+=k
        text+='ESEL,NONE\n'+''.join(f'ESEL,A,ELEM,,{v}\n' for v in faceids)+f'CM,FACET_LINEAR_{ci+1},ELEM\nALLSEL,ALL\n'
        assert abs(ksum-area_sum*c['normal_stiffness_mpa_per_mm'])<1e-7
    text+='ALLSEL,ALL\nFDELE,ALL,ALL\nCDWRITE,DB,linear_model,cdb\nSAVE,linear_model,db\nFINISH\n'
    (out/'model.inp').write_text(text,encoding='ascii')
    xx=np.vstack([x,new_points]);np.save(out/'points.npy',xx)
    faces=np.asarray(m['load_faces']);areas=np.linalg.norm(np.cross(x[faces[:,1]]-x[faces[:,0]],x[faces[:,2]]-x[faces[:,0]]),axis=1)/2
    weights=np.zeros(len(x))
    for j in range(3):np.add.at(weights,faces[:,j],areas/3)
    ids=np.flatnonzero(weights);forces=np.zeros((len(ids),3));forces[:,2]=-500*weights[ids]/weights.sum()
    assert abs(forces[:,2].sum()+500)<1e-10
    info={'source':str(source),'source_model_sha256':sha(source/'FE/model.inp'),'linear_model_sha256':sha(out/'model.inp'),
      'material_E_nu_unchanged':True,'disc_volume_mesh_unchanged':True,'bone_pose_unchanged':True,
      'whole_system_strict_linear':True,'large_deflection':False,'stress_stiffening':False,
      'contact_open_close':False,'tension_only':False,'bone_collision_enforced':False,
      'facet_policy':'bilateral normal foundation from neutral pose; initial gap is bridged stress-free; no tangential springs',
      'ligament_policy':'bilateral fixed-direction spring k=EA/L, or retained generalized k; no unilateral cutoff',
      'compression_policy':'500 N vertical dead load, triangle-area-tributary distribution on L3 upper face; original follower devices removed',
      'moment_policy':'full global pure couple on L3 rigid pilot; transferred through rigid coupling',
      'solver_policy':'NLGEOM OFF; SSTIF OFF; AUTOTS OFF; NSUBST 1; KBC 1; one SOLVE per independent load case',
      'removed_contact_element_types':deleted,'links':links,'facet_springs':facet_rows,
      'pilots':{b['name']:b['pilot_node'] for b in m['rigid_bodies']},'solver_nodes':maxnode,'original_nodes':n,'solid_elements':len(m['cells']),
      'force_nodes_zero_based':ids.tolist(),'force_vectors_n':forces.tolist(),'load_surface_area_mm2':float(areas.sum()),
      'source_geometry_report':str(source/'geometry_report.json'),
      'clinical_validation':False,'healthy_ROM_match_claimed':False}
    write(out/'manifest.json',info)
    shutil.copytree(source/'geometry',out/'geometry')
    shutil.copy2(source/'model_preview.png',out/'model_preview.png')
    return info

CASES={'extension':(True,[7500,0,0]),'standing':(True,[0,0,0]),'pure_extension':(False,[7500,0,0]),
       'pure_left':(False,[0,-7500,0]),'flexion':(True,[-7500,0,0]),'left_bending':(True,[0,-7500,0]),'right_bending':(True,[0,7500,0])}
def solve(out,name,info):
    assert not any((p.info['name'] or '').lower()=='ansys241.exe' for p in psutil.process_iter(['name']))
    case=out/name;case.mkdir();(case/'temp').mkdir()
    compression,moment=CASES[name];pilot=info['pilots']['L3']+1
    text=f"/INPUT,'{out.as_posix()}/model',inp\n/FILNAME,result\n/SOLU\nANTYPE,STATIC,NEW\nNLGEOM,OFF\nSSTIF,OFF\nPSTRES,OFF\nEQSLV,SPARSE\nAUTOTS,OFF\nNSUBST,1,1,1\nKBC,1\nOUTRES,ALL,ALL\nERESX,NO\n"
    if compression:
        for node,force in zip(info['force_nodes_zero_based'],info['force_vectors_n']):text+=f'F,{node+1},FZ,{force[2]:.16g}\n'
    for dof,val in zip(['MX','MY','MZ'],moment):
        if val:text+=f'F,{pilot},{dof},{val}\n'
    text+='TIME,1\nSOLVE\nFINISH\n/POST1\nSET,LAST\nALLSEL,ALL\nRSYS,0\n*GET,T,ACTIVE,0,SET,TIME\n*GET,LS,ACTIVE,0,SET,LSTP\n*GET,SS,ACTIVE,0,SET,SBST\n*CFOPEN,result_metadata,csv\n*VWRITE,T,LS,SS\n(3(E24.16,\',\'))\n*CFCLOS\n'
    n=info['solver_nodes'];text+=f'*DIM,UV,ARRAY,{n},3\n'
    for j,d in enumerate(['X','Y','Z'],1):text+=f'*VGET,UV(1,{j}),NODE,1,U,{d}\n'
    text+=f"*CFOPEN,displacement,csv\n*VLEN,{n}\n*VWRITE,UV(1,1),UV(1,2),UV(1,3)\n(3(E24.16,','))\n*CFCLOS\n"
    text+='*CFOPEN,pilots,csv\n'
    for level,node in info['pilots'].items():
        for j,(item,comp) in enumerate([('U','X'),('U','Y'),('U','Z'),('ROT','X'),('ROT','Y'),('ROT','Z')]):text+=f'*GET,Q{j},NODE,{node+1},{item},{comp}\n'
        text+=f"*VWRITE,{node},Q0,Q1,Q2,Q3,Q4,Q5\n(F12.0,6(',',E24.16))\n"
    text+='*CFCLOS\n*CFOPEN,reaction,csv\n';bottom=info['pilots']['L5']+1
    for j,comp in enumerate(['FX','FY','FZ','MX','MY','MZ']):text+=f'*GET,R{j},NODE,{bottom},RF,{comp}\n'
    text+="*VWRITE,R0,R1,R2,R3,R4,R5\n(6(E24.16,','))\n*CFCLOS\n"
    # Native spring axial forces; diagnostics retain compression rather than censor it.
    text+='ESEL,S,TYPE,,91\nETABLE,SPRINGF,SMISC,1\n*CFOPEN,spring_forces,csv\n'
    for row in info['links']+info['facet_springs']:
        text+=f"*GET,SV,ELEM,{row['element_id']},ETAB,SPRINGF\n*VWRITE,{row['element_id']},SV\n(F12.0,',',E24.16)\n"
    text+='*CFCLOS\nALLSEL,ALL\n/GRAPHICS,FULL\n/FORMAT,8,E,18,10\n/HEADER,OFF,OFF,OFF,OFF,OFF,OFF\n'
    text+=f'ESEL,S,ELEM,,1,{info["solid_elements"]}\n/OUTPUT,solid_s,txt\nPRESOL,S,COMP\n/OUTPUT\n/OUTPUT,solid_e,txt\nPRESOL,EPEL,COMP\n/OUTPUT\nALLSEL,ALL\nFINISH\n/EXIT,NOSAVE\n'
    (case/'solve.inp').write_text(text,encoding='ascii')
    assert len(re.findall(r'(?m)^SOLVE$',text))==1
    cmd=[str(EXE),'-b','-np',str(CORES),'-smp','-m','6500','-j','result','-i','solve.inp','-o','result.out']
    execution={'status':'running','compression_n':500 if compression else 0,'moment_nmm':moment,'input_sha256':sha(case/'solve.inp'),'started_utc':datetime.now(timezone.utc).isoformat()};write(case/'execution.json',execution)
    start=time.monotonic()
    with (case/'launcher.log').open('w') as log:
        p=subprocess.run(cmd,cwd=case,stdout=log,stderr=subprocess.STDOUT,timeout=180,creationflags=subprocess.CREATE_NO_WINDOW,
            env=dict(os.environ,TEMP=str(case/'temp'),TMP=str(case/'temp')))
    native=(case/'result.out').read_text(errors='replace');execution.update(exit_code=p.returncode,elapsed_seconds=time.monotonic()-start,status='finished')
    errors=re.findall(r'\*\*\* ERROR \*\*\*[^\n]*\n[^\n]*',native);execution['native_errors']=errors;write(case/'execution.json',execution)
    assert p.returncode==0 and not errors,execution
    metadata=np.genfromtxt(case/'result_metadata.csv',delimiter=',')[:3];assert np.allclose(metadata,[1,1,1]),metadata
    # Fixed-K response uses infinitesimal rotations, not finite-rotation fits.
    pilots=np.loadtxt(case/'pilots.csv',delimiter=',');rot={level:pilots[i,4:7] for i,level in enumerate(info['pilots'])}
    axis=1 if 'left' in name or 'right' in name else 0
    rom={a+'_'+b:{'rotation_vector_deg':np.rad2deg(rot[a]-rot[b]).tolist(),'ROM_deg':float(abs(np.rad2deg(rot[a][axis]-rot[b][axis])))} for a,b in [('L3','L4'),('L4','L5')]}
    reaction=np.genfromtxt(case/'reaction.csv',delimiter=',')[:6];x=np.load(out/'points.npy');force=np.array(info['force_vectors_n']) if compression else np.zeros((len(info['force_nodes_zero_based']),3));nodes=np.array(info['force_nodes_zero_based']);center=x[info['pilots']['L5']]
    ferror=float(np.linalg.norm(reaction[:3]+force.sum(0)));merror=float(np.linalg.norm(reaction[3:]+np.cross(x[nodes]-center,force).sum(0)+moment))
    u=np.genfromtxt(case/'displacement.csv',delimiter=',')[:,:3];spr=np.loadtxt(case/'spring_forces.csv',delimiter=',');spring_errors=[]
    for row,raw in zip(info['links']+info['facet_springs'],spr):
        a,b=row['nodes'];direction=(x[b]-x[a])/np.linalg.norm(x[b]-x[a]);expected=row['k_n_per_mm']*np.dot(u[b]-u[a],direction)
        expected+=row.get('preload_force_n',0.)
        spring_errors.append(abs(expected-raw[1]))
    result={'completed_one_full_load_substep':True,'material_and_mesh_unchanged':bool(info.get('material_E_nu_unchanged',True)),'ROM':rom,'elapsed_seconds':execution['elapsed_seconds'],
        'force_balance_error_n':ferror,'moment_balance_error_nmm':merror,'maximum_spring_law_error_n':max(spring_errors),
        'linear_equation_checks_passed':bool(ferror<.05 and merror<.5 and max(spring_errors)<.01),
        'biomechanical_validation_passed':False,'interpretation':'Strict linear approximation; does not enforce bone nonpenetration or ligament tension-only behavior.'}
    write(case/'result.json',result);print(name+': '+json.dumps(result,ensure_ascii=False),flush=True)
    assert result['linear_equation_checks_passed']
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,default=DEFAULT);ap.add_argument('--output',type=Path,default=ROOT/'linear_trial/reference_fixed_K');ap.add_argument('--case',choices=[*CASES,'remaining'],default='extension');args=ap.parse_args()
    info=json.loads((args.output/'manifest.json').read_text(encoding='utf-8')) if (args.output/'manifest.json').exists() else prepare(args.source,args.output)
    names=[n for n in CASES if not (args.output/n/'result.json').exists()] if args.case=='remaining' else [args.case]
    for name in names:solve(args.output,name,info)
if __name__=='__main__':main()
