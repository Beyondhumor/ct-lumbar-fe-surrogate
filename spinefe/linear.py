"""Small-displacement linear elasticity on the existing body-fitted geometry.

The nonlinear exporter supplies frozen geometry and interpolation equations only.
Every constitutive definition and solution command is converted and audited before
the generated input can be run. No tension-only or evolving-contact law remains.
"""
from pathlib import Path
import json,re
import numpy as np,trimesh
from .common import require,write_json,fingerprint
from . import nonlinear

CONTACT_REFERENCE='https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/ans_ctec/Hlp_ctec_realkey.html'
MATERIALS={1:(12000.,.3),2:(100.,.2),3:(1.305,.45),4:(.8997,.4995),5:(23.8,.4),6:(3500.,.25),7:(10.,.4)}

def linearize_model(text,links,solid_count,contacts):
    require('ET,4,39\n' in text,'Unexpected ligament element definition')
    text=text.replace('ET,4,39\nKEYOPT,4,2,1\nKEYOPT,4,4,1\n','ET,4,180\n')
    for mat in (3,4):
        pattern=rf'TB,HYPER,{mat},,2,MOONEY\nTBDATA,[^\n]*\n'
        e,nu=MATERIALS[mat]
        text,n=re.subn(pattern,f'MP,EX,{mat},{e:.12g}\nMP,PRXY,{mat},{nu:.12g}\n',text)
        require(n==1,'Expected one hyperelastic material '+str(mat))
    text=text.replace('SECCONTROL,,1\n','SECCONTROL,,0\n')
    real=1000;lig_report=[]
    for ordinal,link in enumerate(links):
        if link['kind']!='ligament':continue
        real+=1;eid=solid_count+ordinal+1;mat=500+real-1000;sec=mat
        length=link['length_mm'];slack=link.get('slack_extension_mm',0.)
        # Retain the original low-strain force/extension slope, while removing
        # the unilateral switch, slack threshold and high-strain branch.
        modulus=link['young_low_mpa']*length/(length+slack)
        replacement=(f'MP,EX,{mat},{modulus:.12g}\nMP,PRXY,{mat},.3\n'
            f'SECTYPE,{sec},LINK\nSECDATA,{link["area_mm2"]:.12g}\nSECCONTROL,,0\n'
            f'TYPE,4\nMAT,{mat}\nSECNUM,{sec}\nEN,{eid},{link["nodes"][0]+1},{link["nodes"][1]+1}\n')
        pattern=rf'R,{real},[^\n]*\n(?:RMORE,[^\n]*\n)?TYPE,4\nREAL,{real}\nEN,{eid},[^\n]*\n'
        text,n=re.subn(pattern,replacement,text);require(n==1,'Ligament conversion failed '+link['name'])
        lig_report.append(dict(name=link['name'],young_mpa=modulus,area_mm2=link['area_mm2'],
            axial_stiffness_n_per_mm=modulus*link['area_mm2']/length,
            constitutive_law='bilateral linear axial elasticity; no slack or knee',
            geometry_and_attachment_unchanged=True))
    require(len(lig_report)==22,'Expected 22 existing ligaments')
    # MPC bonded/no-separation is explicitly supported as linear contact.
    # All pairs keep a fixed initial association and small-sliding normals.
    for c in contacts:
        require(c['kind'] in ('bonded','no_separation'),'Unilateral contact is forbidden in linear mode')
    for et in map(int,re.findall(r'(?m)^ET,(\d+),174$',text)):
        for key,value in [(2,2),(4,2),(9,1),(18,1),(7,0)]:
            pattern=rf'^KEYOPT,{et},{key},[^\n]*\n'
            text,n=re.subn(pattern,f'KEYOPT,{et},{key},{value}\n',text,flags=re.M)
            if not n:text=text.replace(f'ET,{et},174\n',f'ET,{et},174\nKEYOPT,{et},{key},{value}\n')
    audit_linear_input(text)
    return text,lig_report

def audit_linear_input(text,solution=None):
    require(not re.search(r'(?m)^(TB,|TBDATA,|ET,\d+,39$|SECCONTROL,,[12]$)',text),'Nonlinear material/axial law remains')
    types=[int(v) for v in re.findall(r'(?m)^ET,(\d+),174$',text)]
    settings={}
    for et,key,value in re.findall(r'(?m)^KEYOPT,(\d+),(\d+),(\d+)$',text):
        settings.setdefault((int(et),int(key)),[]).append(int(value))
    for et in types:
        for key,allowed in [(2,[2]),(12,[4,5,6]),(18,[1])]:
            values=settings.get((et,key),[])
            require(len(values)==1 and values[0] in allowed,'Nonlinear or ambiguous contact settings')
    if solution is not None:
        require('NLGEOM,OFF\n' in solution and 'NSUBST,1,1,1\n' in solution and 'AUTOTS,OFF\n' in solution,'Small-displacement one-step settings missing')
        require(not re.search(r'(?m)^(NLGEOM,ON|NROPT,|LNSRCH,|CNVTOL,|NLDIAG,)',solution),'Nonlinear solve controls remain')

def fixed_interface_equations(model):
    """Tie reference-surface translations; retain free tangential upper motion.

    Each slave node has one fixed reference target triangle. Unlike smoothed
    contact normals this is the same geometric normal used by the independent
    triangle-projection audit. Equations contain no displacement-dependent terms.
    """
    chunks=[];maps={};report=[];slaves=set()
    for i,c in enumerate(model['contacts']):
        et=10+2*i
        chunks.append(f'ESEL,S,TYPE,,{et},{et+1}\nEDELE,ALL\nALLSEL,ALL\n')
        ids=np.unique(c['slave_faces']);require(not slaves.intersection(ids.tolist()),'Overlapping dependent contact nodes')
        slaves.update(ids.tolist())
        target=trimesh.Trimesh(model['points'],c['master_faces'],process=False)
        q,dist,face=trimesh.proximity.closest_point(target,model['points'][ids]);hosts=target.faces[face]
        weights=trimesh.triangles.points_to_barycentric(target.triangles[face],q);normals=target.face_normals[face]
        require(weights.min()>-1e-7 and np.isfinite(weights).all(),'Invalid fixed contact projection')
        for node,host,w,normal in zip(ids,hosts,weights,normals):
            if c['kind']=='bonded':
                from io import StringIO
                s=StringIO();nonlinear.write_ce(s,int(node),host,w);chunks.append(s.getvalue())
            else:
                require(c['kind']=='no_separation','Only fixed bonded or no-separation interfaces allowed')
                axes=sorted(range(3),key=lambda j:-abs(normal[j]));terms=[]
                for j in axes:
                    if abs(normal[j])>1e-12:terms.append((int(node),['UX','UY','UZ'][j],float(normal[j])))
                for h,b in zip(host,w):
                    for j in range(3):
                        if abs(b*normal[j])>1e-12:terms.append((int(h),['UX','UY','UZ'][j],-float(b*normal[j])))
                for start in range(0,len(terms),3):
                    prefix='CE,NEXT,0' if start==0 else 'CE,HIGH,0'
                    chunks.append(prefix+','+','.join(f'{n+1},{dof},{value:.15g}' for n,dof,value in terms[start:start+3])+'\n')
        maps.update({f'ids_{i}':ids,f'hosts_{i}':hosts,f'weights_{i}':weights,f'normals_{i}':normals})
        report.append({'name':c['name'],'kind':c['kind'],'slave_nodes':len(ids),'equations':len(ids)*(3 if c['kind']=='bonded' else 1),
            'max_initial_projection_distance_mm':float(dist.max()),'law':'fixed initial interpolation; all translations bonded' if c['kind']=='bonded' else 'fixed initial normal displacement tied; tangent unconstrained'})
    return ''.join(chunks),maps,report

def export(model,cfg,out):
    out=Path(out);require(not (out/'model.inp').exists(),'Use a new linear revision directory; preserve existing results')
    nonlinear.export(model,cfg,out)
    contacts=json.loads((out/'contacts.json').read_text(encoding='utf-8'))
    text,ligaments=linearize_model((out/'model.inp').read_text(),model['links'],len(model['cells']),contacts)
    equations,maps,interfaces=fixed_interface_equations(model)
    marker='FINISH\nSAVE,model,db\n';require(text.count(marker)==1,'Expected model save marker')
    text=text.replace(marker,equations+marker)
    np.savez_compressed(out/'fixed_interface_maps.npz',**maps);write_json(out/'fixed_interfaces.json',interfaces)
    (out/'model.inp').write_text(text,encoding='ascii')
    for c in contacts:
        c.update(algorithm='explicit constant-coefficient MPC equations (CE); contact elements deleted',detection=2,sliding='fixed initial association; small-displacement tangential sliding' if c['kind']=='no_separation' else 'none',
                 normal_stiffness_factor=None,normal_tolerance_mm=None)
    write_json(out/'contacts.json',contacts)
    for case in cfg['loads']:
        p=out/(case+'.inp');s=p.read_text()
        start=s.index('ANTYPE,STATIC\n');end=s.index('KBC,0\n',start)
        s=s[:start]+'ANTYPE,STATIC\nNLGEOM,OFF\nEQSLV,SPARSE\nAUTOTS,OFF\nNSUBST,1,1,1\n'+s[end:]
        # MPC constraints have no contact pressure/gap element output.
        marker='ESEL,S,TYPE,,'
        if marker in s:s=s[:s.index(marker)]+ 'ALLSEL,ALL\nFINISH\n/EXIT,NOSAVE\n'
        audit_linear_input(text,s);p.write_text(s,encoding='ascii')
    used={str(k):{'law':'isotropic linear elastic','young_mpa':e,'poisson':nu} for k,(e,nu) in MATERIALS.items() if np.any(model['materials']==k)}
    for k,c10,c01 in [(3,.18,.045),(4,.12,.03)]:
        used[str(k)]['basis']='initial tangent of previous MR prior, E=4*(C10+C01)*(1+nu); not fit to ROM'
        used[str(k)]['previous_mr_constants_mpa']=[c10,c01]
    write_json(out/'materials_used.json',{'solid_materials':used,'collagen':'bilateral linear LINK180; original E, area and geometry',
        'ligaments':ligaments,'large_deflection':False,'patient_specific_material_calibration':False,
        'limitation':'bilateral response and fixed contact remove load-dependent recruitment and flexion-extension asymmetry'})
    write_json(out/'linear_input_audit.json',{'all_materials_linear':True,'bilateral_fibres_and_ligaments':True,
        'all_contact_pairs_linear_MPC':True,'large_deflection':False,'automatic_substeps':False,
        'substeps_per_load':1,'model_sha256':fingerprint(out/'model.inp'),'contact_reference':CONTACT_REFERENCE,'research_ready':False})
    write_json(out/'protocol.json',dict(cfg,analysis_type='linear_elastic',materials=used))
    return model

def small_rotation(x,u):
    r=x-x.mean(0);du=u-u.mean(0)
    inertia=np.eye(3)*np.sum(r*r)-r.T@r
    return np.linalg.solve(inertia,np.cross(r,du).sum(0))

def summarize(model,cfg,out,case):
    result=nonlinear.summarize(model,dict(cfg,analysis_type='linear_elastic'),out,case)
    u=np.loadtxt(Path(out)/(case+'_displacement.csv'),delimiter=',');rotations={}
    for level in ['L3','L4','L5']:
        b=model['bodies'][level];ids=np.unique(b['cells'])+b['node_offset']
        rotations[level]=small_rotation(model['points'][ids],u[ids])
    for d in model['anatomy']['discs']:
        rv=(rotations[d['upper']]-rotations[d['lower']])*180/np.pi;r=result['discs'][d['name']]
        r['finite_registration_rotation_vector_deg']=r['rom_rotation_vector_deg']
        r['rom_rotation_vector_deg']=rv;r['relative_rotation_magnitude_deg']=float(np.linalg.norm(rv))
        for prefix in ['posterior_annulus','annulus']:
            r[prefix+'_max_principal_small_strain']=r.pop(prefix+'_max_principal_log_strain')
    links=model['links'];xyz=model['all_points'];cn=np.array([l['nodes'] for l in links]);v=xyz[cn[:,1]]-xyz[cn[:,0]]
    strain=np.einsum('ij,ij->i',u[cn[:,1]]-u[cn[:,0]],v)/np.einsum('ij,ij->i',v,v)
    result['reinforcement']={'strain_definition':'initial-axis infinitesimal axial strain',
        'fiber_min_axial_strain':float(min(s for l,s in zip(links,strain) if l['kind']=='fiber')),
        'fiber_max_axial_strain':float(max(s for l,s in zip(links,strain) if l['kind']=='fiber')),
        'ligaments':[{'name':l['name'],'axial_small_strain':s} for l,s in zip(links,strain) if l['kind']=='ligament']}
    result.update(analysis_type='linear_elastic',rotation_definition='least-squares infinitesimal rotation of each vertebra; upper minus lower',
        limitation='small-displacement bilateral model; opposite loads give opposite response; not nonlinear physiological recruitment')
    write_json(Path(out)/(case+'_summary.json'),result);return result
