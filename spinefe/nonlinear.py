"""Traceable nonlinear pilot. No research-validity claim is made by solver success.

mm/N/MPa. MR soft tissues, tension-only collagen, piecewise elastic ligaments,
MPC endplate bonding and frictionless compliant facet contact. Material priors
are deliberately independent of measured DHI in the primary geometry study.
"""
from pathlib import Path
import json,subprocess,time,tempfile,shutil
import numpy as np
import trimesh,pyvista as pv
from .common import require,write_json,fingerprint
from .components import evaluate
from .ansys import nodal_wrench,write_component

LIG={'ALL':(7.8,20.,.12,63.7),'PLL':(10.,20.,.11,20.),
     'LF':(15.,19.5,.062,40.),'ISL':(10.,11.6,.14,40.),
     'SSL':(8.,15.,.20,30.),'ITL':(10.,58.7,.18,1.8),
     'CL':(7.5,32.9,.25,30.)}


def tet_volume(x,c):
    v=x[c];return np.linalg.det(np.stack([v[:,1]-v[:,0],v[:,2]-v[:,0],v[:,3]-v[:,0]],-1))/6


def embed(b,xyz):
    from scipy.spatial import cKDTree
    if '_grid' not in b:
        b['_grid']=pv.UnstructuredGrid(np.column_stack([np.full(len(b['cells']),4),b['cells']]).ravel(),
                                      np.full(len(b['cells']),10,np.uint8),b['points'])
        b['_tree']=cKDTree(b['points'][b['cells']].mean(1))
    grid=b['_grid']
    ids=grid.find_containing_cell(xyz)
    require(np.all(ids>=0),'Embedded fibre lies outside annulus tetrahedra: '+str(np.count_nonzero(ids<0)))
    cells=b['cells'][ids];v=b['points'][cells]
    w123=np.linalg.solve(np.stack([v[:,1]-v[:,0],v[:,2]-v[:,0],v[:,3]-v[:,0]],-1),xyz-v[:,0])
    weights=np.column_stack([1-w123.sum(1),w123])
    # VTK's containing-cell tolerance can select a neighbouring sliver. Recheck
    # exact barycentric coordinates and choose an actually containing tet.
    for q in np.flatnonzero(weights.min(1)<-1e-6):
        _,near=b['_tree'].query(xyz[q],k=min(128,len(b['cells'])))
        vv=b['points'][b['cells'][near]]
        ww=np.linalg.solve(np.stack([vv[:,1]-vv[:,0],vv[:,2]-vv[:,0],vv[:,3]-vv[:,0]],-1),np.broadcast_to(xyz[q],vv[:,0].shape)-vv[:,0])
        ww=np.column_stack([1-ww.sum(1),ww]);j=np.argmax(ww.min(1))
        cells[q]=b['cells'][near[j]];weights[q]=ww[j];v[q]=vv[j]
    require(weights.min()>-1e-6 and weights.max()<1.000001,f'Invalid fibre embedding weights: min={weights.min()}, max={weights.max()}, outside={np.count_nonzero(weights.min(1)<-1e-6)}')
    require(np.max(np.linalg.norm(np.sum(v*weights[:,:,None],axis=1)-xyz,axis=1))<1e-7,'Fibre coordinate mismatch')
    return cells+b['node_offset'],weights


def reinforcement(model,cfg):
    points=[];links=[];constraints=[];base=len(model['points']);origin=model['ras_origin_mm']
    report=[];model['spring_remote_attachments']=[]
    for d in model['anatomy']['discs']:
        b=model['bodies'][d['name']+'_annulus'];c=np.array(d['center_xy']);r=np.array(d['radii_xy'])
        nr=d['nucleus_radius_fraction'];start=len(points);disc_links=[]
        # Eight concentric lamellae, alternating handedness, 24 paths per lamella.
        layers=int(cfg.get('fiber_layers',8));paths=int(cfg.get('fiber_paths_per_layer',24))
        for k,rho in enumerate(np.linspace(nr+.025,.975,layers)):
            modulus=360+(550-360)*k/(layers-1)
            for theta0 in np.arange(paths)*2*np.pi/paths:
                xy0=c+r*rho*[np.cos(theta0),np.sin(theta0)]
                h0=float(evaluate(d['top_surface'],xy0[None,:])[0]-evaluate(d['bottom_surface'],xy0[None,:])[0]-2*d['endplate_thickness_mm'])
                reff=np.linalg.norm(r*rho*[-np.sin(theta0),np.cos(theta0)])
                sweep=(-1 if k%2 else 1)*h0/(reff*np.tan(np.pi/6))
                steps=max(4,int(np.ceil(2*h0/.8)));t=np.linspace(.025,.975,steps+1)
                theta=theta0+t*sweep;xy=c+r*rho*np.column_stack([np.cos(theta),np.sin(theta)])
                lo=evaluate(d['bottom_surface'],xy)+d['endplate_thickness_mm']
                hi=evaluate(d['top_surface'],xy)-d['endplate_thickness_mm']
                xyz=np.column_stack([xy,lo+t*(hi-lo)])
                nodes=np.arange(base+len(points),base+len(points)+len(xyz));points.extend(xyz-origin)
                host,weights=embed(b,xyz)
                constraints.extend(zip(nodes,host,weights))
                for a,z,length in zip(nodes[:-1],nodes[1:],np.linalg.norm(np.diff(xyz,axis=0),axis=1)):
                    disc_links.append({'nodes':[int(a),int(z)],'length_mm':float(length),'young_mpa':modulus,
                                       'kind':'fiber','disc':d['name'],'layer':k})
        from .components import expected_volume
        volume=float(expected_volume(d,'annulus'))
        area=cfg.get('fiber_volume_fraction',.16)*volume/sum(l['length_mm'] for l in disc_links)
        for link in disc_links:link['area_mm2']=area
        links.extend(disc_links)
        report.append({'disc':d['name'],'fiber_links':len(disc_links),'fiber_nodes':len(points)-start,
                       'area_each_mm2':area,'annulus_volume_mm3':volume,'fiber_volume_fraction':cfg.get('fiber_volume_fraction',.16),
                       'nominal_angle_deg':30,'angle_note':'curved fitted surfaces cause local angle variation',
                       'lamellae':layers,'paths_per_lamella':paths})
    if cfg.get('ligament_prior_override'):
        data=json.loads(Path(cfg['ligament_prior_override']).read_text(encoding='utf-8'));ligaments=[]
        for l in data['ligaments']:
            d=next(d for d in model['anatomy']['discs'] if d['name']==l['disc'])
            ligaments.append(dict(l,levels=[d['lower'],d['upper']],area_override_mm2=l['area_mm2']))
    elif cfg.get('posterior_ligament_prior')=='oblique_ISL_slack_SSL_process_CL':
        from .ligament_priors import revised
        ligaments=revised(model,cfg)
    else:ligaments=model['ligament_geometry']
    for lig in ligaments:
        xyz=np.array(lig['anchors_ras_mm']);nodes=[]
        for p,level in zip(xyz,lig['levels']):
            b=model['bodies'][level];closest,dist,face=trimesh.proximity.closest_point(b['skin'],p[None,:])
            require(dist[0]<.05,'Ligament attachment is not on the actual bone surface')
            cell=b['skin'].faces[face[0]];tri=b['points'][cell]
            weight=trimesh.triangles.points_to_barycentric(tri[None,:,:],closest)[0]
            require(weight.min()>-1e-6,'Invalid ligament attachment weights')
            nid=base+len(points);points.append(closest[0]-origin);nodes.append(nid)
            if cfg.get('ligament_attachment')=='deformable_surface_patch':
                from .spring_connections import footprint
                faces,area_patch=footprint(b,closest[0],cfg.get('ligament_attachment_radius_mm',2.))
                model['spring_remote_attachments'].append({'node':nid,'body':level,'ligament':lig['name'],
                    'faces':faces,'area_mm2':area_patch,'anchor_ras_mm':closest[0]})
            else:constraints.append((nid,cell+b['node_offset'],weight))
        e1,e2,knee,area=LIG[lig['type']]
        area*=lig.get('area_partition_factor',1.)
        # Table gives total LF area 40; two modelled LF bundles share that area.
        if lig['type']=='LF':area/=2
        area=lig.get('area_override_mm2',area)
        links.append({'name':lig['name'],'kind':'ligament','type':lig['type'],'disc':lig['disc'],
                      'nodes':nodes,'length_mm':np.linalg.norm(xyz[1]-xyz[0]),'area_mm2':area,
                      'young_low_mpa':e1,'young_high_mpa':e2,'knee_strain':knee,
                      'slack_extension_mm':lig.get('slack_extension_mm',0.),
                      'anatomical_prior':lig.get('anatomical_prior',lig.get('source')),
                      'anchors_ras_mm':xyz.tolist(),'attachment_status':'surface attachment prior; anatomical review required'})
    if cfg.get('ligament_stiffness_model')=='literature_spring_n_per_mm':
        from .spring_connections import assign
        assign(links)
    return np.array(points),links,constraints,report


def write_ce(f,dependent,hosts,weights):
    # Coincident interpolation, not a tie spanning a physical tissue gap.
    for dof in ['UX','UY','UZ']:
        terms=[(dependent,1.)]+[(int(h),-float(w)) for h,w in zip(hosts,weights) if abs(w)>1e-10]
        for i in range(0,len(terms),3):
            chunk=terms[i:i+3];prefix='CE,NEXT,0' if i==0 else 'CE,HIGH,0'
            f.write(prefix+','+','.join(f'{n+1},{dof},{w:.12g}' for n,w in chunk)+'\n')


def export(model,cfg,out,_draft=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if not _draft and (out/'model.inp').exists() and any(out.glob('*.out')):
        draft=Path(tempfile.mkdtemp(prefix='resume_input_check_',dir=out))
        export(model,cfg,draft,_draft=True)
        for name in ['model.inp']+[k+'.inp' for k in cfg['loads']]:
            require((out/name).is_file() and fingerprint(out/name)==fingerprint(draft/name),
                    'Existing simulation inputs differ: choose a new revision directory; old results preserved: '+str(out/name))
        for name in ['materials_used.json','implementation.json','load_application.json']:
            if (draft/name).is_file() and not (out/name).exists():shutil.copy2(draft/name,out/name)
        write_json(out/'resume_input_check.json',{'all_APDL_inputs_identical':True,'model_sha256':fingerprint(out/'model.inp'),'draft_directory':str(draft)})
        return model
    extra,links,ce,fiberreport=reinforcement(model,cfg)
    xyz=np.vstack([model['points'],extra]);conn=model['cells'];solid_count=len(conn)
    from .pressure_interfaces import split
    xyz,conn,pressure_ties,material_maps=split(xyz,conn,model['materials'])
    model['pressure_interface_ties']=pressure_ties
    np.savez_compressed(out/'pressure_interfaces.npz',translation_ties=pressure_ties,solver_cells=conn)
    write_json(out/'pressure_interfaces.json',{
        'duplicated_nodes':len(pressure_ties),'translation_equations':3*len(pressure_ties),
        'mixed_materials':[3,4,5],'HDSP_coupled':False,
        'description':'coincident material-interface node copies; only UX UY UZ are tied',
        'reference':'https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_elem/Hlp_E_SOLID285.html'})
    remote=cfg.get('load_application','nodal_wrench')=='distributed_remote'
    if remote:
        model['pilot_node']=len(xyz);xyz=np.vstack([xyz,model['points'][model['load']].mean(0)])
        write_json(out/'load_application.json',{'method':'deformable force-distributed surface constraint with a 6-DOF pilot node',
            'pilot_node_zero_based':model['pilot_node'],'nominal_moment_is_applied_directly':True,
            'reference':'https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/ans_ctec/Hlp_ctec_surfcon.html'})
    model['all_points']=xyz;model['links']=links
    used={str(mat):{'law':'linear elastic','young_mpa':e,'poisson':nu} for mat,e,nu in [(1,12000,.3),(2,100,.2),(5,23.8,.4),(6,3500,.25)]}
    if np.any(model['materials']==7):used['7']={'law':'linear elastic','young_mpa':10.,'poisson':.4,'tissue':'estimated facet cartilage'}
    for mat,c10,c01,nu in [(3,.18,.045,.45),(4,.12,.03,.4995)]:
        bulk=4*(c10+c01)*(1+nu)/(3*(1-2*nu))
        used[str(mat)]={'law':'two-parameter Mooney-Rivlin','c10_mpa':c10,'c01_mpa':c01,'poisson_initial':nu,'d1_inverse_mpa':2/bulk}
    write_json(out/'materials_used.json',{'solid_materials':used,'collagen':'LINK180 tension-only, 360 to 550 MPa, 16 percent normalized volume',
        'ligaments':'COMBIN39 conservative tension-only force-displacement curves; parameters recorded per spring',
        'ligament_stiffness_model':cfg.get('ligament_stiffness_model','bilinear_E_area_length'),
        'ligament_attachment':cfg.get('ligament_attachment','single_triangle_interpolation'),
        'ligament_area_assumptions':'LF total 40 mm2 split over two bundles; CL 30 mm2 per capsule; ITL 1.8 mm2 per bundle',
        'cad_ligaments':'display solids use geometric prior widths; FE line cross-sections use the explicitly recorded literature properties',
        'facet':('estimated volumetric cartilage E10 MPa nu0.4; lower MPC bonded, upper no-separation with sliding; algorithm recorded in contacts.json'
                 if np.any(model['materials']==7) else 'frictionless elastic normal-compliance proxy; 12 MPa/mm, no explicit cartilage segmentation'),
        'patient_specific_material_calibration':False})
    write_json(out/'implementation.json',{'source_sha256':{p.name:fingerprint(p) for p in [Path(__file__),Path(__file__).with_name('bodyfit.py'),Path(__file__).with_name('softmesh.py')]},
                                       'mesh_settings':model['report']['settings'],'units':'N mm MPa','research_ready':False})
    np.savez_compressed(out/'reinforcement.npz',points=xyz,links=np.array([l['nodes'] for l in links]))
    write_json(out/'reinforcement.json',{'fibers':fiberreport,'ligaments':[l for l in links if l['kind']=='ligament'],
                                       'constraints':len(ce)*3,'references':['https://pmc.ncbi.nlm.nih.gov/articles/PMC3429631/','https://pmc.ncbi.nlm.nih.gov/articles/PMC6521416/']})
    with (out/'model.inp').open('w',encoding='ascii') as f:
        f.write('/BATCH\n/CLEAR,START\n/FILNAME,model\n/NOPR\n/PREP7\n')
        f.write('ET,1,285\nET,2,285\nKEYOPT,2,1,1\nET,3,180\nET,4,39\nKEYOPT,4,2,1\nKEYOPT,4,4,1\n')
        for mat,e,nu in [(1,12000,.3),(2,100,.2),(5,23.8,.4),(6,3500,.25)]:
            f.write(f'MP,EX,{mat},{e}\nMP,PRXY,{mat},{nu}\n')
        if np.any(model['materials']==7):f.write('MP,EX,7,10\nMP,PRXY,7,.4\n')
        for mat,c10,c01,nu in [(3,.18,.045,.45),(4,.12,.03,.4995)]:
            g=2*(c10+c01);bulk=2*g*(1+nu)/(3*(1-2*nu));d1=2/bulk
            f.write(f'TB,HYPER,{mat},,2,MOONEY\nTBDATA,1,{c10},{c01},{d1:.12g}\n')
        for i,p in enumerate(xyz,1):f.write(f'N,{i},{p[0]:.12g},{p[1]:.12g},{p[2]:.12g}\n')
        previous=None
        for eid,(cell,mat) in enumerate(zip(conn,model['materials']),1):
            if mat!=previous:f.write(f'MAT,{mat}\nTYPE,{1 if mat in [3,4,5] else 2}\n');previous=mat
            f.write('EN,'+str(eid)+','+','.join(str(int(n)+1) for n in cell)+'\n')
        for dependent,host,weight in ce:write_ce(f,dependent,host,weight)
        for dependent,host in pressure_ties:write_ce(f,int(dependent),[host],[1.])
        # LINK180 linear tension-only collagen; COMBIN39 conservative bilinear ligaments.
        fiber_sections={};section=0;real=1000
        for k,link in enumerate(links,solid_count+1):
            if link['kind']=='fiber':
                key=(link['young_mpa'],link['area_mm2'])
                if key not in fiber_sections:
                    section+=1;mat=100+section
                    f.write(f'MP,EX,{mat},{link["young_mpa"]}\nMP,PRXY,{mat},.3\nSECTYPE,{section},LINK\nSECDATA,{link["area_mm2"]:.12g}\nSECCONTROL,,1\n')
                    fiber_sections[key]=(mat,section)
                mat,sec=fiber_sections[key];f.write(f'TYPE,3\nMAT,{mat}\nSECNUM,{sec}\n')
            else:
                real+=1;l=link['length_mm'];a=link['area_mm2'];e1=link['young_low_mpa'];e2=link['young_high_mpa'];knee=link['knee_strain']
                slack=link.get('slack_extension_mm',0.);reference_length=l+slack
                if 'stiffness_n_per_mm' in link:
                    stiffness=link['stiffness_n_per_mm'];limit=max(30.,reference_length)
                    if slack>0:
                        f.write(f'R,{real},0,0,{slack:.12g},{slack*stiffness*1e-6:.12g},{slack+limit:.12g},{limit*stiffness:.12g}\n')
                    else:f.write(f'R,{real},0,0,{limit:.12g},{limit*stiffness:.12g}\n')
                elif slack>0:
                    regularisation=a*e1/reference_length*1e-6;f.write(f'R,{real},0,0,{slack:.12g},{slack*regularisation:.12g},{slack+reference_length*knee:.12g},{a*e1*knee:.12g}\nRMORE,{slack+reference_length:.12g},{a*(e1*knee+e2*(1-knee)):.12g}\n')
                else:f.write(f'R,{real},0,0,{l*knee:.12g},{a*e1*knee:.12g},{l:.12g},{a*(e1*knee+e2*(1-knee)):.12g}\n')
                f.write(f'TYPE,4\nREAL,{real}\n')
            f.write(f'EN,{k},{link["nodes"][0]+1},{link["nodes"][1]+1}\n')
        eid=solid_count+len(links);contact_report=[]
        remotes=model.get('spring_remote_attachments',[])
        if remotes:
            f.write('ET,60,170\nKEYOPT,60,2,1\nKEYOPT,60,4,111111\nKEYOPT,60,10,1\nET,61,174\nKEYOPT,61,2,2\nKEYOPT,61,4,1\nKEYOPT,61,12,5\n')
            for i,a in enumerate(remotes):
                f.write(f'R,{4000+i}\nREAL,{4000+i}\nTYPE,60\nTSHAP,PILO\n')
                eid+=1;f.write(f'EN,{eid},{a["node"]+1}\nTYPE,61\n')
                for face in a['faces']:
                    eid+=1;f.write(f'EN,{eid},'+','.join(str(int(n)+1) for n in [*face,face[-1]])+'\n')
            write_json(out/'spring_remote_attachments.json',[{k:v for k,v in a.items() if k!='faces'}|{'faces':len(a['faces'])} for a in remotes])
        for i,c in enumerate(model['contacts']):
            et=10+2*i;real=2000+i;bonded=c['kind']=='bonded';nosep=c['kind']=='no_separation'
            algorithm=2 if bonded else cfg.get('no_separation_algorithm',0) if nosep else 1
            detection=2 if bonded else cfg.get('no_separation_detection',0) if nosep else 0
            f.write(f'ET,{et},170\nET,{et+1},174\nKEYOPT,{et+1},2,{algorithm}\nKEYOPT,{et+1},12,{5 if bonded else 4 if nosep else 0}\nKEYOPT,{et+1},4,{detection}\nKEYOPT,{et+1},5,0\nKEYOPT,{et+1},9,1\n')
            # Facet cartilage is an explicitly assumed compliant coating proxy.
            # No initial gap adjustment and no artificial bone-to-bone bond.
            offset=0 if bonded or nosep else cfg.get('facet_coating_offset_mm',0.)
            stiffness=cfg.get('no_separation_stiffness_factor',1.) if nosep else 1 if bonded else -cfg.get('facet_normal_stiffness_mpa_per_mm',12.)
            ftol=-cfg['no_separation_normal_tolerance_mm'] if nosep and 'no_separation_normal_tolerance_mm' in cfg else .05
            pinball=cfg.get('no_separation_pinball_mm',6.) if nosep else 6.
            if nosep and cfg.get('no_separation_time_step_control',False):f.write(f'KEYOPT,{et+1},7,1\n')
            if nosep and cfg.get('no_separation_adaptive_sliding',False):f.write(f'KEYOPT,{et+1},18,2\n')
            f.write(f'R,{real},,,{stiffness},{ftol},,{-pinball}\nRMORE,,,,{offset}\nREAL,{real}\nTYPE,{et}\nTSHAP,TRIA\n')
            def interface_faces(side):
                body=model['bodies'][c[side+'_body']]
                mat={'annulus':3,'nucleus':4,'endplate_lower':5,'endplate_upper':5}.get(body['kind'])
                return material_maps[mat][c[side+'_faces']] if mat is not None else c[side+'_faces']
            for face in interface_faces('master'):
                eid+=1;f.write(f'EN,{eid},'+','.join(str(int(n)+1) for n in face)+'\n')
            f.write(f'TYPE,{et+1}\n')
            contact_first=eid+1
            for face in interface_faces('slave'):
                eid+=1;f.write(f'EN,{eid},'+','.join(str(int(n)+1) for n in [*face,face[-1]])+'\n')
            contact_report.append({'name':c['name'],'kind':c['kind'],'contact_type':et+1,'real':real,
                                   'first_element':contact_first,'last_element':eid,'elements':eid-contact_first+1,
                                   'slave_body':c['slave_body'],'master_body':c['master_body'],
                                   'coating_offset_mm':offset,'normal_stiffness_mpa_per_mm':None if bonded or nosep else -stiffness,
                                   'normal_stiffness_factor':stiffness if nosep else None,'normal_tolerance_mm':-ftol if ftol<0 else None,
                                   'pinball_mm':pinball,
                                   'algorithm':'MPC' if bonded else ('pure Lagrange multiplier; frictionless tangential law' if algorithm==4 else 'augmented Lagrange') if nosep else 'pure penalty',
                                   'detection':detection,
                                   'sliding':('adaptive small sliding per substep; global finite motion permitted' if cfg.get('no_separation_adaptive_sliding',False) else 'finite sliding') if nosep else 'none' if bonded else 'frictionless with separation',
                                   'initial_gap_policy':('ignore initial discretisation gaps; no node relocation' if bonded or nosep else 'retain positive gaps; exclude initial penetration'),
                                   'cartilage_status':('estimated volumetric articular pad; not segmented cartilage' if model['bodies'][c['slave_body']]['kind']=='facet_cartilage'
                                                       else 'disc endplate' if bonded else 'compliant contact coating proxy; not segmented cartilage')})
        write_component(f,'FIXED_ENDPLATE',model['fixed'],'NODE');write_component(f,'LOAD_ENDPLATE',model['load'],'NODE')
        if remote:
            bone=model['bodies']['L3'];faces=bone['skin'].faces+bone['node_offset']
            mask=np.all(np.isin(faces,model['load']),axis=1)&(bone['skin'].face_normals[:,2]>.2)
            require(np.count_nonzero(mask)>3,'Insufficient distributed remote-load surface faces')
            f.write(f'ET,50,170\nKEYOPT,50,2,1\nKEYOPT,50,4,111111\nKEYOPT,50,10,1\nET,51,174\nKEYOPT,51,2,2\nKEYOPT,51,4,1\nKEYOPT,51,12,5\nR,3000\nREAL,3000\nTYPE,50\nTSHAP,PILO\n')
            eid+=1;f.write(f'EN,{eid},{model["pilot_node"]+1}\nTYPE,51\n')
            for face in faces[mask]:
                eid+=1;f.write(f'EN,{eid},'+','.join(str(int(n)+1) for n in [*face,face[-1]])+'\n')
        f.write('CMSEL,S,FIXED_ENDPLATE\nD,ALL,UX,0\nD,ALL,UY,0\nD,ALL,UZ,0\nALLSEL,ALL\nFINISH\nSAVE,model,db\n')
    write_json(out/'contacts.json',contact_report);write_json(out/'protocol.json',dict(cfg,materials=used))
    checks={}
    for case,load in cfg['loads'].items():
        forces=nodal_wrench(model['points'][model['load']],load['force_n'],load['moment_nmm'])
        checks[case]={'force_n':forces.sum(0),'moment_nmm':np.cross(model['points'][model['load']]-model['points'][model['load']].mean(0),forces).sum(0)}
        with (out/(case+'.inp')).open('w',encoding='ascii') as f:
            f.write('/INPUT,model,inp\nFINISH\n/FILNAME,'+case+'\n/SOLU\nANTYPE,STATIC\nNLGEOM,ON\nNROPT,FULL\nLNSRCH,ON\nEQSLV,SPARSE\nAUTOTS,ON\nNSUBST,20,1000,1\nNEQIT,50\nCNVTOL,F,,.0005,2\nKBC,0\nOUTRES,ALL,LAST\n')
            if cfg.get('no_separation_adaptive_sliding',False):f.write('NLDIAG,CONT,ITER\n')
            if remote:
                for dof,value in zip(['FX','FY','FZ','MX','MY','MZ'],load['force_n']+load['moment_nmm']):
                    if abs(value)>1e-12:f.write(f'F,{model["pilot_node"]+1},{dof},{value:.12g}\n')
            else:
                for node,force in zip(model['load'],forces):
                    for dof,value in zip(['FX','FY','FZ'],force):
                        if abs(value)>1e-12:f.write(f'F,{node+1},{dof},{value:.12g}\n')
            f.write('TIME,1\nSOLVE\nFINISH\n/POST1\nSET,LAST\n')
            f.write(f'*GET,STIME,ACTIVE,0,SET,TIME\n*CFOPEN,{case}_time,txt\n*VWRITE,STIME\n(E22.14)\n*CFCLOS\n')
            for axis in ['X','Y','Z']:f.write(f'*DIM,DU{axis},ARRAY,{len(xyz)}\n*VGET,DU{axis}(1),NODE,1,U,{axis}\n')
            f.write(f'*CFOPEN,{case}_displacement,csv\n*VLEN,{len(xyz)}\n*VWRITE,DUX(1),DUY(1),DUZ(1)\n(E22.14,",",E22.14,",",E22.14)\n*CFCLOS\n')
            f.write(f'ESEL,S,ELEM,,1,{solid_count}\nETABLE,SX,S,X\nETABLE,SY,S,Y\nETABLE,SZ,S,Z\nETABLE,VM,S,EQV\nETABLE,EPS1,EPEL,1\n')
            for var,label in [('SXARR','SX'),('SYARR','SY'),('SZARR','SZ'),('VMARR','VM'),('EPARR','EPS1')]:
                f.write(f'*DIM,{var},ARRAY,{solid_count}\n*VGET,{var}(1),ELEM,1,ETAB,{label}\n')
            f.write(f'*CFOPEN,{case}_stress,csv\n*VLEN,{solid_count}\n*VWRITE,SXARR(1),SYARR(1),SZARR(1),VMARR(1),EPARR(1)\n(E22.14,",",E22.14,",",E22.14,",",E22.14,",",E22.14)\n*CFCLOS\nALLSEL,ALL\n')
            f.write(f'*CFOPEN,{case}_reaction,csv\n')
            for node in model['fixed']:
                f.write(f'*GET,RX,NODE,{node+1},RF,FX\n*GET,RY,NODE,{node+1},RF,FY\n*GET,RZ,NODE,{node+1},RF,FZ\n*VWRITE,RX,RY,RZ\n(E22.14,",",E22.14,",",E22.14)\n')
            f.write('*CFCLOS\n')
            for i,c in enumerate(contact_report):
                if c['kind']=='bonded':continue  # MPC has no CONT pressure/gap output.
                # Contact elements occupy a contiguous range within each pair.
                f.write(f'ESEL,S,TYPE,,{c["contact_type"]}\nETABLE,ERAS\n')
                for label,item in [('CPRESS','PRES'),('CGAP','GAP'),('CSTATE','STAT'),('CSLIDE','SLIDE'),('CSHEAR','SFRIC'),('CPENE','PENE')]:
                    f.write(f'ETABLE,{label},CONT,{item}\n*DIM,{label}{i},ARRAY,{c["elements"]}\n*VGET,{label}{i}(1),ELEM,{c["first_element"]},ETAB,{label}\n')
                f.write(f'*CFOPEN,{case}_contact_{i},csv\n*VLEN,{c["elements"]}\n*VWRITE,'+','.join(f'{label}{i}(1)' for label in ['CPRESS','CGAP','CSTATE','CSLIDE','CSHEAR','CPENE'])+'\n(5(E20.12,","),E20.12)\n*CFCLOS\n')
                # Sequence outputs retain the three triangle-corner values
                # (mapped from integration points), avoiding ETABLE averaging.
                raw=[]
                for item,start,prefix in [('NMISC',9,'DG'),('NMISC',1,'ST'),('NMISC',33,'TN')]:
                    for corner in range(3):
                        label=f'{prefix}{corner}';var=f'{label}{i}';raw.append(var)
                        f.write(f'ETABLE,{label},{item},{start+corner}\n*DIM,{var},ARRAY,{c["elements"]}\n*VGET,{var}(1),ELEM,{c["first_element"]},ETAB,{label}\n')
                f.write(f'*CFOPEN,{case}_contact_corners_{i},csv\n*VLEN,{c["elements"]}\n*VWRITE,'+','.join(v+'(1)' for v in raw)+'\n(8(E13.6,","),E13.6)\n*CFCLOS\n')
            f.write('ALLSEL,ALL\nFINISH\n/EXIT,NOSAVE\n')
    write_json(out/'load_resultants.json',checks)
    return model


def run(model,cfg,out,case,timeout=7200):
    scope_path=Path(__file__).resolve().parents[1]/'cohort/execution_scope.json'
    if scope_path.is_file():
        require(json.loads(scope_path.read_text(encoding='utf-8')).get('analysis_type')!='linear_elastic',
                'User requires linear elasticity. Nonlinear solver launch disabled; use single_case09/run_linear.py')
    out=Path(out);require(out.is_absolute() and str(out).isascii(),'MAPDL requires ASCII absolute directory')
    cmd=[cfg['ansys_executable'],'-b','-np',str(cfg.get('cores',4)),'-smp','-m',str(cfg.get('solver_memory_mb',6500)),
         '-j',case,'-i',case+'.inp','-o',case+'.out']
    write_json(out/(case+'_execution.json'),{'status':'running','started_epoch':time.time(),'command':cmd})
    with (out/(case+'_launcher.log')).open('w') as log:
        p=subprocess.Popen(cmd,cwd=out,stdout=log,stderr=subprocess.STDOUT)
        try:p.wait(timeout=timeout)
        except BaseException:
            subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],stdout=log,stderr=subprocess.STDOUT);p.wait();raise
    text=(out/(case+'.out')).read_text(errors='replace')
    write_json(out/(case+'_execution.json'),{'status':'finished','exit_code':p.returncode,'finished_epoch':time.time()})
    require(p.returncode==0 and '*** ERROR ***' not in text,'MAPDL errors: inspect '+str(out/(case+'.out')))
    return summarize(model,cfg,out,case)


def rigid(x,y):
    a=x.mean(0);b=y.mean(0);u,_,v=np.linalg.svd((x-a).T@(y-b));r=u@v
    if np.linalg.det(r)<0:u[:,-1]*=-1;r=u@v
    return r,a,b


def summarize(model,cfg,out,case):
    from scipy.spatial.transform import Rotation
    out=Path(out);solvetime=float((out/(case+'_time.txt')).read_text())
    require(abs(solvetime-float(cfg.get('expected_result_time',1.)))<1e-6,'Full load not reached')
    xyz=model['all_points'];u=np.loadtxt(out/(case+'_displacement.csv'),delimiter=',');s=np.loadtxt(out/(case+'_stress.csv'),delimiter=',')
    reaction=np.loadtxt(out/(case+'_reaction.csv'),delimiter=',',ndmin=2);load=cfg['loads'][case]
    require(u.shape==xyz.shape and np.isfinite(u).all(),'Invalid displacement result')
    ties=model.get('pressure_interface_ties',np.empty((0,2),int))
    tie_error=float(np.linalg.norm(u[ties[:,0]]-u[ties[:,1]],axis=1).max()) if len(ties) else 0.
    require(tie_error<1e-6,'Material interface translation constraint failed')
    require(s.shape==(len(model['cells']),5) and np.isfinite(s).all(),'Invalid stress result')
    force=nodal_wrench(xyz[model['load']],load['force_n'],load['moment_nmm']);ref=xyz[model['fixed']].mean(0)
    error_f=np.linalg.norm(reaction.sum(0)+load['force_n'])/max(np.linalg.norm(load['force_n']),1.)
    linear=cfg.get('analysis_type')=='linear_elastic'
    arm=xyz if linear else xyz+u
    if cfg.get('load_application')=='distributed_remote':
        pilot=model['pilot_node'];ext=np.cross(arm[pilot]-ref,load['force_n'])+load['moment_nmm']
    else:ext=np.cross(arm[model['load']]-ref,force).sum(0)
    rf=np.cross(arm[model['fixed']]-ref,reaction).sum(0)
    error_m=np.linalg.norm(rf+ext)/max(np.linalg.norm(ext),500.)
    require(error_f<.02 and error_m<.02,'Force/moment equilibrium failed')
    x=model['points'];cells=model['cells'];centers=x[cells].mean(1);vol=tet_volume(x+u[:len(x)],cells)
    deformed_volume=vol.copy()
    if linear:
        # A linear solve never updates the mesh. Extrapolating its displacement
        # to a negative-volume display cell invalidates small-motion use, but
        # must not erase the computed linear-system response. Record the failure
        # and use reference volumes for linear stress averaging.
        vol=tet_volume(x,cells)
    else:require(np.all(vol>0),'Inverted deformed tetrahedra')
    rotations={};transforms={};registration={}
    for level in ['L3','L4','L5']:
        b=model['bodies'][level];ids=np.unique(b['cells'])+b['node_offset'];r,a,z=rigid(x[ids],x[ids]+u[ids])
        rotations[level]=r;transforms[level]=(r,a,z)
        residual=np.linalg.norm((x[ids]-a)@r+z-(x[ids]+u[ids]),axis=1)
        registration[level]={'rms_residual_mm':float(np.sqrt(np.mean(residual**2))),
                             'max_residual_mm':float(residual.max()),'registered_nodes':len(ids)}
    result={'case':case,'full_load_reached':True,'force_balance_relative_error':error_f,'deformed_moment_balance_relative_error':error_m,
            'moment_equilibrium_reference':'centroid of fixed L5 inferior endplate patch',
            'moment_residual_nmm':rf+ext,'external_moment_about_support_nmm':ext,
            'max_displacement_mm':np.linalg.norm(u[:len(x)],axis=1).max(),
            'pressure_interface_max_translation_error_mm':tie_error,'bone_rigid_registration':registration,
            'research_ready':False,'discs':{}}
    if linear:
        result['initial_geometry_moment_balance_relative_error']=result.pop('deformed_moment_balance_relative_error')
        result['moment_equilibrium_reference']='undeformed geometry; centroid of fixed L5 inferior endplate patch'
        result['small_displacement_geometry_screen']={'passed':bool(np.all(deformed_volume>0)),
            'negative_or_zero_display_cell_count':int(np.count_nonzero(deformed_volume<=0)),
            'minimum_display_to_reference_volume_ratio':float((deformed_volume/vol).min()),
            'failed_cells_by_region':{str(region):int(np.count_nonzero((model['regions']==region)&(deformed_volume<=0))) for region in np.unique(model['regions']) if np.any((model['regions']==region)&(deformed_volume<=0))},
            'meaning':'linear stiffness was evaluated on the unchanged reference mesh; negative volumes in displacement-extrapolated geometry mean the small-motion approximation is not acceptable at this load'}
    for d in model['anatomy']['discs']:
        af=model['bodies'][d['name']+'_annulus'];npb=model['bodies'][d['name']+'_nucleus'];c=np.r_[d['center_xy'],0]-model['ras_origin_mm']
        am=model['regions']==af['region'];nm=model['regions']==npb['region'];pm=am&(centers[:,1]<c[1])
        # Use the outer posterior AF boundary and remove adjacent-bone rigid motion.
        ids=np.unique(af['skin'].faces)+af['node_offset'];rad=(x[ids,:2]-c[:2])/d['radii_xy']
        mask=(np.linalg.norm(rad,axis=1)>.97)&(rad[:,1]<0);ids=ids[mask]
        ras=x[ids]+model['ras_origin_mm'];lo=evaluate(d['bottom_surface'],ras[:,:2]);hi=evaluate(d['top_surface'],ras[:,:2])
        t=np.clip((ras[:,2]-lo)/(hi-lo),0,1);pred=[]
        for level in [d['lower'],d['upper']]:
            r,a,z=transforms[level];pred.append((x[ids]-a)@r+z)
        baseline=(1-t[:,None])*pred[0]+t[:,None]*pred[1]
        outward=x[ids,:2]-c[:2];outward/=np.linalg.norm(outward,axis=1)[:,None]
        bulge=np.sum((x[ids]+u[ids]-baseline)[:,:2]*outward,axis=1)
        rot=rotations[d['lower']]@rotations[d['upper']].T
        rv=Rotation.from_matrix(rot).as_rotvec()*180/np.pi
        result['discs'][d['name']]={'posterior_annulus_max_von_mises_mpa':s[pm,3].max(),
            'posterior_annulus_p95_von_mises_mpa':np.percentile(s[pm,3],95),
            'nucleus_volume_weighted_pressure_mpa':np.average(-s[nm,:3].sum(1)/3,weights=vol[nm]),
            'nucleus_max_pressure_mpa':np.max(-s[nm,:3].sum(1)/3),
            'nucleus_p95_pressure_mpa':np.percentile(-s[nm,:3].sum(1)/3,95),
            'nucleus_max_von_mises_mpa':s[nm,3].max(),
            'posterior_bulge_max_mm':bulge.max(),'posterior_bulge_p95_mm':np.percentile(bulge,95),
            'posterior_annulus_max_principal_log_strain':s[pm,4].max(),
            'annulus_max_principal_log_strain':s[am,4].max(),'rom_rotation_vector_deg':rv,
            'relative_rotation_magnitude_deg':np.linalg.norm(rv)}
    links=model.get('links',[])
    if links:
        cn=np.array([l['nodes'] for l in links]);before=np.linalg.norm(xyz[cn[:,1]]-xyz[cn[:,0]],axis=1)
        after=np.linalg.norm(xyz[cn[:,1]]+u[cn[:,1]]-xyz[cn[:,0]]-u[cn[:,0]],axis=1);strain=after/before-1
        result['reinforcement']={'fiber_max_engineering_strain':float(max(v for l,v in zip(links,strain) if l['kind']=='fiber')),
            'ligaments':[{'name':l['name'],'engineering_strain_from_scan_pose':v,
                          'elastic_strain_after_slack':(v*l['length_mm']-l.get('slack_extension_mm',0.))/(l['length_mm']+l.get('slack_extension_mm',0.)),
                          'above_bilinear_knee':bool((v*l['length_mm']-l.get('slack_extension_mm',0.))/(l['length_mm']+l.get('slack_extension_mm',0.))>l['knee_strain'])}
                         for l,v in zip(links,strain) if l['kind']=='ligament']}
    np.savez_compressed(out/(case+'_fields.npz'),displacement_mm=u,stress_strain=s,reaction_n=reaction)
    write_json(out/(case+'_summary.json'),result)
    return result
