"""Explicit research alternatives: hard facet contact and generalized CL springs.

Hard surfaces omit cartilage deformation entirely; penalty closure is NUMERICAL.
The original soft-foundation model is preserved and is never relabeled as valid.
"""
from pathlib import Path
import copy,json,hashlib
import numpy as np
import rom107_diagnostics as previous
import rom107_quadratic as quadratic
solver=previous.solver

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):previous.write(p,v)

def planar_facets(model,theta=48,rings=3,target_scale=1.):
    """Idealized reference surfaces fitted to native footprint, not patient CAD.

    Preserve each slave footprint's area/centroid and fitted orientation. The
    virtual target is congruent with an explicit neutral gap; no bone is moved.
    This is a new geometric simplification, never an exact CT cartilage claim.
    """
    m=copy.deepcopy(model);reports=[]
    for c in m.get('contacts',[]):
        tri=m['points'][np.asarray(c['slave_faces'])]
        cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(cross,axis=1)/2
        center=np.average(tri.mean(axis=1),axis=0,weights=area)
        cloud=tri.reshape(-1,3);weights=np.repeat(area/3,3);delta=cloud-center
        covariance=np.einsum('n,ni,nj->ij',weights,delta,delta)/weights.sum()
        values,vectors=np.linalg.eigh(covariance);normal=vectors[:,0]
        if normal@cross.sum(0)<0:normal=-normal
        e1=vectors[:,2];e1-=normal*(e1@normal);e1/=np.linalg.norm(e1);e2=np.cross(normal,e1)
        ratio=np.sqrt(values[2]/values[1]);radius1=np.sqrt(area.sum()*ratio/np.pi);radius2=np.sqrt(area.sum()/ratio/np.pi)
        scale=np.sqrt((2*np.pi)/(theta*np.sin(2*np.pi/theta)))
        angles=np.arange(theta)*2*np.pi/theta
        ellipse=scale*(radius1*np.cos(angles)[:,None]*e1+radius2*np.sin(angles)[:,None]*e2)
        local=np.vstack([np.zeros((1,3)),*[ellipse*j/rings for j in range(1,rings+1)]])
        faces=[]
        for i in range(theta):
            j=(i+1)%theta;faces.append([0,1+i,1+j])
            for r in range(rings-1):
                a=1+r*theta;b=a+theta
                faces.extend([[a+i,b+i,b+j],[a+i,b+j,a+j]])
        faces=np.asarray(faces,int);info=c.get('physical_compliance',{})
        gap=float(info.get('reference_initial_clearance_mm',.4))
        assert 1<=target_scale<=3
        slave=center+local;target=center+gap*normal+local*target_scale
        offset=len(m['points']);m['points']=np.vstack([m['points'],slave,target]);n=len(slave)
        source_disc=next(d for d in m['anatomy']['discs'] if c['name'].startswith(d['name']))
        lower=next(b for b in m['rigid_bodies'] if b['name']==source_disc['lower'])
        upper=next(b for b in m['rigid_bodies'] if b['name']==source_disc['upper'])
        lower['nodes']=np.r_[lower['nodes'],offset+np.arange(n)]
        upper['nodes']=np.r_[upper['nodes'],offset+n+np.arange(n)]
        c['slave_faces']=faces+offset;c['master_faces']=faces[:,[0,2,1]]+offset+n
        deviation=delta@normal
        report={'name':c['name'],'geometry':'congruent planar elliptical reference surfaces',
            'bone_geometry_changed':False,'native_slave_area_mm2':float(area.sum()),
            'native_slave_centroid_mm':center.tolist(),'fitted_normal_ras':normal.tolist(),
            'native_to_fitted_plane_rms_mm':float(np.sqrt(np.average(deviation**2,weights=weights))),
            'native_to_fitted_plane_max_mm':float(np.abs(deviation).max()),
            'ellipse_radii_mm':[float(radius1*scale),float(radius2*scale)],'neutral_gap_mm':gap,
            'rigid_target_linear_extension_factor':float(target_scale),
            'target_extension_scope':'mathematical reference plane coverage to check finite-target edge jumps; slave footprint unchanged; not additional measured articular area',
            'scope':'idealized research reference, not a reconstruction of segmented cartilage; no physical contact-area or cartilage stress validation'}
        c['reference_surface_simplification']=report;reports.append(report)
    m['geometry_report']['planar_facet_reference']=reports
    return m

def configure(model,*,hard=False,kn=2000.,cl_stiffness=None):
    m=copy.deepcopy(model)
    if hard:
        for c in m.get('contacts',[]):
            c.update(normal_response='rigid_hard_contact',normal_stiffness_mpa_per_mm=float(kn),
                foundation_thickness_mm=None,normal_tolerance_mm=.0005,
                contact_algorithm='augmented_lagrange',hard_contact_penetration_gate_mm=.002,
                physical_compliance={'kind':'omitted; rigid articular surfaces with numerical hard-contact enforcement',
                    'cartilage_strain_or_stress_available':False,
                    'kn_units':'N/mm^3; numerical parameter, not cartilage modulus/thickness',
                    'stiffness_sensitivity_required':True})
    if cl_stiffness is not None:
        for link in m.get('links',[]):
            if link['type']=='CL':
                link.update(generalized_stiffness_n_per_mm=float(cl_stiffness),
                    solver_law='linear tension-only generalized force/extension, COMBIN39',
                    original_E_area_retained_for_provenance_only=True,
                    k_prior='36 N/mm constant low-strain spring stiffness from Rohlmann prior as reproduced in https://doi.org/10.3389/fbioe.2021.749914; source full ligament law is nonlinear and is NOT reproduced')
    return m

def export(model,protocol,out,*,is_quadratic=True):
    """Use the audited skeleton, then explicitly replace the requested laws."""
    out=Path(out);internal=copy.deepcopy(model)
    # The older skeleton supports absolute stiffness only under its foundation
    # bridge. This is an exporter implementation detail, not the final law.
    for c in internal.get('contacts',[]):
        if c.get('normal_response')=='rigid_hard_contact':c['contact_algorithm']='penalty'
    if is_quadratic:state,cases=quadratic.export(internal,protocol,out,solver)
    else:state,cases=solver.export_all(internal,protocol,out)
    manifest=json.loads((out/'model_manifest.json').read_text(encoding='utf8'))
    text=(out/'model.inp').read_text(encoding='ascii')
    for source,c in zip(model.get('contacts',[]),manifest.get('contacts',[])):
        penalty=source.get('numeric_volume_penalty_n_per_mm3')
        if penalty is None:continue
        et=c['contact_type'];rid=c['real_id'];assert source['slave_material'] is not None
        old='KEYOPT,%d,2,0\n'%et;assert text.count(old)==1
        text=text.replace(old,'KEYOPT,%d,2,1\nKEYOPT,%d,3,0\nKEYOPT,%d,10,1\n'%(et,et,et))
        lines=text.splitlines();index=next(i for i,line in enumerate(lines) if line.startswith('R,%d,,,'%rid))
        parts=lines[index].split(',');parts[4]='%.15g'%-float(penalty);lines[index]=','.join(parts);text='\n'.join(lines)+'\n'
        c.update(contact_algorithm='penalty',KEYOPT2=1,KEYOPT3=0,KEYOPT10=1,FKN_input=-float(penalty),
            normal_compliance_model='explicit deformable cartilage volume + fixed numerical contact penalty',
            numerical_penalty_n_per_mm3=float(penalty),cartilage_deformation_included=True,
            pressure_law=None,normal_stiffness_units='numeric N/mm^3; not cartilage modulus')
    for source,c in zip(model.get('contacts',[]),manifest.get('contacts',[])):
        if source.get('normal_response')!='rigid_hard_contact':continue
        et=c['contact_type'];old='KEYOPT,%d,2,1\n'%et;new='KEYOPT,%d,2,0\n'%et
        assert text.count(old)==1;text=text.replace(old,new)
        update=int(source.get('numeric_stiffness_update',1))
        assert update in (0,1,2)
        before='KEYOPT,%d,10,1\n'%et
        assert text.count(before)==1
        text=text.replace(before,'KEYOPT,%d,10,%d\n'%(et,update))
        c.update(normal_compliance_model='numerical_augmented_Lagrange_hard_contact',pressure_law=None,
            foundation_thickness_mm=None,physical_compression_acceptance=None,
            algorithm='augmented Lagrange',contact_algorithm='augmented_lagrange',KEYOPT2=0,
            numerical_penetration_gate_mm=.002,cartilage_deformation_included=False,
            normal_stiffness_units='N/mm^3; numerical penalty stiffness, not cartilage modulus',
            slave_host='fully rigid constrained auxiliary SHELL181; no cartilage strain meaning')
        c['KEYOPT10']=update
    springs=[]
    for index,(link,row) in enumerate(zip(model.get('links',[]),manifest.get('links',[]))):
        k=link.get('generalized_stiffness_n_per_mm')
        if k is None:continue
        eid=row['element_id'];rid=40000+index
        definition='ET,7,39\nKEYOPT,7,1,0\nKEYOPT,7,2,1\nKEYOPT,7,4,1\n' if not springs else ''
        definition+='R,%d,0,0,10,%.15g\n'%(rid,10*k)
        if definition:
            anchor='/PREP7\n';assert text.count(anchor)==1;text=text.replace(anchor,anchor+definition,1)
        source='EN,%d,%d,%d\n'%(eid,link['nodes'][0]+1,link['nodes'][1]+1)
        assert text.count(source)==1
        text=text.replace(source,'TYPE,7\nREAL,%d\n'%rid+source,1)
        entry={'name':link['name'],'element_id':eid,'link_row_zero_based':index,'real_id':rid,
            'k_n_per_mm':float(k),'law':'F=k*max(length-reference_length,0); native curve/geometry verified independently',
            'element':'COMBIN39','tension_only':True,'constant_positive_slope':True}
        if not protocol['solver_controls']['large_deflection']:
            entry['law']='F=k*max(n0 dot (u2-u1),0); fixed reference-axis small-displacement spring, not finite-length extension'
        row.update(entry);springs.append(entry)
    text_bytes=text.encode('ascii');digest=hashlib.sha256(text_bytes).hexdigest()
    (out/'model.inp').write_bytes(text_bytes)
    bulk_changed=bool(protocol.get('alternative_soft_tissue_source') or protocol.get('calibrated_bulk_constants'))
    manifest.update(model_sha256=digest,generalized_springs=springs,
        change_scope='Explicit research contact/generalized spring alternatives; bulk constants changed only when separately declared in protocol',
        bulk_constants_changed=bulk_changed,
        mechanical_ROM_validated=False)
    write(out/'model_manifest.json',manifest)
    for folder in cases.values():
        (folder/'model.inp').write_bytes(text_bytes)
        solve=(folder/'solve.inp').read_text(encoding='ascii')
        if protocol['solver_controls'].get('unsymmetric_comparison'):
            assert solve.count('NROPT,FULL\n')==1
            solve=solve.replace('NROPT,FULL\n','NROPT,UNSYM,,OFF\n')
        if protocol['solver_controls'].get('adaptive_descent_comparison'):
            assert solve.count('NROPT,FULL\n')==1
            solve=solve.replace('NROPT,FULL\n','NROPT,FULL,,ON\n')
            assert solve.count('LNSRCH,ON\n')==1
            solve=solve.replace('LNSRCH,ON\n','LNSRCH,OFF\n')
        if springs:
            solve=solve.replace('ESEL,S,TYPE,,1,3\n','ESEL,S,TYPE,,1,3\nESEL,A,TYPE,,7\n')
            solve=solve.replace('ESEL,S,TYPE,,3\n','ESEL,S,TYPE,,3\nESEL,A,TYPE,,7\n')
            # The generalized spring has no volumetric SENE definition. Its
            # conservative stored energy is exactly F^2/(2k) on the positive branch.
            anchor='*CFOPEN,link_energy,csv\n';assert solve.count(anchor)==1
            energy=''.join('LENERGY(%d)=LFORCES(%d)**2/%.15g\n'%(s['link_row_zero_based']+1,s['link_row_zero_based']+1,2*s['k_n_per_mm']) for s in springs)
            solve=solve.replace(anchor,energy+anchor)
            extra="ALLSEL,ALL\nESEL,S,TYPE,,7\nETABLE,ERAS\nETABLE,SPF,SMISC,1\nETABLE,SPD,NMISC,1\n*CFOPEN,spring_state,csv\n"
            for s in springs:
                extra+='*GET,SS_F,ELEM,%d,ETAB,SPF\n*GET,SS_D,ELEM,%d,ETAB,SPD\n*VWRITE,%d,SS_D,SS_F\n(F12.0,2(\',\',E24.16))\n'%(s['element_id'],s['element_id'],s['element_id'])
            extra+='*CFCLOS\n'
            tail='ALLSEL,ALL\nFINISH\n/EXIT,NOSAVE\n';assert solve.count(tail)==1
            solve=solve.replace(tail,extra+tail)
        (folder/'solve.inp').write_bytes(solve.encode('ascii'))
        p=folder/'case_manifest.json';case=json.loads(p.read_text(encoding='utf8'))
        case.update(model_sha256=digest,solve_sha256=sha(folder/'solve.inp'),generalized_springs=springs,
            rigid_interface_fsum_scope='SOLID187/285 + LINK180 + generalized COMBIN39; complete physical member-node scope',
            link_energy_scope='raw native LINK180 SENE; generalized spring rows reconstructed F^2/(2k); no strain-energy-share validation claim')
        write(p,case)
    audit={'requested_hard_contact':any(c.get('normal_response')=='rigid_hard_contact' for c in model.get('contacts',[])),
        'cartilage_strain_available':False if any(c.get('normal_response')=='rigid_hard_contact' for c in model.get('contacts',[])) else True,
        'generalized_springs':springs,'model_sha256':digest,
        'checks':{'every_hard_pair_augmented':all(('KEYOPT,%d,2,0\n'%c['contact_type']) in text for c in manifest.get('contacts',[]) if c.get('cartilage_deformation_included') is False),
                  'all_bulk_constitutive_laws_linear_elastic':True,'bulk_constants_changed':bulk_changed}}
    write(out/'explicit_alternative_audit.json',audit)
    return state,cases

def inspect(out,case,model):
    folder=Path(out)/'FE/cases'/case
    return quadratic.inspect_completed(folder,solver) if 'quadratic_cells' in model else solver.inspect_completed_case(folder)

def external_reactions(raw,model,load):
    """Retain only prescribed DOFs, excluding internal MPC forces on free DOFs."""
    raw=np.asarray(raw);support={}
    def add(node,indices):support.setdefault(int(node),np.zeros(6,bool))[list(indices)]=True
    for node in model.get('fixed',[]):add(node,range(3))
    fixed=set(model.get('fixed_rigid_bodies',[]))
    for body in model.get('rigid_bodies',[]):
        if body['name'] in fixed:add(body['pilot_node'],range(6))
    labels=['UX','UY','UZ','ROTX','ROTY','ROTZ']
    for c in [*model.get('constraints',[]),*load.get('prescribed_displacements',[])]:add(c['node'],[labels.index(c['dof'])])
    filtered=raw.copy()
    for row in filtered:row[1:7]*=support.get(int(row[0]),np.zeros(6,bool))
    return filtered

def cartilage_stretch_screen(model,u):
    """Principal stretches in the active cartilage volumes at 39 locations.

    The 20% band is a conservative project screening choice for this linear
    cartilage approximation, not a universal physiological limit.
    """
    selected=np.flatnonzero(np.asarray(model['materials'])==7)
    if not len(selected):return None
    cells=np.asarray(model['quadratic_cells'])[selected]
    x=np.asarray(model['points']);reference=x[cells];current=(x+u[:len(x)])[cells]
    grad=np.array([[-1.,-1.,-1.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    locations=[np.array([i,j,k,4-i-j-k])/4 for i in range(5) for j in range(5-i) for k in range(5-i-j)]
    q=(5+3*np.sqrt(5))/20;r=(5-np.sqrt(5))/20
    locations += [np.array([q if i==j else r for i in range(4)]) for j in range(4)]
    lower=float('inf');upper=0.
    for L in locations:
        derivatives=np.vstack([(4*L[:,None]-1)*grad,[4*(L[i]*grad[j]+L[j]*grad[i]) for i,j in quadratic.EDGES]])
        j0=np.einsum('eni,nj->eij',reference,derivatives);j1=np.einsum('eni,nj->eij',current,derivatives)
        stretch=np.linalg.svd(j1@np.linalg.inv(j0),compute_uv=False)
        lower=min(lower,float(stretch.min()));upper=max(upper,float(stretch.max()))
    return {'elements':len(selected),'locations_per_element':len(locations),'minimum_principal_stretch':lower,
        'maximum_principal_stretch':upper,'max_compressive_engineering_strain':max(1-lower,0.),
        'max_tensile_engineering_strain':max(upper-1,0.),'project_linear_approximation_screen':'.8 <= all sampled principal stretches <= 1.2; conservative project criterion',
        'passed':bool(lower>=.8 and upper<=1.2)}

def analyze(out):
    import pickle
    from scipy.spatial.transform import Rotation
    out=Path(out);m=pickle.load((out/'research_model.pkl').open('rb'))
    p=json.loads((out/'protocol.json').read_text(encoding='utf8'))
    manifest=json.loads((out/'FE/model_manifest.json').read_text(encoding='utf8'))
    result={'ROM_validated':False,'scope':'single-case explicit simplification study, not independent patient validation','cases':{}}
    for name,load in p['loads'].items():
        audit=inspect(out,name,m);item={'completed':audit['completed'],'completion_audit':audit};result['cases'][name]=item
        if not audit['completed']:continue
        folder=out/'FE/cases'/name;u=np.loadtxt(folder/'displacement.csv',delimiter=',',ndmin=2)
        points=np.asarray(m['points']);rot={};fits={}
        for level,ids in m['marker_nodes'].items():rot[level],fits[level]=previous.fit_rotation(points[ids],points[ids]+u[ids])
        axis=int(np.argmax(np.abs(load.get('target_moment_nmm',load['moment_nmm']))));rom={}
        for disc in m['anatomy']['discs']:
            angle=np.rad2deg(Rotation.from_matrix(rot[disc['lower']].T@rot[disc['upper']]).as_rotvec())
            rom[disc['name']]={'ROM_deg':abs(float(angle[axis])),'rotation_vector_deg':angle.tolist()}
        rf=external_reactions(np.loadtxt(folder/'reaction.csv',delimiter=',',ndmin=2),m,load);center=np.array(manifest['load_reference_point_mm'])
        resultant=rf[:,1:4].sum(0)+np.array(load['force_n'])
        moment=(np.cross(points[rf[:,0].astype(int)]-center,rf[:,1:4])+rf[:,4:7]).sum(0)+np.array(load['moment_nmm'])
        merr=float(np.linalg.norm(moment)/max(np.linalg.norm(load.get('target_moment_nmm',load['moment_nmm'])),1.))
        quality=bool(np.linalg.norm(resultant)<.05 and merr<.01 and max(fits.values())<.1)
        item.update(ROM=rom,force_residual_n=float(np.linalg.norm(resultant)),moment_residual_fraction=merr,rigid_fit_residuals_mm=fits)
        if not p['solver_controls']['large_deflection']:
            height=min(float(m['geometry_report']['geometry'][d['name']]['minimum_mesh_node_soft_height_mm']) for d in m['anatomy']['discs'])
            limit=min(.25,.03*height);members={};rotations={}
            for body in m['rigid_bodies']:
                level=body['name'];ids=m['marker_nodes'][level]
                translation=(points[ids]+u[ids]).mean(0)-rot[level]@points[ids].mean(0)
                row=next(x for x in manifest['rigid_bodies'] if x['name']==level)
                usable=np.setdiff1d(body['nodes'],row.get('target_native_PILO_managed_nodes',[]))
                predicted=points[usable]@rot[level].T+translation
                members[level]=float(np.linalg.norm(points[usable]+u[usable]-predicted,axis=1).max())
                rotations[level]=float(np.linalg.norm(np.rad2deg(Rotation.from_matrix(rot[level]).as_rotvec())))
            small_ok=max(members.values())<=limit and max(rotations.values())<=8.
            item['small_rotation_applicability']={'all_exported_rigid_member_fit_max_mm':members,
                'rotation_magnitude_deg':rotations,'member_error_limit_mm':limit,'rotation_limit_deg':8.,
                'scope':'first-order kinematic approximation, not full finite-rotation equilibrium; 3% of minimum soft height and 0.25mm ceiling',
                'passed':bool(small_ok)}
            quality=quality and small_ok
        if 'quadratic_cells' in m:
            item['quadratic_J']=audit['quadratic_sampling'];quality=quality and audit['quadratic_sampling']['passed']
        contacts=[]
        for i,c in enumerate(m['contacts']):
            v=np.loadtxt(folder/('contact_%d.csv'%i),delimiter=',',ndmin=2)
            penetration=float(v[:,3].max());entry={'name':c['name'],'pressure_max_mpa':float(v[:,0].max()),'closure_max_mm':penetration,
                'model':c.get('normal_response','linear_soft_foundation')}
            if c.get('normal_response')=='rigid_hard_contact':
                entry.update(numerical_penetration_gate_mm=.002,cartilage_strain_available=False,passed=penetration<=.002)
            elif c.get('normal_response')=='explicit_linear_cartilage_volume':
                entry.update(numerical_penetration_gate_mm=.002,passed=penetration<=.002,
                    cartilage_strain_available=True,volume_strain_check='required separately; positive Jacobian alone is insufficient')
            else:
                strain=penetration/c['foundation_thickness_mm'];law=float(np.max(np.abs(v[:,0]-c['normal_stiffness_mpa_per_mm']*np.maximum(v[:,3],0)))/max(v[:,0].max(),1e-8))
                entry.update(compression_strain=strain,law_error=law,passed=strain<=.2 and law<.02)
            quality=quality and entry['passed'];contacts.append(entry)
        forces=np.loadtxt(folder/'link_force.csv',delimiter=',',ndmin=1) if m.get('links') else np.array([0.])
        quality=quality and forces.min()>=-.01;spring_checks=[]
        springs=manifest.get('generalized_springs',[])
        if springs:
            states=np.loadtxt(folder/'spring_state.csv',delimiter=',',ndmin=2)
            for s in springs:
                row=states[np.flatnonzero(states[:,0]==s['element_id'])[0]];link=m['links'][s['link_row_zero_based']];ids=link['nodes']
                delta=float(np.linalg.norm((points+u[:len(points)])[ids[1]]-(points+u[:len(points)])[ids[0]])-np.linalg.norm(points[ids[1]]-points[ids[0]]))
                n0=points[ids[1]]-points[ids[0]];n0/=np.linalg.norm(n0)
                projected=float(n0@(u[ids[1]]-u[ids[0]]))
                law_extension=delta if p['solver_controls']['large_deflection'] else projected
                expected=s['k_n_per_mm']*max(law_extension,0.);error=abs(row[2]-expected)
                passed=error<max(1e-4,expected*1e-4) and abs(row[1]-law_extension)<1e-5
                spring_checks.append({'name':s['name'],'native_extension_mm':float(row[1]),'geometric_extension_mm':delta,
                    'projected_reference_extension_mm':projected,'law_extension_mm':law_extension,
                    'law_scope':'finite length' if p['solver_controls']['large_deflection'] else 'linearized projection on initial axis',
                    'force_n':float(row[2]),'expected_force_n':expected,'law_passed':bool(passed)})
                quality=quality and passed
        host=folder/'foundation_shell_host_energy.csv'
        hostmax=float(np.max(np.abs(np.loadtxt(host,ndmin=1)))) if host.is_file() else 0.
        quality=quality and hostmax<1e-6
        if any(c.get('normal_response')=='explicit_linear_cartilage_volume' for c in m['contacts']):
            check=cartilage_stretch_screen(m,u);item['cartilage_stretch_screen']=check
            quality=quality and check is not None and check['passed']
        item.update(contacts=contacts,spring_checks=spring_checks,minimum_link_force_n=float(forces.min()),host_max_energy_nmm=hostmax,quality_passed=bool(quality))
    return result
