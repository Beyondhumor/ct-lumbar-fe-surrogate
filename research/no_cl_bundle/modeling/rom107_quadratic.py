"""Auditable T4-to-T10 diagnostic: same straight geometry, E/nu and boundaries.

SOLID187 has element-internal mixed pressure, so tissue interfaces share nodes.
The existing T4 mapping is retained ONLY for corner diagnostics; the separate
quadratic mapping and sampled isoparametric Jacobians are mandatory as well.
"""
from pathlib import Path
import copy,json,hashlib,re
import numpy as np

EDGES=np.array([[0,1],[1,2],[0,2],[0,3],[1,3],[2,3]])

def elevate(model):
    m=copy.deepcopy(model);n=len(m['points'])
    edges,inverse=np.unique(np.sort(m['cells'][:,EDGES].reshape(-1,2),axis=1),axis=0,return_inverse=True)
    mids=n+np.arange(len(edges));cells10=np.c_[m['cells'],mids[inverse].reshape(-1,6)]
    m['points']=np.vstack([m['points'],m['points'][edges].mean(axis=1)])
    for body in m['rigid_bodies']:
        membership=np.zeros(n,bool);membership[body['nodes']]=True
        boundary=np.all(membership[edges],axis=1)
        body['nodes']=np.r_[body['nodes'],mids[boundary]]
    m['quadratic_cells']=cells10
    m['geometry_report']['quadratic_diagnostic']={
        'element':'SOLID187','midside_nodes':len(edges),'geometry_change':'none: all added points are exact edge midpoints',
        'materials_changed':False,'pressure_formulation':'internal constant pressure for NP/AF; pure displacement for EP',
        'warning':'corner-only volume audit is insufficient; sampled quadratic Jacobian audit also required'}
    return m

def export(model,protocol,out,solver):
    original_split=solver._split_pressures
    # SOLID187 pressure is an internal element variable, not a shared nodal HDSP.
    solver._split_pressures=lambda points,cells,materials,mixed:(points,cells,[],{})
    try:state,cases=solver.export_all(model,protocol,out)
    finally:solver._split_pressures=original_split
    out=Path(out)
    source=(out/'model.inp').read_text(encoding='ascii')
    old='ET,1,285\nET,2,285\nKEYOPT,2,1,1\n'
    assert source.count(old)==1
    pressure_mode=int(protocol.get('solid187_pressure_formulation',1));assert pressure_mode in (1,2)
    source=source.replace(old,'ET,1,187\nKEYOPT,1,6,%d\nET,2,187\nKEYOPT,2,6,0\n'%pressure_mode)
    cells=np.asarray(model['quadratic_cells']);lines=[];replaced=0
    for line in source.splitlines():
        if line.startswith('EN,'):
            eid=int(line.split(',')[1])
            if 1<=eid<=len(cells):
                row=cells[eid-1]+1
                lines+=['EN,%d,'%eid+','.join(map(str,row[:8])),'EMORE,'+','.join(map(str,row[8:]))]
                replaced+=1;continue
        lines.append(line)
    assert replaced==len(cells)
    # A contact on SOLID187 must use all six face nodes. Corner-only contact
    # against a quadratic solid loses its midside surface kinematics.
    edge_nodes={tuple(sorted((int(row[i]),int(row[j])))):int(row[4+k])
        for row in cells for k,(i,j) in enumerate(EDGES)}
    for definition,contact in zip(state.get('contacts',[]),state.get('contact_rows',[])):
        if definition.get('slave_material') is None:continue
        first=contact['first_contact_element'];faces=np.asarray(definition['slave_faces'],int)
        for index,face in enumerate(faces):
            i,j,k=map(int,face)
            nodes=[i,j,k,k,edge_nodes[tuple(sorted((i,j)))],edge_nodes[tuple(sorted((j,k)))],k,edge_nodes[tuple(sorted((k,i)))]]
            token='EN,%d,'%(first+index)
            found=[q for q,line in enumerate(lines) if line.startswith(token)]
            assert len(found)==1
            lines[found[0]]=token+','.join(str(n+1) for n in nodes)
        contact['surface_interpolation']='six-node quadratic triangle, degenerate eight-node CONTA174'
    source='\n'.join(lines)+'\n';digest=hashlib.sha256(source.encode('ascii')).hexdigest()
    (out/'model.inp').write_bytes(source.encode('ascii'))
    manifest=json.loads((out/'model_manifest.json').read_text(encoding='utf8'))
    manifest['contacts']=state['contact_rows']
    manifest.update(model_sha256=digest,solid_element_formulation='SOLID187; type1 KEYOPT6=%d internal u-P, type2 KEYOPT6=0'%pressure_mode,
        pressure_dof_cross_material_coupled=False,pressure_translation_equations=0,
        quadratic_mapping_required='quadratic_mapping.npz',corner_mapping_only='solver_mapping.npz')
    (out/'model_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    np.savez_compressed(out/'quadratic_mapping.npz',points=model['points'],cells=cells)
    for folder in cases.values():
        (folder/'model.inp').write_bytes(source.encode('ascii'))
        p=folder/'case_manifest.json';value=json.loads(p.read_text(encoding='utf8'))
        value.update(model_sha256=digest,solid_element_formulation=manifest['solid_element_formulation'],
                     rigid_interface_fsum_scope='deformable SOLID187/LINK180; same rigid pilot and pure moment',
                     quadratic_jacobian_audit_required=True)
        p.write_text(json.dumps(value,indent=2),encoding='utf8')
    return state,cases

def repair_manifest_newline_digest(out):
    """Correct only demonstrated LF-vs-CRLF metadata; retain all old evidence."""
    out=Path(out);changes=[]
    for manifest_name in [out/'model_manifest.json',*out.glob('cases/*/case_manifest.json')]:
        value=json.loads(manifest_name.read_text(encoding='utf8'))
        path=manifest_name.parent/'model.inp';raw=path.read_bytes()
        actual=hashlib.sha256(raw).hexdigest();canonical=hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()
        if value['model_sha256']==actual:continue
        assert value['model_sha256']==canonical and b'\r\n' in raw,'Not the specific newline metadata error'
        backup=manifest_name.with_suffix('.before_newline_hash_fix.json')
        assert not backup.exists();backup.write_bytes(manifest_name.read_bytes())
        changes.append({'manifest':str(manifest_name),'previous_LF_digest':canonical,'actual_unchanged_file_digest':actual})
        value['model_sha256']=actual
        value['hash_metadata_correction']='Recorded LF-only digest while write_text emitted CRLF on Windows; actual input bytes unchanged; prior manifest retained'
        manifest_name.write_text(json.dumps(value,indent=2),encoding='utf8')
    (out/'hash_metadata_correction.json').write_text(json.dumps({'input_bytes_modified':False,'changes':changes},indent=2),encoding='utf8')
    return changes

def jacobian_check(model,displacement):
    points=np.asarray(model['points']);cells=np.asarray(model['quadratic_cells'])
    reference=points[cells];current=(points+displacement[:len(points)])[cells]
    gradient_L=np.array([[-1.,-1.,-1.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    # All vertices, edge/face/interior lattice locations plus integration points.
    locations=[np.array([i,j,k,4-i-j-k])/4 for i in range(5) for j in range(5-i) for k in range(5-i-j)]
    q=(5+3*np.sqrt(5))/20;r=(5-np.sqrt(5))/20
    locations += [np.array([q if i==j else r for i in range(4)]) for j in range(4)]
    minimum=float('inf');ratio=float('inf');bad=0
    for L in locations:
        derivatives=np.vstack([(4*L[:,None]-1)*gradient_L,
            [4*(L[i]*gradient_L[j]+L[j]*gradient_L[i]) for i,j in EDGES]])
        initial=np.linalg.det(np.einsum('eni,nj->eij',reference,derivatives))
        final=np.linalg.det(np.einsum('eni,nj->eij',current,derivatives))
        assert np.all(initial>0),'Quadratic reference Jacobian invalid'
        bad+=int(np.count_nonzero(~np.isfinite(final)|(final<=0)))
        minimum=min(minimum,float(final.min()));ratio=min(ratio,float((final/initial).min()))
    return {'element':'SOLID187','locations_per_element':len(locations),'nonpositive_samples':bad,
        'minimum_J_mm3':minimum,'minimum_deformed_to_reference_ratio':ratio,'passed':bad==0,
        'scope':'quadratic isoparametric J at tetrahedral lattice and integration points, not merely corner volumes'}

def inspect_completed(case,solver):
    """Same strict completion checks, additionally recognize measured 187 cutbacks.

    Original error text and execution records are retained. Unknown errors,
    unfinished substeps, wrong input hashes and inverted curved cells still fail.
    """
    case=Path(case);mapping=case.parent.parent/'quadratic_mapping.npz'
    with np.load(mapping,allow_pickle=False) as z:
        model={'points':z['points'],'quadratic_cells':z['cells']}
    original=solver._error_cutbacks
    def parse(output):
        records=original(output)
        for entry in records:
            body=' '.join(' '.join(entry['text'].splitlines()[1:]).split())
            match=re.fullmatch(r'Element (\d+) \(type = (\d+), SOLID187\) \(and maybe other elements\) has become highly distorted\. '+re.escape(solver._DISTORTION_TAIL),body)
            recognized=bool(match and 1<=int(match[1])<=len(model['quadratic_cells']) and int(match[2]) in (1,2))
            entry['recognized_SOLID187_distortion']=recognized
            if recognized:
                entry['element_id']=int(match[1]);entry['element_type']=int(match[2])
                step=entry['new_time_increment']
                entry['immediately_followed_by_failed_substep_and_bisection']=bool(
                    entry['failed_substep'] is not None and entry['bisection_number'] is not None and
                    step is not None and np.isfinite(step) and step>0)
        return records
    solver._error_cutbacks=parse
    try:result=solver.inspect_completed_case(case)
    finally:solver._error_cutbacks=original
    result['quadratic_adapter']='Exact native SOLID187 distortion template + immediate failed-substep/cutback; unchanged full-load and payload gates'
    if 'final_tetrahedra' in result:result['final_tetrahedra']['scope']='Corner geometry only; see additional quadratic_sampling'
    if result['completed']:
        displacement=np.loadtxt(case/'displacement.csv',delimiter=',',ndmin=2)
        check=jacobian_check(model,displacement);result['quadratic_sampling']=check
        if not check['passed']:
            result['completed']=False;result['status']='failed'
            result['failure_reasons'].append('Nonpositive sampled quadratic isoparametric Jacobian')
    return result
