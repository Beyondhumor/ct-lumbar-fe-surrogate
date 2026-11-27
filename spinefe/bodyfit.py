"""Independent body-fitted tetrahedra and traceable contact interfaces.

The volume mesh follows the actual supplied surfaces. Separate bodies retain
separate nodes; their tissue interfaces are bonded by MAPDL MPC contacts.
"""
from pathlib import Path
import json
import numpy as np
import trimesh
import pyvista as pv
import tetgen
from scipy.spatial import cKDTree
from .common import require,write_json,fingerprint
from .surface import polydata
from .components import evaluate,ligament_geometry


def boundary(points,cells):
    pattern=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
    faces=cells[:,pattern].reshape(-1,3)
    _,index,count=np.unique(np.sort(faces,axis=1),axis=0,return_index=True,return_counts=True)
    return trimesh.Trimesh(points,faces[index[count==1]],process=False)


def signed_and_scaled_jacobian(points,cells):
    v=points[cells];basis=np.stack([v[:,1]-v[:,0],v[:,2]-v[:,0],v[:,3]-v[:,0]],axis=-1)
    determinant=np.linalg.det(basis)
    scaled=abs(determinant)/np.maximum(np.prod(np.linalg.norm(basis,axis=1),axis=1),1e-300)
    return determinant,scaled


def tetrahedralize(surface,maxvolume,return_surface=False):
    original_volume=surface.volume;repair=None
    t=tetgen.TetGen(np.asarray(surface.vertices),np.asarray(surface.faces,dtype=np.int32))
    options=dict(order=1,quality=True,minratio=1.4,mindihedral=5,maxvolume=maxvolume,fixedvolume=True,steinerleft=-1,quiet=True)
    try:points,cells,_,_=t.tetrahedralize(**options)
    except RuntimeError as e:
        if 'self-intersection' not in str(e).lower():raise
        from .mesh_repair import local_intersection_repair
        surface,repair=local_intersection_repair(surface)
        t=tetgen.TetGen(np.asarray(surface.vertices),np.asarray(surface.faces,dtype=np.int32))
        points,cells,_,_=t.tetrahedralize(**options)
    v=points[cells]
    det=np.linalg.det(np.stack([v[:,1]-v[:,0],v[:,2]-v[:,0],v[:,3]-v[:,0]],axis=-1))
    cells=cells.copy();negative=det<0
    cells[negative,1],cells[negative,2]=cells[negative,2].copy(),cells[negative,1].copy()
    _,scaled=signed_and_scaled_jacobian(points,cells)
    require(np.isfinite(scaled).all() and abs(det).min()>0 and scaled.min()>1e-6,'Numerically degenerate tetrahedron')
    require(abs(abs(det).sum()/6/surface.volume-1)<.01,'Tetrahedral volume does not match surface volume')
    skin=boundary(points,cells)
    pairs=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
    length=np.linalg.norm(points[cells[:,pairs[:,0]]]-points[cells[:,pairs[:,1]]],axis=2)
    report={'nodes':len(points),'tetrahedra':len(cells),'volume_mm3':abs(det).sum()/6,
            'surface_volume_mm3':surface.volume,'minimum_volume_mm3':abs(det).min()/6,
            'original_surface_volume_mm3':original_volume,'local_surface_repair':repair,
            'minimum_scaled_jacobian_basis':scaled.min(),'p01_scaled_jacobian_basis':np.percentile(scaled,1),
            'minimum_edge_mm':length.min(),
            'edge_p95_mm':np.percentile(length,95),'max_edge_mm':length.max(),'target_max_tet_volume_mm3':maxvolume}
    result=(points,cells,skin,report)
    return result+(surface,) if return_surface else result


def mesh_step(path,surface,maxvolume):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.Terminal',0);gmsh.option.setNumber('General.NumThreads',2)
        gmsh.option.setString('Geometry.OCCTargetUnit','MM');gmsh.model.occ.importShapes(str(path));gmsh.model.occ.synchronize()
        require(len(gmsh.model.getEntities(3))==1,'Expected one STEP solid')
        size=(6*np.sqrt(2)*maxvolume)**(1/3)
        gmsh.option.setNumber('Mesh.MeshSizeMin',size*.35);gmsh.option.setNumber('Mesh.MeshSizeMax',size)
        gmsh.option.setNumber('Mesh.Algorithm3D',1);gmsh.option.setNumber('Mesh.Optimize',1)
        gmsh.model.mesh.generate(3)
        tags,coords,_=gmsh.model.mesh.getNodes();points=np.array(coords).reshape(-1,3)
        types,_,connectivity=gmsh.model.mesh.getElements(3);require(list(types)==[4],'Expected only tetrahedral elements')
        order=np.argsort(tags);cells=order[np.searchsorted(np.asarray(tags)[order],connectivity[0])].reshape(-1,4)
        v=points[cells];det=np.linalg.det(np.stack([v[:,1]-v[:,0],v[:,2]-v[:,0],v[:,3]-v[:,0]],axis=-1))
        cells=cells.copy();negative=det<0;cells[negative,1],cells[negative,2]=cells[negative,2].copy(),cells[negative,1].copy()
        require(abs(det).min()>1e-10,'Degenerate STEP tetrahedron')
        require(abs(abs(det).sum()/6/surface.volume-1)<.02,'STEP tetrahedra volume mismatch')
        skin=boundary(points,cells);pairs=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
        length=np.linalg.norm(points[cells[:,pairs[:,0]]]-points[cells[:,pairs[:,1]]],axis=2)
        report={'nodes':len(points),'tetrahedra':len(cells),'volume_mm3':abs(det).sum()/6,
                'surface_volume_mm3':surface.volume,'minimum_volume_mm3':abs(det).min()/6,
                'edge_p95_mm':np.percentile(length,95),'max_edge_mm':length.max(),'target_size_mm':size,'mesher':'Gmsh native STEP'}
        return points,cells,skin,report
    finally:gmsh.finalize()


def interface(model,slave,master,slave_mask,master_mask,name,kind='bonded'):
    s=model['bodies'][slave];m=model['bodies'][master]
    sf=s['skin'].faces[slave_mask];mf=m['skin'].faces[master_mask]
    require(len(sf)>3 and len(mf)>3,'Insufficient interface faces: '+name)
    slave_points=s['points'][np.unique(sf)]
    target=trimesh.Trimesh(m['points'],mf,process=False)
    _,distance,_=trimesh.proximity.closest_point(target,slave_points)
    if kind=='bonded':require(np.percentile(distance,95)<.6 and distance.max()<1.5,name+': excessive bonding gap')
    result={'name':name,'kind':kind,'slave_body':slave,'master_body':master,
            'slave_faces':sf+s['node_offset'],'master_faces':mf+m['node_offset'],
            'gap_p95_mm':np.percentile(distance,95),'gap_max_mm':distance.max(),
            'slave_area_mm2':s['skin'].area_faces[slave_mask].sum()}
    model['contacts'].append(result)


def largest_patch(surface,mask):
    adjacency=surface.face_adjacency;adjacency=adjacency[np.all(mask[adjacency],axis=1)]
    components=trimesh.graph.connected_components(adjacency,nodes=np.flatnonzero(mask),min_len=1)
    require(len(components)>0,'No connected articular patch')
    keep=max(components,key=lambda ids:surface.area_faces[ids].sum());result=np.zeros(len(mask),bool);result[keep]=True
    return result


def build(source,out,settings):
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    anatomy=json.loads((source/'anatomy.json').read_text(encoding='utf-8'))
    parts=json.loads((source/'parts.json').read_text(encoding='utf-8'))
    bones={level:{'mesh':trimesh.load(source/'surfaces'/(level+'.stl'))} for level in ['L3','L4','L5']}
    model={'bodies':{},'contacts':[],'anatomy':anatomy};points=[];cells=[];materials=[];regions=[];info={};reports={};node_offset=0;elem_offset=0
    inputs=[{'name':level,'kind':'bone','level':level,'mesh':b['mesh']} for level,b in bones.items()]
    for region,p in enumerate(inputs,1):
        name=p['name'];surface=p['mesh']
        maximum=settings['bone_maxvolume_mm3'] if p['kind']=='bone' else settings['tissue_maxvolume_mm3']
        if p['kind']=='bone':xyz,conn,skin,report,surface_used=tetrahedralize(surface,maximum,return_surface=True)
        else:xyz,conn,skin,report=mesh_step(p['step'],surface,maximum)
        if p['kind']=='bone':
            bones[name]['mesh']=surface_used
            used=out/'bone_surfaces_used';used.mkdir(exist_ok=True);surface_used.export(used/(name+'.stl'))
        center=xyz[conn].mean(1)
        if p['kind']=='bone':
            distance=np.abs(pv.PolyData(center).compute_implicit_distance(polydata(surface_used))['implicit_distance'])
            v=anatomy['vertebrae'][p['level']]
            posterior=center[:,1]<v['center_xy'][1]-.55*v['radii_xy'][1]
            mat=np.where(distance<=settings.get('cortical_thickness_mm',1.),1,np.where(posterior,6,2))
        else:mat=np.full(len(conn),{'annulus':3,'nucleus':4,'endplate_lower':5,'endplate_upper':5}[p['kind']])
        entry={k:v for k,v in p.items() if k not in ['mesh','step','preview_stl']}
        entry.update(points=xyz,cells=conn,skin=skin,node_offset=node_offset,element_offset=elem_offset,region=region)
        model['bodies'][name]=entry;points.append(xyz);cells.append(conn+node_offset);materials.append(mat);regions.append(np.full(len(conn),region))
        info[region]={'name':name,'kind':p['kind'],'level':p.get('level'),'disc':p.get('disc')}
        reports[name]=report;print('Body-fitted:',name,report['nodes'],report['tetrahedra'],flush=True)
        node_offset+=len(xyz);elem_offset+=len(conn)
    # All four soft-tissue regions share one curvilinear node block per disc.
    # This avoids sliver volumes caused by independent CAD approximations while
    # retaining the same fitted surfaces and compartment definitions.
    from .softmesh import build as soft_build
    for d in anatomy['discs']:
        xyz,groups=soft_build(d,settings.get('soft_size_mm',.9),settings.get('soft_vertical_mm',.7))
        points.append(xyz);offset=node_offset
        for kind,conn in groups.items():
            region=len(info)+1;name=d['name']+'_'+kind;skin=boundary(xyz,conn)
            p=next(p for p in parts if p['name']==name);surface=trimesh.load(source/p['preview_stl'])
            v=xyz[conn];det=np.linalg.det(np.stack([v[:,1]-v[:,0],v[:,2]-v[:,0],v[:,3]-v[:,0]],-1))
            volume=abs(det).sum()/6
            require(abs(volume/p['volume_mm3']-1)<.03,name+': fitted-field mesh/CAD volume mismatch')
            pairs=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
            length=np.linalg.norm(xyz[conn[:,pairs[:,0]]]-xyz[conn[:,pairs[:,1]]],axis=2)
            reports[name]={'nodes_in_shared_disc_block':len(xyz),'tetrahedra':len(conn),'volume_mm3':volume,
                           'cad_volume_mm3':p['volume_mm3'],'max_edge_mm':length.max(),'edge_p95_mm':np.percentile(length,95),
                           'mesher':'common planar compartment mesh extruded along fitted curved endplates'}
            mat={'annulus':3,'nucleus':4,'endplate_lower':5,'endplate_upper':5}[kind]
            model['bodies'][name]={'name':name,'kind':kind,'disc':d['name'],'points':xyz,'cells':conn,'skin':skin,
                                  'node_offset':offset,'element_offset':elem_offset,'region':region}
            cells.append(conn+offset);materials.append(np.full(len(conn),mat));regions.append(np.full(len(conn),region))
            info[region]={'name':name,'kind':kind,'disc':d['name']};elem_offset+=len(conn)
            print('Conformal curved tissue:',name,len(conn),flush=True)
        node_offset+=len(xyz)
    model.update(points=np.vstack(points),cells=np.vstack(cells),materials=np.concatenate(materials),regions=np.concatenate(regions),region_info=info)
    for d in anatomy['discs']:
        prefix=d['name'];af=model['bodies'][prefix+'_annulus'];npb=model['bodies'][prefix+'_nucleus']
        for side,bone,cart in [('lower',d['lower'],prefix+'_endplate_lower'),('upper',d['upper'],prefix+'_endplate_upper')]:
            ep=model['bodies'][cart];bn=model['bodies'][bone]
            n=ep['skin'].face_normals[:,2];contact=n<-.35 if side=='lower' else n>.35
            mid=ep['skin'].triangles_center[contact];bbox=np.array([mid.min(0)-2,mid.max(0)+2]);bc=bn['skin'].triangles_center
            within=np.all((bc>bbox[0])&(bc<bbox[1]),axis=1)
            within&=(bn['skin'].face_normals[:,2]>.05 if side=='lower' else bn['skin'].face_normals[:,2]<-.05)
            interface(model,cart,bone,contact,within,cart+'_bone')
        for sign,label in [(1,'L'),(-1,'R')]:
            upper=model['bodies'][d['upper']];lower=model['bodies'][d['lower']]
            u=anatomy['vertebrae'][d['upper']];l=anatomy['vertebrae'][d['lower']]
            xy=(np.array(u['center_xy'])+np.array(l['center_xy']))/2+np.mean([u['radii_xy'],l['radii_xy']],axis=0)*[sign*.85,-1.4]
            up=upper['skin'];lp=lower['skin'];uc=up.triangles_center;lc=lp.triangles_center
            um=np.sum(((uc[:,:2]-xy)/[10,10])**2,axis=1)<1
            lm=np.sum(((lc[:,:2]-xy)/[10,10])**2,axis=1)<1
            require(um.sum()>3 and lm.sum()>3,'Facet search patch missing')
            target=trimesh.Trimesh(lower['points'],lp.faces[lm],process=False)
            _,dist,triangle=trimesh.proximity.closest_point(target,uc[um])
            cosine=settings.get('facet_opposition_cosine',-.1);limit=settings.get('facet_search_distance_mm',3.)
            normals=target.face_normals[triangle];opposite=np.sum(up.face_normals[um]*normals,axis=1)<cosine
            selected=opposite&(dist<limit)
            ids=np.flatnonzero(um);mask=np.zeros(len(um),bool);mask[ids[selected]]=True
            if settings.get('facet_single_connected_patch',False):mask=largest_patch(up,mask)
            require(mask.sum()>3,prefix+'_'+label+': no sufficiently close opposing facet surfaces')
            # Restrict the target to the opposing joint. An XY-only target
            # would also include the other articular process on L4.
            selected_upper=trimesh.Trimesh(upper['points'],up.faces[mask],process=False)
            _,ldist,lface=trimesh.proximity.closest_point(selected_upper,lc[lm])
            facing=np.sum(lp.face_normals[lm]*selected_upper.face_normals[lface],axis=1)<cosine
            lids=np.flatnonzero(lm);refined=np.zeros(len(lm),bool);refined[lids[(ldist<limit)&facing]]=True
            if settings.get('facet_single_connected_patch',False):refined=largest_patch(lp,refined)
            interface(model,d['upper'],d['lower'],mask,refined,prefix+'_facet_'+label,kind='facet')
    # Actual bone-surface load/fix patches, restricted to the body.
    for level,side,key in [('L3','superior','load'),('L5','inferior','fixed')]:
        b=model['bodies'][level];v=anatomy['vertebrae'][level];xyz=b['points'];ids=np.unique(b['skin'].faces)
        radial=np.sum(((xyz[ids,:2]-v['center_xy'])/(np.array(v['radii_xy'])*.75))**2,axis=1)
        plane=np.array(v[side+'_plane']);distance=abs(xyz[ids,2]-xyz[ids,:2]@plane[:2]-plane[2])
        selected=ids[(radial<1)&(distance<1.5)]
        require(len(selected)>10,'Insufficient load/fix endplate nodes')
        model[key]=selected+b['node_offset']
    model['ligament_geometry']=ligament_geometry(anatomy,bones)
    # Preserve RAS coordinates: the solver gets an explicit centroid offset.
    model['ras_origin_mm']=(model['points'].max(0)+model['points'].min(0))/2
    model['points']-=model['ras_origin_mm']
    np.savez_compressed(out/'mesh.npz',**{k:model[k] for k in ['points','cells','materials','regions','fixed','load','ras_origin_mm']})
    grid=pv.UnstructuredGrid(np.column_stack([np.full(len(model['cells']),4),model['cells']]).ravel(),np.full(len(model['cells']),10,np.uint8),model['points'])
    grid.cell_data['material']=model['materials'];grid.cell_data['region']=model['regions'];grid.save(out/'model.vtu')
    model['report']={'element':'SOLID285 body-fitted mixed u-P tetrahedra','nodes':len(model['points']),'elements':len(model['cells']),
                     'geometry_source':str(source.resolve()),'anatomy_source_sha256':fingerprint(source/'anatomy.json'),
                     'bone_source_sha256':{level:fingerprint(source/'surfaces'/(level+'.stl')) for level in ['L3','L4','L5']},
                     'parts':reports,'regions':info,'settings':settings,'contacts':[{k:v for k,v in c.items() if k not in ['slave_faces','master_faces']} for c in model['contacts']],
                     'research_ready':False}
    model['report']['body_layout']={name:{k:b[k] for k in ['name','kind','node_offset','element_offset','region']}|{'nodes':len(b['points']),'elements':len(b['cells']),'disc':b.get('disc')} for name,b in model['bodies'].items()}
    np.savez_compressed(out/'contacts.npz',**{f'{kind}_{i}':c[kind+'_faces'] for i,c in enumerate(model['contacts']) for kind in ['slave','master']})
    write_json(out/'anatomy.json',anatomy);write_json(out/'ligament_geometry.json',model['ligament_geometry'])
    write_json(out/'quality.json',model['report'])
    return model


def load(folder):
    folder=Path(folder);a=np.load(folder/'mesh.npz');report=json.loads((folder/'quality.json').read_text(encoding='utf-8'))
    model={k:a[k] for k in a.files};model.update(report=report,region_info={int(k):v for k,v in report['regions'].items()},bodies={})
    model['anatomy']=json.loads((folder/'anatomy.json').read_text(encoding='utf-8'))
    for name,b in report['body_layout'].items():
        offset=b['node_offset'];start=b['element_offset'];xyz=model['points'][offset:offset+b['nodes']]+model['ras_origin_mm'];conn=model['cells'][start:start+b['elements']]-offset
        model['bodies'][name]=dict(b,points=xyz,cells=conn,skin=boundary(xyz,conn))
    data=np.load(folder/'contacts.npz');model['contacts']=[]
    for i,c in enumerate(report['contacts']):model['contacts'].append(dict(c,slave_faces=data[f'slave_{i}'],master_faces=data[f'master_{i}']))
    model['ligament_geometry']=json.loads((folder/'ligament_geometry.json').read_text(encoding='utf-8'))
    return model
