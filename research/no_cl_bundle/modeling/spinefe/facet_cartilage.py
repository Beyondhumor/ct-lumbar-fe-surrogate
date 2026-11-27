"""Estimated gap-fitting articular pads for one-case contact-method trials.

Each pad follows facing bone surfaces. Lower face is bonded; upper face permits
sliding with no separation. Its inferred geometry is not CT-segmented cartilage.
"""
from pathlib import Path
import numpy as np,trimesh
from scipy import ndimage
from scipy.spatial import Delaunay
from .common import require,write_json
from .bodyfit import boundary,signed_and_scaled_jacobian
from .components import ray_heights


def projected_bone(body,center,basis):
    return trimesh.Trimesh((body['points']-center)@basis,body['skin'].faces,process=False)


def pad_geometry(model,contact,size=.65,align_bone_edges=False,upper_bone_faces=False,visible_sheet=False,diagnostics_path=None):
    if diagnostics_path is not None:
        write_json(diagnostics_path,{'status':'searching','contact':contact['name'],'attempts':[]})
    try:
        return _pad_geometry(model,contact,size,align_bone_edges,upper_bone_faces,visible_sheet,diagnostics_path)
    except Exception as error:
        if diagnostics_path is not None:
            import json
            path=Path(diagnostics_path);data=json.loads(path.read_text(encoding='utf-8'))
            data.update(status='failed',failure=str(error));write_json(path,data)
        raise


def _pad_geometry(model,contact,size=.65,align_bone_edges=False,upper_bone_faces=False,visible_sheet=False,diagnostics_path=None):
    lower=model['bodies'][contact['master_body']];upper=model['bodies'][contact['slave_body']]
    lf=contact['master_faces']-lower['node_offset'];uf=contact['slave_faces']-upper['node_offset']
    tri=lower['points'][lf];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normal=cross.sum(0);normal/=np.linalg.norm(normal)
    center=np.average(tri.mean(1),weights=np.linalg.norm(cross,axis=1),axis=0)
    first=np.array([0.,0.,1.])-normal[2]*normal;first/=np.linalg.norm(first)
    basis=np.column_stack([first,np.cross(normal,first),normal])
    lb=projected_bone(lower,center,basis);ub=projected_bone(upper,center,basis)
    visibility={}
    if visible_sheet:
        from .facet_overlay import visible_faces
        lf,visibility['lower']=visible_faces(lb,lf,upper=False)
        uf,visibility['upper']=visible_faces(ub,uf,upper=True)
    if align_bone_edges or upper_bone_faces or visible_sheet:
        # Restrict the fitted footprint to the actual articular triangle union,
        # rather than its convex hull or another nearby face of the full bone.
        lb=trimesh.Trimesh(lb.vertices,lf,process=False);ub=trimesh.Trimesh(ub.vertices,uf,process=False)
    lproj=lb.vertices[np.unique(lf),:2];uproj=ub.vertices[np.unique(uf),:2]
    low=np.maximum(lproj.min(0),uproj.min(0));high=np.minimum(lproj.max(0),uproj.max(0));h=.3
    shape=np.ceil((high-low)/h).astype(int)+1;ij=np.indices(shape).reshape(2,-1).T;xy=low+ij*h
    inside=(Delaunay(lproj).find_simplex(xy)>=0)&(Delaunay(uproj).find_simplex(xy)>=0)
    lower_z=ray_heights(lb,xy,'superior',[0,0,0]);upper_z=ray_heights(ub,xy,'inferior',[0,0,0])
    gap=upper_z-lower_z
    valid=(inside&np.isfinite(gap)&(gap>.15)&(gap<3.)).reshape(tuple(shape))
    valid=ndimage.binary_opening(valid,iterations=1);labels,n=ndimage.label(valid)
    sizes=np.bincount(labels.ravel());sizes[0]=0;require(n>0,contact['name']+': no resolvable positive joint space')
    valid=ndimage.binary_erosion(labels==sizes.argmax(),iterations=1)
    require(valid.sum()>80,contact['name']+': joint footprint too small')
    coords=low+np.argwhere(valid)*h;rmax=(coords.max(0)-coords.min(0))/2
    center2=(coords.min(0)+coords.max(0))/2
    peak=low+np.array(np.unravel_index(np.argmax(ndimage.distance_transform_edt(valid)),valid.shape))*h
    unit=np.linspace(-.9,.9,13);samples=np.array([(a,b) for a in unit for b in unit if a*a+b*b<.9**2])
    theta=np.arange(128)*2*np.pi/128;samples=np.vstack([samples,np.c_[np.cos(theta),np.sin(theta)]])
    candidates=[]
    for base in [center2,coords.mean(0),peak]:
        for dx,dy in [(0,0),(-.5,0),(.5,0),(0,-.5),(0,.5)]:
            c=base+[dx,dy]
            for sx in np.linspace(.25,1,16):
                for sy in np.linspace(.25,1,16):
                    radii=rmax*[sx,sy];ids=np.rint((c+samples*radii-low)/h).astype(int)
                    if np.any(ids<0) or np.any(ids>=shape):continue
                    if np.all(valid[tuple(ids.T)]):candidates.append((np.prod(radii),c,radii))
    # The raster only proposes footprints. A concave joint patch can contain a
    # tiny hole between its 0.3 mm sample locations, so the largest proposed
    # ellipse may still miss a bone at an actual mesh node. Preserve that first
    # choice when it passes; otherwise search the remaining footprints in area
    # order and apply the identical physical and mesh-quality gates to each.
    attempts=[];seen=set()
    def checkpoint(status):
        if diagnostics_path is not None:
            write_json(diagnostics_path,{'status':status,'contact':contact['name'],'attempts':attempts})
    for _,c,radii in sorted(candidates,key=lambda a:a[0],reverse=True):
        key=tuple(np.round(np.r_[c,radii],10))
        if key in seen:continue
        seen.add(key)
        if np.pi*np.prod(radii)<=12.:break
        row={'center_local_mm':c,'radii_mm':radii,'proposed_area_mm2':float(np.pi*np.prod(radii))}
        attempts.append(row)
        try:
            result=_mesh_pad(contact,size,align_bone_edges,upper_bone_faces,visible_sheet,
                lb,ub,lf,uf,normal,center,basis,visibility,c,radii)
            row.update(status='passed',nodes=len(result[0]),minimum_thickness_mm=result[5]['inferred_thickness_min_mm'],
                       maximum_thickness_mm=result[5]['inferred_thickness_max_mm'])
            result[5]['footprint_search']={'attempts':len(attempts),'fallback_used':len(attempts)>1,
                'method':'area-ranked raster proposals; actual mesh vertices, edge midpoints and triangle centroids must intersect both bones with unchanged gap limits'}
            checkpoint('passed');return result
        except ValueError as error:
            row.update(status='rejected',reason=str(error));checkpoint('searching')
    if visible_sheet and not align_bone_edges and not upper_bone_faces:
        # Some real articular patches are crescent shaped. Preserve that
        # concavity (and holes), rather than spanning it with a convex hull or
        # rejecting a large usable region merely because no ellipse fits.
        row={'method':'connected_safe_raster','status':'searching'};attempts.append(row)
        try:
            xy,tri,raster_report=_safe_raster_footprint(valid,low,h,lb,ub)
            c=xy.mean(0);radii=(xy.max(0)-xy.min(0))/2
            result=_mesh_pad(contact,size,align_bone_edges,upper_bone_faces,visible_sheet,
                lb,ub,lf,uf,normal,center,basis,visibility,c,radii,footprint=(xy,tri))
            row.update(status='passed',**raster_report)
            result[5]['footprint_search']={'attempts':len(attempts),'fallback_used':True,
                'method':'non-convex raster cells with finite physical joint gap at vertices, edge midpoints and triangle centroids; largest edge-connected triangle patch',
                **raster_report}
            result[5]['footprint_shape']='non-convex safe raster patch'
            checkpoint('passed');return result
        except ValueError as error:
            row.update(status='rejected',reason=str(error));checkpoint('searching')
    checkpoint('failed')
    raise ValueError(contact['name']+': no cartilage footprint passes actual-surface thickness, fit and mesh quality checks; '+
                     (attempts[-1]['reason'] if attempts else 'cartilage patch area <12 mm2; review required'))


def _safe_raster_footprint(valid,low,h,lb,ub):
    """Triangulate only actual valid raster cells without filling concavities."""
    nx,ny=valid.shape
    quad=valid[:-1,:-1]&valid[1:,:-1]&valid[1:,1:]&valid[:-1,1:]
    ij=np.argwhere(quad);require(len(ij)>0,'No complete valid articular grid cells')
    a=ij[:,0]*ny+ij[:,1];b=a+ny;c=b+1;d=a+1
    tri=np.vstack([np.c_[a,b,c],np.c_[a,c,d]])
    used=np.unique(tri);mapping=np.full(nx*ny,-1);mapping[used]=np.arange(len(used))
    xy=low+np.c_[used//ny,used%ny]*h;tri=mapping[tri]
    samples=np.concatenate([xy[tri],xy[tri].mean(1)[:,None,:],
        ((xy[tri][:,[0,1,2]]+xy[tri][:,[1,2,0]])/2)],axis=1)
    flat=samples.reshape(-1,2);lo=ray_heights(lb,flat,'superior',[0,0,0]);hi=ray_heights(ub,flat,'inferior',[0,0,0])
    gap=(hi-lo).reshape(len(tri),-1);safe=np.all(np.isfinite(gap)&(gap>.05)&(gap<3.),axis=1)
    rejected=int((~safe).sum());tri=tri[safe]
    require(len(tri)>0,'No raster triangles pass actual bone-ray checks')
    surface=trimesh.Trimesh(np.c_[xy,np.zeros(len(xy))],tri,process=False)
    patches=trimesh.graph.connected_components(surface.face_adjacency,nodes=np.arange(len(tri)),min_len=1)
    areas=surface.area_faces;patch_areas=[float(areas[p].sum()) for p in patches];largest=int(np.argmax(patch_areas))
    tri=tri[patches[largest]];used=np.unique(tri);mapping=np.full(len(xy),-1);mapping[used]=np.arange(len(used));tri=np.sort(mapping[tri],axis=1);xy=xy[used]
    require(patch_areas[largest]>12.,'Actual connected cartilage footprint area <12 mm2; review required')
    return xy,tri,{'retained_area_mm2':patch_areas[largest],'connected_patch_areas_mm2':patch_areas,
                   'invalid_triangles_rejected':rejected,'triangles':len(tri),'raster_spacing_mm':h}


def _mesh_pad(contact,size,align_bone_edges,upper_bone_faces,visible_sheet,lb,ub,lf,uf,normal,center,basis,visibility,c,radii,footprint=None):
    area=np.pi*np.prod(radii)
    if footprint is not None:
        xy,tri=footprint;t=xy[tri];area=float(np.abs(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])).sum()/2)
        lo=ray_heights(lb,xy,'superior',[0,0,0]);hi=ray_heights(ub,xy,'inferior',[0,0,0])
    elif upper_bone_faces:
        from .facet_overlay import upper_face_mesh
        xy,tri,lo,hi=upper_face_mesh(lb,ub,uf,c,radii,size)
        tri=np.sort(tri,axis=1)
        t=xy[tri];area=float(np.abs(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])).sum()/2)
    else:
        import gmsh
        gmsh.initialize()
        try:
            gmsh.option.setNumber('General.Terminal',0);gmsh.option.setNumber('General.NumThreads',1)
            # OCC requires its first ellipse radius to be the major radius.
            # Anatomical local x/y axes have no such ordering. Preserve those
            # axes by rotating an OCC-compliant ellipse when y is longer.
            disk=gmsh.model.occ.addDisk(c[0],c[1],0,float(max(radii)),float(min(radii)))
            if radii[1]>radii[0]:
                gmsh.model.occ.rotate([(2,disk)],c[0],c[1],0,0,0,1,np.pi/2)
            gmsh.model.occ.synchronize()
            if align_bone_edges:
                from .facet_overlay import insert_edges
                insert_edges(gmsh,lb,ub,lf,uf,disk)
            gmsh.option.setNumber('Mesh.MeshSizeMin',size*.8);gmsh.option.setNumber('Mesh.MeshSizeMax',size)
            gmsh.model.mesh.generate(2);tags,xyz,_=gmsh.model.mesh.getNodes();xy=np.array(xyz).reshape(-1,3)[:,:2]
            types,_,nodes=gmsh.model.mesh.getElements(2);require(list(types)==[2],'Cartilage footprint must be triangles')
            order=np.argsort(tags);tri=order[np.searchsorted(np.array(tags)[order],nodes[0])].reshape(-1,3);tri=np.sort(tri,axis=1)
            used=np.unique(tri);mapping=np.full(len(xy),-1);mapping[used]=np.arange(len(used));tri=mapping[tri];xy=xy[used]
        finally:gmsh.finalize()
        lo=ray_heights(lb,xy,'superior',[0,0,0]);hi=ray_heights(ub,xy,'inferior',[0,0,0])
    require(area>12.,contact['name']+': cartilage patch area <12 mm2; review required')
    gap=hi-lo
    finite=np.isfinite(gap)
    require(finite.all() and gap.min()>.05 and gap.max()<3.,
            contact['name']+': invalid pad thickness (missing rays='+str(int((~finite).sum()))+')')
    # Check between meshed vertices as well: a triangle can bridge a small
    # projected hole even if every vertex happened to hit a bone surface.
    triangles=xy[tri]
    interior=np.vstack([triangles.mean(1),(triangles[:,0]+triangles[:,1])/2,
                        (triangles[:,1]+triangles[:,2])/2,(triangles[:,2]+triangles[:,0])/2])
    sample_lo=ray_heights(lb,interior,'superior',[0,0,0]);sample_hi=ray_heights(ub,interior,'inferior',[0,0,0])
    sample_gap=sample_hi-sample_lo
    require(np.isfinite(sample_gap).all() and sample_gap.min()>.05 and sample_gap.max()<3.,
            contact['name']+': footprint triangles cross missing or invalid joint space')
    for body,faces,height,side in [(lb,lf,lo,'lower'),(ub,uf,hi,'upper')]:
        target=trimesh.Trimesh(body.vertices,faces,process=False)
        _,distance,_=trimesh.proximity.closest_point(target,np.c_[xy,height])
        require(np.percentile(distance,95)<.15 and distance.max()<.4,
                contact['name']+' '+side+': candidate cartilage/bone fit failed')
    layers=max(3,int(np.ceil(gap.max()/.35)));steps=np.linspace(0,1,layers+1);count=len(xy)
    local=np.vstack([np.c_[xy,lo+t*gap] for t in steps]);xyz=local@basis.T+center;cells=[]
    for k in range(layers):
        a,b,z=(tri[:,i]+k*count for i in range(3));au,bu,zu=a+count,b+count,z+count
        cells.append(np.stack([np.c_[a,b,z,zu],np.c_[a,b,zu,bu],np.c_[a,bu,zu,au]],axis=1).reshape(-1,4))
    cells=np.vstack(cells);det,scaled=signed_and_scaled_jacobian(xyz,cells);negative=det<0
    cells[negative,1],cells[negative,2]=cells[negative,2].copy(),cells[negative,1].copy()
    require(abs(det).min()>0 and scaled.min()>1e-6,'Degenerate cartilage tetrahedron')
    skin=boundary(xyz,cells);checked=skin.copy();checked.remove_unreferenced_vertices()
    require(checked.is_volume and checked.body_count==1,'Cartilage is not one closed positive-volume solid')
    bottom=tri[:,[0,2,1]];top=tri+layers*count
    # Orient each contact face geometrically; Gmsh node ordering is arbitrary.
    for faces,sign in [(bottom,-1),(top,1)]:
        t=xyz[faces];wrong=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])@normal*sign<0
        faces[wrong,1],faces[wrong,2]=faces[wrong,2].copy(),faces[wrong,1].copy()
    report={'name':contact['name']+'_cartilage','footprint_area_mm2':area,'original_facet_slave_area_mm2':contact['slave_area_mm2'],
        'inferred_thickness_min_mm':float(gap.min()),'inferred_thickness_max_mm':float(gap.max()),
        'volume_mm3':float(abs(det).sum()/6),'elements':len(cells),'nodes':len(xyz),
        'minimum_scaled_jacobian_basis':float(scaled.min()),'frame_center_ras_mm':center,'frame_axes':basis,
        'footprint_center_local_mm':c,'footprint_radii_mm':radii,
        'geometry_assumption':'equivalent pad occupying positive articular bone gap; combines unsegmented cartilage/joint-space estimate',
        'upper_interface':'no separation, frictionless sliding permitted','lower_interface':'bonded',
        'bone_edge_constrained_footprint_mesh':align_bone_edges,
        'upper_interface_matches_bone_facets':upper_bone_faces,
        'visible_contact_sheet':visibility,
        'tissue_measurement_status':'geometric prior only; not segmented or measured cartilage'}
    return xyz,cells,skin,bottom,top,report,lf,uf


def add(model,out,align_bone_edges=False,upper_bone_faces=False,visible_sheet=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);facets=[c for c in model['contacts'] if c['kind']=='facet'];reports=[]
    require(len(facets)==4,'Single L3-L5 model must have four facet pairs')
    model['contacts']=[c for c in model['contacts'] if c['kind']!='facet']
    for c in facets:
        xyz,cells,skin,bottom,top,report,lf,uf=pad_geometry(model,c,align_bone_edges=align_bone_edges,upper_bone_faces=upper_bone_faces,visible_sheet=visible_sheet,
            diagnostics_path=out/(c['name']+'_footprint_candidates.json'));name=report['name'];node=len(model['points']);element=len(model['cells']);region=max(model['region_info'])+1
        model['bodies'][name]={'name':name,'kind':'facet_cartilage','disc':c['name'][:5],
            'points':xyz,'cells':cells,'skin':skin,'node_offset':node,'element_offset':element,'region':region}
        model['points']=np.vstack([model['points'],xyz-model['ras_origin_mm']]);model['cells']=np.vstack([model['cells'],cells+node])
        model['materials']=np.r_[model['materials'],np.full(len(cells),7)];model['regions']=np.r_[model['regions'],np.full(len(cells),region)]
        model['region_info'][region]={'name':name,'kind':'facet_cartilage','disc':c['name'][:5]}
        for suffix,kind,faces,master in [('lower','bonded',bottom,'master'),('upper','no_separation',top,'slave')]:
            target_body=c[master+'_body'];b=model['bodies'][target_body]
            target_faces=(lf if master=='master' else uf)+b['node_offset']
            target=trimesh.Trimesh(b['points'],target_faces-b['node_offset'],process=False)
            _,distance,_=trimesh.proximity.closest_point(target,xyz[np.unique(faces)])
            require(np.percentile(distance,95)<.15 and distance.max()<.4,
                    f'{name} {suffix}: cartilage/bone fit failed (P95={np.percentile(distance,95):.6f} mm, max={distance.max():.6f} mm)')
            model['contacts'].append({'name':name+'_'+suffix,'kind':kind,'slave_body':name,'master_body':target_body,
                'slave_faces':faces+node,'master_faces':target_faces,'gap_p95_mm':float(np.percentile(distance,95)),
                'gap_max_mm':float(distance.max()),'slave_area_mm2':float(trimesh.triangles.area(xyz[faces]).sum())})
        skin.export(out/(name+'.stl'));model['report']['parts'][name]=report;reports.append(report)
        print('Facet cartilage',name,report['footprint_area_mm2'],report['inferred_thickness_min_mm'],report['inferred_thickness_max_mm'],flush=True)
    write_json(out/'cartilage_geometry.json',reports)
    return model


def save(model,out):
    import pyvista as pv
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'mesh.npz',**{k:model[k] for k in ['points','cells','materials','regions','fixed','load','ras_origin_mm']})
    report=model['report'];report.update(nodes=len(model['points']),elements=len(model['cells']),regions=model['region_info'])
    report['contacts']=[{k:v for k,v in c.items() if k not in ['slave_faces','master_faces']} for c in model['contacts']]
    report['body_layout']={name:{k:b[k] for k in ['name','kind','node_offset','element_offset','region']}|{'nodes':len(b['points']),'elements':len(b['cells']),'disc':b.get('disc')} for name,b in model['bodies'].items()}
    write_json(out/'quality.json',report);write_json(out/'anatomy.json',model['anatomy']);write_json(out/'ligament_geometry.json',model['ligament_geometry'])
    np.savez_compressed(out/'contacts.npz',**{f'{kind}_{i}':c[kind+'_faces'] for i,c in enumerate(model['contacts']) for kind in ['slave','master']})
    grid=pv.UnstructuredGrid(np.c_[np.full(len(model['cells']),4),model['cells']].ravel(),np.full(len(model['cells']),10,np.uint8),model['points'])
    grid.cell_data['material']=model['materials'];grid.cell_data['region']=model['regions'];grid.save(out/'model.vtu')
