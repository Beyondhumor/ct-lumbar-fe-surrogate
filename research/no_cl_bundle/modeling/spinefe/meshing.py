"""Conformal background cells sampled from smoothed bone and SolidWorks STEP solids.

The mesh is intentionally labelled a voxel approximation. Shared tetrahedron edge
midpoints prevent disconnected material interfaces. No artificial springs bridge gaps.
"""
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import trimesh
import pyvista as pv
from .anatomy import zplane
from .common import require


def contains(surface,points):
    pd=pv.PolyData(surface.vertices,np.column_stack([np.full(len(surface.faces),3),surface.faces]).ravel())
    selected=pv.PolyData(points).select_enclosed_points(pd,tolerance=1e-7,check_surface=True)
    return np.array(selected['SelectedPoints'],bool)


def step_surface(path,reference_volume=None,verification=None):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.Terminal',0)
        gmsh.option.setString('Geometry.OCCTargetUnit','MM')
        gmsh.model.occ.importShapes(str(path));gmsh.model.occ.synchronize()
        volumes=gmsh.model.getEntities(3)
        require(len(volumes)==1,'STEP must contain exactly one solid: '+str(path))
        volume=gmsh.model.occ.getMass(*volumes[0])
        gmsh.option.setNumber('Mesh.MeshSizeMin',.8);gmsh.option.setNumber('Mesh.MeshSizeMax',1.5)
        gmsh.model.mesh.generate(2)
        tags,xyz,_=gmsh.model.mesh.getNodes(); xyz=np.asarray(xyz).reshape(-1,3)
        types,_,node_lists=gmsh.model.mesh.getElements(2)
        faces=[]
        order=np.argsort(tags);sorted_tags=tags[order]
        for t,n in zip(types,node_lists):
            require(t==2,'Expected linear triangles from STEP surface mesher')
            faces.append(order[np.searchsorted(sorted_tags,n)].reshape(-1,3))
        mesh=trimesh.Trimesh(xyz,np.vstack(faces),process=True);mesh.fix_normals()
        require(mesh.is_volume,'STEP surface is not closed')
        require(abs(mesh.volume/volume-1)<.03,'STEP surface volume approximation exceeds 3%')
        info={'method':'OpenCASCADE solid mass','occ_volume_mm3':volume}
        if reference_volume is not None and abs(volume/reference_volume-1)>=.001:
            # Adaptive surface integration avoids the default OCC mass shortcut
            # on very thin spline lofts. Do not relax the native/STEP tolerance:
            # two independent tessellation resolutions must first converge.
            samples=[]
            for size in [.6,.3]:
                gmsh.model.mesh.clear()
                gmsh.option.setNumber('Mesh.MeshSizeMin',size*.8);gmsh.option.setNumber('Mesh.MeshSizeMax',size)
                gmsh.model.mesh.generate(2)
                refined_tags,refined_xyz,_=gmsh.model.mesh.getNodes()
                refined_types,_,refined_lists=gmsh.model.mesh.getElements(2)
                require(list(refined_types)==[2],'Refined STEP surface must contain triangles')
                refined_order=np.argsort(refined_tags)
                refined_faces=refined_order[np.searchsorted(refined_tags[refined_order],refined_lists[0])].reshape(-1,3)
                refined=trimesh.Trimesh(np.asarray(refined_xyz).reshape(-1,3),refined_faces,process=True);refined.fix_normals()
                require(refined.is_volume and refined.body_count==1,'Refined STEP surface is not one closed solid')
                samples.append({'mesh_size_mm':size,'volume_mm3':float(refined.volume),'faces':len(refined.faces)})
            converged=abs(samples[-1]['volume_mm3']/samples[-2]['volume_mm3']-1)
            require(converged<.0005,'STEP surface volume integration has not converged to 0.05%')
            volume=samples[-1]['volume_mm3']
            info.update(method='converged oriented STEP-surface volume integration',surface_integration=samples,relative_integration_change=converged)
        if verification is not None:
            info.update(checked_volume_mm3=volume,native_volume_mm3=reference_volume,
                        relative_native_difference=abs(volume/reference_volume-1) if reference_volume is not None else None)
            verification.update(info)
        return mesh,volume
    finally:gmsh.finalize()


def conformal_nodes(cells,origin,h,element):
    offsets=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])
    lattice=cells[:,None,:]+offsets
    ijk,inv=np.unique(lattice.reshape(-1,3),axis=0,return_inverse=True)
    points=origin+ijk*h;hexes=inv.reshape(-1,8)
    if element=='hex8':return points,hexes,np.arange(len(cells))
    pattern=np.array([[0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6],[0,5,1,6]])
    tet=hexes[:,pattern].reshape(-1,4)
    if element=='tet4':return points,tet,np.repeat(np.arange(len(cells)),6)
    # SOLID187 edge order: IJ JK KI IL JL KL.
    pairs=np.array([[0,1],[1,2],[2,0],[0,3],[1,3],[2,3]])
    edges=np.sort(tet[:,pairs].reshape(-1,2),axis=1)
    unique,reverse=np.unique(edges,axis=0,return_inverse=True)
    mids=points[unique].mean(1)
    return np.vstack([points,mids]),np.column_stack([tet,reverse.reshape(-1,6)+len(points)]),np.repeat(np.arange(len(cells)),6)


def separate_bone_nodes(points,cells,ereg,regions):
    """Prevent accidental bonding of adjacent vertebrae at coarse-grid facet faces."""
    soft=np.unique(cells[np.isin(ereg,[k for k,v in regions.items() if v['material']>=3])])
    levels=sorted({v['level'] for v in regions.values() if 'level' in v})
    taken=set();result=cells.copy();extra=[];split=0
    for level in levels:
        rows=np.isin(ereg,[k for k,v in regions.items() if v.get('level')==level])
        ids=np.unique(cells[rows]);conflicts=np.setdiff1d(np.array(sorted(taken.intersection(ids)),dtype=int),soft)
        if len(conflicts):
            lookup=np.arange(len(points));lookup[conflicts]=np.arange(len(points)+len(extra),len(points)+len(extra)+len(conflicts))
            result[rows]=lookup[cells[rows]];extra.extend(points[conflicts]);split+=len(conflicts)
        taken.update(ids)
    return (np.vstack([points,np.asarray(extra)]) if extra else points),result,split


def build(bones,anatomy,tissues,out,cfg):
    h=float(cfg['cell_mm']);element=cfg.get('element','tet10')
    require(element in ['tet4','tet10','hex8'],'element must be tet4, tet10, or hex8')
    require(.2<=h<=4,'cell_mm must be 0.2 to 4 mm')
    bounds=np.array([b['mesh'].bounds for b in bones.values()])
    origin=np.floor(bounds[:,0,:].min(0)/h)*h-2*h
    high=np.ceil(bounds[:,1,:].max(0)/h)*h+2*h
    shape=np.ceil((high-origin)/h).astype(int)
    require(np.prod(shape)<cfg.get('max_background_cells',8000000),'Background grid exceeds memory budget')
    lattice=np.indices(shape).reshape(3,-1).T
    centers=origin+(lattice+.5)*h
    grid=np.zeros(tuple(shape),np.int16);regions={};idx=0;cad_report=[]
    for level,bone in bones.items():
        inside=contains(bone['mesh'],centers).reshape(tuple(shape))
        require(inside.sum()>10,level+': empty bone sampling')
        distance=ndimage.distance_transform_edt(inside,sampling=h)
        cortical=inside & (distance <= cfg.get('cortical_thickness_mm',1.)+h/2)
        for kind,mask,mat in [('cortical',cortical,1),('cancellous',inside & ~cortical,2)]:
            idx+=1;regions[idx]={'name':level+'_'+kind,'level':level,'material':mat,'kind':kind}
            grid[mask]=idx
    for tissue in tissues:
        mesh,volume=step_surface(tissue['step'])
        require(abs(volume/tissue['volume_mm3']-1)<.001,'SolidWorks/STEP unit or volume mismatch')
        inside=contains(mesh,centers).reshape(tuple(shape))
        idx+=1;mat={'annulus':3,'nucleus':4,'endplate_lower':5,'endplate_upper':5}[tissue['kind']]
        regions[idx]={'name':tissue['name'],'disc':tissue['disc'],'kind':tissue['kind'],'material':mat}
        overlap=int(np.count_nonzero(inside & (grid>0)))
        # Cartilage/disc overwrite small overlaps with bone planes, and all overlap is reported.
        grid[inside]=idx
        cad_report.append({'name':tissue['name'],'cad_volume_mm3':volume,'voxel_volume_mm3':inside.sum()*h**3,'overwritten_cells':overlap})
    components,n=ndimage.label(grid>0)
    sizes=np.bincount(components.ravel());sizes[0]=0
    require(sizes.max()>0,'Empty mesh')
    removed=1-sizes.max()/np.count_nonzero(grid)
    require(removed<.01,'Geometry is disconnected; largest-component loss '+str(round(removed,4))+'. Review planes/footprints or refine cell size.')
    grid[components!=sizes.argmax()]=0
    for k,v in regions.items():
        v['cells']=int(np.count_nonzero(grid==k));require(v['cells']>0,'Region disappeared at this mesh size: '+v['name'])
    cells=np.argwhere(grid>0);cell_regions=grid[tuple(cells.T)]
    xyz,connectivity,parents=conformal_nodes(cells,origin,h,element)
    ereg=cell_regions[parents];materials=np.array([regions[int(k)]['material'] for k in ereg])
    xyz,connectivity,split=separate_bone_nodes(xyz,connectivity,ereg,regions)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    stars=np.column_stack([np.repeat(connectivity[:,0],connectivity.shape[1]-1),connectivity[:,1:].ravel()])
    graph=coo_matrix((np.ones(len(stars),np.uint8),(stars[:,0],stars[:,1])),shape=(len(xyz),len(xyz))).tocsr()
    count,_=connected_components(graph,directed=False)
    require(count==1,'Mesh has disconnected components after separating adjacent bones; review disc interfaces')
    center=(xyz.min(0)+xyz.max(0))/2
    # Endplate constraints/load sets come from actual bone nodes near fitted body endplate.
    sets={};names=list(bones)
    for level,side,key in [(names[0],'superior_plane','load'),(names[-1],'inferior_plane','fixed')]:
        v=anatomy['vertebrae'][level];c=np.array(v['center_xy']);r=np.array(v['radii_xy'])*.85
        bone_elems=np.isin(ereg,[k for k,vv in regions.items() if vv.get('level')==level])
        candidates=np.unique(connectivity[bone_elems])
        p=xyz[candidates];radial=np.sum(((p[:,:2]-c)/r)**2,axis=1)
        dist=abs(p[:,2]-zplane(v[side],p[:,:2]))
        selected=candidates[(radial<1)&(dist<h*.8)]
        require(len(selected)>8,'Too few nodes for '+key+' endplate set')
        sets[key]=selected
    if all('bottom_surface' in d for d in anatomy['discs']):
        from .components import ligament_geometry
        ligaments=project_ligament_bundles(xyz,connectivity,ereg,regions,ligament_geometry(anatomy,bones))
    else:ligaments=ligament_anchors(xyz,connectivity,ereg,regions,anatomy)
    # Patient-origin offset is explicit and invertible.
    points=xyz-center
    np.savez_compressed(Path(out)/'mesh.npz',points=points,cells=connectivity,regions=ereg,materials=materials,
                        fixed=sets['fixed'],load=sets['load'],ras_origin_mm=center)
    vtk_type={'hex8':12,'tet10':24,'tet4':10}[element]
    pvgrid=pv.UnstructuredGrid(np.column_stack([np.full(len(connectivity),connectivity.shape[1]),connectivity]).ravel(),np.full(len(connectivity),vtk_type,np.uint8),points)
    pvgrid.cell_data['material']=materials;pvgrid.cell_data['region']=ereg
    pvgrid.save(Path(out)/'model.vtu')
    return {'points':points,'cells':connectivity,'regions':ereg,'materials':materials,'region_info':regions, 'fixed':sets['fixed'],'load':sets['load'],'ligaments':ligaments,'element':element,'ras_origin_mm':center,
            'report':{'nodes':len(points),'elements':len(connectivity),'cell_mm':h,'max_element_edge_mm':h*np.sqrt(3),'element':element, 'discarded_island_fraction':removed,'separated_bone_interface_nodes':split,'connected_node_graph_components':count,'cad_sampling':cad_report,'research_mesh_requirement_met':h*np.sqrt(3)<=1.,'regions':regions}}


def ligament_anchors(xyz,conn,ereg,regions,anatomy):
    trees={};nodes={};lig=[]
    for level in anatomy['vertebrae']:
        selection=np.isin(ereg,[k for k,v in regions.items() if v.get('level')==level])
        ids=np.unique(conn[selection]);nodes[level]=ids;trees[level]=cKDTree(xyz[ids])
    definitions=[('ALL',0,1,20.,7.8),('PLL',0,-.85,20.,10.),('LF',.5,-1.7,10.,15.),('LF',-.5,-1.7,10.,15.),('ISL',0,-2.3,10.,10.),('SSL',0,-2.8,8.,8.),('ITL',1.8,-1.1,5.,10.),('ITL',-1.8,-1.1,5.,10.)]
    for disc in anatomy['discs']:
        for name,x,y,area,young in definitions:
            anchors=[];deviation=[]
            for level,side in [(disc['lower'],'superior_plane'),(disc['upper'],'inferior_plane')]:
                v=anatomy['vertebrae'][level];xy=np.array(v['center_xy'])+np.array(v['radii_xy'])*[x,y]
                target=np.r_[xy,zplane(v[side],xy)]
                distance,k=trees[level].query(target);anchors.append(int(nodes[level][k]));deviation.append(float(distance))
            require(anchors[0]!=anchors[1],'Collapsed ligament')
            lig.append({'name':disc['name']+'_'+name+'_'+str(len(lig)), 'type':name,'nodes':anchors,'area_mm2':area,'young_mpa':young,'snap_distance_mm':deviation,'source':'heuristic_landmarks_requires_review'})
    return lig


def project_ligament_bundles(xyz,conn,ereg,regions,bundles):
    bundles=[b for b in bundles if b['type']!='CL']
    trees={};nodes={};result=[]
    for level in {level for b in bundles for level in b['levels']}:
        selection=np.isin(ereg,[k for k,v in regions.items() if v.get('level')==level])
        ids=np.unique(conn[selection]);nodes[level]=ids;trees[level]=cKDTree(xyz[ids])
    young={'ALL':7.8,'PLL':10.,'LF':15.,'ISL':10.,'SSL':8.,'ITL':10.,'CL':10.}
    for b in bundles:
        ids=[];distances=[]
        for level,p in zip(b['levels'],b['anchors_ras_mm']):
            distance,k=trees[level].query(p);ids.append(int(nodes[level][k]));distances.append(float(distance))
        require(ids[0]!=ids[1],'Collapsed projected ligament: '+b['name'])
        result.append({'name':b['name'],'type':b['type'],'nodes':ids,'area_mm2':b['area_mm2'],
                       'young_mpa':young[b['type']],'snap_distance_mm':distances,
                       'source':'CAD bundle bone-surface anchors projected to bone FE nodes; unvalidated anatomical priors'})
    return result
