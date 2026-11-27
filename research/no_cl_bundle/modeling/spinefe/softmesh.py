"""Conformal curved disc mesh: shared 2D partition extruded along fitted surfaces."""
import numpy as np
from .components import evaluate
from .common import require


def build(disc,size=.9,vertical=.7):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.Terminal',0);gmsh.option.setNumber('General.NumThreads',2)
        c=disc['center_xy'];r=np.array(disc['radii_xy']);nr=disc['nucleus_radius_fraction']
        if 'footprint_rows_y_left_right' in disc:
            from .disc_footprint import outline
            def planar(scale):
                ring=outline(disc,scale,65)[:-1]
                points=[gmsh.model.occ.addPoint(float(x),float(y),0.) for x,y in ring]
                lines=[gmsh.model.occ.addLine(a,b) for a,b in zip(points,points[1:]+points[:1])]
                return gmsh.model.occ.addPlaneSurface([gmsh.model.occ.addCurveLoop(lines)])
            outer=planar(1.);inner=planar(nr)
        else:
            outer=gmsh.model.occ.addDisk(*c,0.,*r);inner=gmsh.model.occ.addDisk(*c,0.,*(r*nr))
        gmsh.model.occ.fragment([(2,outer)],[(2,inner)]);gmsh.model.occ.synchronize()
        faces=gmsh.model.getEntities(2)
        from .disc_footprint import area
        nucleus=min(faces,key=lambda e:abs(gmsh.model.occ.getMass(*e)-area(disc,nr)))
        gmsh.option.setNumber('Mesh.MeshSizeMin',size*.8);gmsh.option.setNumber('Mesh.MeshSizeMax',size)
        gmsh.model.mesh.generate(2)
        tags,xyz,_=gmsh.model.mesh.getNodes();xy=np.array(xyz).reshape(-1,3)[:,:2]
        order=np.argsort(tags);sortedtags=np.array(tags)[order];tri=[];region=[]
        for e in faces:
            types,_,nodes=gmsh.model.mesh.getElements(2,e[1]);require(list(types)==[2],'Expected triangular planar mesh')
            conn=order[np.searchsorted(sortedtags,nodes[0])].reshape(-1,3)
            tri.append(conn);region.extend([4 if e==nucleus else 3]*len(conn))
        tri=np.vstack(tri);material=np.array(region);tri=np.sort(tri,axis=1)
    finally:gmsh.finalize()
    lo=evaluate(disc['bottom_surface'],xy);hi=evaluate(disc['top_surface'],xy);th=disc['endplate_thickness_mm']
    height=hi-lo-2*th;require(height.min()>.3,'Collapsed curved disc')
    steps=max(2,int(np.ceil(height.max()/vertical)))
    layers=[lo,lo+th/2]
    layers += [lo+th+t*height for t in np.linspace(0,1,steps+1)]
    layers += [hi-th/2,hi]
    points=np.vstack([np.column_stack([xy,z]) for z in layers]);n=len(xy)
    result={kind:[] for kind in ['endplate_lower','annulus','nucleus','endplate_upper']}
    for layer in range(len(layers)-1):
        a,b,c=(tri[:,k]+layer*n for k in range(3));au,bu,cu=a+n,b+n,c+n
        cells=np.stack([np.column_stack([a,b,c,cu]),np.column_stack([a,b,cu,bu]),np.column_stack([a,bu,cu,au])],axis=1)
        if layer<2:result['endplate_lower'].append(cells.reshape(-1,4))
        elif layer>=steps+2:result['endplate_upper'].append(cells.reshape(-1,4))
        else:
            result['annulus'].append(cells[material==3].reshape(-1,4));result['nucleus'].append(cells[material==4].reshape(-1,4))
    for kind in result:
        cells=np.vstack(result[kind]);v=points[cells]
        det=np.linalg.det(np.stack([v[:,1]-v[:,0],v[:,2]-v[:,0],v[:,3]-v[:,0]],axis=-1))
        negative=det<0;cells[negative,1],cells[negative,2]=cells[negative,2].copy(),cells[negative,1].copy()
        require(abs(det).min()>1e-10,'Degenerate curvilinear tetrahedron');result[kind]=cells
    return points,result
