import numpy as np,trimesh
from .common import require
from .components import evaluate

def contact_checks(root,parts,anatomy,bones):
    contacts=[]
    for p in parts:
        if not p['kind'].startswith('endplate'):continue
        mesh=trimesh.load(root/p['preview_stl'])
        d=next(d for d in anatomy['discs'] if d['name']==p['disc'])
        lower=p['kind']=='endplate_lower'
        field=d['bottom_surface'] if lower else d['top_surface']
        level=d['lower'] if lower else d['upper']
        # Select the outward-facing contact side by face NORMAL, independent of
        # the error being measured; do not discard points with large fit errors.
        facing=mesh.face_normals[:,2]<-.35 if lower else mesh.face_normals[:,2]>.35
        ids=np.unique(mesh.faces[facing]);require(len(ids)>20,p['name']+': no contact face')
        contact=np.vstack([mesh.vertices[ids],mesh.triangles_center[facing]])
        _,distance,_=trimesh.proximity.closest_point(bones[level]['mesh'],contact)
        field_error=abs(contact[:,2]-evaluate(field,contact[:,:2]))
        require(np.percentile(distance,95)<.5,p['name']+': exported endplate/bone fit P95 exceeds .5 mm')
        contacts.append({'part':p['name'],'bone':level,'sample_count':len(contact),
                         'mean_distance_mm':distance.mean(),'p95_distance_mm':np.percentile(distance,95),'max_distance_mm':distance.max(),
                         'cad_to_fitted_surface_p95_z_error_mm':np.percentile(field_error,95),
                         'measurement':'STEP contact-face vertices and centroids selected by outward normal; nearest smoothed bone triangle distance; no samples filtered by distance'})
    return contacts


def partition_checks(parts):
    """OCC solid intersections of annulus/nucleus, independent of rendering."""
    import gmsh
    checks=[]
    for disc in sorted({p['disc'] for p in parts if p['kind']=='annulus'}):
        pair=[next(p for p in parts if p['disc']==disc and p['kind']==kind) for kind in ['annulus','nucleus']]
        gmsh.initialize()
        try:
            gmsh.option.setNumber('General.Terminal',0);gmsh.option.setString('Geometry.OCCTargetUnit','MM')
            objects=[]
            for p in pair:
                entities=gmsh.model.occ.importShapes(p['step'])
                volumes=[e for e in entities if e[0]==3]
                require(len(volumes)==1,'Partition check requires one solid per part');objects.append(volumes)
            common,_=gmsh.model.occ.intersect(objects[0],objects[1])
            overlap=sum(abs(gmsh.model.occ.getMass(*e)) for e in common if e[0]==3)
            fraction=overlap/min(p['volume_mm3'] for p in pair)
            require(fraction<.001,disc+': annulus/nucleus intersection exceeds 0.1%')
            checks.append({'disc':disc,'intersection_volume_mm3':overlap,'relative_to_smaller_part':fraction,
                           'method':'OpenCASCADE Boolean intersection of actual exported STEP solids'})
        finally:gmsh.finalize()
    return checks

