"""Longitudinal ligament spring priors and deformable attachment footprints.

Stiffness is N/mm, not an elastic modulus. Paired bundles divide the declared
total stiffness. This is a controlled method trial, not individual calibration.
"""
import numpy as np
from .common import require

REFERENCE='https://pmc.ncbi.nlm.nih.gov/articles/PMC9978187/'
K={'ALL':8.74,'PLL':5.83,'LF':15.38,'ISL':10.85,'SSL':2.39,'ITL':.19}


def assign(links):
    counts={}
    for l in links:
        if l['kind']=='ligament':counts[(l['disc'],l['type'])]=counts.get((l['disc'],l['type']),0)+1
    for l in links:
        if l['kind']!='ligament':continue
        if l['type'] in K:
            # ITL is a separate left/right ligament; others use a group-total
            # spring constant distributed across their explicitly modelled bundles.
            count=1 if l['type']=='ITL' else counts[(l['disc'],l['type'])]
            l.update(stiffness_n_per_mm=K[l['type']]/count,
                     spring_stiffness_reference=REFERENCE,
                     stiffness_interpretation='per side for ITL; group total shared by paired LF and ISL',
                     spring_law='tension-only linear with explicit slack if specified')
        else:
            # Keep CL's previous bilinear law in this trial, so an unsupported
            # capsular stiffness is not invented from the six-ligament table.
            l['spring_stiffness_reference']='capsular bilinear law retained from previous declared prior'


def footprint(body,point,radius=2.):
    """Connected patch near one surface anchor, excluding the opposite bone wall."""
    import trimesh
    surface=body['skin'];_,dist,face=trimesh.proximity.closest_point(surface,np.asarray(point)[None,:]);face=int(face[0])
    normal=surface.face_normals[face]
    mask=(np.linalg.norm(surface.triangles_center-point,axis=1)<radius)&(surface.face_normals@normal>.35)
    mask[face]=True;adj=surface.face_adjacency;adj=adj[np.all(mask[adj],axis=1)]
    components=trimesh.graph.connected_components(adj,nodes=np.flatnonzero(mask),min_len=1)
    ids=next(c for c in components if face in c)
    require(len(ids)>=3,'Spring attachment patch has too few faces')
    return surface.faces[ids]+body['node_offset'],float(surface.area_faces[ids].sum())
