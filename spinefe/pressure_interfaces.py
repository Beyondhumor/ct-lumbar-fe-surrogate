"""SOLID285 material interfaces: shared translations, independent nodal HDSP.

The geometric mesh remains conformal. Solver copies are appended after all
existing nodes so geometry-based field extraction keeps its original indices.
ANSYS SOLID285 explicitly prohibits common pressure nodes across materials.
"""
import numpy as np


def split(points, cells, materials, mixed_materials=(3, 4, 5)):
    points=np.asarray(points);cells=np.asarray(cells);materials=np.asarray(materials)
    used=np.zeros(len(points),bool);mapped=cells.copy();copies=[];ties=[];maps={}
    for material in mixed_materials:
        mask=materials==material;ids=np.unique(cells[mask]);mapping=np.arange(len(points))
        common=ids[used[ids]]
        if len(common):
            new=np.arange(len(points)+len(copies),len(points)+len(copies)+len(common))
            mapping[common]=new;copies.extend(points[common]);ties.extend(zip(new,common))
        mapped[mask]=mapping[cells[mask]];maps[material]=mapping;used[ids]=True
    xyz=np.vstack([points,np.asarray(copies).reshape(-1,3)])
    return xyz,mapped,np.asarray(ties,dtype=np.int64).reshape(-1,2),maps
