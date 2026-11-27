"""Independent straight-sided T10 FE assembly using ROM model boundary conditions."""
import sys
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

EDGES = ((0,1),(1,2),(0,2),(0,3),(1,3),(2,3))
GAUSS = np.full((4, 4), .1381966011250105)
np.fill_diagonal(GAUSS, .5854101966249685)
IDENTITY = np.eye(3)


def disc(mesh, level, elastic):
    x = mesh["points"]
    t4 = mesh["cells"]
    q = mesh["quadratic_cells"]
    component = next(c for c in mesh["components"] if c["name"] == level)
    lo, hi = component["node_offset"], component["node_offset"] + component["node_count"]
    ids = np.flatnonzero(np.all((t4 >= lo) & (t4 < hi), axis=1))
    cells = t4[ids]
    nodes, inv = np.unique(q[ids], return_inverse=True)
    connectivity = inv.reshape(-1, 10)
    vertices = x[cells]
    affine = np.concatenate((np.ones((len(ids), 4, 1)), vertices), axis=-1)
    volume = np.linalg.det(affine) / 6
    assert np.min(volume) > 0.
    grad = np.linalg.inv(affine)[:, 1:, :].transpose(0, 2, 1)
    dn = np.empty((len(ids), 4, 10, 3))
    dn[:, :, :4] = (4*GAUSS[None, :, :, None]-1)*grad[:, None]
    for k,(a,b) in enumerate(EDGES,4):
        dn[:,:,k] = 4*(GAUSS[None,:,a,None]*grad[:,None,b]+GAUSS[None,:,b,None]*grad[:,None,a])
    role = np.asarray(mesh["tissue_roles"])[ids]
    e = np.array([elastic[int(tag)] for tag in role])
    nu = np.array([dict([(3,.45),(4,.499),(5,.4)])[int(tag)] for tag in role])
    mu = e/(2*(1+nu))
    lm = e*nu/((1+nu)*(1-2*nu))
    # B maps xyz displacement components to three normal and three engineering shear strains.
    b = np.zeros((len(ids),4,6,30))
    for axis in range(3):
        b[:,:,axis,axis::3] = dn[:,:,:,axis]
    for s,(a,c) in enumerate(((0,1),(1,2),(0,2)),3):
        b[:,:,s,a::3] = dn[:,:,:,c]
        b[:,:,s,c::3] = dn[:,:,:,a]
    d = np.zeros((len(ids),6,6))
    d[:,:3,:3] = lm[:,None,None]
    for axis in range(3):
        d[:,axis,axis] += 2*mu
        d[:,axis+3,axis+3] = mu
    db = np.matmul(d[:,None],b)
    stiffness = np.matmul(b.swapaxes(-1,-2),db).sum(1)*(volume[:,None,None]/4)
    dofs = (3*connectivity[:,:,None] + np.arange(3)).reshape(-1,30)
    K = sparse.coo_matrix((stiffness.ravel(), (np.repeat(dofs,30,axis=1).ravel(),
                                               np.tile(dofs,(1,30)).ravel())),
                          shape=(3*len(nodes),)*2).tocsc()
    T = np.zeros((len(nodes), 3, 12))
    restrained = np.zeros(len(nodes), dtype=bool)
    for k, name in enumerate(("L3","L4","L5")):
        body = next(body for body in mesh["rigid_bodies"] if body["name"] == name)
        mask = np.isin(nodes,body["nodes"])
        if k < 2:
            r = x[nodes[mask]] - x[body["pilot_node"]]
            T[mask,:,6*k:6*k+3] = IDENTITY
            T[mask,:,6*k+3:6*k+6] = np.cross(IDENTITY[None], r[:,None]).transpose(0,2,1)
        restrained |= mask
    fixed = np.flatnonzero(np.repeat(restrained,3))
    free = np.flatnonzero(np.repeat(~restrained,3))
    T = T.reshape(-1,12)
    # Solve all prescribed rigid motions simultaneously, reusing one factorization.
    T[free] = splu(K[free][:,free], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options={"SymmetricMode":True}).solve(-(K[free][:,fixed]@T[fixed]))
    condensed = T[fixed].T @ (K[fixed]@T)
    assert np.linalg.norm(condensed-condensed.T)/np.linalg.norm(condensed) < 1e-8
    return {"ids":ids,"nodes":nodes,"conn":connectivity,"dn":dn,"role":role,"vol":volume,
            "mu":mu,"lm":lm,"T":T.reshape(-1,3,12),
            "K":(condensed+condensed.T)*.5}


def fields(record,q12):
    u = record["T"] @ q12
    du = np.einsum("eni,egnj->egij",u[record["conn"]],record["dn"])
    strain = (du+du.swapaxes(-1,-2))*.5
    hydro = record["lm"][:,None,None,None]*np.trace(strain,axis1=-2,axis2=-1)[:,:,None,None]*IDENTITY
    stress = 2*record["mu"][:,None,None,None]*strain+hydro
    return u,strain,stress

