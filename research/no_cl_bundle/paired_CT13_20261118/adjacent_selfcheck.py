"""Shared-feature triangle self-overlap audit, float64, fixed1e-8mm.

This complements a nonadjacent-triangle checker. It does not repair geometry,
test mechanics, or claim an exact Boolean/interval-arithmetic proof. Shared
vertices/edges are excluded only when the intersection is that legal feature.
"""
import numpy as np
from scipy import sparse

TOLERANCE_MM = 1e-8


def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _coplanar_positive_area(a, b, normals):
    """Strict 2D SAT; overlap must exceed spatial tolerance on all six axes."""
    origin = a[:, 0]
    e1 = a[:, 1] - origin
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(normals, e1)
    pa = np.stack([np.einsum('nvi,ni->nv', a-origin[:, None], e1),
                   np.einsum('nvi,ni->nv', a-origin[:, None], e2)], axis=2)
    pb = np.stack([np.einsum('nvi,ni->nv', b-origin[:, None], e1),
                   np.einsum('nvi,ni->nv', b-origin[:, None], e2)], axis=2)
    edges = np.concatenate([np.roll(pa, -1, axis=1)-pa, np.roll(pb, -1, axis=1)-pb], axis=1)
    axes = np.stack([-edges[:, :, 1], edges[:, :, 0]], axis=2)
    axes /= np.linalg.norm(axes, axis=2)[:, :, None]
    qa = np.einsum('nvi,nki->nkv', pa, axes)
    qb = np.einsum('nvi,nki->nkv', pb, axes)
    overlap = np.minimum(qa.max(2), qb.max(2))-np.maximum(qa.min(2), qb.min(2))
    return np.all(overlap > TOLERANCE_MM, axis=1), pa, pb


def _coplanar_boundary_segment(pa, pb):
    """Detect a nonzero coincident edge segment (used for vertex-only pairs).

    Convex triangles with a common vertex can have extra zero-area intersection
    only along collinear boundary segments; this must not be hidden by SAT.
    """
    ap = pa[:, :, None, :]
    aq = np.roll(pa, -1, axis=1)[:, :, None, :]
    bp = pb[:, None, :, :]
    bq = np.roll(pb, -1, axis=1)[:, None, :, :]
    edge = aq-ap
    length = np.linalg.norm(edge, axis=3)
    axis = edge/length[:, :, :, None]
    coplanar = (np.abs(_cross2(edge, bp-ap))/length <= TOLERANCE_MM) &\
               (np.abs(_cross2(edge, bq-ap))/length <= TOLERANCE_MM)
    b0 = np.sum((bp-ap)*axis, axis=3)
    b1 = np.sum((bq-ap)*axis, axis=3)
    lo = np.maximum(0, np.minimum(b0, b1))
    hi = np.minimum(length, np.maximum(b0, b1))
    return np.any(coplanar & (hi-lo > TOLERANCE_MM), axis=(1, 2))


def _plane_cut_interval(triangles, plane_normal, shared, line):
    """Finite triangle/plane cut projected to a line through shared vertex."""
    delta = triangles-shared[:, None]
    distance = np.einsum('nvi,ni->nv', delta, plane_normal)
    coordinate = np.einsum('nvi,ni->nv', delta, line)
    # The shared vertex is exactly zero; initialize that legal intersection.
    low = np.zeros(len(triangles)); high = np.zeros(len(triangles))
    for i in range(3):
        on = np.abs(distance[:, i]) <= TOLERANCE_MM
        low = np.minimum(low, np.where(on, coordinate[:, i], 0))
        high = np.maximum(high, np.where(on, coordinate[:, i], 0))
        j = (i+1) % 3
        cross = ((distance[:, i] > TOLERANCE_MM) & (distance[:, j] < -TOLERANCE_MM)) |\
                ((distance[:, j] > TOLERANCE_MM) & (distance[:, i] < -TOLERANCE_MM))
        t = np.zeros(len(triangles))
        t[cross] = distance[cross, i]/(distance[cross, i]-distance[cross, j])
        position = coordinate[:, i]+t*(coordinate[:, j]-coordinate[:, i])
        low = np.minimum(low, np.where(cross, position, 0))
        high = np.maximum(high, np.where(cross, position, 0))
    return low, high


def validate_adjacent(mesh):
    """Return shared-feature self-overlap evidence; never modifies ``mesh``.

    Vertices must already have the intended mesh topology. Coincident vertices
    carrying different indices are the nonadjacent checker's responsibility.
    Thresholds have mm units; the result is a floating geometry gate.
    """
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError('Expected finite3D vertices and triangular face indices')
    if not np.isfinite(vertices).all() or len(faces) == 0 or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError('Empty/nonfinite/out-of-range mesh')
    triangles = vertices[faces]
    crosses = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    area2 = np.linalg.norm(crosses, axis=1)
    degenerate = np.flatnonzero(area2 <= TOLERANCE_MM*TOLERANCE_MM)
    normal = crosses/np.where(area2 > 0, area2, 1)[:, None]
    repeated = np.flatnonzero((faces[:, 0] == faces[:, 1]) | (faces[:, 0] == faces[:, 2]) | (faces[:, 1] == faces[:, 2]))
    incidence = sparse.csr_matrix((np.ones(faces.size, dtype=np.int8),
                   (np.repeat(np.arange(len(faces)), 3), faces.ravel())), shape=(len(faces), len(vertices)))
    pairs = sparse.triu(incidence@incidence.T, k=1, format='coo')
    fi, fj, common_count = pairs.row, pairs.col, pairs.data
    bad = []; uncertain = []; categories = {}
    coplanar_count = 0; noncoplanar_count = 0
    for start in range(0, len(fi), 8192):
        ids = np.arange(start, min(start+8192, len(fi)))
        duplicate = ids[common_count[ids] >= 3]
        for k in duplicate:
            bad.append((int(fi[k]), int(fj[k]), 'duplicate_triangle_three_shared_vertices'))
        ids = ids[common_count[ids] < 3]
        invalid = (area2[fi[ids]] <= TOLERANCE_MM*TOLERANCE_MM) | (area2[fj[ids]] <= TOLERANCE_MM*TOLERANCE_MM)
        ids = ids[~invalid]
        if not len(ids): continue
        a, b = triangles[fi[ids]], triangles[fj[ids]]
        na, nb = normal[fi[ids]], normal[fj[ids]]
        dba = np.einsum('nvi,ni->nv', b-a[:, :1], na)
        dab = np.einsum('nvi,ni->nv', a-b[:, :1], nb)
        coplanar = (np.max(np.abs(dba), axis=1) <= TOLERANCE_MM) & (np.max(np.abs(dab), axis=1) <= TOLERANCE_MM)
        coplanar_count += int(coplanar.sum()); noncoplanar_count += int((~coplanar).sum())
        if coplanar.any():
            local = np.flatnonzero(coplanar)
            positive, pa, pb = _coplanar_positive_area(a[local], b[local], na[local])
            for q in np.flatnonzero(positive):
                k = ids[local[q]];bad.append((int(fi[k]), int(fj[k]), 'coplanar_positive_area_overlap'))
            single = (common_count[ids[local]] == 1) & ~positive
            if single.any():
                segment = _coplanar_boundary_segment(pa[single], pb[single])
                for q in np.flatnonzero(single)[segment]:
                    k = ids[local[q]];bad.append((int(fi[k]), int(fj[k]), 'coplanar_edge_segment_beyond_shared_vertex'))
        # Noncoplanar shared-edge triangles meet only on their common edge.
        single = (~coplanar) & (common_count[ids] == 1)
        if single.any():
            local = np.flatnonzero(single); aa, bb = a[local], b[local]
            fpa, fpb = faces[fi[ids[local]]], faces[fj[ids[local]]]
            shared_index = np.argmax(np.any(fpa[:, :, None] == fpb[:, None, :], axis=2), axis=1)
            shared = vertices[fpa[np.arange(len(local)), shared_index]]
            line = np.cross(na[local], nb[local]);length = np.linalg.norm(line, axis=1)
            reliable = length > 64*np.finfo(np.float64).eps
            for q in np.flatnonzero(~reliable):
                k = ids[local[q]];uncertain.append((int(fi[k]), int(fj[k]), 'near_parallel_non_coplanar_planes'))
            if reliable.any():
                line = line[reliable]/length[reliable, None]
                lo_a, hi_a = _plane_cut_interval(aa[reliable], nb[local][reliable], shared[reliable], line)
                lo_b, hi_b = _plane_cut_interval(bb[reliable], na[local][reliable], shared[reliable], line)
                lo, hi = np.maximum(lo_a, lo_b), np.minimum(hi_a, hi_b)
                beyond = (hi-lo > TOLERANCE_MM) & ((lo < -TOLERANCE_MM) | (hi > TOLERANCE_MM))
                for q in np.flatnonzero(reliable)[beyond]:
                    k = ids[local[q]];bad.append((int(fi[k]), int(fj[k]), 'noncoplanar_line_overlap_beyond_shared_vertex'))
    for _, _, reason in bad: categories[reason] = categories.get(reason, 0)+1
    witnesses = [{'face_ids':[i,j], 'reason':reason, 'shared_vertex_ids':np.intersect1d(faces[i],faces[j]).tolist(),
                  'triangles_ras_or_input_mm':triangles[[i,j]].tolist()} for i,j,reason in bad[:100]]
    return {'schema':'adjacent_triangle_shared_feature_check_v1','passed':not bad and not uncertain and not len(degenerate) and not len(repeated),
        'tolerance_mm':TOLERANCE_MM,'spatial_tolerance_changed':False,'mesh_modified':False,
        'triangle_count':len(faces),'shared_feature_pair_count':len(fi),
        'shared_one_vertex_pair_count':int((common_count==1).sum()),'shared_edge_pair_count':int((common_count==2).sum()),
        'three_shared_vertex_pair_count':int((common_count>=3).sum()),'coplanar_pair_count':coplanar_count,
        'noncoplanar_pair_count':noncoplanar_count,'illegal_overlap_pair_count':len(bad),
        'illegal_overlap_categories':categories,'all_illegal_face_pairs':[[i,j,reason] for i,j,reason in bad],
        'witnesses':witnesses,'witness_limit':100,'witnesses_truncated':len(bad)>100,
        'indeterminate_pairs':[[i,j,reason] for i,j,reason in uncertain],
        'degenerate_face_ids':degenerate.tolist(),'repeated_vertex_face_ids':repeated.tolist(),
        'method':'Sparse face/vertex incidence enumerates every topologically adjacent pair; shared-edge noncoplanar meets only on legal edge; coplanar2D SAT plus collinear boundary-segment check; shared-vertex noncoplanar finite plane-cut line-interval intersection.',
        'limits':['Float64 with fixed1e-8mm spatial tolerance, not exact Boolean or interval-arithmetic proof.',
                  'Must be combined with a nonadjacent-pair checker; no conclusion on disjoint-index faces or global orientation.',
                  'Positive overlap narrower than spatial tolerance may be classified as arithmetic boundary contact.',
                  'Watertightness, is_volume, topology and all other independent geometry gates remain required.']}


def _synthetic_tests():
    import trimesh
    base=[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]
    cases=[('shared_edge_noncoplanar_legal',[[0.,0.,1.]],[0,1,3],True),
           ('shared_edge_coplanar_opposite_legal',[[0.,-1.,0.]],[0,1,3],True),
           ('shared_edge_coplanar_folded',[[.2,.5,0.]],[0,1,3],False),
           ('shared_vertex_noncoplanar_legal',[[-1.,0.,1.],[0.,-1.,-1.]],[0,3,4],True),
           ('shared_vertex_noncoplanar_crossing',[[.5,.5,1.],[.5,.5,-1.]],[0,3,4],False),
           ('shared_vertex_coplanar_legal',[[-1.,0.,0.],[0.,-1.,0.]],[0,3,4],True),
           ('shared_vertex_coplanar_overlap',[[.8,.2,0.],[.2,.8,0.]],[0,3,4],False),
           ('shared_vertex_extra_collinear_segment',[[.5,0.,0.],[0.,-1.,0.]],[0,3,4],False),
           ('duplicate_triangle',[],[0,2,1],False)]
    rows=[]
    for name,extra,face,expected in cases:
        for translation in ([0,0,0],[1000.,-200.,4000.]):
            mesh=trimesh.Trimesh(vertices=np.asarray(base+extra)+translation,faces=[[0,1,2],face],process=False)
            oldv=mesh.vertices.copy();oldf=mesh.faces.copy();actual=validate_adjacent(mesh)
            assert actual['passed'] is expected,(name,translation,actual)
            assert np.array_equal(mesh.vertices,oldv) and np.array_equal(mesh.faces,oldf)
            rows.append({'test':name,'translation_mm':translation,'expected':expected,'passed':actual['passed'],
                         'illegal_categories':actual['illegal_overlap_categories']})
    return {'passed':True,'test_count':len(rows),'tests':rows,'only_synthetic_meshes':True,'ANSYS_started':False}


if __name__=='__main__':
    import json
    print(json.dumps(_synthetic_tests(),ensure_ascii=False,indent=2))
