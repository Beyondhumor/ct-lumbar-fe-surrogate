"""Small conformal research disc mesh from fitted production surface fields.

This is a new, explicit geometric simplification, not a mesh of the native STEP:
the nucleus is homothetic to the sampled outer footprint (the historical CAD
nucleus can be elliptical).  Materials are identifiers only, with no DHI/E link.
All returned coordinates are NIfTI RAS mm.  The source dictionary is read only.
"""
from collections import Counter
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _signed_area(ring):
    return float(np.sum(ring[:, 0]*np.roll(ring[:, 1], -1)
                        - ring[:, 1]*np.roll(ring[:, 0], -1))/2)


def _perimeter_sample(closed, count):
    ring = np.asarray(closed, dtype=float)
    require(ring.ndim == 2 and ring.shape[1] == 2 and len(ring) >= 4,
            'Disc footprint must be a finite closed XY polygon')
    require(np.isfinite(ring).all(), 'Nonfinite disc footprint')
    require(np.linalg.norm(ring[0]-ring[-1]) < 1e-8, 'Disc footprint is not closed')
    ring = ring[:-1]
    # Remove exact/redundant edges only. This never repairs a folded polygon.
    keep = np.linalg.norm(ring-np.roll(ring, 1, axis=0), axis=1) > 1e-10
    ring = ring[keep]
    area = _signed_area(ring)
    require(abs(area) > 1e-6, 'Disc footprint has zero signed area')
    original_orientation = 'CCW' if area > 0 else 'CW'
    if area < 0:
        ring = ring[::-1].copy()  # One global planar index convention.
    edge = np.roll(ring, -1, axis=0)-ring
    length = np.linalg.norm(edge, axis=1)
    require((length > 1e-10).all(), 'Disc footprint has a zero-length edge')
    cumulative = np.r_[0., np.cumsum(length)]
    s = np.arange(count, dtype=float)*cumulative[-1]/count
    ids = np.minimum(np.searchsorted(cumulative, s, side='right')-1, len(ring)-1)
    sampled = ring[ids]+edge[ids]*((s-cumulative[ids])/length[ids])[:, None]
    return sampled, {'source_polygon_points': len(ring),
                     'source_orientation': original_orientation,
                     'mesh_orientation': 'CCW',
                     'source_polygon_area_mm2': abs(area),
                     'source_perimeter_mm': float(cumulative[-1]),
                     'sampled_polygon_area_mm2': _signed_area(sampled)}


def _field(disc, key, xy):
    from spinefe.components import evaluate
    require(key in disc, 'Disc requires fitted '+key)
    z = np.asarray(evaluate(disc[key], xy), dtype=float).reshape(-1)
    require(z.shape == (len(xy),) and np.isfinite(z).all(),
            'Nonfinite or invalid fitted disc surface '+key)
    return z


def _validate(points, cells, materials, theta, np_rings, af_rings, soft_layers):
    """Reject reference folds; audit actual shared topology and outer skin."""
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    v = points[cells]
    edges = np.stack([v[:, 1]-v[:, 0], v[:, 2]-v[:, 0], v[:, 3]-v[:, 0]], axis=-1)
    det = np.linalg.det(edges)
    # Do not interchange vertices of a negative element: that would mask a fold.
    require(np.isfinite(det).all() and float(det.min()) > 1e-10,
            'Folded or degenerate reference tetrahedron; no element was flipped')
    scaled = det/np.prod(np.linalg.norm(edges, axis=1), axis=1)
    require(np.isfinite(scaled).all() and float(scaled.min()) > 1e-6,
            'Reference tetrahedron scaled basis Jacobian <= 1e-6')
    volume = det/6
    oriented = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
    faces = cells[:, oriented].reshape(-1, 3)
    owners = np.repeat(np.arange(len(cells)), 4)
    sorted_faces = np.sort(faces, axis=1)
    _, first, inverse, counts = np.unique(sorted_faces, axis=0, return_index=True,
                                          return_inverse=True, return_counts=True)
    require(counts.max() <= 2, 'Nonmanifold tetrahedron face incidence > 2')
    ordering = np.argsort(inverse, kind='stable')
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    shared = starts[counts == 2]
    pair = owners[ordering[np.c_[shared, shared+1]]]
    require((pair[:, 0] != pair[:, 1]).all(), 'A tetrahedron owns a face twice')
    graph = coo_matrix((np.ones(2*len(pair)),
                        (np.r_[pair[:, 0], pair[:, 1]], np.r_[pair[:, 1], pair[:, 0]])),
                       shape=(len(cells), len(cells))).tocsr()
    ncomponents = int(connected_components(graph, directed=False, return_labels=False))
    require(ncomponents == 1, 'Disc tetrahedron volume has disconnected components')
    boundary = faces[first[counts == 1]]
    skin = trimesh.Trimesh(vertices=points.copy(), faces=boundary, process=False)
    skin.remove_unreferenced_vertices()
    require(skin.is_watertight and skin.is_winding_consistent and skin.is_volume
            and skin.body_count == 1 and skin.euler_number == 2,
            'Disc external skin must be one closed consistently oriented positive sphere topology')
    mismatch = abs(float(skin.volume)-float(volume.sum()))/float(volume.sum())
    require(mismatch < 1e-10, 'Boundary volume and tetrahedron volume disagree')
    interfaces = Counter()
    for a, b in materials[pair]:
        if a != b:
            interfaces[tuple(sorted((int(a), int(b))))] += 1
    expected = {(3, 4): 2*theta*soft_layers,
                (4, 5): 2*theta*(1+2*(np_rings-1)),
                (3, 5): 2*theta*2*af_rings}
    require(dict(interfaces) == expected,
            'Material interfaces have missing or unexpected shared faces: '+str(dict(interfaces)))
    # Counts alone are insufficient: each paired face also needs opposite winding.
    paired_faces = faces[ordering[np.c_[shared, shared+1]]]
    normal = np.cross(points[paired_faces[:, :, 1]]-points[paired_faces[:, :, 0]],
                      points[paired_faces[:, :, 2]]-points[paired_faces[:, :, 0]])
    require(np.all(np.einsum('ij,ij->i', normal[:, 0], normal[:, 1]) < 0),
            'Shared tetrahedron faces have inconsistent winding')
    return {'nodes': len(points), 'tetrahedra': len(cells),
            'minimum_tet_volume_mm3': float(volume.min()),
            'minimum_positive_determinant_mm3': float(det.min()),
            'minimum_scaled_basis_jacobian': float(scaled.min()),
            'volume_mm3': float(volume.sum()),
            'material_volume_mm3': {str(m): float(volume[materials == m].sum())
                                    for m in np.unique(materials)},
            'material_tetrahedra': {str(m): int((materials == m).sum())
                                    for m in np.unique(materials)},
            'material_interface_shared_faces': {'%d_%d' % k: int(n) for k, n in interfaces.items()},
            'expected_material_interface_shared_faces': {'%d_%d' % k: n for k, n in expected.items()},
            'exterior_triangles': len(boundary), 'tet_face_connected_components': ncomponents,
            'closed_external_skin': bool(skin.is_watertight),
            'winding_consistent': bool(skin.is_winding_consistent),
            'external_skin_euler_number': int(skin.euler_number),
            'skin_tet_relative_volume_difference': mismatch,
            'all_reference_jacobians_positive': True, 'negative_tetrahedra_flipped': 0,
            'shared_interface_nodes': True, 'all_material_interface_face_counts_passed': True}


def build_disc(disc, *, theta=48, np_rings=3, af_rings=3, soft_layers=4,
               ep_layers=1, endplate_thickness_mm=.5, outline_samples=65,
               min_soft_height_mm=.5):
    """Return points/cells/materials/bottom_nodes/top_nodes/report as a dict.

    NP/AF use conforming homothetic rings. Fixed 3-tet central prisms and
    6-tet annular hexes have matching face diagonals at every seam.  Negative
    reference Jacobians cause an error rather than vertex reordering.
    """
    from spinefe.disc_footprint import outline
    for name, value, minimum in [('theta', theta, 8), ('np_rings', np_rings, 1),
                                  ('af_rings', af_rings, 1), ('soft_layers', soft_layers, 1),
                                  ('ep_layers', ep_layers, 1), ('outline_samples', outline_samples, 9)]:
        require(isinstance(value, (int, np.integer)) and value >= minimum,
                name+' must be an integer >= '+str(minimum))
    thickness = float(endplate_thickness_mm)
    require(np.isfinite(thickness) and thickness > 0, 'Endplate thickness must be positive mm')
    require(np.isfinite(min_soft_height_mm) and min_soft_height_mm >= 0,
            'Invalid minimum soft height')
    nr = float(disc.get('nucleus_radius_fraction', np.sqrt(.4)))
    require(np.isfinite(nr) and 0 < nr < 1, 'Nucleus radius fraction must lie strictly inside (0,1)')
    center = np.asarray(disc['center_xy'], dtype=float)
    require(center.shape == (2,) and np.isfinite(center).all(), 'Invalid disc center_xy')
    outer, footprint = _perimeter_sample(outline(disc, 1., outline_samples), theta)
    reference_tri_area = np.cross(outer-center, np.roll(outer, -1, axis=0)-center)/2
    require(np.all(reference_tri_area > 1e-8),
            'Footprint is not star-shaped about disc center; radial mesh would fold')
    rho = np.r_[nr*np.arange(1, np_rings+1)/np_rings,
                nr+(1-nr)*np.arange(1, af_rings+1)/af_rings]
    xy = np.vstack([center[None, :],
                    (center+(outer-center)[None, :, :]*rho[:, None, None]).reshape(-1, 2)])
    bottom = _field(disc, 'bottom_surface', xy)
    top = _field(disc, 'top_surface', xy)
    soft = top-bottom-2*thickness
    require(float(soft.min()) > min_soft_height_mm,
            'Collapsed disc: sampled soft height %.6g mm <= %.6g mm' % (soft.min(), min_soft_height_mm))
    layers = [bottom+thickness*k/ep_layers for k in range(ep_layers+1)]
    layers += [bottom+thickness+soft*k/soft_layers for k in range(1, soft_layers+1)]
    layers += [top-thickness+thickness*k/ep_layers for k in range(1, ep_layers+1)]
    points = np.vstack([np.c_[xy, z] for z in layers])
    n = len(xy)
    cells, materials = [], []
    prism = np.array([[0, 1, 2, 5], [0, 1, 5, 4], [0, 4, 5, 3]])
    hexa = np.array([[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6],
                     [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]])
    for k in range(len(layers)-1):
        ep = k < ep_layers or k >= ep_layers+soft_layers
        for i in range(theta):
            j = (i+1) % theta
            base = np.array([0, 1+i, 1+j, n, n+1+i, n+1+j])+k*n
            cells.extend(base[prism])
            materials.extend([5 if ep else 4]*3)
            for band in range(len(rho)-1):
                a, b = 1+band*theta, 1+(band+1)*theta
                base = np.array([a+i, b+i, b+j, a+j,
                                 n+a+i, n+b+i, n+b+j, n+a+j])+k*n
                cells.extend(base[hexa])
                materials.extend([5 if ep else (4 if band < np_rings-1 else 3)]*6)
    cells = np.asarray(cells, dtype=np.int64)
    materials = np.asarray(materials, dtype=np.int32)
    report = _validate(points, cells, materials, theta, np_rings, af_rings, soft_layers)
    report.update({'disc': disc.get('name', 'unnamed'), 'coordinate_system': 'NIfTI RAS mm',
                   'method': 'fixed 3-tet central prisms and 6-tet annular hexes; shared homothetic rings',
                   'parameters': {'theta': theta, 'np_rings': np_rings, 'af_rings': af_rings,
                                  'soft_layers': soft_layers, 'ep_layers_per_side': ep_layers,
                                  'endplate_thickness_mm': thickness, 'outline_samples': outline_samples,
                                  'nucleus_radius_fraction': nr},
                   'rho': rho.tolist(), 'footprint': footprint,
                   'minimum_mesh_node_total_height_mm': float((top-bottom).min()),
                   'maximum_mesh_node_total_height_mm': float((top-bottom).max()),
                   'minimum_mesh_node_soft_height_mm': float(soft.min()),
                   'minimum_soft_height_gate_mm': float(min_soft_height_mm),
                   'source_endplate_thickness_mm': disc.get('endplate_thickness_mm'),
                   'nucleus_geometry': 'homothetic sampled production outer footprint; not historical elliptical CAD nucleus',
                   'source_dictionary_modified': False, 'native_STEP_conforming_mesh': False,
                   'height_validation_scope': 'mesh nodes and positive tetrahedron reference Jacobians; not exact continuous field bound',
                   'material_laws_assigned': False, 'ROM_validated': False})
    return {'points': points, 'cells': cells, 'materials': materials,
            'bottom_nodes': np.arange(n, dtype=np.int64),
            'top_nodes': np.arange((len(layers)-1)*n, len(layers)*n, dtype=np.int64),
            'report': report}


build = build_disc
