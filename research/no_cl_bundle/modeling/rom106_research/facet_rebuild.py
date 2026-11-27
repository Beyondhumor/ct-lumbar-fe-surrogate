"""Read-only posterior-bone audit and rebuilt equivalent facet pads.

For virtual rigid-z disc-height experiments only. No native CAD or source mesh
is changed. Bone intersection checks sample the unchanged closed bone skins;
they do not constitute an exact solid Boolean or whole-spine collision proof.
"""
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import numpy as np


class FacetRebuildError(ValueError):
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def _shift(transform):
    if isinstance(transform, dict):
        require('translation_ras_mm' in transform, 'Missing declared rigid bone translation')
        result = np.asarray(transform['translation_ras_mm'], float)
        if 'matrix4_ras_mm' in transform:
            matrix = np.asarray(transform['matrix4_ras_mm'], float)
            require(matrix.shape == (4, 4) and np.allclose(matrix[:3, :3], np.eye(3), atol=1e-12)
                    and np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-12)
                    and np.allclose(matrix[:3, 3], result, atol=1e-12),
                    'Bone transform must agree with its rigid translation')
    else:
        array = np.asarray(transform, float)
        if array.shape == (4, 4):
            require(np.allclose(array[:3, :3], np.eye(3), atol=1e-12)
                    and np.allclose(array[3], [0, 0, 0, 1], atol=1e-12),
                    'Only rigid translation is supported')
            result = array[:3, 3]
        else:
            result = array
    require(result.shape == (3,) and np.isfinite(result).all()
            and np.allclose(result[:2], 0., atol=1e-12), 'Only finite RAS-z translations are supported')
    return result.copy()


def _compact(points, faces):
    ids, inverse = np.unique(faces, return_inverse=True)
    return points[ids].copy(), inverse.reshape(-1, 3)


def _source_facets(source, old_model):
    """Recover original facet-bone patches, not the already inserted pads."""
    source = Path(source)
    qpath, cpath = source/'mesh_base/quality.json', source/'mesh_base/contacts.npz'
    quality = json.loads(qpath.read_text(encoding='utf-8'))
    stored_hashes = quality.get('bone_source_sha256')
    require(isinstance(stored_hashes, dict) and all(stored_hashes.get(k) for k in ('L3', 'L4', 'L5'))
            and stored_hashes == old_model['report'].get('bone_source_sha256'),
            'mesh_base and current bone source hashes differ')
    # The input remains the untransformed production model. Pose changes must
    # be declared through transforms, never hidden by pre-moving its arrays.
    with np.load(source/'mesh/mesh.npz') as original:
        original_points = original['points']
        original_origin = original['ras_origin_mm']
    contacts = []
    face_keys = {}
    for level in ('L3', 'L4', 'L5'):
        body, base = old_model['bodies'][level], quality['body_layout'][level]
        require(body['kind'] == base['kind'] == 'bone'
                and body['node_offset'] == base['node_offset']
                and len(body['points']) == base['nodes'], 'Bone layout changed since original facets: '+level)
        offset = body['node_offset']
        reference = original_points[offset:offset+base['nodes']]+original_origin
        require(np.asarray(body['points']).shape == reference.shape
                and np.allclose(body['points'], reference, atol=1e-10, rtol=0),
                'Input old_model bone points differ from untransformed source mesh: '+level)
        face_keys[level] = {tuple(face) for face in np.sort(body['skin'].faces, axis=1)}
    with np.load(cpath) as data:
        for i, contact in enumerate(quality['contacts']):
            if contact['kind'] != 'facet':
                continue
            row = deepcopy(contact)
            for side in ('master', 'slave'):
                level = row[side+'_body']
                faces = np.asarray(data[side+'_'+str(i)], dtype=np.int64)
                local = faces-old_model['bodies'][level]['node_offset']
                require(local.ndim == 2 and local.shape[1] == 3
                        and len(local) > 3 and local.min() >= 0
                        and local.max() < len(old_model['bodies'][level]['points']),
                        'Invalid original facet face indices: '+row['name'])
                require(all(tuple(face) in face_keys[level] for face in np.sort(local, axis=1)),
                        'Original facet no longer belongs to the actual current bone skin: '+row['name'])
                row[side+'_faces'] = faces.copy()
            contacts.append(row)
    require(len(contacts) == 4 and len({c['name'] for c in contacts}) == 4,
            'Expected four unique original L3-L5 facet pairs')
    return contacts, {'original_facets_quality_sha256': _sha(qpath),
                      'original_facets_connectivity_sha256': _sha(cpath),
                      'original_patch_indices_bound_to_current_bone_skin': True,
                      'old_model_bone_points_verified_against_untransformed_source_mesh': True}


def _moved_bones(old_model, transforms):
    import trimesh
    require(isinstance(transforms, dict) and set(transforms).issubset({'L3', 'L4', 'L5'}),
            'Transforms must explicitly map only L3/L4/L5; unknown bone keys are forbidden')
    shifts = {level: _shift(transforms.get(level, [0., 0., 0.])) for level in ('L3', 'L4', 'L5')}
    model = {'bodies': {}, 'anatomy': old_model['anatomy']}
    for level, shift in shifts.items():
        body = old_model['bodies'][level]
        xyz = np.asarray(body['points'], float)+shift
        skin = trimesh.Trimesh(vertices=xyz, faces=body['skin'].faces.copy(), process=False)
        # Keep original volume-node indices for the stored facet patches. Only
        # the independent surface-only validation copy drops unused tet nodes.
        checked = skin.copy(); checked.remove_unreferenced_vertices()
        require(checked.is_volume and checked.body_count == 1 and checked.is_winding_consistent,
                'Bone must remain one closed oriented positive surface: '+level)
        model['bodies'][level] = {**body, 'points': xyz, 'skin': skin}
    return model, shifts


def _direction_collision(surface, other, posterior_y, tolerance):
    """All posterior triangle vertices, centroids, edge mids in overlap box."""
    from spinefe.cad_sampling import distance_inside
    import trimesh
    other = other.copy(); other.remove_unreferenced_vertices()
    triangles = surface.triangles
    box = other.bounds
    mask = ((triangles[:, :, 1].min(1) < posterior_y)
            & np.all(triangles.max(1) >= box[0]-.5, axis=1)
            & np.all(triangles.min(1) <= box[1]+.5, axis=1))
    selected = triangles[mask]
    require(len(selected) > 0, 'Posterior collision ROI contains no triangles')
    samples = np.concatenate([selected, selected.mean(1)[:, None, :],
                              (selected+np.roll(selected, -1, axis=1))/2], axis=1).reshape(-1, 3)
    samples, inverse = np.unique(samples, axis=0, return_inverse=True)
    distance, inside = distance_inside(other, samples)
    raw_ids = np.flatnonzero(inside & (distance > 0.))
    ids = np.flatnonzero(inside & (distance > tolerance))
    # A confirmed interior point is an actual witness of overlap. If VTK finds
    # candidates but independent parity cannot confirm them, stop as uncertain.
    witness = raw_ids[np.argsort(distance[raw_ids])[::-1][:64]]
    confirmed = other.contains(samples[witness]) if len(witness) else np.empty(0, bool)
    true_ids = witness[confirmed]
    if len(raw_ids) and not len(true_ids):
        raise ValueError('VTK posterior overlap candidates disagree with independent Trimesh; manual review required')
    area = trimesh.triangles.area(selected)
    sample_inside = inside[inverse].reshape(len(selected), 7)
    beyond = (inside & (distance > tolerance))[inverse].reshape(len(selected), 7)
    whole_posterior = surface.area_faces[surface.triangles[:, :, 1].min(1) < posterior_y].sum()
    flagged = sample_inside.any(1)
    centroid_area = float(area[sample_inside[:, 3]].sum())
    support_area = float(area[flagged].sum())
    total_area = float(area.sum())
    result = {'posterior_y_limit_ras_mm': float(posterior_y),
              'source_triangles': int(mask.sum()), 'sample_count': len(samples),
              'sample_pattern': 'all ROI triangle vertices, centroids, and three edge midpoints; exact duplicate points removed',
              'VTK_inside_beyond_tolerance_count': len(ids),
              'VTK_inside_raw_count': len(raw_ids),
              'VTK_maximum_raw_intrusion_mm': float(distance[raw_ids].max()) if len(raw_ids) else 0.,
              'independent_deep_candidate_samples': len(witness),
              'independent_confirmed_inside_samples': len(true_ids),
              'maximum_confirmed_intrusion_mm': float(distance[true_ids].max()) if len(true_ids) else 0.,
              'minimum_sample_surface_distance_mm': float(distance.min()),
              'distance_tolerance_mm': float(tolerance),
              'passed': not np.any(distance[true_ids] > tolerance),
              'ROI_surface_area_mm2': total_area,
              'entire_posterior_surface_area_mm2': float(whole_posterior),
              'triangles_with_any_inside_sample': int(flagged.sum()),
              'triangles_with_sample_beyond_tolerance': int(beyond.any(1).sum()),
              'any_inside_sample_triangle_support_area_mm2': support_area,
              'any_inside_sample_triangle_support_fraction_of_ROI': support_area/total_area,
              'centroid_inside_area_quadrature_mm2': centroid_area,
              'centroid_inside_area_fraction_of_ROI': centroid_area/total_area,
              'centroid_inside_area_fraction_of_posterior_surface': centroid_area/float(whole_posterior),
              'area_estimate_scope': 'sampled triangle support and one-centroid-per-triangle quadrature; not exact triangle/solid clipped intersection area'}
    if len(true_ids):
        deepest = true_ids[np.argmax(distance[true_ids])]
        result['deepest_confirmed_witness_ras_mm'] = samples[deepest].tolist()
    return result


def audit_posterior_collision(old_model, transforms, *, tolerance_mm=0.):
    """No writes. A sampled pass is not an exact absence-of-intersection proof."""
    require(np.isfinite(tolerance_mm) and tolerance_mm >= 0., 'Invalid collision numerical tolerance')
    model, shifts = _moved_bones(old_model, transforms)
    results = []
    for upper, lower in [('L3', 'L4'), ('L4', 'L5')]:
        v = old_model['anatomy']['vertebrae']
        posterior_y = max(float(v[level]['center_xy'][1]-.55*v[level]['radii_xy'][1])
                          for level in (upper, lower))
        for first, second in [(upper, lower), (lower, upper)]:
            row = _direction_collision(model['bodies'][first]['skin'], model['bodies'][second]['skin'],
                                       posterior_y, tolerance_mm)
            row.update(source_bone=first, target_bone=second)
            results.append(row)
    return {'passed': all(r['passed'] for r in results),
            'method': 'bidirectional posterior closed-bone sampled inside/distance; positive witnesses independently confirmed by Trimesh',
            'scope': 'posterior adjacent bones only, selected where triangle bounds overlap the opposite bone AABB expanded 0.5 mm',
            'limitation': 'sample evidence, not an exact bone Boolean; small edge/face crossings between samples can be missed',
            'automatic_interference_correction': False,
            'bone_translations_ras_mm': {k: s.tolist() for k, s in shifts.items()}, 'directions': results}


def _audit_pad(result, contact, model):
    import trimesh
    from spinefe.bodyfit import signed_and_scaled_jacobian
    xyz, cells, skin, bottom, top, original, lf, uf = result
    det, scaled = signed_and_scaled_jacobian(xyz, cells)
    require(np.isfinite(det).all() and det.min() > 0. and scaled.min() > 1e-6,
            contact['name']+': rebuilt pad has invalid reference Jacobian')
    checked = skin.copy(); checked.remove_unreferenced_vertices()
    require(checked.is_volume and checked.body_count == 1 and checked.is_winding_consistent,
            contact['name']+': rebuilt pad skin is not one closed positive oriented solid')
    normal = np.asarray(original['frame_axes'])[:, 2]
    interfaces = {}
    for side, faces, bone_name, targets, sign in [
            ('lower', bottom, contact['master_body'], lf, -1),
            ('upper', top, contact['slave_body'], uf, 1)]:
        triangles = xyz[faces]
        cross = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
        orient = (cross@normal)*sign
        require(np.all(orient > 0), contact['name']+' '+side+': pad contact face orientation wrong')
        bone = model['bodies'][bone_name]
        target = trimesh.Trimesh(bone['points'], targets, process=False)
        _, distance, _ = trimesh.proximity.closest_point(target, xyz[np.unique(faces)])
        p95, maximum = float(np.percentile(distance, 95)), float(distance.max())
        require(p95 < .15 and maximum < .4, contact['name']+' '+side+': original cartilage fit gate failed')
        _, centroid_distance, nearest = trimesh.proximity.closest_point(target, triangles.mean(1))
        face_normal = cross/np.linalg.norm(cross, axis=1)[:, None]
        cosine = np.einsum('ij,ij->i', face_normal, target.face_normals[nearest])
        require(np.all(cosine < 0), contact['name']+' '+side+': pad/target nearest normals do not oppose')
        interfaces[side] = {'target_bone': bone_name, 'gap_p95_mm': p95, 'gap_max_mm': maximum,
                            'triangle_centroid_gap_max_mm': float(centroid_distance.max()),
                            'nearest_normal_cosine_max': float(cosine.max()),
                            'frame_normal_orientation_passed': True,
                            'law': 'bonded' if side == 'lower' else 'frictionless with opening/closing; assigned by caller'}
    report = {**original, 'upper_interface': 'frictionless opening/closing; assigned by caller',
              'all_reference_jacobians_positive': True,
              'minimum_reference_tet_volume_mm3': float(det.min()/6),
              'minimum_scaled_jacobian_basis': float(scaled.min()),
              'closed_positive_single_pad': True,
              'interface_checks': interfaces,
              'native_or_measured_cartilage': False}
    lx, lt = _compact(model['bodies'][contact['master_body']]['points'], lf)
    ux, ut = _compact(model['bodies'][contact['slave_body']]['points'], uf)
    return {'name': report['name'], 'disc': contact['name'][:5],
            'lower': contact['master_body'], 'upper': contact['slave_body'],
            'points': xyz, 'cells': cells, 'material': 7,
            'bottom_faces': bottom, 'top_faces': top,
            'lower_target_points': lx, 'lower_target_faces': lt,
            'upper_target_points': ux, 'upper_target_faces': ut,
            'report': report}


def rebuild_facets(source, old_model, transforms, *, size=.65, collision_tolerance_mm=0.,
                   upper_bone_faces=False):
    """Rebuild four pads from original real facet patches, with no file writes.

    Returned pad indices are local to each pad/target block. All positions have
    their host-bone RAS-z transforms applied. Collision witnesses reject before
    positive-gap footprint search can hide interference in a different region.
    """
    from spinefe.facet_cartilage import pad_geometry
    source = Path(source)
    contacts, provenance = _source_facets(source, old_model)
    model, shifts = _moved_bones(old_model, transforms)
    report = {'status': 'checking', **provenance,
              'source': str(source), 'original_source_files_modified': False,
              'geometry_mode': 'virtual reference-height experiment; not a registered patient DHI variant',
              'contact_patch_policy': 'reuse original actual facet triangle domains after exact host rigid translation; no new facet landmark inference',
              'pad_policy': 'rebuild equivalent positive joint-gap pad using unchanged production physical, fit, and Jacobian gates',
              'size_mm': float(size), 'upper_bone_faces': bool(upper_bone_faces),
              'collision_tolerance_mm_explicit': float(collision_tolerance_mm),
              'nonzero_collision_tolerance_meaning': 'explicit geometric discretization allowance; raw penetration is retained and is not corrected or claimed absent',
              'bone_translations_ras_mm': {k: s.tolist() for k, s in shifts.items()},
              'ROM_validated': False, 'pads': []}
    pads = []
    try:
        collision = audit_posterior_collision(old_model, transforms, tolerance_mm=collision_tolerance_mm)
        report['posterior_bone_collision'] = collision
        if not collision['passed']:
            raise ValueError('Actual posterior bone overlap witness; refuse pad reconstruction without correcting the declared bone pose')
        for contact in contacts:
            result = pad_geometry(model, contact, size=size, align_bone_edges=False,
                                  upper_bone_faces=upper_bone_faces, visible_sheet=True, diagnostics_path=None)
            block = _audit_pad(result, contact, model)
            block['report']['relative_upper_minus_lower_z_mm'] = float(
                shifts[contact['slave_body']][2]-shifts[contact['master_body']][2])
            report['pads'].append(block['report'])
            pads.append(block)
        report['status'] = 'passed'
        report['passed'] = True
        return {'pads': pads, 'report': report}
    except Exception as error:
        report.update(status='rejected', passed=False, failure=str(error))
        raise FacetRebuildError(str(error), report) from error


def rebuild_baseline_facets(source, old_model, *, size=.65, collision_tolerance_mm=0.):
    """Explicit original-pose, actual-upper-face candidate; strict by default.

    A caller choosing a nonzero geometric discretization tolerance must declare
    it independently of ROM. No source surface or measured gap is changed.
    """
    return rebuild_facets(source, old_model, {}, size=size,
                          collision_tolerance_mm=collision_tolerance_mm,
                          upper_bone_faces=True)


def _native_upper_face_mesh(lower, upper, upper_faces, center, radii, subdivisions):
    """Production upper_face_mesh operations with an explicit 0/1 split count.

    No retopology/decimation/smoothing is applied: every retained top triangle
    is an original bone triangle or its exact planar four-way subdivision.
    Production gap clipping and boundary/connected-patch cleanup are retained.
    """
    import trimesh
    from spinefe.components import ray_heights
    skin = trimesh.Trimesh(upper.vertices, upper_faces, process=False)
    skin.remove_unreferenced_vertices()
    source_faces = len(skin.faces)
    for _ in range(subdivisions):
        skin = skin.subdivide()
    triangles = skin.triangles
    xy = triangles[:, :, :2]
    inside = np.linalg.norm((xy.mean(1)-center)/radii, axis=1) < 1
    lo = ray_heights(lower, xy.reshape(-1, 2), 'superior', [0, 0, 0]).reshape(-1, 3)
    gap = triangles[:, :, 2]-lo
    valid = inside & np.all(np.isfinite(gap) & (gap > .2) & (gap < 3), axis=1)
    skin = trimesh.Trimesh(skin.vertices, skin.faces[valid], process=False)
    for _ in range(12):
        edges, count = np.unique(skin.edges_sorted, axis=0, return_counts=True)
        vertices, incidence = np.unique(edges[count == 1], return_counts=True)
        bad = vertices[incidence > 2]
        if not len(bad):
            break
        skin.update_faces(~np.any(np.isin(skin.faces, bad), axis=1))
    skin.remove_unreferenced_vertices()
    parts = skin.split(only_watertight=False)
    require(len(parts) > 0, 'No connected original upper bone face patch')
    skin = max(parts, key=lambda part: part.area)
    xy = skin.vertices[:, :2]
    lo = ray_heights(lower, xy, 'superior', [0, 0, 0])
    require(np.isfinite(lo).all(), 'Original upper bone patch projects beyond lower bone')
    return xy, np.sort(np.asarray(skin.faces), axis=1), {
        'native_upper_subdivisions': subdivisions, 'source_visible_upper_triangles': source_faces,
        'retained_upper_triangles': len(skin.faces), 'retained_surface_area_mm2': float(skin.area),
        'method': 'exact original upper bone triangles or exact planar 4-way subdivision; no smoothing or decimation',
        'footprint_clipping': 'template ellipse centroid inclusion + unchanged production >.2/<3mm vertex gap; same boundary cleanup/largest connected patch; full pad mids/centroids subsequently rechecked'}


def rebuild_native_facets(source, old_model, transforms=None, *, upper_subdivisions=0,
                          collision_tolerance_mm=0., footprint_templates=None):
    """Actual-bone-face pads at declared poses, with explicit 0/1 refinement.

    ``footprint_templates`` is an optional output from rebuild_facets with
    upper_bone_faces=True for the SAME source/pose; only its accepted footprint/frame metadata is
    reused. The pad is regenerated and every original geometry gate reruns.
    old_model must remain the original production model, with all bone motion
    explicitly supplied in transforms. None/empty transforms preserves the
    original baseline API. No production monkey-patch or file write occurs.
    """
    import trimesh
    from spinefe.facet_cartilage import projected_bone, _mesh_pad
    from spinefe.facet_overlay import visible_faces
    require(upper_subdivisions in (0, 1), 'Native upper refinement must be exactly 0 or 1')
    transforms = {} if transforms is None else transforms
    contacts, provenance = _source_facets(source, old_model)
    model, shifts = _moved_bones(old_model, transforms)
    if footprint_templates is None:
        footprint_templates = rebuild_facets(source, old_model, transforms, size=.65,
                                            collision_tolerance_mm=collision_tolerance_mm,
                                            upper_bone_faces=True)
    template_report = footprint_templates['report']
    require(template_report.get('passed') is True and template_report.get('upper_bone_faces') is True,
            'Footprint template must be an accepted same-pose actual-upper-face candidate')
    template_shifts = template_report['bone_translations_ras_mm']
    require(Path(template_report['source']).resolve() == Path(source).resolve()
            and template_report['original_facets_quality_sha256'] == provenance['original_facets_quality_sha256']
            and template_report['original_facets_connectivity_sha256'] == provenance['original_facets_connectivity_sha256']
            and set(template_shifts) == set(shifts)
            and all(np.allclose(template_shifts[k], shifts[k], atol=1e-12, rtol=0) for k in shifts),
            'Footprint templates do not match the original source and declared bone poses')
    templates = {pad['name']: pad['report'] for pad in footprint_templates['pads']}
    report = {'status': 'checking', 'source': str(Path(source)), **provenance,
              'original_source_files_modified': False, 'upper_bone_faces': True,
              'upper_subdivisions_explicit': upper_subdivisions,
              'collision_tolerance_mm_explicit': float(collision_tolerance_mm),
              'geometry_mode': 'actual-bone-face equivalent cartilage candidate at explicit baseline/virtual transformed poses; not measured patient cartilage or DHI',
              'bone_translations_ras_mm': {k: s.tolist() for k, s in shifts.items()},
              'raw_bone_penetration_not_removed': True,
              'nonzero_collision_tolerance_meaning': 'predeclared geometric discretization allowance; raw penetration retained, not claimed absent',
              'source_algorithm': 'unchanged production physical/fit/Jacobian/closure gates; independent explicit upper-face subdivision selector',
              'ROM_validated': False, 'pads': []}
    pads = []
    try:
        collision = audit_posterior_collision(old_model, transforms, tolerance_mm=collision_tolerance_mm)
        report['posterior_bone_collision'] = collision
        require(collision['passed'], 'Posterior bone penetration exceeds explicitly declared geometry tolerance')
        for contact in contacts:
            original = templates[contact['name']+'_cartilage']
            lower, upper = model['bodies'][contact['master_body']], model['bodies'][contact['slave_body']]
            lf = contact['master_faces']-lower['node_offset']
            uf = contact['slave_faces']-upper['node_offset']
            t = lower['points'][lf]
            cross = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
            normal = cross.sum(0); normal /= np.linalg.norm(normal)
            center = np.average(t.mean(1), weights=np.linalg.norm(cross, axis=1), axis=0)
            first = np.array([0., 0., 1.])-normal[2]*normal
            first /= np.linalg.norm(first)
            basis = np.column_stack([first, np.cross(normal, first), normal])
            require(np.allclose(center, original['frame_center_ras_mm'], atol=1e-10, rtol=0)
                    and np.allclose(basis, original['frame_axes'], atol=1e-10, rtol=0),
                    'Template local frame does not match actual bones at the declared pose')
            lb = projected_bone(lower, center, basis); ub = projected_bone(upper, center, basis)
            lf, lower_visibility = visible_faces(lb, lf, upper=False)
            uf, upper_visibility = visible_faces(ub, uf, upper=True)
            visibility = {'lower': lower_visibility, 'upper': upper_visibility}
            lb = trimesh.Trimesh(lb.vertices, lf, process=False)
            ub = trimesh.Trimesh(ub.vertices, uf, process=False)
            c, radii = np.asarray(original['footprint_center_local_mm']), np.asarray(original['footprint_radii_mm'])
            xy, tri, native = _native_upper_face_mesh(lb, ub, uf, c, radii, upper_subdivisions)
            result = _mesh_pad(contact, .65, False, True, True, lb, ub, lf, uf,
                               normal, center, basis, visibility, c, radii, footprint=(xy, tri))
            block = _audit_pad(result, contact, model)
            block['report'].update(native_upper_mesh=native,
                footprint_shape='connected union of retained original upper-bone triangles, or exact subdivisions',
                relative_upper_minus_lower_z_mm=float(shifts[contact['slave_body']][2]-shifts[contact['master_body']][2]))
            upper_gap = block['report']['interface_checks']['upper']
            require(upper_gap['gap_max_mm'] < 1e-8 and upper_gap['triangle_centroid_gap_max_mm'] < 1e-8,
                    contact['name']+': original upper-bone-face geometric coincidence failed')
            pads.append(block); report['pads'].append(block['report'])
        report.update(status='passed', passed=True)
        return {'pads': pads, 'report': report}
    except Exception as error:
        report.update(status='rejected', passed=False, failure=str(error))
        raise FacetRebuildError(str(error), report) from error


def rebuild_baseline_native_facets(source, old_model, transforms=None, **options):
    """Backward-compatible name; None/empty transforms means baseline."""
    return rebuild_native_facets(source, old_model, transforms, **options)
