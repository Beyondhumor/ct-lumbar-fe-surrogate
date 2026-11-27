"""DHI/height-only variants of one L3-L5 reference geometry.

Bones undergo RAS-z rigid translation only. Surface slopes, XY footprints,
nucleus fraction and endplate thickness remain fixed. No materials or solver
settings are selected here. Virtual-station DHI is a geometric proxy, never a
replacement for registered patient measurements. No file I/O occurs at import
or in make_variant().
"""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import numpy as np

LEVELS = ('L3', 'L4', 'L5')
DISCS = ('L3_L4', 'L4_L5')
POWERS = [(i, j) for total in range(5) for i in range(total + 1) for j in [total - i]]


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(value, name, positive=False):
    value = float(value)
    _require(np.isfinite(value) and (not positive or value > 0), name + ' must be finite' + (' and positive' if positive else ''))
    return value


def _xy(value, name):
    value = np.asarray(value, dtype=float)
    _require(value.shape == (2,) and np.isfinite(value).all(), name + ' must be finite RAS XY millimetres')
    return value


def _bounds(disc, y):
    y = np.asarray(y, dtype=float)
    center, radii = np.asarray(disc['center_xy']), np.asarray(disc['radii_xy'])
    if 'footprint_rows_y_left_right' in disc:
        rows = np.asarray(disc['footprint_rows_y_left_right'], dtype=float)
        _require(rows.ndim == 2 and rows.shape[1] == 3 and np.isfinite(rows).all()
                 and (np.diff(rows[:, 0]) > 0).all(), 'Invalid actual row-wise footprint')
        return np.interp(y, rows[:, 0], rows[:, 1]), np.interp(y, rows[:, 0], rows[:, 2])
    half = radii[0] * np.sqrt(np.maximum(0., 1. - ((y - center[1]) / radii[1]) ** 2))
    return center[0] - half, center[0] + half


def _field_from_plane(plane, disc):
    plane = np.asarray(plane, dtype=float)
    _require(plane.shape == (3,) and np.isfinite(plane).all(), 'Missing or invalid fitted surface/plane')
    center, radii = np.asarray(disc['center_xy']), np.asarray(disc['radii_xy'])
    coefficient = np.zeros(len(POWERS))
    coefficient[0] = float(center @ plane[:2] + plane[2])
    coefficient[POWERS.index((1, 0))] = plane[0] * radii[0]
    coefficient[POWERS.index((0, 1))] = plane[1] * radii[1]
    return {'basis': 'polynomial', 'center_xy': center.tolist(), 'radii_xy': radii.tolist(),
            'coefficients': coefficient.tolist(), 'source': 'equivalent production-compatible normalized plane polynomial'}


@lru_cache(maxsize=16)
def _rbf(uv, z, smoothing):
    from scipy.interpolate import RBFInterpolator
    return RBFInterpolator(np.asarray(uv), np.asarray(z), kernel='thin_plate_spline', smoothing=smoothing)


def evaluate_surface(field, xy):
    """Same normalized TPS/polynomial field definition as production components."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    center, radii = _xy(field['center_xy'], 'surface center'), _xy(field['radii_xy'], 'surface radii')
    _require((radii > 0).all(), 'Surface radii must be positive')
    uv = (xy - center) / radii
    if field.get('basis') == 'thin_plate_spline':
        fit = _rbf(tuple(map(tuple, field['uv_knots'])), tuple(field['z_knots']), float(field['smoothing']))
        result = fit(uv)
    else:
        coefficient = np.asarray(field['coefficients'], dtype=float)
        _require(coefficient.shape == (len(POWERS),), 'Polynomial surface must use the production 15-term basis')
        result = np.column_stack([uv[:, 0] ** i * uv[:, 1] ** j for i, j in POWERS]) @ coefficient
    _require(np.isfinite(result).all(), 'Nonfinite fitted surface height')
    return np.asarray(result, dtype=float)


def _shift_field(field, dz):
    result = deepcopy(field)
    if result.get('basis') == 'thin_plate_spline':
        result['z_knots'] = (np.asarray(result['z_knots'], dtype=float) + dz).tolist()
    else:
        coefficient = np.asarray(result['coefficients'], dtype=float).copy()
        coefficient[0] += dz
        result['coefficients'] = coefficient.tolist()
    return result


def _geometry_statistics(disc):
    center, radii = np.asarray(disc['center_xy'], dtype=float), np.asarray(disc['radii_xy'], dtype=float)
    _require(center.shape == (2,) and radii.shape == (2,) and (radii > 0).all(), 'Invalid disc XY footprint')
    qy, wy = np.polynomial.legendre.leggauss(64)
    qx, wx = np.polynomial.legendre.leggauss(32)
    y = center[1] + radii[1] * qy
    left, right = _bounds(disc, y)
    _require((right > left).all(), 'Footprint has a collapsed quadrature row')
    x = (left + right)[:, None] / 2 + (right - left)[:, None] / 2 * qx[None, :]
    xy = np.c_[x.ravel(), np.repeat(y, len(qx))]
    weight = (wy[:, None] * wx[None, :] * (right - left)[:, None] / 2 * radii[1]).ravel()
    gap = evaluate_surface(disc['top_surface'], xy) - evaluate_surface(disc['bottom_surface'], xy)
    area = float(weight.sum())
    mean = float(gap @ weight / area)
    # Dense deterministic domain sample, including both actual boundaries.
    y = center[1] + radii[1] * np.linspace(-1., 1., 65)
    left, right = _bounds(disc, y)
    x = left[:, None] + (right - left)[:, None] * np.linspace(0., 1., 49)
    xy = np.c_[x.ravel(), np.repeat(y, 49)]
    sampled_gap = evaluate_surface(disc['top_surface'], xy) - evaluate_surface(disc['bottom_surface'], xy)
    return {'area_mm2_quadrature': area, 'mean_height_mm': mean,
            'mean_method': '64x32 Gauss-Legendre area-weighted quadrature of actual row-wise/ellipse footprint',
            'gap_min_mm_sampled': float(sampled_gap.min()), 'gap_max_mm_sampled': float(sampled_gap.max()),
            'domain_height_sample_count': len(xy),
            'minimum_scope': 'deterministic 65x49 full-footprint/boundary sample; final generated softmesh nodes still require their own height/Jacobian checks'}


def make_virtual_stations(anatomy, denominators, *, fraction=.75, provenance=None):
    """Explicit virtual central-sagittal points; this does not register clinical measurements."""
    fraction = _number(fraction, 'virtual station AP fraction', positive=True)
    _require(fraction < 1., 'Virtual stations must lie inside the AP extent')
    result = {}
    for disc in anatomy['discs']:
        name = disc['name']
        if name not in denominators:
            continue
        center, radii = np.asarray(disc['center_xy']), np.asarray(disc['radii_xy'])
        result[name] = {'kind': 'predefined_virtual_stations',
            'a_xy_ras_mm': [float(center[0]), float(center[1] + fraction * radii[1])],
            'c_xy_ras_mm': [float(center[0]), float(center[1] - fraction * radii[1])],
            'denominator_n_plus_o_mm': _number(denominators[name], name + ' n+o', positive=True),
            'provenance': deepcopy(provenance),
            'meaning': 'DHI几何代理，不等于患者注册实测DHI'}
    return result


def _station_data(disc, station, measurement):
    if station is None:
        return None
    kind = station.get('kind')
    _require(kind in ('predefined_virtual_stations', 'registered_measurement_stations'), 'Station kind must state virtual or externally registered measurement stations')
    points = np.vstack([_xy(station['a_xy_ras_mm'], 'a station'), _xy(station['c_xy_ras_mm'], 'c station')])
    center, radii = np.asarray(disc['center_xy']), np.asarray(disc['radii_xy'])
    left, right = _bounds(disc, points[:, 1])
    _require((abs(points[:, 1] - center[1]) <= radii[1] + 1e-7).all()
             and (points[:, 0] >= left - 1e-7).all() and (points[:, 0] <= right + 1e-7).all(), 'DHI station lies outside actual endplate footprint')
    candidates = []
    for item in (station, measurement):
        if 'denominator_n_plus_o_mm' in item:
            candidates.append(_number(item['denominator_n_plus_o_mm'], 'n+o', positive=True))
        if 'n_mm' in item or 'o_mm' in item:
            _require('n_mm' in item and 'o_mm' in item, 'Both n_mm and o_mm are required')
            candidates.append(_number(item['n_mm'], 'n', positive=True) + _number(item['o_mm'], 'o', positive=True))
    _require(candidates and max(candidates) - min(candidates) < 1e-8, 'DHI requires one consistent fixed measured n+o denominator')
    heights = evaluate_surface(disc['top_surface'], points) - evaluate_surface(disc['bottom_surface'], points)
    return {'kind': kind, 'a_xy_ras_mm': points[0].tolist(), 'c_xy_ras_mm': points[1].tolist(),
            'denominator_n_plus_o_mm': candidates[0], 'a_mm': float(heights[0]), 'c_mm': float(heights[1]),
            'dhi_ratio': float(heights.sum() / candidates[0]),
            'measurement_definition': 'vertical RAS-z gap between fitted bone-facing surfaces at the two declared fixed XY stations',
            'meaning': 'DHI几何代理，不等于患者注册实测DHI' if kind == 'predefined_virtual_stations'
                       else 'DHI at caller-registered stations; registration and clinical measurement provenance remain caller supplied'}


def _move_ligaments(ligaments, shifts):
    results, audits = [], []
    for source in ligaments or []:
        item = deepcopy(source)
        levels = item['levels']
        _require(len(levels) == 2 and all(level in shifts for level in levels), 'Each ligament needs two registered host levels')
        anchor = np.asarray(item['anchors_ras_mm'], dtype=float)
        _require(anchor.shape == (2, 3) and np.isfinite(anchor).all(), 'Invalid ligament anchors')
        ends = np.asarray([shifts[level] for level in levels])
        moved = anchor.copy();moved[:, 2] += ends
        item['anchors_ras_mm'] = moved.tolist()
        old_length = float(np.linalg.norm(anchor[1] - anchor[0]))
        new_length = float(np.linalg.norm(moved[1] - moved[0]))
        if 'path_ras_mm' in item:
            path = np.asarray(item['path_ras_mm'], dtype=float)
            _require(path.ndim == 2 and path.shape[1] == 3 and len(path) >= 2 and np.isfinite(path).all(), 'Invalid ligament path')
            _require(np.linalg.norm(path[0] - anchor[0]) < 1e-6 and np.linalg.norm(path[-1] - anchor[1]) < 1e-6, 'Ligament path endpoints disagree with its registered anchors')
            distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            _require(distance[-1] > 0, 'Collapsed baseline ligament path')
            fraction = distance / distance[-1]
            path[:, 2] += (1 - fraction) * ends[0] + fraction * ends[1]
            item['path_ras_mm'] = path.tolist()
            item['length_mm'] = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        else:
            item['length_mm'] = new_length
        item['anchor_chord_length_mm'] = new_length
        invalidated = {}
        for key in ['step', 'native_part', 'preview_stl', 'profiles', 'volume_mm3', 'expected_volume_mm3']:
            if key in item:
                invalidated[key] = item.pop(key)
        if invalidated:
            item['source_geometry_artifacts_invalid_after_morph'] = invalidated
        item['geometry_rebuild_required'] = True
        results.append(item)
        audits.append({'name': item.get('name'), 'type': item.get('type'), 'levels': list(levels),
            'end_z_shifts_mm': ends.tolist(), 'baseline_anchor_chord_mm': old_length,
            'new_anchor_chord_mm': new_length,
            'path_policy': 'baseline arclength fraction linearly blends the two host-bone z translations; geometric assumption',
            'material_and_area_changed': False, 'rest_or_slack_length_recalibrated': False,
            'rest_length_note': 'Existing explicit rest/slack fields are preserved; no physiological rest length is inferred from the new geometry',
            'source_provenance': deepcopy(source.get('source', source.get('anatomical_prior')))})
    return results, audits


def make_variant(base_anatomy, bone_geometry, targets, *, measurements=None, stations=None,
                 anchor_level='L5', axis='RAS_z', endplate_policy='fixed', mean_height_mm=None,
                 ligament_geometry=None, collision_check=None, min_soft_height_mm=.5):
    """Return new anatomy, rigid z transforms, ligament metadata and rebuild plan.

    ``targets`` maps disc name to exactly one of {height_ratio: r} or
    {target_dhi: value, dhi_scale: 'ratio'|'percent'}. Absolute target_dhi requires
    declared stations and a fixed n+o. ``measurements`` are provenance only: the
    clinical baseline DHI never forces registration/calibration of base geometry.
    ``bone_geometry`` is read-only caller data; this function returns transforms,
    not mutated/reconstructed bone vertices. Optional collision_check receives
    (bone_geometry, bone_transforms, new_anatomy) and must return bool or {passed}.
    Every downstream bone/core/load region must receive its host transform.
    """
    _require(anchor_level == 'L5' and axis == 'RAS_z', 'v1 supports fixed L5 and rigid RAS-z translation only')
    _require(endplate_policy == 'fixed', 'v1 preserves reference endplate thickness; no automatic layer thinning')
    _require(set(base_anatomy['vertebrae']) == set(LEVELS), 'Reference anatomy must contain L3, L4, L5')
    _require([d['name'] for d in base_anatomy['discs']] == list(DISCS), 'Reference discs must be consecutive L3_L4 and L4_L5')
    _require(set(targets).issubset(DISCS), 'Unknown target disc')
    min_soft_height_mm = _number(min_soft_height_mm, 'minimum soft height', positive=True)
    measurements, stations, mean_height_mm = measurements or {}, stations or {}, mean_height_mm or {}
    _require(isinstance(mean_height_mm, dict), 'mean_height_mm must be a per-disc mapping')
    anatomy = deepcopy(base_anatomy)
    delta, disc_reports = {}, {}
    for disc in anatomy['discs']:
        name = disc['name']
        for side in ['bottom', 'top']:
            if side + '_surface' not in disc:
                disc[side + '_surface'] = _field_from_plane(disc[side + '_plane'], disc)
        statistics = _geometry_statistics(disc)
        station = _station_data(disc, stations.get(name), measurements.get(name, {}))
        target = deepcopy(targets.get(name, {}))
        _require(set(target).issubset({'height_ratio', 'target_dhi', 'dhi_scale', 'mean_height_mm', 'label', 'provenance'}), 'Targets are geometry only; materials/unknown settings are forbidden')
        _require(not ('height_ratio' in target and 'target_dhi' in target), 'Choose target_dhi or height_ratio, not both')
        report = {'baseline_geometry': statistics, 'baseline_station_metric': station,
                  'clinical_measurement_metadata': deepcopy(measurements.get(name)),
                  'clinical_baseline_used_as_spatial_truth': False, 'target_input': target}
        if 'target_dhi' in target:
            _require(station is not None, name + ': target_dhi requires explicit registered or virtual stations')
            scale = target.get('dhi_scale', 'ratio')
            _require(scale in ('ratio', 'percent'), 'dhi_scale must be ratio or percent')
            value = _number(target['target_dhi'], 'target DHI', positive=True)
            ratio = value / 100 if scale == 'percent' else value
            _require(0 < ratio < 1, 'DHI ratio must be between 0 and 1; specify percent explicitly for percent input')
            dz = (ratio * station['denominator_n_plus_o_mm'] - station['a_mm'] - station['c_mm']) / 2
            report.update(mode='target_dhi_at_declared_stations', target_dhi_ratio=ratio,
                          parameter_meaning=station['meaning'])
        elif 'height_ratio' in target:
            ratio = _number(target['height_ratio'], 'height ratio', positive=True)
            reference = target.get('mean_height_mm', mean_height_mm.get(name, statistics['mean_height_mm']))
            reference = _number(reference, 'reference mean height', positive=True)
            _require(abs(reference - statistics['mean_height_mm']) <= max(.01, .001 * statistics['mean_height_mm']),
                     'Caller mean_height_mm disagrees with area-weighted baseline geometry')
            dz = (ratio - 1.) * reference
            report.update(mode='area_weighted_height_ratio', target_height_ratio=ratio,
                          reference_mean_height_mm=reference, parameter_meaning='relative mean disc-height experiment; not absolute clinical DHI')
        else:
            dz = 0.
            report.update(mode='unchanged')
        thickness = _number(disc['endplate_thickness_mm'], 'endplate thickness', positive=True)
        reference_minimum = statistics['gap_min_mm_sampled']
        if station is not None:
            reference_minimum = min(reference_minimum, station['a_mm'], station['c_mm'])
        minimum = reference_minimum + dz - 2 * thickness
        _require(minimum > min_soft_height_mm,
                 name + ': sampled minimum AF/NP height ' + str(minimum) + 'mm is not > ' + str(min_soft_height_mm) + 'mm; no silent endplate thinning')
        delta[name] = float(dz)
        report.update(relative_upper_vs_lower_z_mm=float(dz),
            new_mean_height_mm=statistics['mean_height_mm'] + dz,
            achieved_area_weighted_height_ratio=(statistics['mean_height_mm'] + dz) / statistics['mean_height_mm'],
            minimum_soft_height_mm_sampled=minimum, endplate_thickness_mm_unchanged=thickness,
            sampled_height_gate_mm=min_soft_height_mm, generated_softmesh_height_and_Jacobian_recheck_required=True,
            wedge_policy='uniform relative z translation preserves upper/lower surface slopes and a-c height difference; a/c ratio is not held fixed')
        if station is not None:
            new_station = deepcopy(station)
            new_station['a_mm'] += dz;new_station['c_mm'] += dz
            new_station['dhi_ratio'] = (new_station['a_mm'] + new_station['c_mm']) / new_station['denominator_n_plus_o_mm']
            report['new_station_metric'] = new_station
            report['wedge_a_minus_c_mm_unchanged'] = station['a_mm'] - station['c_mm']
        disc_reports[name] = report
    shifts = {'L5': 0., 'L4': delta['L4_L5'], 'L3': delta['L4_L5'] + delta['L3_L4']}
    transforms = {}
    for level in LEVELS:
        dz = shifts[level]
        matrix = np.eye(4);matrix[2, 3] = dz
        transforms[level] = {'translation_ras_mm': [0., 0., dz], 'matrix4_ras_mm': matrix.tolist(),
                             'rotation_radians': [0., 0., 0.], 'intrinsic_bone_geometry_and_n_plus_o_unchanged': True}
        vertebra = anatomy['vertebrae'][level]
        for key in ['inferior_plane', 'superior_plane']:
            if key in vertebra:
                plane = np.asarray(vertebra[key], dtype=float).copy();plane[2] += dz
                vertebra[key] = plane.tolist()
        if 'centroid' in vertebra:
            centroid = np.asarray(vertebra['centroid'], dtype=float).copy();centroid[2] += dz
            vertebra['centroid'] = centroid.tolist()
    facet_plan = []
    for disc in anatomy['discs']:
        lower, upper = disc['lower'], disc['upper']
        low_shift, high_shift = shifts[lower], shifts[upper]
        disc['bottom_surface'] = _shift_field(disc['bottom_surface'], low_shift)
        disc['top_surface'] = _shift_field(disc['top_surface'], high_shift)
        for key, shift in [('bottom_plane', low_shift), ('top_plane', high_shift)]:
            if key in disc:
                plane = np.asarray(disc[key], dtype=float).copy();plane[2] += shift
                disc[key] = plane.tolist()
        base = disc_reports[disc['name']]['baseline_geometry']
        disc['gap_min_mm'] = base['gap_min_mm_sampled'] + delta[disc['name']]
        disc['gap_max_mm'] = base['gap_max_mm_sampled'] + delta[disc['name']]
        disc['geometry_variant_gap_statistics_are_sampled'] = True
        for side in ['L', 'R']:
            relative = high_shift - low_shift
            facet_plan.append({'name': disc['name'] + '_facet_' + side + '_cartilage', 'disc': disc['name'],
                'lower_host_bone': lower, 'upper_target_bone': upper,
                'lower_host_translation_ras_mm': [0., 0., low_shift],
                'upper_target_translation_ras_mm': [0., 0., high_shift],
                'relative_upper_minus_lower_z_mm': relative,
                'pad_action': 'rebuild_pad_for_changed_relative_bone_position' if abs(relative) > 1e-12 else 'rigid_common_translation_then_revalidate',
                'old_contact_maps_may_be_reused_without_revalidation': False,
                'contact_law_assigned_by_geometry_module': False,
                'required_checks': ['recompute opposing facet gap', 'check initial bone/pad interference', 'rebuild slave/master association and normals']})
    new_ligaments, ligament_report = _move_ligaments(ligament_geometry, shifts)
    collision = {'status': 'not_checked', 'passed': None, 'required_before_FE': True}
    if collision_check is not None:
        result = collision_check(bone_geometry, transforms, anatomy)
        if isinstance(result, dict):
            _require('passed' in result and isinstance(result['passed'], (bool, np.bool_)), 'Collision callback must return explicit bool passed')
            passed = bool(result['passed']);collision = deepcopy(result)
        else:
            _require(isinstance(result, (bool, np.bool_)), 'Collision callback must return bool or a report with passed')
            passed = bool(result);collision = {'passed': passed}
        _require(passed, 'Caller bone-collision check rejected this geometry variant')
        collision['status'] = 'caller_check_passed'
    report = {'scope': 'parametric geometry experiment on one reference L3-L5 anatomy, not a measured patient cohort',
        'DHI_formula': '(a+c)/(n+o)', 'internal_DHI_unit': 'ratio; percent input requires dhi_scale=percent',
        'anchor_level': anchor_level, 'translation_axis': axis, 'disc_parameters': disc_reports,
        'bone_translation_z_mm': shifts, 'bone_collision_check': collision,
        'bone_vertices_modified_in_place': False, 'materials_changed': False, 'DHI_material_E_coupling': False,
        'ligament_types_preserved': dict(Counter(l.get('type', 'unspecified') for l in new_ligaments)),
        'ligament_transform_assumptions': ligament_report,
        'native_soft_tissue_CAD_and_old_interfaces_invalidated': True,
        'softmesh_rebuild_required': True, 'facet_pad_and_target_update_plan': facet_plan,
        'ROM_or_FE_validated': False}
    return {'anatomy': anatomy, 'bone_transforms': transforms, 'ligament_geometry': new_ligaments,
            'facet_update_plan': facet_plan, 'contacts_rebuild_required': True,
            'interface_ties': None, 'report': report}
