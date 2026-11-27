"""Convex, small-displacement 12-DOF ROM calibration experiment.

Disc stiffnesses are native condensed matrices. Ligaments are tension-only;
facet foundations retain their neutral clearance and resist compression only.
The solution is piecewise linear, not one globally linear constitutive law.
No native ANSYS processes are started by this module.

Input schema (disc_condensation/):
  K34.npy, K45.npy: (12,12), in physical q units mm/radian and N/Nmm.
  spring_rows.json: {"q_order": [...], "rows": [
      {"b": [12 coefficients mapping physical q to axial extension in mm],
       "k_base": N/mm, "kind": "ligament"|"facet",
       "family": "ALL"|"PLL"|...|"facet", "disc": "L3_L4"|"L4_L5",
       "name": str, "eid": int, "gap_mm": 0 or facet clearance}
  ]}
  q = [L3 UX UY UZ ROTX ROTY ROTZ, L4 UX UY UZ ROTX ROTY ROTZ]; L5 fixed.
"""
from pathlib import Path
import argparse
import json
import hashlib
import time
from datetime import datetime, timezone

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares


TARGET = {
    'L3_L4': {'flexion': 7.5, 'extension': 3.7,
              'left_bending': 5.7, 'right_bending': 5.7},
    'L4_L5': {'flexion': 8.9, 'extension': 5.8,
              'left_bending': 5.7, 'right_bending': 5.7},
}
DIRECTIONS = ('flexion', 'extension', 'left_bending', 'right_bending')
PARAMETER_NAMES = ('s34', 's45', 'ALL_E34_mpa', 'ALL_E45_mpa', 'facet_scale')
LOWER = np.array([.3, .3, 7.8, 7.8, .2])
UPPER = np.array([1.5, 1.5, 80., 80., 2.])
DEFAULT_INPUT = Path(__file__).resolve().parent.parent/'reference/condensed'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


class ReducedModel:
    def __init__(self, folder=DEFAULT_INPUT, rotation_scale_mm=20.):
        self.folder = Path(folder)
        self.rotation_scale_mm = float(rotation_scale_mm)
        if not self.rotation_scale_mm > 0:
            raise ValueError('Rotation coordinate scale must be positive.')
        self.K34 = np.load(self.folder / 'K34.npy')
        self.K45 = np.load(self.folder / 'K45.npy')
        self.matrix_symmetry = {}
        for name in ('K34', 'K45'):
            K = np.asarray(getattr(self, name), float)
            if K.shape != (12, 12) or not np.isfinite(K).all():
                raise ValueError(name + ' must be finite12x12 physical-coordinate matrix.')
            relative = float(np.linalg.norm(K-K.T) / max(np.linalg.norm(K), 1.))
            self.matrix_symmetry[name] = relative
            if relative > 1e-8:
                raise ValueError(name + ' is not symmetric within round-off tolerance.')
            # Condensation round-off only; no stabilizing stiffness is added.
            setattr(self, name, (K+K.T)/2)
        payload = json.loads((self.folder/'spring_rows.json').read_text(encoding='utf-8'))
        self.rows = payload['rows'] if isinstance(payload, dict) else payload
        self.q_order = payload.get('q_order') if isinstance(payload, dict) else None
        self.B = np.array([r['b'] for r in self.rows], dtype=float)
        self.k_base = np.array([r['k_base'] for r in self.rows], dtype=float)
        self.is_facet = np.array([r.get('kind', r.get('family')) == 'facet'
                                  for r in self.rows], bool)
        self.gap = np.array([r.get('gap_mm', 0.) for r in self.rows], dtype=float)
        self.is_all34 = np.array([r['disc']=='L3_L4' and
                                  (r.get('family')=='ALL' or r['name'].endswith('_ALL'))
                                  for r in self.rows], bool)
        self.is_all45 = np.array([r['disc']=='L4_L5' and
                                  (r.get('family')=='ALL' or r['name'].endswith('_ALL'))
                                  for r in self.rows], bool)
        if (self.B.shape != (len(self.rows), 12) or
                not np.isfinite(self.B).all() or
                not np.isfinite(self.k_base).all() or (self.k_base <= 0).any() or
                not np.isfinite(self.gap).all() or (self.gap < 0).any()):
            raise ValueError('Invalid axial spring coefficients, stiffness or gaps.')
        if np.any(self.gap[~self.is_facet] != 0):
            raise ValueError('This formulation requires stress-free zero-gap ligaments.')
        if not self.is_all34.any() or not self.is_all45.any():
            raise ValueError('Both levels must include baseline ALL80MPa spring rows.')
        self.A = self.B.copy()
        self.A[self.is_facet] *= -1
        # Physical q = D z: z rotations are represented as 20mm*angle.
        self.D = np.ones(12)
        self.D[[3, 4, 5, 9, 10, 11]] = 1/self.rotation_scale_mm
        self.Az = self.A*self.D[None, :]
        self.source_hashes = {p: _sha(self.folder/p)
                              for p in ['K34.npy', 'K45.npy', 'spring_rows.json']}

    def parameters(self, values):
        if isinstance(values, dict):
            if 'disc_E_scale' in values:
                x = np.array([*values['disc_E_scale'], *values['ALL_E_mpa'],
                              values['facet_scale']], dtype=float)
            else:
                x = np.array([values[n] for n in PARAMETER_NAMES], dtype=float)
        else:
            x = np.asarray(values, float)
        if x.shape != (5,) or not np.isfinite(x).all():
            raise ValueError('Expected five finite calibration parameters.')
        if np.any(x < LOWER-1e-12) or np.any(x > UPPER+1e-12):
            raise ValueError('Calibration parameters lie outside predeclared bounds.')
        return x

    def matrices(self, parameters):
        p = self.parameters(parameters)
        K = p[0]*self.K34+p[1]*self.K45
        k = self.k_base.copy()
        k[self.is_all34] *= p[2]/80.
        k[self.is_all45] *= p[3]/80.
        k[self.is_facet] *= p[4]
        Kz = self.D[:, None]*K*self.D[None, :]
        # Strong convexity comes from the native disc matrices, not from a
        # hidden numerical spring. Cholesky failure is surfaced to the caller.
        cho_factor(Kz, lower=True, check_finite=True)
        return K, Kz, k

    @staticmethod
    def load(direction, moment_nm=10.):
        f = np.zeros(12)
        index, sign = {'flexion': (3, -1), 'extension': (3, 1),
                       'left_bending': (4, -1), 'right_bending': (4, 1)}[direction]
        f[index] = float(moment_nm)*1000*sign
        return f

    def solve(self, parameters, direction, moment_nm=10., force=None,
              initial_q=None, max_iterations=120, residual_rtol=1e-10,
              residual_atol=1e-8, include_rows=True):
        """Minimize strongly convex piecewise quadratic potential.

        Energy=.5 q K q +.5 sum_lig k max(bq,0)^2
               +.5 sum_facet k max(-bq-gap,0)^2 - f.q.
        Returns a residual-checked active-set solution; no load stepping.
        """
        p = self.parameters(parameters)
        K, Kz, k = self.matrices(p)
        f = self.load(direction, moment_nm) if force is None else np.asarray(force, float)
        if f.shape != (12,) or not np.isfinite(f).all():
            raise ValueError('Load must be finite12-vector inN/Nmm.')
        fz = self.D*f
        z = np.zeros(12) if initial_q is None else np.asarray(initial_q, float)/self.D
        if z.shape != (12,):
            raise ValueError('Initial q must be a12-vector.')
        tolerance = residual_atol+residual_rtol*max(float(np.linalg.norm(fz, np.inf)), 1.)
        iterations = []
        for iteration in range(max_iterations+1):
            closure = self.Az@z-self.gap
            positive = np.maximum(closure, 0.)
            spring_force = k*positive
            gradient = Kz@z+self.Az.T@spring_force-fz
            residual = float(np.linalg.norm(gradient, np.inf))
            energy = float(.5*z@Kz@z+.5*np.dot(k, positive**2)-fz@z)
            active = closure > 0
            record = {'iteration': iteration, 'potential_nmm': energy,
                      'scaled_residual_inf_n': residual,
                      'active_ligaments': int(np.count_nonzero(active & ~self.is_facet)),
                      'active_facet_springs': int(np.count_nonzero(active & self.is_facet))}
            iterations.append(record)
            if residual <= tolerance:
                break
            if iteration == max_iterations:
                raise RuntimeError('Reduced Newton solve failed residual criterion: '+str(record))
            Aa = self.Az[active]
            H = Kz+Aa.T@(k[active, None]*Aa)
            step = cho_solve(cho_factor(H, lower=True, check_finite=False),
                             -gradient, check_finite=False)
            slope = float(gradient@step)
            if not slope < 0:
                raise RuntimeError('Non-descent Newton step without residual convergence.')
            Astep = self.Az@step
            base_linear = float((Kz@z-fz)@step)
            step_quadratic = float(step@Kz@step)
            alpha = 1.
            # Compute delta potential directly to avoid subtracting two large
            # almost equal total energies near the solution.
            for _ in range(50):
                next_positive = np.maximum(closure+alpha*Astep, 0.)
                delta = (alpha*base_linear+.5*alpha*alpha*step_quadratic+
                         .5*np.dot(k, next_positive**2-positive**2))
                if delta <= 1e-4*alpha*slope:
                    break
                alpha *= .5
            else:
                raise RuntimeError('Armijo search failed without residual convergence.')
            record['accepted_step_fraction'] = alpha
            z += alpha*step
        q = self.D*z
        closure = self.A@q-self.gap
        active = closure > 0
        spring_force = k*np.maximum(closure, 0.)
        physical_residual = K@q+self.A.T@spring_force-f
        scaled_residual = self.D*physical_residual
        # Independent fixed-active affine system reconstructs the solution.
        Aa = self.Az[active]
        H = Kz+Aa.T@(k[active, None]*Aa)
        rhs = fz+Aa.T@(k[active]*self.gap[active])
        z_affine = cho_solve(cho_factor(H, lower=True), rhs)
        affine_error = float(np.max(np.abs(z_affine-z)))
        affine_closure = self.Az@z_affine-self.gap
        complementarity = float(np.max(np.abs(spring_force-k*np.maximum(affine_closure, 0.))))
        activation_consistent = bool(np.all(affine_closure[active] >= -1e-8) and
                                     np.all(affine_closure[~active] <= 1e-8))
        passed = bool(np.max(np.abs(scaled_residual)) <= tolerance*2 and
                      affine_error <= 1e-6 and complementarity <= 1e-5 and activation_consistent)
        if not passed:
            raise RuntimeError('Activation/equilibrium reconstruction check failed: '+str({
                'residual': scaled_residual.tolist(), 'affine_error': affine_error,
                'complementarity': complementarity, 'activation_consistent': activation_consistent}))
        axis = 3 if direction in ('flexion', 'extension') else 4
        rotations = {'L3_L4': float(np.rad2deg(q[axis]-q[axis+6])),
                     'L4_L5': float(np.rad2deg(q[axis+6]))}
        result = {'direction': direction, 'moment_nm': float(moment_nm),
                  'q_physical_mm_rad': q.tolist(), 'q12': q.tolist(),
                  'active_element_ids': [int(row['eid']) for row, on in zip(self.rows, active) if on],
                  'load_n_nmm': f.tolist(),
                  'ROM_deg': {d: abs(v) for d, v in rotations.items()},
                  'signed_primary_rotation_deg': rotations,
                  'rotation_vectors_deg': {'L3_L4': np.rad2deg(q[3:6]-q[9:12]).tolist(),
                                           'L4_L5': np.rad2deg(q[9:12]).tolist()},
                  'scaled_residual_inf_n': float(np.max(np.abs(scaled_residual))),
                  'physical_residual_n_nmm': physical_residual.tolist(),
                  'residual_tolerance_scaled_n': tolerance,
                  'fixed_active_reconstruction_max_scaled_coordinate_error_mm': affine_error,
                  'spring_force_reconstruction_error_n': complementarity,
                  'activation_consistency_passed': activation_consistent,
                  'mechanical_equilibrium_checks_passed': passed,
                  'iterations': iterations,
                  'calibration_not_independent_validation': True,
                  'global_linearity_claim': False}
        if include_rows:
            result['spring_states'] = [dict(
                eid=int(row['eid']), name=row['name'], disc=row['disc'],
                family=row.get('family'), kind='facet' if self.is_facet[i] else 'ligament',
                active=bool(active[i]), axial_extension_mm=float(self.B[i]@q),
                gap_mm=float(self.gap[i]), compression_or_tensile_engagement_mm=float(closure[i]),
                k_n_per_mm=float(k[i]), resisting_force_magnitude_n=float(spring_force[i]),
                activation_consistent=bool(affine_closure[i] >= -1e-8 if active[i]
                                           else affine_closure[i] <= 1e-8))
                for i, row in enumerate(self.rows)]
        return result

    def evaluate(self, parameters, include_rows=False):
        return {d: self.solve(parameters, d, include_rows=include_rows) for d in DIRECTIONS}


def calibrate(folder=DEFAULT_INPUT, output=None, max_nfev=100, starts=3):
    model = ReducedModel(folder)
    history = []
    target_order = [(direction, disc) for direction in DIRECTIONS for disc in TARGET]
    evaluation_cache = {}
    def residual(parameters):
        key = tuple(np.asarray(parameters, float))
        if key not in evaluation_cache:
            states = model.evaluate(parameters, include_rows=False)
            r = np.array([states[d]['ROM_deg'][disc]/TARGET[disc][d]-1
                          for d, disc in target_order])
            evaluation_cache[key] = r
            history.append({'parameters': dict(zip(PARAMETER_NAMES, map(float, parameters))),
                            'relative_residuals': r.tolist(),
                            'sum_squared_relative_error': float(r@r)})
        return evaluation_cache[key]
    initial_sets = [np.array([1., 1., 20., 20., 1.]),
                    np.array([.6, .6, 30., 30., .5]),
                    np.array([.4, .4, 10., 10., .25])]
    started = time.monotonic()
    optimizations = []
    for initial in initial_sets[:max(1, min(int(starts), len(initial_sets)))]:
        opt = least_squares(residual, initial, bounds=(LOWER, UPPER),
                            x_scale=[1., 1., 40., 40., 1.],
                            ftol=1e-9, xtol=1e-9, gtol=1e-9,
                            max_nfev=int(max_nfev), diff_step=1e-4)
        optimizations.append(opt)
    best = min(optimizations, key=lambda v: float(v.fun@v.fun))
    states = model.evaluate(best.x, include_rows=True)
    comparisons = {d: {disc: {
        'computed_deg': states[d]['ROM_deg'][disc], 'target_deg': TARGET[disc][d],
        'relative_error': states[d]['ROM_deg'][disc]/TARGET[disc][d]-1,
        'within20percent_training_band': abs(states[d]['ROM_deg'][disc]/TARGET[disc][d]-1) <= .2}
        for disc in TARGET} for d in DIRECTIONS}
    result = {
        'scope': 'one-reference convex unilateral small-displacement ROM calibration',
        'constitutive_scope': 'linear disc material plus tension-only ligaments and compression-only gapped facets; piecewise linear overall',
        'no_native_ANSYS_runs_performed_by_this_module': True,
        'target_source': 'https://pubmed.ncbi.nlm.nih.gov/2603060/',
        'target_conditions': 'reported maximum10Nm pure moments; do not substitute500N+7.5Nm',
        'target_ROM_deg': TARGET,
        'target_values_were_used_for_fitting': True,
        'calibration_not_independent_validation': True,
        'clinical_validation_passed': False,
        'full_model_native_validation_passed': False,
        'global_linearity_claim': False,
        'parameter_order': list(PARAMETER_NAMES),
        'parameters': {'disc_E_scale': list(map(float, best.x[:2])),
                       'ALL_E_mpa': list(map(float, best.x[2:4])),
                       'facet_scale': float(best.x[4])},
        'optimizer_parameter_values': dict(zip(PARAMETER_NAMES, map(float, best.x))),
        'bounds': {n: [float(lo), float(hi)] for n, lo, hi in zip(PARAMETER_NAMES, LOWER, UPPER)},
        'baseline_ALL_E_mpa': 80.,
        'disc_scale_scope': 'entire supplied condensed level matrix, including endplates if present in input; must match native verification material scaling',
        'other_ligament_parameters_unchanged': True,
        'input_folder': str(model.folder), 'input_sha256': model.source_hashes,
        'matrix_relative_symmetry_error': model.matrix_symmetry,
        'rotation_coordinate_scale_mm': model.rotation_scale_mm,
        'q_order': model.q_order,
        'target_comparison': comparisons,
        'all_training_points_within20percent': all(v['within20percent_training_band']
                                                  for group in comparisons.values() for v in group.values()),
        'training_results': states,
        'optimizer_runs': [{'status': int(v.status), 'success': bool(v.success),
                            'message': str(v.message), 'nfev': int(v.nfev),
                            'parameters': v.x.tolist(), 'relative_residuals': v.fun.tolist(),
                            'sum_squared_relative_error': float(v.fun@v.fun)} for v in optimizations],
        'evaluation_history': history, 'elapsed_seconds': time.monotonic()-started,
        'recorded_utc': datetime.now(timezone.utc).isoformat(),
    }
    if output is not None:
        output = Path(output)
        _write(output/'training_calibration.json', result)
        _write(output/'calibrated_parameters.json', result['parameters'])
        _write(output/'training_active_patterns.json', {
            d: {str(r['eid']): r['active'] for r in states[d]['spring_states']}
            for d in DIRECTIONS})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).resolve().parent.parent/'results/reduced_calibration')
    parser.add_argument('--max-nfev', type=int, default=100)
    parser.add_argument('--starts', type=int, default=3)
    args = parser.parse_args()
    result = calibrate(args.input, args.output, args.max_nfev, args.starts)
    print(json.dumps({k: result[k] for k in ['parameters', 'target_comparison',
        'all_training_points_within20percent', 'elapsed_seconds']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
