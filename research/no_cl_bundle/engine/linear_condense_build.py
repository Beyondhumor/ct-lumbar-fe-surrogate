"""Recover the disc-only 12-DOF stiffness of the existing linear FE model.

This script creates a new diagnostic folder only when explicitly run. Each of
the 12 native SOLVE calls is an independent unit-force/unit-moment basis case,
with all previous nodal loads removed and exactly one linear substep.

Physical q order: L3 [UX UY UZ ROTX ROTY ROTZ], L4 [same], L5 fixed.
Translations are mm, rotations radians; conjugate loads are N and N mm.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
import pickle
import re
import subprocess
import time

import numpy as np
import psutil


ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / 'linear_trial/reference_fixed_K'
DEST = ROOT / 'linear_trial/disc_condensation'
EXE = Path('external_data/ANSYS241.exe')
CORES=4
DOFS = ['UX', 'UY', 'UZ', 'ROTX', 'ROTY', 'ROTZ']
FORCES = ['FX', 'FY', 'FZ', 'MX', 'MY', 'MZ']


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def stop_owned(proc, directory):
    """Stop only the process tree started by this invocation on timeout."""
    try:
        parent = psutil.Process(proc.pid)
        if Path(parent.exe()).resolve() != EXE.resolve():
            raise RuntimeError('Timeout process executable no longer matches owned ANSYS')
        if Path(parent.cwd()).resolve() != directory.resolve():
            raise RuntimeError('Timeout process cwd no longer matches owned ANSYS')
        children = parent.children(recursive=True)
        for child in reversed(children):
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        parent.terminate()
        _, alive = psutil.wait_procs(children + [parent], timeout=3)
        for item in alive:
            try:
                item.kill()
            except psutil.NoSuchProcess:
                pass
    except psutil.NoSuchProcess:
        pass
    proc.wait(timeout=10)


def native_input(base, info):
    model = (base / 'model').as_posix()
    text = f"/BATCH\n/INPUT,'{model}',inp\n/PREP7\nALLSEL,ALL\n"
    text += 'ESEL,S,TYPE,,91\nEDELE,ALL\nALLSEL,ALL\nETDELE,91\n'
    # Native counts prove the condensed carrier contains no active springs,
    # contact, target, or unilateral-link elements.
    text += '*CFOPEN,active_counts,csv\n'
    for i, enam in enumerate([14, 174, 170, 180, 39]):
        text += f"ALLSEL,ALL\nESEL,S,ENAME,,{enam}\n*GET,CT,ELEM,0,COUNT\n*VWRITE,{i},CT\n(F12.0,',',F12.0)\n"
    text += '*CFCLOS\nALLSEL,ALL\nFDELE,ALL,ALL\nCDWRITE,DB,disc_only,cdb\nSAVE,disc_only,db\nFINISH\n'
    text += '/FILNAME,condense\n/SOLU\nANTYPE,STATIC,NEW\nNLGEOM,OFF\nPSTRES,OFF\nEQSLV,SPARSE\nAUTOTS,OFF\nNSUBST,1,1,1\nKBC,1\nOUTRES,ALL,ALL\n'
    text += '*CFOPEN,compliance,csv\n*CFCLOS\n'
    levels = ['L3', 'L4']
    for col in range(12):
        level = levels[col // 6]
        node = info['pilots'][level] + 1
        magnitude = 1. if col % 6 < 3 else 1000.
        text += f'! Independent basis column {col}: fresh full unit load, no ramp.\n'
        text += f'ALLSEL,ALL\nFDELE,ALL,ALL\nF,{node},{FORCES[col % 6]},{magnitude:.16g}\nTIME,{col + 1}\nSOLVE\nFINISH\n/POST1\nSET,LAST\nALLSEL,ALL\nRSYS,0\n'
        for i in range(12):
            item = 'U' if i % 6 < 3 else 'ROT'
            component = ['X', 'Y', 'Z'][i % 3]
            pilot = info['pilots'][levels[i // 6]] + 1
            text += f'*GET,Q{i},NODE,{pilot},{item},{component}\n'
        text += '*CFOPEN,compliance,csv,,APPEND\n*VWRITE,' + str(col) + ',' + ','.join(f'Q{i}' for i in range(12))
        text += "\n(F12.0,12(',',E24.16))\n*CFCLOS\nFINISH\n/SOLU\n"
    text += 'FINISH\n/EXIT,NOSAVE\n'
    assert len(re.findall(r'(?m)^SOLVE$', text)) == 12
    return text


def spring_rows(base, info):
    x = np.load(base / 'points.npy')
    source = Path(info['source'])
    with (source / 'research_model.pkl').open('rb') as handle:
        model = pickle.load(handle)
    owners = {}
    for body in model['rigid_bodies']:
        for node in [body['pilot_node'], *body['nodes']]:
            previous = owners.setdefault(int(node), body['name'])
            if previous != body['name']:
                raise ValueError(f'Ambiguous rigid body ownership at node {node}')
    pilots = {name: x[node] for name, node in info['pilots'].items()}
    rows = []
    for row in info['links'] + info['facet_springs']:
        na, nb = row['nodes']
        is_facet = row in info['facet_springs']
        hosts = row['hosts'] if is_facet else [owners[na], owners[nb]]
        direction = x[nb] - x[na]
        length = float(np.linalg.norm(direction))
        if length <= 1e-8:
            raise ValueError(f'Zero length spring {row["name"]}')
        direction /= length
        b = np.zeros(12)
        for node, host, sign in [(na, hosts[0], -1.), (nb, hosts[1], 1.)]:
            if host == 'L5':
                continue
            if host not in ['L3', 'L4']:
                raise ValueError('Unexpected host ' + host)
            offset = 0 if host == 'L3' else 6
            radius = x[node] - pilots[host]
            b[offset:offset + 3] += sign * direction
            b[offset + 3:offset + 6] += sign * np.cross(radius, direction)
        family = 'facet' if is_facet else row['name'].split('_')[2]
        rows.append({'name': row['name'], 'eid': row['element_id'],
                     'disc': '_'.join(row['name'].split('_')[:2]),
                     'kind': 'facet' if is_facet else 'ligament', 'family': family,
                     'b': b.tolist(), 'k_base': row['k_n_per_mm'],
                     'gap_mm': float(row.get('gap_mm',length)) if is_facet else 0.,
                     'reference_length_mm': length, 'nodes_zero_based': [na, nb],
                     'hosts': hosts,
                     'delta_definition': 'b dot q = axial length change; tension positive',
                     'facet_compression_activation': 'b dot q + gap_mm < 0' if is_facet else None})
    return rows, pilots


def build(base, dest, timeout):
    for process in psutil.process_iter(['name']):
        if (process.info['name'] or '').lower() == EXE.name.lower():
            raise RuntimeError(f'Another native ANSYS process is running: PID {process.pid}')
    if dest.exists():
        raise FileExistsError('Refusing to overwrite condensation folder: ' + str(dest))
    info = json.loads((base / 'manifest.json').read_text(encoding='utf-8'))
    original_sha = sha(base / 'model.inp')
    dest.mkdir(parents=True)
    (dest / 'temp').mkdir()
    text = native_input(base, info)
    (dest / 'condense.inp').write_text(text, encoding='ascii')
    execution = {'status': 'running', 'source': str(base), 'source_model_sha256': original_sha,
                 'started_utc': datetime.now(timezone.utc).isoformat(),
                 'scope': '12 independent full unit load cases, each one linear substep; no gradual load sequence',
                 'input_sha256': sha(dest / 'condense.inp'), 'timeout_seconds': timeout}
    write(dest / 'execution.json', execution)
    cmd = [str(EXE), '-b', '-np', str(CORES), '-smp', '-m', '6500', '-j', 'condense',
           '-i', 'condense.inp', '-o', 'condense.out']
    started = time.monotonic()
    print('OUTPUT=' + str(dest), flush=True)
    try:
        with (dest / 'launcher.log').open('w') as log:
            proc = subprocess.Popen(cmd, cwd=dest, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=subprocess.CREATE_NO_WINDOW,
                                    env=dict(os.environ, TEMP=str(dest / 'temp'), TMP=str(dest / 'temp')))
            execution['pid'] = proc.pid
            write(dest / 'execution.json', execution)
            while proc.poll() is None:
                elapsed = time.monotonic() - started
                if elapsed >= timeout:
                    stop_owned(proc, dest)
                    raise TimeoutError(f'Owned condensation run exceeded {timeout} seconds')
                time.sleep(min(2., max(.05, timeout - elapsed)))
        execution.update(exit_code=proc.returncode, elapsed_seconds=time.monotonic() - started,
                         finished_utc=datetime.now(timezone.utc).isoformat())
        native = (dest / 'condense.out').read_text(errors='replace')
        errors = re.findall(r'\*\*\* ERROR \*\*\*[^\n]*\n[^\n]*', native)
        execution['native_errors'] = errors
        if proc.returncode != 0 or errors:
            raise RuntimeError('Native condensation did not finish cleanly: ' + repr(errors))
        completed = re.findall(r'LOAD STEP\s+(\d+)\s+SUBSTEP\s+(\d+)\s+COMPLETED\.\s+CUM ITER\s*=\s*(\d+)', native)
        if len(completed) != 12 or any(int(row[1]) != 1 for row in completed):
            raise ValueError('Expected twelve independent completed one-substep basis solves: ' + repr(completed))
        count_data = np.loadtxt(dest / 'active_counts.csv', delimiter=',', ndmin=2)
        if count_data.shape != (5, 2) or np.any(count_data[:, 1]):
            raise ValueError('Unexpected active contact/spring/unilateral element in disc-only carrier: ' + repr(count_data))
        data = np.loadtxt(dest / 'compliance.csv', delimiter=',', ndmin=2)
        if data.shape != (12, 13) or not np.array_equal(data[:, 0], np.arange(12)):
            raise ValueError('Missing or reordered compliance basis columns')
        amplitudes = np.tile([1., 1., 1., 1000., 1000., 1000.], 2)
        C_raw = data[:, 1:].T / amplitudes[None, :]
        # Normalize rotations by a declared20mm scale before numerical inversion.
        Dinv = np.diag(np.tile([1., 1., 1., 20., 20., 20.], 2))
        Cz_raw = Dinv @ C_raw @ Dinv.T
        symmetry_error = float(np.linalg.norm(Cz_raw - Cz_raw.T) / np.linalg.norm(Cz_raw))
        if symmetry_error > 1e-7:
            raise ValueError(f'Condensed compliance reciprocity error {symmetry_error}')
        C = .5 * (C_raw + C_raw.T)
        Cz = Dinv @ C @ Dinv.T
        eigenvalues = np.linalg.eigvalsh(Cz)
        if not np.isfinite(C).all() or eigenvalues.min() <= 0:
            raise ValueError('Disc-only compliance is not positive definite')
        K0 = Dinv.T @ np.linalg.inv(Cz) @ Dinv
        K0 = .5 * (K0 + K0.T)
        rows, pilots = spring_rows(base, info)
        T = np.eye(6)
        T[:3, 3:] = -skew(pilots['L3'] - pilots['L4'])
        A = K0[:6, :6]
        K34 = np.block([[A, -A @ T], [-T.T @ A, T.T @ A @ T]])
        K45 = K0 - K34
        coupling_error = float(np.linalg.norm(K0[:6, 6:] + A @ T) / np.linalg.norm(K0))
        upper_residual = K45.copy()
        upper_residual[6:, 6:] = 0.
        level_residual_error = float(np.linalg.norm(upper_residual) / np.linalg.norm(K0))
        if max(coupling_error, level_residual_error) > 1e-6:
            raise ValueError(f'Additive level decomposition failed: {coupling_error}, {level_residual_error}')
        Ksprings = sum((r['k_base'] * np.outer(r['b'], r['b']) for r in rows), np.zeros((12, 12)))
        Kbaseline = K0 + Ksprings
        baseline_checks = {}
        for name, component, value in [('pure_extension', 3, 7500.), ('pure_left', 4, -7500.)]:
            load = np.zeros(12)
            load[component] = value
            predicted = np.linalg.solve(Kbaseline, load)
            native_pilots = np.loadtxt(base / name / 'pilots.csv', delimiter=',', ndmin=2)
            actual = np.concatenate([native_pilots[native_pilots[:, 0] == info['pilots'][level]][0, 1:7] for level in ['L3', 'L4']])
            relative = float(np.linalg.norm(predicted - actual) / np.linalg.norm(actual))
            baseline_checks[name] = {'relative_q_error': relative,
                                    'maximum_absolute_q_error': float(np.max(np.abs(predicted - actual))),
                                    'predicted_q': predicted.tolist(), 'native_q': actual.tolist(),
                                    'passed': relative <= 1e-7}
        report = {'passed': all(r['passed'] for r in baseline_checks.values()),
                  'q_order': [level + '_' + dof for level in ['L3', 'L4'] for dof in DOFS],
                  'q_units': 'translations mm; rotations radians',
                  'load_units': 'forces N; moments N mm',
                  'C_raw_reciprocity_relative_error_scaled20mm': symmetry_error,
                  'compliance_condition_number_scaled20mm': float(np.linalg.cond(Cz)),
                  'coupling_identity_relative_error': coupling_error,
                  'K45_upper_blocks_relative_residual': level_residual_error,
                  'K34_plus_K45_equals_K0_max_error': float(np.max(np.abs(K34 + K45 - K0))),
                  'baseline_additive_spring_reconstruction': baseline_checks,
                  'active_element_counts_enam14_174_170_180_39': count_data[:, 1].astype(int).tolist(),
                  'completed_native_load_steps': completed, 'spring_count': len(rows),
                  'source_model_unchanged': sha(base / 'model.inp') == original_sha,
                  'source': str(base), 'pilot_positions_mm': {k: v.tolist() for k, v in pilots.items()},
                  'T_L4_motion_to_L3_pilot': T.tolist(),
                  'model_scope': 'disc-only FE stiffness plus analytic rigid-hosted axial springs; not ROM validation'}
        for name, array in [('C_raw', C_raw), ('C', C), ('K0', K0), ('K34', K34), ('K45', K45), ('Ksprings_baseline', Ksprings), ('Kbaseline', Kbaseline), ('T_L4_to_L3', T)]:
            np.save(dest / (name + '.npy'), array)
        write(dest / 'spring_rows.json', {'q_order': report['q_order'], 'rows': rows,
                                       'gap_policy': 'geometry-specific transported facet gap from manifest or actual spring span; no reset to baseline .4mm; baseline bilateral spring bridges it stress-free only for stiffness verification'})
        write(dest / 'verification.json', report)
        if not report['passed']:
            raise ValueError('Baseline reconstruction exceeds1e-7 relative tolerance: ' + repr(baseline_checks))
        execution['status'] = 'passed'
        write(dest / 'execution.json', execution)
        print(json.dumps({k: v for k, v in report.items() if k not in ['baseline_additive_spring_reconstruction', 'T_L4_motion_to_L3_pilot']}, ensure_ascii=False, indent=2), flush=True)
        print(json.dumps(baseline_checks, ensure_ascii=False, indent=2), flush=True)
        return report
    except BaseException as exc:
        execution.update(status='failed', error=repr(exc), elapsed_seconds=time.monotonic() - started)
        write(dest / 'execution.json', execution)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--output', type=Path, default=DEST)
    parser.add_argument('--timeout', type=float, default=180.)
    args = parser.parse_args()
    build(args.base, args.output, args.timeout)
