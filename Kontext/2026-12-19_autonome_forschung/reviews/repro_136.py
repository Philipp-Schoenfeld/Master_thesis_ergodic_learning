"""Reproduce the analysis packages of review #136 in fresh folders and compare all tables.

CPU only and read-only on the run data. A step is not started while a timing-sensitive
mission or timing process is running. Usage (from the repository root):
    .venv/Scripts/python.exe <this file> run --out <new folder> --steps e16,e23,...
    .venv/Scripts/python.exe <this file> compare --out <folder>
"""
import argparse
import collections
import csv
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

K = pathlib.Path(__file__).resolve().parents[1]
ROOT = K.parents[1]
R = 'thesis_architecture/research_2026_12/'
OBS_RUNS = ['e2_3_narrow_gate', 'e2_3_diagonal_barrier', 'e2_3_u_trap', 'e2_3_dice6']
TIMING_SENSITIVE = ('run_blind_missions', 'run_blind_extensions', 'run_blind_gpmi', 'run_w6', 'time_end_to_end',
                    'run_blind_sensitivities', 'run_blind_smc_tsp', 'time_e26_steps_clean')

# name -> list of (script and arguments, reference folder relative to K, output subfolder)
STEPS = {
    'e16': [
        ([R + 'analyze_directional.py', '--family', 'F1'], 'runs/e1_6_conf/analysis/stats_directional', 'directional'),
        ([R + 'analyze_e1_truth_conf.py', '--incomplete_unit_policy', 'p1'],
         'runs/e1_6_conf/analysis/stats_truth_conf', 'truth_conf'),
        ([R + 'analyze_e1_truth.py', '--run', 'e1_6_conf'], 'runs/e1_6_conf/analysis/stats_truth', 'truth'),
        ([R + 'analyze_e1_info.py', '--run', 'e1_6_conf', '--duplicates='],
         'runs/e1_6_conf/analysis/stats_info', 'info'),
        ([R + 'analyze_e1_info_conf.py'], 'runs/e1_6_conf/analysis/stats_info_conf', 'info_conf')],
    'e26': [([R + 'analyze_e2_ext.py', 'steps', '--runs', 'e2_6_steps_val', 'e2_6_pools_val',
              '--time_run', 'e2_6_time_val'], 'e2_main/steps_val', 'steps')],
    'e23': [
        ([R + 'analyze_e2_ext.py', 'ood', '--runs', 'e2_3_stress'], 'e2_main/ood_stress', 'ood'),
        ([R + 'analyze_e2_ext.py', 'obs', '--runs'] + OBS_RUNS, 'e2_main/obstacles_val', 'obs'),
        ([R + 'analyze_e23_ood_report.py'], 'e2_main/ood_stress', 'ood_report'),
        ([R + 'analyze_e23_obs_report.py'], 'e2_main/obstacles_val', 'obs_report')],
    'w6': [([R + 'analyze_w6_v2_mechanism.py', 'all'], 'w6/v2_mechanism', 'v2_mechanism')],
    'families': [([R + 'analyze_families_and_failures.py', 'all'], 'section7a_families_failures', 'families')],
    'alt': [([R + 'analyze_alternative_explanations.py', 'all'], 'section7a_alt_explanations', 'alt')],
    'seed': [([R + 'analyze_seed_stability_and_rq2_figures.py', 'all'], 'section7a_seed_rq2_figures', 'seed')],
    'nonfourier': [([R + 'analyze_nonfourier_and_panels.py', 'all'], 'section7a_nonfourier_panels', 'nonfourier')],
    'gaps': [([R + 'analyze_plan_gaps.py', 'all'], 'plan_gaps_audit', 'gaps')],
    'e12': [([R + 'replay_archive_beliefs.py'], 'e1_2_archive_replay', 'e12')],
    'rq3': [(['-m', 'thesis_architecture.research_2026_12.rq3.audit_open_claims'], 'rq3_open_claims', 'open_claims'),
            (['-m', 'thesis_architecture.research_2026_12.rq3.audit_c21_c27'], 'rq3_c21_c27', 'c21_c27')],
    'teachers': [(['-m', 'thesis_architecture.research_2026_12.analyze_teachers_c18_c30', 'all'],
                  'teachers_c18_c30', 'teachers')],
    'e14': [([R + 'analyze_e14_e15_report.py', 'e14'], 'e1_4_factorial', 'e14'),
            ([R + 'analyze_e14_mechanism.py'], 'e1_4_factorial/mechanism', 'e14_mechanism')],
    'hull': [([R + 'analyze_reference_hull.py'], 'e2_reference_hull', 'hull')],
    'stop': [([R + 'analyze_early_stopping.py', 'all'], 'e2_early_stopping', 'stop')],
    'goodhart': [([R + 'analyze_raw_vs_refined_mechanism.py', 'all'], 'e1_raw_vs_refined_mechanism', 'goodhart')],
    'spatial': [([R + 'analyze_e1_spatial_mechanism.py'], 'e1_spatial_mechanism', 'spatial')],
    'w8diag': [([R + 'analyze_w8_diagnostics.py'], 'w8_diagnostics', 'w8diag')],
}


def timing_job_running():
    cmd = "$ErrorActionPreference = 'Stop'; (Get-CimInstance Win32_Process -Filter \"Name like 'python%'\").CommandLine"
    r = subprocess.run(['powershell.exe', '-NoProfile', '-Command', cmd], capture_output=True, text=True, check=True)
    return next((k for k in TIMING_SENSITIVE for line in r.stdout.splitlines()
                 if k in line and 'pytest' not in line), None)


def run(out, steps):
    env = {**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'PYTHONUTF8': '1'}
    out.mkdir(parents=True, exist_ok=True)
    for name in steps:
        for args, _, sub in STEPS[name]:
            if (out / f'{sub}.log').exists():  # claimed by a parallel lane or already done
                continue
            busy = timing_job_running()
            if busy:
                print(f'STOP before {sub}: {busy} is running', flush=True)
                return 3
            t = time.time()
            with open(out / f'{sub}.log', 'x', encoding='utf-8') as log:
                code = subprocess.run([sys.executable] + args + ['--out', str(out / sub)], cwd=ROOT, env=env,
                                      stdout=log, stderr=subprocess.STDOUT).returncode
            print(f'{sub}: exit {code}, {time.time() - t:.0f} s', flush=True)
            if code:
                return code
    return 0


def read(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def number(x):
    try:
        return float(x)
    except ValueError:
        return None


def compare_csv(new, ref):
    """Return (max absolute difference, number of deviating cells, note); text must match exactly."""
    (ha, a), (hb, b) = read(new), read(ref)
    if ha != hb or len(a) != len(b):
        return np.nan, -1, f'DIFF shape {len(a)}x{len(ha)} vs {len(b)}x{len(hb)}, columns {sorted(set(ha) ^ set(hb))}'
    dmax, bad = 0.0, collections.Counter()
    for ra, rb in zip(a, b):
        if len(ra) != len(ha) or len(rb) != len(hb):
            return np.nan, -1, 'DIFF ragged CSV'
        for col, x, y in zip(ha, ra, rb):
            if x == y:
                continue
            u, v = number(x), number(y)
            if u is None or v is None or not (np.isfinite(u) and np.isfinite(v)):
                bad[col] += 1
                continue
            d = abs(u - v)
            dmax = max(dmax, d)
            if d > 1e-9 and d > 1e-6 * abs(v):
                bad[col] += 1
    note = 'identical' if not bad and dmax == 0 else 'equal' if not bad else f'DIFF {dict(bad.most_common(8))}'
    return dmax, sum(bad.values()), note


def compare(out, steps):
    rows = []
    for name in steps:
        jobs = STEPS[name]
        for _, ref, sub in jobs:
            tables = sorted((out / sub).rglob('*.csv'))
            if not tables:
                rows.append((sub, '-', np.nan, -1, 'DIFF missing output'))
            for new in tables:
                old = K / ref / new.relative_to(out / sub)
                rows.append((sub, new.name) + (compare_csv(new, old) if old.exists() else (np.nan, -1, 'DIFF no reference')))
    with open(out / 'comparison.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(('step', 'table', 'max_abs_diff', 'n_deviating_cells', 'result'))
        w.writerows(rows)
    for r in rows:
        print(f'{r[0]:14s} {r[1]:42s} {r[2]:9.2e} {r[3]:6d}  {r[4]}')
    print(json.dumps(collections.Counter(r[4].split(' ')[0] for r in rows)))
    return int(any(r[3] != 0 for r in rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=('run', 'compare'))
    p.add_argument('--out', required=True, type=pathlib.Path)
    p.add_argument('--steps', default=','.join(STEPS))
    a = p.parse_args()
    sys.exit(run(a.out.resolve(), a.steps.split(',')) if a.cmd == 'run' else compare(a.out.resolve(), a.steps.split(',')))
