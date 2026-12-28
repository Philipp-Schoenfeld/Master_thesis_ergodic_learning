"""Non-author verification of S2 and #151 (RBF length scale, 08_rq1_e1_1.md section 18.6).

CPU, NumPy/SciPy only, read-only. Starts from the raw observations and paths in the mission .npz files and does
not import analyze_e1*.py or e1_s2_supplement.py. The generic GP, Hellinger and E_truth helpers come from
verify_e19_conf_nonauthor.py, with the length scale set per run. The target densities are rebuilt in NumPy from
the parameters in ergodic_dataset_775.db (opened read-only), as in common/data.load_truth.

    .venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/verify_s2_nonauthor.py
"""
import ast
import collections
import json
import math
import pathlib
import sqlite3
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verify_e19_conf_nonauthor as v  # noqa: E402

RUNS, SENS = v.RUNS, v.K / 'e1_sens'
# label -> (scoring length scale, runs with gpmi1, run with the opponents, reference survey)
ARMS = {'c0.04': (0.04, 'e1_s2_gpmi_ls004_val', 'e1_s2_ls004_val', 'e1_0_href_val_ls004'),
        'c0.16': (0.16, 'e1_s2_gpmi_ls016_val', 'e1_s2_ls016_val', 'e1_0_href_val_ls016'),
        'm0.04': (0.08, 'e1_s2_gpmi_mis004_val', 'e1_1_main_val', 'e1_0_href_val'),
        'm0.16': (0.08, 'e1_s2_gpmi_mis016_val', 'e1_1_main_val', 'e1_0_href_val'),
        'base': (0.08, 'e1_8_gpmi_val', 'e1_1_main_val', 'e1_0_href_val')}
OPPONENTS = ('igreedy', 'dit630@0', 'dit630+A25')
SEEDS = (0, 1, 2)
failures = []


def check(ok, text):
    print(('ok    ' if ok else 'FAIL  ') + text, flush=True)
    if not ok:
        failures.append(text)


def numpy_pdf():
    src = v.REPO / 'thesis_architecture/research_2026_12/analyze_teachers_c18_c30.py'
    fn = next(n for n in ast.parse(src.read_text(encoding='utf-8-sig')).body
              if isinstance(n, ast.FunctionDef) and n.name == 'pdf_on_grid_fast')
    ns = {'np': np, 'math': math}
    exec(compile(ast.Module([fn], type_ignores=[]), str(src), 'exec'), ns)
    return ns['pdf_on_grid_fast']


pdf = numpy_pdf()
db = v.REPO / 'thesis_architecture/ergodic_dataset_generator/ergodic_dataset_775.db'
con = sqlite3.connect(f'file:{db.as_posix()}?mode=ro&immutable=1', uri=True)
params = {}
for s, p in con.execute("SELECT shape_name, density_params FROM ergodic_pairs WHERE split='val' ORDER BY id"):
    params.setdefault(s, p)
con.close()
shapes = list(params)[:25]
grids = {s: np.asarray(pdf(json.loads(params[s]), 96), dtype=np.float64) for s in shapes}
grids = {s: g / g.max() for s, g in grids.items()}
truth = {s: v.norm_density(v.resample_96_to_64(g)) for s, g in grids.items()}
phi = {s: v.own_phi_k(g) for s, g in grids.items()}
prior = v.norm_density(np.zeros(4096))
refs = {h: json.loads((RUNS / h / 'h_ref.json').read_text(encoding='utf-8'))['rbf'] for h in {a[3] for a in ARMS.values()}}
check(len(shapes) == 25 and max(abs(v.hellinger(prior, truth[s]) - refs['e1_0_href_val'][s]['H0']) for s in shapes) < 1e-6,
      'own VAL grids reproduce the stored prior error H0 on 25/25 shapes')


def load(run, shape, seed, method):
    return np.load(v.mission_paths(RUNS / run, 'rbf', shape, seed, method)[0])


# --- design: pairing, identical paths, length scale of the live belief ------------------------------------------
bad_start = bad_noise = bad_same = 0
differs = collections.Counter()
for s in shapes:
    for i in SEEDS:
        z = {a: load(ARMS[a][1], s, i, 'gpmi1') for a in ARMS}
        opp = {a: load(ARMS[a][2], s, i, 'dit630@0') for a in ARMS}
        start = z['base']['start']
        eps = z['base']['obs_val'] - z['base']['obs_clean']
        for q in (*z.values(), *opp.values()):
            bad_start += not np.array_equal(q['start'], start)
            e = q['obs_val'] - q['obs_clean']
            n = min(len(e), len(eps))
            bad_noise += not np.allclose(e[:n], eps[:n], atol=1e-12)
        for ls in ('0.04', '0.16'):
            c, m = z['c' + ls], z['m' + ls]
            bad_same += not (np.array_equal(c['path_xy'], m['path_xy']) and np.array_equal(c['obs_val'], m['obs_val']))
            differs[ls] += not np.array_equal(m['path_xy'], z['base']['path_xy'])
check(bad_start == 0, 'same start in all ten missions of every shape and seed')
check(bad_noise == 0, 'same noise per observation index in all ten missions of every shape and seed')
check(bad_same == 0, 'coupled and misspecified gpmi1 drive identical paths at the same planning length scale (150 pairs)')
check(differs['0.04'] == differs['0.16'] == 75, 'misspecified planning changes the path in 75/75 missions per scale')


# --- H(D) and E_truth(60) from raw observations and paths ----------------------------------------------------------
H, E = {}, {}
max_h = max_mu = 0.0
short = 0
for a, (ls, run_g, run_o, href) in ARMS.items():
    v.RBF_LS = ls
    for run, methods in ((run_g, ('gpmi1',)), (run_o, OPPONENTS)):
        stored = {}
        for r in v.rd(RUNS / run / 'analysis/horizons.csv'):
            if r['kernel'] == 'rbf' and r['method'] in methods and float(r['D']) <= 60:
                stored[r['method'], r['shape'], int(r['seed']), int(float(r['D']))] = float(r['hellinger'])
        for method in methods:
            for s in shapes:
                for i in SEEDS:
                    if a[0] != 'c' and run == run_o and a != 'base':      # same missions as in 'base'
                        continue
                    z = load(run, s, i, method)
                    h = v.own_hell_curve(z, 'rbf', truth[s])
                    short += not np.isfinite(h).all()
                    H[a, method, s, i] = h
                    max_h = max(max_h, *(abs(h[D] - stored[method, s, i, D]) for D in range(61)))
                    n = len(z['obs_val'])                                  # final live belief against the own GP
                    if i == 0 and method == 'gpmi1':
                        K = v.k_rbf(z['obs_xy'], z['obs_xy']) + 0.05 ** 2 * np.eye(n)
                        mu = v.k_rbf(v.GRID64, z['obs_xy']) @ np.linalg.solve(K, z['obs_val'])
                        max_mu = max(max_mu, float(np.abs(mu - z['mu'][-1].ravel()).max()))
                    if method in ('gpmi1', 'dit630@0'):
                        E[a, method, s, i] = v.earc_from_path(v.truncate_path(z['path_xy'], 60.0), phi[s])
    print(f'      {a} done', flush=True)
for a in ('m0.04', 'm0.16'):
    for method in OPPONENTS:
        for s in shapes:
            for i in SEEDS:
                H[a, method, s, i] = H['base', method, s, i]
                E[a, method, s, i] = E.get(('base', method, s, i))
check(short == 0, 'every mission reaches D = 60')
check(max_h < 1e-5, f'{len(H) - 450} own H(D) curves match horizons.csv, largest difference {max_h:.1e}')
check(max_mu < 1e-2, f'live belief of gpmi1 uses the scoring length scale, largest difference in the mean {max_mu:.1e}')


def units(d):
    """Seed mean per shape, then A and greek_upper_0 (identical density) as one unit."""
    u = {s: float(np.mean([d[s, i] for i in SEEDS])) for s in shapes}
    u['A'] = 0.5 * (u['A'] + u.pop('greek_upper_0'))
    return np.round([u[s] for s in sorted(u)], 12)


def rmdt(h, s, href, thr=0.9):
    h0 = refs[href][s]['H0']
    return v.sustained(np.arange(61.0), (h0 - h) / (h0 - refs[href][s]['H_ref']), thr, 60.0)


def measure(a, method, name):
    out = {}
    for s in shapes:
        for i in SEEDS:
            h = H[a, method, s, i]
            out[s, i] = {'RMDT90': lambda: rmdt(h, s, ARMS[a][3])[0], 'fixed90': lambda: rmdt(h, s, 'e1_0_href_val')[0],
                         'rec': lambda: float(rmdt(h, s, ARMS[a][3])[1]), 'H_mean': lambda: h[1:].mean(),
                         'H60': lambda: h[60], 'logE': lambda: math.log(E[a, method, s, i])}[name]()
    return out


def paired(a, x, y, name):
    p, q = measure(a, x, name), measure(a, y, name)
    return units({k: p[k] - q[k] for k in p})


# --- the 24 registered gpmi1 contrasts --------------------------------------------------------------------------------
worst = 0.0
for prefix, mode in (('c', 'coupled'), ('m', 'misspec')):
    table = v.rd(SENS / f's2_gpmi_{mode}/s2_gpmi_{mode}_primary.csv')
    for e in ('RMDT90', 'H_mean'):
        rows = [r for r in table if r['endpoint'] == e]
        assert len(rows) == 6
        ds = [paired(prefix + r['plan_ls'], 'gpmi1', r['effect'].split('_vs_')[1], e) for r in rows]
        ps = [float(wilcoxon(d[d != 0]).pvalue) for d in ds]
        for r, d, p, h in zip(rows, ds, ps, v.holm_adj(ps)):
            med, lo, hi = v.boot_ci(d)
            tol = 1e-6 if e == 'H_mean' else 1e-9
            worst = max(worst, abs(med - float(r['median_diff'])) / tol, abs(h - float(r['p_holm'])) / 1e-6,
                        abs(lo - float(r['ci_lo'])) / tol, abs(hi - float(r['ci_hi'])) / tol)
check(worst < 1, f'24 gpmi1 contrasts with interval and Holm value reproduced (worst difference / tolerance {worst:.1e})')
for a in ('c0.04', 'c0.16', 'm0.04', 'm0.16'):
    folder = 's2_gpmi_coupled' if a[0] == 'c' else 's2_gpmi_misspec'
    row = next(r for r in v.rd(SENS / folder / f'{folder}_e_truth.csv')
               if r['plan_ls'] == a[1:] and r['effect'] == 'gpmi1_vs_dit630@0')
    m = v.boot_ci(paired(a, 'gpmi1', 'dit630@0', 'logE'))
    check(abs(math.exp(m[0]) / float(row['ratio_median']) - 1) < 1e-3,
          f'E_truth(60) gpmi1 / dit630@0 {a}: {math.exp(m[0]):.3f} [{math.exp(m[1]):.3f}; {math.exp(m[2]):.3f}]')

# --- extra views that the text needs (post hoc, uncorrected) -----------------------------------------------------------
print('\nmean RMDT90 / mean fixed-threshold RMDT90 / median H60 / recovered of 75')
for a in ('c0.04', 'base', 'c0.16', 'm0.04', 'm0.16'):
    for x in ('gpmi1', *OPPONENTS):
        if a[0] == 'm' and x != 'gpmi1':
            continue
        print(f"  {a:6s}{x:11s} {units(measure(a, x, 'RMDT90')).mean():5.1f} {units(measure(a, x, 'fixed90')).mean():5.1f} "
              f"{np.median(units(measure(a, x, 'H60'))):.3f} {sum(measure(a, x, 'rec').values()):.0f}")
print('\npost hoc contrasts: gpmi1 minus opponent')
for a in ARMS:
    for y in OPPONENTS:
        for e in ('fixed90', 'H60'):
            d = paired(a, 'gpmi1', y, e)
            med, lo, hi = v.boot_ci(d)
            print(f'  {a:6s}{y:11s}{e:8s} {med:+.4f} [{lo:+.4f}; {hi:+.4f}] better {int((d < 0).sum())}/24 '
                  f'p={wilcoxon(d[d != 0]).pvalue:.2g}')
print(f'\n{len(failures)} failed checks', *failures, sep='\n')
sys.exit(bool(failures))
