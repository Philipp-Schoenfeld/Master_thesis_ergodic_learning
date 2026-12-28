"""Supplement for 08_rq1_e1_1.md section 21 (E1.6-Sun on CONF25). CPU, one thread, read-only on the run folders.

Recomputes the registered RMDT90 contrasts without analyze_e16_sun.py and adds post hoc (exploratory)
tables: comparison with gpmi1, error per path length, equal round count, rounds to recovery and the
sensitivity of the E_truth contrasts to the mission that ended before D = 60.

    .venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/e1_6_sun_supplement.py
"""
import collections
import csv
import json
import pathlib
import sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'thesis_architecture'))
from research_2026_12 import analyze_e1_info as info  # noqa: E402
from research_2026_12 import analyze_e1_truth as truth  # noqa: E402
from research_2026_12 import analyze_rq1_combined as comb  # noqa: E402
from research_2026_12 import run_blind_missions as rbm  # noqa: E402
from research_2026_12 import stats  # noqa: E402
import solver_adapters as sa  # noqa: E402

BASE = ROOT / 'Kontext/2026-12-19_autonome_forschung'
RUNS = BASE / 'runs'
RUN_IDS = ('e1_6_conf', 'e1_8_gpmi_conf', 'e1_6_sun_conf')
SHOW = ('dit630+S60', 'dit630+S20', 'lin+S60', 'dit630@0', 'igreedy', 'gpmi1')
PAIRS = [('dit630+S60', b) for b in ('dit630@0', 'lin+S60', 'dit630+A25', 'igreedy', 'gpmi1')] + [
    ('dit630+S20', 'gpmi1'), ('dit630+S20', 'dit630+S60'), ('lin+S60', 'dit630@0'), ('lin+S60', 'igreedy')]


def read(p):
    with open(p, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


val = collections.defaultdict(lambda: collections.defaultdict(dict))  # (endpoint, kernel, method) -> shape -> seed
acc = collections.defaultdict(list)
ms = []
for run in RUN_IDS:
    for m in read(RUNS / run / 'analysis/missions.csv'):
        ms.append((run, m))
        val['RMDT90', m['kernel'], m['method']][m['shape']][m['seed']] = (
            min(float(m['time90']), 60.0) if m['rec90'] == 'True' else 60.0)
    for h in read(RUNS / run / 'analysis/horizons.csv'):
        D, v = float(h['D']), float(h['hellinger'])
        if 1 <= D <= 60:
            acc[h['kernel'], h['method'], h['shape'], h['seed']].append(v)
        val[f'H{D:.0f}', h['kernel'], h['method']][h['shape']][h['seed']] = v
    for r in read(RUNS / run / 'analysis/rounds_info.csv'):
        if r['round'] == '11':
            val['H@round12', r['kernel'], r['method']][r['shape']][r['seed']] = float(r['hellinger_end'])
for (k, m, s, i), v in acc.items():
    val['H_mean', k, m][s][i] = float(np.mean(v))


def contrast(e, k, a, b):
    va, vb = val[e, k, a], val[e, k, b]
    d = np.array([np.nanmean([va[s][i] - vb[s][i] for i in sorted(va[s]) if i in vb[s]]) for s in sorted(va)])
    d = np.round(d, 12)
    ci = stats.cluster_bootstrap_ci(d, n_boot=10_000)
    p = wilcoxon(d[d != 0]).pvalue if np.any(d != 0) else 1.0
    n_pairs = sum(np.isfinite(va[s][i] - vb[s][i]) for s in va for i in va[s] if i in vb[s])
    return d, f"{ci['estimate']:+.4f} [{ci['lo']:+.4f}; {ci['hi']:+.4f}] better {np.sum(d < 0)}/{len(d)} " \
              f"pairs {n_pairs} p2={p:.3g}"


print('== registered RMDT90 contrasts against the table')
for name in ('f_sun_rmdt', 'f_sun_s20'):
    for r in read(BASE / f'e1_6_sun_conf/{name}.csv'):
        d, _ = contrast('RMDT90', r['kernel'], r['method_a'], r['method_b'])
        p = wilcoxon(d[d != 0], alternative='less').pvalue
        print(r['kernel'], r['method_a'], r['method_b'], f"|dmedian|={abs(np.median(d) - float(r['median_diff'])):.1e}",
              f"|dp|={abs(p - float(r['p_observed'])):.1e}")

print('\n== paired contrasts (p uncorrected, two-sided)')
for e in ('RMDT90', 'H_mean', 'H10', 'H20', 'H30', 'H45', 'H60', 'H@round12'):
    for k in ('rbf', 'ak'):
        for a, b in PAIRS:
            print(e, k, a, 'vs', b, contrast(e, k, a, b)[1])

print('\n== three smallest median errors per path length (shapes without any value at D are skipped)')
methods = sorted({m['method'] for _, m in ms})
for k in ('rbf', 'ak'):
    for D in (5, 10, 15, 20, 30, 45, 60):
        med = sorted((float(np.nanmedian([np.nanmean(list(v.values())) for v in val[f'H{D}', k, m].values()])), m)
                     for m in methods)
        print(k, D, [f'{m} {v:.4f}' for v, m in med[:3]])

print('\n== missions that ended before D = 60, E_truth with the full driven path')
for run, m in ms:
    if run == 'e1_6_sun_conf' and float(m['last_observed']) < 60:
        npz, _ = rbm.mission_paths(RUNS / run, m['kernel'], m['shape'], int(m['seed']), m['method'])
        cfg = json.loads((RUNS / run / 'manifest.json').read_text(encoding='utf-8'))['identity']['config']
        grid = dict(rbm.load_shape_set(cfg['shape_set'], [m['shape']], cfg['sensor']['truth_res']))[m['shape']]
        with np.load(npz) as z:
            path = z['path_xy']
        c = sa.compute_phi_k(grid)
        length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        print(m['kernel'], m['method'], m['shape'], m['seed'], 'D', m['final_cum_dist'], 'rounds', m['n_rounds'],
              m['stop_reason'], 'rec90', m['rec90'], m['time90'], 'path length', round(length, 2),
              {a: round(float(b), 3) for a, b in truth.path_errors(path, c).items()})
print('worst case: the unit with the early end counted as the largest loss')
for r in read(BASE / 'e1_6_sun_conf/f_sun_etruth.csv'):
    # W with one unit moved to the top rank on the losing side (upper bound of the one-sided p-value)
    n, w = int(r['n_nonzero']), float(r['wilcoxon_stat'])
    w2 = w + n
    # exact tail by dynamic programming over rank sums
    c = np.zeros(n * (n + 1) // 2 + 1); c[0] = 1
    for i in range(1, n + 1):
        c[i:] = c[i:] + c[:-i]
    print(r['kernel'], r['method_b'], 'W+', w, 'p', c[:int(w) + 1].sum() / 2 ** n, 'bound W+', w2,
          'p', c[:int(w2) + 1].sum() / 2 ** n)

print('\n== RMRT90 (rounds, limit 12)')
for run in RUN_IDS:
    for r in info.recovery_rows(comb.round_missions(RUNS, run), {}, 10_000):
        if r['threshold'] == 0.90 and r['method'] in SHOW:
            print(r['kernel'], r['method'], f"{r['rmrt']:.2f} [{r['rmrt_lo']:.2f}; {r['rmrt_hi']:.2f}]",
                  'recovered', r['missions_recovered'], '/', r['n_missions'])
