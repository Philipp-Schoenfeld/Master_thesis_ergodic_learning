"""Supplement for 08_rq1_e1_1.md section 18.5 (E1.8-CONF, #150). CPU, read-only on the run folders.

Recomputes the 12 registered contrasts from missions.csv/horizons.csv without the analysis module and
adds descriptive tables: rounds to recovery (RMRT90), smallest error per phase, shape families,
unrecovered runs.

    .venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/e1_8_conf_supplement_150.py
"""
import csv
import collections
import pathlib
import re
import sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'thesis_architecture'))
from research_2026_12 import analyze_e1_info as info  # noqa: E402
from research_2026_12 import analyze_rq1_combined as comb  # noqa: E402
from research_2026_12 import stats  # noqa: E402

RUNS = ROOT / 'Kontext/2026-12-19_autonome_forschung/runs'
REFS = ('igreedy', 'dit630@0', 'dit630+A25')


def read(p):
    with open(p, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def family(shape):
    name = shape.removeprefix('conf_')
    return 'glyph' if name.startswith('U04') else re.sub(r'(_complex)?_\d+$', '', name)


def show(d):
    ci = stats.cluster_bootstrap_ci(np.asarray(d), n_boot=10_000)
    return f"{ci['estimate']:+.4f} [{ci['lo']:+.4f}, {ci['hi']:+.4f}]"


ms = read(RUNS / 'e1_6_conf/analysis/missions.csv') + read(RUNS / 'e1_8_gpmi_conf/analysis/missions.csv')
hz = read(RUNS / 'e1_6_conf/analysis/horizons.csv') + read(RUNS / 'e1_8_gpmi_conf/analysis/horizons.csv')
methods = sorted({m['method'] for m in ms})
print('methods', methods, 'missions', collections.Counter(m['method'] for m in ms))
val = collections.defaultdict(lambda: collections.defaultdict(list))   # (endpoint, kernel, method) -> shape -> seeds
for m in ms:
    t = min(float(m['time90']), 60.0) if m['rec90'] == 'True' else 60.0
    val['RMDT90', m['kernel'], m['method']][m['shape']].append(t)
acc = collections.defaultdict(list)
for h in hz:
    if 1 <= float(h['D']) <= 60:
        acc[h['kernel'], h['method'], h['shape'], h['seed']].append(float(h['hellinger']))
    val[f"H{float(h['D']):.0f}", h['kernel'], h['method']][h['shape']].append(float(h['hellinger']))
for (k, m, s, _), v in acc.items():
    val['H_mean', k, m][s].append(np.mean(v))


def diff(e, k, a, b, keep=lambda s: True):
    va, vb = val[e, k, a], val[e, k, b]
    return np.array([np.mean(va[s]) - np.mean(vb[s]) for s in sorted(va) if keep(s)])


print('\n== registered contrasts, recomputed')
table = {(r['endpoint'], r['kernel'], r['effect']): r
         for r in read(RUNS / 'e1_8_gpmi_conf/analysis/gpmi_conf/e18_conf_primary.csv')}
for e in ('RMDT90', 'H_mean'):
    rows = []
    for k in ('rbf', 'ak'):
        for b in REFS:
            r = table[e, k, f'gpmi1_vs_{b}']
            d = np.round(diff(e, k, 'gpmi1', b), 12)
            p = wilcoxon(d[d != 0], alternative='less' if float(r['val_median']) < 0 else 'greater').pvalue
            rows.append((k, b, d, p, r))
    order, run, adj = np.argsort([x[3] for x in rows]), 0.0, {}
    for i, j in enumerate(order):
        run = max(run, min(1.0, rows[j][3] * (len(rows) - i)))
        adj[j] = run
    for j, (k, b, d, p, r) in enumerate(rows):
        print(e, k, b, f'median {np.median(d):+.4f} better on {np.sum(d < 0)}/{len(d)} p_holm {adj[j]:.3g}',
              f"| table diff: median {abs(np.median(d) - float(r['median_diff'])):.1e}, p {abs(adj[j] - float(r['p_holm'])):.1e}")

print('\n== median H per path length (8 shared methods + gpmi1), gap best - second')
for k in ('rbf', 'ak'):
    for D in (5, 10, 15, 20, 30, 45, 60):
        med = sorted((np.median([np.mean(v) for v in val[f'H{D}', k, m].values()]), m) for m in methods)
        a, b = med[0][1], med[1][1]
        print(k, D, [f'{m} {v:.4f}' for v, m in med[:3]], 'gap', show(diff(f'H{D}', k, a, b)),
              'gpmi1 rank', [m for _, m in med].index('gpmi1') + 1)

print('\n== shape families, gpmi1 minus reference (exploratory)')
fams = sorted({family(s) for s in val['RMDT90', 'ak', 'gpmi1']})
for k in ('rbf', 'ak'):
    for f in fams:
        for b in REFS[:2]:
            d = diff('RMDT90', k, 'gpmi1', b, lambda s: family(s) == f)
            print(k, f, b, f'n={len(d)} median {np.median(d):+.2f} better {np.sum(d < 0)}/{len(d)}')

print('\n== gpmi1 runs without sustained recovery')
for m in ms:
    if m['method'] == 'gpmi1' and m['rec90'] != 'True':
        print(m['kernel'], m['shape'], m['seed'], 'r(60)=', m['r_dmax'], 'first hit', m['first90'])

print('\n== RMRT90 (rounds, limit 12)')
rm = comb.round_missions(RUNS, 'e1_8_gpmi_conf')
for r in info.recovery_rows(rm, {}, 10_000):
    if r['threshold'] == 0.90:
        print({x: (round(v, 4) if isinstance(v, float) else v) for x, v in r.items() if x in (
            'kernel', 'method', 'n_units', 'missions_recovered') or x.startswith(('rmrt', 'p_recovered'))
            and 'K' not in x and 'all' not in x})
