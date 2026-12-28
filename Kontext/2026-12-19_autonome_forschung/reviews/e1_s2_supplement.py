"""Supplement for the S2 section of 08_rq1_e1_1.md (RBF length scale 0.04 / 0.08 / 0.16 on VAL).

CPU, one thread, numpy/scipy/matplotlib only (no torch, no JAX), read-only. Recomputes the registered S2
contrasts from horizons.csv without the analysis modules and adds post hoc (exploratory) endpoints that are
not at the censoring limit for length scale 0.04, plus the levels of H_ref. RMDT is in path-length units;
negative differences mean that the first method is better. p values are two-sided and uncorrected.

    .venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/e1_s2_supplement.py [figure.png]
"""
import collections
import csv
import json
import pathlib
import sys

import numpy as np
from scipy.stats import wilcoxon

BASE = pathlib.Path(__file__).resolve().parents[1]
RUNS = BASE / 'runs'
LEVELS = {'0.04': (('e1_s2_ls004_val', 'e1_s2_gpmi_ls004_val'), 'e1_0_href_val_ls004'),
          '0.08': (('e1_1_main_val', 'e1_8_gpmi_val'), 'e1_0_href_val'),
          '0.16': (('e1_s2_ls016_val', 'e1_s2_gpmi_ls016_val'), 'e1_0_href_val_ls016')}
# gpmi1 plans with 0.04 / 0.16, belief and score stay at 0.08 (separate arm of #151)
MIS = {'plan0.04': (('e1_1_main_val', 'e1_s2_gpmi_mis004_val'), 'e1_0_href_val'),
       'plan0.16': (('e1_1_main_val', 'e1_s2_gpmi_mis016_val'), 'e1_0_href_val')}
METHODS = ('gpmi1', 'igreedy', 'dit630@0', 'old500@0', 'lin+A100', 'dit630+A25', 'old500+A25', 'unet630+A25', 'lawn')
PAIRS = (('dit630+A25', 'igreedy'), ('dit630@0', 'dit630+A25'), ('dit630@0', 'lawn'), ('dit630@0', 'lin+A100'),
         ('old500@0', 'old500+A25'), ('old500@0', 'lin+A100'), ('dit630@0', 'igreedy'),
         ('gpmi1', 'igreedy'), ('gpmi1', 'dit630@0'), ('gpmi1', 'dit630+A25'))
ENDPOINTS = ('RMDT90', 'RMDT75', 'H_mean', 'H20', 'H30', 'H60')
MERGE = {'greek_upper_0': 'A'}          # identical densities count as one unit


def read(p):
    with open(p, encoding='utf-8', newline='') as f:
        yield from csv.DictReader(f)


def sustained(x, r, thr):
    below = np.flatnonzero(~(r >= thr))
    i = below[-1] + 1 if below.size else 0
    return float(x[i]) if i < len(x) else 60.0


def boot(u, stat=np.median, n=10_000):
    idx = np.random.default_rng(0).integers(0, len(u), (n, len(u)))
    lo, hi = np.percentile(stat(u[idx], axis=1), [2.5, 97.5])
    return float(stat(u)), float(lo), float(hi)


val = collections.defaultdict(lambda: collections.defaultdict(dict))   # (level, endpoint, method) -> shape -> seed
max_diff = 0.0
fixed = json.loads((RUNS / LEVELS['0.08'][1] / 'h_ref.json').read_text(encoding='utf-8'))['rbf']
for lv, (runs, href) in {**LEVELS, **MIS}.items():
    refs = json.loads((RUNS / href / 'h_ref.json').read_text(encoding='utf-8'))['rbf']
    for run in runs:
        ms = {(m['method'], m['shape'], m['seed']): m for m in read(RUNS / run / 'analysis/missions.csv')
              if m['kernel'] == 'rbf' and m['method'] in METHODS}
        hz = collections.defaultdict(list)
        for h in read(RUNS / run / 'analysis/horizons.csv'):
            if h['kernel'] == 'rbf' and h['method'] in METHODS:
                hz[h['method'], h['shape'], h['seed']].append((float(h['D']), float(h['hellinger'])))
        for (a, s, i), m in ms.items():
            x = np.array(sorted(v for v in hz[a, s, i] if v[0] <= 60))
            assert len(x) == 61 and np.isfinite(x).all(), (run, a, s, i, len(x))
            h0, ref = float(m['H0']), float(m['H_ref'])
            assert np.array_equal(x[:, 0], np.arange(61))
            assert np.isclose(ref, refs[s]['H_ref']) and np.isclose(h0, fixed[s]['H0'])
            assert i not in val[lv, 'H60', a][s]
            r = (h0 - x[:, 1]) / (h0 - ref)
            rf = (h0 - x[:, 1]) / (h0 - fixed[s]['H_ref'])
            val[lv, 'fixed90', a][s][i] = sustained(x[:, 0], rf, 0.90)
            val[lv, 'rec90', a][s][i] = float(r[-1] >= 0.90)
            assert (r[-1] >= 0.90) == (m['rec90'] == 'True')
            for thr, name in ((0.90, '90'), (0.75, '75')):
                t = sustained(x[:, 0], r, thr)
                stored = min(float(m['time' + name]), 60.0) if m['rec' + name] == 'True' else 60.0
                max_diff = max(max_diff, abs(t - stored))
                val[lv, 'RMDT' + name, a][s][i] = t
            val[lv, 'H_mean', a][s][i] = float(x[1:, 1].mean())
            for D in (20, 30, 60):
                val[lv, f'H{D}', a][s][i] = float(x[D, 1])
    for a in METHODS:
        rows = val[lv, 'RMDT90', a]
        assert set(rows) == set(fixed) and all(set(v) == {'0', '1', '2'} for v in rows.values())
    print(f"l={lv}: median H_ref {np.median([v['H_ref'] for v in refs.values()]):.4f}, "
          f"saturated {sum(v['saturated'] for v in refs.values())}/{len(refs)}, "
          f"spread accepted {sum(v['accept_spread'] for v in refs.values())}/{len(refs)}")
print(f'largest difference to the stored sustained recovery distance: {max_diff:.1e}')
assert max_diff < 1e-10


def units(lv, e, f):
    """Seed mean per shape, then mean over shapes with the same density."""
    d = collections.defaultdict(list)
    for s in f:
        d[MERGE.get(s, s)].append(f[s])
    return np.round([np.mean(d[s]) for s in sorted(d)], 12)


def contrast(lv, e, a, b):
    va, vb = val[lv, e, a], val[lv, e, b]
    return units(lv, e, {s: np.mean([va[s][i] - vb[s][i] for i in va[s]]) for s in va})


print('\n== registered contrasts against sens_contrast_stability.csv')
worst = 0.0
for row in read(BASE / 'e1_sens/s2_lengthscale/sens_contrast_stability.csv'):
    lv, e = row['level'][3:], {'rmdt90': 'RMDT90', 'H_60': 'H60'}[row['metric']]
    d = contrast(lv, e, row['method_a'], row['method_b'])
    p = wilcoxon(d[d != 0]).pvalue if np.any(d) else 1.0
    worst = max(worst, abs(np.median(d) - float(row['median_diff'])), abs(p - float(row['wilcoxon_p'])))
print(f'largest difference in median or p over all 16 contrasts: {worst:.1e}')
assert worst < 1e-10


def verify_family(rows, field, p_field, adjusted):
    pvalues = []
    for row in rows:
        if field == 'median_delta':
            lv, a = row['level'][3:], row['method']
            e = {'rmdt90': 'RMDT90', 'H_60': 'H60'}[row['metric']]
            va, vb = val[lv, e, a], val['0.08', e, a]
            d = units(lv, e, {s: np.mean([va[s][i] - vb[s][i] for i in va[s]]) for s in va})
        else:
            lv = ('plan' if row['mode'] == 'misspec' else '') + row['plan_ls']
            d = contrast(lv, row['endpoint'], *row['effect'].split('_vs_'))
        assert len(d) == 24 and abs(np.median(d) - float(row[field])) < 1e-10
        p = wilcoxon(d[d != 0]).pvalue if np.any(d) else 1.0
        assert abs(p - float(row[p_field])) < 1e-10, (row, p)
        pvalues.append(p)
    highest = 0.
    for rank, i in enumerate(np.argsort(pvalues)):
        highest = max(highest, min(1., (len(rows) - rank) * pvalues[i]))
        assert abs(highest - float(rows[i][adjusted])) < 1e-10


for metric in ('rmdt90', 'H_60'):
    family = [r for r in read(BASE / 'e1_sens/s2_lengthscale/sens_within_method.csv') if r['metric'] == metric]
    assert len(family) == 16
    verify_family(family, 'median_delta', 'wilcoxon_p', 'wilcoxon_p_holm')
for mode in ('coupled', 'misspec'):
    folder = BASE / 'e1_sens' / f's2_gpmi_{mode}'
    for e in ('RMDT90', 'H_mean'):
        family = [r for r in read(folder / f's2_gpmi_{mode}_primary.csv') if r['endpoint'] == e]
        assert len(family) == 6
        verify_family(family, 'median_diff', 'p_two', 'p_holm')
print('Verified 32 within-method and 24 gpmi1 comparisons including Holm correction.')

print('\n== cells: mean over densities [CI]')
for lv in (*LEVELS, *MIS):
    for a in METHODS:
        if not val[lv, 'RMDT90', a] or (lv in MIS and a != 'gpmi1'):
            continue
        u = {e: units(lv, e, {s: np.mean(list(v.values())) for s, v in val[lv, e, a].items()}) for e in ENDPOINTS}
        rec = np.mean([t for v in val[lv, 'rec90', a].values() for t in v.values()])
        common = units(lv, 'fixed90', {s: np.mean(list(v.values())) for s, v in val[lv, 'fixed90', a].items()})
        m90, m75 = boot(u['RMDT90'], np.mean), boot(u['RMDT75'], np.mean)
        print(f"{lv} {a:12s} rec90 {rec:.2f} RMDT90 {m90[0]:.1f} [{m90[1]:.1f}; {m90[2]:.1f}] RMDT75 {m75[0]:.1f} "
              f"[{m75[1]:.1f}; {m75[2]:.1f}] H_mean {u['H_mean'].mean():.3f} H60 {np.median(u['H60']):.3f} "
              f"fixed90 {common.mean():.1f}")

print('\n== paired contrasts (exploratory, p uncorrected)')
for a, b in PAIRS:
    for e in ENDPOINTS:
        for lv in (*LEVELS, *(MIS if a == 'gpmi1' else ())):
            if val[lv, e, a] and val[lv, e, b]:
                d = contrast(lv, e, a, b)
                p = wilcoxon(d[d != 0]).pvalue if np.any(d) else 1.0
                med, lo, hi = boot(d)
                print(f'{a} vs {b} {e} l={lv}: {med:+.4f} [{lo:+.4f}; {hi:+.4f}] '
                      f'better {np.sum(d < 0)}/{len(d)} ties {np.sum(d == 0)} p={p:.2g}')

print('\n== gpmi1 with a wrong planning length scale minus gpmi1 with the matching one (both scored at 0.08)')
for lv in MIS:
    for e in ENDPOINTS:
        va, vb = val[lv, e, 'gpmi1'], val['0.08', e, 'gpmi1']
        if va:
            d = units(lv, e, {s: np.mean([va[s][i] - vb[s][i] for i in va[s]]) for s in va})
            p = wilcoxon(d[d != 0]).pvalue if np.any(d) else 1.0
            med, lo, hi = boot(d)
            print(f'{lv} {e}: {med:+.4f} [{lo:+.4f}; {hi:+.4f}] better {np.sum(d < 0)}/{len(d)} p={p:.2g}')

if len(sys.argv) > 1:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'gpmi1': '#6A1B9A', 'igreedy': '#1565C0', 'dit630@0': '#00C853', 'dit630+A25': '#EF6C00',
              'lin+A100': '#546E7A', 'lawn': '#9E9E9E'}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), facecolor='white')
    for ax, e, title in ((axes[0], 'RMDT75', 'Distance to 75 % recovery (mean, 95 % CI)'),
                         (axes[1], 'H60', 'Hellinger error after 60 units (mean, 95 % CI)')):
        for j, (a, c) in enumerate(colors.items()):
            pts = []
            for q, lv in enumerate(LEVELS):
                if val[lv, e, a]:
                    u = units(lv, e, {s: np.mean(list(v.values())) for s, v in val[lv, e, a].items()})
                    pts.append((q + 0.05 * (j - 2.5), *boot(u, np.mean)))
            if pts:
                p = np.array(pts)
                ax.errorbar(p[:, 0], p[:, 1], yerr=[p[:, 1] - p[:, 2], p[:, 3] - p[:, 1]], color=c, marker='o',
                            ms=4, lw=1.6, elinewidth=1, label=a)
        ax.set_xticks(range(3), LEVELS)
        ax.set_xlabel('RBF length scale', color='#555')
        ax.set_title(title, fontsize=10, color='#1A1A2E')
        ax.grid(alpha=0.2)
        ax.tick_params(colors='#555')
        for sp in ax.spines.values():
            sp.set_color('#ccc')
    axes[0].set_ylim(bottom=0)
    axes[0].legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(sys.argv[1], dpi=160)
