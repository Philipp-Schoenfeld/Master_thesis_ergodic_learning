"""Supplement for the S6 section of 08_rq1_e1_1.md (starts drawn from the true density instead of blind starts, VAL).

CPU, one thread, numpy/scipy/matplotlib only (no torch, no JAX), read-only. Recomputes the 32 within-method shifts
(including Holm) and the 16 contrasts of e1_sens/s6_start from horizons.csv without the analysis modules, checks the
starts and the measurement noise in the mission npz files, and adds exploratory parts: early horizons and contrasts
of the raw networks with igreedy. S6 missions are not blind. Negative differences mean that the first method (or the
truth-conditioned start) is better. p values are two-sided and uncorrected unless stated otherwise.

    .venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/e1_s6_supplement.py [figure.png]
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
LEVELS = {'blind': 'e1_1_main_val', 'truth': 'e1_s6_truthstart_val'}
METHODS = ('igreedy', 'dit630@0', 'old500@0', 'lin+A100', 'dit630+A25', 'old500+A25', 'unet630+A25', 'lawn')
PAIRS = (('dit630+A25', 'igreedy'), ('dit630@0', 'dit630+A25'), ('dit630@0', 'lawn'), ('dit630@0', 'lin+A100'),
         ('dit630@0', 'igreedy'), ('old500@0', 'igreedy'), ('old500@0', 'old500+A25'), ('dit630+A25', 'lin+A100'))
KERNELS = ('rbf', 'ak')
HORIZONS = (5, 10, 20, 30, 45, 60)
MERGE = {'greek_upper_0': 'A'}          # identical densities count as one unit


def read(p):
    with open(p, encoding='utf-8', newline='') as f:
        yield from csv.DictReader(f)


def sustained(x, r, thr):
    """First grid distance after which r stays >= thr; a missing value counts as not recovered."""
    below = np.flatnonzero(~(r >= thr))
    i = below[-1] + 1 if below.size else 0
    return float(x[i]) if i < len(x) else 60.0


def boot(u, stat=np.median, n=10_000):
    idx = np.random.default_rng(0).integers(0, len(u), (n, len(u)))
    lo, hi = np.percentile(stat(u[idx], axis=1), [2.5, 97.5])
    return float(stat(u)), float(lo), float(hi)


def pval(d):
    return float(wilcoxon(d[d != 0]).pvalue) if np.any(d) else 1.0


def units(f, digits=12):
    """Mean over the available seeds per shape, then mean over shapes with the same density.

    Rounding keeps exact ties (multiples of 1/6) tied in the rank test; digits=None keeps the raw floats."""
    d = collections.defaultdict(list)
    for s, v in f.items():
        v = [x for x in v if np.isfinite(x)]
        if v:
            d[MERGE.get(s, s)].append(np.mean(v))
    u = np.array([np.mean(d[s]) for s in sorted(d)])
    return u if digits is None else np.round(u, digits)


val = collections.defaultdict(lambda: collections.defaultdict(dict))   # (kernel, level, endpoint, method) -> shape -> seed
ident = {lv: json.loads((RUNS / run / 'manifest.json').read_text(encoding='utf-8'))['identity'] for lv, run in LEVELS.items()}
a, b = ident['truth'], ident['blind']
print('changed settings:', {k: a['config'][k] for k in a['config'] if a['config'][k] != b['config'].get(k)})
print('shared code files that differ from E1.1:', [k for k in a['code'] if k in b['code'] and a['code'][k] != b['code'][k]])
assert a['checkpoints'] == b['checkpoints']
ref = {}
for lv, run in LEVELS.items():
    ms = {(m['kernel'], m['method'], m['shape'], m['seed']): m for m in read(RUNS / run / 'analysis/missions.csv')
          if m['method'] in METHODS}
    assert len(ms) == 1200, (run, len(ms))
    hz = collections.defaultdict(list)
    for h in read(RUNS / run / 'analysis/horizons.csv'):
        if h['method'] in METHODS:
            hz[h['kernel'], h['method'], h['shape'], h['seed']].append((float(h['D']), float(h['hellinger'])))
    worst = 0.0
    for (k, m, s, i), row in ms.items():
        x = np.array(sorted(v for v in hz[k, m, s, i] if v[0] <= 60))
        x = np.vstack([x, [(d, np.nan) for d in range(len(x), 61)]]) if len(x) < 61 else x
        assert np.array_equal(x[:, 0], np.arange(61))
        h0, h_ref = float(row['H0']), float(row['H_ref'])
        assert ref.setdefault((k, s), (h0, h_ref)) == (h0, h_ref), 'both runs must use the same references'
        r = (h0 - x[:, 1]) / (h0 - h_ref)
        if not np.isfinite(x[-1, 1]):
            last = np.flatnonzero(np.isfinite(x[:, 1]))[-1]
            print(f'  ended early: {lv} {k} {m} {s} seed {i}, last D {float(row["final_cum_dist"]):.2f}, r there {r[last]:.3f}')
        for thr, name in ((0.90, '90'), (0.75, '75')):
            t = sustained(x[:, 0], r, thr)
            stored = min(float(row['time' + name]), 60.0) if row['rec' + name] == 'True' else 60.0
            worst = max(worst, abs(t - stored))
            val[k, lv, 'RMDT' + name, m][s][i] = t
        val[k, lv, 'rec90', m][s][i] = float(r[-1] >= 0.90)
        for D in range(1, 61):
            val[k, lv, f'H{D}', m][s][i] = float(x[D, 1])
    print(f'{run}: largest difference to the stored sustained recovery distance {worst:.1e}')
    assert worst < 1e-9


def diff(ka, kb, digits=12):
    va, vb = val[ka], val[kb]
    return units({s: [va[s][i] - vb[s][i] for i in va[s]] for s in va}, digits)


def holm(p):
    p = np.array(p)
    out, highest = np.empty(len(p)), 0.0
    for rank, j in enumerate(np.argsort(p, kind='stable')):
        highest = max(highest, min(1.0, (len(p) - rank) * p[j]))
        out[j] = highest
    return out


print('\n== starts and noise in the mission files')
first, start, noise = {}, {}, 0.0
for lv, run in LEVELS.items():
    for k in KERNELS:
        for s, i in [(s, i) for s in val['rbf', 'blind', 'H60', 'lawn'] for i in '012']:
            got = []
            for m in METHODS:
                files = list((RUNS / run / 'missions' / k / s).glob(f"s{i}__{m.replace('@', '_').replace('+', '_')}.npz"))
                assert len(files) == 1, (run, k, s, i, m)
                with np.load(files[0]) as z:
                    got.append(z['start'])
                    n, c = z['obs_val'] - z['obs_clean'], z['obs_clean'][0]
                key = (k, s, i, m)
                if lv == 'truth':
                    L = min(len(n), len(first[key]))
                    noise = max(noise, float(np.abs(n[:L] - first[key][:L]).max()))
                else:
                    first[key] = n
                if m == 'dit630@0' and k == 'rbf':
                    start[lv, s, i] = (got[-1], float(c))
            assert np.ptp(np.array(got), axis=0).max() == 0, 'all methods must share the start'
print(f'all 8 methods share one start per (kernel, shape, seed); largest noise difference to E1.1 by index {noise:.1e}')
for lv in LEVELS:
    c = np.array([v[1] for kk, v in start.items() if kk[0] == lv])
    print(f'{lv}: noise-free density (max 1) at the first measurement: median {np.median(c):.3f}, share > 0.05 {np.mean(c > 0.05):.2f}')
d = [np.linalg.norm(start['truth', s, i][0] - start['blind', s, i][0]) for _, s, i in [k for k in start if k[0] == 'truth']]
print(f'distance between both starts: median {np.median(d):.2f}, min {min(d):.2f}, max {max(d):.2f}')

print('\n== check against e1_sens/s6_start')
NAME = {'rmdt90': 'RMDT90', 'H_60': 'H60'}
for metric, e in NAME.items():
    rows = [r for r in read(BASE / 'e1_sens/s6_start/sens_within_method.csv') if r['metric'] == metric]
    assert len(rows) == 16
    ps, w = [], 0.0
    for r in rows:
        raw, exact = (diff((r['kernel'], 'truth', e, r['method']), (r['kernel'], 'blind', e, r['method']), q) for q in (None, 12))
        if abs(pval(raw) - pval(exact)) > 1e-9:
            print(f"  float noise splits exact ties: {metric} {r['kernel']} {r['method']}: stored p {pval(raw):.3f}, with ties {pval(exact):.3f}")
        ps.append(1.0 if int(r['n_dropped_nan']) else pval(raw))
        w = max(w, abs(np.median(raw) - float(r['median_delta'])), abs(pval(raw) - float(r['wilcoxon_p'])))
    h = holm(ps)
    w = max(w, max(abs(x - float(r['wilcoxon_p_holm'])) for x, r in zip(h, rows)))
    print(f'{metric}: 16 shifts, largest difference in median, p or Holm p {w:.1e}; smallest p {min(ps):.3g}, smallest Holm p {h.min():.3g}')
    assert w < 1e-9
w, same, sig = 0.0, 0, 0
for r in read(BASE / 'e1_sens/s6_start/sens_contrast_stability.csv'):
    e = NAME[r['metric']]
    x = diff((r['kernel'], 'truth', e, r['method_a']), (r['kernel'], 'truth', e, r['method_b']), None)
    y = diff((r['kernel'], 'blind', e, r['method_a']), (r['kernel'], 'blind', e, r['method_b']), None)
    w = max(w, abs(np.median(x) - float(r['median_diff'])), abs(pval(x) - float(r['wilcoxon_p'])), abs(np.median(y) - float(r['base_median_diff'])))
    same += np.sign(np.median(x)) == np.sign(np.median(y))
    sig = max(sig, pval(x))
print(f'16 contrasts, largest difference in median or p {w:.1e}; same sign as E1.1 {same}/16; largest p {sig:.2g}')
assert w < 1e-9

print('\n== cells: mean over densities (H60: median over densities)')
for k in KERNELS:
    for m in METHODS:
        print(f'{k} {m:12s} ' + ' | '.join(
            '{}: rec {:.2f} T90 {:.1f} T75 {:.1f} H60 {:.3f}'.format(
                lv, *(f(units({s: list(v.values()) for s, v in val[k, lv, e, m].items()}))
                      for e, f in (('rec90', np.mean), ('RMDT90', np.mean), ('RMDT75', np.mean), ('H60', np.median))))
            for lv in LEVELS))


def show(d, f='{:+.4f}'):
    m, lo, hi = boot(d)
    return f'{f} [{f}; {f}]'.format(m, lo, hi) + f' p={pval(d):.2g} {int(np.sum(d < 0))}/{len(d)}'


print('\n== shifts truth - blind, including early horizons')
for k in KERNELS:
    for m in METHODS:
        for e in ('RMDT90', 'RMDT75') + tuple(f'H{D}' for D in HORIZONS):
            print(f'{k} {m} {e}: ' + show(diff((k, 'truth', e, m), (k, 'blind', e, m))))

print('\n== paired contrasts for both starts')
for k in KERNELS:
    for x, y in PAIRS:
        for e in ('RMDT90', 'H10', 'H30', 'H60'):
            print(f'{k} {x} vs {y} {e}: ' + ' | '.join(f'{lv}: ' + show(diff((k, lv, e, x), (k, lv, e, y))) for lv in LEVELS))

if len(sys.argv) > 1:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'dit630@0': '#00C853', 'dit630+A25': '#EF6C00', 'igreedy': '#1565C0', 'lawn': '#555555'}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), facecolor='white', sharey=True)
    for ax, k in zip(axes, KERNELS):
        for m, c in colors.items():
            p = np.array([(D, *boot(diff((k, 'truth', f'H{D}', m), (k, 'blind', f'H{D}', m)), np.mean, 2000)) for D in range(1, 61)])
            ax.plot(p[:, 0], p[:, 1], color=c, lw=1.8, label=m)
            ax.fill_between(p[:, 0], p[:, 2], p[:, 3], color=c, alpha=0.10, lw=0)
        ax.axhline(0, color='#1A1A2E', lw=0.8)
        ax.set_title(f'{k.upper()}: start from the true density minus blind start', fontsize=10, color='#1A1A2E')
        ax.set_xlabel('distance driven D', color='#555')
        ax.grid(alpha=0.2)
        ax.tick_params(colors='#555')
        for sp in ax.spines.values():
            sp.set_color('#ccc')
    axes[0].set_ylabel('difference in Hellinger error\n(mean, 95 % CI; below 0 = better)', color='#555')
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=9, frameon=False, ncol=4, loc='lower center')
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(sys.argv[1], dpi=160)
