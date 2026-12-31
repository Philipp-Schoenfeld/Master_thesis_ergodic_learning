"""Supplement for the S4 section of 08_rq1_e1_1.md (4 / 16 / 32 ODE steps of the networks on VAL, 16 = E1.1).

CPU, one thread, numpy/scipy/matplotlib only (no torch, no JAX), read-only. Same structure as e1_s1_supplement.py:
recomputes the 40 within-method shifts (including Holm) and the 32 contrasts of e1_sens/s4_steps from horizons.csv
without the analysis modules, and adds exploratory parts: density-weighted cells, contrasts of the raw networks with
the strongest planners, path energy per round, and pairs with equally many plans. Negative differences mean that the
first method is better. p values are two-sided and uncorrected unless stated otherwise.

    .venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/e1_s4_supplement.py [figure.png]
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
LEVELS = {'4': 'e1_s4_st4_val', '16': 'e1_1_main_val', '32': 'e1_s4_st32_val'}
NETS = ('dit630@0', 'old500@0', 'dit630+A25', 'old500+A25', 'unet630+A25')
# arms that do not use the ODE steps, taken from the main runs and paired with every level
FIXED = {'e1_1_main_val': ('igreedy', 'lin+A100', 'lawn'), 'e1_9_smc_tsp_val': ('tsp_ucb',), 'e1_8_gpmi_val': ('gpmi1',)}
PAIRS = (('dit630@0', 'dit630+A25'), ('old500@0', 'old500+A25'), ('dit630@0', 'igreedy'), ('old500@0', 'igreedy'),
         ('dit630@0', 'tsp_ucb'), ('old500@0', 'tsp_ucb'), ('dit630@0', 'gpmi1'), ('old500@0', 'gpmi1'))
KERNELS = ('rbf', 'ak')
MERGE = {'greek_upper_0': 'A'}          # identical densities count as one unit
VARIED = {'planner.cfm_steps'}


def read(p):
    with open(p, encoding='utf-8', newline='') as f:
        yield from csv.DictReader(f)


def flat(identity):
    """Moves the nested planner settings to the top level, so that single settings can be compared."""
    identity['config'].update({'planner.' + a: b for a, b in identity['config'].pop('planner', {}).items()})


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


# (kernel, level, endpoint, method) -> shape -> seed -> value
val = collections.defaultdict(lambda: collections.defaultdict(dict))
starts = {}                              # (kernel, level, method, shape, seed) -> distances at which a plan started
energy = collections.defaultdict(lambda: collections.defaultdict(list))   # path energy of the driven plan per round
base_cfg = json.loads((RUNS / LEVELS['16'] / 'manifest.json').read_text(encoding='utf-8'))['identity']
flat(base_cfg)
for lv, run, METHODS in [(lv, run, NETS) for lv, run in LEVELS.items()] + [('fixed', run, m) for run, m in FIXED.items()]:
    ident = json.loads((RUNS / run / 'manifest.json').read_text(encoding='utf-8'))['identity']
    flat(ident)
    changed = {k for k in ident['config'] if ident['config'][k] != base_cfg['config'].get(k)}
    code = {k for k in ident['code'] if k in base_cfg['code'] and ident['code'][k] != base_cfg['code'][k]}
    if lv != 'fixed':
        assert changed <= VARIED and ident['checkpoints'] == base_cfg['checkpoints'], (run, changed)
    print(f"{run}: cfm_steps {ident['config'].get('planner.cfm_steps')}, changed settings {sorted(changed)}, shared code files that differ from E1.1: {sorted(code)}")
    ms = {(m['kernel'], m['method'], m['shape'], m['seed']): m for m in read(RUNS / run / 'analysis/missions.csv')
          if m['method'] in METHODS}
    assert len(ms) == 150 * len(METHODS), (run, len(ms))
    hz = collections.defaultdict(list)
    for h in read(RUNS / run / 'analysis/horizons.csv'):
        if h['method'] in METHODS:
            hz[h['kernel'], h['method'], h['shape'], h['seed']].append((float(h['D']), float(h['hellinger'])))
    if lv != 'fixed':
        for r in read(RUNS / run / 'rounds.csv'):
            if r['method'] in METHODS:
                energy[r['kernel'], lv, r['method']][r['shape'], r['seed']].append(float(r['E_ref_best']))
    ends = collections.defaultdict(list)
    for r in read(RUNS / run / 'analysis/rounds_info.csv'):
        if r['method'] in METHODS:
            ends[r['kernel'], r['method'], r['shape'], r['seed']].append(float(r['cum_dist']))
    worst = 0.0
    for (k, a, s, i), m in ms.items():
        x = np.array(sorted(v for v in hz[k, a, s, i] if v[0] <= 60))
        x = np.vstack([x, [(d, np.nan) for d in range(len(x), 61)]]) if len(x) < 61 else x
        assert np.array_equal(x[:, 0], np.arange(61))
        h0, ref = float(m['H0']), float(m['H_ref'])
        r = (h0 - x[:, 1]) / (h0 - ref)
        if not np.isfinite(x[-1, 1]):
            print(f'  ended early: steps={lv} {k} {a} {s} seed {i}, last valid D {x[np.isfinite(x[:, 1])][-1, 0]:.0f}')
        for thr, name in ((0.90, '90'), (0.75, '75')):
            t = sustained(x[:, 0], r, thr)
            stored = min(float(m['time' + name]), 60.0) if m['rec' + name] == 'True' else 60.0
            worst = max(worst, abs(t - stored))
            val[k, lv, 'RMDT' + name, a][s][i] = t
        val[k, lv, 'rec90', a][s][i] = float(r[-1] >= 0.90)
        for D in (20, 30, 45, 60):
            val[k, lv, f'H{D}', a][s][i] = float(x[D, 1])
        val[k, lv, 'H_mean', a][s][i] = float(np.nanmean(x[1:, 1]))
        e = np.sort(ends[k, a, s, i])
        starts[k, lv, a, s, i] = np.concatenate([[0.0], e[:-1]])
        val[k, lv, 'len', a][s][i] = float(np.median(np.diff(np.concatenate([[0.0], e]))))
    print(f'  largest difference to the stored sustained recovery distance: {worst:.1e}')
    assert worst < 1e-9


def at(k, lv, e, a):
    return (k, lv if a in NETS else 'fixed', e, a)


def diff(ka, kb, keep=None, digits=12):
    va, vb = val[ka], val[kb]
    return units({s: [va[s][i] - vb[s][i] for i in va[s] if keep is None or keep(s, i)] for s in va}, digits)


def family(rows):
    """Holm-adjusted p values of one family."""
    p = np.array(rows)
    out, highest = np.empty(len(p)), 0.0
    for rank, j in enumerate(np.argsort(p, kind='stable')):
        highest = max(highest, min(1.0, (len(p) - rank) * p[j]))
        out[j] = highest
    return out


print('\n== check against e1_sens/s4_steps')
NAME = {'rmdt90': 'RMDT90', 'H_60': 'H60'}
for metric, e in NAME.items():
    rows = [r for r in read(BASE / 'e1_sens/s4_steps/sens_within_method.csv') if r['metric'] == metric]
    assert len(rows) == 20
    ps, w = [], 0.0
    for r in rows:
        lv = r['level'].split('=')[1]
        d, exact = (diff((r['kernel'], lv, e, r['method']), (r['kernel'], '16', e, r['method']), digits=q)
                    for q in (None, 12))
        if abs(pval(d) - pval(exact)) > 1e-9:
            print(f"  float noise splits exact ties: {metric} {r['kernel']} {r['level']} {r['method']}: stored p {pval(d):.3f}, "
                  f"with ties {pval(exact):.3f}")
        ps.append(1.0 if int(r['n_dropped_nan']) else pval(d))
        w = max(w, abs(np.median(d) - float(r['median_delta'])), abs(pval(d) - float(r['wilcoxon_p'])))
    h = family(ps)
    w = max(w, max(abs(a - float(r['wilcoxon_p_holm'])) for a, r in zip(h, rows)))
    print(f'{metric}: 20 shifts, largest difference in median, p or Holm p {w:.1e}; Holm p < 0.05: '
          + '; '.join(f"{r['kernel']} {r['level']} {r['method']} {float(r['median_delta']):+.4f} p={a:.2g}"
                      for a, r in zip(h, rows) if a < 0.05))
    assert w < 1e-9
w = 0.0
for r in read(BASE / 'e1_sens/s4_steps/sens_contrast_stability.csv'):
    lv, e = r['level'].split('=')[1], NAME[r['metric']]
    d = diff(at(r['kernel'], lv, e, r['method_a']), at(r['kernel'], lv, e, r['method_b']), digits=None)
    w = max(w, abs(np.median(d) - float(r['median_diff'])), abs(pval(d) - float(r['wilcoxon_p'])))
print(f'32 contrasts, largest difference in median or p {w:.1e}')
assert w < 1e-9

print('\n== cells: mean over densities (H60: median over densities)')
for k in KERNELS:
    for lv, methods in [(lv, NETS) for lv in LEVELS] + [('fixed', sum(FIXED.values(), ()))]:
        for a in methods:
            u = {e: units({s: list(v.values()) for s, v in val[k, lv, e, a].items()})
                 for e in ('RMDT90', 'RMDT75', 'H60', 'rec90', 'len')}
            n = np.median([len(v) for (kk, l, m, *_), v in starts.items() if (kk, l, m) == (k, lv, a)])
            print(f"{k} {a:12s} steps={lv}: rec {u['rec90'].mean():.2f} T90 {u['RMDT90'].mean():.1f} "
                  f"T75 {u['RMDT75'].mean():.1f} H60 {np.median(u['H60']):.3f} len {np.median(u['len']):.2f} rounds {n:.0f}")


def show(d, f='{:+.4f}'):
    m, lo, hi = boot(d)
    return f'{f} [{f}; {f}]'.format(m, lo, hi) + f' p={pval(d):.2g} {int(np.sum(d < 0))}/{len(d)}'


print('\n== shifts against 16 steps and 4 against 32 steps')
for k in KERNELS:
    for a in NETS:
        for e in ('RMDT90', 'RMDT75', 'H30', 'H60', 'len'):
            print(f'{k} {a} {e}: ' + ' | '.join(f'{x}-{y}: ' + show(diff((k, x, e, a), (k, y, e, a)))
                                                for x, y in (('4', '16'), ('32', '16'), ('4', '32'))))

print('\n== paired contrasts per number of steps')
for k in KERNELS:
    for a, b in PAIRS:
        for e in ('RMDT90', 'H30', 'H60'):
            print(f'{k} {a} vs {b} {e}: ' + ' | '.join(f'{lv}: ' + show(diff(at(k, lv, e, a), at(k, lv, e, b)))
                                                       for lv in LEVELS))

print('\n== energy of the driven plan against the belief target (geometric mean over rounds), ratio to 16 steps')
for k in KERNELS:
    for a in NETS:
        for lv in ('4', '32'):
            for part, cut in (('all rounds', slice(None)), ('round 1', slice(0, 1))):
                x, y = energy[k, lv, a], energy[k, '16', a]
                d = collections.defaultdict(list)
                for s, i in x:
                    d[s].append(np.mean(np.log(x[s, i][cut])) - np.mean(np.log(y[s, i][cut])))
                u = units(d)
                m = np.exp(boot(u))
                print(f'{k} {a} steps={lv} {part}: factor {m[0]:.2f} [{m[1]:.2f}; {m[2]:.2f}] p={pval(u):.2g}, '
                      f'worse on {int(np.sum(u > 0))}/{len(u)}')

print('\n== 4 vs 16 steps restricted to pairs with the same number of plans started before D')
for k in KERNELS:
    for a in ('dit630@0', 'old500@0'):
        for D in (45, 60):
            def same(s, i):
                return np.sum(starts[k, '4', a, s, i] < D) == np.sum(starts[k, '16', a, s, i] < D)
            n = sum(same(s, i) for s in val[k, '4', 'H60', a] for i in val[k, '4', 'H60', a][s])
            extra = np.mean([np.sum(starts[k, '4', a, s, i] < D) - np.sum(starts[k, '16', a, s, i] < D)
                             for s in val[k, '4', 'H60', a] for i in val[k, '4', 'H60', a][s]])
            d = diff((k, '4', f'H{D}', a), (k, '16', f'H{D}', a), same)
            print(f'{k} {a} H{D}: {n}/75 pairs equal, mean extra plans with 4 steps {extra:+.2f}: {show(d)}')

if len(sys.argv) > 1:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'dit630@0': '#00C853', 'old500@0': '#00838F', 'dit630+A25': '#EF6C00', 'old500+A25': '#AD1457',
              'unet630+A25': '#6A1B9A'}
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.6), facecolor='white', sharex=True)
    for row, k in enumerate(KERNELS):
        for col, (e, title) in enumerate((('RMDT90', 'distance to 90 % recovery'), ('H60', 'Hellinger error at D = 60'))):
            ax = axes[row, col]
            for j, (a, c) in enumerate(colors.items()):
                p = np.array([(x + 0.05 * (j - 2),
                               *boot(units({s: list(v.values()) for s, v in val[k, lv, e, a].items()}), np.mean))
                              for x, lv in enumerate(LEVELS)])
                ax.errorbar(p[:, 0], p[:, 1], yerr=[p[:, 1] - p[:, 2], p[:, 3] - p[:, 1]], color=c, marker='o', ms=4,
                            lw=1.6, elinewidth=1, label=a)
            for a, c, ls in (('igreedy', '#1565C0', '--'), ('tsp_ucb', '#555555', ':')):
                ax.axhline(units({s: list(v.values()) for s, v in val[k, 'fixed', e, a].items()}).mean(), color=c, ls=ls,
                           lw=1.4, label=a + ' (no network)')
            ax.set_title(f'{k.upper()}: {title} (mean, 95 % CI)', fontsize=10, color='#1A1A2E')
            ax.set_xticks(range(len(LEVELS)), LEVELS)
            ax.grid(alpha=0.2)
            ax.tick_params(colors='#555')
            for sp in ax.spines.values():
                sp.set_color('#ccc')
            if row == 1:
                ax.set_xlabel('ODE steps of the network (16 = main run E1.1)', color='#555')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), fontsize=9, frameon=False, ncol=4, loc='lower center')
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(sys.argv[1], dpi=160)
