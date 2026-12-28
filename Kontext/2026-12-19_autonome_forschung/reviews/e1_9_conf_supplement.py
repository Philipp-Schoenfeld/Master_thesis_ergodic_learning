"""Supplement for 08_rq1_e1_1.md section 20.5 (E1.9-CONF: tsp_ucb and smc on CONF25).

CPU, one thread, numpy/scipy only (no torch, no JAX), read-only. Recomputes the registered contrasts from
horizons.csv without the analysis modules and prints post hoc (exploratory) tables: rounds to recovery,
error per path length, equal round count, shape families, unrecovered runs, planning times without the
missions that ran next to other CPU work. RMDT90_observed is a sensitivity: early ends keep their observed value.

    .venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/e1_9_conf_supplement.py [figure.png]
"""
import collections
import csv
import datetime as dt
import pathlib
import sys

import numpy as np
from scipy.stats import wilcoxon

BASE = pathlib.Path(__file__).resolve().parents[1]
RUNS = BASE / 'runs'
EXT = 'e1_9_smc_tsp_conf'
RUN_IDS = ('e1_6_conf', 'e1_8_gpmi_conf', 'e1_6_sun_conf', EXT)
REFS = ('dit630@0', 'igreedy', 'gpmi1', 'dit630+S60', 'dit630+S20', 'lin+S60', 'lin+A100', 'lawn')
SHOW = ('tsp_ucb', 'smc', 'gpmi1', 'dit630+S60', 'igreedy', 'dit630@0', 'lin+A100')
KERNELS = ('rbf', 'ak')
D_CHECK = (5, 10, 15, 20, 30, 45, 60)
FAMILIES = (('conf_gmm', 'gmm'), ('conf_ana_poly', 'polygon'), ('conf_organic', 'organic'), ('conf_U', 'glyph'))
# Other CPU work next to the missions (decisions.md 28.12.2026): local times, 28.12.2026.
WINDOWS = [('05:20:00', '05:27:00'), ('05:33:00', '05:45:00'), ('05:50:37', '05:51:12')]


def read(p):
    with open(p, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def sustained(x, r, thr, end):
    """First x from which r >= thr holds until the end of the observed values, else `end`; plus the event."""
    below = np.flatnonzero(~(r >= thr))
    i = below[-1] + 1 if below.size else 0
    return (float(x[i]), True) if i < len(x) else (float(end), False)


def boot(u, stat=np.median, n=10_000):
    idx = np.random.default_rng(0).integers(0, len(u), (n, len(u)))
    lo, hi = np.percentile(stat(u[idx], axis=1), [2.5, 97.5])
    return float(stat(u)), float(lo), float(hi)


def family(shape):
    return next((f for p, f in FAMILIES if shape.startswith(p)), 'glyph')


val = collections.defaultdict(lambda: collections.defaultdict(dict))   # (endpoint, kernel, method) -> shape -> seed
rec = collections.defaultdict(dict)
max_time_diff = 0.0
for run in RUN_IDS:
    ms = {(m['kernel'], m['method'], m['shape'], m['seed']): m for m in read(RUNS / run / 'analysis/missions.csv')}
    hz, rounds = collections.defaultdict(list), collections.defaultdict(list)
    for h in read(RUNS / run / 'analysis/horizons.csv'):
        hz[h['kernel'], h['method'], h['shape'], h['seed']].append((float(h['D']), float(h['hellinger'])))
    for r in read(RUNS / run / 'analysis/rounds_info.csv'):
        rounds[r['kernel'], r['method'], r['shape'], r['seed']].append(
            (int(r['round']), float(r['hellinger_end']), float(r['t_plan']), float(r['realized_len'])))
    for key, m in ms.items():
        k, a, s, i = key
        x = np.array(sorted(v for v in hz[key] if v[0] <= 60 and np.isfinite(v[1])))
        h0, href = float(m['H0']), float(m['H_ref'])
        t, ok = sustained(x[:, 0], (h0 - x[:, 1]) / (h0 - href), 0.90, 60)
        val['RMDT90_observed', k, a][s][i] = t
        if x[-1, 0] < 60:        # registered rule: a mission that ends early counts as not recovered
            print(f'ended early: {key} at D = {x[-1, 0]:.0f}, r = {(h0 - x[-1, 1]) / (h0 - href):.3f}, r >= 0.90 since {t:.0f}')
            t, ok = 60.0, False
        stored = min(float(m['time90']), 60.0) if m['rec90'] == 'True' else 60.0
        max_time_diff = max(max_time_diff, abs(t - stored))
        val['RMDT90', k, a][s][i] = t
        rec[k, a][s, i] = (ok, (h0 - x[-1, 1]) / (h0 - href), x[-1, 0])
        val['H_mean', k, a][s][i] = float(np.mean(x[x[:, 0] >= 1, 1]))
        for D, v in x:
            val[f'H{D:.0f}', k, a][s][i] = v
        rr = sorted(rounds[key])[:12]
        if len(rr) < 12:
            print('fewer than 12 rounds:', key, len(rr))
        kr, _ = sustained(np.arange(1, len(rr) + 1), np.array([(h0 - v[1]) / (h0 - href) for v in rr]), 0.90, 12)
        val['RMRT90', k, a][s][i] = kr
        val['H@round12', k, a][s][i] = rr[-1][1]
        val['len', k, a][s][i] = float(np.mean([v[3] for v in rr]))
        val['t_plan', k, a][s][i] = float(np.median([v[2] for v in rounds[key]]))
print(f'largest difference between the recomputed and the stored sustained recovery distance: {max_time_diff:.1e}')


def contrast(e, k, a, b, keep=lambda s: True):
    va, vb = val[e, k, a], val[e, k, b]
    return np.round([np.mean([va[s][i] - vb[s][i] for i in va[s] if i in vb[s]])
                     for s in sorted(va) if keep(s) and any(i in vb[s] for i in va[s])], 12)


def text(d):
    med, lo, hi = boot(d)
    p = wilcoxon(d[d != 0]).pvalue if np.count_nonzero(d) else 1.0
    return f'{med:+.4f} [{lo:+.4f}; {hi:+.4f}] better {np.sum(d < 0)}/{len(d)} (ties {np.sum(d == 0)}) p2={p:.2g}'


print('\n== registered contrasts against e19_conf_families.csv')
rows = read(RUNS / EXT / 'analysis/smc_tsp_conf/e19_conf_families.csv')
fams = collections.defaultdict(list)
for r in rows:
    d = contrast(r['endpoint'], r['kernel'], r['method'], r['reference'])
    p = 1.0
    if r['direction'] != 'none' and int(r['short_window_missions']) == 0:
        p = float(wilcoxon(d[d != 0], alternative=r['direction']).pvalue)
    fams[r['family'], r['endpoint']].append((r, p))
    print(r['family'], r['endpoint'], r['kernel'], r['method'], r['reference'],
          f"|dmedian|={abs(np.median(d) - float(r['median_diff'])):.1e} |dp|={abs(p - float(r['p'])):.1e}")
for f, items in fams.items():
    prev = 0.0
    for j, (r, p) in enumerate(sorted(items, key=lambda x: x[1])):
        prev = max(prev, min(1.0, (len(items) - j) * p))
        assert abs(prev - float(r['p_holm'])) < 1e-9, (f, r['reference'], prev, r['p_holm'])
print('Holm values reproduced for all families')

print('\n== cells: share recovered, RMDT90 mean over densities, RMRT90 mean [CI], H_mean, H60, round length')
for k in KERNELS:
    for a in SHOW + ('dit630+S20', 'lin+S60'):
        u = {e: np.array([np.mean(list(v.values())) for v in val[e, k, a].values()])
             for e in ('RMDT90', 'RMRT90', 'H_mean', 'H60', 'len')}
        r12 = boot(u['RMRT90'], np.mean)
        print(k, a, f"rec {np.mean([v[0] for v in rec[k, a].values()]):.2f} RMDT90 {u['RMDT90'].mean():.1f} "
              f"RMRT90 {r12[0]:.2f} [{r12[1]:.2f}; {r12[2]:.2f}] H_mean {u['H_mean'].mean():.3f} "
              f"H60 {np.median(u['H60']):.3f} len {np.median(u['len']):.2f}")

print('\n== paired contrasts, tsp_ucb - reference (p uncorrected, two-sided)')
for e in ('RMDT90', 'RMDT90_observed', 'RMRT90', 'H_mean', 'H10', 'H15', 'H20', 'H30', 'H45', 'H60', 'H@round12'):
    for k in KERNELS:
        for b in REFS:
            if val[e, k, b]:
                print(e, k, 'tsp_ucb vs', b, text(contrast(e, k, 'tsp_ucb', b)))

print('\n== RMDT90 per shape family, tsp_ucb - reference')
for k in KERNELS:
    for b in ('dit630@0', 'igreedy', 'gpmi1', 'dit630+S60'):
        for f in ('glyph', 'gmm', 'polygon', 'organic'):
            d = contrast('RMDT90', k, 'tsp_ucb', b, lambda s: family(s) == f)
            print(k, b, f, f'median {np.median(d):+.1f} better {np.sum(d < 0)} worse {np.sum(d > 0)} of {len(d)}')

print('\n== three smallest median errors per path length')
methods = sorted({a for e, _, a in list(val) if e == 'RMDT90'})
for k in KERNELS:
    for D in D_CHECK:
        med = sorted((float(np.median([np.mean(list(v.values())) for v in val[f'H{D}', k, a].values()])), a)
                     for a in methods if val[f'H{D}', k, a])
        print(k, D, [f'{a} {v:.4f}' for v, a in med[:3]],
              med[0][1], '-', med[1][1], text(contrast(f'H{D}', k, med[0][1], med[1][1])))

print('\n== unrecovered runs')
for k in KERNELS:
    for a in ('tsp_ucb', 'smc'):
        bad = sorted((s, i, round(r, 3), end) for (s, i), (ok, r, end) in rec[k, a].items() if not ok)
        print(k, a, len(bad), bad if a == 'tsp_ucb' else '')

print('\n== planning time per round [s], median over missions; E1.9 missions next to other CPU work excluded')
day = dt.date(2026, 12, 28)
win = [tuple(dt.datetime.combine(day, dt.time.fromisoformat(t)).timestamp() for t in w) for w in WINDOWS]
wall = {(m['kernel'], m['shape'], m['seed'], m['method']): float(m['wall_s'])
        for m in read(RUNS / EXT / 'analysis/missions.csv')}
busy = set()
for f in (RUNS / EXT / 'missions').rglob('*.npz'):
    seed, method = f.stem.split('__')
    key = (f.parent.parent.name, f.parent.name, seed[1:], method)
    end = f.stat().st_mtime
    if any(end >= lo and end - wall[key] - 5 <= hi for lo, hi in win):
        busy.add(key)
print('excluded missions', len(busy), collections.Counter((b[0], b[3]) for b in busy))
for k in KERNELS:
    for a in SHOW:
        t = [v for s, d in val['t_plan', k, a].items() for i, v in d.items()]
        q = [v for s, d in val['t_plan', k, a].items() for i, v in d.items() if (k, s, i, a) not in busy]
        print(k, a, f'all {np.median(t):.3f} (n={len(t)}) clean {np.median(q):.3f} (n={len(q)})')

if len(sys.argv) > 1:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Same colours as FIG_METHODS in analyze_rq1_combined.py (not imported because that module loads torch).
    style = {'gpmi1': ('#6A1B9A', '-'), 'igreedy': ('#1565C0', '-'), 'dit630@0': ('#00C853', '--'),
             'dit630+S60': ('#00C853', '-'), 'smc': ('#C62828', '-'), 'tsp_ucb': ('#1A1A2E', '-'),
             'lin+A100': ('#EF6C00', '--'), 'lawn': ('#555555', '-')}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor='white', sharex=True)
    grid = np.arange(1, 61)
    for j, k in enumerate(KERNELS):
        for a, (color, ls) in style.items():
            u = np.array([[np.mean(list(val[f'H{D}', k, a][s].values())) if val[f'H{D}', k, a].get(s) else np.nan
                           for D in grid] for s in sorted(val['RMDT90', k, a])])
            idx = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
            lo, hi = np.nanpercentile(np.nanmedian(u[idx], axis=1), [2.5, 97.5], axis=0)
            axes[0, j].plot(grid, np.nanmedian(u, axis=0), color=color, ls=ls, lw=1.8, label=a)
            axes[0, j].fill_between(grid, lo, hi, color=color, alpha=0.08, lw=0)
            t = np.array([val['RMDT90', k, a][s][i] if ok else np.inf for (s, i), (ok, _, _) in rec[k, a].items()])
            axes[1, j].step(grid, [np.mean(t <= D) for D in grid], where='post', color=color, ls=ls, lw=1.8, label=a)
        axes[0, j].set_title(f'{k.upper()}, CONF25: median error over 25 densities, 95% CI', color='#1A1A2E')
        axes[1, j].set_title(f'{k.upper()}, CONF25: sustained recovery r >= 0.90', color='#1A1A2E')
        axes[1, j].set_xlabel('cumulative path length D', color='#555')
    axes[0, 0].set_ylabel('Hellinger(truth, belief)', color='#555')
    axes[1, 0].set_ylabel('share of 75 runs recovered', color='#555')
    axes[0, 1].legend(fontsize=8, ncol=2, frameon=False)
    for ax in axes.flat:
        ax.grid(alpha=0.2, color='lightgrey')
        ax.tick_params(colors='#555')
        for sp in ax.spines.values():
            sp.set_color('#ccc')
    fig.tight_layout()
    fig.savefig(sys.argv[1], dpi=150, facecolor='white')
