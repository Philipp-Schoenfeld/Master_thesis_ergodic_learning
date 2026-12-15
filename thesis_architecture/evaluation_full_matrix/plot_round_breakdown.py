#!/usr/bin/env python3
r"""
plot_round_breakdown.py
=======================
The big ranking table of the active-sensing benchmarks (`plot_exploration_summary.py`, 01_rank_scorecard /
ranking.csv: state after the LAST round) broken down by replanning cycle: plan -> drive -> measure and
update the belief -> replan, five cycles per mission. Reads only what is already stored -- the per-round
rows of the benchmark's `metrics_all.csv` -- plus, if present, the per-round SVGD convergence of
`replay_round_convergence.py` (results/round_convergence/<pipeline>/*.db). Needs no torch.

Per cycle r (1-based in the figures, 0-based `round` in the CSVs) and method:
  state after cycle r   the seven columns of the big table (ergodicity vs. GT / belief, belief RMSE /
                        correlation, GT swept, path outside / in dense GT -- all of the whole path driven so
                        far and of the belief after the cycle's update), ranked exactly as there; their mean
                        rank is the overall rank (cycle 5 = the big table)
  planning in cycle r   best candidate's ergodic error vs. the cycle's target before / after SVGD, and the
                        SVGD iterations until the ergodic error has converged (it_rel10 of the driven
                        candidate: first iteration within 10 % of its plateau, see round_convergence_stats.py)
  driving in cycle r    path length of the cycle and in total (values only, not ranked: the budget is the
                        same for all methods), share of the cycle's path outside / inside dense GT, smoothness
                        energy, revisits
Ranks are formed per (shape, variant) -- same seed, same belief noise -- among the methods that have the
column (e.g. SVGD iterations only among the SVGD methods), then averaged.

Outputs per benchmark in <table_dir>/per_cycle/:
  cycle_table.csv          long format: every metric of metrics_all.csv + derived (dE_truth, t_plan) + the
                           convergence statistics: mean, median, 95 % CI over shapes, mean rank, per cycle
  cycle_ranking.csv        the big table per cycle (wide): position, overall rank, rank + value per column
  replay_check.csv         how exactly the replay reproduces the stored rounds (if replay data exist)
  scorecard_<kernel>_cycle<r>.png   the scorecard of cycle r
  cycle_overview.png       overall rank, SVGD iterations and path length per cycle at one glance

    python plot_round_breakdown.py                      # all five benchmarks
    python plot_round_breakdown.py --pipelines 3d_flat,stress_active
"""
import argparse
import csv
import glob
import os
import sqlite3

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

import plot_exploration_summary as pes                      # noqa: E402
from replay_round_convergence import OUT_ROOT, PIPELINES   # noqa: E402  (no torch at import)
from round_convergence_stats import ITER_KEYS, STAT_KEYS   # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
TEXT, MUTED = pes.TEXT, pes.MUTED
#: runs table of every benchmark (plot_exploration_summary.Data reads the coverage-reach columns there)
RUNS_DB = {
    '2d': 'plots/exploration_comparison_combined/exploration_comparison.db',
    '2d_obst': 'plots/exploration_comparison_obstacles_dice6_r0.08/exploration_comparison_obstacles_dice6_r0.08.db',
    '3d_flat': 'plots/exploration_comparison_3d_flat/exploration_comparison.db',
    '3d_flat_obst': 'plots/exploration_comparison_3d_flat_obstacles_dice6_r0.08/exploration_comparison.db',
    'stress_active': 'plots/exploration_comparison_stress_active/exploration_comparison_stress_active.db',
}
CUMULATIVE = {'E_truth', 'E_truth_explore', 'E_truth_exploit', 'E_belief', 'E_plan', 'E_truth_mean',
              'swept03', 'swept06', 'swept10', 'swept_hi50', 'swept_hi75', 'cov', 'path_len', 'n_obs',
              'out_gt_frac', 'in_hi50_frac', 'in_hi75_frac', 'obs_pen_max', 'obs_in_frac', 'E_truth_free',
              'swept06_free'} | {c for c in ('belief_rmse', 'belief_corr', 'belief_tv', 'belief_iou_hi',
                                              'belief_nll', 'belief_cov95', 'belief_sd_mean')}
#: direction of the metrics that get a rank in cycle_table.csv (True = lower is better)
LOWER = {'E_truth': True, 'E_truth_explore': True, 'E_truth_exploit': True, 'E_belief': True, 'E_plan': True,
         'swept03': False, 'swept06': False, 'swept10': False, 'swept_hi50': False, 'swept_hi75': False,
         'cov': True, 'belief_rmse': True, 'belief_corr': False, 'belief_tv': True, 'belief_iou_hi': False,
         'belief_nll': True, 'belief_cov95': None, 'belief_sd_mean': None, 'n_obs': None,
         'path_len': None, 'seg_len': None, 'out_gt_frac': True, 'in_hi50_frac': False, 'in_hi75_frac': False,
         'seg_out_gt_frac': True, 'seg_in_hi50_frac': False, 'seg_in_hi75_frac': False, 'seg_smooth': True,
         'seg_curv': True, 'revisit_frac': True, 'E_init_best': True, 'E_init_med': True, 'E_ref_best': True,
         'E_ref_med': True, 'dE_truth': False, 'E_truth_mean': True,
         'obs_pen_max': True, 'obs_in_frac': True, 'seg_obs_pen_max': True, 'seg_obs_len_in_frac': True,
         'obs_viol_ref': True, 'obs_fallback': True, 'E_truth_free': True, 'swept06_free': False,
         **{f'{w}_{k}': True for w in ('sel', 'best') for k in ITER_KEYS}}
#: scorecard columns: (key, label, lower is better (None = value only), format, group, statistic)
SCORE_COLS = ([(c, lab, low, fmt, 'state', 'mean') for c, lab, low, fmt in pes.RANK_METRICS]
              + [('E_init_best', 'Init error\nvs. cycle target', True, '{:.2f}', 'plan', 'mean'),
                 ('E_ref_best', 'Planned error\nvs. cycle target', True, '{:.2f}', 'plan', 'mean'),
                 ('sel_it_rel10', 'SVGD iterations\nto converge', True, '{:.0f}', 'plan', 'median'),
                 ('seg_len', 'Path length\nthis cycle', None, '{:.2f}', 'drive', 'mean'),
                 ('path_len', 'Path length\nso far', None, '{:.1f}', 'drive', 'mean'),
                 ('seg_out_gt_frac', 'Cycle path\noutside GT', True, '{:.2f}', 'drive', 'mean'),
                 ('seg_in_hi50_frac', 'Cycle path\nin dense GT', False, '{:.2f}', 'drive', 'mean'),
                 ('seg_smooth', 'Smoothness\nenergy', True, '{:.2f}', 'drive', 'mean'),
                 ('revisit_frac', 'Revisits\n(r = 0.03)', True, '{:.2f}', 'drive', 'mean')])
GROUP_TITLE = {'state': 'State after the cycle (columns of the big table)',
               'plan': 'Planning in the cycle', 'drive': 'Driving in the cycle'}
#: extra columns of the extended big table (summary/01b_rank_scorecard_extended.png), whole mission:
#: (key, label, lower is better (None = value only), format, group, statistic, rounds)
#: rounds 'all' = rank per (shape, variant, cycle), averaged over all cycles; 'last' = after the last cycle
EXT_COLS = [('E_init_best', 'Init error\nvs. cycle target', True, '{:.2f}', 'plan', 'mean', 'all'),
            ('E_ref_best', 'Planned error\nvs. cycle target', True, '{:.2f}', 'plan', 'mean', 'all'),
            ('sel_it_rel10', 'SVGD iterations\nto converge', True, '{:.0f}', 'plan', 'median', 'all'),
            ('path_len', 'Path length\n(total)', None, '{:.1f}', 'drive', 'mean', 'last'),
            ('seg_smooth', 'Smoothness\nenergy', True, '{:.2f}', 'drive', 'mean', 'all'),
            ('revisit_frac', 'Revisits\n(r = 0.03)', True, '{:.2f}', 'drive', 'mean', 'all')]
EXT_GROUP_TITLE = {'state': 'State after the last cycle (the big table)',
                   'cycles': 'Overall rank after cycle',
                   'plan': 'Planning (all cycles)', 'drive': 'Driving (whole mission)'}
CONV_COLS = [f'{w}_{k}' for w in ('sel', 'best') for k in STAT_KEYS]
REPRO_COLS = ['E_init_best_rep', 'E_init_best_sto', 'E_ref_best_rep', 'E_ref_best_sto']
NEUTRAL = '#ECEFF1'


def nan_ranks(x, lower):
    """Rank over axis 0 among the finite entries (1 = best); NaN where x is not finite."""
    fin = np.isfinite(x)
    v = np.where(fin, x if lower else -x, np.inf)
    r = np.argsort(np.argsort(v, axis=0, kind='stable'), axis=0) + 1.0
    r[~fin] = np.nan
    return r


def shape_ci(x):
    """mean, 95 % CI half-width over shapes of x[shape, variant] (variant mean per shape first)."""
    sm = np.nanmean(x, axis=1) if np.isfinite(x).any() else np.full(x.shape[0], np.nan)
    sm = sm[np.isfinite(sm)]
    if sm.size == 0:
        return np.nan, np.nan
    return float(sm.mean()), float(1.96 * sm.std(ddof=1) / np.sqrt(sm.size)) if sm.size > 1 else np.nan


# --------------------------------------------------------------------------- data
class CycleData:
    """`plot_exploration_summary.Data` (arrays [method, shape, variant, round]) + derived columns + the
    replay's convergence statistics in the same layout."""

    def __init__(self, pipeline):
        cfg = PIPELINES[pipeline]
        self.pipeline, self.title = pipeline, cfg['title']
        self.dir = os.path.join(_here, cfg['table_dir'])
        with open(os.path.join(self.dir, 'summary', 'ranking.csv'), newline='', encoding='utf-8') as f:
            rk = list(csv.DictReader(f))
        self.table_methods = list(dict.fromkeys(r['method'] for r in rk))
        self.ref_overall = {(r['kernel'], r['method']): float(r['mean_rank'])
                            for r in rk if r['metric'] == 'overall'}
        self.d = pes.Data(self.dir, os.path.join(_here, RUNS_DB[pipeline]), only=self.table_methods)
        d = self.d
        self.methods, self.shapes, self.R = d.methods, d.shapes, d.n_rounds
        shp = (len(self.methods), len(self.shapes), d.n_var, self.R)
        for k in pes.KERNELS:
            a = d.arr[k]
            e = a['E_truth']
            a['dE_truth'] = np.concatenate([np.full(e.shape[:-1] + (1,), np.nan), e[..., :-1] - e[..., 1:]], -1)
            if 't_init' in a and 't_refine' in a:
                a['t_plan'] = a['t_init'] + a['t_refine']
            for c in CONV_COLS + REPRO_COLS:
                a[c] = np.full(shp, np.nan)
        self.n_conv = self._load_conv(pipeline)

    def _load_conv(self, pipeline):
        mi = {m: i for i, m in enumerate(self.methods)}
        si = {s: i for i, s in enumerate(self.shapes)}
        n = 0
        self.conv_modes = {}
        for path in sorted(glob.glob(os.path.join(OUT_ROOT, pipeline, '*.db'))):
            con = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
            q = ('SELECT shape, kernel, method, variant, round, mode, E_init_best, E_init_best_stored, '
                 f'E_ref_best, E_ref_best_stored, {",".join(CONV_COLS)} FROM conv')
            for rec in con.execute(q):
                sh, k, m, v, r, mode = rec[:6]
                if m not in mi or sh not in si or k not in pes.KERNELS or v >= self.d.n_var:
                    continue
                idx = (mi[m], si[sh], v, r)
                a = self.d.arr[k]
                ei, eis, er, ers = rec[6:10]
                if mode == 'mission':                # stored values: the benchmark's metrics_all.csv
                    eis, ers = a['E_init_best'][idx], a['E_ref_best'][idx]
                for c, val in zip(REPRO_COLS, (ei, eis, er, ers)):
                    a[c][idx] = np.nan if val is None else val
                for c, val in zip(CONV_COLS, rec[10:]):
                    a[c][idx] = np.nan if val is None else val
                self.conv_modes[m] = mode
                n += 1
            con.close()
        return n


# --------------------------------------------------------------------------- tables
def cycle_tables(cd, out):
    d = cd.d
    rows_long, rows_wide = [], []
    metrics = [c for c in d.arr[pes.KERNELS[0]] if c not in REPRO_COLS]
    for k in pes.KERNELS:
        for r in range(cd.R):
            # rank metrics of the big table: identical rule (plot_exploration_summary.ranks)
            per_metric = np.array([pes.ranks(d.arr[k][c][..., r], low).mean(axis=(1, 2))
                                   for c, _, low, _ in pes.RANK_METRICS])
            overall = per_metric.mean(axis=0)
            pos = np.argsort(np.argsort(overall)) + 1
            for c in metrics:
                x = d.arr[k][c][..., r]
                low = LOWER.get(c)
                rk = (nan_ranks(x, low) if low is not None else None)
                for mi, m in enumerate(cd.methods):
                    xm = x[mi]
                    if not np.isfinite(xm).any():
                        continue
                    mean, ci = shape_ci(xm)
                    rows_long.append(dict(
                        pipeline=cd.pipeline, kernel=k, round=r, method=m, metric=c,
                        scope='cumulative' if c in CUMULATIVE else 'cycle', mean=mean,
                        median=float(np.nanmedian(xm)), ci95=ci, n=int(np.isfinite(xm).sum()),
                        mean_rank=(float(np.nanmean(rk[mi])) if rk is not None else ''),
                        n_ranked=(int(np.isfinite(x).any(axis=(1, 2)).sum()) if rk is not None else '')))
            for mi, m in enumerate(cd.methods):
                w = dict(pipeline=cd.pipeline, kernel=k, round=r, method=m, position=int(pos[mi]),
                         overall_rank=float(overall[mi]))
                for key, _, low, _, _, stat in SCORE_COLS:
                    x = d.arr[k][key][..., r]
                    xm = x[mi]
                    w[f'{key}_value'] = (float(np.nanmedian(xm) if stat == 'median' else np.nanmean(xm))
                                         if np.isfinite(xm).any() else '')
                    w[f'{key}_rank'] = (float(np.nanmean(nan_ranks(x, low)[mi]))
                                        if low is not None and np.isfinite(xm).any() else '')
                rows_wide.append(w)
            if r == cd.R - 1:                         # consistency with the big table
                diff = max(abs(overall[mi] - cd.ref_overall[(k, m)]) for mi, m in enumerate(cd.methods)
                           if (k, m) in cd.ref_overall)
                print(f'  [{k}] last cycle vs. ranking.csv: max |overall rank difference| = {diff:.3f}')
    for name, rows in (('cycle_table.csv', rows_long), ('cycle_ranking.csv', rows_wide)):
        with open(os.path.join(out, name), 'w', newline='', encoding='utf-8') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            for row in rows:
                wr.writerow({kk: (f'{v:.6g}' if isinstance(v, float) else v) for kk, v in row.items()})
        print('  saved', os.path.join(out, name))
    return rows_wide


def replay_check(cd, out):
    """How exactly the replay reproduces the stored round (init: same candidates? final: same plateau?)."""
    if cd.n_conv == 0:
        return
    rows = []
    for k in pes.KERNELS:
        a = cd.d.arr[k]
        for mi, m in enumerate(cd.methods):
            ei, eis = a['E_init_best_rep'][mi], a['E_init_best_sto'][mi]
            er, ers = a['E_ref_best_rep'][mi], a['E_ref_best_sto'][mi]
            ok = np.isfinite(ei) & np.isfinite(eis)
            if not ok.any():
                continue
            rel_i = np.abs(ei[ok] - eis[ok]) / np.maximum(np.abs(eis[ok]), 1e-12)
            ok2 = np.isfinite(er) & np.isfinite(ers)
            ratio = er[ok2] / np.maximum(ers[ok2], 1e-12)
            rows.append(dict(kernel=k, method=m, mode=cd.conv_modes.get(m, ''), rounds=int(ok.sum()),
                             init_exact_share=float(np.mean(rel_i < 1e-3)),
                             init_rel_diff_median=float(np.median(rel_i)),
                             ref_ratio_median=float(np.median(ratio)) if ratio.size else '',
                             ref_ratio_p10=float(np.percentile(ratio, 10)) if ratio.size else '',
                             ref_ratio_p90=float(np.percentile(ratio, 90)) if ratio.size else ''))
    if rows:
        with open(os.path.join(out, 'replay_check.csv'), 'w', newline='', encoding='utf-8') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            for row in rows:
                wr.writerow({kk: (f'{v:.4g}' if isinstance(v, float) else v) for kk, v in row.items()})
        print('  saved', os.path.join(out, 'replay_check.csv'))


# --------------------------------------------------------------------------- figures
def fig_scorecard(cd, rows_wide, k, r, out):
    cols = SCORE_COLS
    sub = {row['method']: row for row in rows_wide if row['kernel'] == k and row['round'] == r}
    order = sorted(cd.methods, key=lambda m: sub[m]['position'])
    n = len(order)
    groups = [g for g in ('state', 'plan', 'drive')]
    # x positions: state columns, overall, gap, plan, gap, drive
    xs, x = [], 0.0
    for gi, g in enumerate(groups):
        for c in [c for c in cols if c[4] == g]:
            xs.append((c, x))
            x += 1.0
        if g == 'state':
            xs.append((('overall', 'Overall\nmean rank', True, '', 'state', 'mean'), x + 0.15))
            x += 1.15
        x += 0.45
    fig, ax = plt.subplots(figsize=(1.02 * x + 3.2, 1.9 + 0.6 * n), facecolor='white')
    for ri, m in enumerate(order):
        row = sub[m]
        for c, x0 in xs:
            key, _, low, fmt = c[0], c[1], c[2], c[3]
            if key == 'overall':
                rk, txt = row['overall_rank'], f"{row['overall_rank']:.2f}\n#{row['position']}"
                nr = n
            else:
                val, rk = row[f'{key}_value'], row[f'{key}_rank']
                if val == '':
                    txt, rk = '–', ''
                else:
                    txt = fmt.format(val) if low is None else f'{rk:.2f}\n{fmt.format(val)}'
                nr = sum(1 for mm in order if sub[mm][f'{key}_value'] != '')
            if low is None or rk == '':
                color, tcol = NEUTRAL, (TEXT if rk != '' or low is None else MUTED)
            else:
                shade = (nr - rk) / max(nr - 1, 1)
                color, tcol = pes.RANK_CMAP(shade), ('white' if shade > 0.5 else TEXT)
            ax.add_patch(plt.Rectangle((x0, ri), 0.94, 0.94, color=color, lw=0))
            ax.text(x0 + 0.47, ri + 0.47, txt, ha='center', va='center', fontsize=8.3, color=tcol,
                    fontweight='bold' if key == 'overall' else 'normal', linespacing=1.3)
    ax.set_xlim(-0.05, x)
    ax.set_ylim(n, -0.05)
    ax.set_xticks([x0 + 0.47 for _, x0 in xs])
    ax.set_xticklabels([c[1] for c, _ in xs], fontsize=7.8, color=TEXT)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.47 for i in range(n)])
    ax.set_yticklabels([pes.LABEL.get(m, m) for m in order], fontsize=9.5, color=TEXT)
    for lab, m in zip(ax.get_yticklabels(), order):
        lab.set_color(pes.COLOR.get(m, TEXT))
        lab.set_fontweight('bold')
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for g in groups:
        gx = [x0 for c, x0 in xs if c[4] == g]
        ax.text((min(gx) + max(gx) + 0.94) / 2, -1.55, GROUP_TITLE[g], ha='center', va='bottom', fontsize=9.5,
                color=TEXT, fontweight='bold')
        ax.plot([min(gx), max(gx) + 0.94], [-1.45, -1.45], color=MUTED, lw=0.8, clip_on=False)
    conv_note = ('SVGD iterations: median over the runs of the iteration at which the driven candidate\'s ergodic '
                 'error vs. the cycle target is first within 10 % of its plateau (replay_round_convergence.py).'
                 if cd.n_conv else 'SVGD iterations: replay job not yet evaluated (–).')
    ax.set_title(f'{cd.title} · {pes.KERNEL_NAME[k]} · cycle {r + 1} of {cd.R} (plan → drive → update belief)',
                 fontsize=11, color=TEXT, pad=92)
    fig.text(0.01, 0.0,
             f'Top number = mean rank among the methods that have the column (1 = best), bottom = mean value. '
             f'Ranks per (shape, variant), averaged over {len(cd.shapes)} shapes × {cd.d.n_var} variants. '
             'Grey cells: value only (path length, same budget for all methods) or not applicable (–).\n'
             'State columns: whole path driven so far and belief after this cycle\'s update; their mean rank = '
             'overall rank (last cycle = the big table). ' + conv_note,
             fontsize=8, color=MUTED, va='top', wrap=True)
    fig.tight_layout()
    pes.save(fig, out, f'scorecard_{k}_cycle{r + 1}.png')


def fig_overview(cd, rows_wide, out):
    panels = [('overall_rank', 'Overall mean rank (1 = best)', '{:.2f}', True),
              ('sel_it_rel10_value', 'SVGD iterations to converge (median)', '{:.0f}', True),
              ('seg_len_value', 'Path length this cycle', '{:.2f}', None)]
    fig, axes = plt.subplots(len(pes.KERNELS), len(panels),
                             figsize=(4.4 * len(panels) + 2.6, (1.0 + 0.42 * len(cd.methods)) * len(pes.KERNELS)),
                             facecolor='white', squeeze=False)
    for ki, k in enumerate(pes.KERNELS):
        last = {row['method']: row['position'] for row in rows_wide if row['kernel'] == k and row['round'] == cd.R - 1}
        order = sorted(cd.methods, key=lambda m: last[m])
        for pi, (key, title, fmt, low) in enumerate(panels):
            ax = axes[ki, pi]
            M = np.full((len(order), cd.R), np.nan)
            for row in rows_wide:
                if row['kernel'] == k and row[key] != '':
                    M[order.index(row['method']), row['round']] = row[key]
            if low is None or not np.isfinite(M).any():
                ax.imshow(np.zeros_like(M), cmap=matplotlib.colors.ListedColormap([NEUTRAL]), aspect='auto')
            else:
                lo, hi = np.nanmin(M), np.nanmax(M)
                ax.imshow((hi - M) / max(hi - lo, 1e-9), cmap=pes.RANK_CMAP, vmin=0, vmax=1, aspect='auto')
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    v = M[i, j]
                    shade = 0 if (low is None or not np.isfinite(v)) else (np.nanmax(M) - v) / max(np.nanmax(M) - np.nanmin(M), 1e-9)
                    ax.text(j, i, '–' if not np.isfinite(v) else fmt.format(v), ha='center', va='center', fontsize=8,
                            color='white' if shade > 0.5 else (TEXT if np.isfinite(v) else MUTED))
            ax.set_xticks(range(cd.R))
            ax.set_xticklabels([f'cycle {j + 1}' for j in range(cd.R)], fontsize=8, color=TEXT)
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels([pes.SHORT.get(m, m) for m in order] if pi == 0 else [], fontsize=9)
            if pi == 0:
                for lab, m in zip(ax.get_yticklabels(), order):
                    lab.set_color(pes.COLOR.get(m, TEXT))
                    lab.set_fontweight('bold')
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f'{pes.KERNEL_NAME[k]}: {title}', fontsize=9.5, color=TEXT)
    fig.suptitle(f'{cd.title}: the ranking per replanning cycle (rows sorted by the final overall rank)',
                 fontsize=11, color=TEXT)
    fig.tight_layout()
    pes.save(fig, out, 'cycle_overview.png')


def extended_table(cd, rows_wide):
    """The big table (state after the last cycle, identical to ranking.csv) + the overall rank after every
    earlier cycle + whole-mission planning / driving columns. Returns {kernel: {method: row}}."""
    d, last = cd.d, cd.R - 1
    tab = {}
    for k in pes.KERNELS:
        rows = {row['method']: dict(row) for row in rows_wide if row['kernel'] == k and row['round'] == last}
        for row in rows_wide:
            if row['kernel'] == k:
                rows[row['method']][f'overall_rank_c{row["round"] + 1}'] = row['overall_rank']
        for key, _, low, _, _, stat, scope in EXT_COLS:
            x = d.arr[k][key] if scope == 'all' else d.arr[k][key][..., last]
            rk = nan_ranks(x, low) if low is not None else None
            for mi, m in enumerate(cd.methods):
                xm = x[mi]
                fin = np.isfinite(xm).any()
                rows[m][f'ext_{key}_value'] = (float(np.nanmedian(xm) if stat == 'median' else np.nanmean(xm))
                                               if fin else '')
                rows[m][f'ext_{key}_rank'] = float(np.nanmean(rk[mi])) if rk is not None and fin else ''
        tab[k] = rows
    return tab


def save_extended_csv(cd, tab, out):
    """Long format like ranking.csv (kernel, method, metric, mean_rank, mean_value) + position."""
    path = os.path.join(out, 'ranking_extended.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['kernel', 'method', 'position', 'metric', 'scope', 'mean_rank', 'value', 'statistic'])
        fmt = (lambda v: '' if v == '' else f'{v:.6g}')
        for k in pes.KERNELS:
            for m, row in sorted(tab[k].items(), key=lambda it: it[1]['position']):
                for c, _, _, _ in pes.RANK_METRICS:
                    wr.writerow([k, m, row['position'], c, f'after cycle {cd.R}', fmt(row[f'{c}_rank']),
                                 fmt(row[f'{c}_value']), 'mean'])
                for r in range(1, cd.R + 1):
                    wr.writerow([k, m, row['position'], 'overall', f'after cycle {r}',
                                 fmt(row[f'overall_rank_c{r}']), '', ''])
                for key, _, _, _, _, stat, scope in EXT_COLS:
                    wr.writerow([k, m, row['position'], key,
                                 'all cycles' if scope == 'all' else f'after cycle {cd.R}',
                                 fmt(row[f'ext_{key}_rank']), fmt(row[f'ext_{key}_value']), stat])
    print('  saved', path)


def fig_scorecard_extended(cd, tab, out):
    """01_rank_scorecard.png + the cycle breakdown, SVGD convergence and path length: one panel per belief
    kernel, stacked (the extra columns do not fit side by side)."""
    n = len(cd.methods)
    cols = ([(c, lab, low, fmt, 'state') for c, lab, low, fmt in pes.RANK_METRICS]
            + [('overall', 'Overall\nmean rank', True, '', 'state')]
            + [(f'c{r}', f'{r}', True, '', 'cycles') for r in range(1, cd.R)]
            + [(f'ext_{key}', lab, low, fmt, g) for key, lab, low, fmt, g, _, _ in EXT_COLS])
    xs, x, prev = [], 0.0, None
    for c in cols:
        if prev is not None and c[4] != prev:
            x += 0.45
        if c[0] == 'overall':
            x += 0.15
        xs.append((c, x))
        x += 1.0
        prev = c[4]
    fig, axes = plt.subplots(len(pes.KERNELS), 1, figsize=(1.02 * x + 3.4, (2.3 + 0.62 * n) * len(pes.KERNELS)),
                             facecolor='white', squeeze=False)
    for ax, k in zip(axes[:, 0], pes.KERNELS):
        rows = tab[k]
        order = sorted(cd.methods, key=lambda m: rows[m]['position'])
        for ri, m in enumerate(order):
            row = rows[m]
            for c, x0 in xs:
                key, low, fmt = c[0], c[2], c[3]
                if key == 'overall':
                    rk, txt, nr = row['overall_rank'], f"{row['overall_rank']:.2f}\n#{row['position']}", n
                elif c[4] == 'cycles':
                    rk = row[f'overall_rank_{key}']
                    pos = 1 + sum(rows[mm][f'overall_rank_{key}'] < rk for mm in order)
                    txt, nr = f'{rk:.2f}\n#{pos}', n
                else:
                    val, rk = row[f'{key}_value'], row[f'{key}_rank']
                    if val == '':
                        txt, rk = '–', ''
                    else:
                        txt = fmt.format(val) if low is None else f'{rk:.2f}\n{fmt.format(val)}'
                    nr = sum(1 for mm in order if rows[mm][f'{key}_value'] != '')
                if low is None or rk == '':
                    color, tcol = NEUTRAL, (MUTED if txt == '–' else TEXT)
                else:
                    shade = (nr - rk) / max(nr - 1, 1)
                    color, tcol = pes.RANK_CMAP(shade), ('white' if shade > 0.5 else TEXT)
                ax.add_patch(plt.Rectangle((x0, ri), 0.94, 0.94, color=color, lw=0))
                ax.text(x0 + 0.47, ri + 0.47, txt, ha='center', va='center', fontsize=8.3, color=tcol,
                        fontweight='bold' if key == 'overall' else 'normal', linespacing=1.3)
        ax.set_xlim(-0.05, x)
        ax.set_ylim(n, -0.05)
        ax.set_xticks([x0 + 0.47 for _, x0 in xs])
        ax.set_xticklabels([c[1] for c, _ in xs], fontsize=7.8, color=TEXT)
        ax.xaxis.tick_top()
        ax.set_yticks([i + 0.47 for i in range(n)])
        ax.set_yticklabels([pes.LABEL.get(m, m) for m in order], fontsize=9.5, color=TEXT)
        for lab, m in zip(ax.get_yticklabels(), order):
            lab.set_color(pes.COLOR.get(m, TEXT))
            lab.set_fontweight('bold')
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        for g in ('state', 'cycles', 'plan', 'drive'):
            gx = [x0 for c, x0 in xs if c[4] == g]
            title = EXT_GROUP_TITLE[g] + (f' ({cd.R} = overall)' if g == 'cycles' else '')
            ax.text((min(gx) + max(gx) + 0.94) / 2, -1.55, title, ha='center', va='bottom',
                    fontsize=9.5, color=TEXT, fontweight='bold')
            ax.plot([min(gx), max(gx) + 0.94], [-1.45, -1.45], color=MUTED, lw=0.8, clip_on=False)
        ax.set_title(pes.KERNEL_NAME[k], fontsize=13, color=TEXT, pad=104, fontweight='bold', loc='left')
    conv = ('SVGD iterations: median over all planning rounds of the first iteration at which the driven '
            "candidate's ergodic error vs. the cycle target is within 10 % of its plateau "
            '(replay_round_convergence.py).' if cd.n_conv else 'SVGD iterations: replay not yet evaluated (–).')
    fig.suptitle(f'{cd.title}: extended rank scorecard, {n} methods, {cd.R} replanning cycles '
                 '(plan → drive → update belief)', fontsize=12.5, color=TEXT, y=1.0, va='bottom')
    fig.text(0.01, 0.0,
             'Top number = mean rank among the methods that have the column (1 = best), bottom = mean value '
             '(position # for the overall ranks). Ranks per (shape, variant) with the same seed, averaged over '
             f'{len(cd.shapes)} shapes × {cd.d.n_var} variants; planning / smoothness / revisits additionally over '
             f'all {cd.R} cycles.\n'
             'State columns and "Overall mean rank" = 01_rank_scorecard.png (after the last cycle). '
             '"Overall rank after cycle r" = the same seven columns evaluated on the path and belief after cycle r. '
             'Init / planned error: best candidate before / after SVGD vs. the target of the cycle (each method '
             'plans on its own belief).\n' + conv + ' Grey cells: value only (path length, same budget for all '
             'methods) or not applicable (–).',
             fontsize=8.3, color=MUTED, va='top')
    fig.tight_layout()
    pes.save(fig, out, '01b_rank_scorecard_extended.png')


def run(pipeline):
    print(f'\n=== {pipeline} ===')
    cd = CycleData(pipeline)
    print(f'  {len(cd.methods)} methods, {len(cd.shapes)} shapes x {cd.d.n_var} variants, {cd.R} cycles, '
          f'{cd.n_conv} replayed rounds')
    out = os.path.join(cd.dir, 'per_cycle')
    os.makedirs(out, exist_ok=True)
    rows_wide = cycle_tables(cd, out)
    replay_check(cd, out)
    for k in pes.KERNELS:
        for r in range(cd.R):
            fig_scorecard(cd, rows_wide, k, r, out)
    fig_overview(cd, rows_wide, out)
    # extended big table next to the original one (01_rank_scorecard.png / ranking.csv stay untouched)
    tab = extended_table(cd, rows_wide)
    summary = os.path.join(cd.dir, 'summary')
    save_extended_csv(cd, tab, summary)
    fig_scorecard_extended(cd, tab, summary)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pipelines', default=','.join(PIPELINES))
    a = p.parse_args()
    for pl in a.pipelines.split(','):
        run(pl)


if __name__ == '__main__':
    main()
