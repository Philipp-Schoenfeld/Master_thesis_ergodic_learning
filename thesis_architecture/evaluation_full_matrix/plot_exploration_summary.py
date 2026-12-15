"""Intuitive summary figures for the exploration comparison (reads the DB / CSV written by
run_exploration_comparison.py, needs no torch).

  01_rank_scorecard      mean rank of every method per metric (1 = best) + overall rank
  02_winrate_matrix      head-to-head: share of paired runs in which row beats column
  03_final_metrics_dots  final-round metrics with 95 % CI, both kernels side by side
  04_per_shape_heatmap   which method wins on which shape (relative error + rank)
  05_rank_over_rounds    how the E-vs-GT ranking evolves over the five rounds
  06_efficiency          path length needed to reach 90 / 99 % coverage; error vs. path length
  07_distributions       per-run spread of the final error and belief quality
  ranking.csv            numbers behind the scorecard

Usage: python plot_exploration_summary.py [--dir plots/exploration_comparison]
"""
import argparse
import csv
import os
import sqlite3

import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm

# order = display order of the groups: model-free baselines, search without a prior, search with a prior
METHODS = ('rw', 'lawn', 'gpgoal', 'linray', 'tsp', 'tsp_fill', 'cgreedy', 'igreedy', 'smc',
           'linadam', 'linadam_full', 'lintsvec', 'lintsvec_full',
           'unet630', 'unet630_isvgd', 'old500', 'unet0', 'unet1890', 'lm1300', 'nooffset200', 'dit630',
           'dit630_isvgd', 'dits_old', 'selfsup')
# '*_isvgd' (2026-12-08): the same networks with TSVEC-SVGD during the flow integration (svgd_inference.py)
# 'nooffset200', 'dits_old' only exist in the 3D comparison (run_exploration_comparison_3d.py);
# 'cgreedy', 'igreedy', 'smc', 'linadam_full', 'lintsvec_full' only in the 2D one (added 2026-12-01)
KERNELS = ('rbf', 'ak')
KSHORT = {'rbf': 'RBF', 'ak': 'AK'}
LABEL = {'unet630': 'U-Net λ=630', 'dit630': 'DiT λ=630', 'rw': 'Random walk',
         'lawn': 'Lawnmower', 'linadam': 'Linear init + Adam-SVGD',
         'selfsup': 'Self-supervised + TSVEC', 'old500': 'U-Net λ=500 (older)',
         'unet0': 'U-Net, no ErgLoss', 'unet1890': 'U-Net λ=1890', 'lm1300': 'U-Net λ=1300 (600 ep.)',
         'lintsvec': 'Linear init + TSVEC (no prior)', 'gpgoal': 'Line to GP-sampled point',
         'linray': 'Best straight ray (no search)', 'tsp': 'TSP through GP maxima',
         'tsp_fill': 'TSP through GP maxima, budget-filled',
         'nooffset200': 'U-Net D384 Fourier loss (3D)', 'dits_old': 'DiT-S λ=630, old LM DB (3D)',
         'cgreedy': 'Greedy coverage (myopic)', 'igreedy': 'Greedy uncertainty reduction (myopic)',
         'smc': 'Greedy ergodic step (SMC-like)', 'lintsvec_full': 'Linear init + TSVEC, full budget',
         'linadam_full': 'Linear init + Adam-SVGD, full budget',
         'unet630_isvgd': 'U-Net λ=630 + SVGD during inference',
         'dit630_isvgd': 'DiT λ=630 + SVGD during inference'}
SHORT = {'unet630': 'U-Net 630', 'dit630': 'DiT', 'rw': 'Random walk', 'lawn': 'Lawnmower',
         'linadam': 'Lin+Adam', 'selfsup': 'Self-sup.', 'old500': 'U-Net 500', 'unet0': 'U-Net λ0',
         'unet1890': 'U-Net 1890', 'lm1300': 'U-Net 1300', 'lintsvec': 'Lin+TSVEC',
         'gpgoal': 'GP-goal line', 'linray': 'Best ray', 'tsp': 'TSP maxima', 'tsp_fill': 'TSP filled',
         'nooffset200': 'U-Net Fourier', 'dits_old': 'DiT-S',
         'cgreedy': 'Greedy cov.', 'igreedy': 'Greedy unc.', 'smc': 'Greedy ergodic',
         'lintsvec_full': 'Lin+TSVEC full', 'linadam_full': 'Lin+Adam full',
         'unet630_isvgd': 'U-Net 630 +iSVGD', 'dit630_isvgd': 'DiT +iSVGD'}
COLOR = {'unet630': '#1565C0', 'dit630': '#6A1B9A', 'rw': '#888888', 'lawn': '#E65100',
         'linadam': '#00897B', 'selfsup': '#C62828', 'old500': '#0D47A1', 'unet0': '#42A5F5',
         'unet1890': '#5C6BC0', 'lm1300': '#26C6DA', 'lintsvec': '#2E7D32', 'gpgoal': '#F9A825',
         'linray': '#8D6E63', 'tsp': '#D81B60', 'tsp_fill': '#880E4F', 'nooffset200': '#00ACC1', 'dits_old': '#AB47BC',
         'cgreedy': '#FF7043', 'igreedy': '#BCAAA4', 'smc': '#7CB342', 'lintsvec_full': '#1B5E20',
         'linadam_full': '#004D40', 'unet630_isvgd': '#0288D1', 'dit630_isvgd': '#8E24AA'}
KERNEL_NAME = {'rbf': 'RBF belief', 'ak': 'Attentive-Kernel belief'}
TEXT, MUTED, SPINE = '#1A1A2E', '#555555', '#CCCCCC'

# (column, label, lower is better, number format)
RANK_METRICS = [
    ('E_truth', 'Ergodicity\nvs. GT', True, '{:.1f}'),
    ('E_belief', 'Ergodicity\nvs. belief', True, '{:.1f}'),
    ('belief_rmse', 'Belief RMSE\nvs. GT', True, '{:.3f}'),
    ('belief_corr', 'Belief corr.\nwith GT', False, '{:.3f}'),
    ('swept03', 'GT swept\n(r = 0.03)', False, '{:.3f}'),
    ('out_gt_frac', 'Path outside\nGT', True, '{:.2f}'),
    ('in_hi50_frac', 'Path in\ndense GT', False, '{:.2f}'),
]
# Opt-in preset `--known_target` (2026-12-01): with a known target density the belief IS the ground
# truth, so 'E_belief' duplicates 'E_truth' and the belief-quality columns are identical for every
# method; they are replaced by the ergodic error averaged over the rounds (anytime quality).
RANK_METRICS_KNOWN_TARGET = [
    ('E_truth', 'Ergodicity\nvs. GT', True, '{:.2f}'),
    ('E_truth_mean', 'Ergodicity vs. GT,\nmean over rounds', True, '{:.2f}'),
    ('swept03', 'GT swept\n(r = 0.03)', False, '{:.3f}'),
    ('out_gt_frac', 'Path outside\nGT', True, '{:.2f}'),
    ('in_hi50_frac', 'Path in\ndense GT', False, '{:.2f}'),
]
#: set by `--known_target`
KNOWN_TARGET = False
#: set by `--auto_ticks` (log ticks fitted to the data, e.g. for the 2D stress shapes)
AUTO_TICKS = False
# light = worst rank, dark = best rank
RANK_CMAP = LinearSegmentedColormap.from_list('rank', ['#F1F5FB', '#9EC1E8', '#1565C0', '#0A2F63'])


# --------------------------------------------------------------------------- data
class Data:
    """arr[kernel][metric] -> float array [method, shape, variant, round]."""

    def __init__(self, directory, db_path=None, only=None):
        with open(os.path.join(directory, 'metrics_all.csv'), newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        if only:
            rows = [r for r in rows if r['method'] in only]
        rows = [r for r in rows if r['kernel'] in KERNELS]
        self.shapes = sorted({r['shape'] for r in rows})
        self.n_var = max(int(r['variant']) for r in rows) + 1
        self.n_rounds = max(int(r['round']) for r in rows) + 1
        self.methods = [m for m in METHODS if any(r['method'] == m for r in rows)]
        si = {s: i for i, s in enumerate(self.shapes)}
        mi = {m: i for i, m in enumerate(self.methods)}
        cols = [c for c in rows[0] if c not in ('round', 'shape', 'kernel', 'method', 'variant')]
        shp = (len(self.methods), len(self.shapes), self.n_var, self.n_rounds)
        self.arr = {k: {c: np.full(shp, np.nan) for c in cols} for k in KERNELS}
        for r in rows:
            idx = (mi[r['method']], si[r['shape']], int(r['variant']), int(r['round']))
            for c in cols:
                v = r[c]
                self.arr[r['kernel']][c][idx] = float(v) if v not in ('', 'None') else np.nan
        # derived: ergodic error vs. GT averaged over the rounds so far (anytime quality)
        for k in KERNELS:
            e = self.arr[k]['E_truth']
            self.arr[k]['E_truth_mean'] = np.cumsum(e, axis=-1) / np.arange(1, self.n_rounds + 1)
        # coverage-reach columns come from the runs table
        db_path = db_path or os.path.join(directory, 'exploration_comparison.db')
        db = sqlite3.connect('file:' + os.path.abspath(db_path).replace(os.sep, '/') + '?mode=ro', uri=True)
        self.reach = {k: {c: np.full(shp[:3], np.nan) for c in
                          ('reached90', 'reached99', 'path_len_90', 'path_len_99', 'seconds')}
                      for k in KERNELS}
        for sh, k, m, v, *vals in db.execute(
                'select shape,kernel,method,variant,reached90,reached99,path_len_90,path_len_99,'
                'seconds from runs'):
            if m not in mi or k not in KERNELS:
                continue
            for c, x in zip(('reached90', 'reached99', 'path_len_90', 'path_len_99', 'seconds'),
                            vals):
                self.reach[k][c][mi[m], si[sh], v] = np.nan if x is None else x
        db.close()

    def final(self, k, c):
        return self.arr[k][c][..., -1]                      # [method, shape, variant]


def ranks(x, lower):
    """Rank over axis 0 (1 = best); ties are not averaged (continuous metrics)."""
    order = np.argsort(x if lower else -x, axis=0)
    return np.argsort(order, axis=0) + 1


def style(ax, grid=True):
    ax.set_facecolor('white')
    for s in ax.spines.values():
        s.set_color(SPINE)
    ax.tick_params(colors=MUTED, labelsize=8)
    if grid:
        ax.grid(alpha=0.2)


def plain_log_axis(axis, ticks):
    """Log axis with plain decimal tick labels instead of 10^n notation."""
    axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    axis.set_minor_locator(matplotlib.ticker.NullLocator())


def log_ticks(default, values):
    """Tick values of a log axis: `default` (3D / unknown-target value range) unless `--known_target`,
    then a 1-2-5 sequence spanning the plotted `values`."""
    if not (KNOWN_TARGET or AUTO_TICKS):
        return default
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return default
    lo, hi = np.floor(np.log10(v.min())), np.ceil(np.log10(v.max()))
    return [m * 10.0 ** e for e in np.arange(lo, hi + 1) for m in (1, 2, 5)
            if v.min() / 1.5 <= m * 10.0 ** e <= v.max() * 1.5]


def kernel_axes(w2, h, w1=None, h1=None, **kw):
    """One panel per shown kernel. (w2, h): figure size for the two default kernels (unchanged);
    (w1, h1): size for a single kernel (default 0.58 * w2, h)."""
    two = len(KERNELS) == 2
    size = (w2, h) if two else (w1 or 0.58 * w2, h1 or h)
    fig, axes = plt.subplots(1, len(KERNELS), figsize=size, facecolor='white', squeeze=False, **kw)
    return fig, axes[0]


#: optional headline above every figure (`--title`), e.g. which version of the benchmark it shows
HEADLINE = None


def save(fig, directory, name):
    path = os.path.join(directory, name)
    if HEADLINE:
        fig.text(0.5, 1.0, HEADLINE, ha='center', va='bottom', fontsize=15, fontweight='bold', color=TEXT)
    fig.savefig(path, dpi=140, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print('  saved', path)


def overall_order(d, k):
    """Methods sorted by mean rank over the rank metrics (best first) + that mean rank."""
    per_metric = np.array([ranks(d.final(k, c), low).mean(axis=(1, 2)) for c, _, low, _ in
                           RANK_METRICS])                   # [metric, method]
    overall = per_metric.mean(axis=0)
    return np.argsort(overall), per_metric, overall


# --------------------------------------------------------------------------- figures
def fig_scorecard(d, out):
    fig, axes = kernel_axes(17, 1.5 + 0.62 * len(d.methods))
    rows_csv = [['kernel', 'method', 'metric', 'mean_rank', 'mean_value']]
    for ax, k in zip(axes, KERNELS):
        order, per_metric, overall = overall_order(d, k)
        ncol = len(RANK_METRICS) + 1
        for ri, mi in enumerate(order):
            for ci in range(ncol):
                if ci < len(RANK_METRICS):
                    c, _, low, fmt = RANK_METRICS[ci]
                    rk = per_metric[ci, mi]
                    val = np.nanmean(d.final(k, c)[mi])
                    txt = f'{rk:.2f}\n{fmt.format(val)}'
                    rows_csv.append([k, d.methods[mi], c, f'{rk:.3f}', f'{val:.5f}'])
                else:
                    rk = overall[mi]
                    txt = f'{rk:.2f}\n#{ri + 1}'
                    rows_csv.append([k, d.methods[mi], 'overall', f'{rk:.3f}', ''])
                shade = (len(d.methods) - rk) / (len(d.methods) - 1)
                x0 = ci + (0.25 if ci == ncol - 1 else 0)
                ax.add_patch(plt.Rectangle((x0, ri), 0.94, 0.94, color=RANK_CMAP(shade), lw=0))
                ax.text(x0 + 0.47, ri + 0.47, txt, ha='center', va='center', fontsize=8.5,
                        color='white' if shade > 0.5 else TEXT,
                        fontweight='bold' if ci == ncol - 1 else 'normal', linespacing=1.3)
        ax.set_xlim(-0.05, ncol + 0.3)
        ax.set_ylim(len(d.methods), -0.05)
        ax.set_xticks([i + 0.47 for i in range(len(RANK_METRICS))] + [ncol - 1 + 0.72])
        ax.set_xticklabels([m[1] for m in RANK_METRICS] + ['Overall\nmean rank'], fontsize=8,
                           color=TEXT)
        ax.xaxis.tick_top()
        ax.set_yticks([i + 0.47 for i in range(len(d.methods))])
        ax.set_yticklabels([LABEL[d.methods[mi]] for mi in order], fontsize=9.5, color=TEXT)
        for lab, mi in zip(ax.get_yticklabels(), order):
            lab.set_color(COLOR[d.methods[mi]])
            lab.set_fontweight('bold')
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(KERNEL_NAME[k], fontsize=11, color=TEXT, pad=38)
    note = ('\nKnown target density (belief = ground truth): the belief-quality columns are omitted.'
            if KNOWN_TARGET else '')
    fig.suptitle(f'Rank scorecard after round {d.n_rounds}: mean rank among the {len(d.methods)} methods (1 = best), '
                 'top number; mean metric value below.\nRanks are formed per (shape, variant) with '
                 f'the same seed, then averaged over {len(d.shapes)} shapes × {d.n_var} variants.' + note,
                 fontsize=10, color=MUTED, y=0.0, va='top')
    fig.tight_layout()
    save(fig, out, '01_rank_scorecard.png')
    with open(os.path.join(out, 'ranking.csv'), 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows(rows_csv)


def fig_winrate(d, out):
    cmap = LinearSegmentedColormap.from_list('wr', ['#E65100', '#F7F7F7', '#1565C0'])
    fig, axes = kernel_axes(12.5, 5.2, w1=0.72 * len(d.methods) + 1.8, h1=0.55 * len(d.methods) + 1.2)
    for ax, k in zip(axes, KERNELS):
        order = overall_order(d, k)[0]
        E = d.final(k, 'E_truth').reshape(len(d.methods), -1)
        n = len(order)
        W = np.full((n, n), np.nan)
        for i, a in enumerate(order):
            for j, b in enumerate(order):
                if i != j:
                    W[i, j] = np.mean(E[a] < E[b])
        ax.imshow(W, cmap=cmap, norm=TwoSlopeNorm(0.5, 0, 1))
        for i in range(n):
            for j in range(n):
                if i == j:
                    ax.text(j, i, '–', ha='center', va='center', color=MUTED)
                else:
                    ax.text(j, i, f'{100 * W[i, j]:.0f} %', ha='center', va='center', fontsize=10,
                            color='white' if abs(W[i, j] - 0.5) > 0.3 else TEXT,
                            fontweight='bold' if W[i, j] > 0.5 else 'normal')
        ax.set_xticks(range(n))
        ax.set_xticklabels([SHORT[d.methods[m]] for m in order], fontsize=9, color=TEXT,
                           rotation=20)
        ax.set_yticks(range(n))
        ax.set_yticklabels([SHORT[d.methods[m]] for m in order], fontsize=9, color=TEXT)
        ax.set_xlabel('… beaten by column', fontsize=9, color=MUTED)
        ax.set_ylabel('Row method wins against …', fontsize=9, color=MUTED)
        ax.set_title(KERNEL_NAME[k], fontsize=11, color=TEXT)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f'Head-to-head on final ergodicity vs. GT: share of the {len(d.shapes) * d.n_var} paired runs '
                 '(same shape + seed) in which the row method has the LOWER error\n'
                 '50 % = coin flip; blue = row wins, orange = row loses', fontsize=10,
                 color=MUTED, y=0.0, va='top')
    fig.tight_layout()
    save(fig, out, '02_winrate_matrix.png')


def fig_dots(d, out):
    panels = [('E_truth', 'Ergodicity vs. GT ↓ (log)', True), ('E_belief', 'Ergodicity vs. belief ↓ (log)', True),
              ('belief_rmse', 'Belief RMSE vs. GT ↓', False), ('belief_corr', 'Belief corr. with GT ↑', False),
              ('out_gt_frac', 'Path outside GT support ↓', False),
              ('in_hi50_frac', 'Path in dense GT (≥ 0.5) ↑', False)]
    if KNOWN_TARGET:
        panels = [('E_truth', 'Ergodicity vs. GT ↓ (log)', True),
                  ('E_truth_mean', 'Ergodicity vs. GT, mean over rounds ↓ (log)', True),
                  ('swept03', 'GT swept (r = 0.03) ↑', False),
                  ('out_gt_frac', 'Path outside GT support ↓', False),
                  ('in_hi50_frac', 'Path in dense GT (≥ 0.5) ↑', False),
                  ('path_len', 'Total path length', False)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), facecolor='white')
    order = overall_order(d, KERNELS[-1])[0]
    ypos = {m: i for i, m in enumerate(order)}
    two = len(KERNELS) == 2
    for ax, (c, title, log) in zip(axes.flat, panels):
        style(ax)
        means = []
        for k, mk, fill in (('rbf', 'o', True), ('ak', 'D', False)):
            if k not in KERNELS:
                continue
            for mi in range(len(d.methods)):
                sm = np.nanmean(d.final(k, c)[mi], axis=1)          # per-shape variant mean
                mean, ci = sm.mean(), 1.96 * sm.std() / np.sqrt(len(sm))
                means.append(mean)
                col = COLOR[d.methods[mi]]
                y = ypos[mi] + ((-0.17 if k == 'rbf' else 0.17) if two else 0.0)
                ax.errorbar(mean, y, xerr=ci, fmt=mk, color=col, ms=7, lw=1.6, capsize=3,
                            mfc=col if fill else 'white', mew=1.8)
        if log:
            ax.set_xscale('log')
            plain_log_axis(ax.xaxis, log_ticks([4, 6, 10, 15, 25, 40], means))
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([SHORT[d.methods[m]] for m in order], fontsize=9, color=TEXT)
        ax.set_ylim(len(order) - 0.4, -0.6)
        ax.set_title(title, fontsize=10, color=TEXT)
    if two:
        h = [plt.Line2D([], [], marker='o', color=MUTED, ls='', mfc=MUTED, ms=7, label='RBF belief'),
             plt.Line2D([], [], marker='D', color=MUTED, ls='', mfc='white', mew=1.8, ms=7,
                        label='Attentive-Kernel belief')]
        fig.legend(handles=h, loc='lower center', ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f'Final metrics after round {d.n_rounds} (mean over {len(d.shapes)} shapes, whiskers: 95 % CI '
                 f'over shapes); methods ordered by overall rank under the {KSHORT[KERNELS[-1]]} belief',
                 fontsize=11, color=TEXT)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    save(fig, out, '03_final_metrics_dots.png')


def fig_per_shape(d, out):
    cmap = LinearSegmentedColormap.from_list('rel', ['#0A2F63', '#1565C0', '#9EC1E8', '#F1F5FB'])
    fig, axes = kernel_axes(13.5, 0.34 * len(d.shapes) + 2.6, w1=0.6 * len(d.methods) + 3.0, sharey=True)
    for ax, k in zip(axes, KERNELS):
        E = np.nanmean(d.final(k, 'E_truth'), axis=2)               # [method, shape]
        rel = E / E.min(axis=0, keepdims=True)
        rk = ranks(E, True)
        order = overall_order(d, k)[0]
        im = ax.imshow(rel[order].T, cmap=cmap, norm=LogNorm(1, 3), aspect='auto')
        for si in range(len(d.shapes)):
            for j, mi in enumerate(order):
                win = rk[mi, si] == 1
                ax.text(j, si, f'{rk[mi, si]}', ha='center', va='center', fontsize=8.5,
                        color='white' if rel[mi, si] < 1.5 else TEXT,
                        fontweight='bold' if win else 'normal')
                if win:
                    ax.add_patch(plt.Rectangle((j - 0.5, si - 0.5), 1, 1, fill=False, ec='#00C853',
                                               lw=2))
        wins = [(rk[mi] == 1).sum() for mi in order]
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([f'{SHORT[d.methods[mi]]}\n{w} wins' for mi, w in zip(order, wins)],
                           fontsize=8.5, color=TEXT)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(d.shapes)))
        ax.set_yticklabels(d.shapes, fontsize=8, color=TEXT)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(KERNEL_NAME[k], fontsize=11, color=TEXT, pad=42)
    cb = fig.colorbar(im, ax=axes, orientation='horizontal', fraction=0.025, pad=0.03, aspect=45)
    plain_log_axis(cb.ax.xaxis, [1, 1.25, 1.5, 2, 3])
    cb.set_label('final ergodicity vs. GT relative to the best method on this shape '
                 '(1 = best, ≥ 3 = capped)', fontsize=8.5, color=MUTED)
    cb.ax.tick_params(labelsize=8, colors=MUTED)
    fig.suptitle(f'Winner per shape: numbers are ranks (1 = best, green frame), mean over {d.n_var} variants',
                 fontsize=10, color=MUTED, y=1.02)
    save(fig, out, '04_per_shape_heatmap.png')


def fig_rank_rounds(d, out):
    fig, axes = kernel_axes(13, 4.8, sharey=True)
    for ax, k in zip(axes, KERNELS):
        style(ax)
        E = d.arr[k]['E_truth']                                     # [m, s, v, r]
        mean_rank = np.array([ranks(E[..., r], True).mean(axis=(1, 2))
                              for r in range(d.n_rounds)])          # [round, method]
        ends = mean_rank[-1].copy()
        label_y = ends.copy()
        srt = np.argsort(ends)                                # push labels apart (min. 0.17)
        for a, b in zip(srt[:-1], srt[1:]):
            label_y[b] = max(label_y[b], label_y[a] + 0.17)
        for mi, m in enumerate(d.methods):
            ax.plot(range(1, d.n_rounds + 1), mean_rank[:, mi], color=COLOR[m], lw=2.6,
                    marker='o', ms=7, mec='white', mew=1.5)
            ax.text(d.n_rounds + 0.15, label_y[mi], f'{SHORT[m]} ({ends[mi]:.2f})', color=COLOR[m],
                    fontsize=9, va='center', fontweight='bold')
        ax.set_xlim(0.8, d.n_rounds + 1.5)
        ax.set_xticks(range(1, d.n_rounds + 1))
        ax.set_ylim(len(d.methods) + 0.3, 0.7)
        ax.set_yticks(range(1, len(d.methods) + 1))
        ax.set_xlabel('exploration round', fontsize=9, color=MUTED)
        ax.set_title(KERNEL_NAME[k], fontsize=11, color=TEXT)
    axes[0].set_ylabel('mean rank in ergodicity vs. GT (1 = best)', fontsize=9, color=MUTED)
    fig.suptitle('Ranking over the mission: ergodicity of the path driven so far vs. ground truth',
                 fontsize=11, color=TEXT)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save(fig, out, '05_rank_over_rounds.png')


def fig_efficiency(d, out):
    fig, axes = plt.subplots(1, 3, figsize=(16 + 0.25 * len(d.methods), 4.8), facecolor='white',
                             gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    two = len(KERNELS) == 2
    w = 0.38 if two else 0.7
    bars = ((-w / 2, 'rbf'), (w / 2, 'ak')) if two else ((0.0, KERNELS[0]),)
    for ax, thr in zip(axes[:2], ('90', '99')):
        style(ax)
        for mi, m in enumerate(d.methods):
            for off, k in bars:
                reach = d.reach[k]['reached' + thr][mi]
                length = d.reach[k]['path_len_' + thr][mi]            # NaN if not reached
                sm = np.nanmean(length.reshape(-1))
                ax.bar(mi + off, sm, w * 0.92, color=COLOR[m], alpha=1.0 if k == 'rbf' else 0.55,
                       hatch=None if k == 'rbf' else '//', ec='white')
                ax.text(mi + off, sm + 0.3, f'{100 * np.nanmean(reach):.0f}%', ha='center',
                        fontsize=7.5, color=MUTED)
        ax.set_xticks(range(len(d.methods)))
        many = len(d.methods) > 12                          # 2D method set: labels would overlap
        ax.set_xticklabels([SHORT[m] if many else SHORT[m].replace('Random walk', 'Random\nwalk')
                            for m in d.methods], fontsize=8.5, color=TEXT,
                           rotation=35 if many else 0, ha='right' if many else 'center')
        ax.set_ylim(0, 29)
        ax.set_ylabel('path length until reached (mean over runs that reach it)', fontsize=8,
                      color=MUTED)
        ax.set_title(f'Path length until {thr} % of GT mass is swept (r = 0.06)', fontsize=10,
                     color=TEXT)
    axes[0].text(0.01, 0.99, ('solid = RBF, hatched = AK; ' if two else '') + 'labels: share of runs reaching the level',
                 transform=axes[0].transAxes, fontsize=7.5, color=MUTED, va='top')
    ax = axes[2]
    style(ax)
    kl = KERNELS[-1]
    means = []
    for mi, m in enumerate(d.methods):
        for k, mk, fill in (('rbf', 'o', True), ('ak', 'D', False)):
            if k not in KERNELS:
                continue
            pl = np.nanmean(d.final(k, 'path_len')[mi], axis=1)
            e = np.nanmean(d.final(k, 'E_truth')[mi], axis=1)
            means.append(e.mean())
            ax.errorbar(pl.mean(), e.mean(), xerr=1.96 * pl.std() / np.sqrt(len(pl)),
                        yerr=1.96 * e.std() / np.sqrt(len(e)), fmt=mk, color=COLOR[m], ms=9,
                        mfc=COLOR[m] if fill else 'white', mew=1.8, capsize=3, lw=1.4)
        ax.annotate(SHORT[m], (np.nanmean(d.final(kl, 'path_len')[mi]),
                               np.nanmean(d.final(kl, 'E_truth')[mi])), xytext=(10, {'dit630': 14, 'unet630': -16, 'old500': -10}.get(m, 6)),
                    textcoords='offset points', fontsize=9, color=COLOR[m], fontweight='bold')
    ax.set_yscale('log')
    plain_log_axis(ax.yaxis, log_ticks([4, 6, 10, 15, 25, 40], means))
    ax.set_xlabel(f'total path length after round {d.n_rounds}', fontsize=9, color=MUTED)
    ax.set_ylabel('final ergodicity vs. GT ↓ (log)', fontsize=9, color=MUTED)
    ax.set_title('Quality vs. path length (bottom-left = best)', fontsize=10, color=TEXT)
    if two:
        h = [plt.Line2D([], [], marker='o', color=MUTED, ls='', ms=7, label='RBF'),
             plt.Line2D([], [], marker='D', color=MUTED, ls='', mfc='white', mew=1.8, ms=7,
                        label='AK')]
        ax.legend(handles=h, frameon=False, fontsize=8.5, loc='lower right')
    fig.tight_layout()
    save(fig, out, '06_efficiency.png')


def fig_distributions(d, out):
    panels = [('E_truth', 'Final ergodicity vs. GT ↓ (log)', True),
              ('belief_rmse', 'Final belief RMSE vs. GT ↓', False)]
    if KNOWN_TARGET:
        panels = [panels[0], ('E_truth_mean', 'Ergodicity vs. GT, mean over rounds ↓ (log)', True)]
    fig, axes = plt.subplots(len(KERNELS), 2, figsize=(13, 4 * len(KERNELS)), facecolor='white', squeeze=False)
    rng = np.random.default_rng(0)
    order = overall_order(d, KERNELS[-1])[0]
    for i, k in enumerate(KERNELS):
        for j, (c, title, log) in enumerate(panels):
            ax = axes[i, j]
            style(ax)
            for pos, mi in enumerate(order):
                v = d.final(k, c)[mi].reshape(-1)
                col = COLOR[d.methods[mi]]
                ax.scatter(pos + rng.uniform(-0.3, 0.3, len(v)), v, s=7, color=col, alpha=0.35,
                           lw=0)
                bp = ax.boxplot(v, positions=[pos], widths=0.55, showfliers=False,
                                patch_artist=True, medianprops=dict(color=TEXT, lw=2),
                                whiskerprops=dict(color=col), capprops=dict(color=col),
                                boxprops=dict(edgecolor=col, facecolor='none', lw=1.6))
            if log:
                ax.set_yscale('log')
                plain_log_axis(ax.yaxis, log_ticks([0.6, 1, 2, 4, 10, 20, 50, 100], d.final(k, c)))
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels([SHORT[d.methods[m]] for m in order], fontsize=9, color=TEXT)
            ax.set_title(f'{title} – {KERNEL_NAME[k]}', fontsize=10, color=TEXT)
    fig.suptitle(f'Every dot is one run ({len(d.shapes)} shapes × {d.n_var} variants); box: quartiles, line: median',
                 fontsize=11, color=TEXT)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, out, '07_distributions.png')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 'plots', 'exploration_comparison'),
                   help='Folder with metrics_all.csv (the `extended` sub-folder for the full method set).')
    p.add_argument('--db', default=None,
                   help='Comparison DB (default: exploration_comparison.db in --dir or its parent).')
    p.add_argument('--methods', default=None,
                   help='Comma-separated subset to show (default: every method found).')
    p.add_argument('--title', default=None,
                   help='Headline written above every figure (which version of the benchmark it shows).')
    p.add_argument('--only_scorecard', action='store_true', help='Only redraw 01_rank_scorecard.png (and ranking.csv).')
    p.add_argument('--kernels', default=None,
                   help="Opt-in: comma-separated belief kernels to show (default: 'rbf,ak'); e.g. 'rbf' for a "
                        'benchmark with a known target density, which only runs with the RBF belief.')
    p.add_argument('--known_target', action='store_true',
                   help="Opt-in: runs with --condition ground_truth (belief = GT). Ranks the known-target metric "
                        "set (belief-quality columns dropped, ergodicity averaged over rounds added), "
                        "log ticks fitted to the data; implies --kernels rbf unless --kernels is given.")
    p.add_argument('--auto_ticks', action='store_true',
                   help='Opt-in: log-axis ticks fitted to the data instead of the fixed 3D value range.')
    a = p.parse_args()
    global HEADLINE, KERNELS, KNOWN_TARGET, RANK_METRICS, AUTO_TICKS
    HEADLINE = a.title
    AUTO_TICKS = a.auto_ticks
    if a.known_target:
        KNOWN_TARGET = True
        RANK_METRICS = RANK_METRICS_KNOWN_TARGET
        KERNELS = ('rbf',)
        KERNEL_NAME['rbf'] = 'Known target density'
    if a.kernels:
        KERNELS = tuple(a.kernels.split(','))
    out = os.path.join(a.dir, 'summary')
    os.makedirs(out, exist_ok=True)
    db = a.db
    if db is None:
        for cand in (os.path.join(a.dir, 'exploration_comparison.db'),
                     os.path.join(os.path.dirname(a.dir), 'exploration_comparison.db')):
            if os.path.isfile(cand):
                db = cand
                break
    d = Data(a.dir, db, only=a.methods.split(',') if a.methods else None)
    print(f'{len(d.methods)} methods, {len(d.shapes)} shapes, {d.n_var} variants, '
          f'{d.n_rounds} rounds')
    fig_scorecard(d, out)
    if a.only_scorecard:
        return
    fig_winrate(d, out)
    fig_dots(d, out)
    fig_per_shape(d, out)
    fig_rank_rounds(d, out)
    fig_efficiency(d, out)
    fig_distributions(d, out)


if __name__ == '__main__':
    main()
