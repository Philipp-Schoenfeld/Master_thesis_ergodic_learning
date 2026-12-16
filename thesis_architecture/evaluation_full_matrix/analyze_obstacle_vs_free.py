#!/usr/bin/env python3
r"""
analyze_obstacle_vs_free.py
===========================
Evaluation of the active-sensing benchmark WITH obstacles (dice6) and joint figures that show both
benchmarks (with / without obstacles) side by side. Reads only the two `metrics_all.csv` tables
(no torch, no DB); the 10 methods present in both runs are paired by (shape, variant, kernel).

Figures (--out_dir, default <obstacle dir>/comparison):
  01_curves_free_vs_obstacle   per-round mean curves, dashed = without, solid = with obstacles
  02_pareto_shift              final E vs GT / GT mass swept: arrow from "without" to "with" per method
  03_rank_shift                mean rank over the 10 shared methods, without vs. with obstacles
  04_per_shape_delta           final E vs GT: with - without, per shape x method
  05_scatter_per_shape         per-shape final E vs GT, without (x) vs. with (y) obstacles
  06_obstacle_diagnostics      safety: fallback rate, violation before clearing, extra path length,
                               time inside the obstacle belt of the unconstrained alternative
  07_obstacle_only_ranking     rank scorecard of all 13 methods in the obstacle benchmark (own plot of
                               mean rank per kernel and round)
  tables: comparison_table.csv, rank_shift.csv

    python analyze_obstacle_vs_free.py
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

from plot_exploration_summary import (COLOR, KERNEL_NAME, LABEL, METHODS, MUTED,   # noqa: E402
                                      SHORT, SPINE, TEXT, ranks)

HERE = os.path.dirname(os.path.abspath(__file__))
OBST_DIR = os.path.join(HERE, 'plots', 'exploration_comparison_obstacles_dice6_r0.08')
FREE_CSV = os.path.join(HERE, 'plots', 'exploration_comparison', 'extended', 'metrics_all.csv')
KERNELS = ('rbf', 'ak')
SKIP = {'variant', 'round', 'shape', 'kernel', 'method'}


def load(path):
    """Return dict: (method, kernel, metric) -> array [shape, variant, round]; plus shape list."""
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    shapes = sorted({r['shape'] for r in rows})
    n_var = max(int(r['variant']) for r in rows) + 1
    n_rnd = max(int(r['round']) for r in rows) + 1
    cols = [c for c in rows[0] if c not in SKIP]
    si = {s: i for i, s in enumerate(shapes)}
    out = {}
    for r in rows:
        for c in cols:
            key = (r['method'], r['kernel'], c)
            if key not in out:
                out[key] = np.full((len(shapes), n_var, n_rnd), np.nan)
            v = r[c]
            out[key][si[r['shape']], int(r['variant']), int(r['round'])] = (
                float(v) if v not in ('', 'None') else np.nan)
    methods = [m for m in METHODS if any(k[0] == m for k in out)]
    return out, shapes, methods


def style(ax, grid=True):
    ax.set_facecolor('white')
    for s in ax.spines.values():
        s.set_color(SPINE)
    ax.tick_params(colors=MUTED, labelsize=8)
    if grid:
        ax.grid(alpha=0.2)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def save(fig, d, name):
    fig.savefig(os.path.join(d, name + '.png'), dpi=150, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


def shape_mean(a):
    """[shape, variant, round] -> [shape, round] (variants averaged first)."""
    return np.nanmean(a, axis=1)


def boot_ci(x, n=2000, seed=0):
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


# --------------------------------------------------------------------------- figures
def fig_curves(O, F, shared, d):
    mets = (('E_truth', 'Ergodicity vs. GT (lower better)'),
            ('swept06', 'GT mass within 0.06 of path (higher better)'),
            ('belief_rmse', 'Belief RMSE vs. GT (lower better)'))
    fig, axs = plt.subplots(2, 3, figsize=(17, 8))
    for i, k in enumerate(KERNELS):
        for j, (c, t) in enumerate(mets):
            ax = axs[i, j]
            for m in shared:
                for D, ls, lw in ((F, '--', 1.4), (O, '-', 2.0)):
                    y = shape_mean(D[(m, k, c)])
                    ax.plot(np.nanmean(y, 0), ls, color=COLOR[m], lw=lw, alpha=0.9)
            ax.set_title(f'{t}\n{KERNEL_NAME[k]}', fontsize=9)
            ax.set_xlabel('round')
            ax.set_xticks(range(5))
            style(ax)
    handles = [plt.Line2D([], [], color=COLOR[m], lw=2, label=LABEL[m]) for m in shared]
    handles += [plt.Line2D([], [], color='k', ls='--', label='without obstacles'),
                plt.Line2D([], [], color='k', ls='-', label='with obstacles (dice6)')]
    fig.legend(handles=handles, loc='lower center', ncol=6, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle('Mean over heldout shapes, path driven so far: without (dashed) vs. with obstacles (solid)',
                 color=TEXT, fontsize=11)
    fig.tight_layout()
    save(fig, d, '01_curves_free_vs_obstacle')


def fig_pareto(O, F, shared, extra, d):
    """Top row: all methods (log x). Bottom row: zoom on the strong methods (random walk / best ray off-scale)."""
    fig, axs = plt.subplots(2, 2, figsize=(14, 11))
    zoom_skip = {'rw', 'linray'}
    for row in range(2):
        for ax, k in zip(axs[row], KERNELS):
            pts = []
            for m in shared + extra:
                xo, yo = (np.nanmean(O[(m, k, 'E_truth')][:, :, -1]), np.nanmean(O[(m, k, 'swept06')][:, :, -1]))
                if m in shared:
                    xf, yf = (np.nanmean(F[(m, k, 'E_truth')][:, :, -1]), np.nanmean(F[(m, k, 'swept06')][:, :, -1]))
                    if row == 1 and m in zoom_skip:
                        continue
                    ax.annotate('', xy=(xo, yo), xytext=(xf, yf),
                                arrowprops=dict(arrowstyle='->', color=COLOR[m], lw=1.6, alpha=0.9))
                    ax.scatter([xf], [yf], s=30, facecolor='white', edgecolor=COLOR[m], zorder=3)
                    ax.scatter([xo], [yo], s=44, color=COLOR[m], zorder=3)
                    pts += [(xf, yf), (xo, yo)]
                else:
                    ax.scatter([xo], [yo], s=44, marker='D', color=COLOR[m], zorder=3)
                    pts.append((xo, yo))
            ax.set_xlabel('final ergodicity vs. GT (lower is better, left is better)')
            ax.set_ylabel('final GT mass within 0.06 of path (higher is better)')
            if row == 0:
                ax.set_xscale('log')
                ax.set_title(f'{KERNEL_NAME[k]} - all methods', fontsize=10, color=TEXT)
            else:
                px = np.array(pts)
                ax.set_xlim(px[:, 0].min() - 0.4, px[:, 0].max() + 0.4)
                ax.set_ylim(px[:, 1].min() - 0.01, px[:, 1].max() + 0.01)
                ax.set_title(f'{KERNEL_NAME[k]} - zoom (random walk and best ray off-scale)', fontsize=10, color=TEXT)
            style(ax)
    handles = [plt.Line2D([], [], marker='o', ls='', color=COLOR[m], label=LABEL[m]) for m in shared]
    handles += [plt.Line2D([], [], marker='D', ls='', color=COLOR[m], label=LABEL[m] + ' (obstacles only)')
                for m in extra]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle('Shift caused by obstacles: hollow = without, filled = with obstacles (arrow = change)',
                 color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, d, '02_pareto_shift')


def mean_rank(D, shared, k, metric, lower, rnd=-1):
    x = np.stack([shape_mean(D[(m, k, metric)])[:, rnd] for m in shared])    # [method, shape]
    return ranks(x, lower).mean(1)


def fig_rank_shift(O, F, shared, d):
    metrics = (('E_truth', 'Ergodicity vs. GT', True), ('swept06', 'GT swept (r = 0.06)', False),
               ('belief_rmse', 'Belief RMSE', True))
    rows = []
    fig, axs = plt.subplots(len(metrics), 2, figsize=(13, 3.3 * len(metrics)))
    for i, (c, t, lower) in enumerate(metrics):
        for j, k in enumerate(KERNELS):
            rf, ro = mean_rank(F, shared, k, c, lower), mean_rank(O, shared, k, c, lower)
            order = np.argsort(ro)
            ax = axs[i, j]
            for r, idx in enumerate(order):
                m = shared[idx]
                ax.plot([rf[idx], ro[idx]], [r, r], color=COLOR[m], lw=2, alpha=0.7)
                ax.scatter(rf[idx], r, s=32, facecolor='white', edgecolor=COLOR[m], zorder=3)
                ax.scatter(ro[idx], r, s=42, color=COLOR[m], zorder=3)
                rows.append(dict(metric=c, kernel=k, method=m, rank_free=rf[idx], rank_obst=ro[idx]))
            ax.set_yticks(range(len(shared)))
            ax.set_yticklabels([SHORT[shared[idx]] for idx in order], fontsize=8)
            ax.invert_yaxis()
            ax.set_xlabel('mean rank among the 10 shared methods (1 = best)')
            ax.set_title(f'{t}, {KERNEL_NAME[k]}', fontsize=9)
            style(ax)
    fig.suptitle('Final-round rank shift (hollow = without, filled = with obstacles; sorted by rank with obstacles)',
                 color=TEXT, fontsize=11)
    fig.tight_layout()
    save(fig, d, '03_rank_shift')
    with open(os.path.join(d, 'rank_shift.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fig_per_shape(O, F, shapes, shared, d):
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, k in zip(axs, KERNELS):
        M = np.stack([shape_mean(O[(m, k, 'E_truth')])[:, -1] - shape_mean(F[(m, k, 'E_truth')])[:, -1]
                      for m in shared], axis=1)      # [shape, method]
        lim = np.nanpercentile(np.abs(M[:, [i for i, m in enumerate(shared) if m != 'rw']]), 98)
        im = ax.imshow(M.T, cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto')
        ax.set_xticks(range(len(shapes)))
        ax.set_xticklabels(shapes, rotation=90, fontsize=7)
        ax.set_yticks(range(len(shared)))
        ax.set_yticklabels([SHORT[m] for m in shared], fontsize=8)
        ax.set_title(f'Δ final E vs. GT (with − without), {KERNEL_NAME[k]}\nblue = better with obstacles (colour scale set by the methods except random walk)',
                     fontsize=9, color=TEXT)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    save(fig, d, '04_per_shape_delta')


def fig_scatter(O, F, shapes, shared, d):
    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    for ax, k in zip(axs, KERNELS):
        hi = 0
        for m in shared:
            x = shape_mean(F[(m, k, 'E_truth')])[:, -1]
            y = shape_mean(O[(m, k, 'E_truth')])[:, -1]
            ax.scatter(x, y, s=16, alpha=0.65, color=COLOR[m], label=SHORT[m])
            hi = max(hi, np.nanmax(x), np.nanmax(y))
        ax.plot([1, hi], [1, hi], color='#888', lw=1)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('final E vs. GT without obstacles')
        ax.set_ylabel('final E vs. GT with obstacles')
        ax.set_title(f'{KERNEL_NAME[k]} (each dot = one shape; below diagonal = better with obstacles)',
                     fontsize=9, color=TEXT)
        style(ax)
    axs[1].legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, d, '05_scatter_per_shape')


def fig_diagnostics(O, methods, d):
    svgd = [m for m in methods if not np.isnan(O[(m, 'rbf', 'obs_fallback')]).all()]
    fig, axs = plt.subplots(2, 2, figsize=(14, 8))
    # fallback rate / violation before clearing (SVGD methods only)
    for ax, c, t in ((axs[0, 0], 'obs_fallback', 'Share of rounds needing the arc fallback (%)'),
                     (axs[0, 1], 'obs_viol_ref', 'Mean violation of the chosen candidate before clearing (inflated radius)')):
        xs = np.arange(len(svgd))
        for off, k in ((-0.2, 'rbf'), (0.2, 'ak')):
            v = [np.nanmean(O[(m, k, c)][:, :, 1:]) * (100 if c == 'obs_fallback' else 1) for m in svgd]
            ax.bar(xs + off, v, 0.4, color=[COLOR[m] for m in svgd],
                   alpha=0.95 if k == 'rbf' else 0.55, edgecolor='white')
        ax.set_xticks(xs)
        ax.set_xticklabels([SHORT[m] for m in svgd], rotation=45, ha='right', fontsize=8)
        ax.set_title(t + '\n(solid = RBF, pale = AK; rounds 1-4)', fontsize=9, color=TEXT)
        style(ax)
    # coverage with obstacles: full GT vs. GT restricted to the free area
    ax = axs[1, 0]
    xs = np.arange(len(methods))
    w = 0.4
    for off, c, al in ((-w / 2, 'swept06', 0.95), (w / 2, 'swept06_free', 0.5)):
        v = [np.nanmean([np.nanmean(O[(m, k, c)][:, :, -1]) for k in KERNELS]) for m in methods]
        ax.bar(xs + off, v, w, color=[COLOR[m] for m in methods], alpha=al, edgecolor='white')
    ax.set_ylim(0.55, 1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([SHORT[m] for m in methods], rotation=45, ha='right', fontsize=8)
    ax.set_title('Final GT mass within 0.06 of path, with obstacles\n'
                 '(dark = full GT, pale = GT outside the obstacles; all 4550 missions collision-free)',
                 fontsize=9, color=TEXT)
    style(ax)
    # cost: final path length
    ax = axs[1, 1]
    xs = np.arange(len(methods))
    for off, k in ((-0.2, 'rbf'), (0.2, 'ak')):
        v = [np.nanmean(O[(m, k, 'path_len')][:, :, -1]) for m in methods]
        ax.bar(xs + off, v, 0.4, color=[COLOR[m] for m in methods],
               alpha=0.95 if k == 'rbf' else 0.55, edgecolor='white')
    ax.set_xticks(xs)
    ax.set_xticklabels([SHORT[m] for m in methods], rotation=45, ha='right', fontsize=8)
    ax.set_title('Final path length driven (solid = RBF, pale = AK)', fontsize=9, color=TEXT)
    style(ax)
    fig.tight_layout()
    save(fig, d, '06_obstacle_diagnostics')


def fig_obstacle_rank_rounds(O, methods, d):
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, k in zip(axs, KERNELS):
        x = np.stack([shape_mean(O[(m, k, 'E_truth')]) for m in methods])   # [m, shape, round]
        r = np.stack([ranks(x[..., t], True).mean(1) for t in range(x.shape[-1])], axis=1)
        for i, m in enumerate(methods):
            ax.plot(r[i], '-o', color=COLOR[m], lw=1.8, ms=4, label=LABEL[m])
        ax.invert_yaxis()
        ax.set_xticks(range(x.shape[-1]))
        ax.set_xlabel('round')
        ax.set_ylabel('mean rank of E vs. GT (1 = best), 13 methods')
        ax.set_title(KERNEL_NAME[k], fontsize=10, color=TEXT)
        style(ax)
    axs[1].legend(fontsize=7, loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.tight_layout()
    save(fig, d, '07_obstacle_only_ranking')


def table(O, F, shared, extra, d):
    rows = []
    for k in KERNELS:
        for m in shared + extra:
            for c in ('E_truth', 'swept06', 'belief_rmse', 'path_len'):
                o = shape_mean(O[(m, k, c)])[:, -1]
                row = dict(kernel=k, method=m, metric=c, with_obstacles=np.nanmean(o))
                if m in shared:
                    f = shape_mean(F[(m, k, c)])[:, -1]
                    lo, hi = boot_ci(o - f)
                    row.update(without_obstacles=np.nanmean(f), delta=np.nanmean(o - f), ci_lo=lo, ci_hi=hi)
                rows.append(row)
    with open(os.path.join(d, 'comparison_table.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['kernel', 'method', 'metric', 'without_obstacles',
                                          'with_obstacles', 'delta', 'ci_lo', 'ci_hi'])
        w.writeheader()
        w.writerows(rows)
    print('wrote comparison_table.csv')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--obst_csv', default=os.path.join(OBST_DIR, 'extended', 'metrics_all.csv'))
    p.add_argument('--free_csv', default=FREE_CSV)
    p.add_argument('--out_dir', default=os.path.join(OBST_DIR, 'comparison'))
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    O, shapes, om = load(a.obst_csv)
    F, fshapes, fm = load(a.free_csv)
    assert shapes == fshapes, 'shape sets differ'
    shared = [m for m in om if m in fm]
    extra = [m for m in om if m not in fm]
    print('shared', shared, 'obstacle-only', extra)
    fig_curves(O, F, shared, a.out_dir)
    fig_pareto(O, F, shared, extra, a.out_dir)
    fig_rank_shift(O, F, shared, a.out_dir)
    fig_per_shape(O, F, shapes, shared, a.out_dir)
    fig_scatter(O, F, shapes, shared, a.out_dir)
    fig_diagnostics(O, om, a.out_dir)
    fig_obstacle_rank_rounds(O, om, a.out_dir)
    table(O, F, shared, extra, a.out_dir)


if __name__ == '__main__':
    main()
