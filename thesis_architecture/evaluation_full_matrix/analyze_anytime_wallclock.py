#!/usr/bin/env python3
r"""
analyze_anytime_wallclock.py
============================
Anytime view of the active-sensing iteration sweep: mission quality against the COMPUTE spent on planning,
not against the iteration count. A learned init costs a network forward pass per round (unet630 ~1.5 s for
8 candidates on an RTX 3090) that the rays get for free (~2 ms); the iteration axis hides that cost.

Inputs (local, read-only):
  results/convergence_tests_main/sweep.db         missions of method@k (k = 0 .. 1000 TSVEC / Adam iterations,
                                                  25 validation shapes x 3 variants, AK belief, 5 rounds)
  results/timing_tests_cluster_rtx3090/timing_components.csv
                                                  calibrated per-round costs on one GPU type: init (8 candidates)
                                                  and seconds per solver iteration (8 candidates). The per-round
                                                  times stored in sweep.db come from mixed GPUs and are only
                                                  reported for reference.

Cost model per planning round: t(method@k) = t_init(method, 8 candidates) + k * t_iter(refiner, 8 candidates).

Output (results/anytime_wallclock/):
  anytime.csv      per method@k: compute per round, geometric-mean E_truth ratio vs. lintsvec@1000 with a
                   bootstrap interval over shapes, win rate
  equal_compute.csv  per method@k: E_truth ratio vs. lintsvec at the SAME compute (lintsvec's curve interpolated
                   in log compute, paired per mission)
  fig_anytime.png

    python analyze_anytime_wallclock.py
"""
import argparse
import os
import sqlite3

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(_here, 'results')
TEXT, MUTED = '#1A1A2E', '#555'
COLOR = {'lintsvec': '#1565C0', 'linadam': '#64b5f6', 'unet630': '#00C853', 'dit630': '#7b61ff',
         'old500': '#b9bcc4', 'selfsup': '#f2a600'}
PLANNER_NAME = {'unet630': 'unet630', 'dit630': 'dit630', 'old500': 'old500', 'selfsup': 'selfsup'}
RAYS = 'straight rays (lintsvec / linadam)'


def calibrated_costs(path, n_init=8):
    t = pd.read_csv(path)
    t = t[t.param.astype(str).str.contains('n_init')]
    init = {}
    for m, name in PLANNER_NAME.items():
        r = t[(t.part == 'planner') & (t.variant == name) & (t.value == n_init)]
        init[m] = float(r.median_s.iloc[0]) if len(r) else np.nan
    r = t[(t.part == 'init') & (t.variant == RAYS) & (t.value == n_init)]
    init['lintsvec'] = init['linadam'] = float(r.median_s.iloc[0]) if len(r) else 0.0
    per_it = {}
    for solver, key in (('tsvec_svgd', 'tsvec'), ('adam_svgd', 'adam')):
        r = t[(t.part == 'refiner') & (t.variant == solver) & (t.param == f'n_init={n_init},n_iters')]
        per_it[key] = float((r.median_s / r.value).median()) if len(r) else np.nan
    return init, per_it


def load_sweep(path):
    c = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    d = pd.read_sql('SELECT r.method AS tag, r.shape, r.kernel, r.variant, r.n_iters, d.round, d.E_truth, d.seg_len, '
                    'd.t_init, d.t_refine FROM rounds d JOIN runs r ON r.id = d.run_id', c)
    c.close()
    d['method'] = d.tag.str.split('@').str[0]
    last = d[d['round'] == d['round'].max()][['method', 'n_iters', 'shape', 'kernel', 'variant', 'E_truth']]
    tm = d.groupby(['method', 'n_iters']).agg(t_init_meas=('t_init', 'median'), t_refine_meas=('t_refine', 'median'),
                                              seg_len=('seg_len', 'mean')).reset_index()
    return last, tm


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = rng.choice(x, (n, len(x))).mean(1)
    return float(np.exp(x.mean())), float(np.exp(np.percentile(b, 2.5))), float(np.exp(np.percentile(b, 97.5)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sweep_db', default=os.path.join(R, 'convergence_tests_main', 'sweep.db'))
    p.add_argument('--timing_csv', default=os.path.join(R, 'timing_tests_cluster_rtx3090', 'timing_components.csv'))
    p.add_argument('--out_dir', default=os.path.join(R, 'anytime_wallclock'))
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    init, per_it = calibrated_costs(a.timing_csv)
    last, tm = load_sweep(a.sweep_db)
    last['cost'] = [init.get(m, np.nan) + k * per_it['adam' if m == 'linadam' else 'tsvec']
                    for m, k in zip(last.method, last.n_iters)]
    key = ['shape', 'kernel', 'variant']
    ref = last[(last.method == 'lintsvec') & (last.n_iters == last.n_iters.max())][key + ['E_truth']]
    m = last.merge(ref.rename(columns={'E_truth': 'E_ref'}), on=key)
    m['lr'] = np.log(m.E_ref / m.E_truth)

    rows = []
    for (meth, k), g in m.groupby(['method', 'n_iters']):
        gm, lo, hi = boot(g.groupby('shape').lr.mean())
        rows.append(dict(method=meth, n_iters=k, cost_s=float(g.cost.iloc[0]), ratio_vs_lintsvec1000=gm, lo=lo, hi=hi,
                         win=float((g.lr > 0).mean()), n=len(g)))
    A = pd.DataFrame(rows).merge(tm, left_on=['method', 'n_iters'], right_on=['method', 'n_iters'], how='left')
    A.to_csv(os.path.join(a.out_dir, 'anytime.csv'), index=False)

    # equal compute: lintsvec's E_truth curve per mission, interpolated in log compute
    lin = last[last.method == 'lintsvec'].sort_values('cost')
    eq = []
    for (meth, k), g in last[last.method != 'lintsvec'].groupby(['method', 'n_iters']):
        lr = []
        for _, r in g.iterrows():
            q = lin[(lin['shape'] == r['shape']) & (lin.variant == r.variant) & (lin.kernel == r.kernel)]
            if len(q) < 2 or r.cost < q.cost.min() or r.cost > q.cost.max():
                continue
            e = np.exp(np.interp(np.log(r.cost), np.log(q.cost.clip(lower=1e-6)), np.log(q.E_truth)))
            lr.append((r['shape'], np.log(e / r.E_truth)))
        if lr:
            s = pd.DataFrame(lr, columns=['shape', 'lr']).groupby('shape').lr.mean()
            gm, lo, hi = boot(s)
            eq.append(dict(method=meth, n_iters=k, cost_s=float(g.cost.iloc[0]), ratio_vs_lintsvec_same_cost=gm, lo=lo,
                           hi=hi, n_shapes=len(s)))
    E = pd.DataFrame(eq)
    E.to_csv(os.path.join(a.out_dir, 'equal_compute.csv'), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), facecolor='white')
    for ax in axes:
        ax.set_facecolor('white')
        ax.grid(alpha=0.2)
        for s in ax.spines.values():
            s.set_color('#ccc')
        ax.tick_params(colors=MUTED, labelsize=8)
    for meth, g in A.sort_values('cost_s').groupby('method'):
        c = COLOR.get(meth, MUTED)
        axes[0].plot(g.cost_s, g.ratio_vs_lintsvec1000, '-o', ms=3, lw=1.6, color=c, label=meth)
        axes[0].fill_between(g.cost_s, g.lo, g.hi, color=c, alpha=0.12, lw=0)
        for _, r in g.iterrows():
            if r.n_iters in (0, 25, 1000):
                axes[0].annotate(f'{int(r.n_iters)}', (r.cost_s, r.ratio_vs_lintsvec1000), fontsize=6.5, color=c,
                                 xytext=(2, 3), textcoords='offset points')
    if len(E):
        for meth, g in E.sort_values('cost_s').groupby('method'):
            c = COLOR.get(meth, MUTED)
            axes[1].plot(g.cost_s, g.ratio_vs_lintsvec_same_cost, '-o', ms=3, lw=1.6, color=c, label=meth)
            axes[1].fill_between(g.cost_s, g.lo, g.hi, color=c, alpha=0.12, lw=0)
    for ax in axes:
        ax.axhline(1.0, color='#999', lw=0.8, ls='--')
        ax.set_xscale('log')
        ax.set_xlabel('planning compute per round [s] (RTX 3090: init + iterations, 8 candidates)', fontsize=8,
                      color=MUTED)
    axes[0].set_ylabel('E_truth(lintsvec@1000) / E_truth(x)\n(> 1: x better, final mission)', fontsize=8.5,
                       color=MUTED)
    axes[1].set_ylabel('E_truth(lintsvec, same compute) / E_truth(x)', fontsize=8.5, color=MUTED)
    axes[0].set_title('Mission error vs. compute (labels: iterations)', fontsize=9.5, color=TEXT)
    axes[1].set_title('At equal compute (lintsvec curve interpolated)', fontsize=9.5, color=TEXT)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle('Anytime view of the active-sensing iteration sweep (AK belief, 25 validation shapes)',
                 fontsize=10.5, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(a.out_dir, 'fig_anytime.png'), dpi=150, facecolor='white')
    plt.close(fig)
    pd.set_option('display.width', 200)
    print('calibrated init [s]:', {k: round(v, 4) for k, v in init.items()}, ' per iteration [s]:',
          {k: round(v, 5) for k, v in per_it.items()})
    print(A[['method', 'n_iters', 'cost_s', 'ratio_vs_lintsvec1000', 'lo', 'hi', 'win', 't_init_meas', 't_refine_meas',
             'seg_len']].round(3).to_string(index=False))
    if len(E):
        print(E.round(3).to_string(index=False))
    print(f'-> {os.path.relpath(a.out_dir, _here)}/')


if __name__ == '__main__':
    main()
