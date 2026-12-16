#!/usr/bin/env python3
r"""
plot_time_vs_ergodicity.py
==========================
Trade-off between compute time and final ergodic error of every active-sensing method:
x = compute time per mission (5 rounds), y = final ergodic error E vs. the ground truth
(lower is better, 95 % bootstrap CI over shapes). Panels: rows = without / with obstacles,
columns = RBF / Attentive-Kernel belief. A step line connects the Pareto-optimal methods
(no other method is both faster and better).

Time sources (see `plot_compute_time.py`): without obstacles the dedicated timing test on one
RTX 3090; with obstacles the per-round times of the benchmark DB, with RTX A5000 jobs divided by
the measured A5000/3090 factor so that all points refer to an RTX 3090. Quality: `metrics_all.csv`
of the respective benchmark (25 shapes x 7 variants, last round).

Output (--out_dir): time_vs_ergodicity.png, time_vs_ergodicity.csv

    python plot_time_vs_ergodicity.py
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

import plot_compute_time as pct   # noqa: E402
from plot_exploration_summary import COLOR, KERNEL_NAME, LABEL, MUTED, SHORT, SPINE, TEXT   # noqa: E402

HERE = pct.HERE
FREE_METRICS = os.path.join(HERE, 'plots', 'exploration_comparison', 'extended', 'metrics_all.csv')
OBST_METRICS = os.path.join(HERE, 'plots', f'{pct.OBST_TAG}', 'extended', 'metrics_all.csv')
# label placement (dx, dy in points, horizontal alignment) to keep neighbouring labels apart
OFFSET = {'selfsup': (0, 11, 'center'), 'linadam': (-8, -14, 'right'), 'lintsvec': (8, -14, 'left'),
          'dit630': (-8, 10, 'right'), 'gpgoal': (8, -14, 'left'), 'linray': (8, 6, 'left'),
          'lawn': (8, 6, 'left'), 'rw': (8, 6, 'left')}
UNETS = ('unet630', 'old500', 'unet0', 'unet1890', 'lm1300')     # one shared label (points overlap)


def final_E(path, rng):
    """Per (kernel, method): mean over shapes of the per-shape variant mean at the last round, CI over shapes."""
    d = pd.read_csv(path)
    d = d[d['round'] == d['round'].max()]
    ps = d.groupby(['kernel', 'method', 'shape']).E_truth.mean().reset_index()
    rows = []
    for (k, m), g in ps.groupby(['kernel', 'method']):
        x = g.E_truth.values
        b = rng.choice(x, (4000, len(x))).mean(1)
        rows.append(dict(kernel=k, method=m, E=x.mean(), E_lo=np.percentile(b, 2.5), E_hi=np.percentile(b, 97.5)))
    return pd.DataFrame(rows)


def pareto(df):
    """Methods not dominated in (time, E): sorted by time, keep those with a new lowest E."""
    keep, best = [], np.inf
    for i, r in df.sort_values('time').iterrows():
        if r.E < best:
            keep.append(i)
            best = r.E
    return df.loc[keep]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--free_metrics', default=FREE_METRICS)
    p.add_argument('--obst_metrics', default=OBST_METRICS)
    p.add_argument('--out_dir', default=os.path.join(HERE, 'plots', 'compute_time'))
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(0)

    free_t = pct.load_free(pct.FREE_CSV)
    obst_t = pct.per_mission(pct.db_rounds(pct.OBST_DB), ['run_id'])
    obst_t['gpu'] = obst_t.method.map(pct.gpu_by_method(pct.LOG_GLOB)).fillna('GPU unknown')
    fac = pct.a5000_factor(obst_t, pct.PREFLIGHT_DB)[0]
    obst_t['time'] = np.where(obst_t.gpu == 'RTX A5000', obst_t.s_total_mean / fac, obst_t.s_total_mean)
    free_t['time'] = free_t.s_total_mean

    tabs = []
    for setting, t, mpath in (('no obstacles', free_t, a.free_metrics), ('obstacles dice6', obst_t, a.obst_metrics)):
        q = final_E(mpath, rng)
        m = t[['method', 'kernel', 'time', 'gpu']].merge(q, on=['method', 'kernel'])
        tabs.append(m.assign(setting=setting))
    tab = pd.concat(tabs)
    tab.to_csv(os.path.join(a.out_dir, 'time_vs_ergodicity.csv'), index=False, float_format='%.4f')

    fig, axs = plt.subplots(2, 2, figsize=(15, 11), facecolor='white')
    for i, setting in enumerate(('no obstacles', 'obstacles dice6')):
        for j, k in enumerate(pct.KERNELS):
            ax = axs[i, j]
            d = tab[(tab.setting == setting) & (tab.kernel == k)].reset_index(drop=True)
            front = pareto(d)
            ax.step(front.time, front.E, where='post', color=SPINE, lw=1.6, zorder=1)
            for _, r in d.iterrows():
                ax.errorbar([r.time], [r.E], yerr=[[r.E - r.E_lo], [r.E_hi - r.E]], fmt='none', ecolor=COLOR[r.method],
                            elinewidth=1.2, alpha=0.6, capsize=2.5, zorder=2)
                ax.scatter([r.time], [r.E], s=95, color=COLOR[r.method], edgecolor='white', linewidth=1.5,
                           zorder=3, marker='D' if r.name in front.index else 'o')
                if r.method in UNETS:
                    continue
                dx, dy, ha = OFFSET.get(r.method, (7, 5, 'left'))
                ax.annotate(SHORT[r.method], (r.time, r.E), xytext=(dx, dy), textcoords='offset points',
                            fontsize=8, color=TEXT, ha=ha, zorder=4)
            un = d[d.method.isin(UNETS)]
            if len(un):
                ax.annotate(f'U-Net variants ({len(un)})', (un.time.max(), un.E.max()), xytext=(0, 16 + 7 * len(un) // 3),
                            textcoords='offset points', fontsize=8, color=COLOR['unet630'], ha='center', zorder=4)
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_yticks([4, 5, 6, 8, 10, 15, 20, 30, 50])
            ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.get_yaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xticks([0.03, 0.1, 0.3, 1, 3, 10, 30] if k == 'rbf' else [3, 5, 8, 12, 20, 30])
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xlim(0.022, 45) if k == 'rbf' else ax.set_xlim(2.8, 40)
            ax.set_ylim(3.6, 62)
            ax.set_xlabel('compute time per mission [s]  (5 rounds, RTX 3090)', color=MUTED, fontsize=9)
            ax.set_ylabel('final ergodic error E vs. GT  (lower = better)', color=MUTED, fontsize=9)
            ax.set_title(f'{"Without" if i == 0 else "With"} obstacles - {KERNEL_NAME[k]}', fontsize=10, color=TEXT)
            ax.set_facecolor('white')
            ax.grid(alpha=0.2, which='both')
            ax.tick_params(colors=MUTED, labelsize=8)
            for s in ax.spines.values():
                s.set_color(SPINE)
    fig.suptitle('Compute time vs. final ergodic error per method', color=TEXT, fontsize=13, y=0.995)
    fig.text(0.5, 0.955, 'diamonds + step line: Pareto-optimal (no method is faster and better); bars: 95 % CI over '
             '25 shapes (7 variants each); time without obstacles from the timing test, with obstacles from the '
             f'benchmark run (RTX A5000 jobs divided by {fac:.2f})', ha='center', color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    path = os.path.join(a.out_dir, 'time_vs_ergodicity.png')
    fig.savefig(path, dpi=150, facecolor='white', bbox_inches='tight')
    print('wrote', path)
    print(tab.sort_values(['setting', 'kernel', 'time'])[['setting', 'kernel', 'method', 'time', 'E', 'E_lo', 'E_hi']]
          .round(2).to_string(index=False))


if __name__ == '__main__':
    main()
