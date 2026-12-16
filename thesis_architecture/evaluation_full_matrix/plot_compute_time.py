#!/usr/bin/env python3
r"""
plot_compute_time.py
====================
Compute time per active-sensing mission (5 rounds, 8 candidates, 500 SVGD iterations) for every
method, as two stacked bar charts: one WITHOUT and one WITH obstacles. Each bar is split into
  initialisation   t_init    network sampling (incl. obstacle guidance + polish), straight rays, or
                             the whole baseline path (random walk, lawnmower, ...)
  SVGD refinement  t_refine  500 TSVEC / Adam-SVGD iterations on 8 candidates + selection
                             (+ the obstacle clearance step)
  belief + target  t_belief + t_target   measurement, belief update (AK: kernel fit), target map

Sources (the only timings that cover all 13 methods):
  without obstacles  results/timing_tests_cluster_rtx3090/timing_missions_rounds.csv
                     dedicated timing test (run_timing_tests.py), one RTX 3090, 3 shapes x 2 reps
  with obstacles     per-round times stored in the benchmark DB (175 missions per method and
                     belief); the jobs ran on RTX A5000 or RTX 3090 (read from the job logs),
                     so the GPU is printed next to every bar. The A5000/3090 factor is estimated
                     from the cluster preflight (all methods on one A5000) vs. the 3090 jobs.
The benchmark DB of the run without obstacles has timings for only 5 methods on mixed GPUs
(V100 / A5000) and is not used.

Output (--out_dir): compute_time_no_obstacles.png, compute_time_obstacles.png, compute_time.csv,
compute_time_overhead_same_gpu.csv

    python plot_compute_time.py
"""
import argparse
import glob
import os
import re
import sqlite3

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

from plot_exploration_summary import KERNEL_NAME, LABEL, MUTED, SPINE, TEXT   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OBST_TAG = 'exploration_comparison_obstacles_dice6_r0.08'
OBST_BASE = os.path.join(REPO, 'transfer', '2026-11-17_obstacle_benchmark', 'thesis_architecture',
                         'evaluation_full_matrix', 'plots')
FREE_CSV = os.path.join(HERE, 'results', 'timing_tests_cluster_rtx3090', 'timing_missions_rounds.csv')
OBST_DB = os.path.join(OBST_BASE, OBST_TAG, f'{OBST_TAG}.db')
PREFLIGHT_DB = os.path.join(OBST_BASE, f'{OBST_TAG}_preflight_3', 'exploration_comparison.db')
LOG_GLOB = os.path.join(HERE, 'cluster_logs', 'expl_cmp_obst-*.out')
FREE_GPU = 'RTX 3090'

# top to bottom: CFM networks + TSVEC, self-supervised + TSVEC, rays + SVGD, baselines without search
ORDER = ('unet630', 'old500', 'unet0', 'unet1890', 'lm1300', 'dit630', 'selfsup',
         'lintsvec', 'linadam', 'linray', 'gpgoal', 'lawn', 'rw')
GROUP = {'unet630': 0, 'old500': 0, 'unet0': 0, 'unet1890': 0, 'lm1300': 0, 'dit630': 0, 'selfsup': 1,
         'lintsvec': 2, 'linadam': 2, 'linray': 3, 'gpgoal': 3, 'lawn': 3, 'rw': 3}
STAGES = (('s_init', 'initialisation (network / rays / baseline path)', '#1565C0'),
          ('s_refine', 'SVGD refinement (500 it. x 8 candidates)', '#E65100'),
          ('s_belief', 'belief update + target map', '#00897B'))
KERNELS = ('rbf', 'ak')


def per_mission(rows, keys):
    """Sum the per-round stage times of every mission, then mean / quartiles over missions."""
    rows = rows.assign(s_belief_round=rows.t_belief + rows.t_target)
    m = rows.groupby(['method', 'kernel'] + keys).agg(
        s_init=('t_init', 'sum'), s_refine=('t_refine', 'sum'), s_belief=('s_belief_round', 'sum'),
        s_total=('t_round', 'sum'), n_rounds=('t_round', 'size')).reset_index()
    out = m.groupby(['method', 'kernel']).agg(
        n_missions=('s_total', 'size'), s_init=('s_init', 'mean'), s_refine=('s_refine', 'mean'),
        s_belief=('s_belief', 'mean'), s_total_mean=('s_total', 'mean'), s_total_median=('s_total', 'median'),
        s_total_q25=('s_total', lambda x: x.quantile(0.25)), s_total_q75=('s_total', lambda x: x.quantile(0.75)),
        rounds_per_mission=('n_rounds', 'mean')).reset_index()
    return out


def load_free(path):
    r = pd.read_csv(path)
    out = per_mission(r, ['shape', 'rep'])
    out['gpu'] = FREE_GPU
    return out


def db_rounds(path):
    db = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    q = ('SELECT r.id AS run_id, r.method, r.kernel, o.t_target, o.t_init, o.t_refine, o.t_belief, o.t_round '
         'FROM rounds o JOIN runs r ON r.id = o.run_id')
    return pd.read_sql_query(q, db)


def gpu_by_method(log_glob):
    """GPU of the job that produced each method's rows; a later job (e.g. the rw rerun) wins."""
    gpu = {}
    for f in sorted(glob.glob(log_glob), key=lambda p: int(re.findall(r'-(\d+)\.out$', p)[0])):
        with open(f, encoding='utf-8', errors='replace') as fh:
            head = fh.readline()
        g, ms = re.search(r'gpu=(.*?) methods=', head), re.search(r'methods=(\S+)', head)
        if g and ms:
            for m in ms.group(1).split(','):
                gpu[m] = g.group(1).replace('NVIDIA ', '').replace('GeForce ', '')
    return gpu


def a5000_factor(obst, preflight_db):
    """Per-round time on one A5000 (preflight) / RTX 3090 (benchmark job) for the same methods."""
    if not os.path.exists(preflight_db):
        return None
    pre = db_rounds(preflight_db).groupby(['method', 'kernel']).t_round.mean()
    ratios = []
    for _, row in obst[(obst.gpu == 'RTX 3090') & (obst.method != 'rw')].iterrows():
        key = (row.method, row.kernel)
        if key in pre.index:
            ratios.append(pre[key] / (row.s_total_mean / row.rounds_per_mission))
    return (float(np.mean(ratios)), float(np.min(ratios)), float(np.max(ratios)), len(ratios)) if ratios else None


def fmt_s(x):
    return f'{x:.2f} s' if x < 1 else f'{x:.1f} s'


def draw(tab, title, subtitle, path, x_max, show_gpu):
    methods = [m for m in ORDER if m in set(tab.method)]
    y = np.arange(len(methods))
    fig, axs = plt.subplots(1, 2, figsize=(15.5, 6.6), sharey=True, facecolor='white')
    for ax, k in zip(axs, KERNELS):
        d = tab[tab.kernel == k].set_index('method').reindex(methods)
        left = np.zeros(len(methods))
        for col, lab, color in STAGES:
            v = d[col].fillna(0).values
            ax.barh(y, v, left=left, height=0.68, color=color, edgecolor='white', linewidth=0.8,
                    label=lab)
            left += v
        for yi, m in zip(y, methods):
            tot = d.loc[m, ['s_init', 's_refine', 's_belief']].sum()
            txt = fmt_s(tot) + (f'   [{d.loc[m, "gpu"]}]' if show_gpu else '')
            ax.text(tot + x_max * 0.008, yi, txt, va='center', ha='left', fontsize=8, color=TEXT)
        for i in range(1, len(methods)):
            if GROUP[methods[i]] != GROUP[methods[i - 1]]:
                ax.axhline(i - 0.5, color=SPINE, lw=0.8)
        ax.set_xlim(0, x_max)
        ax.set_ylim(len(methods) - 0.5, -0.5)
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[m] for m in methods], fontsize=9, color=TEXT)
        ax.set_xlabel('compute time per mission [s]  (5 rounds)', color=MUTED, fontsize=9)
        ax.set_title(KERNEL_NAME[k], fontsize=10, color=TEXT)
        ax.set_facecolor('white')
        ax.grid(axis='x', alpha=0.2)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.tick_params(axis='y', length=0)
        for s in ax.spines.values():
            s.set_color(SPINE)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', bbox_to_anchor=(0.5, 0.905), ncol=3, frameon=False, fontsize=9,
               labelcolor=TEXT)
    fig.suptitle(title, color=TEXT, fontsize=12, y=0.995)
    fig.text(0.5, 0.94, subtitle, ha='center', va='center', color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(path, dpi=150, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print('wrote', path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--free_csv', default=FREE_CSV)
    p.add_argument('--obst_db', default=OBST_DB)
    p.add_argument('--preflight_db', default=PREFLIGHT_DB)
    p.add_argument('--logs', default=LOG_GLOB)
    p.add_argument('--out_dir', default=os.path.join(HERE, 'plots', 'compute_time'))
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    free = load_free(a.free_csv)
    obst = per_mission(db_rounds(a.obst_db), ['run_id'])
    gpus = gpu_by_method(a.logs)
    obst['gpu'] = obst.method.map(gpus).fillna('GPU unknown')
    fac = a5000_factor(obst, a.preflight_db)

    tab = pd.concat([free.assign(setting='no obstacles', source='timing test (run_timing_tests.py)'),
                     obst.assign(setting='obstacles dice6', source='benchmark DB per-round times')])
    tab.to_csv(os.path.join(a.out_dir, 'compute_time.csv'), index=False, float_format='%.4f')

    # obstacle overhead only where both settings ran on the same GPU type
    same = free.merge(obst, on=['method', 'kernel'], suffixes=('_free', '_obst'))
    same = same[same.gpu_free == same.gpu_obst]
    same = same.assign(ratio_total=same.s_total_mean_obst / same.s_total_mean_free,
                       ratio_init=same.s_init_obst / same.s_init_free,
                       ratio_refine=same.s_refine_obst / same.s_refine_free.replace(0, np.nan))
    same[['method', 'kernel', 'gpu_free', 's_total_mean_free', 's_total_mean_obst', 'ratio_total',
          's_init_free', 's_init_obst', 'ratio_init', 's_refine_free', 's_refine_obst', 'ratio_refine']].to_csv(
        os.path.join(a.out_dir, 'compute_time_overhead_same_gpu.csv'), index=False, float_format='%.3f')

    x_max = 1.22 * max(tab[['s_init', 's_refine', 's_belief']].sum(axis=1))
    n_free = int(free.n_missions.median())
    draw(free, 'Compute time per mission WITHOUT obstacles',
         f'dedicated timing test on one {FREE_GPU}; mean over {n_free} missions (3 shapes x 2 repetitions); '
         '8 candidates, 500 SVGD iterations per round', os.path.join(a.out_dir, 'compute_time_no_obstacles.png'),
         x_max, show_gpu=False)
    fac_txt = (f'; the RTX A5000 needs ~{100 * (fac[0] - 1):.0f} % more time than the RTX 3090 for the same method '
               f'(preflight, {fac[3]} method-belief pairs, x{fac[1]:.2f}-{fac[2]:.2f})' if fac else '')
    n_obst = int(obst.n_missions.median())
    draw(obst, 'Compute time per mission WITH obstacles (dice6: 6 discs, r = 0.08)',
         f'per-round times recorded in the benchmark run; mean over {n_obst} missions (25 shapes x 7 variants); '
         f'GPU of the job in brackets{fac_txt}', os.path.join(a.out_dir, 'compute_time_obstacles.png'),
         x_max, show_gpu=True)

    show = tab[['setting', 'kernel', 'method', 'gpu', 'n_missions', 's_init', 's_refine', 's_belief',
                's_total_mean', 's_total_median']]
    print(show.sort_values(['setting', 'kernel', 's_total_mean']).round(3).to_string(index=False))
    print(same.round(2).to_string(index=False))
    if fac:
        print(f'A5000 / RTX 3090 factor: mean {fac[0]:.3f}, range {fac[1]:.3f}-{fac[2]:.3f}, n={fac[3]}')


if __name__ == '__main__':
    main()
