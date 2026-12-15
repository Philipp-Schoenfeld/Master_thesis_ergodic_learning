#!/usr/bin/env python3
r"""
analyze_scenario_screen.py
==========================
Evaluates the scenario screening (`run_job_scenario_screen.bash`): for every screened configuration
(one DB `plots/exploration_comparison_screen_<config>/exploration_comparison_screen_<config>.db`) how
large the advantage of the learned initialisation is over the best method WITHOUT a learned prior.

Per configuration and metric (final round unless stated):
  * mean of every method over all (shape, variant) missions,
  * best network (lowest mean) vs. best non-network method (lowest mean) -- both picked per
    configuration, so neither side is an oracle per mission,
  * paired difference net - baseline over the (shape, variant) pairs (same seed = same belief noise),
    95 % bootstrap CI over shapes, share of pairs the net wins, relative improvement.
Also per shape (for the target selection): the advantage of the best network over the best non-network
method in each shape, averaged over variants and configurations.

    python analyze_scenario_screen.py                        # all screen DBs under plots/
    python analyze_scenario_screen.py --configs s5_gt_bud,s6_gt_bud_it25 --out results/scenario_screen
"""
import argparse
import glob
import os
import sqlite3

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
NETS = ('unet630', 'dit630', 'old500', 'selfsup', 'lm1300', 'unet0', 'unet1890')
#: (metric, lower is better)
METRICS = (('E_truth', True), ('E_auc', True), ('swept06', False), ('cov', True),
           ('out_gt_frac', True), ('in_hi50_frac', False), ('path_len', None))
TEXT, MUTED = '#1A1A2E', '#555'


def load(db_path):
    c = sqlite3.connect(db_path)
    q = ('SELECT u.shape, u.method, u.variant, r.round, r.E_truth, r.swept06, r.cov, r.out_gt_frac, '
         'r.in_hi50_frac, r.path_len, r.seg_len, r.t_round FROM rounds r JOIN runs u ON u.id = r.run_id')
    d = pd.read_sql_query(q, c)
    c.close()
    return d


def final_table(d):
    """One row per (shape, method, variant): final-round metrics + E_auc (mean E over the rounds)."""
    last = d['round'].max()
    f = d[d['round'] == last].set_index(['shape', 'method', 'variant'])
    f['E_auc'] = d.groupby(['shape', 'method', 'variant'])['E_truth'].mean()
    f['t_mission'] = d.groupby(['shape', 'method', 'variant'])['t_round'].sum()
    return f.reset_index()


def paired(f, a, b, metric, n_boot=2000, seed=0):
    """Paired difference a - b over (shape, variant), bootstrap CI over shapes."""
    pa = f[f.method == a].set_index(['shape', 'variant'])[metric]
    pb = f[f.method == b].set_index(['shape', 'variant'])[metric]
    diff = (pa - pb).dropna()
    if diff.empty:
        return dict(n=0)
    per_shape = diff.groupby(level='shape').mean().to_numpy()
    rng = np.random.default_rng(seed)
    boots = [rng.choice(per_shape, len(per_shape)).mean() for _ in range(n_boot)]
    return dict(n=len(diff), mean=float(diff.mean()), lo=float(np.percentile(boots, 2.5)),
                hi=float(np.percentile(boots, 97.5)), share_a_lower=float((diff < 0).mean()))


def analyze_config(name, f):
    methods = sorted(f.method.unique())
    nets = [m for m in methods if m in NETS]
    base = [m for m in methods if m not in NETS]
    means = f.groupby('method')[[m for m, _ in METRICS] + ['t_mission']].mean()
    rows = []
    for metric, lower in METRICS:
        if lower is None:
            continue
        col = means[metric]
        best_net = (col[nets].idxmin() if lower else col[nets].idxmax())
        best_base = (col[base].idxmin() if lower else col[base].idxmax())
        p = paired(f, best_net, best_base, metric)
        sign = 1.0 if lower else -1.0
        rel = sign * (col[best_base] - col[best_net]) / abs(col[best_base]) if col[best_base] else np.nan
        rows.append(dict(config=name, metric=metric, best_net=best_net, net_value=col[best_net],
                         best_base=best_base, base_value=col[best_base], rel_improvement=rel,
                         paired_diff=p.get('mean'), ci_lo=p.get('lo'), ci_hi=p.get('hi'),
                         net_win_share=(p.get('share_a_lower') if lower else
                                        1 - p.get('share_a_lower', np.nan)),
                         n_pairs=p.get('n')))
    return pd.DataFrame(rows), means.assign(config=name)


def shape_advantage(name, f, metric='E_truth'):
    """Per shape: best-net mean vs. best-base mean (methods picked over the whole configuration)."""
    nets = [m for m in f.method.unique() if m in NETS]
    base = [m for m in f.method.unique() if m not in NETS]
    col = f.groupby('method')[metric].mean()
    bn, bb = col[nets].idxmin(), col[base].idxmin()
    per = f.groupby(['shape', 'method'])[metric].mean().unstack()
    out = pd.DataFrame({'config': name, 'net': per[bn], 'base': per[bb]})
    out['rel_adv'] = (out['base'] - out['net']) / out['base']
    out['best_net'], out['best_base'] = bn, bb
    return out.reset_index()


def plot_overview(summ, out):
    s = summ[summ.metric == 'E_truth'].sort_values('rel_improvement')
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(s) + 1.6), facecolor='white')
    y = np.arange(len(s))
    col = ['#00C853' if v > 0 else '#C62828' for v in s.rel_improvement]
    ax.barh(y, 100 * s.rel_improvement, color=col, alpha=0.85)
    for i, r in enumerate(s.itertuples()):
        # label right of the bar (positive) or right of zero (negative), never over the tick labels
        ax.text(max(100 * r.rel_improvement, 0) + 1, i,
                f'{r.best_net} {r.net_value:.2f} vs {r.best_base} {r.base_value:.2f}  '
                f'(net wins {r.net_win_share:.0%})', va='center', ha='left', fontsize=8, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels(s.config, fontsize=9, color=TEXT)
    ax.axvline(0, color='#888', lw=1)
    ax.set_xlabel('relative E_truth improvement of the best network over the best method without '
                  'a learned prior [%]', fontsize=9, color=TEXT)
    ax.set_title('Scenario screening: final-round ergodic error vs. ground truth (RBF, 25 shapes x 2 variants)',
                 fontsize=10, color=TEXT)
    ax.grid(alpha=0.2, axis='x')
    for sp in ax.spines.values():
        sp.set_color('#ccc')
    lim = max(5.0, 100 * s.rel_improvement.abs().max() * 2.2)
    ax.set_xlim(-lim, lim)
    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor='white')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default=os.path.join(_here, 'plots'))
    p.add_argument('--configs', default=None, help='Comma-separated config names (default: all found).')
    p.add_argument('--out', default=os.path.join(_here, 'results', 'scenario_screen'))
    a = p.parse_args()
    dbs = {}
    for path in sorted(glob.glob(os.path.join(a.root, 'exploration_comparison_screen_*',
                                              'exploration_comparison_screen_*.db'))):
        name = os.path.basename(os.path.dirname(path)).replace('exploration_comparison_screen_', '')
        if a.configs is None or name in a.configs.split(','):
            dbs[name] = path
    if not dbs:
        raise SystemExit(f'no screening DBs under {a.root}')
    os.makedirs(a.out, exist_ok=True)
    summ, means, shapes = [], [], []
    for name, path in dbs.items():
        f = final_table(load(path))
        counts = f.groupby('method').size()
        print(f'{name}: {len(f)} missions, per method {dict(counts)}')
        s, m = analyze_config(name, f)
        summ.append(s)
        means.append(m)
        shapes.append(shape_advantage(name, f))
    summ, means, shapes = pd.concat(summ), pd.concat(means), pd.concat(shapes)
    summ.to_csv(os.path.join(a.out, 'screen_summary.csv'), index=False)
    means.to_csv(os.path.join(a.out, 'screen_method_means.csv'))
    shapes.to_csv(os.path.join(a.out, 'screen_shape_advantage.csv'), index=False)
    plot_overview(summ, os.path.join(a.out, 'screen_overview.png'))
    pd.set_option('display.width', 220)
    pd.set_option('display.max_columns', 20)
    print(summ.round(3).to_string(index=False))
    print(means.round(3).to_string())
    print(shapes.groupby('shape')['rel_adv'].mean().sort_values(ascending=False).round(3).to_string())
    print(f'-> {a.out}')


if __name__ == '__main__':
    main()
