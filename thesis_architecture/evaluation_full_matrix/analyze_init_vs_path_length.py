#!/usr/bin/env python3
r"""
analyze_init_vs_path_length.py
==============================
Why does "linear init + TSVEC-SVGD (no prior)" end with a lower final ergodic error than the
CFM networks (already ergodic initialisations) + the same TSVEC-SVGD?

Hypothesis tested here: the gap is mostly a PATH-LENGTH effect. TSVEC from straight rays of
`--walk_len` = 6.1 drives clearly more path per round than the networks (or Adam-SVGD), and the
final E vs. GT falls roughly like 1 / path_length. Reads only `metrics_all.csv` (no torch, no DB)
and the sweep table of the convergence test.

Output (--out_dir):
  init_vs_path_length.png / .csv   4 panels + the numbers behind them
  regression.csv                   log E ~ method + log(path_len) with shape x variant fixed effects

Caveat (2026-11-17): the regression assumes one common length elasticity for all methods and
attributes MORE of the gap to path length than the direct recomputation does. The direct test
(every driven path cut to the same distance, E vs. GT recomputed) is `analyze_lintsvec_advantage.py`
-- use that one for conclusions.

    python analyze_init_vs_path_length.py
"""
import argparse
import csv
import os

import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

from plot_exploration_summary import COLOR, KERNEL_NAME, LABEL, SHORT, SPINE, TEXT, MUTED   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FREE_CSV = os.path.join(HERE, 'plots', 'exploration_comparison', 'extended', 'metrics_all.csv')
SWEEP_CSV = os.path.join(HERE, 'results', 'convergence_tests_main', 'sweep_by_iters.csv')
NETS = ('unet630', 'old500', 'dit630', 'selfsup')
METHODS = ('lintsvec', 'linadam') + NETS
KERNELS = ('rbf', 'ak')
MATCH_L = 24.0


def style(ax):
    ax.set_facecolor('white')
    for s in ax.spines.values():
        s.set_color(SPINE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(alpha=0.2)
    ax.title.set_color(TEXT)


def boot_mean_ci(x, rng, n=3000):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    m = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def interp_at(d, L):
    d = d.sort_values('round')
    return np.interp(L, d.path_len.values, d.E_truth.values) if d.path_len.values[-1] >= L else np.nan


def fe_regression(d, control, rng, n_boot=200):
    """log E ~ lintsvec + linadam (+ log path_len), shape x variant fixed effects (nets = reference)."""
    def fit(dd):
        key = dd['shape'].astype(str) + '_' + dd['variant'].astype(str)
        X = pd.DataFrame({'lintsvec': (dd.method == 'lintsvec').astype(float).values,
                          'linadam': (dd.method == 'linadam').astype(float).values}, index=dd.index)
        if control:
            X['log_path_len'] = np.log(dd.path_len.values)
        X = X.groupby(key).transform(lambda x: x - x.mean())
        y = np.log(dd.E_truth) - np.log(dd.E_truth).groupby(key).transform('mean')
        return dict(zip(X.columns, np.linalg.lstsq(X.values, y.values, rcond=None)[0]))
    est = fit(d)
    shapes = d['shape'].unique()
    boots = []
    for _ in range(n_boot):
        ks = rng.choice(shapes, len(shapes))
        boots.append(fit(pd.concat([d[d['shape'] == k].assign(shape=f'{k}_{i}') for i, k in enumerate(ks)])))
    ci = pd.DataFrame(boots).quantile([0.025, 0.975])
    return est, ci


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--csv', default=FREE_CSV)
    p.add_argument('--sweep', default=SWEEP_CSV)
    p.add_argument('--out_dir', default=os.path.join(HERE, 'plots', 'exploration_comparison',
                                                      'analysis_init_vs_path_length'))
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    f = pd.read_csv(a.csv)
    f = f[f.method.isin(METHODS)]

    fig, axs = plt.subplots(2, 4, figsize=(21, 9))
    table, reg_rows = [], []
    for i, k in enumerate(KERNELS):
        d = f[f.kernel == k]
        fin = d[d['round'] == 4]
        # (a) mean path length per round at the end
        ax = axs[i, 0]
        v = [fin[fin.method == m].path_len.mean() / 5 for m in METHODS]
        ax.bar(range(len(METHODS)), v, color=[COLOR[m] for m in METHODS])
        ax.axhline(6.1, color='#555', ls='--', lw=1)
        ax.text(len(METHODS) - 0.5, 6.15, 'ray length 6.1', ha='right', fontsize=7, color=MUTED)
        ax.set_xticks(range(len(METHODS)))
        ax.set_xticklabels([SHORT[m] for m in METHODS], rotation=40, ha='right', fontsize=8)
        ax.set_title(f'Mean path driven per round (5 rounds), {KERNEL_NAME[k]}', fontsize=9)
        style(ax)
        # (b) final E vs path length (per-run cloud + method means), power-law fit
        ax = axs[i, 1]
        for m in METHODS:
            x = fin[fin.method == m]
            ax.scatter(x.path_len, x.E_truth, s=5, alpha=0.12, color=COLOR[m])
            ax.scatter([x.path_len.mean()], [x.E_truth.mean()], s=90, color=COLOR[m], edgecolor='white',
                       zorder=3, label=SHORT[m])
        sl = fe_regression(fin, True, rng, n_boot=1)[0]['log_path_len']   # within shape x variant
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([25, 30, 35])
        ax.set_xlabel('path length after 5 rounds')
        ax.set_ylabel('final E vs. GT')
        ax.set_title(f'Final E vs. path length, {KERNEL_NAME[k]} (slope within shape: {sl:.2f})', fontsize=9)
        style(ax)
        if i == 0:
            ax.legend(fontsize=7, frameon=False)
        # (c) lintsvec advantage over each net: raw vs. matched path length
        ax = axs[i, 2]
        rows = []
        for (sh, m, v_), dd in d.groupby(['shape', 'method', 'variant']):
            rows.append(dict(shape=sh, method=m, variant=v_, final=dd.sort_values('round').E_truth.values[-1],
                             matched=interp_at(dd, MATCH_L)))
        r = pd.DataFrame(rows)
        base = r[r.method == 'lintsvec'].set_index(['shape', 'variant'])
        ys = np.arange(len(METHODS) - 1)
        for j, m in enumerate(METHODS[1:]):
            o = r[r.method == m].set_index(['shape', 'variant'])
            for dy, c, lab, col in ((-0.15, 'final', 'raw final E', '#1565C0'),
                                    (0.15, 'matched', f'E at equal path length ({MATCH_L:.0f})', '#00C853')):
                diff = ((o[c] - base[c]).dropna().groupby('shape').mean())
                mean, lo, hi = boot_mean_ci(diff, rng)
                ax.errorbar([mean], [j + dy], xerr=[[mean - lo], [hi - mean]], fmt='o', color=col, ms=6, lw=2,
                            label=lab if j == 0 else None)
                table.append(dict(kernel=k, method=m, kind=c, delta_E_vs_lintsvec=mean, ci_lo=lo, ci_hi=hi))
        ax.axvline(0, color='#555', lw=1)
        ax.set_yticks(ys)
        ax.set_yticklabels([SHORT[m] for m in METHODS[1:]], fontsize=8)
        ax.set_xlabel('E(method) - E(lin+TSVEC)  (> 0: lin+TSVEC better)')
        ax.set_title(f'Advantage of lin+TSVEC, {KERNEL_NAME[k]}', fontsize=9)
        style(ax)
        if i == 0:
            ax.legend(fontsize=7, frameon=False, loc='upper left', bbox_to_anchor=(0.0, -0.18), ncol=2)
        # regression
        for ctrl in (False, True):
            est, ci = fe_regression(fin, ctrl, rng)
            for name in est:
                reg_rows.append(dict(kernel=k, control_path_len=ctrl, term=name, coef=est[name],
                                     ci_lo=ci[name].iloc[0], ci_hi=ci[name].iloc[1]))

    # (d) sweep (Attentive kernel only: that is what the convergence test ran): E and path vs. iterations
    sw = pd.read_csv(a.sweep)
    sw = sw[sw.method.isin(METHODS)]
    for i, (col, lab) in enumerate((('E_truth', 'final E vs. GT'), ('path_len', 'path length after 5 rounds'))):
        ax = axs[i, 3]
        for m in sw.method.unique():
            x = sw[(sw.kernel == 'ak') & (sw.method == m)].sort_values('n_iters')
            ax.plot(np.maximum(x.n_iters, 1), x[col], '-o', ms=4, color=COLOR[m], label=LABEL[m])
        ax.set_xscale('log')
        ax.set_xlabel('TSVEC / Adam iterations per round (0 plotted at 1)')
        ax.set_ylabel(lab)
        ax.set_title(f'Iteration sweep, Attentive-Kernel belief: {lab}', fontsize=9)
        style(ax)
        if i == 0:
            ax.legend(fontsize=7, frameon=False)
    fig.suptitle('Linear init + TSVEC vs. network init + TSVEC: the gap largely tracks the path driven', color=TEXT,
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, 'init_vs_path_length.png'), dpi=150, facecolor='white', bbox_inches='tight')
    pd.DataFrame(table).to_csv(os.path.join(a.out_dir, 'init_vs_path_length.csv'), index=False)
    pd.DataFrame(reg_rows).to_csv(os.path.join(a.out_dir, 'regression.csv'), index=False)
    print('wrote', a.out_dir)
    print(pd.DataFrame(reg_rows).round(3).to_string())


if __name__ == '__main__':
    main()
