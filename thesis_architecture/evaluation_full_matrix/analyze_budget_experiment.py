#!/usr/bin/env python3
r"""
analyze_budget_experiment.py
============================
Causal test of the "path length" explanation for the lead of linear init + TSVEC (lintsvec):
the budget run (`run_exploration_comparison.py --seg_budget B`) drives only the first B length
units of every selected path per round, so all methods cover the same distance in the same number
of rounds. It uses the same seeds as the main run (seed = shape index * 100 + variant), so every
mission pairs with its unbudgeted counterpart in the main DB.

Compared (final round, mean over shapes of the per-shape variant mean, 95 % bootstrap CI):
  1  with budget:      E(method) - E(lintsvec)                      <- the causal answer
  2  without budget:   E(method) - E(lintsvec), same shapes/variants  <- the original gap
  3  offline proxy:    unbudgeted paths cut to the budget run's total length (as in
                       `analyze_lintsvec_advantage.py`) -> does the cheap proxy predict 1?
  4  per method:       E(with budget) - E(without budget)

Output (--out_dir, default <budget dir>/analysis): budget_experiment.png, budget_paired.csv,
budget_per_round.csv, budget_lengths.csv

    python analyze_budget_experiment.py --budget_db plots/exploration_comparison_budget5/exploration_comparison_budget5.db
"""
import argparse
import os
import sqlite3
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from analyze_lintsvec_advantage import Scorer, arc_len, open_ro, prefix   # noqa: E402
from plot_exploration_summary import COLOR, SHORT, SPINE, TEXT, MUTED      # noqa: E402

MAIN_DB = os.path.join(HERE, 'plots', 'exploration_comparison', 'exploration_comparison.db')
BUDGET_DB = os.path.join(HERE, 'plots', 'exploration_comparison_budget5', 'exploration_comparison_budget5.db')
METRICS = ('E_truth', 'swept06', 'belief_rmse', 'path_len', 'seg_len')


def load(db_path, methods, kernels, variants=None):
    """Per-round metric rows plus the concatenated driven path of every run."""
    db = open_ro(db_path)
    q = (f"SELECT id, shape, kernel, method, variant FROM runs WHERE method IN ({','.join('?' * len(methods))}) "
         f"AND kernel IN ({','.join('?' * len(kernels))})")
    rows, paths = [], {}
    for rid, sh, k, m, v in db.execute(q, list(methods) + list(kernels)).fetchall():
        if variants is not None and v not in variants:
            continue
        segs = []
        for rec in db.execute(f"SELECT round, {','.join(METRICS)}, segment FROM rounds WHERE run_id=? ORDER BY round",
                              (rid,)):
            rows.append(dict(shape=sh, kernel=k, method=m, variant=v, round=rec[0],
                             **dict(zip(METRICS, rec[1:1 + len(METRICS)]))))
            segs.append(np.frombuffer(rec[-1], np.float32).reshape(-1, 2))
        paths[(sh, k, m, v)] = np.concatenate(segs)
    return pd.DataFrame(rows), paths, db


def paired(df, col, ref, rng, label):
    """Per method: mean over shapes of (method - ref) of column `col`, bootstrap CI."""
    out = []
    for k in df.kernel.unique():
        d = df[df.kernel == k]
        base = d[d.method == ref].set_index(['shape', 'variant'])[col]
        for m in d.method.unique():
            if m == ref:
                continue
            x = (d[d.method == m].set_index(['shape', 'variant'])[col] - base).dropna().groupby('shape').mean().values
            if len(x) == 0:
                continue
            b = rng.choice(x, (4000, len(x))).mean(1)
            out.append(dict(comparison=label, kernel=k, method=m, delta=x.mean(), ci_lo=np.percentile(b, 2.5),
                            ci_hi=np.percentile(b, 97.5), n_shapes=len(x)))
    return out


def style(ax):
    ax.set_facecolor('white')
    for s in ax.spines.values():
        s.set_color(SPINE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(alpha=0.2)
    ax.title.set_color(TEXT)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--budget_db', default=BUDGET_DB)
    p.add_argument('--main_db', default=MAIN_DB)
    p.add_argument('--out_dir', default=None)
    a = p.parse_args()
    out_dir = a.out_dir or os.path.join(os.path.dirname(os.path.abspath(a.budget_db)), 'analysis')
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(0)

    bdb = open_ro(a.budget_db)
    budget = dict(bdb.execute('SELECT key, value FROM meta').fetchall()).get('seg_budget', 'None')
    b_val = float(budget) if budget not in ('None', '') else float('nan')
    methods = [r[0] for r in bdb.execute('SELECT DISTINCT method FROM runs')]
    kernels = [r[0] for r in bdb.execute('SELECT DISTINCT kernel FROM runs')]
    variants = sorted(r[0] for r in bdb.execute('SELECT DISTINCT variant FROM runs'))
    order = [m for m in ('lintsvec', 'linadam', 'unet630', 'old500', 'dit630', 'selfsup') if m in methods]
    B, Bpaths, _ = load(a.budget_db, order, kernels)
    F, Fpaths, fdb = load(a.main_db, order, kernels, set(variants))
    # only missions present in BOTH runs (a stopped budget run may be incomplete)
    keys = set(Bpaths) & set(Fpaths)
    B = B[B[['shape', 'kernel', 'method', 'variant']].apply(tuple, axis=1).isin(keys)]
    F = F[F[['shape', 'kernel', 'method', 'variant']].apply(tuple, axis=1).isin(keys)]
    print(f'budget {budget}: {len(keys)} paired missions, methods {order}, kernels {kernels}, variants {variants}')

    # offline proxy: unbudgeted path cut to the budgeted path's total length
    sc = Scorer(fdb)
    proxy = [dict(shape=sh, kernel=k, method=m, variant=v,
                  E_truth=sc.E(prefix(Fpaths[(sh, k, m, v)], arc_len(Bpaths[(sh, k, m, v)])), sh))
             for (sh, k, m, v) in keys]
    proxy = pd.DataFrame(proxy)

    fb, ff = B[B['round'] == B['round'].max()], F[F['round'] == F['round'].max()]
    rows = (paired(fb, 'E_truth', 'lintsvec', rng, 'with budget')
            + paired(ff, 'E_truth', 'lintsvec', rng, 'without budget')
            + paired(proxy, 'E_truth', 'lintsvec', rng, 'offline proxy (cut to same length)'))
    both = pd.concat([fb.assign(method=fb.method + '|b'), ff.assign(method=ff.method + '|f')])
    for m in order:
        x = both[both.method.isin([m + '|b', m + '|f'])].copy()
        x['method'] = x.method.map({m + '|b': 'b', m + '|f': 'f'})
        for r in paired(x, 'E_truth', 'f', rng, 'budget - no budget'):
            rows.append({**r, 'method': m})
    pv = pd.DataFrame(rows)
    pv.to_csv(os.path.join(out_dir, 'budget_paired.csv'), index=False)
    per_round = pd.concat([B.assign(run='with budget'), F.assign(run='without budget')]).groupby(
        ['run', 'kernel', 'method', 'round'])[list(METRICS)].mean().reset_index()
    per_round.to_csv(os.path.join(out_dir, 'budget_per_round.csv'), index=False)
    lens = B.groupby(['kernel', 'method']).agg(seg_len_mean=('seg_len', 'mean'),
                                               share_below_budget=('seg_len', lambda s: (s < 0.97 * b_val).mean()),
                                               path_len_final=('path_len', 'max')).reset_index()
    lens.to_csv(os.path.join(out_dir, 'budget_lengths.csv'), index=False)

    # ---- figure
    k = kernels[0]
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.8))
    ax = axs[0]
    nets = [m for m in order if m != 'lintsvec']
    for j, m in enumerate(nets):
        for dy, comp, col, mk in ((-0.22, 'without budget', '#1565C0', 'o'),
                                  (0.0, 'offline proxy (cut to same length)', '#9E9E9E', 's'),
                                  (0.22, 'with budget', '#00C853', 'D')):
            r = pv[(pv.comparison == comp) & (pv.kernel == k) & (pv.method == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.errorbar([r.delta], [j + dy], xerr=[[r.delta - r.ci_lo], [r.ci_hi - r.delta]], fmt=mk, color=col,
                        ms=6, lw=2, label=comp if j == 0 else None)
    ax.axvline(0, color='#555', lw=1)
    ax.set_yticks(range(len(nets)))
    ax.set_yticklabels([SHORT[m] for m in nets], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('final E(method) - E(lin+TSVEC) vs. GT   (> 0: lin+TSVEC better)')
    ax.set_title(f'Gap to lin+TSVEC: original, offline proxy, and with a fixed budget of {budget} per round', fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc='lower right')
    style(ax)
    ax = axs[1]
    for m in order:
        for run, ls in (('without budget', '--'), ('with budget', '-')):
            x = per_round[(per_round.run == run) & (per_round.kernel == k) & (per_round.method == m)]
            ax.plot(x['round'], x.E_truth, ls, color=COLOR[m], lw=2 if run == 'with budget' else 1.3,
                    label=SHORT[m] if run == 'with budget' else None)
    ax.set_xticks(sorted(per_round['round'].unique()))
    ax.set_xlabel('round')
    ax.set_ylabel('E vs. GT (path driven so far)')
    ax.set_title('Per round: solid = with budget, dashed = without', fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    ax = axs[2]
    for m in order:
        for run, ls in (('without budget', '--'), ('with budget', '-')):
            x = per_round[(per_round.run == run) & (per_round.kernel == k) & (per_round.method == m)]
            ax.plot(x['round'], x.path_len, ls, color=COLOR[m], lw=2 if run == 'with budget' else 1.3)
    ax.set_xticks(sorted(per_round['round'].unique()))
    ax.set_xlabel('round')
    ax.set_ylabel('path length driven so far')
    ax.set_title('Distance driven: equalised by the budget', fontsize=9)
    style(ax)
    fig.suptitle(f'Budget experiment ({k.upper()} belief, {len(variants)} variants x {B["shape"].nunique()} shapes): '
                 f'does lin+TSVEC still lead when every method drives the same distance per round?',
                 color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'budget_experiment.png'), dpi=140, facecolor='white', bbox_inches='tight')
    print('wrote', out_dir)
    print(pv.round(2).to_string())
    print(lens.round(2).to_string())


if __name__ == '__main__':
    main()
