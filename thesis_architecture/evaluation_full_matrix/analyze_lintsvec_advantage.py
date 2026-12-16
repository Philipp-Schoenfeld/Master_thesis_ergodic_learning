#!/usr/bin/env python3
r"""
analyze_lintsvec_advantage.py
=============================
Follow-up of `analyze_init_vs_path_length.py`: where does the lead of "linear init + TSVEC" over
the network initialisations (+ the same TSVEC) come from? Everything is recomputed offline from
the driven segments stored in the DBs (no torch model, no mission is re-run); the recomputed final
E vs. GT matches the stored `E_truth` exactly.

Parts (one panel each in `lintsvec_advantage.png`, numbers in the CSVs):
  A  equal distance, benchmark WITHOUT obstacles: every driven path cut to the same arc length
     (the shortest of the compared methods for that shape / variant / kernel), E vs. GT recomputed
  B  the same for the benchmark WITH obstacles (dice6)
  C  per-round gap (mean of the networks - lin+TSVEC) of E vs. GT
  D  iteration sweep (Attentive kernel): E vs. GT after the first 20 length units driven, per
     number of SVGD iterations -> how refinement changes the per-distance efficiency
  E  round 0: the target is identical in every mission (no measurement yet); lin+TSVEC drives one
     deterministic path, the networks a different sample each time (text panel + CSV)
  F  candidate diversity from the convergence traces: spread of the 8 candidates before / after
     refinement and whether the initially best candidate is still best

    python analyze_lintsvec_advantage.py [--obst_db <path>]
"""
import argparse
import glob
import hashlib
import math
import os
import sqlite3
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402
import torch                      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ergodic_energy_torch import coeffs_from_points                      # noqa: E402
from metrics_explore_exploit import ExploreExploitErgodic                # noqa: E402
from plot_exploration_summary import COLOR, KERNEL_NAME, SHORT, SPINE, TEXT, MUTED   # noqa: E402

FREE_DB = os.path.join(HERE, 'plots', 'exploration_comparison', 'exploration_comparison.db')
OBST_DB = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'transfer', '2026-11-17_obstacle_benchmark',
                       'thesis_architecture', 'evaluation_full_matrix', 'plots',
                       'exploration_comparison_obstacles_dice6_r0.08',
                       'exploration_comparison_obstacles_dice6_r0.08.db')
SWEEP_DB = os.path.join(HERE, 'results', 'convergence_tests_main', 'sweep.db')
TRACE_DIR = os.path.join(HERE, 'results', 'convergence_tests_main', 'trace')
NETS = ('unet630', 'old500', 'dit630', 'selfsup')
FREE_METHODS = ('lintsvec', 'linadam') + NETS
OBST_METHODS = FREE_METHODS + ('lm1300', 'unet1890')
KERNELS = ('rbf', 'ak')
SWEEP_L = 20.0


class Scorer:
    """E vs. GT of arbitrary point sets, exactly as `Evaluator.round_metrics` computes `E_truth`."""

    def __init__(self, db):
        self.ee = ExploreExploitErgodic(device='cpu')
        self.W = (self.ee.w * 0.5 * self.ee.Lambda).double()
        self.gt = {sh: self.ee.target_coeffs(torch.from_numpy(
            np.frombuffer(b, np.float32).reshape(res, res).copy())).double()
            for sh, res, b in db.execute('SELECT shape, res, truth FROM truths')}

    def coeffs(self, pts):
        return coeffs_from_points(torch.from_numpy(np.ascontiguousarray(pts)).unsqueeze(0),
                                  self.ee.k_idx)[0].double()

    def E(self, pts, shape):
        return float((self.W * (self.coeffs(pts) - self.gt[shape]) ** 2).sum())


def arc_len(d):
    return float(np.linalg.norm(np.diff(d, axis=0), axis=1).sum())


def prefix(d, L):
    """Points of `d` (uniform in arc length, as stored) within the first L length units."""
    cl = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))])
    return d[cl <= L + 1e-9]


def open_ro(path):
    return sqlite3.connect('file:' + os.path.abspath(path).replace(os.sep, '/') + '?mode=ro', uri=True)


def driven_paths(db, methods):
    out = {}
    q = f"SELECT id, shape, kernel, method, variant FROM runs WHERE method IN ({','.join('?' * len(methods))})"
    for rid, sh, k, m, v in db.execute(q, list(methods)).fetchall():
        segs = [np.frombuffer(s, np.float32).reshape(-1, 2)
                for (s,) in db.execute('SELECT segment FROM rounds WHERE run_id=? ORDER BY round', (rid,))]
        out[(sh, k, m, v)] = np.concatenate(segs)
    return out


def equal_distance(db_path, methods):
    db = open_ro(db_path)
    sc, P = Scorer(db), driven_paths(db, methods)
    rows = []
    for sh, k, v in sorted({(a, b, d) for a, b, _, d in P}):
        if not all((sh, k, m, v) in P for m in methods):
            continue
        L = {m: arc_len(P[(sh, k, m, v)]) for m in methods}
        Lmin = min(L.values())
        for m in methods:
            d = P[(sh, k, m, v)]
            rows.append(dict(shape=sh, kernel=k, variant=v, method=m, path_len=L[m], L_common=Lmin,
                             E_full=sc.E(d, sh), E_equal_dist=sc.E(prefix(d, Lmin), sh)))
    return pd.DataFrame(rows)


def paired_vs_lintsvec(df, methods, rng):
    """Mean over shapes (variants averaged first) of E(method) - E(lintsvec), bootstrap 95 % CI."""
    rows = []
    for k in KERNELS:
        d = df[df.kernel == k]
        base = d[d.method == 'lintsvec'].set_index(['shape', 'variant'])
        for m in methods:
            if m == 'lintsvec':
                continue
            o = d[d.method == m].set_index(['shape', 'variant'])
            for c in ('E_full', 'E_equal_dist'):
                x = (o[c] - base[c]).dropna().groupby('shape').mean().values
                bm = rng.choice(x, (4000, len(x))).mean(1)
                rows.append(dict(kernel=k, method=m, kind=c, delta=x.mean(),
                                 ci_lo=np.percentile(bm, 2.5), ci_hi=np.percentile(bm, 97.5)))
    return pd.DataFrame(rows)


def sweep_equal_distance(path):
    db = open_ro(path)
    sc = Scorer(db)
    rows = []
    for rid, sh, k, m, v in db.execute('SELECT id, shape, kernel, method, variant FROM runs').fetchall():
        d = np.concatenate([np.frombuffer(s, np.float32).reshape(-1, 2) for (s,) in
                            db.execute('SELECT segment FROM rounds WHERE run_id=? ORDER BY round', (rid,))])
        meth, it = m.split('@')
        L = arc_len(d)
        rows.append(dict(shape=sh, kernel=k, method=meth, iters=int(it), variant=v, path_len=L,
                         E_full=sc.E(d, sh), E_at_L=sc.E(prefix(d, SWEEP_L), sh) if L >= SWEEP_L else np.nan))
    return pd.DataFrame(rows)


def round0(path, methods):
    db = open_ro(path)
    sc = Scorer(db)
    phi_hashes, rows = set(), []
    q = f"SELECT id, method FROM runs WHERE method IN ({','.join('?' * len(methods))})"
    for rid, m in db.execute(q, list(methods)).fetchall():
        sb, pb = db.execute('SELECT segment, phi FROM rounds WHERE run_id=? AND round=0', (rid,)).fetchone()
        phi_hashes.add(hashlib.md5(pb).hexdigest())
        seg = np.frombuffer(sb, np.float32).reshape(-1, 2)
        rows.append(dict(method=m, h=hashlib.md5(np.round(seg, 4).tobytes()).hexdigest(), seg=seg))
    out = []
    for m in methods:
        u = {r['h']: r['seg'] for r in rows if r['method'] == m}
        e = [np.mean([sc.E(s, sh) for sh in sc.gt]) for s in u.values()]
        out.append(dict(method=m, distinct_round0_paths=len(u), mean_len=np.mean([arc_len(s) for s in u.values()]),
                        E_vs_all_shapes_mean=np.mean(e), E_vs_all_shapes_best=np.min(e)))
    return pd.DataFrame(out), len(phi_hashes)


def diversity(trace_dir):
    from scipy.stats import spearmanr
    rows = []
    for p in sorted(glob.glob(os.path.join(trace_dir, '*.npz'))):
        m, k, sh = os.path.basename(p)[:-4].split('__')
        conv = np.load(p)['conv']            # (round, iteration, candidate): E vs. the round's target
        for r in range(conv.shape[0]):
            c0, c1 = conv[r, 0], conv[r, -1]
            rows.append(dict(method=m, kernel=k, shape=sh, round=r, median_over_best_init=np.median(c0) / c0.min(),
                             median_over_best_final=np.median(c1) / c1.min(), rank_corr_init_final=spearmanr(c0, c1)[0],
                             init_best_stays_best=float(np.argmin(c0) == np.argmin(c1))))
    return pd.DataFrame(rows).groupby(['kernel', 'method']).mean(numeric_only=True).reset_index()


# --------------------------------------------------------------------------- plotting
def style(ax):
    ax.set_facecolor('white')
    for s in ax.spines.values():
        s.set_color(SPINE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(alpha=0.2)
    ax.title.set_color(TEXT)


def panel_paired(ax, pv, methods, title):
    ms = [m for m in methods if m != 'lintsvec']
    for j, m in enumerate(ms):
        for dk, k in ((-0.2, 'rbf'), (0.2, 'ak')):
            for c, mk, col in (('E_full', 'o', '#1565C0'), ('E_equal_dist', 'D', '#00C853')):
                r = pv[(pv.kernel == k) & (pv.method == m) & (pv.kind == c)].iloc[0]
                y = j + dk + (0.07 if c == 'E_equal_dist' else -0.07)
                ax.errorbar([r.delta], [y], xerr=[[r.delta - r.ci_lo], [r.ci_hi - r.delta]], fmt=mk, color=col,
                            ms=5, lw=1.6, alpha=1.0 if k == 'rbf' else 0.55)
    ax.axvline(0, color='#555', lw=1)
    ax.set_yticks(range(len(ms)))
    ax.set_yticklabels([SHORT[m] for m in ms], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('E(method) - E(lin+TSVEC) vs. GT   (> 0: lin+TSVEC better)')
    ax.set_title(title, fontsize=9)
    style(ax)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--free_db', default=FREE_DB)
    p.add_argument('--obst_db', default=OBST_DB)
    p.add_argument('--sweep_db', default=SWEEP_DB)
    p.add_argument('--out_dir', default=os.path.join(HERE, 'plots', 'exploration_comparison',
                                                      'analysis_lintsvec_advantage'))
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(0)

    free = equal_distance(a.free_db, FREE_METHODS)
    pv_free = paired_vs_lintsvec(free, FREE_METHODS, rng)
    have_obst = os.path.isfile(a.obst_db)
    if have_obst:
        obst = equal_distance(a.obst_db, OBST_METHODS)
        pv_obst = paired_vs_lintsvec(obst, OBST_METHODS, rng)
        obst.to_csv(os.path.join(a.out_dir, 'equal_distance_obstacles_runs.csv'), index=False)
        pv_obst.to_csv(os.path.join(a.out_dir, 'equal_distance_obstacles_paired.csv'), index=False)
    free.to_csv(os.path.join(a.out_dir, 'equal_distance_free_runs.csv'), index=False)
    pv_free.to_csv(os.path.join(a.out_dir, 'equal_distance_free_paired.csv'), index=False)
    sweep = sweep_equal_distance(a.sweep_db)
    sweep.to_csv(os.path.join(a.out_dir, 'sweep_equal_distance_runs.csv'), index=False)
    r0, n_phi0 = round0(a.free_db, FREE_METHODS)
    r0.to_csv(os.path.join(a.out_dir, 'round0_paths.csv'), index=False)
    div = diversity(TRACE_DIR)
    div.to_csv(os.path.join(a.out_dir, 'candidate_diversity.csv'), index=False)
    metrics = pd.read_csv(os.path.join(HERE, 'plots', 'exploration_comparison', 'extended', 'metrics_all.csv'))

    fig, axs = plt.subplots(2, 3, figsize=(20, 11))
    panel_paired(axs[0, 0], pv_free, FREE_METHODS,
                 'A  Without obstacles: raw final E (blue circles) vs. after the same distance (green diamonds)\n'
                 'solid = RBF, pale = AK; 95 % bootstrap CI over shapes')
    if have_obst:
        panel_paired(axs[0, 1], pv_obst, OBST_METHODS, 'B  With obstacles (dice6): same comparison')
    # C per-round gap
    ax = axs[0, 2]
    for k, ls in (('rbf', '-'), ('ak', '--')):
        d = metrics[(metrics.kernel == k) & metrics.method.isin(FREE_METHODS)]
        pt = d.pivot_table(index='method', columns='round', values='E_truth', aggfunc='mean')
        for m in NETS + ('linadam',):
            ax.plot(pt.columns, pt.loc[m] - pt.loc['lintsvec'], ls, color=COLOR[m], lw=1.6,
                    label=f'{SHORT[m]}' if k == 'rbf' else None)
    ax.axhline(0, color='#555', lw=1)
    ax.set_xticks(range(5))
    ax.set_xlabel('round')
    ax.set_ylabel('E(method) - E(lin+TSVEC) vs. GT, path driven so far')
    ax.set_title('C  Gap per round (solid = RBF, dashed = AK): created in rounds 0-1, then shrinking', fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    # D sweep at equal distance
    ax = axs[1, 0]
    for m in sweep.method.unique():
        x = sweep[sweep.method == m].groupby('iters').E_at_L.mean()
        ax.plot(np.maximum(x.index, 1), x.values, '-o', ms=4, color=COLOR[m], label=SHORT[m])
    ax.set_xscale('log')
    ax.set_xlabel('SVGD iterations per round (0 plotted at 1)')
    ax.set_ylabel(f'E vs. GT after the first {SWEEP_L:.0f} length units')
    ax.set_title(f'D  Iteration sweep (AK, 3 variants): E after the same distance. Raw network samples are best,\n'
                 f'refinement lowers their per-distance efficiency (U-Net 500 / Self-sup. at 0 it.: ~22 % of runs\n'
                 f'shorter than {SWEEP_L:.0f} and left out; shorter segments also mean more replanning per distance)',
                 fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    # E round 0
    ax = axs[1, 1]
    ax.axis('off')
    lines = [f'E  Round 0 (no measurement yet): {n_phi0} distinct target(s) over all missions', '']
    lines.append(f'{"method":<10}{"distinct paths":>15}{"length":>9}{"E mean":>9}{"E best":>9}')
    for _, r in r0.iterrows():
        lines.append(f'{SHORT[r.method]:<10}{r.distinct_round0_paths:>15d}{r.mean_len:>9.2f}'
                     f'{r.E_vs_all_shapes_mean:>9.2f}{r.E_vs_all_shapes_best:>9.2f}')
    lines += ['', 'E = mean E vs. GT of a round-0 path over all 25 shapes.',
              'lin+TSVEC drives ONE deterministic path in every mission;',
              'the networks draw a new sample each time (mean worse,',
              'best samples better than the fixed lin+TSVEC path).']
    ax.text(0.0, 1.0, '\n'.join(lines), va='top', family='monospace', fontsize=9, color=TEXT)
    # F diversity
    ax = axs[1, 2]
    dk = div[div.kernel == 'ak'].set_index('method')
    ms = [m for m in FREE_METHODS if m in dk.index]
    xs = np.arange(len(ms))
    ax.bar(xs - 0.2, dk.loc[ms, 'median_over_best_init'], 0.4, color=[COLOR[m] for m in ms], alpha=0.45,
           label='before refinement')
    ax.bar(xs + 0.2, dk.loc[ms, 'median_over_best_final'], 0.4, color=[COLOR[m] for m in ms],
           label='after refinement')
    ax.set_xticks(xs)
    ax.set_xticklabels([SHORT[m] for m in ms], fontsize=8)
    ax.set_ylabel('median / best candidate energy (8 candidates)')
    ax.set_title('F  Candidate spread (AK traces): different before, equal after refinement', fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    fig.suptitle('Where the lead of linear init + TSVEC comes from', color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, 'lintsvec_advantage.png'), dpi=140, facecolor='white', bbox_inches='tight')
    print('wrote', a.out_dir)
    print(pv_free.round(2).to_string())
    if have_obst:
        print(pv_obst.round(2).to_string())


if __name__ == '__main__':
    main()
