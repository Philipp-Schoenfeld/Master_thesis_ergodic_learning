#!/usr/bin/env python3
r"""
analyze_plane3d_equal_distance.py
=================================
Offline analysis of the 3D exploration comparison on the flat plane (`run_exploration_comparison_3d.py`).
Nothing is re-run: the driven 3D segments stored in the DB are re-scored with the same 3D cube metric
(`plane3d.Ergodic3D`, K = 10) the benchmark used; the recomputed final E vs. GT is checked against the
stored `E_truth` of the last round.

The driven path lengths differ between methods (self-supervised ~19-20, networks 22-31, baselines ~25
plane units), so the final E of the benchmark mixes "better plan" and "more path". Parts:

  A  equal distance: every driven path (all rounds concatenated) is cut to the same arc length, the
     shortest of the compared methods for that shape / variant / kernel; E vs. GT is recomputed.
     Two method sets: all 12 methods (L ~ 17-20) and without the short self-supervised planner (L ~ 20-23).
  B  paired bootstrap (over shapes) of E(method) - E(lintsvec), full path vs. equal distance
  C  E vs. driven distance: mean E after the first L plane units, L = 2 ... 16
  D  time vs. quality: mean computing time per round (benchmark `t_round`) vs. E at equal distance
  E  2D vs. 3D: E of every shared method relative to Lin+TSVEC in the 2D benchmark and in the 3D one
     (absolute E values are not comparable between 2D and 3D; the ratios to Lin+TSVEC are)

Outputs (--out_dir, default plots/exploration_comparison_3d_flat/analysis_equal_distance):
  equal_distance.png      6 panels
  equal_distance.csv      per run: path_len, L_common, E_full, E_equal_dist (both method sets)
  paired_vs_lintsvec.csv  bootstrap results of part B
  curve_E_vs_distance.csv mean E per method / kernel / L
  ratio_2d_vs_3d.csv      numbers of part E

    python analyze_plane3d_equal_distance.py [--db <3d db>] [--db2d <2D metrics_all.csv>]
"""
import argparse
import os
import sqlite3
import sys

import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402
import torch                      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from plane3d import Ergodic3D, Plane                                            # noqa: E402
from plot_exploration_summary import COLOR, KERNEL_NAME, SHORT, SPINE, TEXT, MUTED   # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
DB_3D = os.path.join(REPO, 'transfer', '2026-11-24_exploration_3d', 'exploration_comparison_3d_flat.db')
CSV_2D = os.path.join(HERE, 'plots', 'exploration_comparison', 'extended', 'metrics_all.csv')
OUT = os.path.join(HERE, 'plots', 'exploration_comparison_3d_flat', 'analysis_equal_distance')
KERNELS = ('rbf', 'ak')
L_GRID = (2, 4, 6, 8, 10, 12, 14, 16)
SHORT_PLANNER = 'selfsup'


def open_ro(path):
    return sqlite3.connect('file:' + os.path.abspath(path).replace(os.sep, '/') + '?mode=ro', uri=True)


def arc_len(d):
    return float(np.linalg.norm(np.diff(d, axis=0), axis=1).sum())


def prefix(d, L):
    """Points of `d` within the first L length units (the stored points are uniform in arc length)."""
    cl = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))])
    return d[cl <= L + 1e-9]


class Scorer3D:
    """E vs. GT of arbitrary 3D point sets, as `Evaluator3D.round_metrics` computes `E_truth`."""

    def __init__(self, db, K, plane_key='flat'):
        self.plane = Plane(plane_key)
        self.ee = Ergodic3D(K=K, device='cpu')
        self.phi_k = {}
        for sh, res, blob in db.execute('SELECT shape, res, truth FROM truths'):
            truth = torch.from_numpy(np.frombuffer(blob, np.float32).reshape(res, res).copy())
            self.phi_k[sh] = self.ee.target_coeffs(truth, self.plane)

    def E(self, pts, shape):
        return float(self.ee.score(torch.from_numpy(np.ascontiguousarray(pts, np.float32)),
                                   self.phi_k[shape])['E_ergodic_total'])


def load_paths(db):
    P, stored = {}, {}
    rows = db.execute('SELECT id, shape, kernel, method, variant FROM runs').fetchall()
    for n, (rid, sh, k, m, v) in enumerate(rows):
        segs = [np.frombuffer(s, np.float32).reshape(-1, 3)
                for (s,) in db.execute('SELECT segment FROM rounds WHERE run_id=? ORDER BY round', (rid,))]
        P[(sh, k, m, v)] = np.concatenate(segs)
        stored[(sh, k, m, v)] = db.execute('SELECT E_truth FROM rounds WHERE run_id=? ORDER BY round DESC LIMIT 1',
                                           (rid,)).fetchone()[0]
        if n % 500 == 0:
            print(f'  loaded {n}/{len(rows)} runs', flush=True)
    return P, stored


def equal_distance(P, sc, s, methods, tag):
    rows = []
    keys = sorted({(a, b, d) for a, b, _, d in P})
    for i, (sh, k, v) in enumerate(keys):
        if not all((sh, k, m, v) in P for m in methods):
            continue
        L = {m: arc_len(P[(sh, k, m, v)]) / s for m in methods}
        Lmin = min(L.values())
        for m in methods:
            d = P[(sh, k, m, v)]
            rows.append(dict(set=tag, shape=sh, kernel=k, variant=v, method=m, path_len=L[m], L_common=Lmin,
                             E_full=sc.E(d, sh), E_equal_dist=sc.E(prefix(d, Lmin * s), sh)))
    return pd.DataFrame(rows)


def curve(P, sc, s):
    rows = []
    for (sh, k, m, v), d in P.items():
        tot = arc_len(d) / s
        for L in L_GRID:
            if tot >= L:
                rows.append(dict(shape=sh, kernel=k, method=m, variant=v, L=L, E=sc.E(prefix(d, L * s), sh)))
    return pd.DataFrame(rows)


def paired_vs_lintsvec(df, rng):
    rows = []
    for tag, g in df.groupby('set'):
        for k in KERNELS:
            d = g[g.kernel == k]
            base = d[d.method == 'lintsvec'].set_index(['shape', 'variant'])
            for m in sorted(d.method.unique()):
                if m == 'lintsvec':
                    continue
                o = d[d.method == m].set_index(['shape', 'variant'])
                for c in ('E_full', 'E_equal_dist'):
                    x = (o[c] - base[c]).dropna().groupby('shape').mean().values
                    bm = rng.choice(x, (4000, len(x))).mean(1)
                    lo, hi = np.percentile(bm, [2.5, 97.5])
                    rows.append(dict(set=tag, kernel=k, method=m, kind=c, delta=x.mean(), ci_lo=lo, ci_hi=hi,
                                     significant=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows)


def ratio_2d_3d(df3, csv2d):
    """E of every shared method / E of Lin+TSVEC, final round, mean over shapes and variants."""
    d3 = df3[df3['round'] == df3['round'].max()]
    out = []
    shared = None
    if os.path.exists(csv2d):
        d2 = pd.read_csv(csv2d)
        d2 = d2[d2['round'] == d2['round'].max()]
        shared = set(d2.method) & set(d3.method)
        for k in KERNELS:
            b2 = d2[(d2.kernel == k) & (d2.method == 'lintsvec')].E_truth.mean()
            b3 = d3[(d3.kernel == k) & (d3.method == 'lintsvec')].E_truth.mean()
            for m in sorted(shared):
                out.append(dict(kernel=k, method=m,
                                ratio_2d=d2[(d2.kernel == k) & (d2.method == m)].E_truth.mean() / b2,
                                ratio_3d=d3[(d3.kernel == k) & (d3.method == m)].E_truth.mean() / b3))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- plotting
def style(ax):
    ax.set_facecolor('white')
    for sp in ax.spines.values():
        sp.set_color(SPINE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(alpha=0.2)
    ax.title.set_color(TEXT)


def panel_equal(ax, df, tag, order):
    g = df[df.set == tag]
    for j, m in enumerate(order):
        for dk, k in ((-0.18, 'rbf'), (0.18, 'ak')):
            x = g[(g.kernel == k) & (g.method == m)].groupby('shape').E_equal_dist.mean().values
            xf = g[(g.kernel == k) & (g.method == m)].groupby('shape').E_full.mean().values
            ci = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
            ax.errorbar([x.mean()], [j + dk], xerr=[[ci], [ci]], fmt='D', color=COLOR.get(m, '#444'), ms=5, lw=1.4,
                        alpha=1.0 if k == 'rbf' else 0.5)
            ax.plot([xf.mean()], [j + dk], 'o', mfc='white', mec=COLOR.get(m, '#444'), ms=5, alpha=1.0 if k == 'rbf' else 0.5)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([SHORT.get(m, m) for m in order], fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.set_xscale('log')
    ax.set_xlabel('E vs. GT, mean over shapes (log); filled = equal distance, open = full path', fontsize=8, color=MUTED)
    lc = g.groupby(['shape', 'kernel', 'variant']).L_common.first().mean()
    ax.set_title(f'A  equal distance, {tag}  (L = {lc:.1f} plane units; light = AK)', fontsize=9, loc='left')
    style(ax)


def panel_paired(ax, pv, tag, kernel):
    p = pv[(pv.set == tag) & (pv.kernel == kernel)]
    ms = sorted(p.method.unique(), key=lambda m: p[(p.method == m) & (p.kind == 'E_equal_dist')].delta.iloc[0])
    for j, m in enumerate(ms):
        for c, mk, col, dy in (('E_full', 'o', '#1565C0', -0.12), ('E_equal_dist', 'D', '#00C853', 0.12)):
            r = p[(p.method == m) & (p.kind == c)].iloc[0]
            ax.errorbar([r.delta], [j + dy], xerr=[[r.delta - r.ci_lo], [r.ci_hi - r.delta]], fmt=mk, color=col,
                        ms=5, lw=1.5, mfc=col if r.significant else 'white')
    ax.axvline(0, color=TEXT, lw=0.8)
    ax.set_yticks(range(len(ms)))
    ax.set_yticklabels([SHORT.get(m, m) for m in ms], fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.set_xscale('symlog', linthresh=1.0)
    ax.set_xlabel('E(method) - E(Lin+TSVEC), 95 % bootstrap CI over shapes; negative = better', fontsize=8, color=MUTED)
    ax.set_title(f'B  paired vs. Lin+TSVEC, {tag}, {KERNEL_NAME[kernel]}\n'
                 f'blue = full path, green = equal distance, open = CI includes 0', fontsize=8.5, loc='left')
    style(ax)


def panel_curve(ax, cv, kernel, methods):
    for m in methods:
        g = cv[(cv.kernel == kernel) & (cv.method == m)].groupby('L').E.mean()
        ax.plot(g.index, g.values, '-o', ms=3, lw=1.8 if m in ('lintsvec', 'dit630', 'unet630') else 1.2,
                color=COLOR.get(m, '#444'), label=SHORT.get(m, m))
    ax.set_yscale('log')
    ax.set_xlabel('driven distance L (plane units)', fontsize=8, color=MUTED)
    ax.set_ylabel('E vs. GT (log)', fontsize=8, color=MUTED)
    ax.set_title(f'C  E after the first L units, {KERNEL_NAME[kernel]}', fontsize=9, loc='left')
    style(ax)


def panel_time(ax, df, tm, tag, kernel, methods):
    g = df[(df.set == tag) & (df.kernel == kernel)]
    for m in methods:
        e = g[g.method == m].groupby('shape').E_equal_dist.mean().mean()
        t = tm[(tm.kernel == kernel) & (tm.method == m)].t_round.mean()
        ax.scatter([t], [e], s=55, color=COLOR.get(m, '#444'), zorder=3)
        ax.annotate(SHORT.get(m, m), (t, e), xytext=(4, 3), textcoords='offset points', fontsize=7, color=TEXT)
    ax.set_xscale('log')
    ax.set_yscale('log')
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
        axis.set_minor_formatter(matplotlib.ticker.LogFormatter(labelOnlyBase=False, minor_thresholds=(2, 0.5)))
    ax.tick_params(which='minor', labelsize=6.5, colors=MUTED)
    ax.set_xlabel('mean time per round (s)', fontsize=8, color=MUTED)
    ax.set_ylabel('E vs. GT at equal distance', fontsize=8, color=MUTED)
    ax.set_title(f'D  time vs. quality, {KERNEL_NAME[kernel]}', fontsize=9, loc='left')
    style(ax)


def panel_ratio(ax, rr):
    if rr.empty:
        ax.text(0.5, 0.5, '2D metrics not found', ha='center', va='center', transform=ax.transAxes)
        style(ax)
        return
    for _, r in rr.iterrows():
        ax.scatter([r.ratio_2d], [r.ratio_3d], s=45, marker='o' if r.kernel == 'rbf' else 's',
                   color=COLOR.get(r.method, '#444'), alpha=0.85, zorder=3)
        ax.annotate(SHORT.get(r.method, r.method), (r.ratio_2d, r.ratio_3d), xytext=(4, 3),
                    textcoords='offset points', fontsize=6.5, color=TEXT)
    lim = [min(rr.ratio_2d.min(), rr.ratio_3d.min()) * 0.8, max(rr.ratio_2d.max(), rr.ratio_3d.max()) * 1.25]
    ax.plot(lim, lim, color=SPINE, lw=1)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('E / E(Lin+TSVEC), 2D benchmark', fontsize=8, color=MUTED)
    ax.set_ylabel('E / E(Lin+TSVEC), 3D benchmark', fontsize=8, color=MUTED)
    ax.set_title('E  relative quality, 2D vs. 3D (circle = RBF, square = AK)', fontsize=9, loc='left')
    style(ax)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--db', default=DB_3D, help='merged 3D benchmark database')
    ap.add_argument('--db2d', default=CSV_2D, help='metrics_all.csv of the 2D benchmark (part E)')
    ap.add_argument('--out_dir', default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    db = open_ro(args.db)
    meta = dict(db.execute('SELECT key, value FROM meta').fetchall())
    sc = Scorer3D(db, K=int(meta['K']), plane_key=meta.get('plane', 'flat'))
    s = sc.plane.s
    print('loading driven paths ...', flush=True)
    P, stored = load_paths(db)

    # sanity: recomputed full-path E equals the stored E_truth of the last round
    chk = [(abs(sc.E(P[key], key[0]) - stored[key]) / max(stored[key], 1e-9)) for key in list(P)[::max(1, len(P) // 60)]]
    print(f'check: recomputed vs. stored E_truth, max rel. dev. over {len(chk)} runs = {max(chk):.2e}')
    assert max(chk) < 1e-3, 'recomputation does not match the benchmark metric'

    methods = sorted({m for _, _, m, _ in P})
    order = ['rw', 'lawn', 'linray', 'gpgoal', 'tsp_fill', 'linadam', 'lintsvec', 'unet630', 'dits_old',
             'nooffset200', 'dit630', 'selfsup']
    order = [m for m in order if m in methods]
    print('A: equal distance ...', flush=True)
    df = pd.concat([equal_distance(P, sc, s, order, 'all methods'),
                    equal_distance(P, sc, s, [m for m in order if m != SHORT_PLANNER], 'without selfsup')])
    df.to_csv(os.path.join(args.out_dir, 'equal_distance.csv'), index=False)
    print('B: paired bootstrap ...', flush=True)
    pv = paired_vs_lintsvec(df, np.random.default_rng(0))
    pv.to_csv(os.path.join(args.out_dir, 'paired_vs_lintsvec.csv'), index=False)
    print('C: E vs. distance ...', flush=True)
    cv = curve(P, sc, s)
    cv.groupby(['kernel', 'method', 'L']).E.mean().reset_index().to_csv(
        os.path.join(args.out_dir, 'curve_E_vs_distance.csv'), index=False)

    rounds = pd.read_csv(os.path.join(HERE, 'plots', 'exploration_comparison_3d_flat', 'metrics_all.csv'))
    rr = ratio_2d_3d(rounds, args.db2d)
    rr.to_csv(os.path.join(args.out_dir, 'ratio_2d_vs_3d.csv'), index=False)

    fig, axs = plt.subplots(3, 2, figsize=(14, 16), facecolor='white')
    panel_equal(axs[0, 0], df, 'all methods', order)
    panel_equal(axs[0, 1], df, 'without selfsup', [m for m in order if m != SHORT_PLANNER])
    panel_paired(axs[1, 0], pv, 'without selfsup', 'rbf')
    panel_paired(axs[1, 1], pv, 'without selfsup', 'ak')
    panel_curve(axs[2, 0], cv, 'ak', order)
    axs[2, 0].legend(fontsize=6.5, ncol=2, frameon=False)
    panel_ratio(axs[2, 1], rr)
    fig.suptitle('3D exploration comparison on the flat plane: equal-distance analysis', color=TEXT, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(os.path.join(args.out_dir, 'equal_distance.png'), dpi=150, facecolor='white')
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(13, 5), facecolor='white')
    panel_time(axs[0], df, rounds, 'without selfsup', 'rbf', [m for m in order if m != SHORT_PLANNER])
    panel_time(axs[1], df, rounds, 'without selfsup', 'ak', [m for m in order if m != SHORT_PLANNER])
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'time_vs_quality.png'), dpi=150, facecolor='white')
    plt.close(fig)

    # console summary
    for tag in ('all methods', 'without selfsup'):
        g = df[df.set == tag]
        t = g.groupby(['kernel', 'method'])[['L_common', 'E_full', 'E_equal_dist']].mean().round(2)
        print(f'\n== {tag}: mean over runs ==\n{t.to_string()}')
    print('\n== significant differences vs. lintsvec at equal distance (without selfsup) ==')
    print(pv[(pv.set == 'without selfsup') & (pv.kind == 'E_equal_dist')].round(3).to_string(index=False))
    print(f'\nwritten to {args.out_dir}')


if __name__ == '__main__':
    main()
