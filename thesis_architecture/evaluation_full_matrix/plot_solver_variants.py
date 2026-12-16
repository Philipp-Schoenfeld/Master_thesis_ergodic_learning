#!/usr/bin/env python3
r"""
plot_solver_variants.py
=======================
Initialisation x solver matrix of the stress-test plans (known target, start (0.5, 0.5), budget 4,
8 candidates, 1000-iteration traces, 126 stress shapes x 2 variants, paired seeds), from stored
traces only (no torch). Separates the two reasons why the initialisations end on different
plateaus: the solver's temperature (TSVEC-SVGD at beta 1 samples a nearly flat exp(-V) near good
solutions, the kernel repulsion pushes the swarm back up) and the initialisation's basin.

  results/stress_test_L40/plans.db         lintsvec, linadam, unet630, dit630 (TSVEC beta 1 / Adam)
  results/stress_test_L40_solver/plans.db  lintsvec_b100, unet630_b100, dit630_b100 (TSVEC beta 100),
                                           unet630_adam, dit630_adam (Adam-SVGD beta 100)

Output (results/solver_variants/):
  solver_matrix_convergence.png   rows: planned / executed objective; columns: initialisation;
                                  one curve per solver (median + IQR over paired plans)
  solver_matrix.csv               per (init, solver): error at 0/25/100/1000 iterations (planned,
                                  executed), share of plans rising > 20 % after their minimum,
                                  iteration of the minimum
  solver_matrix_families.csv      final planned / executed error per stress family
  solver_matrix_paired.csv        share of plans where solver A ends below solver B (same init)

    python plot_solver_variants.py
"""
import argparse
import csv
import os
import re
import sqlite3

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
INITS = {'lin': 'Linear init (8 straight rays)', 'unet': 'U-Net λ=630 init', 'dit': 'DiT λ=630 init'}
#: solver -> (label, colour, line style); colours = validated categorical slots 1-3 of the dataviz
#: reference palette, line style as second encoding
SOLVERS = {'tsvec1': ('TSVEC-SVGD, β = 1 (current)', '#257de0', '-'),
           'tsvec100': ('TSVEC-SVGD, β = 100', '#f47230', '--'),
           'adam100': ('Adam-SVGD, β = 100', '#00b894', '-.')}
#: (init, solver) -> method name in the plan DBs
CELL = {('lin', 'tsvec1'): 'lintsvec', ('lin', 'tsvec100'): 'lintsvec_b100', ('lin', 'adam100'): 'linadam',
        ('unet', 'tsvec1'): 'unet630', ('unet', 'tsvec100'): 'unet630_b100', ('unet', 'adam100'): 'unet630_adam',
        ('dit', 'tsvec1'): 'dit630', ('dit', 'tsvec100'): 'dit630_b100', ('dit', 'adam100'): 'dit630_adam'}
FAMILIES = ('islands', 'far', 'imbalance', 'thin', 'strokes', 'rings', 'multiscale')
TEXT, MUTED, SPINE = '#1A1A2E', '#555555', '#CCCCCC'
ZERO_AT = 0.7


def load(paths):
    """-> method -> (shape, variant) -> (iters, planned (its, cand), executed (its, cand))."""
    out = {}
    for p in paths:
        if not os.path.isfile(p):
            print(f'  (missing, skipped: {p})')
            continue
        c = sqlite3.connect(f'file:{os.path.abspath(p)}?mode=ro', uri=True)
        for sh, m, v, its, conv, cex in c.execute(
                'SELECT shape, method, variant, iters, conv, conv_exec FROM plans WHERE conv IS NOT NULL'):
            it = np.frombuffer(its, dtype=np.int32).astype(int)
            out.setdefault(m, {})[(sh, v)] = (it, np.frombuffer(conv, dtype=np.float32).reshape(len(it), -1),
                                              np.frombuffer(cex, dtype=np.float32).reshape(len(it), -1))
        c.close()
    return out


def best_curves(P, m, keys, executed):
    """Best candidate per logged iteration. Planned: min over candidates. Executed: the executed
    error of the candidate that is best in the PLAN (what the mission would drive)."""
    ys = []
    for k in keys:
        it, cv, ce = P[m][k]
        ys.append(ce[np.arange(len(it)), cv.argmin(1)] if executed else cv.min(1))
    return P[m][keys[0]][0], np.stack(ys)


def style(ax):
    ax.set_facecolor('white')
    for s in ax.spines.values():
        s.set_color(SPINE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(alpha=0.2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--plan_dbs', default=','.join([
        os.path.join(_here, 'results', 'stress_test_L40', 'plans.db'),
        os.path.join(_here, 'results', 'stress_test_L40_solver', 'plans.db')]))
    p.add_argument('--out_dir', default=os.path.join(_here, 'results', 'solver_variants'))
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    P = load(a.plan_dbs.split(','))
    cells = {c: m for c, m in CELL.items() if m in P}
    keys = sorted(set.intersection(*(set(P[m]) for m in cells.values())))
    print(f'cells with data: {sorted(cells.values())}; paired plans: {len(keys)}')
    fam = np.array([re.match(r'^stress_([a-z]+)_', k[0]).group(1) for k in keys])

    # -- figure: rows planned / executed, columns = initialisation
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6), facecolor='white', sharey='row')
    for r, executed in enumerate((False, True)):
        for cidx, init in enumerate(INITS):
            ax = axes[r, cidx]
            for sol, (lab, colr, ls) in SOLVERS.items():
                m = cells.get((init, sol))
                if m is None:
                    continue
                it, Y = best_curves(P, m, keys, executed)
                x = np.where(it == 0, ZERO_AT, it).astype(float)
                ax.fill_between(x, np.quantile(Y, 0.25, 0), np.quantile(Y, 0.75, 0), color=colr, alpha=0.10, lw=0)
                ax.plot(x, np.median(Y, 0), color=colr, ls=ls, lw=2.0, label=lab)
            ax.set_xscale('log')
            ax.set_yscale('log')
            if r == 0:
                ax.set_title(INITS[init], fontsize=10, color=TEXT)
            if r == 1:
                ax.set_xlabel(f'refinement iterations (0 drawn at {ZERO_AT})', fontsize=8.5, color=MUTED)
            if cidx == 0:
                ax.set_ylabel(('executed: cut to the budget, constant speed\n' if executed else
                               'planned objective (B-spline time)\n') + 'ergodic error of the best candidate',
                              fontsize=8.5, color=MUTED)
            style(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle('Initialisation x solver: ergodic error over the refinement iterations\n'
                 f'known target, single plan from (0.5, 0.5), path budget 4, 8 candidates, {len(keys)} paired plans '
                 '(126 stress shapes x 2 variants); median and IQR; executed = the plan-best candidate as driven',
                 fontsize=10.5, color=TEXT)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    path = os.path.join(a.out_dir, 'solver_matrix_convergence.png')
    fig.savefig(path, dpi=140, facecolor='white')
    plt.close(fig)
    print('  saved', path)

    # -- tables
    rows, frows = [], []
    final = {}
    for (init, sol), m in cells.items():
        it, Yp = best_curves(P, m, keys, False)
        _, Ye = best_curves(P, m, keys, True)
        at = {n: int(np.searchsorted(it, n)) for n in (0, 25, 100, 1000)}
        mn, am = Yp.min(1), Yp.argmin(1)
        final[(init, sol)] = (Yp[:, -1], Ye[:, -1])
        rows.append(dict(init=init, solver=sol, method=m, n_plans=len(keys),
                         **{f'planned_{n}': float(np.median(Yp[:, j])) for n, j in at.items()},
                         **{f'executed_{n}': float(np.median(Ye[:, j])) for n, j in at.items()},
                         share_rise_20pct=float(np.mean(Yp[:, -1] > 1.2 * mn)),
                         median_iter_of_min=float(np.median(it[am]))))
        for f in FAMILIES:
            s = fam == f
            frows.append(dict(init=init, solver=sol, family=f, n_plans=int(s.sum()),
                              planned_final=float(np.median(Yp[s, -1])), executed_final=float(np.median(Ye[s, -1]))))
    for name, rr in (('solver_matrix.csv', rows), ('solver_matrix_families.csv', frows)):
        with open(os.path.join(a.out_dir, name), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
    prow = []
    for init in INITS:
        for sa in SOLVERS:
            for sb in SOLVERS:
                if sa < sb and (init, sa) in final and (init, sb) in final:
                    for k, lab in ((0, 'planned'), (1, 'executed')):
                        prow.append(dict(init=init, solver_a=sa, solver_b=sb, objective=lab,
                                         share_a_below_b=float(np.mean(final[(init, sa)][k] < final[(init, sb)][k]))))
    with open(os.path.join(a.out_dir, 'solver_matrix_paired.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(prow[0]))
        w.writeheader()
        w.writerows(prow)

    print(f"\n{'init':5s} {'solver':9s} {'pl@0':>7s} {'pl@25':>7s} {'pl@100':>7s} {'pl@1000':>8s} "
          f"{'ex@25':>7s} {'ex@1000':>8s} {'rise>20%':>8s} {'it@min':>7s}")
    for r in rows:
        print(f"{r['init']:5s} {r['solver']:9s} {r['planned_0']:7.3f} {r['planned_25']:7.3f} {r['planned_100']:7.3f} "
              f"{r['planned_1000']:8.3f} {r['executed_25']:7.3f} {r['executed_1000']:8.3f} "
              f"{r['share_rise_20pct']:8.0%} {r['median_iter_of_min']:7.0f}")
    print('->', a.out_dir)


if __name__ == '__main__':
    main()
