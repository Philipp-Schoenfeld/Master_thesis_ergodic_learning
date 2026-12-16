#!/usr/bin/env python3
r"""
plot_svgd_inference.py
======================
Convergence of the ergodic error over the SVGD iterations for the known-target comparison with
SVGD during inference (`svgd_inference.py`), from stored plan traces only (no torch):

  plan DBs   `run_stress_test.py --parts plan` (single plan = round 0 of the known-target mission,
             start (0.5, 0.5), budget 4, 8 candidates, 1000 refinement iterations, best candidate's
             ergodic error recorded at 27 log-spaced iterations; 126 stress shapes x 2 variants)
             results/stress_test_L40/plans.db          lintsvec, linadam, unet630, dit630 + path baselines
             results/stress_test_L40_isvgd/plans.db    unet630_isvgd, dit630_isvgd
  timing     results/svgd_inference_timing/timing_summary.csv  (`time_svgd_inference.py`, one GPU)

Figures (results/svgd_inference_eval/):
  convergence_planned.png    best-candidate error vs. refinement iterations (planned objective)
  convergence_executed.png   the same, as executed (cut to the budget, constant speed)
  convergence_svgd_steps.png x = all SVGD steps incl. the ones during inference
  convergence_walltime.png   x = wall-clock seconds on the timing GPU (initialisation + iterations)
  convergence_by_family.png  planned objective per stress family
  mission_cost_quality.png   5-round known-target missions of the showcase comparison: planning time per
                             mission vs. final ergodic error, every method (needs the merged mission DB)
Tables: convergence_table.csv (median / IQR per iteration), time_to_reference.csv (iterations and
seconds until a plan is within 10 % of what straight rays + TSVEC reach after 1000 iterations),
mission_cost_quality.csv.

    python plot_svgd_inference.py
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

#: iterative methods in legend order -> (label, colour, line style). Colours: validated categorical
#: slots 1-6 (dataviz reference palette, adjacent pairs pass CVD / normal-vision checks); the line
#: style is the second encoding: dashed = no learned prior, solid = network, solid + markers =
#: network with SVGD during inference
ITER = {
    'lintsvec': ('Linear init + TSVEC (no prior)', '#257de0', '--'),
    'linadam': ('Linear init + Adam-SVGD', '#f47230', '--'),
    'unet630': ('U-Net λ=630, SVGD after inference', '#00b894', '-'),
    'unet630_isvgd': ('U-Net λ=630 + SVGD during inference', '#f2a600', '-'),
    'dit630': ('DiT λ=630, SVGD after inference', '#ee7fac', '-'),
    'dit630_isvgd': ('DiT λ=630 + SVGD during inference', '#008a17', '-'),
}
ISVGD = ('unet630_isvgd', 'dit630_isvgd')
#: model-free baselines with one plan each: grey reference lines, labelled directly
PATH = {'smc': 'Greedy ergodic step', 'tsp_fill': 'TSP, budget-filled', 'cgreedy': 'Greedy coverage',
        'linray': 'Best straight ray'}
REFINER_OF = {'linadam': 'linadam'}            # everything else is refined with TSVEC-SVGD
TEXT, MUTED, SPINE, REF = '#1A1A2E', '#555555', '#CCCCCC', '#8A8A8A'
ZERO_AT = 0.7                                  # where iteration 0 is drawn on the log axis
FAMILY_RE = re.compile(r'^stress_([a-z]+)_')


def load_plans(paths):
    """-> dict method -> dict (shape, variant) -> record (iters, conv, conv_exec, E_truth)."""
    out = {}
    for p in paths:
        if not os.path.isfile(p):
            print(f'  (missing, skipped: {p})')
            continue
        c = sqlite3.connect(f'file:{os.path.abspath(p)}?mode=ro', uri=True)
        for shape, m, v, e, its, conv, cex in c.execute(
                'SELECT shape, method, variant, E_truth, iters, conv, conv_exec FROM plans'):
            rec = dict(E_truth=e)
            if conv is not None:
                it = np.frombuffer(its, dtype=np.int32).astype(int)
                rec.update(iters=it,
                           conv=np.frombuffer(conv, dtype=np.float32).reshape(len(it), -1).min(axis=1),
                           conv_exec=np.frombuffer(cex, dtype=np.float32).reshape(len(it), -1).min(axis=1))
            out.setdefault(m, {}).setdefault((shape, v), rec)
        c.close()
    return out


def load_timing(path):
    """-> dict (method, n_init) -> row, or {} if the timing table is missing."""
    if not os.path.isfile(path):
        print(f'  (no timing table {path}: the wall-clock figure is skipped)')
        return {}
    with open(path, newline='') as f:
        return {(r['method'], int(r['n_init'])): r for r in csv.DictReader(f)}


def style(ax):
    ax.set_facecolor('white')
    for s in ax.spines.values():
        s.set_color(SPINE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(alpha=0.2, which='major')


def curves(plans, method, keys, col):
    """-> (iters, (n_plans, n_iters) array) of the best-candidate error over the given plans."""
    recs = [plans[method][k] for k in keys if k in plans.get(method, {}) and 'iters' in plans[method][k]]
    if not recs:
        return None, None
    it = recs[0]['iters']
    return it, np.stack([r[col] for r in recs])


def common_keys(plans, methods):
    """(shape, variant) pairs present for every method that has data (paired comparison)."""
    sets = [set(plans[m]) for m in methods if m in plans]
    return sorted(set.intersection(*sets)) if sets else []


def draw_refs(ax, plans, keys, min_gap=0.05):
    """Median error of the model-free baselines (one plan each) as grey reference lines.

    Call after the log scale is set: labels are spread in axes fraction so close lines stay legible."""
    refs = []
    for m, lab in PATH.items():
        vals = [plans[m][k]['E_truth'] for k in keys if k in plans.get(m, {})]
        if vals:
            refs.append((float(np.median(vals)), lab))
            ax.axhline(refs[-1][0], color=REF, lw=1.0, ls=':', zorder=1)
    if not refs:
        return
    lo, hi = (np.log10(v) for v in ax.get_ylim())
    refs.sort()
    fr = [(np.log10(y) - lo) / (hi - lo) for y, _ in refs]
    for i in range(1, len(fr)):                         # push labels apart upwards
        fr[i] = max(fr[i], fr[i - 1] + min_gap)
    for (_, lab), f in zip(refs, fr):
        ax.annotate(lab, xy=(1.0, f), xycoords='axes fraction', xytext=(3, 0),
                    textcoords='offset points', fontsize=7, color=MUTED, va='center')


def panel(ax, plans, keys, col, xfun, xlabel, title, refs=True):
    for m, (lab, colr, ls) in ITER.items():
        it, Y = curves(plans, m, keys, col)
        if it is None:
            continue
        x = xfun(m, it)
        med, q1, q3 = (np.median(Y, axis=0), np.quantile(Y, 0.25, axis=0), np.quantile(Y, 0.75, axis=0))
        ax.fill_between(x, q1, q3, color=colr, alpha=0.10, lw=0)
        ax.plot(x, med, color=colr, lw=2.0, ls=ls, label=f'{lab} (n={len(Y)})',
                marker='o' if m in ISVGD else None, ms=4, markevery=3, zorder=3)
    ax.set_xscale('log')
    ax.set_yscale('log')
    if refs:
        draw_refs(ax, plans, keys)
    ax.set_xlabel(xlabel, fontsize=8.5, color=MUTED)
    ax.set_ylabel('ergodic error of the best candidate', fontsize=8.5, color=MUTED)
    ax.set_title(title, fontsize=10, color=TEXT)
    style(ax)


def iter_x(m, it):
    return np.where(it == 0, ZERO_AT, it).astype(float)


def save(fig, out, name, suptitle):
    fig.suptitle(suptitle, fontsize=10.5, color=TEXT)
    h, l = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=[0, 0.09, 0.97, 0.95])
    path = os.path.join(out, name)
    fig.savefig(path, dpi=140, facecolor='white')
    plt.close(fig)
    print('  saved', path)


def load_missions(path):
    """-> dict method -> dict (shape, variant) -> (planning seconds per mission, final ergodic error).
    Planning = initialisation + refinement summed over the rounds (no belief / bookkeeping time)."""
    c = sqlite3.connect(f'file:{os.path.abspath(path)}?mode=ro', uri=True)
    out = {}
    for m, shape, v, tp, e in c.execute(
            'SELECT r.method, r.shape, r.variant, x.tp, x.e FROM runs r JOIN ('
            ' SELECT run_id, SUM(COALESCE(t_init, 0) + COALESCE(t_refine, 0)) AS tp,'
            ' (SELECT E_truth FROM rounds q WHERE q.run_id = o.run_id ORDER BY round DESC LIMIT 1) AS e'
            ' FROM rounds o GROUP BY run_id) x ON x.run_id = r.id WHERE r.kernel = \'rbf\''):
        out.setdefault(m, {})[(shape, v)] = (tp, e)
    c.close()
    return out


def place_labels(ax, fig, items, fs=7.5):
    """Greedy direct labels: per point the first of eight offsets whose text box overlaps no other
    label and no marker (display coordinates)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pts = [ax.transData.transform(p) for _, p, _ in items]
    taken = []
    offsets = [(6, 4, 'left', 'bottom'), (6, -4, 'left', 'top'), (-6, 4, 'right', 'bottom'),
               (-6, -4, 'right', 'top'), (0, 8, 'center', 'bottom'), (0, -8, 'center', 'top'),
               (12, 0, 'left', 'center'), (-12, 0, 'right', 'center')]
    order = sorted(range(len(items)), key=lambda i: -pts[i][1])
    for i in order:
        txt, p, colr = items[i]
        best = None
        for dx, dy, ha, va in offsets:
            t = ax.annotate(txt, p, xytext=(dx, dy), textcoords='offset points', fontsize=fs, color=colr,
                            ha=ha, va=va, zorder=5)
            bb = t.get_window_extent(r).expanded(1.05, 1.15)
            inside = ax.bbox.contains(bb.x0, bb.y0) and ax.bbox.contains(bb.x1, bb.y1)
            hit = not inside or any(bb.overlaps(o) for o in taken) or any(
                bb.contains(*q) for j, q in enumerate(pts) if j != i)
            if not hit:
                best = t
                break
            t.remove()
        if best is None:                          # everything collides: keep the first choice
            dx, dy, ha, va = offsets[0]
            best = ax.annotate(txt, p, xytext=(dx, dy), textcoords='offset points', fontsize=fs, color=colr,
                               ha=ha, va=va, zorder=5)
        taken.append(best.get_window_extent(r).expanded(1.05, 1.15))


T_FLOOR = 0.01                                 # planning times below 10 ms are drawn at 10 ms (log axis)


def plot_mission_cost(missions, out_dir, gpu_note):
    """Scatter of median planning time vs. median final error (IQR whiskers), paired missions."""
    import plot_exploration_summary as pes
    methods = [m for m in pes.METHODS if m in missions]
    keys = sorted(set.intersection(*(set(missions[m]) for m in methods)))
    rows = []
    for m in methods:
        T = np.array([missions[m][k][0] for k in keys])
        E = np.array([missions[m][k][1] for k in keys])
        rows.append(dict(method=m, label=pes.LABEL.get(m, m), n_missions=len(keys),
                         plan_s_median=float(np.median(T)), plan_s_q25=float(np.quantile(T, 0.25)),
                         plan_s_q75=float(np.quantile(T, 0.75)), E_final_median=float(np.median(E)),
                         E_final_q25=float(np.quantile(E, 0.25)), E_final_q75=float(np.quantile(E, 0.75))))
    with open(os.path.join(out_dir, 'mission_cost_quality.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(9.5, 6.2), facecolor='white')
    pos = {}
    for r in rows:
        m = r['method']
        colr = ITER[m][1] if m in ITER else REF
        x, y = max(r['plan_s_median'], T_FLOOR), r['E_final_median']
        pos[m] = (x, y)
        ax.errorbar(x, y, xerr=[[x - max(r['plan_s_q25'], T_FLOOR)], [max(r['plan_s_q75'], T_FLOOR) - x]],
                    yerr=[[y - r['E_final_q25']], [r['E_final_q75'] - y]], fmt='none', ecolor=colr,
                    elinewidth=1.0, alpha=0.45, zorder=2)
        ax.scatter([x], [y], s=70 if m in ITER else 40, color=colr, edgecolor='white', linewidth=2,
                   marker='D' if m in ISVGD else 'o', zorder=4)
    for base, isv in (('unet630', 'unet630_isvgd'), ('dit630', 'dit630_isvgd')):
        if base in pos and isv in pos:
            ax.annotate('', xy=pos[isv], xytext=pos[base], zorder=3,
                        arrowprops=dict(arrowstyle='->', color=MUTED, lw=1.0, shrinkA=6, shrinkB=6))
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(T_FLOOR / 1.6, 2.5 * max(x for x, _ in pos.values()))
    ax.set_xlabel(f'planning time per mission [s] (initialisation + refinement, 5 rounds; < {T_FLOOR:g} s drawn '
                  f'at {T_FLOOR:g} s)', fontsize=8.5,
                  color=MUTED)
    ax.set_ylabel('ergodic error vs. ground truth after the last round', fontsize=8.5, color=MUTED)
    ax.set_title(f'Planning time vs. final ergodicity, {len(keys)} paired missions per method\n'
                 f'known target, 25 showcase shapes x 7 variants, 2 candidates, 25 TSVEC iterations per round, '
                 f'{gpu_note}\nmedian and IQR; diamonds = SVGD during inference, arrow from the same network '
                 'without it', fontsize=9, color=TEXT)
    style(ax)
    fig.tight_layout()
    place_labels(ax, fig, [(pes.SHORT.get(m, m), pos[m], TEXT if m in ITER else MUTED) for m in pos])
    path = os.path.join(out_dir, 'mission_cost_quality.png')
    fig.savefig(path, dpi=140, facecolor='white')
    plt.close(fig)
    print('  saved', path)
    for r in rows:
        print(f"  mission {r['method']:14s} plan {r['plan_s_median']:6.2f}s  E_final {r['E_final_median']:.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--plan_dbs', default=','.join([
        os.path.join(_here, 'results', 'stress_test_L40', 'plans.db'),
        os.path.join(_here, 'results', 'stress_test_L40_isvgd', 'plans.db')]))
    p.add_argument('--timing', default=os.path.join(_here, 'results', 'svgd_inference_timing',
                                                     'timing_summary.csv'))
    p.add_argument('--showcase', default=os.path.join(_here, 'stress_shapes', 'showcase_25_selection.csv'))
    p.add_argument('--n_init', type=int, default=8, help='Candidates of the plans (timing row to use).')
    p.add_argument('--mission_db', default=os.path.join(
        _here, 'plots', 'exploration_comparison_showcase25_L40_with_isvgd',
        'exploration_comparison_showcase25_L40_with_isvgd.db'),
        help='Showcase mission DB with all methods (original runs merged with the *_isvgd runs).')
    p.add_argument('--mission_gpu', default='RTX 3090',
                   help='GPU the mission DB was computed on (title only).')
    p.add_argument('--out_dir', default=os.path.join(_here, 'results', 'svgd_inference_eval'))
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    plans = load_plans(a.plan_dbs.split(','))
    timing = load_timing(a.timing)
    with open(a.showcase, newline='') as f:
        showcase = {r['shape'] for r in csv.DictReader(f)}
    have = [m for m in ITER if m in plans]
    keys_all = common_keys(plans, have)
    keys_sc = [k for k in keys_all if k[0] in showcase]
    print(f'methods with traces: {have}; paired plans: {len(keys_all)} (showcase subset {len(keys_sc)})')
    subsets = (('all', keys_all, f'all 126 stress shapes × 2 variants'),
               ('showcase', keys_sc, f'25 showcase shapes × 2 variants'))
    n_isvgd = {m: int(float(timing[(m, a.n_init)]['n_isvgd_steps'])) if (m, a.n_init) in timing else 70
               for m in ISVGD}
    setting = ('known target, single plan from (0.5, 0.5), path budget 4, '
               f'{a.n_init} candidates; median and IQR over plans')

    # -- iterations after the initialisation (planned / executed)
    for col, name, what in (('conv', 'convergence_planned.png', 'planned objective (B-spline time, dwell counts)'),
                            ('conv_exec', 'convergence_executed.png', 'as executed (cut to the budget, constant speed)')):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), facecolor='white')
        for ax, (_, keys, title) in zip(axes, subsets):
            panel(ax, plans, keys, col, iter_x, f'refinement iterations after the initialisation (0 drawn at {ZERO_AT})',
                  title, refs=col == 'conv_exec')
        save(fig, a.out_dir, name, f'Ergodic error vs. SVGD iterations, {what}\n{setting}')

    # -- all SVGD steps, including those during inference
    def steps_x(m, it):
        return iter_x(m, it) + (n_isvgd[m] if m in ISVGD else 0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), facecolor='white')
    for ax, (_, keys, title) in zip(axes, subsets):
        panel(ax, plans, keys, 'conv', steps_x, 'all TSVEC/Adam SVGD steps, incl. the ones during inference',
              title, refs=False)
    save(fig, a.out_dir, 'convergence_svgd_steps.png',
         'Ergodic error vs. all SVGD steps (inference-time steps of the *+SVGD during inference* variants '
         f'counted: {max(n_isvgd.values())} per plan)\n{setting}')

    # -- wall-clock
    if timing:
        def time_x(m, it):
            ti = float(timing[(m, a.n_init)]['t_init_median'])
            tt = float(timing[(REFINER_OF.get(m, m), a.n_init)]['t_iter_median'])
            return ti + it * tt
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), facecolor='white')
        for ax, (_, keys, title) in zip(axes, subsets):
            panel(ax, plans, keys, 'conv', time_x, 'wall-clock seconds: initialisation + refinement iterations',
                  title, refs=False)
        gpu = ''
        hw = os.path.join(os.path.dirname(a.timing), 'hardware.json')
        if os.path.isfile(hw):
            import json
            gpu = json.load(open(hw)).get('gpu') or ''
        save(fig, a.out_dir, 'convergence_walltime.png',
             f'Ergodic error vs. wall-clock time ({gpu}; median stage times of time_svgd_inference.py, '
             f'curves start after the initialisation)\n{setting}')

    # -- per family
    fams = sorted({FAMILY_RE.match(k[0]).group(1) for k in keys_all if FAMILY_RE.match(k[0])},
                  key=lambda f: ['islands', 'far', 'imbalance', 'thin', 'strokes', 'rings', 'multiscale'].index(f)
                  if f in ('islands', 'far', 'imbalance', 'thin', 'strokes', 'rings', 'multiscale') else 99)
    if fams:
        nc = 4
        nr = int(np.ceil(len(fams) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.6 * nr), facecolor='white', squeeze=False)
        for ax, fam in zip(axes.flat, fams):
            keys = [k for k in keys_all if k[0].startswith(f'stress_{fam}_')]
            panel(ax, plans, keys, 'conv', iter_x, 'iterations after the initialisation', f'{fam} ({len(keys)} plans)',
                  refs=False)
        for ax in list(axes.flat)[len(fams):]:
            ax.axis('off')
        save(fig, a.out_dir, 'convergence_by_family.png',
             f'Ergodic error vs. SVGD iterations per stress family (planned objective)\n{setting}')

    # -- missions: planning time vs. final quality
    if os.path.isfile(a.mission_db):
        plot_mission_cost(load_missions(a.mission_db), a.out_dir, a.mission_gpu)
    else:
        print(f'  (no mission DB {a.mission_db}: the mission cost figure is skipped)')

    # -- tables
    rows = []
    for sub, keys, _ in subsets:
        for col in ('conv', 'conv_exec'):
            for m in ITER:
                it, Y = curves(plans, m, keys, col)
                if it is None:
                    continue
                for j, k in enumerate(it):
                    rows.append(dict(subset=sub, objective='planned' if col == 'conv' else 'executed', method=m,
                                     iteration=int(k), n_plans=len(Y), median=float(np.median(Y[:, j])),
                                     q25=float(np.quantile(Y[:, j], 0.25)), q75=float(np.quantile(Y[:, j], 0.75))))
    with open(os.path.join(a.out_dir, 'convergence_table.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # iterations / seconds until within 10 % of straight rays + TSVEC after 1000 iterations (per plan)
    ttr = []
    for sub, keys, _ in subsets:
        it_ref, Yref = curves(plans, 'lintsvec', keys, 'conv')
        if it_ref is None:
            continue
        level = 1.1 * Yref[:, -1]
        for m in ITER:
            it, Y = curves(plans, m, keys, 'conv')
            if it is None:
                continue
            hit = Y <= level[:, None]
            first = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
            its = np.array([it[j] if j >= 0 else np.inf for j in first], dtype=float)
            row = dict(subset=sub, method=m, n_plans=len(Y), share_reached=float(np.isfinite(its).mean()),
                       median_iters=float(np.median(its)),
                       median_iters_incl_inference_svgd=float(np.median(its + (n_isvgd[m] if m in ISVGD else 0))),
                       median_error_at_0=float(np.median(Y[:, 0])), median_error_at_25=float(np.median(Y[:, list(it).index(25)])),
                       median_error_at_1000=float(np.median(Y[:, -1])))
            if timing:
                ti = float(timing[(m, a.n_init)]['t_init_median'])
                tt = float(timing[(REFINER_OF.get(m, m), a.n_init)]['t_iter_median'])
                row.update(t_init_s=ti, t_iter_ms=1e3 * tt, median_seconds=float(np.median(ti + its * tt)))
            ttr.append(row)
    if ttr:
        with open(os.path.join(a.out_dir, 'time_to_reference.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in ttr for k in r)))
            w.writeheader()
            w.writerows(ttr)
        for r in ttr:
            print(f"  {r['subset']:8s} {r['method']:14s} reached {r['share_reached']:.0%}  "
                  f"median its {r['median_iters']:.0f}  E@0 {r['median_error_at_0']:.3f}  "
                  f"E@25 {r['median_error_at_25']:.3f}  E@1000 {r['median_error_at_1000']:.3f}"
                  + (f"  ~{r['median_seconds']:.2f}s" if 'median_seconds' in r else ''))
    print('->', a.out_dir)


if __name__ == '__main__':
    main()
