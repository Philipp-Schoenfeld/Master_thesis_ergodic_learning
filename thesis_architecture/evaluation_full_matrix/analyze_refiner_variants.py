#!/usr/bin/env python3
r"""
analyze_refiner_variants.py
===========================
Same initialisation, other TSVEC refiner: how much of the refinement cost is the swarm coupling?
(2026-12-10, Kontext/2026-12-10_selfsup_unet_analyse_und_adam_svgd_plan.md, Sec. 5.4 step 1.)

Two sources, both paired per plan / round with the benchmark refiner (TSVEC beta 1):

  stress   plan part of the stress test (`run_stress_test.py`, known target, start (0.5, 0.5), budget
           4, 8 candidates, 1000 iterations, 27 log-spaced trace points): the plans.db of
           `results/stress_test_L40` (beta 1), `..._L40_solver` (beta 100, Adam-SVGD) and
           `..._L40_solver_gn` (beta 10, no coupling, selfsup). Methods `<init>` / `<init>_b10` /
           `<init>_b100` / `<init>_gn` / `<init>_adam`.
           2026-12-12: the newly trained checkpoints, if present -- `..._L40_selfsup_v2_fix` and
           `..._L40_selfsup_v2_unroll` (selfsup v2, stored as `selfsup*`, renamed here to
           `selfsup_v2*` / `selfsup_v2u*` by a `PATH::old=new` alias) and `..._L40_unroll630`
           (`unroll630*`). Each new checkpoint is also paired with its predecessor at the same
           refiner (selfsup v2 vs. selfsup, unroll630 vs. unet630).
  replay   active-sensing rounds replayed with an opt-in refiner (`replay_round_convergence.py
           --refiner`): `results/round_convergence/<pipeline>/<method>__<refiner>.db` against
           `<method>.db`, every iteration of the best-so-far and of the selected candidate.

Speed is measured against an ABSOLUTE level -- 1.1 x the benchmark refiner's final error of the
same plan / round -- because `it_rel10` is relative to each run's own end value: a refiner that
keeps improving gets a later `it_rel10` although it passed the benchmark's quality much earlier.

    python analyze_refiner_variants.py                       # whatever is present
    python analyze_refiner_variants.py --out results/refiner_variants

Output: <out>/summary.md, stress_refiners.csv, replay_refiners.csv, figures/*.png.
"""
import argparse
import glob
import os
import sqlite3

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID, SPINE = '#1A1A2E', '#555555', '#cccccc', '#cccccc'
#: refiner -> (label, colour); same colours as results/svgd_variants (analyze_svgd_variants.py)
REFINERS = {'tsvec': ('TSVEC beta 1 (benchmark)', '#257de0'), 'tsvec_b10': ('TSVEC beta 10', '#f47230'),
            'tsvec_b100': ('TSVEC beta 100', '#00b894'), 'tsvec_gn': ('TSVEC without swarm coupling', '#ee7fac'),
            'adam': ('Adam-SVGD beta 100', '#008a17')}
SUFFIX = {'_b10': 'tsvec_b10', '_b100': 'tsvec_b100', '_gn': 'tsvec_gn', '_adam': 'adam'}
INITS = ('selfsup', 'unet630', 'dit630', 'lintsvec', 'selfsup_v2', 'selfsup_v2u', 'unroll630')
INIT_LABEL = {'selfsup': 'Self-supervised', 'unet630': 'U-Net λ=630', 'dit630': 'DiT λ=630',
              'lintsvec': 'Straight rays', 'selfsup_v2': 'Self-supervised v2',
              'selfsup_v2u': 'Self-supervised v2 + unroll', 'unroll630': 'U-Net λ=630 + unroll'}
#: (new checkpoint, its predecessor): paired per plan at the same refiner (2026-12-12)
PAIRS = (('selfsup_v2', 'selfsup'), ('selfsup_v2u', 'selfsup'), ('unroll630', 'unet630'))
#: trace points of the paired comparison: the raw prior (0) and the end of the trace
PAIR_ITERS = (0, 1000)
CHECK_ITERS = (25, 100, 1000)


def split_method(m):
    """'unet630_gn' -> ('unet630', 'tsvec_gn'); 'unet630' -> ('unet630', 'tsvec')."""
    for suf, ref in SUFFIX.items():
        if m.endswith(suf) and m[:-len(suf)] in INITS:
            return m[:-len(suf)], ref
    return (m, 'tsvec') if m in INITS else (None, None)


def style(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor('white')
    ax.grid(True, alpha=0.2)
    for s in ax.spines.values():
        s.set_color(SPINE)
    ax.tick_params(colors=MUTED, labelsize=8)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc='left')
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)


def first_below(trace, level):
    """First index at which the running minimum of `trace` is <= level, else NaN."""
    hit = np.minimum.accumulate(trace) <= level
    return float(np.argmax(hit)) if hit.any() else np.nan


# =============================================================================================
# stress-test plans
# =============================================================================================

def load_stress(dbs):
    """{(init, refiner): {(shape, variant): dict(iters, best, exec_sel, E_truth)}}. An entry
    `PATH::old=new[+old=new]` renames the initialisation `old` of that DB to `new` (a DB of a newly
    trained checkpoint stores its methods under the usual names, e.g. `selfsup_b10`)."""
    out = {}
    for entry in dbs:
        path, _, alias_txt = entry.partition('::')
        alias = dict(kv.split('=', 1) for kv in alias_txt.split('+') if kv)
        if not os.path.isfile(path):
            continue
        con = sqlite3.connect(path)
        for shape, method, var, n_init, iters, conv, conv_exec, e_truth in con.execute(
                'SELECT shape, method, variant, n_init, iters, conv, conv_exec, E_truth FROM plans '
                'WHERE conv IS NOT NULL'):
            init, ref = split_method(method)
            if init is None:
                continue
            init = alias.get(init, init)
            it = np.frombuffer(iters, np.int32)
            cv = np.frombuffer(conv, np.float32).reshape(len(it), n_init)
            ce = np.frombuffer(conv_exec, np.float32).reshape(len(it), n_init) if conv_exec else None
            sel = cv.argmin(axis=1)                       # planned-best candidate at each trace point
            out.setdefault((init, ref), {})[(shape, var)] = dict(
                iters=it, best=cv.min(axis=1),
                exec_sel=None if ce is None else ce[np.arange(len(it)), sel], E_truth=e_truth)
        con.close()
    return out


def stress_table(data):
    rows = []
    for init in INITS:
        base = data.get((init, 'tsvec'), {})
        for ref in REFINERS:
            cur = data.get((init, ref))
            if not cur:
                continue
            keys = sorted(set(cur) & set(base)) if base else sorted(cur)
            r = dict(init=init, refiner=ref, n=len(keys))
            it = cur[keys[0]]['iters']
            for c in CHECK_ITERS:
                j = int(np.argmin(np.abs(it - c)))
                r[f'planned_{it[j]}'] = float(np.median([cur[k]['best'][j] for k in keys]))
                if cur[keys[0]]['exec_sel'] is not None:
                    r[f'executed_{it[j]}'] = float(np.median([cur[k]['exec_sel'][j] for k in keys]))
            r['E_truth'] = float(np.median([cur[k]['E_truth'] for k in keys]))
            if base:
                lv = {k: 1.1 * base[k]['best'][-1] for k in keys}
                firsts = np.array([first_below(cur[k]['best'], lv[k]) for k in keys])
                idx = np.where(np.isfinite(firsts), firsts, len(it) - 1).astype(int)
                its = np.where(np.isfinite(firsts), it[idx], np.nan)
                r['its_to_benchmark_end'] = float(np.nanmedian(its)) if np.isfinite(its).any() else np.nan
                r['reached_benchmark_end'] = float(np.isfinite(its).mean())
                r['end_ratio_vs_benchmark'] = float(np.median([cur[k]['best'][-1] / base[k]['best'][-1]
                                                                for k in keys]))
            rows.append(r)
    return rows


def pair_table(data):
    """New checkpoint vs. its predecessor, same refiner, paired per (shape, variant)."""
    rows = []
    for new, old in PAIRS:
        for ref in REFINERS:
            cur, prev = data.get((new, ref)), data.get((old, ref))
            if not cur or not prev:
                continue
            keys = sorted(set(cur) & set(prev))
            if not keys:
                continue
            it = cur[keys[0]]['iters']
            r = dict(new=new, old=old, refiner=ref, n=len(keys))
            for c in PAIR_ITERS:
                j = int(np.argmin(np.abs(it - c)))
                for key, lab in (('best', 'planned'), ('exec_sel', 'executed')):
                    if cur[keys[0]][key] is None or prev[keys[0]][key] is None:
                        continue
                    a = np.array([prev[k][key][j] for k in keys])
                    b = np.array([cur[k][key][j] for k in keys])
                    r[f'{lab}_{it[j]}_old'] = float(np.median(a))
                    r[f'{lab}_{it[j]}_new'] = float(np.median(b))
                    r[f'{lab}_{it[j]}_new_better'] = float(np.mean(b < a))
            a = np.array([prev[k]['E_truth'] for k in keys])
            b = np.array([cur[k]['E_truth'] for k in keys])
            r.update(E_truth_old=float(np.median(a)), E_truth_new=float(np.median(b)),
                     E_truth_new_better=float(np.mean(b < a)))
            rows.append(r)
    return rows


def stress_figure(data, path):
    inits = [i for i in INITS if any((i, r) in data for r in REFINERS)]
    if not inits:
        return False
    fig, axs = plt.subplots(2, len(inits), figsize=(4.2 * len(inits), 6.4), facecolor='white', squeeze=False)
    for ci, init in enumerate(inits):
        for ri, (key, lab) in enumerate((('best', 'planned'), ('exec_sel', 'executed'))):
            ax = axs[ri, ci]
            for ref, (rlab, col) in REFINERS.items():
                cur = data.get((init, ref))
                if not cur:
                    continue
                vals = [v[key] for v in cur.values() if v[key] is not None]
                if not vals:
                    continue
                it = next(iter(cur.values()))['iters']
                med = np.median(np.stack(vals), axis=0)
                ax.plot(it[it >= 1], med[it >= 1], color=col, lw=2.0, label=rlab)
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            style(ax, f'{INIT_LABEL.get(init, init)}: {lab}',
                  'SVGD iteration' if ri == 1 else None,
                  'median error of the planned-best candidate' if ci == 0 else None)
    axs[0, 0].legend(fontsize=7, frameon=False, loc='lower left')
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)
    return True


# =============================================================================================
# active-sensing round replays
# =============================================================================================

def load_rounds(path):
    con = sqlite3.connect(path)
    out = {}
    for shape, kernel, var, rnd, tb, ts, e_end in con.execute(
            'SELECT shape, kernel, variant, round, trace_best, trace_sel, best_E_end FROM conv'):
        out[(shape, kernel, var, rnd)] = (np.frombuffer(tb, np.float32), np.frombuffer(ts, np.float32), e_end)
    con.close()
    return out


def replay_table(root):
    rows, curves = [], {}
    for path in sorted(glob.glob(os.path.join(root, '*', '*__*.db'))):
        pipeline = os.path.basename(os.path.dirname(path))
        method, ref = os.path.basename(path)[:-3].split('__', 1)
        base_path = os.path.join(root, pipeline, f'{method}.db')
        if not os.path.isfile(base_path):
            continue
        cur, base = load_rounds(path), load_rounds(base_path)
        keys = sorted(set(cur) & set(base))
        if not keys:
            continue
        r = dict(pipeline=pipeline, method=method, refiner=ref, rounds=len(keys))
        for which, wi in (('best', 0), ('sel', 1)):
            its_b = np.array([first_below(base[k][wi], 1.1 * base[k][2]) for k in keys])
            its_c = np.array([first_below(cur[k][wi], 1.1 * base[k][2]) for k in keys])
            r[f'{which}_its_benchmark'] = float(np.nanmedian(its_b))
            r[f'{which}_its_refiner'] = float(np.nanmedian(its_c)) if np.isfinite(its_c).any() else np.nan
            r[f'{which}_reached'] = float(np.isfinite(its_c).mean())
        r['end_ratio'] = float(np.median([cur[k][2] / base[k][2] for k in keys]))
        r['better_end_share'] = float(np.mean([cur[k][2] < base[k][2] for k in keys]))
        for c in (25, 100):
            r[f'err{c}_ratio'] = float(np.median([cur[k][0][c] / base[k][0][c] for k in keys]))
        rows.append(r)
        norm = np.array([base[k][2] for k in keys])[:, None]
        curves[(pipeline, method)] = curves.get((pipeline, method), {})
        curves[(pipeline, method)]['tsvec'] = np.median(
            np.minimum.accumulate(np.stack([base[k][0] for k in keys]), axis=1) / norm, axis=0)
        curves[(pipeline, method)][ref] = np.median(
            np.minimum.accumulate(np.stack([cur[k][0] for k in keys]), axis=1) / norm, axis=0)
    return rows, curves


def replay_figure(curves, path):
    if not curves:
        return False
    keys = sorted(curves)
    fig, axs = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.4), facecolor='white', squeeze=False)
    for ax, key in zip(axs[0], keys):
        for ref, (rlab, col) in REFINERS.items():
            if ref in curves[key]:
                y = curves[key][ref]
                ax.plot(np.arange(len(y)), y, color=col, lw=2.0, label=rlab)
        ax.axhline(1.1, color=MUTED, lw=0.8, ls='--')
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        style(ax, f'{key[0]} / {INIT_LABEL.get(key[1], key[1])}', 'SVGD iteration',
              'best-so-far error / benchmark end' if ax is axs[0, 0] else None)
    axs[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)
    return True


# =============================================================================================

def md_table(rows, cols):
    if not rows:
        return ['(no data)']
    fmt = lambda v: f'{v:.3g}' if isinstance(v, float) else str(v)            # noqa: E731
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    out += ['| ' + ' | '.join(fmt(r.get(c, '')) for c in cols) + ' |' for r in rows]
    return out


def write_csv(rows, path):
    if not rows:
        return
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(path, 'w') as f:
        f.write(','.join(cols) + '\n')
        for r in rows:
            f.write(','.join('' if r.get(c) is None else str(r.get(c, '')) for c in cols) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stress_dbs', type=str, default=','.join(
        os.path.join(_here, 'results', f'stress_test_{t}', 'plans.db') + alias for t, alias in (
            ('L40', ''), ('L40_solver', ''), ('L40_solver_gn', ''),
            ('L40_selfsup_v2_fix', '::selfsup=selfsup_v2'), ('L40_selfsup_v2_unroll', '::selfsup=selfsup_v2u'),
            ('L40_unroll630', ''))))
    p.add_argument('--replay_root', type=str, default=os.path.join(_here, 'results', 'round_convergence'))
    p.add_argument('--out', type=str, default=os.path.join(_here, 'results', 'refiner_variants'))
    a = p.parse_args()
    fig_dir = os.path.join(a.out, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    stress = load_stress(a.stress_dbs.split(','))
    s_rows = stress_table(stress)
    write_csv(s_rows, os.path.join(a.out, 'stress_refiners.csv'))
    p_rows = pair_table(stress)
    write_csv(p_rows, os.path.join(a.out, 'stress_new_vs_old.csv'))
    r_rows, curves = replay_table(a.replay_root)
    write_csv(r_rows, os.path.join(a.out, 'replay_refiners.csv'))

    md = ['# Same initialisation, other refiner', '',
          'Speed is measured against an absolute level: 1.1 x the final error of TSVEC beta 1 on the same '
          'plan or round (not `it_rel10`, which is relative to each run\'s own end).', '',
          '## Stress test, plan level (known target, 1000 iterations, 8 candidates)', '']
    scols = (['init', 'refiner', 'n'] + [c for c in (s_rows[0] if s_rows else {}) if c.startswith(('planned_', 'executed_'))]
             + ['E_truth', 'its_to_benchmark_end', 'reached_benchmark_end', 'end_ratio_vs_benchmark'])
    md += md_table(s_rows, scols)
    if stress_figure(stress, os.path.join(fig_dir, 'stress_anytime.png')):
        md += ['', '![](figures/stress_anytime.png)']
    if p_rows:
        md += ['', '## New checkpoints vs. their predecessors (stress test, paired, same refiner)', '',
               'Iteration 0 is the raw prior (best of 8 candidates), the last trace point the refined plan. '
               '`*_new_better`: share of plans on which the new checkpoint is lower.', '']
        pcols = ['new', 'old', 'refiner', 'n'] + [c for c in p_rows[0] if c.startswith(('planned_', 'executed_'))] \
            + ['E_truth_old', 'E_truth_new', 'E_truth_new_better']
        md += md_table(p_rows, pcols)
    md += ['', '## Active-sensing rounds, replayed with another refiner', '']
    rcols = ['pipeline', 'method', 'refiner', 'rounds', 'best_its_benchmark', 'best_its_refiner', 'best_reached',
             'sel_its_benchmark', 'sel_its_refiner', 'sel_reached', 'end_ratio', 'better_end_share',
             'err25_ratio', 'err100_ratio']
    md += md_table(r_rows, rcols)
    if replay_figure(curves, os.path.join(fig_dir, 'replay_traces.png')):
        md += ['', '![](figures/replay_traces.png)']
    with open(os.path.join(a.out, 'summary.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print(f'  -> {os.path.join(a.out, "summary.md")}  ({len(s_rows)} stress rows, {len(r_rows)} replay rows)')


if __name__ == '__main__':
    main()
