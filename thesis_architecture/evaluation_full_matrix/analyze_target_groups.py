#!/usr/bin/env python3
r"""
analyze_target_groups.py
========================
Where and how does a LEARNED initialisation help? Groups every target density of the existing studies
into four target groups by its geometry (fixed mapping per stress family / level and per holdout category,
decided from the shapes alone, before looking at results), then collects the existing evidence per group:

  G1 compact      one connected, compact region (also far from the start)
  G2 line         one connected, line-like region (cracks, polylines, small closed contours)
  G3 separated    several separated regions that each carry relevant mass (islands, scattered strokes,
                  multi-scale targets, multi-part glyphs, diffuse multi-modal GMMs)
  G4 large        one connected region that surrounds the start at a large distance or spans a large
                  area (large closed loops around the start, large-area glyphs)

Mapping: see STRESS_GROUP and HOLDOUT_GROUP below (the new families of `stress_shapes.py --set groups`
are placed by their design intent: letters 0.30 = compact, 0.55 / 0.80 = large; cracks = line-like, the
branch count tests whether branching moves cracks towards G3).

Validation (no influence on the mapping): geometric features measured on the density grid (96 x 96,
support = density >= 10 % of its maximum, 8-connected components) and their Spearman correlation with the
measured advantage on the stress shapes:
  n_sig  = components holding >= 10 % of the mass;  m_out = mass outside the largest component
  extent = radius of gyration of the mass;  width = 2 x mass-weighted distance to the support boundary
  elong  = extent / width;  dist = mass-weighted distance to the start;  wrap = 1 - |mass-weighted mean
  direction from the start| (0: all mass in one direction, 1: all around the start)

Evidence (whatever exists; missing sources are skipped):
  plan     solver level, KNOWN target (run_stress_test.py --parts plan): network init + TSVEC vs. straight
           rays + TSVEC (same solver, 8 candidates, 1000 iterations): per shape the ratio
           E(rays) / E(network) of the best candidate at iteration k, and 'stuck' = ratio > 1.5 at 1000
  mission  5-round known-target missions (stress_test_L40, budget 25 its x 2 candidates): unet630 vs.
           lintsvec (same budget) and lintsvec_full (500 its x 8 candidates)
  active   active-sensing missions (benchmark; stress_active_rbf / _ak): networks vs. lintsvec / linadam
  holdout  25 holdout shapes, solver level, known target (init_comparison_20261019): E(linear init) /
           E(CFM init) after TSVEC and after Adam-SVGD

    python analyze_target_groups.py                       # everything that exists locally
    python analyze_target_groups.py --plan_dirs results/stress_test_L40,results/stress_test_groups_L40

Output: results/target_groups/ (shape_features.csv, cell_table.csv, group_summary.csv, holdout_shapes.csv,
fig_target_groups.png).
"""
import argparse
import json
import os
import re
import sqlite3

import numpy as np
import pandas as pd
from scipy import ndimage

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import matplotlib.ticker           # noqa: E402,F401

import stress_shapes as ss         # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
RES = 96
START = (0.5, 0.5)
ITERS = (0, 10, 25, 100, 250, 1000)
STUCK = 1.5
GROUPS = ('G1', 'G2', 'G3', 'G4')
GROUP_LABEL = {'G1': 'G1 compact single region', 'G2': 'G2 thin lines / cracks',
               'G3': 'G3 separated regions', 'G4': 'G4 large / enclosing'}
# categorical slots 1-4 of the validated default palette (light mode; contrast WARN -> direct labels)
GROUP_COLOR = {'G1': '#257de0', 'G2': '#f47230', 'G3': '#00b894', 'G4': '#f2a600'}
GROUP_TICK = {'G1': 'G1\ncompact', 'G2': 'G2\nlines / cracks', 'G3': 'G3\nseparated', 'G4': 'G4\nlarge / enclosing'}
TEXT, MUTED = '#1A1A2E', '#555'
NETS_ACTIVE = ('unet630', 'dit630', 'old500')


#: (family, level) -> group; a family name alone applies to all of its levels
STRESS_GROUP = {'far': 'G1', ('imbalance', 0.03): 'G1', ('imbalance', 0.1): 'G1', ('multiscale', 0.1): 'G1',
                ('letters', 0.3): 'G1',
                'thin': 'G2', ('rings', 0.15): 'G2', ('rings', 0.28): 'G2', 'cracks': 'G2',
                'islands': 'G3', 'strokes': 'G3', ('imbalance', 0.3): 'G3', ('multiscale', 0.25): 'G3',
                ('multiscale', 0.5): 'G3',
                ('rings', 0.4): 'G4', ('letters', 0.55): 'G4', ('letters', 0.8): 'G4'}
#: holdout category -> group (every holdout shape is normalised to span the workspace: no compact G1 shape)
HOLDOUT_GROUP = {'rand_ana_poly': 'G2', 'rand_ana_poly_complex': 'G2', 'organic': 'G2',
                 'rand_gmm': 'G3', 'rand_gmm_complex': 'G3', 'cjk': 'G3', 'korean': 'G3',
                 'latin': 'G4', 'greek': 'G4', 'digit': 'G4'}
FEATURES = ('n_sig', 'm_out', 'extent', 'elong', 'wrap', 'dist', 'area')


def stress_group(family, level):
    return STRESS_GROUP.get((family, round(float(level), 3)), STRESS_GROUP.get(family, '?'))


# ===========================================================================
# features
# ===========================================================================

def features(dens, start):
    """Geometric features of a density grid (R, R) indexed [iy, ix] on [0, 1]^2."""
    R = dens.shape[0]
    d = np.clip(np.asarray(dens, np.float64), 0, None)
    d = d / d.sum()
    xs = np.linspace(0, 1, R)
    gx, gy = np.meshgrid(xs, xs)
    supp = d >= 0.10 * d.max()
    lab, n = ndimage.label(supp, structure=np.ones((3, 3)))
    mass = ndimage.sum(d, lab, index=np.arange(1, n + 1)) / max(d[supp].sum(), 1e-12)
    mx, my = (d * gx).sum(), (d * gy).sum()
    extent = float(np.sqrt((d * ((gx - mx) ** 2 + (gy - my) ** 2)).sum()))
    edt = ndimage.distance_transform_edt(supp) / (R - 1)
    width = float(2 * (d * edt).sum() / max(d[supp].sum(), 1e-12))
    vx, vy = gx - start[0], gy - start[1]
    r = np.hypot(vx, vy) + 1e-9
    wrap = float(1 - np.abs((d * (vx + 1j * vy) / r).sum()))
    return dict(n_sig=int((mass >= 0.10).sum()), m_out=float(1 - mass.max()), extent=extent, width=width,
                elong=extent / max(width, 1e-6), wrap=wrap, dist=float((d * r).sum()),
                area=float(supp.mean()))


def stress_features(truth_dbs):
    rows = []
    for db in truth_dbs:
        if not os.path.isfile(db):
            continue
        for name, m in ss.load_meta(db).items():
            g = ss.island_grids(m['shape_def'], m['islands'], RES).sum(0)
            f = features(g, START)
            rows.append(dict(shape=name, family=m['family'], level=m['value'], source=os.path.basename(db), **f,
                             group=stress_group(m['family'], m['value'])))
    return pd.DataFrame(rows)


def holdout_category(s):
    for k in ('rand_gmm_complex', 'rand_gmm', 'rand_ana_poly_complex', 'rand_ana_poly', 'organic', 'cjk',
              'korean', 'greek', 'digit'):
        if s.startswith(k):
            return k
    return 'latin'


def holdout_features(db):
    c = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    rows = []
    for shape, res, blob in c.execute('SELECT shape, res, density FROM truths'):
        dens = np.frombuffer(blob, dtype=np.float32).reshape(res, res)
        ic = c.execute('SELECT init_curve FROM runs WHERE shape=? LIMIT 1', (shape,)).fetchone()
        x0 = np.frombuffer(ic[0], dtype=np.float32).reshape(-1, 2)[0] if ic else np.array(START)
        f = features(dens, x0)
        cat = holdout_category(shape)
        rows.append(dict(shape=shape, category=cat, **f, group=HOLDOUT_GROUP[cat]))
    c.close()
    return pd.DataFrame(rows)


# ===========================================================================
# evidence
# ===========================================================================

def plan_ratios(plan_dirs, refs=('lintsvec', 'linadam'), net='unet630'):
    """Per (shape, ref): median over variants of E(ref)/E(net) at the ITERS (planned objective, best candidate)."""
    rows = []
    for pd_ in plan_dirs:
        db = os.path.join(pd_, 'plans.db')
        if not os.path.isfile(db):
            continue
        c = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
        cur = {}
        for shape, method, variant, its, conv in c.execute(
                'SELECT shape, method, variant, iters, conv FROM plans WHERE conv IS NOT NULL'):
            it = np.frombuffer(its, dtype=np.int32)
            cur[(shape, method, variant)] = (it, np.frombuffer(conv, dtype=np.float32).reshape(len(it), -1).min(1))
        c.close()
        for (shape, method, variant), (it, cv) in cur.items():
            if method != net:
                continue
            for ref in refs:
                if (shape, ref, variant) not in cur:
                    continue
                ir, cr = cur[(shape, ref, variant)]
                row = dict(shape=shape, ref=ref, variant=variant)
                for k in ITERS:
                    j, jr = min(np.searchsorted(it, k), len(it) - 1), min(np.searchsorted(ir, k), len(ir) - 1)
                    row[f'x@{k}'] = float(cr[jr] / cv[j])
                rows.append(row)
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    return d.groupby(['shape', 'ref']).median(numeric_only=True).drop(columns='variant').reset_index()


def mission_ratios(csv, pairs):
    """Per shape: mean over variants of log E(ref)/E(net) for every (net, ref) pair."""
    if not os.path.isfile(csv):
        return pd.DataFrame()
    d = pd.read_csv(csv)
    out = []
    for net, ref in pairs:
        a = d[d.method == net].set_index(['shape', 'variant'])['E_truth']
        b = d[d.method == ref].set_index(['shape', 'variant'])['E_truth']
        k = a.index.intersection(b.index)
        if len(k) == 0:
            continue
        lr = np.log(b[k] / a[k]).groupby(level='shape').mean()
        out.append(pd.DataFrame({'shape': lr.index, 'pair': f'{ref}/{net}', 'logratio': lr.values}))
    return pd.concat(out) if out else pd.DataFrame()


def boot_geo(x, n=2000, seed=0):
    """Geometric mean of exp(x) with a 95 % bootstrap CI over shapes."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.exp(x.mean())), float(np.exp(np.percentile(b, 2.5))), float(np.exp(np.percentile(b, 97.5)))


#: opt-in solver dimension (`--solver_plan_dirs`): refiner -> method-name suffix in the stress plan DBs, and the
#: ray method of that refiner (the Adam-SVGD rays are the benchmark's `linadam`)
SOLVER_SUFFIX = {'b1': '', 'b10': '_b10', 'b100': '_b100', 'gn': '_gn', 'adam': '_adam'}
SOLVER_RAYS = {'b1': 'lintsvec', 'b10': 'lintsvec_b10', 'b100': 'lintsvec_b100', 'gn': 'lintsvec_gn',
               'adam': 'linadam'}
SOLVER_NETS = ('unet630', 'dit630', 'unroll630', 'selfsup')
SOLVER_ITERS = (0, 25, 100, 1000)


def solver_ratios(plan_dirs):
    """Per (shape, net, refiner): median over variants of E(rays)/E(net) with the SAME refiner, planned (best
    candidate) and executed (the candidate the plan selects, constant speed) at SOLVER_ITERS, and of the plan's
    E_truth (known target, driven segment after the last iteration). Reads every plans.db of `plan_dirs`."""
    cur = {}
    for pd_ in plan_dirs:
        db = os.path.join(pd_, 'plans.db')
        if not os.path.isfile(db):
            continue
        c = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
        has_exec = 'conv_exec' in [r[1] for r in c.execute('PRAGMA table_info(plans)')]
        q = ('SELECT shape, method, variant, iters, conv, ' + ('conv_exec' if has_exec else 'NULL')
             + ', E_truth FROM plans WHERE conv IS NOT NULL')
        for shape, method, variant, its, conv, cex, et in c.execute(q):
            it = np.frombuffer(its, dtype=np.int32)
            cv = np.frombuffer(conv, dtype=np.float32).reshape(len(it), -1)
            ce = None if cex is None else np.frombuffer(cex, dtype=np.float32).reshape(len(it), -1)
            cur.setdefault((shape, method, variant), (it, cv, ce, et))
        c.close()
    rows = []
    for ref, suf in SOLVER_SUFFIX.items():
        for net in SOLVER_NETS:
            for (shape, method, variant), (it, cv, ce, et) in cur.items():
                if method != net + suf or (shape, SOLVER_RAYS[ref], variant) not in cur:
                    continue
                ir, cr, cer, etr = cur[(shape, SOLVER_RAYS[ref], variant)]
                row = dict(shape=shape, net=net, refiner=ref, variant=variant,
                           truth=float(etr / et) if et and etr else np.nan)
                for k in SOLVER_ITERS:
                    j, jr = min(np.searchsorted(it, k), len(it) - 1), min(np.searchsorted(ir, k), len(ir) - 1)
                    row[f'plan@{k}'] = float(cr[jr].min() / cv[j].min())
                    if ce is not None and cer is not None:
                        row[f'exec@{k}'] = float(cer[jr, np.argmin(cr[jr])] / ce[j, np.argmin(cv[j])])
                rows.append(row)
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    return d.groupby(['shape', 'net', 'refiner']).median(numeric_only=True).drop(columns='variant').reset_index()


def solver_group_table(S, F):
    """Group x net x refiner: geometric means with bootstrap CIs over shapes of the solver_ratios columns."""
    S = S.merge(F[['shape', 'group']], on='shape')
    out = []
    cols = [c for c in S.columns if c.startswith(('plan@', 'exec@')) or c == 'truth']
    for (g, net, ref), sub in S.groupby(['group', 'net', 'refiner']):
        row = dict(group=g, net=net, refiner=ref, n=len(sub))
        for c in cols:
            m, lo, hi = boot_geo(np.log(sub[c].clip(lower=1e-12)))
            row[c], row[f'{c}_lo'], row[f'{c}_hi'] = m, lo, hi
        out.append(row)
    return pd.DataFrame(out)


def solver_figure(T, path, net='unet630'):
    """Per group: ratio rays/net (same refiner) after the last iteration, planned vs. executed vs. E_truth."""
    T = T[T.net == net]
    refs = [r for r in SOLVER_SUFFIX if (T.refiner == r).any()]
    metrics = [('plan@1000', 'planned'), ('exec@1000', 'executed'), ('truth', 'E_truth (driven)')]
    fig, axes = plt.subplots(1, len(metrics), figsize=(12, 3.4), sharey=True, facecolor='white')
    w = 0.8 / max(len(refs), 1)
    shades = ['#1A1A2E', '#555', '#888', '#aaa', '#ccc']
    for ax, (col, name) in zip(axes, metrics):
        ax.set_facecolor('white')
        for i, ref in enumerate(refs):
            for gi, g in enumerate(GROUPS):
                r = T[(T.group == g) & (T.refiner == ref)]
                if r.empty or col not in r:
                    continue
                v, lo, hi = float(r[col].iloc[0]), float(r[f'{col}_lo'].iloc[0]), float(r[f'{col}_hi'].iloc[0])
                x = gi + (i - (len(refs) - 1) / 2) * w
                ax.bar(x, v - 1.0, bottom=1.0, width=w * 0.9, color=GROUP_COLOR[g],
                       alpha=0.35 + 0.65 * (1 - i / max(len(refs), 1)), edgecolor=shades[i % len(shades)],
                       linewidth=0.8)
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color=TEXT, lw=0.8, capsize=1.5)
        ax.axhline(1.0, color='#999', lw=0.8, ls='--')
        ax.set_yscale('log')
        ax.set_ylim(0.3, 20)
        ax.set_xticks(range(len(GROUPS)))
        ax.set_xticklabels([GROUP_TICK[g] for g in GROUPS], fontsize=7.5, color=MUTED)
        ax.set_title(f'{name}, last iteration', fontsize=9, color=TEXT)
        ax.grid(axis='y', alpha=0.2)
        for sp in ax.spines.values():
            sp.set_color('#ccc')
        ax.tick_params(colors=MUTED, labelsize=8)
    axes[0].set_ylabel(f'E(rays) / E({net}), same refiner\n(> 1: network better)', fontsize=8.5, color=MUTED)
    from matplotlib.patches import Patch
    axes[-1].legend(handles=[Patch(facecolor='#888', alpha=0.35 + 0.65 * (1 - i / max(len(refs), 1)),
                                   edgecolor=shades[i % len(shades)], label=r) for i, r in enumerate(refs)],
                    title='refiner (bar order)', fontsize=7, title_fontsize=7, frameon=False, loc='upper left')
    fig.suptitle(f'Known target, stress shapes: advantage of the {net} init per target group and solver setting',
                 fontsize=10.5, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


# ===========================================================================
# figure
# ===========================================================================

def style(ax):
    ax.set_facecolor('white')
    ax.grid(alpha=0.2)
    for sp in ax.spines.values():
        sp.set_color('#ccc')
    ax.tick_params(colors=MUTED, labelsize=8)


def figure(F, P, A, H, path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), facecolor='white',
                             gridspec_kw=dict(width_ratios=[1.25, 1.0, 1.0]))
    # (a) anytime advantage on the stress shapes (known target, same solver)
    ax = axes[0]
    style(ax)
    if not P.empty:
        p = P[P.ref == 'lintsvec'].merge(F[['shape', 'group']], on='shape')
        xs = np.array([max(k, 1) for k in ITERS], float)
        ends = []
        for g in GROUPS:
            s = p[p.group == g]
            if s.empty:
                continue
            arr = np.log(s[[f'x@{k}' for k in ITERS]].to_numpy())
            med, lo, hi = (np.exp(np.percentile(arr, q, axis=0)) for q in (50, 25, 75))
            ax.fill_between(xs, lo, hi, color=GROUP_COLOR[g], alpha=0.12, lw=0)
            ax.plot(xs, med, color=GROUP_COLOR[g], lw=2, marker='o', ms=8, mec='white', mew=2,
                    label=f'{GROUP_LABEL[g]} (n={len(s)})')
            ends.append([g, med[-1], float((s['x@1000'] > STUCK).mean())])
        # end labels, pushed apart in log space so that close lines stay readable
        ends.sort(key=lambda e: e[1])
        ys = [np.log(e[1]) for e in ends]
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + 0.3)
        for (g, m, stuck), y in zip(ends, ys):
            ax.annotate(f'{g}: {m:.1f}x, stuck {stuck:.0%}', (xs[-1], m), xytext=(xs[-1] * 1.4, np.exp(y)),
                        textcoords='data', va='center', fontsize=8, color=TEXT,
                        arrowprops=dict(arrowstyle='-', color='#bbb', lw=0.8))
        ax.axhline(1, color=MUTED, lw=1, ls='--')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(0.8, 9000)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(k) for k in ITERS])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        ax.set_xlabel('TSVEC iterations (0 plotted at 1)', color=TEXT, fontsize=9)
        ax.set_ylabel('E(straight init) / E(learned init), median per shape', color=TEXT, fontsize=9)
        ax.legend(fontsize=8, frameon=False, loc='lower left', labelcolor=TEXT)
    ax.set_title('(a) Known target, solver level: where does the head start last?\n'
                 '126 stress shapes, network init vs. straight rays, both refined by TSVEC (band: IQR)',
                 fontsize=9.5, color=TEXT)
    # (b) holdout shapes, final result after full refinement
    ax = axes[1]
    style(ax)
    if not H.empty:
        rng = np.random.default_rng(0)
        for i, g in enumerate(GROUPS):
            for j, (solver, mk) in enumerate((('tsvec_svgd', 'o'), ('adam_svgd', 's'))):
                s = H[(H.group == g)][f'lin_over_cfm_{solver}'].dropna()
                x = i + (j - 0.5) * 0.32 + rng.uniform(-0.07, 0.07, len(s))
                ax.scatter(x, s, s=42, marker=mk, color=GROUP_COLOR[g], edgecolor='white', lw=1.2, zorder=3,
                           alpha=0.95 if j == 0 else 0.55)
                if len(s):
                    ax.hlines(np.exp(np.log(s).mean()), i + (j - 0.5) * 0.32 - 0.13, i + (j - 0.5) * 0.32 + 0.13,
                              color=TEXT, lw=2, zorder=4)
        ax.axhline(1, color=MUTED, lw=1, ls='--')
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}' if v in (0.7, 1.5, 3) else ''))
        ax.set_xlim(-0.5, 3.5)
        ax.set_xticks(range(4))
        ax.set_xticklabels([GROUP_TICK[g] for g in GROUPS], fontsize=8, color=TEXT)
        if H[H.group == 'G1'].empty:
            ax.text(0, 1.0, 'no compact\nholdout shape', ha='center', va='bottom', fontsize=7.5, color=MUTED,
                    transform=ax.transData)
        ax.scatter([], [], marker='o', color=MUTED, label='TSVEC')
        ax.scatter([], [], marker='s', color=MUTED, alpha=0.55, label='Adam-SVGD')
        ax.legend(fontsize=8, frameon=False, loc='upper left', labelcolor=TEXT)
        ax.set_ylabel('E(linear init) / E(CFM init) after full refinement', color=TEXT, fontsize=9)
    ax.set_title('(b) Known target, 25 holdout shapes (letters, CJK, contours,\n'
                 'polylines, GMMs): final error, bar = geometric mean', fontsize=9.5, color=TEXT)
    # (c) active sensing
    ax = axes[2]
    style(ax)
    if not A.empty:
        pairs = [p for p in ('lintsvec/unet630', 'lintsvec/dit630', 'linadam/unet630') if p in set(A.pair)]
        for i, g in enumerate(GROUPS):
            for j, (kern, mk) in enumerate((('rbf', 'o'), ('ak', 's'))):
                for q, pair in enumerate(pairs):
                    s = A[(A.group == g) & (A.kernel == kern) & (A.pair == pair)]
                    if s.empty:
                        continue
                    m, lo, hi = boot_geo(s.logratio)
                    x = i + (q - (len(pairs) - 1) / 2) * 0.26 + (j - 0.5) * 0.09
                    ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt=mk, ms=7, color=GROUP_COLOR[g],
                                mec='white', mew=1.2, ecolor=GROUP_COLOR[g], elinewidth=1.5, capsize=2,
                                alpha=1.0 if pair != 'linadam/unet630' else 0.5)
        ax.axhline(1, color=MUTED, lw=1, ls='--')
        ax.set_xlim(-0.5, 3.5)
        ax.set_xticks(range(4))
        ax.set_xticklabels([GROUP_TICK[g] for g in GROUPS], fontsize=8, color=TEXT)
        ax.set_ylabel('E(no prior) / E(learned prior), 95 % CI over shapes', color=TEXT, fontsize=9)
        ax.text(0.02, 0.97, 'per group, left to right: ' + ', '.join(pairs) + '\n'
                'circle = RBF belief, square = Attentive Kernel', transform=ax.transAxes, fontsize=7.5,
                color=MUTED, va='top')
    ax.set_title('(c) ACTIVE SENSING benchmark (target unknown), 5-round missions,\n'
                 'stress shapes: learned prior vs. straight rays (TSVEC / Adam)', fontsize=9.5, color=TEXT)
    fig.suptitle('Where and how does a learned initialisation help? Four target groups (assigned from the '
                 'target geometry, not from the results)', fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130, facecolor='white')
    plt.close(fig)


# ===========================================================================
# main
# ===========================================================================

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    R = os.path.join(_here, 'results')
    p.add_argument('--truth_dbs', type=str, default=','.join(
        os.path.join(_here, 'stress_shapes', f) for f in ('stress_shapes.db', 'stress_groups.db')))
    p.add_argument('--plan_dirs', type=str, default=','.join(
        os.path.join(R, f) for f in ('stress_test_L40', 'stress_test_groups_L40')))
    p.add_argument('--known_mission_csvs', type=str, default=os.path.join(R, 'stress_test_L40', 'mission_runs.csv'))
    p.add_argument('--active_csvs', type=str, default=','.join(
        f'{k}:{os.path.join(R, d, "mission_runs.csv")}' for k, d in
        (('rbf', 'stress_active_rbf'), ('ak', 'stress_active_ak'), ('rbf', 'groups_active_rbf'),
         ('ak', 'groups_active_ak'))), help='kernel:path pairs')
    p.add_argument('--holdout_dir', type=str, default=os.path.join(R, 'init_comparison_20261019'))
    p.add_argument('--out_dir', type=str, default=os.path.join(R, 'target_groups'))
    p.add_argument('--solver_plan_dirs', type=str, default=None,
                   help='Opt-in (2026-12-14): stress plan folders with refiner variants (e.g. results/stress_test_L40,'
                        'results/stress_test_L40_solver,results/stress_test_L40_solver_gn,'
                        'results/stress_test_L40_unroll630) -> solver_groups.csv, fig_solver_groups.png.')
    a = p.parse_args()
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    os.makedirs(a.out_dir, exist_ok=True)

    F = stress_features(a.truth_dbs.split(','))
    F.to_csv(os.path.join(a.out_dir, 'shape_features.csv'), index=False)

    # --- solver level, known target
    P = plan_ratios(a.plan_dirs.split(','))
    # --- known-target missions
    K = pd.concat([mission_ratios(c, (('unet630', 'lintsvec'), ('unet630', 'lintsvec_full')))
                   for c in a.known_mission_csvs.split(',')] or [pd.DataFrame()])
    # --- active sensing
    act = []
    for kc in a.active_csvs.split(','):
        kern, csv = kc.split(':', 1)
        r = mission_ratios(csv, [(n, 'lintsvec') for n in NETS_ACTIVE] + [('unet630', 'linadam')])
        if not r.empty:
            act.append(r.assign(kernel=kern))
    A = pd.concat(act).merge(F[['shape', 'group']], on='shape') if act else pd.DataFrame()

    # --- per family x level cell table (features + fingerprints)
    cell = F.groupby(['family', 'level']).agg(group=('group', 'first'),
                                              n_sig=('n_sig', 'mean'), m_out=('m_out', 'mean'),
                                              elong=('elong', 'mean'), extent=('extent', 'mean'),
                                              wrap=('wrap', 'mean'), dist=('dist', 'mean'))
    if not P.empty:
        pl = P[P.ref == 'lintsvec'].merge(F[['shape', 'family', 'level']], on='shape')
        g = pl.groupby(['family', 'level'])
        for k in ITERS:
            cell[f'x@{k}'] = g[f'x@{k}'].median()
        cell['stuck'] = g['x@1000'].apply(lambda x: float((x > STUCK).mean()))
    for name, D in (('known', K), ('active', A)):
        if D.empty:
            continue
        D2 = D.merge(F[['shape', 'family', 'level']], on='shape')
        for pair, sub in D2.groupby('pair' if name == 'known' else ['kernel', 'pair']):
            col = f'{name}:{pair}' if name == 'known' else f'{name}:{pair[0]}:{pair[1]}'
            cell[col] = sub.groupby(['family', 'level'])['logratio'].mean().apply(np.exp)
    order = list(ss.ALL_FAMILIES)
    cell = cell.reset_index()
    cell['fo'] = cell.family.map(order.index)
    cell = cell.sort_values(['fo', 'level']).drop(columns='fo')
    cell.to_csv(os.path.join(a.out_dir, 'cell_table.csv'), index=False)
    show = [c for c in cell.columns if not c.startswith('active:') or ':lintsvec/unet630' in c]
    print('=== per family x level (features, plan fingerprint vs. straight rays + TSVEC, mission ratios) ===')
    print(cell[show].round(2).to_string(index=False))

    # --- validation: which geometric feature predicts the lasting advantage? (stress shapes, known target)
    if not P.empty:
        from scipy.stats import spearmanr
        v = P[P.ref == 'lintsvec'].merge(F, on='shape')
        v['stuck'] = (v['x@1000'] > STUCK).astype(float)
        val = pd.DataFrame([dict(feature=f, **{f'rho_x@{k}': spearmanr(v[f], np.log(v[f'x@{k}']))[0]
                                                for k in (0, 25, 100, 1000)},
                                 rho_stuck=spearmanr(v[f], v['stuck'])[0]) for f in FEATURES])
        val.to_csv(os.path.join(a.out_dir, 'feature_validation.csv'), index=False)
        print('\n=== Spearman: shape feature vs. log advantage at iteration k / stuck (stress shapes) ===')
        print(val.round(2).to_string(index=False))

    # --- holdout shapes
    H = pd.DataFrame()
    hdb = os.path.join(a.holdout_dir, 'init_comparison.db')
    if os.path.isfile(hdb):
        H = holdout_features(hdb)
        s = pd.read_csv(os.path.join(a.holdout_dir, 'summary.csv'))
        for solver in ('tsvec_svgd', 'adam_svgd'):
            t = s[s.solver == solver].pivot_table(index='shape', columns='method', values='ergodic_final_mean')
            H = H.merge((t['linear'] / t['cfm']).rename(f'lin_over_cfm_{solver}'), left_on='shape',
                        right_index=True, how='left')
        H.to_csv(os.path.join(a.out_dir, 'holdout_shapes.csv'), index=False)
        print('\n=== holdout shapes (init_comparison_20261019) ===')
        print(H.sort_values(['group', 'category']).round(2).to_string(index=False))

    # --- group summary
    rows = []
    for g in GROUPS:
        row = dict(group=g, label=GROUP_LABEL[g], n_stress=int((F.group == g).sum()),
                   families=', '.join(f'{f} {lv:g}' for (f, lv) in
                                      F[F.group == g].groupby(['family', 'level']).size().index))
        if not P.empty:
            s = P[P.ref == 'lintsvec'].merge(F[['shape', 'group']], on='shape')
            s = s[s.group == g]
            for k in ITERS:
                row[f'x@{k}'] = float(np.exp(np.log(s[f'x@{k}']).median())) if len(s) else np.nan
            row['stuck'] = float((s['x@1000'] > STUCK).mean()) if len(s) else np.nan
            s2 = P[P.ref == 'linadam'].merge(F[['shape', 'group']], on='shape')
            s2 = s2[s2.group == g]
            row['adam_x@1000'] = float(np.exp(np.log(s2['x@1000']).median())) if len(s2) else np.nan
        if not K.empty:
            for pair, sub in K.merge(F[['shape', 'group']], on='shape').groupby('pair'):
                m, lo, hi = boot_geo(sub[sub.group == g].logratio)
                row[f'known:{pair}'] = f'{m:.2f} [{lo:.2f}, {hi:.2f}]'
        if not A.empty:
            for (kern, pair), sub in A.groupby(['kernel', 'pair']):
                m, lo, hi = boot_geo(sub[sub.group == g].logratio)
                row[f'active:{kern}:{pair}'] = f'{m:.2f} [{lo:.2f}, {hi:.2f}]'
        if not H.empty:
            h = H[H.group == g]
            row['holdout'] = ', '.join(h['shape'])
            for solver in ('tsvec_svgd', 'adam_svgd'):
                v = h[f'lin_over_cfm_{solver}'].dropna()
                row[f'holdout_{solver}'] = float(np.exp(np.log(v).mean())) if len(v) else np.nan
        rows.append(row)
    G = pd.DataFrame(rows)
    G.to_csv(os.path.join(a.out_dir, 'group_summary.csv'), index=False)
    print('\n=== group summary ===')
    print(G.T.to_string())

    figure(F, P, A, H, os.path.join(a.out_dir, 'fig_target_groups.png'))
    if a.solver_plan_dirs:
        S = solver_ratios([d if os.path.isabs(d) else os.path.join(_here, d) for d in a.solver_plan_dirs.split(',')])
        if not S.empty:
            T = solver_group_table(S, F)
            T.to_csv(os.path.join(a.out_dir, 'solver_groups.csv'), index=False)
            solver_figure(T, os.path.join(a.out_dir, 'fig_solver_groups.png'))
            show = [c for c in ('group', 'net', 'refiner', 'n', 'plan@25', 'plan@1000', 'exec@25', 'exec@1000', 'truth')
                    if c in T]
            print('\n=== solver dimension (rays / net, same refiner; > 1: network better) ===')
            print(T[show].round(2).to_string(index=False))
    print(f'\n-> {a.out_dir}')


if __name__ == '__main__':
    main()
