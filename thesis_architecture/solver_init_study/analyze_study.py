#!/usr/bin/env python3
r"""
analyze_study.py -- tables, figures and report.md of the solver initialisation study
=====================================================================================
    cd thesis_architecture
    python -m solver_init_study.analyze_study --tag main

Reads every rows_*.csv / trace_*.csv of results/<tag>/ (all workers) and writes
results/<tag>/analysis/{tables/*.csv, fig_*.png, report.md}. Experiments that have no rows yet
are skipped, so the script can be run on partial results.

Statistics (chosen so that every number answers "does the initialisation matter?"):
  * per (solver, target, init): median / IQR over the 10 seeds of the final metric
  * init effect size eta^2: share of the variance of the final metric (log erg, hellinger)
    WITHIN one (solver, target) that lies BETWEEN the initialisations (seed noise = within)
  * worst / best init ratio: median-over-seeds of the worst init / of the best init
  * regret of an init: its median minus the best init's median (same solver and target)
  * Spearman rank correlation between initial and final quality: 0 would mean "the solver
    forgets its initialisation"
  * fail rate: share of runs whose final Hellinger is more than 0.1 above the finite-sample floor
    of i.i.d. target samples (same T = 128), i.e. clearly not ergodic
Swarm solvers (svgd, tsvec) are summarised by their best particle (role 'best', what the solver
returns); role 'median' is in the tables.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

_here = os.path.dirname(os.path.abspath(__file__))
_arch = os.path.dirname(_here)
if _arch not in sys.path:
    sys.path.insert(0, _arch)

import matplotlib                                                           # noqa: E402
matplotlib.use('Agg')
import matplotlib.colors as mcolors                                         # noqa: E402
import matplotlib.pyplot as plt                                             # noqa: E402

from solver_init_study import inits as I                                    # noqa: E402
from solver_init_study import solvers as S                                  # noqa: E402
from solver_init_study.common import RESULTS_DIR                            # noqa: E402

# ---- style (white background, light grid, grey spines, dark text; validated categorical slots)
TEXT, TEXT2, SPINE = '#1A1A2E', '#555555', '#cccccc'
C1, C2, C3, GREY = '#257de0', '#f47230', '#00b894', '#9a9a9a'
GROUP_COLORS = {'literature': C1, 'informed': C2, 'extreme': C3, 'generic': GREY}
GROUP_ORDER = ('literature', 'generic', 'informed', 'extreme')
INIT_ORDER = ('line_sun', 'line_li', 'circle', 'spiral', 'lawnmower', 'random_smooth', 'random_walk', 'tsp',
              'point', 'corner', 'far_line')
SOLVER_ORDER = S.OPTIMISERS
_inferno = plt.colormaps['inferno'](np.linspace(0.0, 1.0, 256))
for _i in range(40):
    _inferno[_i] = (1 - _i / 40) * np.array([1, 1, 1, 1]) + (_i / 40) * _inferno[40]
WHITE_INFERNO = mcolors.LinearSegmentedColormap.from_list('white_inferno', _inferno)
FAIL_MARGIN = 0.1


def style(ax, grid=True):
    ax.set_facecolor('white')
    for s in ax.spines.values():
        s.set_color(SPINE)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.xaxis.label.set_color(TEXT2)
    ax.yaxis.label.set_color(TEXT2)
    ax.title.set_color(TEXT)
    if grid:
        ax.grid(True, alpha=0.2)
    ax.set_axisbelow(True)


def savefig(fig, path):
    fig.patch.set_facecolor('white')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('  wrote', os.path.relpath(path, _arch))


def label(s):
    return S.LABELS.get(s, s)


def md(df, index=True):
    """Markdown table; plain text if `tabulate` (needed by DataFrame.to_markdown) is missing."""
    try:
        return df.to_markdown(index=index)
    except ImportError:
        return '```\n' + df.to_string(index=index) + '\n```'


# ---------------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------------

def load(root):
    text_cols = {'exp', 'task_id', 'kind', 'target', 'family', 'init', 'init_group', 'solver', 'hp_tag', 'role', 'phase'}

    def read_all(pattern):
        frames = [pd.read_csv(f, dtype={'hp_tag': str, 'phase': str})
                  for f in sorted(glob.glob(os.path.join(root, pattern)))]
        frames = [f for f in frames if len(f)]                     # header-only files (feedback workers)
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True)
        for c in df.columns:
            if c not in text_cols:
                df[c] = pd.to_numeric(df[c], errors='coerce')
        df['hp_tag'] = df['hp_tag'].fillna('')
        if 'phase' in df:
            df['phase'] = df['phase'].fillna('').astype(str).str.replace('.0', '', regex=False)
        return df

    return read_all('rows_*.csv'), read_all('trace_*.csv')


_FLOORS = {}


def floor_of(target):
    if target not in _FLOORS:
        from solver_init_study import metrics as M
        from solver_init_study import targets as T
        _FLOORS[target] = M.TargetCtx(T.get(target)).floor()
    return _FLOORS[target]


def result_rows(rows, exp, hp_tag=''):
    """Rows that represent 'the solver's answer': role single (independent) or best (swarm)."""
    d = rows[(rows.exp == exp) & rows.role.isin(['single', 'best'])]
    if hp_tag is not None:
        d = d[d.hp_tag == hp_tag]
    return d.copy()


# ---------------------------------------------------------------------------------------------
# W1: initialisation dependence
# ---------------------------------------------------------------------------------------------

def eta_squared(df, value, by='init'):
    """Share of the variance of `value` between the groups `by` (within one solver/target)."""
    x = df[value].to_numpy(float)
    if len(x) < 3 or np.nanvar(x) == 0:
        return np.nan
    m = np.nanmean(x)
    ss_tot = np.nansum((x - m) ** 2)
    ss_b = sum(len(g) * (np.nanmean(g[value]) - m) ** 2 for _, g in df.groupby(by))
    return ss_b / ss_tot


def analyse_w1(rows, out, rep):
    d = result_rows(rows, 'W1')
    if not len(d):
        return
    d['log_erg'] = np.log10(d.erg_k10.clip(lower=1e-6))
    d['floor_hel'] = d.target.map(lambda t: floor_of(t)['hel'])
    d['fail'] = d.hellinger > d.floor_hel + FAIL_MARGIN
    med = d.groupby(['solver', 'target', 'init']).agg(hel=('hellinger', 'median'), erg=('erg_k10', 'median'),
                                                      hel_q1=('hellinger', lambda x: x.quantile(.25)),
                                                      hel_q3=('hellinger', lambda x: x.quantile(.75)),
                                                      fail=('fail', 'mean'), n=('seed', 'count')).reset_index()
    med.to_csv(os.path.join(out, 'tables', 'w1_cell_medians.csv'), index=False)

    eff = []
    for (s, t), g in d.groupby(['solver', 'target']):
        m = med[(med.solver == s) & (med.target == t)]
        eff.append(dict(solver=s, target=t, eta2_hel=eta_squared(g, 'hellinger'), eta2_logerg=eta_squared(g, 'log_erg'),
                        worst_best_hel=m.hel.max() / m.hel.min(), worst_best_erg=m.erg.max() / m.erg.min(),
                        best_init=m.loc[m.hel.idxmin(), 'init'], worst_init=m.loc[m.hel.idxmax(), 'init'],
                        spearman_init_final=g[['init_hel', 'hellinger']].corr(method='spearman').iloc[0, 1],
                        fail_rate=g.fail.mean()))
    eff = pd.DataFrame(eff)
    eff.to_csv(os.path.join(out, 'tables', 'w1_effect_per_solver_target.csv'), index=False)
    summ = eff.groupby('solver').agg(eta2_hel=('eta2_hel', 'median'), eta2_logerg=('eta2_logerg', 'median'),
                                     worst_best_hel=('worst_best_hel', 'median'),
                                     worst_best_erg=('worst_best_erg', 'median'),
                                     spearman=('spearman_init_final', 'median'), fail_rate=('fail_rate', 'mean'))
    summ = summ.reindex([s for s in SOLVER_ORDER if s in summ.index])
    summ.to_csv(os.path.join(out, 'tables', 'w1_effect_summary.csv'))
    grp = d.groupby(['solver', 'init_group']).fail.mean().unstack().reindex(columns=list(GROUP_ORDER))
    grp.to_csv(os.path.join(out, 'tables', 'w1_fail_rate_by_group.csv'))

    rep.append('## W1 — Initialisation dependence\n')
    rep.append(f'{d.target.nunique()} targets × {d.init.nunique()} inits × {d.solver.nunique()} optimisers × '
               f'{d.seed.nunique()} seeds = {len(d)} runs (swarm solvers: best particle).\n')
    rep.append('Median over targets: eta2 = share of variance between inits (within solver x target), '
               'worst/best = worst / best init (medians over seeds), Spearman = rank correlation initial -> final '
               'Hellinger, fail = share of runs with Hellinger > i.i.d. floor + 0.1.\n')
    rep.append(md(summ.round(3)) + '\n')
    rep.append('Fail rate by init group:\n')
    rep.append(md(grp.round(3)) + '\n')

    # fig: heatmap solver x init of the median (over targets) relative Hellinger regret
    med['regret'] = med.hel - med.groupby(['solver', 'target']).hel.transform('min')
    H = med.groupby(['solver', 'init']).regret.median().unstack()
    H = H.reindex(index=[s for s in SOLVER_ORDER if s in H.index], columns=[i for i in INIT_ORDER if i in H.columns])
    F = med.groupby(['solver', 'init']).fail.mean().unstack().reindex(index=H.index, columns=H.columns)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw=dict(wspace=0.05))
    for ax, M_, ttl, fmt, cmap in ((axes[0], H, 'Hellinger regret vs. best init (median over targets)', '{:.2f}', 'Blues'),
                                   (axes[1], F, 'Share of runs not ergodic (Hellinger > floor + 0.1)', '{:.0%}', 'Oranges')):
        im = ax.imshow(M_.to_numpy(float), cmap=cmap, aspect='auto', vmin=0)
        ax.set_xticks(range(M_.shape[1]))
        ax.set_xticklabels(M_.columns, rotation=45, ha='right')
        ax.set_yticks(range(M_.shape[0]))
        ax.set_yticklabels([label(s) for s in M_.index] if ax is axes[0] else [])
        for (i, j), v in np.ndenumerate(M_.to_numpy(float)):
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha='center', va='center', fontsize=7,
                        color='white' if v > 0.6 * np.nanmax(M_.to_numpy(float)) else TEXT)
        fig.colorbar(im, ax=ax, fraction=0.03)
        style(ax, grid=False)
        ax.set_title(ttl, fontsize=10)
        for k, g in enumerate(M_.columns):
            ax.get_xticklabels()[k].set_color(GROUP_COLORS.get(I.GROUPS.get(g, ''), TEXT2))
    savefig(fig, os.path.join(out, 'fig_w1_heatmap.png'))

    # fig: per solver, distribution of the final Hellinger relative to the best init, by init
    sol = [s for s in SOLVER_ORDER if s in d.solver.unique()]
    best = med.groupby(['solver', 'target']).hel.min().rename('best_hel')
    dd = d.join(best, on=['solver', 'target'])
    dd['excess'] = dd.hellinger - dd.best_hel
    n = len(sol)
    nc = 3
    nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(15, 3.2 * nr), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    inits = [i for i in INIT_ORDER if i in d.init.unique()]
    for ax, s in zip(axes, sol):
        data = [dd[(dd.solver == s) & (dd.init == i)].excess.dropna().to_numpy() for i in inits]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=True,
                        flierprops=dict(marker='o', markersize=2, alpha=0.4, markeredgecolor=TEXT2),
                        medianprops=dict(color=TEXT, lw=1.2))
        for patch, i in zip(bp['boxes'], inits):
            patch.set_facecolor(GROUP_COLORS[I.GROUPS[i]])
            patch.set_alpha(0.75)
            patch.set_edgecolor('white')
        ax.set_xticks(range(1, len(inits) + 1))
        ax.set_xticklabels(inits, rotation=45, ha='right', fontsize=7)
        ax.axhline(0, color=SPINE, lw=0.8)
        ax.set_title(label(s), fontsize=9)
        style(ax)
    for ax in axes[n:]:
        ax.axis('off')
    for ax in axes[::nc]:
        ax.set_ylabel('final Hellinger − best init (median)')
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLORS[g], alpha=0.75) for g in GROUP_ORDER]
    fig.legend(handles, [f'{g} init' for g in GROUP_ORDER], loc='upper center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    savefig(fig, os.path.join(out, 'fig_w1_excess_by_init.png'))

    # fig: effect size + worst/best ratio per solver
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    y = np.arange(len(summ))
    for ax, col, ttl in ((axes[0], 'eta2_hel', 'η² of init (Hellinger)'), (axes[1], 'worst_best_erg', 'worst / best init (Fourier error)'),
                         (axes[2], 'fail_rate', 'share of non-ergodic runs')):
        ax.barh(y, summ[col].to_numpy(float), color=C1, height=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels([label(s) for s in summ.index] if ax is axes[0] else [])
        for k, v in enumerate(summ[col].to_numpy(float)):
            ax.text(v, k, f' {v:.2f}', va='center', fontsize=7, color=TEXT2)
        ax.invert_yaxis()
        ax.set_title(ttl, fontsize=10)
        style(ax)
    savefig(fig, os.path.join(out, 'fig_w1_effect_size.png'))

    # fig: initial vs final quality
    fig, axes = plt.subplots(nr, nc, figsize=(14, 3.4 * nr), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, s in zip(axes, sol):
        g = d[d.solver == s]
        for grp_ in GROUP_ORDER:
            h = g[g.init_group == grp_]
            ax.scatter(h.init_hel, h.hellinger, s=6, alpha=0.35, color=GROUP_COLORS[grp_], lw=0)
        rho = g[['init_hel', 'hellinger']].corr(method='spearman').iloc[0, 1]
        ax.set_title(f'{label(s)}  (Spearman {rho:.2f})', fontsize=9)
        style(ax)
    for ax in axes[n:]:
        ax.axis('off')
    for ax in axes[-nc:]:
        ax.set_xlabel('initial Hellinger')
    for ax in axes[::nc]:
        ax.set_ylabel('final Hellinger')
    fig.legend(handles, [f'{g} init' for g in GROUP_ORDER], loc='upper center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    savefig(fig, os.path.join(out, 'fig_w1_init_vs_final.png'))


# ---------------------------------------------------------------------------------------------
# W2: missed modes
# ---------------------------------------------------------------------------------------------

def analyse_w2(rows, out, rep):
    d = result_rows(rows, 'W2')
    if not len(d):
        return
    d['distance'] = d.target.str.split('_').str[1].astype(float)
    d['missed_far'] = d.far_ratio < 0.5
    tab = d.groupby(['solver', 'init', 'distance']).agg(far_ratio=('far_ratio', 'median'),
                                                        missed=('missed_far', 'mean')).reset_index()
    tab.to_csv(os.path.join(out, 'tables', 'w2_far_mode.csv'), index=False)
    piv = tab[tab.init == 'near_line'].pivot(index='solver', columns='distance', values='missed')
    piv = piv.reindex([s for s in SOLVER_ORDER if s in piv.index])
    rep.append('## W2 — Missed modes\n')
    rep.append('Share of runs in which the far mode gets < 50 % of its time (init `near_line`, '
               'columns = distance of the far mode from the init):\n')
    rep.append(md(piv.round(2)) + '\n')
    m1 = d[d.target.isin(['quad4', 'gmm6', 'sun_gmm3', 'blobs_75_25'])]
    sol = [s for s in SOLVER_ORDER if s in d.solver.unique()]
    fig, axes = plt.subplots(1, len(sol), figsize=(2.6 * len(sol), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, sol):
        for init, c in (('near_line', C1), ('line_sun', C2), ('tsp', C3)):
            g = tab[(tab.solver == s) & (tab.init == init)].sort_values('distance')
            q = d[(d.solver == s) & (d.init == init)].groupby('distance').far_ratio
            ax.fill_between(g.distance, q.quantile(.25).reindex(g.distance), q.quantile(.75).reindex(g.distance),
                            color=c, alpha=0.15, lw=0)
            ax.plot(g.distance, g.far_ratio, color=c, lw=2, marker='o', ms=4, label=init)
        ax.axhline(1.0, color=SPINE, lw=0.8)
        ax.axhline(0.5, color=TEXT2, lw=0.8, ls=':')
        ax.set_title(label(s), fontsize=8)
        ax.set_xlabel('distance of far mode')
        style(ax)
    axes[0].set_ylabel('far-mode time / mass')
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    savefig(fig, os.path.join(out, 'fig_w2_far_mode.png'))


def analyse_w1_modes(rows, out, rep):
    d = result_rows(rows, 'W1')
    d = d[d.target.isin(['quad4', 'gmm6', 'sun_gmm3', 'blobs_75_25', 'ring'])]
    if not len(d):
        return
    t = d.groupby(['solver', 'init_group']).mode_missed_frac.mean().unstack().reindex(columns=list(GROUP_ORDER))
    t = t.reindex([s for s in SOLVER_ORDER if s in t.index])
    t.to_csv(os.path.join(out, 'tables', 'w1_missed_modes_by_group.csv'))
    rep.append('Share of missed modes / sectors (< 50 % of their time) on the multimodal W1 targets '
               '(quad4, gmm6, sun_gmm3, blobs, ring), by init group:\n')
    rep.append(md(t.round(3)) + '\n')


# ---------------------------------------------------------------------------------------------
# W3: convergence cost
# ---------------------------------------------------------------------------------------------

def analyse_w3(rows, tr, out, rep):
    t = tr[(tr.exp == 'W1') & tr.role.isin(['single', 'best']) & (tr.hp_tag == '')]
    if not len(t):
        return
    t = t.copy()
    t['group'] = t.init.map(I.GROUPS)
    t['floor_hel'] = t.target.map(lambda x: floor_of(x)['hel'])
    t['ok'] = t.hel <= t.floor_hel + FAIL_MARGIN
    reach = []
    for (s, tg, ini, seed), g in t.groupby(['solver', 'target', 'init', 'seed']):
        g = g.sort_values('it')
        ok = g[g.ok]
        reach.append(dict(solver=s, target=tg, init=ini, group=I.GROUPS[ini], seed=seed,
                          reached=len(ok) > 0, it=ok.it.iloc[0] if len(ok) else np.nan,
                          time=ok.time_s.iloc[0] if len(ok) else np.nan))
    reach = pd.DataFrame(reach)
    reach.to_csv(os.path.join(out, 'tables', 'w3_time_to_epsilon_runs.csv'), index=False)
    summ = reach.groupby(['solver', 'group']).agg(reached=('reached', 'mean'), it_median=('it', 'median'),
                                                  time_median=('time', 'median')).unstack()
    summ = summ.reindex([s for s in SOLVER_ORDER if s in summ.index])
    summ.to_csv(os.path.join(out, 'tables', 'w3_time_to_epsilon.csv'))
    rep.append('## W3 — Convergence cost\n')
    rep.append('epsilon criterion: Hellinger <= i.i.d. floor + 0.1. Share reached / median iterations / '
               'median time [s] to epsilon (runs that reach it), by init group:\n')
    rep.append(md(summ.round(2)) + '\n')

    sol = [s for s in SOLVER_ORDER if s in t.solver.unique()]
    nc = 3
    nr = int(np.ceil(len(sol) / nc))
    for xcol, xl, fname in (('it', 'iteration', 'fig_w3_convergence_iters.png'), ('time_s', 'wall time [s]', 'fig_w3_convergence_time.png')):
        fig, axes = plt.subplots(nr, nc, figsize=(14, 3.3 * nr), sharey=True)
        axes = np.atleast_1d(axes).ravel()
        for ax, s in zip(axes, sol):
            g = t[t.solver == s]
            for grp_ in GROUP_ORDER:
                h = g[g.group == grp_]
                if not len(h):
                    continue
                agg = h.groupby('it').agg(x=(xcol, 'median'), m=('hel', 'median'), q1=('hel', lambda v: v.quantile(.25)),
                                          q3=('hel', lambda v: v.quantile(.75)))
                x = agg.x.to_numpy() + (1 if xcol == 'it' else 1e-3)
                ax.fill_between(x, agg.q1, agg.q3, color=GROUP_COLORS[grp_], alpha=0.12, lw=0)
                ax.plot(x, agg.m, color=GROUP_COLORS[grp_], lw=2, label=f'{grp_} init')
            ax.set_xscale('log')
            ax.set_title(label(s), fontsize=9)
            style(ax)
        for ax in axes[len(sol):]:
            ax.axis('off')
        for ax in axes[-nc:]:
            ax.set_xlabel(xl + (' + 1' if xcol == 'it' else ''))
        for ax in axes[::nc]:
            ax.set_ylabel('Hellinger (median over targets, seeds)')
        axes[0].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        savefig(fig, os.path.join(out, fname))

    # scaling sweeps (time per iteration)
    w3 = rows[(rows.exp.isin(['W3', 'W1', 'W6'])) & rows.role.isin(['single', 'best'])].copy()
    w3['t_per_it'] = w3.time_s / w3.n_iters.clip(lower=1)
    sc = []
    for key in ('K', 'nxi', 'particles'):
        for s in w3.solver.unique():
            g = w3[(w3.solver == s) & (w3.target.isin(['sun_gmm3', 'A']))]
            default = S.DEFAULTS[s].get(key, 25 if key == 'nxi' else None)
            if default is None:
                continue
            vals = {default: g[g.hp_tag == '']}
            for tag in g.hp_tag.unique():
                if tag.startswith(f'{key}='):
                    vals[float(tag.split('=')[1])] = g[g.hp_tag == tag]
            if len(vals) < 2:
                continue
            for v, h in vals.items():
                sc.append(dict(param=key, solver=s, value=float(v), t_per_it_ms=1e3 * h.t_per_it.median(),
                               hel=h.hellinger.median(), erg=h.erg_k10.median(), n=len(h)))
    if sc:
        sc = pd.DataFrame(sc).sort_values(['param', 'solver', 'value'])
        sc.to_csv(os.path.join(out, 'tables', 'w3_scaling.csv'), index=False)
        rep.append('Scaling (time per iteration in ms, median; sun_gmm3 + A):\n')
        rep.append(md(sc.round(3), index=False) + '\n')


# ---------------------------------------------------------------------------------------------
# W4: replanning
# ---------------------------------------------------------------------------------------------

def analyse_w4(rows, tr, out, rep):
    t = tr[(tr.exp == 'W4') & (tr.phase == '2') & tr.role.isin(['single', 'best'])]
    if not len(t):
        return
    t = t.copy()
    t['change'] = t.target.str.split('+').str[1]
    budgets = (0, 10, 50, 100, 300, 1000)
    tab = t[t.it.isin(budgets)].groupby(['solver', 'change', 'init', 'it']).hel.median().unstack()
    tab.to_csv(os.path.join(out, 'tables', 'w4_quality_at_budget.csv'))
    d = rows[(rows.exp == 'W4') & (rows.phase.astype(str) == '2') & rows.role.isin(['single', 'best'])].copy()
    d['change'] = d.target.str.split('+').str[1]
    nm = d[d.change == 'newmode'].groupby(['solver', 'init']).new_ratio.agg(
        median='median', missed=lambda x: (x < 0.5).mean()).unstack()
    nm = nm.reindex([s for s in SOLVER_ORDER if s in nm.index])
    nm.to_csv(os.path.join(out, 'tables', 'w4_new_mode.csv'))
    rep.append('## W4 — Replanning\n')
    rep.append('Median Hellinger vs. iteration budget in phase 2; `warm` = previous plan, `line_sun` = '
               'cold start, `tsp` = informed init:\n')
    rep.append(md(tab.round(3)) + '\n')
    rep.append('Abrupt change (new mode with 30 % of the mass): time / mass of the new mode (median) and share '
               'of runs that miss it (< 0.5):\n')
    rep.append(md(nm.round(3)) + '\n')

    sol = [s for s in SOLVER_ORDER if s in t.solver.unique()]
    changes = [c for c in ('newmode', 'shift') if c in t.change.unique()]
    fig, axes = plt.subplots(len(changes), len(sol), figsize=(2.4 * len(sol), 3.0 * len(changes)), sharey=True, squeeze=False)
    for r_, ch in enumerate(changes):
        for c_, s in enumerate(sol):
            ax = axes[r_, c_]
            for init, col in (('warm', C1), ('line_sun', C2), ('tsp', C3)):
                g = t[(t.solver == s) & (t.change == ch) & (t.init == init)].groupby('it').hel.median()
                ax.plot(g.index + 1, g.values, color=col, lw=2, label=init)
            ax.set_xscale('log')
            ax.set_title(f'{label(s)}\n{ch}', fontsize=7)
            style(ax)
            if r_ == len(changes) - 1:
                ax.set_xlabel('iteration budget + 1')
        axes[r_, 0].set_ylabel('Hellinger (median)')
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    savefig(fig, os.path.join(out, 'fig_w4_replanning.png'))


# ---------------------------------------------------------------------------------------------
# W5: smoothness vs ergodicity
# ---------------------------------------------------------------------------------------------

def _parse_hp(tag):
    out = {}
    for kv in str(tag).split(';'):
        if '=' in kv:
            k, v = kv.split('=')
            out[k] = float(v)
    return out


def analyse_w5(rows, out, rep):
    d = rows[rows.exp.isin(['W5', 'W1']) & rows.role.isin(['single', 'best'])].copy()
    d = d[d.solver.isin(['fourier_gn', 'tsvec', 'kernel_erg', 'svgd']) & d.target.isin(['sun_gmm3', 'A', 'korean_5'])
          & d.init.isin(['line_sun', 'tsp', 'random_smooth'])]
    d = d[(d.exp == 'W5') | ((d.exp == 'W1') & (d.hp_tag == ''))]
    if not (d.exp == 'W5').any():
        return
    hp = d.hp_tag.map(_parse_hp)
    d['order'] = hp.map(lambda h: h.get('smooth_order', 2.0))
    d['w'] = hp.map(lambda h: h.get('w_smooth', 15.0))
    if 'seed' in d:
        d = d[d.seed < 5]
    cell = d.groupby(['solver', 'order', 'w', 'target', 'init']).agg(hel=('hellinger', 'median'), jerk=('jerk_rms', 'median'),
                                                                    acc=('acc_rms', 'median')).reset_index()
    dep = cell.groupby(['solver', 'order', 'w', 'target']).agg(worst_best=('hel', lambda x: x.max() / x.min()),
                                                               hel=('hel', 'median'), jerk=('jerk', 'median')).reset_index()
    dep = dep.groupby(['solver', 'order', 'w']).agg(worst_best=('worst_best', 'median'), hel=('hel', 'median'),
                                                    jerk=('jerk', 'median')).reset_index()
    dep.to_csv(os.path.join(out, 'tables', 'w5_smoothness.csv'), index=False)
    rep.append('## W5 — Smoothness vs. ergodicity\n')
    rep.append('Per weight: median Hellinger, median jerk RMS and init dependence (worst / best init, '
               'median over targets):\n')
    rep.append(md(dep.round(3), index=False) + '\n')
    sol = [s for s in ('fourier_gn', 'tsvec', 'kernel_erg', 'svgd') if s in d.solver.unique()]
    fig, axes = plt.subplots(2, len(sol), figsize=(3.6 * len(sol), 6.4), squeeze=False)
    for c_, s in enumerate(sol):
        ax = axes[0, c_]
        for init, col in (('line_sun', C1), ('tsp', C2), ('random_smooth', C3)):
            for order, mk in ((2.0, 'o'), (3.0, '^')):
                g = cell[(cell.solver == s) & (cell.init == init) & (cell.order == order)].groupby('w')[['hel', 'jerk']].median()
                ax.plot(g.jerk, g.hel, marker=mk, ms=5, lw=1.2, color=col, alpha=0.9,
                        label=f'{init}, {"accel" if order == 2 else "jerk"}')
        ax.set_xscale('log')
        ax.set_title(label(s), fontsize=9)
        ax.set_xlabel('jerk RMS (median)')
        style(ax)
        ax2 = axes[1, c_]
        for order, col in ((2.0, C1), (3.0, C2)):
            g = dep[(dep.solver == s) & (dep.order == order)].sort_values('w')
            ax2.plot(g.w.clip(lower=1e-3), g.worst_best, marker='o', color=col, lw=2,
                     label='acceleration weight' if order == 2 else 'jerk weight')
        ax2.set_xscale('log')
        ax2.set_xlabel('smoothness weight')
        style(ax2)
    axes[0, 0].set_ylabel('Hellinger (median)')
    axes[1, 0].set_ylabel('worst / best init (Hellinger)')
    axes[0, 0].legend(fontsize=6, frameon=False)
    axes[1, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    savefig(fig, os.path.join(out, 'fig_w5_smoothness.png'))


# ---------------------------------------------------------------------------------------------
# W6: hyper-parameters
# ---------------------------------------------------------------------------------------------

def analyse_w6(rows, out, rep):
    d = rows[rows.exp.isin(['W6', 'W1']) & rows.role.isin(['single', 'best'])].copy()
    d = d[d.target.isin(['sun_gmm3', 'A', 'ring']) & d.init.isin(['line_sun', 'point', 'tsp'])]
    d = d[(d.exp == 'W6') | ((d.exp == 'W1') & (d.hp_tag == '') & (d.seed < 5))]
    if not (d.exp == 'W6').any():
        return
    d['param'] = d.hp_tag.map(lambda t: t.split('=')[0] if t else 'default')
    d['value'] = d.hp_tag.map(lambda t: t.split('=')[1] if t else 'default')
    cell = d.groupby(['solver', 'param', 'value', 'init']).hellinger.median().unstack()
    cell.to_csv(os.path.join(out, 'tables', 'w6_hyperparameters.csv'))
    rescue = []
    for s, g in d.groupby('solver'):
        c = g.groupby(['param', 'value', 'init']).hellinger.median().unstack()
        if not {'point', 'tsp'} <= set(c.columns):
            continue
        rescue.append(dict(solver=s, best_point=c['point'].min(), best_point_setting=' '.join(c['point'].idxmin()),
                           default_point=c.loc[('default', 'default'), 'point'] if ('default', 'default') in c.index else np.nan,
                           default_tsp=c.loc[('default', 'default'), 'tsp'] if ('default', 'default') in c.index else np.nan,
                           spread_line_sun=c['line_sun'].max() - c['line_sun'].min() if 'line_sun' in c else np.nan))
    rescue = pd.DataFrame(rescue)
    rescue.to_csv(os.path.join(out, 'tables', 'w6_rescue.csv'), index=False)
    rep.append('## W6 — Hyper-parameter sensitivity\n')
    rep.append('Median Hellinger per setting (targets sun_gmm3, A, ring; 5 seeds), columns = init:\n')
    rep.append(md(cell.round(3)) + '\n')
    rep.append('Does any setting rescue the extreme init `point`? (best `point` value over all settings '
               'vs. the defaults of `point` and `tsp`):\n')
    rep.append(md(rescue.round(3), index=False) + '\n')
    sol = [s for s in SOLVER_ORDER if s in d[d.exp == 'W6'].solver.unique()]
    nc = 4
    nr = int(np.ceil(len(sol) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.6 * nr), squeeze=False)   # own y labels per panel
    axes = axes.ravel()
    for ax, s in zip(axes, sol):
        c = d[d.solver == s].groupby(['param', 'value', 'init']).hellinger.median().unstack()
        labels_ = [f'{p}={v}' if p != 'default' else 'default' for p, v in c.index]
        y = np.arange(len(c))
        for init, col, mk in (('line_sun', C1, 'o'), ('point', C3, 's'), ('tsp', C2, '^')):
            if init in c:
                ax.scatter(c[init], y, color=col, marker=mk, s=26, label=init, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels(labels_, fontsize=7)
        ax.set_title(label(s), fontsize=9)
        ax.set_xlabel('Hellinger (median)')
        style(ax)
    for ax in axes[len(sol):]:
        ax.axis('off')
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    savefig(fig, os.path.join(out, 'fig_w6_hyperparameters.png'))


# ---------------------------------------------------------------------------------------------
# W7: symmetry, W8: finite horizon
# ---------------------------------------------------------------------------------------------

def analyse_w7(rows, out, rep):
    d = rows[(rows.exp == 'W7')]
    if not len(d):
        return
    d = d[d.budget == d.budget.max()]
    tab = d.groupby(['solver', 'target', 'init', 'delta']).agg(stall=('stall_frac', 'median'),
                                                               missed=('mode_missed_frac', 'median'),
                                                               hel=('hellinger', 'median'),
                                                               axis_dev=('axis_dev', 'median'),
                                                               moved=('start_dist_max', 'median')).reset_index()
    tab.to_csv(os.path.join(out, 'tables', 'w7_symmetry.csv'), index=False)
    rep.append('## W7 — Symmetry and start position (SMC, HEDAC)\n')
    rep.append(f'Path budget {d.budget.max():g}; `stall` = share of time steps without motion, `missed` = share '
               'of missed modes / arms / sectors, `axis_dev` = largest deviation from the mirror axis x = 0.5, '
               '`moved` = largest distance from the start:\n')
    rep.append(md(tab.round(3), index=False) + '\n')


def figure_w7(root, out, target='quad4', short=2.0, step=0.01):
    """Example paths of SMC / HEDAC on a symmetric target: start on the mirror axis, exactly at the
    symmetry centre, at the centre + 1e-6, and at a generic point. Bold = first `short` path units,
    thin = the rest of the budget (8)."""
    from solver_init_study import targets as T
    from solver_init_study.run_study import safe_name
    t = T.get(target)
    cases = (('axis', 0.0, 'start on mirror axis'), ('centre', 0.0, 'start at symmetry centre'),
             ('centre', 1e-6, 'centre + 1e-6'), ('generic', 0.0, 'generic start'))
    fig, axes = plt.subplots(2, len(cases), figsize=(3.0 * len(cases), 6.2), squeeze=False)
    found = False
    for r_, s in enumerate(('smc', 'hedac')):
        for c_, (start, delta, ttl) in enumerate(cases):
            ax = axes[r_, c_]
            ax.imshow(t.density, origin='lower', extent=(0, 1, 0, 1), cmap=WHITE_INFERNO, alpha=0.55)
            hits = sorted(glob.glob(os.path.join(root, 'finals', safe_name(f'W7|feedback|{target}|{start}|{s}||') +
                                                 f'n0_b*_d{delta:g}_*.npz')))
            if hits:
                found = True
                P = np.load(hits[0])['poly'][0]
                n = int(round(short / step)) + 1
                ax.plot(P[:, 0], P[:, 1], color='#00C853', lw=1.0, alpha=0.3)
                ax.plot(P[:n, 0], P[:n, 1], color='#00C853', lw=2.2, alpha=0.95)
                ax.scatter(P[:1, 0], P[:1, 1], s=28, color='#444444', zorder=4)
            if start == 'axis':
                ax.axvline(0.5, color=TEXT2, lw=0.8, ls=':')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([])
            ax.set_yticks([])
            style(ax, grid=False)
            if r_ == 0:
                ax.set_title(ttl, fontsize=9)
            if c_ == 0:
                ax.set_ylabel(label(s), fontsize=9)
    if found:
        fig.suptitle(f'{target}: bold = first {short:g} path units, thin = rest of the budget 8; dot = start',
                     fontsize=10, color=TEXT)
        fig.tight_layout()
        savefig(fig, os.path.join(out, f'fig_w7_symmetry_{target}.png'))
    else:
        plt.close(fig)


def figure_inits(out, target='sun_gmm3', seeds=(0, 1, 2)):
    from solver_init_study import targets as T
    t = T.get(target)
    names = list(I.INITS)
    fig, axes = plt.subplots(2, 6, figsize=(15, 5.4), squeeze=False)
    axes = axes.ravel()
    for ax, n in zip(axes, names):
        ax.imshow(t.density, origin='lower', extent=(0, 1, 0, 1), cmap=WHITE_INFERNO, alpha=0.55)
        for k, s in enumerate(seeds):
            X, _ = I.make_init(n, t, s)
            ax.plot(X[:, 0], X[:, 1], color=GROUP_COLORS[I.GROUPS[n]], lw=2.0 if k == 0 else 1.0, alpha=0.95 if k == 0 else 0.45)
        ax.scatter([t.x0[0]], [t.x0[1]], s=24, color='#444444', zorder=4)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        style(ax, grid=False)
        ax.set_title(f'{n}  ({I.GROUPS[n]})', fontsize=8.5)
    for ax in axes[len(names):]:
        ax.axis('off')
    fig.suptitle(f'The 11 initialisations on {target} (seeds 0-2, dot = start x0)', fontsize=10, color=TEXT)
    fig.tight_layout()
    savefig(fig, os.path.join(out, 'fig_inits.png'))


def figure_w4_examples(root, out, target='sun_gmm3+newmode', solvers=('sun_stein', 'kernel_erg', 'tsvec', 'fourier_gn')):
    from solver_init_study import targets as T
    from solver_init_study.run_study import safe_name
    tc = T.get(target)
    tb = T.get(tc.meta['base'])
    cols = (('phase1_final', 'phase 1: plan on old target', tb), ('phase2_warm_final', 'warm: continue old plan', tc),
            ('phase2_line_sun_final', 'cold: line_sun', tc), ('phase2_tsp_final', 'informed: tsp', tc))
    fig, axes = plt.subplots(len(solvers), len(cols), figsize=(2.6 * len(cols), 2.6 * len(solvers)), squeeze=False)
    found = False
    for r_, s in enumerate(solvers):
        hits = sorted(glob.glob(os.path.join(root, 'finals', safe_name(f'W4|replan|{target}|phase2|{s}||') + 'n*.npz')))
        z = np.load(hits[0]) if hits else None
        for c_, (key, ttl, tt) in enumerate(cols):
            ax = axes[r_, c_]
            ax.imshow(tt.density, origin='lower', extent=(0, 1, 0, 1), cmap=WHITE_INFERNO, alpha=0.55)
            if z is not None and key in z.files:
                found = True
                for k, X in enumerate(z[key][:3]):
                    ax.plot(X[:, 0], X[:, 1], color='#00C853', lw=2.0 if k == 0 else 1.0, alpha=0.95 if k == 0 else 0.3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([])
            ax.set_yticks([])
            style(ax, grid=False)
            if r_ == 0:
                ax.set_title(ttl, fontsize=8.5)
            if c_ == 0:
                ax.set_ylabel(label(s), fontsize=8.5)
    if found:
        m = tc.meta['new_mean']
        fig.suptitle(f'Replanning after a new mode appears at ({m[0]:.2f}, {m[1]:.2f}) with 30 % of the mass '
                     f'(1000 iterations each, seeds 0-2)', fontsize=10, color=TEXT)
        fig.tight_layout()
        savefig(fig, os.path.join(out, 'fig_w4_examples.png'))
    else:
        plt.close(fig)


def _stress_cols():
    from solver_init_study import targets as T
    return list(T.STRESS_TARGETS), [(f, l) for f, lv in T.STRESS_FAMILIES.items() for l in lv]


def figure_stress_targets(out):
    from solver_init_study import targets as T
    fams = list(T.STRESS_FAMILIES)
    fig, axes = plt.subplots(3, len(fams), figsize=(2.3 * len(fams), 7.2), squeeze=False)
    for j, fam in enumerate(fams):
        for i, lvl in enumerate(T.STRESS_FAMILIES[fam]):
            t = T.get(T.stress_name(fam, lvl))
            ax = axes[i, j]
            ax.imshow(t.density, origin='lower', extent=(0, 1, 0, 1), cmap=WHITE_INFERNO, alpha=0.85)
            ax.scatter([t.x0[0]], [t.x0[1]], s=22, color='#444444', zorder=4)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([])
            ax.set_yticks([])
            style(ax, grid=False)
            ax.set_title(f'{fam}  {lvl:g}', fontsize=8.5)
    for i, s in enumerate(('easy', 'medium', 'hard')):
        axes[i, 0].set_ylabel(s, fontsize=9)
    fig.suptitle('Stress-test families (columns) and difficulty levels (rows); dot = start x0', fontsize=10, color=TEXT)
    fig.tight_layout()
    savefig(fig, os.path.join(out, 'fig_stress_targets.png'))


def _stress_heatmap(M_, title, fname, out, fmt='{:.0%}', cmap='Oranges', vmax=1.0, families=None):
    fig, ax = plt.subplots(figsize=(15.5, 0.42 * M_.shape[0] + 1.9))
    A = M_.to_numpy(float)
    im = ax.imshow(A, cmap=cmap, aspect='auto', vmin=0, vmax=vmax)
    ax.set_yticks(range(M_.shape[0]))
    ax.set_yticklabels([label(s) for s in M_.index], fontsize=8)
    ax.set_xticks(range(M_.shape[1]))
    ax.set_xticklabels([f'{l:g}' for _, l in families], fontsize=7.5)
    for (i, j), v in np.ndenumerate(A):
        if np.isfinite(v):
            ax.text(j, i, fmt.format(v), ha='center', va='center', fontsize=6.5,
                    color='white' if v > 0.6 * vmax else TEXT)
    fams = [f for f, _ in families]
    starts = [k for k in range(len(fams)) if k == 0 or fams[k] != fams[k - 1]]
    for k in starts[1:]:
        ax.axvline(k - 0.5, color='white', lw=2.5)
    ends = starts[1:] + [len(fams)]
    sec = ax.secondary_xaxis('top')
    sec.set_xticks([(a + b - 1) / 2 for a, b in zip(starts, ends)])            # centre of each family group
    sec.set_xticklabels([fams[k] for k in starts], fontsize=8.5, color=TEXT)
    sec.tick_params(length=0)
    for sp in sec.spines.values():
        sp.set_visible(False)
    if 'smc' in M_.index:
        ax.axhline(list(M_.index).index('smc') - 0.5, color='white', lw=2.5)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    style(ax, grid=False)
    ax.set_title(title, fontsize=10, pad=24)
    savefig(fig, os.path.join(out, fname))


def analyse_stress(rows, root, out, rep):
    d = rows[rows.exp == 'S']
    if not len(d):
        return
    names, fl = _stress_cols()
    d = d[d.role.isin(['single', 'best'])].copy()
    d['floor_hel'] = d.target.map(lambda t: floor_of(t)['hel'])
    d['fail'] = d.hellinger > d.floor_hel + FAIL_MARGIN
    opt = d[d.kind == 'opt']
    fb = d[(d.kind == 'feedback') & (d.budget == 4.0)]
    order = [s for s in SOLVER_ORDER if s in opt.solver.unique()] + [s for s in ('smc', 'hedac') if s in fb.solver.unique()]
    allr = pd.concat([opt, fb])
    cols = [n for n in names if n in allr.target.unique()]
    famlv = [fl[names.index(n)] for n in cols]
    F = allr.groupby(['solver', 'target']).fail.mean().unstack().reindex(index=order, columns=cols)
    Mm = allr.groupby(['solver', 'target']).mode_missed_frac.mean().unstack().reindex(index=order, columns=cols)
    F.to_csv(os.path.join(out, 'tables', 'stress_fail.csv'))
    Mm.to_csv(os.path.join(out, 'tables', 'stress_missed.csv'))
    med = opt.groupby(['solver', 'target', 'init']).hellinger.median().unstack()
    W = (med.max(1) / med.min(1)).unstack().reindex(index=[s for s in order if s in S.OPTIMISERS], columns=cols)
    W.to_csv(os.path.join(out, 'tables', 'stress_worst_best_init.csv'))
    grp = opt.groupby(['solver', 'init_group']).fail.mean().unstack().reindex(
        index=[s for s in order if s in S.OPTIMISERS], columns=list(GROUP_ORDER))
    grp.to_csv(os.path.join(out, 'tables', 'stress_fail_by_group.csv'))
    fam_tab = allr.assign(family=allr.target.str.split('_').str[1]).groupby(['solver', 'family']).fail.mean().unstack()
    fam_tab = fam_tab.reindex(index=order)
    fam_tab.to_csv(os.path.join(out, 'tables', 'stress_fail_by_family.csv'))

    rep.append('## S — Stress-test families\n')
    rep.append(f'{opt.target.nunique()} targets x {opt.init.nunique()} inits x {opt.solver.nunique()} optimisers x '
               f'{opt.seed.nunique()} seeds = {len(opt)} runs; SMC / HEDAC at path budget 4 (5 seeds).\n')
    rep.append('Share of non-ergodic runs (Hellinger > floor + 0.1) by family (all levels and inits):\n')
    rep.append(md(fam_tab.round(3)) + '\n')
    rep.append('Share of non-ergodic runs by init group (optimisers, all stress targets):\n')
    rep.append(md(grp.round(3)) + '\n')
    rep.append('Per target (columns easy -> hard within a family):\n')
    rep.append(md(F.round(2)) + '\n')

    _stress_heatmap(F, 'Stress tests: share of runs not ergodic (all inits and seeds; SMC / HEDAC at path length 4)',
                    'fig_stress_fail.png', out, families=famlv)
    _stress_heatmap(Mm, 'Stress tests: share of target regions missed (< 50 % of their time)',
                    'fig_stress_missed.png', out, families=famlv)
    _stress_heatmap(W, 'Stress tests: worst / best init (median Hellinger over seeds)', 'fig_stress_init.png', out,
                    fmt='{:.2f}', cmap='Blues', vmax=float(np.nanmax(W.to_numpy())), families=famlv)
    gallery_stress(root, out)


def gallery_stress(root, out, init='line_sun'):
    """Hardest level of every family x every optimiser, from `init` (seeds 0-2)."""
    from solver_init_study import targets as T
    from solver_init_study.run_study import safe_name
    fams = list(T.STRESS_FAMILIES)
    sol = list(SOLVER_ORDER)
    fig, axes = plt.subplots(len(fams), len(sol), figsize=(2.0 * len(sol), 2.05 * len(fams)), squeeze=False)
    found = False
    for r_, fam in enumerate(fams):
        t = T.get(T.stress_name(fam, T.STRESS_FAMILIES[fam][-1]))
        for c_, s in enumerate(sol):
            ax = axes[r_, c_]
            ax.imshow(t.density, origin='lower', extent=(0, 1, 0, 1), cmap=WHITE_INFERNO, alpha=0.55)
            hits = sorted(glob.glob(os.path.join(root, 'finals', safe_name(f'S|opt|{t.name}|{init}|{s}||') + 'n*.npz')))
            if hits:
                found = True
                z = np.load(hits[0])
                ax.plot(z['init'][0][:, 0], z['init'][0][:, 1], color=TEXT2, lw=0.9, ls='--', alpha=0.8)
                for k, X in enumerate(z['final'][:3]):
                    ax.plot(X[:, 0], X[:, 1], color='#00C853', lw=2.0 if k == 0 else 1.0, alpha=0.95 if k == 0 else 0.3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([])
            ax.set_yticks([])
            style(ax, grid=False)
            if r_ == 0:
                ax.set_title(label(s), fontsize=7)
            if c_ == 0:
                ax.set_ylabel(t.name.replace('S_', ''), fontsize=8)
    if found:
        fig.suptitle(f'Hardest level of every stress family, init {init} (dashed), final trajectories of seeds 0-2',
                     fontsize=10, color=TEXT)
        fig.tight_layout()
        savefig(fig, os.path.join(out, f'fig_stress_gallery_{init}.png'))
    else:
        plt.close(fig)


def analyse_w8(rows, out, rep):
    d = rows[(rows.exp == 'W8') & rows.role.isin(['single', 'best'])]
    if not len(d):
        return
    fb = d[d.kind == 'feedback'].groupby(['solver', 'target', 'budget']).agg(erg=('erg_k10', 'median'),
                                                                           hel=('hellinger', 'median'),
                                                                           jerk=('jerk_rms', 'median')).reset_index()
    op = d[d.kind == 'opt'].groupby(['solver', 'target', 'init', 'hp_tag']).agg(
        L=('path_len', 'median'), erg=('erg_k10', 'median'), hel=('hellinger', 'median'), jerk=('jerk_rms', 'median')).reset_index()
    fb.to_csv(os.path.join(out, 'tables', 'w8_feedback.csv'), index=False)
    op.to_csv(os.path.join(out, 'tables', 'w8_optimised.csv'), index=False)
    # matched comparison: for every optimised point, the feedback value at the same path length
    rows_m = []
    for _, r in op.iterrows():
        for s in fb.solver.unique():
            f = fb[(fb.solver == s) & (fb.target == r.target)].sort_values('budget')
            if not len(f) or r.L > f.budget.max() or r.L < f.budget.min():
                continue
            rows_m.append(dict(target=r.target, optimiser=r.solver, init=r.init, L=r.L, opt_hel=r.hel,
                               feedback=s, fb_hel=float(np.interp(r.L, f.budget, f.hel)),
                               opt_erg=r.erg, fb_erg=float(np.exp(np.interp(r.L, f.budget, np.log(f.erg)))),
                               opt_jerk=r.jerk, fb_jerk=float(np.interp(r.L, f.budget, f.jerk))))
    if rows_m:
        mm = pd.DataFrame(rows_m)
        mm.to_csv(os.path.join(out, 'tables', 'w8_matched.csv'), index=False)
        s_ = mm.groupby(['feedback', 'optimiser']).agg(fb_hel=('fb_hel', 'median'), opt_hel=('opt_hel', 'median'),
                                                      fb_erg=('fb_erg', 'median'), opt_erg=('opt_erg', 'median'),
                                                      jerk_fb=('fb_jerk', 'median'), jerk_opt=('opt_jerk', 'median'))
        rep.append('## W8 — Finite-horizon quality\n')
        rep.append('Optimised trajectories vs. feedback controllers at equal path length (median over targets, inits, weights):\n')
        rep.append(md(s_.round(3)) + '\n')
    tg = list(fb.target.unique())
    fig, axes = plt.subplots(1, len(tg), figsize=(3.6 * len(tg), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    mk = {'fourier_gn': 'o', 'tsvec': 's', 'kernel_erg': '^'}
    for ax, t in zip(axes, tg):
        for s, col in (('smc', C1), ('hedac', C2)):
            g = fb[(fb.solver == s) & (fb.target == t)].sort_values('budget')
            if len(g):
                ax.plot(g.budget, g.hel, color=col, lw=2, label=label(s))
        for s in mk:
            g = op[(op.solver == s) & (op.target == t)]
            if len(g):
                ax.scatter(g.L, g.hel, color=C3, marker=mk[s], s=18, alpha=0.8, label=f'optimised: {label(s)}')
        ax.set_xscale('log')
        ax.set_title(t, fontsize=9)
        ax.set_xlabel('path length budget')
        style(ax)
    axes[0].set_ylabel('Hellinger (median)')
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    savefig(fig, os.path.join(out, 'fig_w8_horizon.png'))


# ---------------------------------------------------------------------------------------------
# qualitative gallery
# ---------------------------------------------------------------------------------------------

def gallery(root, out, target='quad4', inits=('line_sun', 'tsp', 'point', 'far_line')):
    from solver_init_study import targets as T
    from solver_init_study.run_study import safe_name
    t = T.get(target)
    sol = list(SOLVER_ORDER)
    fig, axes = plt.subplots(len(inits), len(sol), figsize=(2.0 * len(sol), 2.1 * len(inits)), squeeze=False)
    found = False
    for r_, ini in enumerate(inits):
        for c_, s in enumerate(sol):
            ax = axes[r_, c_]
            ax.imshow(t.density, origin='lower', extent=(0, 1, 0, 1), cmap=WHITE_INFERNO, alpha=0.55)
            hits = sorted(glob.glob(os.path.join(root, 'finals', safe_name(f'W1|opt|{target}|{ini}|{s}||') + 'n*.npz')))
            if hits:
                found = True
                z = np.load(hits[0])
                ax.plot(z['init'][0][:, 0], z['init'][0][:, 1], color=TEXT2, lw=1.0, ls='--', alpha=0.8)
                for k, X in enumerate(z['final'][:3]):
                    ax.plot(X[:, 0], X[:, 1], color='#00C853', lw=2.2 if k == 0 else 1.2, alpha=0.95 if k == 0 else 0.3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([])
            ax.set_yticks([])
            style(ax, grid=False)
            if r_ == 0:
                ax.set_title(label(s), fontsize=7)
            if c_ == 0:
                ax.set_ylabel(ini, fontsize=8)
    if found:
        fig.suptitle(f'{target}: init (dashed) and final trajectories of seeds 0-2', fontsize=10, color=TEXT)
        fig.tight_layout()
        savefig(fig, os.path.join(out, f'fig_gallery_{target}.png'))
    else:
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='main')
    args = ap.parse_args()
    root = os.path.join(RESULTS_DIR, args.tag)
    out = os.path.join(root, 'analysis')
    os.makedirs(os.path.join(out, 'tables'), exist_ok=True)
    rows, tr = load(root)
    if not len(rows):
        print('no rows in', root)
        return
    rep = [f'# Solver initialisation study — analysis `{args.tag}`\n',
           f'{len(rows)} result rows, {len(tr)} trace rows, experiments: {sorted(rows.exp.unique())}.\n']
    analyse_w1(rows, out, rep)
    analyse_w1_modes(rows, out, rep)
    analyse_w2(rows, out, rep)
    analyse_w3(rows, tr, out, rep)
    analyse_w4(rows, tr, out, rep)
    analyse_w5(rows, out, rep)
    analyse_w6(rows, out, rep)
    analyse_w7(rows, out, rep)
    analyse_w8(rows, out, rep)
    for tg in ('quad4', 'A', 'gmm6', 'sun_gmm3'):
        gallery(root, out, tg)
    for tg in ('quad4', 'ring'):
        figure_w7(root, out, tg)
    figure_inits(out)
    figure_w4_examples(root, out)
    analyse_stress(rows, root, out, rep)
    figure_stress_targets(out)
    with open(os.path.join(out, 'report.md'), 'w') as fh:
        fh.write('\n'.join(rep))
    print('  wrote', os.path.relpath(os.path.join(out, 'report.md'), _arch))


if __name__ == '__main__':
    main()
