"""E1.3a: pre-registered RQ1 contrasts, descriptive tables and figures from analyze_e1 output.

Inputs: <run>/analysis/{missions,horizons,rounds_info}.csv written by `analyze_e1.py`.
Everything follows 02_research_plan.md section 1 (RQ1) and section 5 (statistics):

* Unit = base shape. Pairs are matched on (shape name, seed); a missing partner raises. Seed
  differences are averaged per shape name first, then the name means of known duplicate densities
  (VAL: `greek_upper_0` is the same density as `A`) are averaged with equal weight into one unit.
* Primary family F1 (Holm, 10 tests): difference of RMDT at r >= 0.90 (sustained recovery,
  unrecovered runs count with D_max), per kernel for the five registered contrasts
  (`PRIMARY_CONTRASTS`). Two-sided Wilcoxon over units, median of unit differences with a
  shape-clustered percentile bootstrap CI (10 000 replicates), share of units where A is better.
* Everything else is exploratory (raw p-values, no Holm, labelled as such): the same contrasts for
  RMDT at r = 0.75 / 0.95, the recovered seed share and H(D) at D in {10, 20, 30, 45, 60}, and the
  exploratory contrast list (`EXPLORATORY_CONTRASTS`).
* Recovery per (kernel, method): seed share with unit-clustered bootstrap CI, shape-level share
  (unit recovered if >= 2/3 of its runs recovered) with Wilson CI, RMDT at all thresholds.
* Best method per horizon: per-unit mean H(D), median over units with bootstrap CI, rank, and the
  paired gap of the best to the runner-up. Early phase = mean H over 1 <= D <= 15, late phase =
  mean H over 45 <= D <= 60 (per mission, then per unit).
* Per round: joint info gain, belief change and Hellinger drop per metre; per-second values only
  from missions not flagged `contended` (count reported).

Figures (project plot style): survival curves (share of runs with sustained recovery at or before
D, no KM), median H(D) with 95 % bootstrap bands, info gain per round and belief change vs D.

    python research_2026_12/analyze_e1_stats.py --run e1_1_main_val
    python research_2026_12/analyze_e1_stats.py --analysis_dir <dir> --out <dir> --n_boot 2000
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import subprocess
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import recovery, stats  # noqa: E402

STATS_VERSION = 'analyze_e1_stats_v1'
RUNS_ROOT = _HERE.parents[1] / 'Kontext' / '2026-12-19_autonome_forschung' / 'runs'
THRESHOLDS = ('75', '90', '95')
TABLE_HORIZONS = (10, 20, 30, 45, 60)
BEST_HORIZONS = (5, 10, 15, 20, 30, 45, 60)
EARLY, LATE = (1.0, 15.0), (45.0, 60.0)
KERNELS = ('rbf', 'ak')
DEFAULT_DUPLICATES = {'greek_upper_0': 'A'}   # identical densities in VAL (plan P1 / section 5)

PRIMARY_CONTRASTS = (                         # plan section 1, family F1 (x 2 kernels)
    ('dit630+A25', 'lin+A100'),
    ('old500+A25', 'lin+A100'),
    ('lin+A100', 'lawn'),
    ('dit630+A25', 'lawn'),
    ('dit630+A25', 'igreedy'),
)
EXPLORATORY_CONTRASTS = (
    ('unet630+A25', 'old500+A25'),
    ('unet630@0', 'old500@0'),
    ('dit630@0', 'dit630+A25'),
    ('old500@0', 'old500+A25'),
    ('unet630@0', 'unet630+A25'),
    ('selfsup@0', 'selfsup+A25'),
    ('lin+A500', 'lin+A100'),
    ('dit630+A25', 'lin+A500'),
    ('dit630+A25', 'cgreedy'),
    ('dit630+A25', 'rw'),
    ('igreedy', 'lawn'),
)
METHOD_ORDER = ('old500@0', 'dit630@0', 'unet630@0', 'selfsup@0', 'old500+A25', 'dit630+A25',
                'unet630+A25', 'selfsup+A25', 'lin+A100', 'lin+A500', 'lawn', 'rw', 'igreedy',
                'cgreedy')

# ---------------------------------------------------------------------------------------------
# Loading and unit aggregation
# ---------------------------------------------------------------------------------------------

_STR_COLS = {'kernel', 'shape', 'method', 'stop_reason'}


def _parse(v: str):
    if v in ('True', 'False'):
        return v == 'True'
    try:
        return float(v)
    except ValueError:
        return v


def read_csv(path: pathlib.Path) -> list[dict]:
    with path.open(newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        d = {k: (v if k in _STR_COLS else _parse(v)) for k, v in r.items()}
        if 'seed' in d:
            d['seed'] = int(d['seed'])
        out.append(d)
    return out


def unit_of(name: str, duplicates: dict) -> str:
    return duplicates.get(name, name)


def two_step_unit_means(values: dict, duplicates: dict):
    """values: (name, seed) -> float. Mean over seeds per name, then equal-weight mean of the
    names in each unit. Returns (units sorted, unit values, n_names per unit)."""
    per_name: dict = {}
    for (name, _seed), v in values.items():
        per_name.setdefault(name, []).append(v)
    per_unit: dict = {}
    for name, vs in per_name.items():
        per_unit.setdefault(unit_of(name, duplicates), []).append(float(np.mean(vs)))
    units = sorted(per_unit)
    return units, np.array([np.mean(per_unit[u]) for u in units]), [len(per_unit[u]) for u in units]


def paired_unit_diffs(values_a: dict, values_b: dict, duplicates: dict):
    """Per-unit A - B after pairing on (name, seed); unmatched keys raise (stats module rule)."""
    if set(values_a) != set(values_b):
        missing = sorted(set(values_a) ^ set(values_b), key=str)[:5]
        raise ValueError(f'unpaired (shape, seed) keys between methods, e.g. {missing}')
    diffs = {k: values_a[k] - values_b[k] for k in values_a}
    units, d, _ = two_step_unit_means(diffs, duplicates)
    return units, d


def mission_values(missions: list[dict], kernel: str, method: str, fn) -> dict:
    out = {}
    for m in missions:
        if m['kernel'] == kernel and m['method'] == method:
            key = (m['shape'], m['seed'])
            if key in out:
                raise ValueError(f'duplicate mission row {kernel}/{method}/{key}')
            out[key] = float(fn(m))
    return out


def rmdt_value(tag: str, d_max: float):
    """Per-mission contribution to the RMDT: D* if (sustained) recovered, else D_max."""
    return lambda m: min(float(m[f'time{tag}']), d_max) if m[f'rec{tag}'] else d_max


def boot_median_rows(mat: np.ndarray, n_boot: int, seed: int = 0, alpha: float = 0.05):
    """Vectorized unit bootstrap of the column-wise nanmedian. mat: (units, G)."""
    rng = np.random.default_rng(seed)
    k = mat.shape[0]
    idx = rng.integers(0, k, size=(n_boot, k))
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            reps = np.nanmedian(mat[idx], axis=1)            # (n_boot, G)
            lo, hi = np.nanquantile(reps, [alpha / 2, 1 - alpha / 2], axis=0)
            est = np.nanmedian(mat, axis=0)
    return est, lo, hi


# ---------------------------------------------------------------------------------------------
# Contrasts
# ---------------------------------------------------------------------------------------------

def contrast_row(missions, kernel, a, b, endpoint, fn, duplicates, n_boot, lower_is_better=True):
    va, vb = mission_values(missions, kernel, a, fn), mission_values(missions, kernel, b, fn)
    if not va or not vb:
        return None
    units, d = paired_unit_diffs(va, vb, duplicates)
    ci = stats.cluster_bootstrap_ci(d, n_boot=n_boot)
    w = stats.wilcoxon_units(d)
    fb = stats.fraction_better(d, lower_is_better=lower_is_better, n_boot=n_boot)
    return dict(kernel=kernel, method_a=a, method_b=b, endpoint=endpoint, n_units=len(units),
                n_pairs=len(va), median_diff=ci['estimate'], ci_lo=ci['lo'], ci_hi=ci['hi'],
                mean_diff=float(np.mean(d)), frac_a_better=fb['estimate'],
                frac_a_better_lo=fb['lo'], frac_a_better_hi=fb['hi'],
                wilcoxon_stat=w['statistic'], p=w['p'], small_n=w['small_n'])


def primary_family(missions, d_max, duplicates, n_boot):
    """F1: RMDT90 difference, 5 contrasts x 2 kernels, Holm over all present tests."""
    rows = []
    for kernel in KERNELS:
        for a, b in PRIMARY_CONTRASTS:
            r = contrast_row(missions, kernel, a, b, 'RMDT90', rmdt_value('90', d_max), duplicates, n_boot)
            if r is not None:
                rows.append(r)
    if rows:
        h = stats.holm([r['p'] for r in rows])
        for r, pa, rej in zip(rows, h['p_adj'], h['reject']):
            r.update(family='F1', family_size=len(rows), p_holm=float(pa), reject_holm=bool(rej))
    return rows


def secondary_contrasts(missions, d_max, duplicates, n_boot):
    """Exploratory (no Holm): other endpoints of the primary pairs, and the exploratory pairs."""
    endpoints = [(f'RMDT{t}', rmdt_value(t, d_max), True) for t in THRESHOLDS]
    endpoints += [('rec90_share', lambda m: float(bool(m['rec90'])), False)]
    endpoints += [(f'H_{D}', (lambda D: lambda m: m[f'H_{D}'])(D), True) for D in TABLE_HORIZONS]
    endpoints += [('r_dmax', lambda m: m['r_dmax'], False)]
    rows = []
    for kernel in KERNELS:
        for pair_set, label in ((PRIMARY_CONTRASTS, 'primary_pair'), (EXPLORATORY_CONTRASTS, 'exploratory_pair')):
            for a, b in pair_set:
                for name, fn, lower in endpoints:
                    if label == 'primary_pair' and name == 'RMDT90':
                        continue          # that is the F1 test itself
                    r = contrast_row(missions, kernel, a, b, name, fn, duplicates, n_boot, lower)
                    if r is not None:
                        r.update(family='exploratory', pair_set=label)
                        rows.append(r)
    return rows


# ---------------------------------------------------------------------------------------------
# Descriptive tables
# ---------------------------------------------------------------------------------------------

def methods_of(missions, kernel):
    present = {m['method'] for m in missions if m['kernel'] == kernel}
    return [m for m in METHOD_ORDER if m in present] + sorted(present - set(METHOD_ORDER))


def recovery_table(missions, d_max, duplicates, n_boot):
    rows = []
    for kernel in KERNELS:
        for meth in methods_of(missions, kernel):
            ms = [m for m in missions if m['kernel'] == kernel and m['method'] == meth]
            row = dict(kernel=kernel, method=meth, n_runs=len(ms))
            for t in THRESHOLDS:
                ev = {(m['shape'], m['seed']): float(bool(m[f'rec{t}'])) for m in ms}
                units, share, _ = two_step_unit_means(ev, duplicates)
                ci = stats.cluster_bootstrap_ci(share, stat=np.mean, n_boot=n_boot)
                k = int(np.sum(share >= 2 / 3 - 1e-9))
                lo, hi = stats.wilson_ci(k, len(units))
                rm = {(m['shape'], m['seed']): rmdt_value(t, d_max)(m) for m in ms}
                _, rm_u, _ = two_step_unit_means(rm, duplicates)
                rci = stats.cluster_bootstrap_ci(rm_u, stat=np.mean, n_boot=n_boot)
                times = np.array([float(m[f'time{t}']) for m in ms])
                events = np.array([bool(m[f'rec{t}']) for m in ms])
                row.update({f'seed_share_rec{t}': ci['estimate'], f'seed_share_rec{t}_lo': ci['lo'],
                            f'seed_share_rec{t}_hi': ci['hi'], f'shapes_rec{t}': k,
                            f'shape_share_rec{t}': k / len(units), f'shape_share_rec{t}_lo': lo,
                            f'shape_share_rec{t}_hi': hi, f'rmdt{t}': rci['estimate'],
                            f'rmdt{t}_lo': rci['lo'], f'rmdt{t}_hi': rci['hi'],
                            f'rmst_km{t}': recovery.rmst_km(times, events, d_max)})
            row['n_units'] = len(units)
            row['n_admin_censored'] = int(sum(bool(m['admin_censored']) for m in ms))
            row['median_r_dmax'] = float(np.median([m['r_dmax'] for m in ms]))
            row['frac_r_gt1'] = float(np.mean([bool(m['r_gt1']) for m in ms]))
            row['median_final_cum_dist'] = float(np.median([m['final_cum_dist'] for m in ms]))
            row['mean_budget_conforming'] = float(np.mean([m['budget_conforming_frac'] for m in ms]))
            rows.append(row)
    return rows


def horizon_unit_matrix(horizons, kernel, method, grid, duplicates, col='hellinger'):
    """(units, len(grid)) matrix of per-unit two-step means of `col` at each horizon."""
    vals: dict = {}
    for h in horizons:
        if h['kernel'] == kernel and h['method'] == method:
            vals.setdefault((h['shape'], h['seed']), {})[float(h['D'])] = float(h[col])
    if not vals:
        return [], np.zeros((0, len(grid)))
    cols = []
    for D in grid:
        per = {k: v.get(float(D), float('nan')) for k, v in vals.items()}
        units, u, _ = _nan_two_step(per, duplicates)
        cols.append(u)
    return units, np.stack(cols, axis=1)


def _nan_two_step(values: dict, duplicates: dict):
    per_name: dict = {}
    for (name, _seed), v in values.items():
        per_name.setdefault(name, []).append(v)
    per_unit: dict = {}
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for name, vs in per_name.items():
            per_unit.setdefault(unit_of(name, duplicates), []).append(float(np.nanmean(vs)))
        units = sorted(per_unit)
        return units, np.array([np.nanmean(per_unit[u]) for u in units]), [len(per_unit[u]) for u in units]


def phase_values(horizons, kernel, method, lo, hi):
    """Per mission mean H over lo <= D <= hi."""
    acc: dict = {}
    for h in horizons:
        if h['kernel'] == kernel and h['method'] == method and lo - 1e-9 <= float(h['D']) <= hi + 1e-9:
            acc.setdefault((h['shape'], h['seed']), []).append(float(h['hellinger']))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return {k: float(np.nanmean(v)) for k, v in acc.items()}


def best_per_horizon(missions, horizons, duplicates, n_boot):
    """Median per-unit H per method at each table horizon and in the early/late phase; rank 1 =
    lowest median H; gap = paired median of (best - runner-up) per unit with CI."""
    rows = []
    for kernel in KERNELS:
        meths = methods_of(missions, kernel)
        cells = [(f'D={D}', {'kind': 'horizon', 'D': D}) for D in BEST_HORIZONS]
        cells += [('early_1-15', {'kind': 'phase', 'rng': EARLY}), ('late_45-60', {'kind': 'phase', 'rng': LATE})]
        for label, spec in cells:
            per_method = {}
            for meth in meths:
                if spec['kind'] == 'horizon':
                    D = spec['D']
                    vals = {(h['shape'], h['seed']): float(h['hellinger']) for h in horizons
                            if h['kernel'] == kernel and h['method'] == meth and abs(float(h['D']) - D) < 1e-9}
                else:
                    vals = phase_values(horizons, kernel, meth, *spec['rng'])
                if vals:
                    per_method[meth] = vals
            if not per_method:
                continue
            summ = {}
            for meth, vals in per_method.items():
                units, u, _ = _nan_two_step(vals, duplicates)
                ok = np.isfinite(u)
                ci = stats.cluster_bootstrap_ci(u[ok], n_boot=n_boot) if ok.any() else \
                    dict(estimate=float('nan'), lo=float('nan'), hi=float('nan'))
                summ[meth] = (ci, int(ok.sum()))
            order = sorted(summ, key=lambda k: (math.inf if not math.isfinite(summ[k][0]['estimate'])
                                                else summ[k][0]['estimate']))
            gap = dict(estimate=float('nan'), lo=float('nan'), hi=float('nan'))
            if len(order) > 1:
                va, vb = per_method[order[0]], per_method[order[1]]
                common = set(va) & set(vb)
                if common:
                    d = {k: va[k] - vb[k] for k in common}
                    _, du, _ = _nan_two_step(d, duplicates)
                    du = du[np.isfinite(du)]
                    if du.size:
                        gap = stats.cluster_bootstrap_ci(du, n_boot=n_boot)
            for rank, meth in enumerate(order, 1):
                ci, n_ok = summ[meth]
                row = dict(kernel=kernel, cell=label, rank=rank, method=meth, median_H=ci['estimate'],
                           ci_lo=ci['lo'], ci_hi=ci['hi'], n_units=n_ok)
                if rank == 1:
                    row.update(runner_up=order[1] if len(order) > 1 else '', gap_to_runner_up=gap['estimate'],
                               gap_lo=gap['lo'], gap_hi=gap['hi'])
                rows.append(row)
    return rows


def round_info_table(rounds, duplicates, n_boot):
    """Per (kernel, method, round): unit-median of per-metre metrics; per-second metrics only
    from non-contended missions."""
    rows = []
    groups: dict = {}
    for r in rounds:
        groups.setdefault((r['kernel'], r['method'], int(r['round'])), []).append(r)
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    for (kernel, meth, rnd), rs in sorted(groups.items(), key=lambda g: (g[0][0], order.get(g[0][1], 99), g[0][2])):
        row = dict(kernel=kernel, method=meth, round=rnd, n_missions=len(rs),
                   n_contended=int(sum(bool(r['contended']) for r in rs)))
        for col in ('realized_len', 'info_gain', 'info_gain_per_m', 'belief_change_per_m',
                    'hellinger_drop_per_m', 'info_gain_per_s', 'hellinger_drop_per_s', 't_plan'):
            use = [r for r in rs if not (col.endswith('_per_s') or col == 't_plan') or not bool(r['contended'])]
            vals = {(r['shape'], r['seed']): float(r[col]) for r in use}
            if not vals:
                row.update({f'{col}_median': float('nan'), f'{col}_lo': float('nan'), f'{col}_hi': float('nan')})
                continue
            _, u, _ = _nan_two_step(vals, duplicates)
            u = u[np.isfinite(u)]
            ci = stats.cluster_bootstrap_ci(u, n_boot=n_boot) if u.size else \
                dict(estimate=float('nan'), lo=float('nan'), hi=float('nan'))
            row.update({f'{col}_median': ci['estimate'], f'{col}_lo': ci['lo'], f'{col}_hi': ci['hi']})
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------

_HUES = {'old500': '#1565C0', 'dit630': '#00C853', 'unet630': '#6A1B9A', 'selfsup': '#EF6C00',
         'lin': '#455A64', 'lawn': '#C62828', 'rw': '#8D6E63', 'igreedy': '#00838F', 'cgreedy': '#F9A825'}


def method_style(meth: str) -> dict:
    base = meth.split('@')[0].split('+')[0]
    dashed = meth.endswith('@0') or meth == 'lin+A500'
    return dict(color=_HUES.get(base, '#555555'), ls='--' if dashed else '-',
                lw=2.2 if meth == 'dit630+A25' else 1.5)


def _style_ax(ax):
    ax.set_facecolor('white')
    ax.grid(True, alpha=0.2)
    for s in ax.spines.values():
        s.set_color('#ccc')
    ax.tick_params(colors='#555')
    ax.xaxis.label.set_color('#1A1A2E')
    ax.yaxis.label.set_color('#1A1A2E')
    ax.title.set_color('#1A1A2E')


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def fig_survival(missions, d_max, out: pathlib.Path, tag: str = '90'):
    plt = _plt()
    grid = np.linspace(0, d_max, 121)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor='white', sharey=True)
    for ax, kernel in zip(axes, KERNELS):
        for meth in methods_of(missions, kernel):
            ms = [m for m in missions if m['kernel'] == kernel and m['method'] == meth]
            t = np.array([float(m[f'time{tag}']) for m in ms])
            e = np.array([bool(m[f'rec{tag}']) for m in ms])
            ax.step(grid, recovery.recovered_fraction_curve(t, e, grid), where='post', label=meth,
                    **method_style(meth))
        ax.set_title(f'{kernel.upper()}: sustained recovery r >= 0.{tag[:2]}')
        ax.set_xlabel('cumulative path length D')
        _style_ax(ax)
    axes[0].set_ylabel('share of runs recovered (all runs)')
    axes[1].legend(fontsize=7, ncol=2, frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor='white')
    plt.close(fig)


def fig_hellinger(missions, horizons, d_max, duplicates, n_boot, out: pathlib.Path):
    plt = _plt()
    grid = np.arange(0.0, d_max + 1e-9, 1.0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor='white', sharey=True)
    for ax, kernel in zip(axes, KERNELS):
        for meth in methods_of(missions, kernel):
            units, mat = horizon_unit_matrix(horizons, kernel, meth, grid, duplicates)
            if not units:
                continue
            est, lo, hi = boot_median_rows(mat, n_boot)
            st = method_style(meth)
            ax.plot(grid, est, label=meth, **st)
            if not meth.endswith('@0'):
                ax.fill_between(grid, lo, hi, color=st['color'], alpha=0.10, lw=0)
        ax.set_title(f'{kernel.upper()}: Hellinger(truth, belief), median over shapes, 95% CI')
        ax.set_xlabel('cumulative path length D')
        _style_ax(ax)
    axes[0].set_ylabel('H(D)')
    axes[1].legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor='white')
    plt.close(fig)


def fig_info_gain(missions, horizons, round_rows, d_max, duplicates, n_boot, out: pathlib.Path):
    plt = _plt()
    grid = np.arange(1.0, d_max + 1e-9, 1.0)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), facecolor='white')
    for j, kernel in enumerate(KERNELS):
        ax = axes[0, j]
        for meth in methods_of(missions, kernel):
            rr = [r for r in round_rows if r['kernel'] == kernel and r['method'] == meth]
            if not rr:
                continue
            x = np.array([r['round'] for r in rr]) + 1
            ax.plot(x, [r['info_gain_per_m_median'] for r in rr], marker='o', ms=3, label=meth,
                    **method_style(meth))
        ax.set_title(f'{kernel.upper()}: joint GP info gain per metre and round (median)')
        ax.set_xlabel('round')
        ax.set_ylabel('info gain per unit length [nats]')
        _style_ax(ax)
        ax = axes[1, j]
        for meth in methods_of(missions, kernel):
            units, mat = horizon_unit_matrix(horizons, kernel, meth, grid, duplicates, col='belief_change')
            if not units:
                continue
            est, _, _ = boot_median_rows(mat, min(n_boot, 500))
            ax.plot(grid, est, label=meth, **method_style(meth))
        ax.set_yscale('log')
        ax.set_title(f'{kernel.upper()}: belief change KL(p_D || p_(D-1)) (median)')
        ax.set_xlabel('cumulative path length D')
        ax.set_ylabel('belief change [nats]')
        _style_ax(ax)
    axes[0, 1].legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor='white')
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------

def write_csv(path: pathlib.Path, rows: list[dict]):
    if not rows:
        return
    keys: list = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _git_commit() -> str:
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=_HERE, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:    # noqa: BLE001
        return 'unknown'


def check_complete(missions):
    """Count missing (kernel, method, shape, seed) cells against the full factorial present."""
    shapes = sorted({(m['shape'], m['seed']) for m in missions})
    out = []
    for kernel in KERNELS:
        for meth in methods_of(missions, kernel):
            have = {(m['shape'], m['seed']) for m in missions if m['kernel'] == kernel and m['method'] == meth}
            miss = [s for s in shapes if s not in have]
            if miss:
                out.append(dict(kernel=kernel, method=meth, n_missing=len(miss), example=str(miss[:3])))
    return out


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--run', help='run id under Kontext/.../runs (uses <run>/analysis)')
    g.add_argument('--analysis_dir', help='directory with missions.csv, horizons.csv, rounds_info.csv')
    p.add_argument('--out', help='output directory (default <analysis_dir>/stats)')
    p.add_argument('--d_max', type=float, default=60.0)
    p.add_argument('--n_boot', type=int, default=10_000, help='bootstrap replicates (plan: 10 000)')
    p.add_argument('--duplicates', default='greek_upper_0:A',
                   help="name:unit pairs merged into one unit (comma separated; '' for none)")
    p.add_argument('--allow_incomplete', action='store_true',
                   help='run even if some (kernel, method, shape, seed) cells are missing (pilot use)')
    p.add_argument('--no_figures', action='store_true')
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    adir = pathlib.Path(args.analysis_dir) if args.analysis_dir else RUNS_ROOT / args.run / 'analysis'
    out = pathlib.Path(args.out) if args.out else adir / 'stats'
    duplicates = dict(x.split(':') for x in args.duplicates.split(',') if x)
    paths = {k: adir / f'{k}.csv' for k in ('missions', 'horizons', 'rounds_info')}
    for k, pth in paths.items():
        if not pth.is_file():
            raise SystemExit(f'missing input {pth}')
    missions = read_csv(paths['missions'])
    horizons = read_csv(paths['horizons'])
    rounds = read_csv(paths['rounds_info'])
    incomplete = check_complete(missions)
    if incomplete and not args.allow_incomplete:
        raise SystemExit(f'incomplete factorial ({len(incomplete)} kernel x method cells with missing runs), '
                         f'e.g. {incomplete[:2]}; use --allow_incomplete for pilots')
    out.mkdir(parents=True, exist_ok=True)
    nb = args.n_boot
    f1 = primary_family(missions, args.d_max, duplicates, nb)
    write_csv(out / 'f1_primary_contrasts.csv', f1)
    write_csv(out / 'exploratory_contrasts.csv', secondary_contrasts(missions, args.d_max, duplicates, nb))
    write_csv(out / 'recovery_by_method.csv', recovery_table(missions, args.d_max, duplicates, nb))
    write_csv(out / 'best_per_horizon.csv', best_per_horizon(missions, horizons, duplicates, nb))
    rr = round_info_table(rounds, duplicates, min(nb, 2000))
    write_csv(out / 'round_info_by_method.csv', rr)
    if incomplete:
        write_csv(out / 'incomplete_cells.csv', incomplete)
    if not args.no_figures:
        fig_survival(missions, args.d_max, out / 'survival_r90.png', '90')
        fig_hellinger(missions, horizons, args.d_max, duplicates, min(nb, 2000), out / 'hellinger_median_ci.png')
        fig_info_gain(missions, horizons, rr, args.d_max, duplicates, min(nb, 2000), out / 'info_gain.png')
    cfg = dict(version=STATS_VERSION, analysis_dir=str(adir), inputs={k: _sha(p) for k, p in paths.items()},
               n_boot=nb, d_max=args.d_max, duplicates=duplicates, git=_git_commit(),
               n_missions=len(missions), incomplete_cells=len(incomplete),
               primary_contrasts=[list(c) for c in PRIMARY_CONTRASTS], kernels=list(KERNELS),
               status='pending review (non-author result review required)')
    (out / 'stats_config.json').write_text(json.dumps(cfg, indent=1), encoding='utf-8')
    for r in f1:
        print(f"[F1] {r['kernel']:3s} {r['method_a']:>11s} vs {r['method_b']:<9s} dRMDT90 median "
              f"{r['median_diff']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]  p={r['p']:.3g} "
              f"p_holm={r['p_holm']:.3g}  n_units={r['n_units']}")
    print(f'[stats] wrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
