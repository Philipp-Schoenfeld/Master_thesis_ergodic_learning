"""Section 7a seed/start stability, variance decomposition, and RQ2/W6 thesis figures (CPU, read-only).

Produces two complementary, reproducible CPU-only deliverables on finished main runs:
1. Seed/start stability & unbalanced one-way random-effects variance decomposition (ICC) across
   RQ1 (e1_1_main_val, e1_6_conf, e1_1_s5_ak) and RQ2 (e2_1_curves_val, e2_5_curves_conf):
   - Unbalanced ANOVA variance components (var_between_density, var_within_seed, ICC, share of
     unit-mean variance due to density, and maximum theoretical % SE reduction from m -> inf seeds).
   - Single-seed and Leave-One-Seed-Out (LOSO) contrast stability across all primary/key contrasts.
   - Empirical C(5, 3) = 10 three-seed subset distribution on E1.1-S5 (5 seeds, AK dit630+A25 vs lawn).
   - Pairwise single-seed method rank stability (Spearman rho across methods).
2. Missing thesis-grade RQ2 & W6 curve/Pareto tables and figures (CLAUDE.md visualization aesthetics):
   - rq2_anytime_curves.csv: density-aggregated median + 95% cluster-bootstrap CI of E_arclen/R*,
     E_param/R*, jerk_constant, jerk_param, curvature_p95, length across budgets 0..1000 for Adam,
     Sun, TSVEC beta=100 coupled, and TSVEC uncoupled (VAL & CONF25).
   - rq2_time_curves.csv: matched 10-shape E2.2T measured end-to-end wall time vs E_arclen/R*.
   - w6_v2_time_curves.csv: matched 10-shape E6.2T measured wall time vs E_arclen/R* (CFG 1 vs CFG 2).
   - Figures:
     * fig_rq2_anytime_and_time.png (2x2: VAL/CONF25 anytime curves, metric conflict, E2.2T wall time)
     * fig_rq2_smoothness_pareto.png (1x2: VAL/CONF25 E_arclen/R* vs constant-speed jerk Pareto)
     * fig_w6_v1_v2_summary.png (1x2: E6.2T fast-sampler time Pareto + CONF25 V1/V2 paired factors)
     * fig_seed_stability_variance.png (2x2: RQ1/RQ2 ICC + per-seed/LOSO contrast stability)

Usage (CPU-only, read-only on runs/ and w6/; --out must not already exist unless --overwrite):
    python thesis_architecture/research_2026_12/analyze_seed_stability_and_rq2_figures.py all \
        --out Kontext/2026-12-19_autonome_forschung/section7a_seed_rq2_figures
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import pathlib
import sys
from collections import OrderedDict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import analyze_e1_stats as e1s  # noqa: E402
from research_2026_12.analyze_e2 import Curves, median_ci, read as read_csv  # noqa: E402
from research_2026_12.analyze_e27 import density  # noqa: E402
from research_2026_12.stats import (  # noqa: E402
    aggregate_units,
    paired_unit_differences,
    wilcoxon_units,
)

REPO = _HERE.parents[1]
BASE = REPO / 'Kontext' / '2026-12-19_autonome_forschung'
RUNS = BASE / 'runs'

# CLAUDE.md aesthetic tokens
TEXT_DARK = '#1A1A2E'
TEXT_MUTED = '#555555'
SPINE_GREY = '#CCCCCC'

METHOD_STYLE = {
    'dit630':   dict(label='dit630', color='#00A651', ls='-',  lw=2.3, marker='o'),
    'unet630':  dict(label='unet630', color='#1565C0', ls='-',  lw=2.0, marker='s'),
    'old500':   dict(label='old500', color='#6A1B9A', ls='-',  lw=1.9, marker='^'),
    'selfsup':  dict(label='selfsup', color='#00838F', ls='--', lw=1.7, marker='d'),
    'tsp_fill': dict(label='tsp_fill', color='#E65100', ls='-',  lw=2.2, marker='D'),
    'ray':      dict(label='ray (16)', color='#C62828', ls='--', lw=1.9, marker='v'),
    'lawn':     dict(label='lawnmower', color='#546E7A', ls=':',  lw=1.7, marker='x'),
    'rw':       dict(label='random walk', color='#8D6E63', ls=':', lw=1.5, marker='+'),
    'dit630_c1':  dict(label='dit630 CFG=1 (V2)', color='#00C853', ls='-',  lw=2.3, marker='o'),
    'unet630_c1': dict(label='unet630 CFG=1 (V2)', color='#1E88E5', ls='-',  lw=2.1, marker='s'),
    'old500_c1':  dict(label='old500 CFG=1 (V2)', color='#8E24AA', ls='-',  lw=2.1, marker='^'),
}


def _apply_clean_style(ax):
    ax.set_facecolor('white')
    ax.grid(True, alpha=0.2, color='#888888', linestyle='-', linewidth=0.7)
    for spine in ax.spines.values():
        spine.set_color(SPINE_GREY)
        spine.set_linewidth(0.9)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
    ax.xaxis.label.set_color(TEXT_DARK)
    ax.yaxis.label.set_color(TEXT_DARK)
    ax.title.set_color(TEXT_DARK)


def _write_csv(path: pathlib.Path, rows: list[dict], fieldnames: list[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f'No rows to write for {path}')
    cols = fieldnames or list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, '') for c in cols})


def unbalanced_anova_icc(values, units, m_nominal: int = 3) -> dict:
    """Exact unbalanced one-way random-effects ANOVA variance decomposition (Searle / Snedecor-Cochran).

    Parameters
    ----------
    values : sequence of float
        Individual observations (NaN values are dropped before calculation).
    units : sequence of hashable
        Density unit label for each observation (e.g., A and greek_upper_0 merged to 'A').
    m_nominal : int
        Nominal number of seeds/starts per density used to compute theoretical SE reduction
        when moving from m_nominal to infinite replicates per density.
    """
    groups: 'OrderedDict[object, list[float]]' = OrderedDict()
    for u, v in zip(units, values):
        fv = float(v)
        if not math.isfinite(fv):
            continue
        groups.setdefault(u, []).append(fv)
    # Only units with >= 1 observation; within-unit variance needs sum(n_i - 1) > 0
    k = len(groups)
    ns = np.array([len(g) for g in groups.values()], dtype=np.float64)
    n_tot = int(ns.sum())
    if k < 2 or n_tot <= k:
        return dict(
            n_units=k, n_obs=n_tot, n0=float('nan'),
            var_between=float('nan'), var_within=float('nan'),
            sd_between=float('nan'), sd_within=float('nan'),
            icc=float('nan'), shape_var_share_at_m=float('nan'),
            se_gain_m_to_inf_pct=float('nan'), m_nominal=int(m_nominal),
        )
    all_v = np.array([x for g in groups.values() for x in g], dtype=np.float64)
    grand_mean = float(all_v.mean())
    means = np.array([np.mean(g) for g in groups.values()], dtype=np.float64)
    ss_between = float(np.sum(ns * (means - grand_mean) ** 2))
    ss_within = float(sum(np.sum((np.asarray(g, dtype=np.float64) - m) ** 2)
                          for g, m in zip(groups.values(), means)))
    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (n_tot - k)
    n0 = float((n_tot - np.sum(ns ** 2) / n_tot) / (k - 1))
    var_within = float(max(0.0, ms_within))
    var_between = float(max(0.0, (ms_between - ms_within) / n0))
    tot = var_between + var_within
    if tot <= 1e-18:
        icc = float('nan')
        share_m = float('nan')
        se_gain = float('nan')
    else:
        icc = float(var_between / tot)
        unit_mean_var = var_between + var_within / float(m_nominal)
        share_m = float(var_between / unit_mean_var) if unit_mean_var > 0 else float('nan')
        se_gain = float(100.0 * (1.0 - math.sqrt(share_m))) if math.isfinite(share_m) else float('nan')
    return dict(
        n_units=int(k),
        n_obs=int(n_tot),
        n0=n0,
        var_between=var_between,
        var_within=var_within,
        sd_between=math.sqrt(var_between),
        sd_within=math.sqrt(var_within),
        icc=icc,
        shape_var_share_at_m=share_m,
        se_gain_m_to_inf_pct=se_gain,
        m_nominal=int(m_nominal),
    )


def _unit_label(shape: str, merge_val: bool) -> str:
    return density(shape) if merge_val else shape


def _paired_diffs_by_seed(a_map: dict, b_map: dict, seeds: tuple[int, ...],
                          merge_val: bool) -> tuple[list[str], np.ndarray]:
    """Compute per-density mean paired difference A - B restricted to `seeds`.

    Keys in a_map / b_map are (shape, seed). Only pairs with finite values on both sides contribute.
    """
    a_sub = {(_unit_label(sh, merge_val), sh, s): v
             for (sh, s), v in a_map.items() if s in seeds and math.isfinite(v)}
    b_sub = {(_unit_label(sh, merge_val), sh, s): v
             for (sh, s), v in b_map.items() if s in seeds and math.isfinite(v)}
    if set(a_sub) != set(b_sub):
        common = set(a_sub) & set(b_sub)
        a_sub = {k: a_sub[k] for k in common}
        b_sub = {k: b_sub[k] for k in common}
    units, diffs = paired_unit_differences(a_sub, b_sub, unit_of=lambda k: k[0], how='mean')
    return units, diffs


def _sign(x: float, tol: float = 1e-12) -> int:
    if not math.isfinite(x) or abs(x) <= tol:
        return 0
    return 1 if x > 0 else -1


def evaluate_contrast_stability(
    a_map: dict,
    b_map: dict,
    all_seeds: tuple[int, ...],
    merge_val: bool,
    is_log: bool = False,
    **meta,
) -> dict:
    """Full-seed, per-seed, LOSO stability and variance decomposition of paired A - B."""
    units_all, d_all = _paired_diffs_by_seed(a_map, b_map, all_seeds, merge_val)
    ci_all = median_ci(d_all)
    w_all = wilcoxon_units(d_all)
    med_all = ci_all['estimate']
    s_all = _sign(med_all)

    # Variance decomposition on raw paired (shape, seed) differences
    common_keys = sorted(set(a_map) & set(b_map))
    raw_diffs = []
    raw_units = []
    for k in common_keys:
        va, vb = a_map[k], b_map[k]
        if k[1] in all_seeds and math.isfinite(va) and math.isfinite(vb):
            raw_diffs.append(va - vb)
            raw_units.append(_unit_label(k[0], merge_val))
    anova = unbalanced_anova_icc(raw_diffs, raw_units, m_nominal=len(all_seeds))

    single_meds = []
    single_ps = []
    for s in all_seeds:
        _, ds = _paired_diffs_by_seed(a_map, b_map, (s,), merge_val)
        single_meds.append(float(np.median(ds)))
        single_ps.append(wilcoxon_units(ds)['p'])

    loso_meds = []
    loso_ps = []
    for drop in all_seeds:
        keep = tuple(s for s in all_seeds if s != drop)
        _, dl = _paired_diffs_by_seed(a_map, b_map, keep, merge_val)
        loso_meds.append(float(np.median(dl)))
        loso_ps.append(wilcoxon_units(dl)['p'])

    sign_single = sum(1 for m in single_meds if _sign(m) == s_all) if s_all != 0 else sum(
        1 for m in single_meds if _sign(m) == 0)
    sign_loso = sum(1 for m in loso_meds if _sign(m) == s_all) if s_all != 0 else sum(
        1 for m in loso_meds if _sign(m) == 0)
    sig_all = w_all['p'] < 0.05
    sig_single = sum(1 for p in single_ps if (p < 0.05) == sig_all)
    sig_loso = sum(1 for p in loso_ps if (p < 0.05) == sig_all)

    row = dict(
        meta,
        n_seeds=len(all_seeds),
        n_units=len(units_all),
        n_pairs=len(raw_diffs),
        med_all=med_all,
        ci_lo=ci_all['lo'],
        ci_hi=ci_all['hi'],
        p_all=w_all['p'],
        factor_all=math.exp(med_all) if is_log else float('nan'),
        factor_lo=math.exp(ci_all['lo']) if is_log else float('nan'),
        factor_hi=math.exp(ci_all['hi']) if is_log else float('nan'),
        med_s0=single_meds[0] if len(single_meds) > 0 else float('nan'),
        med_s1=single_meds[1] if len(single_meds) > 1 else float('nan'),
        med_s2=single_meds[2] if len(single_meds) > 2 else float('nan'),
        loso_drop0=loso_meds[0] if len(loso_meds) > 0 else float('nan'),
        loso_drop1=loso_meds[1] if len(loso_meds) > 1 else float('nan'),
        loso_drop2=loso_meds[2] if len(loso_meds) > 2 else float('nan'),
        max_abs_dev_single=float(max(abs(m - med_all) for m in single_meds)),
        max_abs_dev_loso=float(max(abs(m - med_all) for m in loso_meds)),
        sign_agree_single=int(sign_single),
        sign_agree_loso=int(sign_loso),
        sig_agree_single=int(sig_single),
        sig_agree_loso=int(sig_loso),
        icc=anova['icc'],
        sd_between=anova['sd_between'],
        sd_within=anova['sd_within'],
        shape_var_share_at_m=anova['shape_var_share_at_m'],
        se_gain_m_to_inf_pct=anova['se_gain_m_to_inf_pct'],
    )
    return row


def _load_rq1_missions(run_dir: pathlib.Path) -> list[dict]:
    return e1s.read_csv(run_dir / 'analysis' / 'missions.csv')


def run_seed_stability(out_dir: pathlib.Path) -> dict:
    """Compute RQ1 + RQ2 variance decomposition, per-seed/LOSO stability, rank agreement, and S5 subsets."""
    var_rows = []
    contrast_rows = []
    rank_rows = []

    # ---- RQ1: VAL (e1_1_main_val), CONF25 (e1_6_conf), S5 (e1_1_s5_ak) ----
    rq1_panels = [
        ('VAL', RUNS / 'e1_1_main_val', True, (0, 1, 2)),
        ('CONF25', RUNS / 'e1_6_conf', False, (0, 1, 2)),
    ]
    rq1_data = {}
    for panel, rdir, merge_val, seeds in rq1_panels:
        rows = _load_rq1_missions(rdir)
        by_km = {}
        for r in rows:
            k, m = r['kernel'], r['method']
            sh, sd = r['shape'], int(r['seed'])
            t90 = e1s.rmdt_value('90', 60.0)(r)
            h60 = float(r['H_60']) if r['H_60'] not in ('', 'nan', 'NaN') else float('nan')
            by_km.setdefault((k, m), {})[(sh, sd)] = dict(RMDT90=t90, H_60=h60)
        rq1_data[panel] = by_km

        # Single-method variance decomposition
        for (kernel, method), smap in sorted(by_km.items()):
            for metric in ('RMDT90', 'H_60'):
                vals = [d[metric] for d in smap.values()]
                units = [_unit_label(sh, merge_val) for (sh, _) in smap.keys()]
                an = unbalanced_anova_icc(vals, units, m_nominal=len(seeds))
                var_rows.append(dict(
                    domain='RQ1', panel=panel, kernel_or_solver=kernel,
                    method=method, metric=metric, **an,
                ))

        # Per-seed rank stability across all methods in this panel x kernel
        for kernel in ('rbf', 'ak'):
            methods = sorted({m for (k, m) in by_km if k == kernel})
            for metric in ('RMDT90', 'H_60'):
                seed_vecs = {}
                for s in seeds:
                    vec = []
                    for m in methods:
                        smap = by_km[(kernel, m)]
                        u_vals = [(sh, d[metric]) for (sh, sd), d in smap.items()
                                  if sd == s and math.isfinite(d[metric])]
                        _, agg = aggregate_units([v for _, v in u_vals],
                                                 [_unit_label(sh, merge_val) for sh, _ in u_vals], 'mean')
                        vec.append(float(np.mean(agg)) if metric == 'RMDT90' else float(np.median(agg)))
                    seed_vecs[s] = np.array(vec)
                full_vec = []
                for m in methods:
                    smap = by_km[(kernel, m)]
                    u_vals = [(sh, d[metric]) for (sh, _), d in smap.items() if math.isfinite(d[metric])]
                    _, agg = aggregate_units([v for _, v in u_vals],
                                             [_unit_label(sh, merge_val) for sh, _ in u_vals], 'mean')
                    full_vec.append(float(np.mean(agg)) if metric == 'RMDT90' else float(np.median(agg)))
                full_arr = np.array(full_vec)
                pair_rhos = [float(spearmanr(seed_vecs[i], seed_vecs[j]).statistic)
                             for i, j in itertools.combinations(seeds, 2)]
                vs_full = [float(spearmanr(seed_vecs[s], full_arr).statistic) for s in seeds]
                rank_rows.append(dict(
                    domain='RQ1', panel=panel, kernel_or_solver=kernel, metric=metric,
                    n_methods=len(methods),
                    rho_s0_s1=pair_rhos[0], rho_s0_s2=pair_rhos[1], rho_s1_s2=pair_rhos[2],
                    mean_pair_rho=float(np.mean(pair_rhos)),
                    min_vs_full_rho=float(np.min(vs_full)),
                    mean_vs_full_rho=float(np.mean(vs_full)),
                ))

        # RQ1 contrast stability (F1 + F1-raw + key E1.1e)
        rq1_contrasts = [
            ('F1', 'dit630+A25', 'lin+A100'),
            ('F1', 'old500+A25', 'lin+A100'),
            ('F1', 'lin+A100', 'lawn'),
            ('F1', 'dit630+A25', 'lawn'),
            ('F1', 'dit630+A25', 'igreedy'),
            ('F1-raw', 'dit630@0', 'dit630+A25'),
            ('F1-raw', 'old500@0', 'old500+A25'),
            ('E1.1e', 'dit630@0', 'lin+A100'),
            ('E1.1e', 'dit630@0', 'lawn'),
            ('E1.1e', 'dit630@0', 'igreedy'),
            ('E1.1e', 'old500@0', 'igreedy'),
        ]
        for kernel in ('rbf', 'ak'):
            for fam, a, b in rq1_contrasts:
                if (kernel, a) not in by_km or (kernel, b) not in by_km:
                    continue
                for metric in ('RMDT90', 'H_60'):
                    am = {k: v[metric] for k, v in by_km[(kernel, a)].items()}
                    bm = {k: v[metric] for k, v in by_km[(kernel, b)].items()}
                    contrast_rows.append(evaluate_contrast_stability(
                        am, bm, seeds, merge_val, is_log=False,
                        domain='RQ1', panel=panel, family=fam, kernel_or_solver=kernel,
                        contrast=f'{a} - {b}', metric=metric,
                    ))

    # ---- E1.1-S5 (5 seeds, AK, dit630+A25 vs lawn): C(5, 3) = 10 empirical 3-seed subsets ----
    s5_rows = _load_rq1_missions(RUNS / 'e1_1_s5_ak')
    s5_map = {'dit630+A25': dict(rq1_data['VAL'][('ak', 'dit630+A25')]),
              'lawn': dict(rq1_data['VAL'][('ak', 'lawn')])}
    for r in s5_rows:
        m = r['method']
        if m in s5_map:
            t90 = e1s.rmdt_value('90', 60.0)(r)
            h60 = float(r['H_60']) if r['H_60'] not in ('', 'nan', 'NaN') else float('nan')
            s5_map[m][(r['shape'], int(r['seed']))] = dict(RMDT90=t90, H_60=h60)

    for m in ('dit630+A25', 'lawn'):
        vals = [d['RMDT90'] for d in s5_map[m].values()]
        units = [_unit_label(sh, True) for (sh, _) in s5_map[m].keys()]
        an5 = unbalanced_anova_icc(vals, units, m_nominal=5)
        var_rows.append(dict(
            domain='RQ1_S5', panel='VAL_5seeds', kernel_or_solver='ak',
            method=m, metric='RMDT90', **an5,
        ))

    am5 = {k: v['RMDT90'] for k, v in s5_map['dit630+A25'].items()}
    bm5 = {k: v['RMDT90'] for k, v in s5_map['lawn'].items()}
    _, d5 = _paired_diffs_by_seed(am5, bm5, (0, 1, 2, 3, 4), merge_val=True)
    ci5 = median_ci(d5)
    w5 = wilcoxon_units(d5)
    s5_raw_d = [am5[k] - bm5[k] for k in sorted(am5)]
    s5_raw_u = [_unit_label(k[0], True) for k in sorted(am5)]
    s5_an = unbalanced_anova_icc(s5_raw_d, s5_raw_u, m_nominal=5)

    s5_subset_rows = []
    for sub in itertools.combinations((0, 1, 2, 3, 4), 3):
        _, ds = _paired_diffs_by_seed(am5, bm5, sub, merge_val=True)
        cis = median_ci(ds)
        ws = wilcoxon_units(ds)
        s5_subset_rows.append(dict(
            subset=','.join(map(str, sub)),
            k_seeds=3,
            median_diff=cis['estimate'],
            ci_lo=cis['lo'],
            ci_hi=cis['hi'],
            p_two_sided=ws['p'],
            sig_005=bool(ws['p'] < 0.05),
            diff_from_5seed=cis['estimate'] - ci5['estimate'],
        ))
    s5_subset_rows.append(dict(
        subset='0,1,2,3,4',
        k_seeds=5,
        median_diff=ci5['estimate'],
        ci_lo=ci5['lo'],
        ci_hi=ci5['hi'],
        p_two_sided=w5['p'],
        sig_005=bool(w5['p'] < 0.05),
        diff_from_5seed=0.0,
    ))
    var_rows.append(dict(
        domain='RQ1_S5_contrast', panel='VAL_5seeds', kernel_or_solver='ak',
        method='dit630+A25 - lawn', metric='RMDT90', **s5_an,
    ))

    # ---- RQ2: VAL (e2_1_curves_val) & CONF25 (e2_5_curves_conf) ----
    rq2_panels = [
        ('VAL', RUNS / 'e2_1_curves_val', True, (0, 1, 2)),
        ('CONF25', RUNS / 'e2_5_curves_conf', False, (0, 1, 2)),
    ]
    for panel, rdir, merge_val, seeds in rq2_panels:
        curves = Curves(read_csv(rdir / 'curves.csv'))
        regimes = [
            ('S1_N1', 1, 'adam', 0),
            ('S1_N16', 16, 'adam', 0),
            ('A25_N16', 16, 'adam', 25),
            ('A100_N16', 16, 'adam', 100),
            ('A1000_N16', 16, 'adam', 1000),
        ]
        # Single-method variance decomposition
        for reg_name, pool, solver, it in regimes:
            for method in sorted(curves.methods):
                st = curves.state(method, pool, solver, it)
                for col, mname in (('log_ratio_E_arclen', 'log_E_arclen_over_R'),
                                   ('log_ratio_E_param', 'log_E_param_over_R'),
                                   ('jerk_constant', 'log_jerk_constant')):
                    vals = [math.log(float(r[col])) if col == 'jerk_constant' else float(r[col])
                            for r in st.values()]
                    units = [_unit_label(r['shape'], merge_val) for r in st.values()]
                    an = unbalanced_anova_icc(vals, units, m_nominal=len(seeds))
                    var_rows.append(dict(
                        domain='RQ2', panel=panel, kernel_or_solver=reg_name,
                        method=method, metric=mname, **an,
                    ))

        # Per-seed rank stability across RQ2 methods
        methods_sorted = sorted(curves.methods)
        for reg_name, pool, solver, it in regimes:
            for col, mname in (('log_ratio_E_arclen', 'log_E_arclen_over_R'),
                               ('log_ratio_E_param', 'log_E_param_over_R')):
                seed_vecs = {}
                for s in seeds:
                    vec = []
                    for m in methods_sorted:
                        st = curves.state(m, pool, solver, it)
                        u_vals = [(r['shape'], float(r[col])) for r in st.values() if int(r['seed']) == s]
                        _, agg = aggregate_units([v for _, v in u_vals],
                                                 [_unit_label(sh, merge_val) for sh, _ in u_vals], 'mean')
                        vec.append(float(np.median(agg)))
                    seed_vecs[s] = np.array(vec)
                full_vec = []
                for m in methods_sorted:
                    st = curves.state(m, pool, solver, it)
                    u_vals = [(r['shape'], float(r[col])) for r in st.values()]
                    _, agg = aggregate_units([v for _, v in u_vals],
                                             [_unit_label(sh, merge_val) for sh, _ in u_vals], 'mean')
                    full_vec.append(float(np.median(agg)))
                full_arr = np.array(full_vec)
                pair_rhos = [float(spearmanr(seed_vecs[i], seed_vecs[j]).statistic)
                             for i, j in itertools.combinations(seeds, 2)]
                vs_full = [float(spearmanr(seed_vecs[s], full_arr).statistic) for s in seeds]
                rank_rows.append(dict(
                    domain='RQ2', panel=panel, kernel_or_solver=reg_name, metric=mname,
                    n_methods=len(methods_sorted),
                    rho_s0_s1=pair_rhos[0], rho_s0_s2=pair_rhos[1], rho_s1_s2=pair_rhos[2],
                    mean_pair_rho=float(np.mean(pair_rhos)),
                    min_vs_full_rho=float(np.min(vs_full)),
                    mean_vs_full_rho=float(np.mean(vs_full)),
                ))

        # RQ2 contrast stability: F2a, key Adam contrasts, F2c smoothness
        def _col_map(method, pool, solver, it, col, take_log=False):
            st = curves.state(method, pool, solver, it)
            return {(r['shape'], int(r['seed'])): (math.log(float(r[col])) if take_log else float(r[col]))
                    for r in st.values()}

        for net in ('dit630', 'unet630', 'old500'):
            contrast_rows.append(evaluate_contrast_stability(
                _col_map(net, 1, 'adam', 0, 'log_ratio_E_arclen'),
                _col_map('tsp_fill', 1, 'adam', 0, 'log_ratio_E_arclen'),
                seeds, merge_val, is_log=True,
                domain='RQ2', panel=panel, family='F2a', kernel_or_solver='S1_N1',
                contrast=f'{net} / tsp_fill', metric='log_E_arclen',
            ))
        for it in (25, 100, 1000):
            for base in ('tsp_fill', 'ray'):
                for col, mname in (('log_ratio_E_arclen', 'log_E_arclen'),
                                   ('log_ratio_E_param', 'log_E_param')):
                    contrast_rows.append(evaluate_contrast_stability(
                        _col_map('dit630', 16, 'adam', it, col),
                        _col_map(base, 16, 'adam', it, col),
                        seeds, merge_val, is_log=True,
                        domain='RQ2', panel=panel, family='RQ2_Adam', kernel_or_solver=f'A{it}_N16',
                        contrast=f'dit630 / {base}', metric=mname,
                    ))
        for solver, end_it in (('adam', 1000), ('tsvec', 1000), ('sun', 600)):
            contrast_rows.append(evaluate_contrast_stability(
                _col_map('dit630', 1, solver, end_it, 'jerk_constant', take_log=True),
                _col_map('dit630', 1, solver, 0, 'jerk_constant', take_log=True),
                seeds, merge_val, is_log=True,
                domain='RQ2', panel=panel, family='F2c', kernel_or_solver=f'{solver}_{end_it}_N1',
                contrast='dit630 after / S1', metric='log_jerk_constant',
            ))

    _write_csv(out_dir / 'variance_decomposition.csv', var_rows)
    _write_csv(out_dir / 'seed_contrast_stability.csv', contrast_rows)
    _write_csv(out_dir / 'seed_rank_stability.csv', rank_rows)
    _write_csv(out_dir / 's5_three_seed_subsets.csv', s5_subset_rows)
    return dict(var_rows=var_rows, contrast_rows=contrast_rows,
                rank_rows=rank_rows, s5_subset_rows=s5_subset_rows)


def run_rq2_and_w6_curves(out_dir: pathlib.Path) -> dict:
    """Build RQ2 anytime/Pareto curves and E2.2T / E6.2T measured wall-clock curves."""
    anytime_rows = []
    panel_specs = [
        ('VAL', True, RUNS / 'e2_1_curves_val', RUNS / 'e2_1t_tsvec_b100_val', RUNS / 'e2_1t_tsvec_free_val'),
        ('CONF25', False, RUNS / 'e2_5_curves_conf', RUNS / 'e2_5t_tsvec_b100_conf', RUNS / 'e2_5t_tsvec_free_conf'),
    ]
    for panel, merge_val, main_dir, b100_dir, free_dir in panel_specs:
        c_main = Curves(read_csv(main_dir / 'curves.csv'))
        c_b100 = Curves(read_csv(b100_dir / 'curves.csv'))
        c_free = Curves(read_csv(free_dir / 'curves.csv'))
        sources = [
            ('adam', c_main, (1, 16), (0, 5, 10, 25, 50, 100, 200, 500, 1000), 'adam'),
            ('sun', c_main, (1, 16), (0, 5, 10, 25, 50, 100, 200, 500, 600), 'sun'),
            ('tsvec_b100_coupled', c_b100, (16,), (0, 5, 10, 25, 50, 100, 200, 500, 1000), 'tsvec'),
            ('tsvec_b1_uncoupled', c_free, (16,), (0, 5, 10, 25, 50, 100, 200, 500, 1000), 'tsvec'),
        ]
        for solver_label, curves, pools, iters, raw_solver in sources:
            for pool in pools:
                for method in sorted(curves.methods):
                    for it in iters:
                        st = curves.state(method, pool, raw_solver, it)
                        units_list = [_unit_label(r['shape'], merge_val) for r in st.values()]
                        # Aggregate per density using mean of log-ratios (exact analyze_e2 convention)
                        _, log_arc = aggregate_units([float(r['log_ratio_E_arclen']) for r in st.values()],
                                                     units_list, 'mean')
                        _, log_par = aggregate_units([float(r['log_ratio_E_param']) for r in st.values()],
                                                     units_list, 'mean')
                        _, log_jc = aggregate_units([math.log(float(r['jerk_constant'])) for r in st.values()],
                                                    units_list, 'mean')
                        _, log_jp = aggregate_units([math.log(float(r['jerk_param'])) for r in st.values()],
                                                    units_list, 'mean')
                        _, curv = aggregate_units([float(r['curvature_p95']) for r in st.values()],
                                                  units_list, 'mean')
                        _, length = aggregate_units([float(r['length']) for r in st.values()],
                                                    units_list, 'mean')
                        ci_arc = median_ci(log_arc)
                        ci_par = median_ci(log_par)
                        ci_jc = median_ci(log_jc)
                        ci_jp = median_ci(log_jp)
                        ci_curv = median_ci(curv)
                        ci_len = median_ci(length)
                        anytime_rows.append(dict(
                            panel=panel, solver=solver_label, pool=pool, method=method, iterations=it,
                            n_units=len(log_arc),
                            E_arclen_ratio=math.exp(ci_arc['estimate']),
                            E_arclen_lo=math.exp(ci_arc['lo']),
                            E_arclen_hi=math.exp(ci_arc['hi']),
                            E_param_ratio=math.exp(ci_par['estimate']),
                            E_param_lo=math.exp(ci_par['lo']),
                            E_param_hi=math.exp(ci_par['hi']),
                            jerk_constant=math.exp(ci_jc['estimate']),
                            jerk_constant_lo=math.exp(ci_jc['lo']),
                            jerk_constant_hi=math.exp(ci_jc['hi']),
                            jerk_param=math.exp(ci_jp['estimate']),
                            curvature_p95=ci_curv['estimate'],
                            length=ci_len['estimate'],
                        ))

    # ---- E2.2T measured wall-clock curves (10 VAL shapes, pool 16, Adam) ----
    e22t_rows = read_csv(RUNS / 'e2_2t_time_val' / 'timing.csv')
    e22t_grouped = {}
    for r in e22t_rows:
        if r['solver'] != 'adam' or int(r['pool']) != 16:
            continue
        key = (r['method'], int(r['iterations']), r['shape'])
        e22t_grouped.setdefault(key, []).append(r)

    time_rows = []
    for method in sorted({k[0] for k in e22t_grouped}):
        for it in (0, 25, 100, 500):
            shapes = sorted({k[2] for k in e22t_grouped if k[0] == method and k[1] == it})
            if not shapes:
                continue
            secs, log_arc, log_par = [], [], []
            for sh in shapes:
                reps = e22t_grouped[(method, it, sh)]
                secs.append(float(np.median([float(x['measured_seconds']) for x in reps])))
                log_arc.append(float(reps[0]['log_ratio_E_arclen']))
                log_par.append(float(reps[0]['log_ratio_E_param']))
            ci_s = median_ci(secs)
            ci_a = median_ci(log_arc)
            ci_p = median_ci(log_par)
            time_rows.append(dict(
                source='e2_2t_time_val', n_shapes=len(shapes), method=method, pool=16,
                solver='adam', iterations=it,
                seconds=ci_s['estimate'], seconds_lo=ci_s['lo'], seconds_hi=ci_s['hi'],
                E_arclen_ratio=math.exp(ci_a['estimate']),
                E_arclen_lo=math.exp(ci_a['lo']), E_arclen_hi=math.exp(ci_a['hi']),
                E_param_ratio=math.exp(ci_p['estimate']),
                E_param_lo=math.exp(ci_p['lo']), E_param_hi=math.exp(ci_p['hi']),
            ))

    # ---- E6.2T measured wall-clock curves (W6 V2, 10 VAL shapes, pool 16, Adam) ----
    ref_rows = read_csv(RUNS / 'e2_0_ref3000_val' / 'best_known.csv')
    ref_map = {}
    for r in ref_rows:
        ref_map[(r['shape'], int(r['seed']), r['objective'])] = float(r['R_frozen'])

    e62t_rows = read_csv(RUNS / 'e6_2_time_val' / 'timing.csv')
    e62t_grouped = {}
    for r in e62t_rows:
        if r['solver'] != 'adam' or int(r['pool']) != 16:
            continue
        key = (r['method'], int(r['iterations']), r['shape'], int(r['seed']))
        e62t_grouped.setdefault(key, []).append(r)

    w6_time_rows = []
    for method in sorted({k[0] for k in e62t_grouped}):
        for it in (0, 25, 100, 500):
            keys = sorted([k for k in e62t_grouped if k[0] == method and k[1] == it])
            if not keys:
                continue
            secs, log_arc, log_par = [], [], []
            for k in keys:
                reps = e62t_grouped[k]
                sh, sd = k[2], k[3]
                secs.append(float(np.median([float(x['measured_seconds']) for x in reps])))
                r_arc = ref_map[(sh, sd, 'E_arclen')]
                r_par = ref_map[(sh, sd, 'E_param')]
                log_arc.append(math.log(float(reps[0]['E_arclen']) / r_arc))
                log_par.append(math.log(float(reps[0]['E_param']) / r_par))
            ci_s = median_ci(secs)
            ci_a = median_ci(log_arc)
            ci_p = median_ci(log_par)
            w6_time_rows.append(dict(
                source='e6_2_time_val', n_shapes=len(keys), method=method, pool=16,
                solver='adam', iterations=it,
                seconds=ci_s['estimate'], seconds_lo=ci_s['lo'], seconds_hi=ci_s['hi'],
                E_arclen_ratio=math.exp(ci_a['estimate']),
                E_arclen_lo=math.exp(ci_a['lo']), E_arclen_hi=math.exp(ci_a['hi']),
                E_param_ratio=math.exp(ci_p['estimate']),
                E_param_lo=math.exp(ci_p['lo']), E_param_hi=math.exp(ci_p['hi']),
            ))

    _write_csv(out_dir / 'rq2_anytime_curves.csv', anytime_rows)
    _write_csv(out_dir / 'rq2_time_curves.csv', time_rows)
    _write_csv(out_dir / 'w6_v2_time_curves.csv', w6_time_rows)
    return dict(anytime_rows=anytime_rows, time_rows=time_rows, w6_time_rows=w6_time_rows)


def plot_rq2_anytime_and_time(curves_data: dict, out_path: pathlib.Path):
    """2x2 figure: VAL & CONF25 Adam anytime curves, E_param metric conflict, and E2.2T wall-clock time."""
    anytime = curves_data['anytime_rows']
    time_rows = curves_data['time_rows']
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), facecolor='white')

    def _subset(panel, solver, pool, method):
        pts = [r for r in anytime if r['panel'] == panel and r['solver'] == solver
               and r['pool'] == pool and r['method'] == method]
        pts.sort(key=lambda r: r['iterations'])
        return pts

    # (a) VAL and (b) CONF25 E_arclen/R* vs Adam iterations (symlog x-axis via pseudo-log x = log10(it + 1))
    xtick_vals = [0, 5, 10, 25, 50, 100, 200, 500, 1000]
    xtick_pos = [math.log10(x + 1) for x in xtick_vals]
    xtick_lbl = ['S1\n(0)', '5', '10', '25', '50', '100', '200', '500', '1000']

    for idx, (panel, methods, title) in enumerate([
        ('VAL', ('dit630', 'unet630', 'old500', 'selfsup', 'tsp_fill', 'ray', 'lawn'),
         '(a) VAL (24 densities): Adam-SVGD N=16 (E_arclen / R*)'),
        ('CONF25', ('dit630', 'unet630', 'old500', 'selfsup', 'tsp_fill', 'ray'),
         '(b) CONF25 (25 densities): Adam-SVGD N=16 (E_arclen / R*)'),
    ]):
        ax = axes[0, idx]
        _apply_clean_style(ax)
        for m in methods:
            pts = _subset(panel, 'adam', 16, m)
            if not pts:
                continue
            xs = [math.log10(r['iterations'] + 1) for r in pts]
            ys = [r['E_arclen_ratio'] for r in pts]
            lo = [r['E_arclen_lo'] for r in pts]
            hi = [r['E_arclen_hi'] for r in pts]
            st = METHOD_STYLE[m]
            ax.plot(xs, ys, label=st['label'], color=st['color'], ls=st['ls'],
                    lw=st['lw'], marker=st['marker'], markersize=4.5)
            if m in ('dit630', 'tsp_fill', 'ray'):
                ax.fill_between(xs, lo, hi, color=st['color'], alpha=0.11, linewidth=0)
        ax.axhline(1.5, color='#333333', ls=':', lw=1.1, alpha=0.75)
        ax.text(xtick_pos[-1], 1.54, '1.5x R* threshold', ha='right', va='bottom',
                fontsize=7.8, color=TEXT_MUTED)
        ax.set_yscale('log')
        ax.set_ylim(1.0, 400.0)
        ax.set_xticks(xtick_pos)
        ax.set_xticklabels(xtick_lbl)
        ax.set_xlabel('Adam-SVGD iterations (log10(K + 1) scale)')
        ax.set_ylabel('Median E_arclen / R* (95% CI shaded for key arms)')
        ax.set_title(title, fontsize=10.5, fontweight='bold')
        ax.legend(loc='upper right', fontsize=8.0, frameon=True, facecolor='white',
                  edgecolor=SPINE_GREY, ncol=2)

    # (c) CONF25 metric conflict: E_param/R* rises while Adam optimizes E_arclen
    ax = axes[1, 0]
    _apply_clean_style(ax)
    for m in ('dit630', 'unet630', 'old500', 'selfsup', 'tsp_fill', 'ray'):
        pts = _subset('CONF25', 'adam', 16, m)
        xs = [math.log10(r['iterations'] + 1) for r in pts]
        ys = [r['E_param_ratio'] for r in pts]
        lo = [r['E_param_lo'] for r in pts]
        hi = [r['E_param_hi'] for r in pts]
        st = METHOD_STYLE[m]
        ax.plot(xs, ys, label=st['label'], color=st['color'], ls=st['ls'],
                lw=st['lw'], marker=st['marker'], markersize=4.5)
        if m in ('dit630', 'tsp_fill'):
            ax.fill_between(xs, lo, hi, color=st['color'], alpha=0.11, linewidth=0)
    ax.set_yscale('log')
    ax.set_ylim(8.0, 600.0)
    ax.set_xticks(xtick_pos)
    ax.set_xticklabels(xtick_lbl)
    ax.set_xlabel('Adam-SVGD iterations (optimizing E_arclen)')
    ax.set_ylabel('Median E_param / R* (log scale)')
    ax.set_title('(c) CONF25 Metric Conflict: E_param Rises Under E_arclen Adam', fontsize=10.5, fontweight='bold')
    dit_c = _subset('CONF25', 'adam', 16, 'dit630')
    dit_k25 = next(r['E_param_ratio'] for r in dit_c if r['iterations'] == 25)
    dit_k1000 = next(r['E_param_ratio'] for r in dit_c if r['iterations'] == 1000)
    ax.annotate(f'dit630: {dit_k25:.0f}x (K=25) -> {dit_k1000:.0f}x (K=1000)',
                xy=(math.log10(1001), dit_k1000), xytext=(math.log10(18), 11.2),
                arrowprops=dict(arrowstyle='->', color='#00A651', lw=1.2),
                fontsize=8.2, color='#007A3D', fontweight='bold')
    ax.legend(loc='upper right', fontsize=8.0, frameon=True, facecolor='white',
              edgecolor=SPINE_GREY, ncol=2)

    # (d) E2.2T measured wall-clock time vs E_arclen/R* (matched 10 VAL shapes, N=16)
    ax = axes[1, 1]
    _apply_clean_style(ax)
    lbl_offsets = {
        ('dit630', 0): (10, 10), ('dit630', 100): (8, -14), ('dit630', 500): (-26, -13),
        ('tsp_fill', 0): (-24, 6), ('tsp_fill', 100): (-28, -12), ('tsp_fill', 500): (8, 5),
        ('ray', 0): (10, 2), ('ray', 100): (10, 4), ('ray', 500): (8, 5),
    }
    for m in ('dit630', 'unet630', 'old500', 'selfsup', 'tsp_fill', 'ray'):
        pts = sorted([r for r in time_rows if r['method'] == m], key=lambda r: r['iterations'])
        if not pts:
            continue
        xs = [r['seconds'] for r in pts]
        ys = [r['E_arclen_ratio'] for r in pts]
        st = METHOD_STYLE[m]
        ax.plot(xs, ys, label=st['label'], color=st['color'], ls=st['ls'],
                lw=st['lw'], marker=st['marker'], markersize=5.2)
        for r in pts:
            key = (m, r['iterations'])
            if key in lbl_offsets:
                ox, oy = lbl_offsets[key]
                ax.annotate(f"K={r['iterations']}", xy=(r['seconds'], r['E_arclen_ratio']),
                            xytext=(ox, oy), textcoords='offset points',
                            fontsize=7.3, color=st['color'], fontweight='bold')
    ax.set_yscale('log')
    ax.set_xlim(-0.04, 2.35)
    ax.set_ylim(1.3, 450.0)
    ax.set_xlabel('Measured end-to-end wall time (s, 10 VAL shapes, N=16)')
    ax.set_ylabel('Median E_arclen / R* (log scale)')
    ax.set_title('(d) E2.2T End-to-End Wall-Clock Trade-Off (Budgets 0/25/100/500)',
                 fontsize=10.5, fontweight='bold')
    ax.legend(loc='upper right', fontsize=8.0, frameon=True, facecolor='white',
              edgecolor=SPINE_GREY, ncol=2)

    fig.suptitle('RQ2 Anytime Convergence, Metric Divergence, and Wall-Clock Trade-Off',
                 fontsize=12.5, fontweight='bold', color=TEXT_DARK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out_path, dpi=180, facecolor='white')
    plt.close(fig)


def plot_rq2_smoothness_pareto(curves_data: dict, out_path: pathlib.Path):
    """1x2 figure (VAL & CONF25): Smoothness (jerk_constant) vs Ergodicity (E_arclen/R*) across budgets."""
    anytime = curves_data['anytime_rows']
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), facecolor='white')

    series = [
        ('adam', 'dit630', 'dit630 + Adam', '#00A651', '-', 'o'),
        ('sun', 'dit630', 'dit630 + Sun', '#00838F', '--', 's'),
        ('tsvec_b100_coupled', 'dit630', 'dit630 + TSVEC (b=100, coupled)', '#6A1B9A', '-.', '^'),
        ('tsvec_b1_uncoupled', 'dit630', 'dit630 + TSVEC (b=1, uncoupled)', '#AB47BC', ':', 'v'),
        ('adam', 'tsp_fill', 'tsp_fill + Adam', '#E65100', '-', 'D'),
        ('adam', 'ray', 'ray (16) + Adam', '#C62828', '--', 'P'),
        ('adam', 'old500', 'old500 + Adam', '#1565C0', '-', 'X'),
    ]
    for idx, (panel, title) in enumerate([
        ('VAL', '(a) VAL (24 densities, N=16): Ergodicity vs. Constant-Speed Jerk'),
        ('CONF25', '(b) CONF25 (25 densities, N=16): Ergodicity vs. Constant-Speed Jerk'),
    ]):
        ax = axes[idx]
        _apply_clean_style(ax)
        for solver, method, label, color, ls, marker in series:
            pts = sorted([r for r in anytime if r['panel'] == panel and r['solver'] == solver
                          and r['pool'] == 16 and r['method'] == method],
                         key=lambda r: r['iterations'])
            if not pts:
                continue
            xs = [r['E_arclen_ratio'] for r in pts]
            ys = [r['jerk_constant'] / 1e4 for r in pts]
            ax.plot(xs, ys, label=label, color=color, ls=ls, lw=2.0, marker=marker, markersize=4.8)
            if solver == 'adam' and method in ('dit630', 'tsp_fill'):
                for r in pts:
                    if r['iterations'] in (0, 25, 100, 1000):
                        lbl = f"K={r['iterations']}"
                        if method == 'dit630':
                            off = (8, -11) if r['iterations'] == 0 else ((8, 3) if r['iterations'] == 1000 else (7, -3))
                        else:
                            off = (-24, -10) if r['iterations'] == 0 else ((-22, 6) if r['iterations'] == 1000 else (-22, -10))
                        ax.annotate(lbl, xy=(r['E_arclen_ratio'], r['jerk_constant'] / 1e4),
                                    xytext=off, textcoords='offset points',
                                    fontsize=7.6, color=color, fontweight='bold')
        ax.set_xscale('log')
        ax.set_xlim(420.0 if panel == 'VAL' else 240.0, 0.95)  # Better ergodicity -> right with margin
        ax.set_xlabel('Median E_arclen / R* (log scale, better -> right)')
        ax.set_ylabel('Median constant-speed jerk RMS (x 10^4, lower is smoother)')
        ax.set_title(title, fontsize=10.5, fontweight='bold')
        ax.legend(loc='upper left', fontsize=7.8, frameon=True, facecolor='white', edgecolor=SPINE_GREY)

    fig.suptitle('RQ2.4 Smoothness-vs-Ergodicity Pareto Trajectories Across Refinement Budgets (0 -> 1000)',
                 fontsize=12.0, fontweight='bold', color=TEXT_DARK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=180, facecolor='white')
    plt.close(fig)


def plot_w6_v1_v2_summary(curves_data: dict, out_path: pathlib.Path):
    """1x2 figure: (a) E6.2T matched 10-shape wall-clock speedup (CFG 1 vs CFG 2), (b) CONF25 V1 & V2b factors."""
    w6_time = curves_data['w6_time_rows']
    v2_conf = read_csv(BASE / 'w6' / 'v2_conf' / 'v2_primary.csv')
    v1_conf = read_csv(BASE / 'w6' / 'v1_conf' / 'v1_primary.csv')
    v1_c1 = read_csv(BASE / 'w6' / 'v1_conf_c1' / 'v1_primary.csv')

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), facecolor='white')

    # (a) E6.2T matched 10-shape wall-clock time vs E_arclen/R*
    ax = axes[0]
    _apply_clean_style(ax)
    pairs = [
        ('dit630', '#00A651', '--', 'o', 'dit630 CFG=2 (orig)'),
        ('dit630_c1', '#00C853', '-', 'o', 'dit630 CFG=1 cached (V2)'),
        ('unet630', '#1565C0', '--', 's', 'unet630 CFG=2 (orig)'),
        ('unet630_c1', '#42A5F5', '-', 's', 'unet630 CFG=1 cached (V2)'),
        ('old500', '#6A1B9A', '--', '^', 'old500 CFG=2 (orig)'),
        ('old500_c1', '#AB47BC', '-', '^', 'old500 CFG=1 cached (V2)'),
    ]
    for method, color, ls, marker, label in pairs:
        pts = sorted([r for r in w6_time if r['method'] == method], key=lambda r: r['iterations'])
        xs = [r['seconds'] for r in pts]
        ys = [r['E_arclen_ratio'] for r in pts]
        ax.plot(xs, ys, label=label, color=color, ls=ls, lw=2.1, marker=marker, markersize=5.2)
    ax.set_yscale('log')
    ax.set_xlabel('Measured end-to-end wall time (s, E6.2T 10 VAL shapes, N=16)')
    ax.set_ylabel('Median E_arclen / R* (log scale)')
    ax.set_title('(a) W6 V2 Speedup: CFG=1 + Cached Cond. vs. CFG=2', fontsize=10.3, fontweight='bold')
    ax.legend(loc='upper right', fontsize=8.0, frameon=True, facecolor='white', edgecolor=SPINE_GREY)

    # (b) Forest plot of CONF25 paired E_arclen factors for V1a, V1b, V1b_c1, V2a, V2b
    ax = axes[1]
    _apply_clean_style(ax)
    items = []
    for r in v2_conf:
        if r['family'] == 'V2b':
            items.append((f"V2b {r['a']} (K={r['it_a']} vs {r['it_b']})",
                          float(r['factor']), float(r['factor_lo']), float(r['factor_hi']), '#00A651'))
    for r in v2_conf:
        if r['family'] == 'V2a':
            items.append((f"V2a {r['a']} (K=25 eq.)",
                          float(r['factor']), float(r['factor_lo']), float(r['factor_hi']), '#1565C0'))
    for r in v1_conf:
        if r['family'] == 'V1a':
            items.append((f"V1a {r['a'].split()[0]} raw (N=16/N=1)",
                          float(r['factor']), float(r['factor_lo']), float(r['factor_hi']), '#E65100'))
    for r in v1_conf:
        if r['family'] == 'V1b':
            items.append((f"V1b {r['a'].split()[0]} eq.-time (orig)",
                          float(r['factor']), float(r['factor_lo']), float(r['factor_hi']), '#C62828'))
    for r in v1_c1:
        if r['family'] == 'V1b':
            items.append((f"V1b {r['a'].split()[0]} eq.-time (fast)",
                          float(r['factor']), float(r['factor_lo']), float(r['factor_hi']), '#8E24AA'))

    y_pos = np.arange(len(items))[::-1]
    for y, (lbl, est, lo, hi, col) in zip(y_pos, items):
        ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt='o', color=col,
                    ecolor=col, elinewidth=2.0, capsize=3.5, markersize=5.5)
    ax.axvline(1.0, color='#333333', ls='--', lw=1.2)
    ax.axvspan(0.95, 1.05, color='#1565C0', alpha=0.09, label='±5% TOST band')
    ax.set_xscale('log')
    ax.set_xticks([0.2, 0.5, 1.0, 2.0, 5.0])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.1fx'))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in items], fontsize=8.2)
    ax.set_xlabel('Paired E_arclen ratio on CONF25 (< 1 favors variant, 95% CI)')
    ax.set_title('(b) CONF25 Verdicts: V2b Accepted (3/3), V1b Rejected', fontsize=10.3, fontweight='bold')
    ax.legend(loc='lower right', fontsize=8.0, frameon=True, facecolor='white', edgecolor=SPINE_GREY)

    fig.suptitle('W6 Inference-Time Variants: Best-of-N (V1) vs. CFG=1 Cached Fast Sampler (V2)',
                 fontsize=12.0, fontweight='bold', color=TEXT_DARK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=180, facecolor='white')
    plt.close(fig)


def plot_seed_stability_variance(seed_data: dict, out_path: pathlib.Path):
    """2x2 figure: RQ1/RQ2 ICC variance decomposition and per-seed / LOSO contrast stability."""
    var_rows = seed_data['var_rows']
    c_rows = seed_data['contrast_rows']
    s5_rows = seed_data['s5_subset_rows']

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.6), facecolor='white')

    # (a) RQ1 ICC (density share of variance) across key methods on VAL & CONF25 (RMDT90)
    ax = axes[0, 0]
    _apply_clean_style(ax)
    rq1_m = ['igreedy', 'dit630@0', 'old500@0', 'dit630+A25', 'lin+A100', 'lawn']
    x = np.arange(len(rq1_m))
    w = 0.20
    combos = [
        ('VAL', 'ak', 'VAL AK', '#00A651', -1.5 * w),
        ('CONF25', 'ak', 'CONF25 AK', '#66BB6A', -0.5 * w),
        ('VAL', 'rbf', 'VAL RBF', '#1565C0', 0.5 * w),
        ('CONF25', 'rbf', 'CONF25 RBF', '#64B5F6', 1.5 * w),
    ]
    vmap = {(r['panel'], r['kernel_or_solver'], r['method'], r['metric']): r for r in var_rows
            if r['domain'] == 'RQ1'}
    for panel, kern, lbl, col, off in combos:
        vals = [vmap[(panel, kern, m, 'RMDT90')]['icc'] if (panel, kern, m, 'RMDT90') in vmap else np.nan
                for m in rq1_m]
        vals = [0.0 if (not math.isfinite(v)) else v for v in vals]
        ax.bar(x + off, vals, width=w, label=lbl, color=col, edgecolor='white', linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(rq1_m, fontsize=8.3)
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel('ICC = Var(density) / Total Var')
    ax.set_title('(a) RQ1 Variance Decomposition (RMDT90): Shape vs. Seed', fontsize=10.3, fontweight='bold')
    ax.legend(loc='upper right', fontsize=7.8, ncol=2, frameon=True, facecolor='white', edgecolor=SPINE_GREY)

    # (b) RQ2 ICC across regimes (log E_arclen/R*) for dit630, old500, tsp_fill, ray
    ax = axes[0, 1]
    _apply_clean_style(ax)
    regs = ['S1_N1', 'S1_N16', 'A25_N16', 'A100_N16', 'A1000_N16']
    x = np.arange(len(regs))
    w = 0.20
    vmap2 = {(r['panel'], r['kernel_or_solver'], r['method'], r['metric']): r for r in var_rows
             if r['domain'] == 'RQ2'}
    for idx_m, (m, col, off) in enumerate([
        ('dit630', '#00A651', -1.5 * w),
        ('old500', '#6A1B9A', -0.5 * w),
        ('tsp_fill', '#E65100', 0.5 * w),
        ('ray', '#C62828', 1.5 * w),
    ]):
        vals = [vmap2[('CONF25', rg, m, 'log_E_arclen_over_R')]['icc'] for rg in regs]
        ax.bar(x + off, vals, width=w, label=f'{m} (CONF25)', color=col, edgecolor='white', linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(regs, fontsize=8.3)
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel('ICC = Var(density) / Total Var')
    ax.set_title('(b) RQ2 Variance Share (CONF25, log E_arclen/R*)',
                 fontsize=10.3, fontweight='bold')
    ax.legend(loc='upper right', fontsize=7.8, ncol=2, frameon=True, facecolor='white', edgecolor=SPINE_GREY)

    # (c) RQ1 per-seed & LOSO stability of key contrasts (CONF25 & VAL RMDT90) + S5 C(5,3)
    ax = axes[1, 0]
    _apply_clean_style(ax)
    rq1_pick = [
        ('VAL', 'ak', 'dit630+A25 - igreedy', 'VAL AK dit630+A25 vs igreedy'),
        ('CONF25', 'ak', 'dit630+A25 - igreedy', 'CONF25 AK dit630+A25 vs igreedy'),
        ('VAL', 'ak', 'dit630@0 - dit630+A25', 'VAL AK dit630@0 vs +A25'),
        ('CONF25', 'ak', 'dit630@0 - dit630+A25', 'CONF25 AK dit630@0 vs +A25'),
        ('CONF25', 'rbf', 'dit630@0 - dit630+A25', 'CONF25 RBF dit630@0 vs +A25'),
        ('CONF25', 'ak', 'dit630@0 - lawn', 'CONF25 AK dit630@0 vs lawn'),
        ('CONF25', 'ak', 'dit630@0 - igreedy', 'CONF25 AK dit630@0 vs igreedy'),
        ('VAL', 'ak', 'dit630+A25 - lawn', 'VAL AK dit630+A25 vs lawn (S5)'),
    ]
    cmap1 = {(r['panel'], r['kernel_or_solver'], r['contrast'], r['metric']): r for r in c_rows
             if r['domain'] == 'RQ1'}
    ys = np.arange(len(rq1_pick))[::-1]
    for y, (pan, kern, cname, lbl) in zip(ys, rq1_pick):
        r = cmap1[(pan, kern, cname, 'RMDT90')]
        ax.errorbar(r['med_all'], y, xerr=[[r['med_all'] - r['ci_lo']], [r['ci_hi'] - r['med_all']]],
                    fmt='o', color=TEXT_DARK, ecolor='#555555', elinewidth=1.8, capsize=3.2,
                    markersize=5.5, zorder=4, label='3-seed median + 95% CI' if y == ys[0] else None)
        s_vals = [r['med_s0'], r['med_s1'], r['med_s2']]
        ax.scatter(s_vals, [y + 0.17, y, y - 0.17], color='#1565C0', s=24, alpha=0.85, zorder=5,
                   label='Single-seed medians (s=0,1,2)' if y == ys[0] else None)
        if 'S5' in lbl:
            sub3 = [x['median_diff'] for x in s5_rows if x['k_seeds'] == 3]
            ax.scatter(sub3, [y - 0.30] * len(sub3), color='#E65100', marker='x', s=22, alpha=0.85,
                       zorder=5, label='S5 all 10 3-of-5 subsets')
    ax.axvline(0.0, color='#333333', ls='--', lw=1.1)
    ax.set_yticks(ys)
    ax.set_yticklabels([x[3] for x in rq1_pick], fontsize=8.0)
    ax.set_xlabel('Paired ΔRMDT90 (< 0 favors first method)')
    ax.set_title('(c) RQ1 Single-Seed & S5 Subset Stability of Key Contrasts', fontsize=10.3, fontweight='bold')
    ax.legend(loc='lower right', fontsize=7.6, frameon=True, facecolor='white', edgecolor=SPINE_GREY)

    # (d) RQ2 per-seed stability of key log-ratio contrasts (VAL & CONF25)
    ax = axes[1, 1]
    _apply_clean_style(ax)
    rq2_pick = [
        ('VAL', 'S1_N1', 'old500 / tsp_fill', 'log_E_arclen', 'VAL F2a old500 / tsp_fill'),
        ('CONF25', 'S1_N1', 'old500 / tsp_fill', 'log_E_arclen', 'CONF25 F2a old500 / tsp_fill'),
        ('CONF25', 'S1_N1', 'dit630 / tsp_fill', 'log_E_arclen', 'CONF25 F2a dit630 / tsp_fill'),
        ('VAL', 'A100_N16', 'dit630 / tsp_fill', 'log_E_arclen', 'VAL A100 dit630 / tsp_fill'),
        ('CONF25', 'A100_N16', 'dit630 / tsp_fill', 'log_E_arclen', 'CONF25 A100 dit630 / tsp_fill'),
        ('CONF25', 'A100_N16', 'dit630 / ray', 'log_E_arclen', 'CONF25 A100 dit630 / ray'),
        ('VAL', 'adam_1000_N1', 'dit630 after / S1', 'log_jerk_constant', 'VAL F2c dit630 jerk A1000/S1'),
        ('CONF25', 'adam_1000_N1', 'dit630 after / S1', 'log_jerk_constant', 'CONF25 F2c dit630 jerk A1000/S1'),
    ]
    cmap2 = {(r['panel'], r['kernel_or_solver'], r['contrast'], r['metric']): r for r in c_rows
             if r['domain'] == 'RQ2'}
    ys = np.arange(len(rq2_pick))[::-1]
    for y, (pan, reg, cname, met, lbl) in zip(ys, rq2_pick):
        r = cmap2[(pan, reg, cname, met)]
        est, lo, hi = math.exp(r['med_all']), math.exp(r['ci_lo']), math.exp(r['ci_hi'])
        ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt='o', color=TEXT_DARK,
                    ecolor='#555555', elinewidth=1.8, capsize=3.2, markersize=5.5, zorder=4,
                    label='3-start median + 95% CI' if y == ys[0] else None)
        s_vals = [math.exp(r['med_s0']), math.exp(r['med_s1']), math.exp(r['med_s2'])]
        ax.scatter(s_vals, [y + 0.17, y, y - 0.17], color='#00A651', s=24, alpha=0.85, zorder=5,
                   label='Single-start medians (s=0,1,2)' if y == ys[0] else None)
    ax.axvline(1.0, color='#333333', ls='--', lw=1.1)
    ax.set_xscale('log')
    ax.set_yticks(ys)
    ax.set_yticklabels([x[4] for x in rq2_pick], fontsize=8.0)
    ax.set_xlabel('Paired ratio (log scale; 1.0 = no difference)')
    ax.set_title('(d) RQ2 Single-Start Stability (F2a, Adam, F2c)',
                 fontsize=10.3, fontweight='bold')
    ax.legend(loc='lower left', fontsize=7.6, frameon=True, facecolor='white', edgecolor=SPINE_GREY)

    fig.suptitle('Section 7a Seed/Start Stability & Unbalanced Density-vs-Seed Variance Decomposition',
                 fontsize=12.5, fontweight='bold', color=TEXT_DARK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out_path, dpi=180, facecolor='white')
    plt.close(fig)


def run_all(out_dir: pathlib.Path, overwrite: bool = False) -> dict:
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f'Output directory already exists (use --overwrite): {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_data = run_seed_stability(out_dir)
    curves_data = run_rq2_and_w6_curves(out_dir)
    plot_rq2_anytime_and_time(curves_data, out_dir / 'fig_rq2_anytime_and_time.png')
    plot_rq2_smoothness_pareto(curves_data, out_dir / 'fig_rq2_smoothness_pareto.png')
    plot_w6_v1_v2_summary(curves_data, out_dir / 'fig_w6_v1_v2_summary.png')
    plot_seed_stability_variance(seed_data, out_dir / 'fig_seed_stability_variance.png')
    summary = dict(
        variance_rows=len(seed_data['var_rows']),
        contrast_rows=len(seed_data['contrast_rows']),
        rank_rows=len(seed_data['rank_rows']),
        s5_subset_rows=len(seed_data['s5_subset_rows']),
        anytime_rows=len(curves_data['anytime_rows']),
        e22t_time_rows=len(curves_data['time_rows']),
        e62t_time_rows=len(curves_data['w6_time_rows']),
        figures=[
            'fig_rq2_anytime_and_time.png',
            'fig_rq2_smoothness_pareto.png',
            'fig_w6_v1_v2_summary.png',
            'fig_seed_stability_variance.png',
        ],
    )
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description='Section 7a seed stability, variance decomposition, and RQ2/W6 figures.')
    ap.add_argument('cmd', choices=['all', 'seeds', 'curves'], help='Which analysis block to run.')
    ap.add_argument('--out', required=True, help='Output directory (must not exist unless --overwrite).')
    ap.add_argument('--overwrite', action='store_true', help='Allow writing into an existing output directory.')
    args = ap.parse_args(argv)
    out = pathlib.Path(args.out)
    if args.cmd == 'all':
        res = run_all(out, overwrite=args.overwrite)
    elif args.cmd == 'seeds':
        if out.exists() and not args.overwrite:
            raise FileExistsError(f'Output directory already exists: {out}')
        out.mkdir(parents=True, exist_ok=True)
        res = {k: len(v) for k, v in run_seed_stability(out).items()}
    else:
        if out.exists() and not args.overwrite:
            raise FileExistsError(f'Output directory already exists: {out}')
        out.mkdir(parents=True, exist_ok=True)
        res = {k: len(v) for k, v in run_rq2_and_w6_curves(out).items()}
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
