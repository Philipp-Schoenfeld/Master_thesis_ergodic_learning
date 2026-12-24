"""Close remaining read-only CPU plan gaps for RQ1, RQ2, and RQ3 (exploratory).

Implements four read-only analyses over existing completed experiment runs:
1. ``p10_timing``: Full multi-solver measured wall-clock summary (Adam, TSVEC, Sun;
   pools N=1, 16; budgets 0, 25, 100, 500) from E2.2T and E6.2T, plus the formal
   Plan P10 <= 15 % validation of linearly interpolated vs. measured times and
   multi-solver time-vs-error comparisons.
2. ``rq2_equiv``: Plan RQ2.3 equivalence fraction ("when is a naive start just as
   good?": |log(E_learned / E_naive)| < log(1.1)) plus 3-way win/equiv/loss
   breakdown across VAL and CONF25, all solvers, pools, budgets, and both metrics.
3. ``rq2_smoothness``: Full Plan P12 smoothness and feasibility audit (param &
   constant-duration accel/jerk, physical unit-speed accel/jerk = /L^2 and /L^3,
   curvature p95, boundary hits, outside fraction, feasibility) before and after
   refinement across Adam, TSVEC (beta=1, beta=100, uncoupled), and Sun.
4. ``e311_round_targets``: Plan E3.11 (C19/C20) verification on clean blind E1.1
   (VAL) and E1.6 (CONF25) network missions by reconstructing exact per-round
   debt-weighted UCB planning targets ``phi_r``, classifying G0 diffuse vs.
   non-diffuse rounds (``area >= 0.5``), reporting Plan P7 negative GP mean mass
   fractions per round, and testing round efficiency by target regime and phase.

Strictly read-only on all run directories; modifies no locked or fingerprinted code.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

# Ensure local modules resolve whether invoked as script or module.
_THIS_DIR = Path(__file__).resolve().parent
_THESIS_DIR = _THIS_DIR.parent
_REPO_ROOT = _THESIS_DIR.parent
for _p in (
    _THIS_DIR,
    _THESIS_DIR,
    _THESIS_DIR / 'evaluation_full_matrix',
    _THESIS_DIR / 'exploration',
    _THESIS_DIR / 'exploration' / 'common',
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import belief_metrics as bm  # noqa: E402
import stats as st  # noqa: E402

DEFAULT_BASE = _REPO_ROOT / 'Kontext' / '2026-12-19_autonome_forschung'
VAL_DUP_SHAPES = frozenset(('A', 'greek_upper_0'))
VAL_DUP_LABEL = 'A+greek_upper_0'
EQUIV_LOG_MARGIN = math.log(1.1)
AREA_DIFFUSE = 0.5


def density_unit(shape: str, merge_val_dup: bool) -> str:
    """Map shape name to independent base-density unit (merging A/greek_upper_0 on VAL)."""
    if merge_val_dup and shape in VAL_DUP_SHAPES:
        return VAL_DUP_LABEL
    return shape


def _write_csv(path: Path, rows: List[dict], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if not rows:
            raise ValueError(f'No rows and no fieldnames for {path}')
        fieldnames = list(rows[0].keys())
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _read_csv(path: Path) -> List[dict]:
    with path.open('r', newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def _quantiles(vals: Sequence[float]) -> Tuple[float, float, float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float('nan'),) * 5
    q25, med, q75 = np.quantile(arr, [0.25, 0.5, 0.75])
    return float(med), float(q25), float(q75), float(np.min(arr)), float(np.max(arr))


def _boot_ci_median(vals: np.ndarray, seed: int = 0, n_boot: int = 10_000,
                    alpha: float = 0.05) -> Tuple[float, float, float]:
    """Vectorized percentile bootstrap CI for the median over independent unit values.

    Equivalent to ``stats.cluster_bootstrap_ci(vals, clusters=None, stat=np.median)``
    with each unit as its own cluster, ~200x faster on CPU.
    """
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float('nan'), float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    k = arr.size
    picks = rng.integers(0, k, size=(n_boot, k))
    reps = np.median(arr[picks], axis=1)
    lo, hi = np.quantile(reps, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(np.median(arr)), float(lo), float(hi)


def _wilson_ci(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return float('nan'), float('nan')
    res = st.wilson_ci(k, n)
    if isinstance(res, dict):
        return float(res['lo']), float(res['hi'])
    return float(res[0]), float(res[1])


# =============================================================================
# 1. Plan P10 Multi-Solver Timing & <= 15 % Interpolation Validation
# =============================================================================

def evaluate_p10_interpolation(
    t0: np.ndarray,
    t25: np.ndarray,
    t100: np.ndarray,
    t500: np.ndarray,
) -> Dict[Tuple[str, int], dict]:
    """Validate proportional-from-500 and linear-0-to-500 time interpolation.

    Args:
        t0, t25, t100, t500: Paired arrays of measured wall-clock seconds across shapes
            for iteration budgets 0, 25, 100, and 500.

    Returns:
        Mapping ``(model_name, K) -> stats dict`` with median/max absolute relative error,
        signed bias, share within 15 %, and P10 pass flags.
    """
    t0 = np.asarray(t0, dtype=np.float64)
    t25 = np.asarray(t25, dtype=np.float64)
    t100 = np.asarray(t100, dtype=np.float64)
    t500 = np.asarray(t500, dtype=np.float64)
    measured = {0: t0, 25: t25, 100: t100}
    out: Dict[Tuple[str, int], dict] = {}

    for k in (0, 25, 100):
        obs = measured[k]
        pred_prop = (k / 500.0) * t500
        rel_signed = (pred_prop - obs) / obs
        rel_abs = np.abs(rel_signed)
        out[('proportional_500', k)] = dict(
            n_shapes=int(obs.size),
            meas_median_s=float(np.median(obs)),
            pred_median_s=float(np.median(pred_prop)),
            signed_rel_err_median=float(np.median(rel_signed)),
            abs_rel_err_median=float(np.median(rel_abs)),
            abs_rel_err_max=float(np.max(rel_abs)),
            frac_within_15pct=float(np.mean(rel_abs <= 0.15)),
            pass_median_15pct=bool(np.median(rel_abs) <= 0.15),
            pass_max_15pct=bool(np.max(rel_abs) <= 0.15),
        )

    for k in (25, 100):
        obs = measured[k]
        pred_lin = t0 + (k / 500.0) * (t500 - t0)
        rel_signed = (pred_lin - obs) / obs
        rel_abs = np.abs(rel_signed)
        out[('linear_0_500', k)] = dict(
            n_shapes=int(obs.size),
            meas_median_s=float(np.median(obs)),
            pred_median_s=float(np.median(pred_lin)),
            signed_rel_err_median=float(np.median(rel_signed)),
            abs_rel_err_median=float(np.median(rel_abs)),
            abs_rel_err_max=float(np.max(rel_abs)),
            frac_within_15pct=float(np.mean(rel_abs <= 0.15)),
            pass_median_15pct=bool(np.median(rel_abs) <= 0.15),
            pass_max_15pct=bool(np.max(rel_abs) <= 0.15),
        )
    return out


def run_p10_timing(base: Path, out_dir: Path, n_boot: int = 10_000) -> dict:
    """Run Plan P10 timing summary, interpolation validation, and multi-solver time-error audit."""
    datasets = [
        ('e2_2t_time_val', base / 'runs' / 'e2_2t_time_val' / 'timing.csv'),
        ('e6_2_time_val', base / 'runs' / 'e6_2_time_val' / 'timing.csv'),
    ]
    summary_rows: List[dict] = []
    interp_rows: List[dict] = []
    ms_rows: List[dict] = []

    for ds_name, csv_path in datasets:
        if not csv_path.is_file():
            continue
        raw = _read_csv(csv_path)
        # Step 1: median over repeats for each (solver, pool, method, iterations, shape, seed)
        rep_groups: Dict[tuple, List[dict]] = defaultdict(list)
        for r in raw:
            key = (r['solver'], int(r['pool']), r['method'], int(r['iterations']), r['shape'], int(r['seed']))
            rep_groups[key].append(r)

        cell_med: Dict[tuple, dict] = {}
        for key, grp in rep_groups.items():
            ra = [float(x['R_E_arclen']) for x in grp if x.get('R_E_arclen') not in (None, '')]
            rp = [float(x['R_E_param']) for x in grp if x.get('R_E_param') not in (None, '')]
            cell_med[key] = dict(
                sec=float(np.median([float(x['measured_seconds']) for x in grp])),
                E_arclen=float(np.median([float(x['E_arclen']) for x in grp])),
                E_param=float(np.median([float(x['E_param']) for x in grp])),
                R_arclen=float(np.median(ra)) if ra else float('nan'),
                R_param=float(np.median(rp)) if rp else float('nan'),
            )

        # Group by (solver, pool, method, iterations) -> shape -> values
        by_cfg: Dict[tuple, Dict[str, dict]] = defaultdict(dict)
        for (sol, pool, meth, iters, shape, _seed), val in cell_med.items():
            by_cfg[(sol, pool, meth, iters)][shape] = val

        for (sol, pool, meth, iters), sh_map in sorted(by_cfg.items()):
            secs = [v['sec'] for v in sh_map.values()]
            med, q25, q75, vmin, vmax = _quantiles(secs)
            ea = [v['E_arclen'] / v['R_arclen'] for v in sh_map.values() if v['R_arclen'] > 0]
            ep = [v['E_param'] / v['R_param'] for v in sh_map.values() if v['R_param'] > 0]
            summary_rows.append(dict(
                dataset=ds_name, solver=sol, pool=pool, method=meth, iterations=iters,
                n_shapes=len(sh_map),
                sec_median=med, sec_q25=q25, sec_q75=q75, sec_min=vmin, sec_max=vmax,
                e_arclen_over_r_median=float(np.median(ea)) if ea else float('nan'),
                e_param_over_r_median=float(np.median(ep)) if ep else float('nan'),
            ))

        # Step 2: P10 interpolation validation per (solver, pool, method)
        spm_keys = sorted({(sol, pool, meth) for (sol, pool, meth, _it) in by_cfg})
        for sol, pool, meth in spm_keys:
            if not all((sol, pool, meth, k) in by_cfg for k in (0, 25, 100, 500)):
                continue
            shapes = sorted(by_cfg[(sol, pool, meth, 0)].keys())
            t0 = np.array([by_cfg[(sol, pool, meth, 0)][s]['sec'] for s in shapes])
            t25 = np.array([by_cfg[(sol, pool, meth, 25)][s]['sec'] for s in shapes])
            t100 = np.array([by_cfg[(sol, pool, meth, 100)][s]['sec'] for s in shapes])
            t500 = np.array([by_cfg[(sol, pool, meth, 500)][s]['sec'] for s in shapes])
            val_res = evaluate_p10_interpolation(t0, t25, t100, t500)
            for (model, k), metrics in val_res.items():
                interp_rows.append(dict(
                    dataset=ds_name, solver=sol, pool=pool, method=meth,
                    interp_model=model, iterations=k, **metrics,
                ))

        # Step 3: Multi-solver measured time-vs-error contrasts on E2.2T (dit630/old500/unet630 vs ray & tsp_fill)
        if ds_name == 'e2_2t_time_val':
            pairs = [
                # Same iteration budget
                ('same_budget_25', 25, 25),
                ('same_budget_100', 100, 100),
                ('same_budget_500', 500, 500),
                # Time-favorable pairs (learned fewer steps vs baseline more steps)
                ('time_pair_25_vs_100', 25, 100),
                ('time_pair_100_vs_500', 100, 500),
            ]
            for sol in ('adam', 'tsvec', 'sun'):
                for pool in (1, 16):
                    for net in ('dit630', 'unet630', 'old500'):
                        for base_m in ('ray', 'tsp_fill'):
                            for label, k_net, k_base in pairs:
                                m_net = by_cfg.get((sol, pool, net, k_net))
                                m_base = by_cfg.get((sol, pool, base_m, k_base))
                                if not m_net or not m_base:
                                    continue
                                shapes = sorted(set(m_net) & set(m_base))
                                t_net = np.array([m_net[s]['sec'] for s in shapes])
                                t_base = np.array([m_base[s]['sec'] for s in shapes])
                                lr_arc = np.array([math.log(m_net[s]['E_arclen'] / m_base[s]['E_arclen']) for s in shapes])
                                lr_par = np.array([math.log(m_net[s]['E_param'] / m_base[s]['E_param']) for s in shapes])
                                med_a, lo_a, hi_a = _boot_ci_median(lr_arc, seed=11, n_boot=n_boot)
                                med_p, lo_p, hi_p = _boot_ci_median(lr_par, seed=13, n_boot=n_boot)
                                w_a = st.wilcoxon_units(lr_arc)
                                w_p = st.wilcoxon_units(lr_par)
                                ms_rows.append(dict(
                                    solver=sol, pool=pool, network=net, baseline=base_m,
                                    comparison=label, k_net=k_net, k_base=k_base,
                                    n_shapes=len(shapes),
                                    net_sec_median=float(np.median(t_net)),
                                    base_sec_median=float(np.median(t_base)),
                                    time_ratio_median=float(np.median(t_net / t_base)),
                                    e_arclen_ratio=math.exp(med_a),
                                    e_arclen_ci_lo=math.exp(lo_a),
                                    e_arclen_ci_hi=math.exp(hi_a),
                                    e_arclen_wins=int(np.sum(lr_arc < 0)),
                                    e_arclen_p_raw=w_a['p'],
                                    e_param_ratio=math.exp(med_p),
                                    e_param_ci_lo=math.exp(lo_p),
                                    e_param_ci_hi=math.exp(hi_p),
                                    e_param_wins=int(np.sum(lr_par < 0)),
                                    e_param_p_raw=w_p['p'],
                                ))

    _write_csv(out_dir / 'p10_timing_summary.csv', summary_rows)
    _write_csv(out_dir / 'p10_interpolation_validation.csv', interp_rows)
    _write_csv(out_dir / 'p10_multisolver_time_error.csv', ms_rows)

    # Compact summary stats for diagnostics
    e2_lin = [r for r in interp_rows if r['dataset'] == 'e2_2t_time_val' and r['interp_model'] == 'linear_0_500']
    e2_prop = [r for r in interp_rows if r['dataset'] == 'e2_2t_time_val' and r['interp_model'] == 'proportional_500']
    return dict(
        n_summary_rows=len(summary_rows),
        n_interp_rows=len(interp_rows),
        e2_linear_pass_median_15pct=sum(1 for r in e2_lin if r['pass_median_15pct']),
        e2_linear_total=len(e2_lin),
        e2_prop_pass_median_15pct=sum(1 for r in e2_prop if r['pass_median_15pct']),
        e2_prop_total=len(e2_prop),
    )


# =============================================================================
# 2. Plan RQ2.3 Equivalence Fraction & 3. Plan P12 Smoothness + Feasibility
# =============================================================================

def compute_physical_smoothness(acc_constant: float, jerk_constant: float, length: float) -> Tuple[float, float]:
    """Convert normalized-duration (T=1) constant-speed derivatives to unit physical speed (v=1).

    Since ``resample_constant_speed`` parameterizes the curve by tau in [0, 1] at constant
    speed L = ds/dtau, d^2 y / ds^2 = (1 / L^2) d^2 y / dtau^2 and
    d^3 y / ds^3 = (1 / L^3) d^3 y / dtau^3.
    """
    if not (math.isfinite(length) and length > 1e-12):
        return float('nan'), float('nan')
    return float(acc_constant / (length ** 2)), float(jerk_constant / (length ** 3))


def classify_equivalence(log_ratios: np.ndarray, margin: float = EQUIV_LOG_MARGIN) -> dict:
    """Classify per-density paired log-ratios into learned-better / equivalent / naive-better.

    ``log_ratios`` = log(E_learned / E_naive) per independent density unit.
    """
    arr = np.asarray(log_ratios, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return dict(n_units=0, n_learned_better=0, n_equiv_10pct=0, n_naive_better=0,
                    frac_learned_better=float('nan'), frac_equiv_10pct=float('nan'),
                    frac_naive_better=float('nan'), frac_naive_equiv_or_better=float('nan'))
    n_learned = int(np.sum(arr <= -margin))
    n_equiv = int(np.sum(np.abs(arr) < margin))
    n_naive = int(np.sum(arr >= margin))
    lo_l, hi_l = _wilson_ci(n_learned, n)
    lo_e, hi_e = _wilson_ci(n_equiv, n)
    lo_n, hi_n = _wilson_ci(n_naive, n)
    return dict(
        n_units=n,
        n_learned_better=n_learned,
        n_equiv_10pct=n_equiv,
        n_naive_better=n_naive,
        frac_learned_better=n_learned / n,
        frac_learned_ci_lo=lo_l,
        frac_learned_ci_hi=hi_l,
        frac_equiv_10pct=n_equiv / n,
        frac_equiv_ci_lo=lo_e,
        frac_equiv_ci_hi=hi_e,
        frac_naive_better=n_naive / n,
        frac_naive_ci_lo=lo_n,
        frac_naive_ci_hi=hi_n,
        frac_naive_equiv_or_better=(n_equiv + n_naive) / n,
    )


def _load_curve_panel(csv_path: Path, panel: str, solver_label_override: str | None = None) -> List[dict]:
    rows = _read_csv(csv_path)
    out = []
    for r in rows:
        sol = solver_label_override if (solver_label_override and r['solver'] != 'none') else r['solver']
        length = float(r['length'])
        acc_c = float(r['acc_constant'])
        jerk_c = float(r['jerk_constant'])
        acc_ph, jerk_ph = compute_physical_smoothness(acc_c, jerk_c, length)
        out.append(dict(
            panel=panel,
            shape=r['shape'],
            seed=int(r['seed']),
            method=r['method'],
            pool=int(r['pool']),
            stage=r['stage'],
            solver=sol,
            iterations=int(r['iterations']),
            E_arclen=float(r['E_arclen']),
            E_param=float(r['E_param']),
            length=length,
            start_error=float(r['start_error']),
            raw_start_error=float(r['raw_start_error']),
            feasible=1.0 if r['feasible'].strip().lower() in ('true', '1') else 0.0,
            boundary=float(r['boundary']),
            outside=float(r['outside']),
            acc_param=float(r['acc_param']),
            jerk_param=float(r['jerk_param']),
            acc_constant=acc_c,
            jerk_constant=jerk_c,
            acc_phys=acc_ph,
            jerk_phys=jerk_ph,
            curvature_p95=float(r['curvature_p95']),
        ))
    return out


def run_rq2_equiv_and_smoothness(base: Path, out_dir: Path, n_boot: int = 10_000) -> dict:
    """Compute RQ2.3 equivalence fractions and full P12 smoothness + feasibility tables."""
    sources = [
        ('VAL', True, base / 'runs' / 'e2_1_curves_val' / 'curves.csv', None),
        ('CONF25', False, base / 'runs' / 'e2_5_curves_conf' / 'curves.csv', None),
        ('VAL', True, base / 'runs' / 'e2_1t_tsvec_b100_val' / 'curves.csv', 'tsvec_b100'),
        ('CONF25', False, base / 'runs' / 'e2_5t_tsvec_b100_conf' / 'curves.csv', 'tsvec_b100'),
        ('VAL', True, base / 'runs' / 'e2_1t_tsvec_free_val' / 'curves.csv', 'tsvec_free'),
        ('CONF25', False, base / 'runs' / 'e2_5t_tsvec_free_conf' / 'curves.csv', 'tsvec_free'),
    ]

    # Index: (panel, merge_dup, solver, pool, stage, iterations, method) -> {(shape, seed): row}
    # Note: S0 and S1 rows have solver=='none'; we load them from the main runs (solver_label_override is None)
    # and also keep per-source S1 rows for exact pairing with tsvec_b100 / tsvec_free.
    by_key: Dict[tuple, Dict[tuple, dict]] = defaultdict(dict)
    s1_by_source: Dict[tuple, Dict[tuple, dict]] = defaultdict(dict)
    merge_flag: Dict[str, bool] = {'VAL': True, 'CONF25': False}

    for panel, merge_dup, path, sol_ov in sources:
        if not path.is_file():
            continue
        rows = _load_curve_panel(path, panel, sol_ov)
        src_tag = sol_ov or 'main'
        for r in rows:
            cell = (r['shape'], r['seed'])
            if r['stage'] == 'S1':
                s1_by_source[(panel, src_tag, r['pool'], r['method'])][cell] = r
            if sol_ov is not None and r['stage'] in ('S0', 'S1'):
                continue
            by_key[(panel, r['solver'], r['pool'], r['stage'], r['iterations'], r['method'])][cell] = r

    # --- Part A: RQ2.3 Equivalence fraction (|log(E_net / E_base)| < log(1.1)) ---
    equiv_rows: List[dict] = []
    networks = ('dit630', 'unet630', 'old500', 'selfsup')
    baselines_by_panel = {
        'VAL': ('tsp_fill', 'ray', 'lawn', 'rw'),
        'CONF25': ('tsp_fill', 'ray'),
    }
    eval_specs = [
        # (solver, stage, iterations_list, pools)
        ('none', 'S1', (0,), (1, 16)),
        ('adam', 'S3', (25, 100, 200, 500, 1000), (1, 16)),
        ('sun', 'S3', (25, 100, 200, 600), (1, 16)),
        ('tsvec', 'S3', (25, 100, 200, 500, 1000), (1,)),
        ('tsvec_b100', 'S3', (25, 100, 200, 500, 1000), (16,)),
        ('tsvec_free', 'S3', (25, 100, 200, 500, 1000), (16,)),
    ]

    for panel in ('VAL', 'CONF25'):
        mdup = merge_flag[panel]
        for sol, stage, iters_list, pools in eval_specs:
            for pool in pools:
                for iters in iters_list:
                    for net in networks:
                        net_map = by_key.get((panel, sol, pool, stage, iters, net))
                        if not net_map:
                            continue
                        for base_m in baselines_by_panel[panel]:
                            base_map = by_key.get((panel, sol, pool, stage, iters, base_m))
                            if not base_map or set(net_map) != set(base_map):
                                continue
                            for metric in ('E_arclen', 'E_param'):
                                a_log = {k: math.log(v[metric]) for k, v in net_map.items()}
                                b_log = {k: math.log(v[metric]) for k, v in base_map.items()}
                                _units, diffs = st.paired_unit_differences(
                                    a_log, b_log, unit_of=lambda k: density_unit(k[0], mdup)
                                )
                                eq = classify_equivalence(diffs)
                                med, lo, hi = _boot_ci_median(diffs, seed=23, n_boot=n_boot)
                                w = st.wilcoxon_units(diffs)
                                equiv_rows.append(dict(
                                    panel=panel, solver=sol, stage=stage, pool=pool,
                                    iterations=iters, network=net, baseline=base_m, metric=metric,
                                    median_ratio=math.exp(med), ci_lo=math.exp(lo), ci_hi=math.exp(hi),
                                    p_raw=w['p'], **eq,
                                ))

    _write_csv(out_dir / 'rq2_naive_equivalence.csv', equiv_rows)

    # --- Part B: Plan P12 Full Smoothness & Feasibility Absolute Table ---
    p12_cols = (
        'acc_param', 'jerk_param', 'acc_constant', 'jerk_constant',
        'acc_phys', 'jerk_phys', 'curvature_p95', 'boundary', 'outside', 'feasible', 'length',
    )
    abs_rows: List[dict] = []
    abs_specs = [
        ('none', 'S0', (0,), (1, 16)),
        ('none', 'S1', (0,), (1, 16)),
        ('adam', 'S3', (25, 100, 200, 500, 1000), (1, 16)),
        ('tsvec', 'S3', (25, 100, 200, 500, 1000), (1, 16)),
        ('sun', 'S3', (25, 100, 200, 600), (1, 16)),
        ('tsvec_b100', 'S3', (25, 100, 200, 500, 1000), (16,)),
        ('tsvec_free', 'S3', (25, 100, 200, 500, 1000), (16,)),
    ]
    for panel in ('VAL', 'CONF25'):
        mdup = merge_flag[panel]
        for sol, stage, iters_list, pools in abs_specs:
            for pool in pools:
                for iters in iters_list:
                    methods = sorted({m for (p, s, pl, sg, it, m) in by_key
                                      if (p, s, pl, sg, it) == (panel, sol, pool, stage, iters)})
                    for meth in methods:
                        cmap = by_key[(panel, sol, pool, stage, iters, meth)]
                        # Aggregate per density unit (mean over seeds; A/greek_upper_0 merged on VAL)
                        cells = sorted(cmap.keys())
                        units = [density_unit(c[0], mdup) for c in cells]
                        row = dict(
                            panel=panel, solver=sol, stage=stage, pool=pool,
                            iterations=iters, method=meth,
                            n_cells=len(cells), n_units=len(set(units)),
                        )
                        for col in p12_cols:
                            vals = [cmap[c][col] for c in cells]
                            _ulab, uvals = st.aggregate_units(vals, units, how='mean')
                            if col in ('feasible', 'outside'):
                                row[f'{col}_mean'] = float(np.mean(vals))
                                row[f'{col}_unit_median'] = float(np.median(uvals))
                                row[f'{col}_max'] = float(np.max(vals))
                            elif col == 'boundary':
                                row['boundary_mean'] = float(np.mean(vals))
                                row['boundary_unit_median'] = float(np.median(uvals))
                                row['boundary_any_frac'] = float(np.mean(np.asarray(vals) > 0))
                                row['boundary_max'] = float(np.max(vals))
                            else:
                                med, q25, q75, _vmin, vmax = _quantiles(uvals)
                                row[f'{col}_median'] = med
                                row[f'{col}_q25'] = q25
                                row[f'{col}_q75'] = q75
                                row[f'{col}_max'] = vmax
                        abs_rows.append(row)

    _write_csv(out_dir / 'rq2_smoothness_absolute.csv', abs_rows)

    # --- Part C: Paired S3 / S1 Smoothness Ratios & Boundary/Outside Deltas ---
    ratio_metrics = (
        'acc_param', 'jerk_param', 'acc_constant', 'jerk_constant',
        'acc_phys', 'jerk_phys', 'curvature_p95', 'length',
    )
    delta_metrics = ('boundary', 'outside', 'feasible')
    ratio_rows: List[dict] = []

    ratio_specs = [
        ('adam', 'main', (25, 100, 200, 500, 1000), (1, 16)),
        ('tsvec', 'main', (25, 100, 200, 500, 1000), (1, 16)),
        ('sun', 'main', (25, 100, 200, 600), (1, 16)),
        ('tsvec_b100', 'tsvec_b100', (25, 100, 200, 500, 1000), (16,)),
        ('tsvec_free', 'tsvec_free', (25, 100, 200, 500, 1000), (16,)),
    ]
    for panel in ('VAL', 'CONF25'):
        mdup = merge_flag[panel]
        for sol, src_tag, iters_list, pools in ratio_specs:
            for pool in pools:
                for iters in iters_list:
                    methods = sorted({m for (p, s, pl, sg, it, m) in by_key
                                      if (p, s, pl, sg, it) == (panel, sol, pool, 'S3', iters)})
                    for meth in methods:
                        after = by_key[(panel, sol, pool, 'S3', iters, meth)]
                        before = s1_by_source.get((panel, src_tag, pool, meth))
                        if not before or set(after) != set(before):
                            continue
                        for m in ratio_metrics:
                            # Guard against any zero value (e.g. straight ray has zero acc/jerk/curvature at S1)
                            if any(before[k][m] <= 0 or after[k][m] <= 0 for k in after):
                                continue
                            a_log = {k: math.log(after[k][m]) for k in after}
                            b_log = {k: math.log(before[k][m]) for k in before}
                            _u, diffs = st.paired_unit_differences(
                                a_log, b_log, unit_of=lambda k: density_unit(k[0], mdup)
                            )
                            med, lo, hi = _boot_ci_median(diffs, seed=31, n_boot=n_boot)
                            w = st.wilcoxon_units(diffs)
                            ratio_rows.append(dict(
                                panel=panel, solver=sol, pool=pool, iterations=iters,
                                method=meth, metric=m, stat_type='ratio',
                                n_units=len(diffs),
                                estimate=math.exp(med), ci_lo=math.exp(lo), ci_hi=math.exp(hi),
                                n_increased=int(np.sum(diffs > 0)),
                                n_decreased=int(np.sum(diffs < 0)),
                                p_raw=w['p'],
                            ))
                        for m in delta_metrics:
                            a_v = {k: after[k][m] for k in after}
                            b_v = {k: before[k][m] for k in before}
                            _u, diffs = st.paired_unit_differences(
                                a_v, b_v, unit_of=lambda k: density_unit(k[0], mdup)
                            )
                            med, lo, hi = _boot_ci_median(diffs, seed=37, n_boot=n_boot)
                            w = st.wilcoxon_units(diffs)
                            ratio_rows.append(dict(
                                panel=panel, solver=sol, pool=pool, iterations=iters,
                                method=meth, metric=m, stat_type='delta',
                                n_units=len(diffs),
                                estimate=med, ci_lo=lo, ci_hi=hi,
                                n_increased=int(np.sum(diffs > 0)),
                                n_decreased=int(np.sum(diffs < 0)),
                                p_raw=w['p'],
                            ))

    _write_csv(out_dir / 'rq2_smoothness_ratios.csv', ratio_rows)
    return dict(
        n_equiv_rows=len(equiv_rows),
        n_smoothness_abs_rows=len(abs_rows),
        n_smoothness_ratio_rows=len(ratio_rows),
    )


# =============================================================================
# 4. Plan E3.11 (C19/C20) Round Targets & Plan P7 Negative Mass on E1.1 / E1.6
# =============================================================================

def visit_fast_all(
    pxy: np.ndarray,
    prnd: np.ndarray,
    n_rounds: int,
    bandwidth: float,
    half_life: float,
    res: int = 64,
) -> List[np.ndarray | None]:
    """Separable incremental visitation field matching ``variant_runner._visit_field``.

    Returns a list of length ``n_rounds`` where entry ``r`` is the (res, res) visitation
    field computed over ``pxy[prnd < r]`` (``None`` for ``r == 0`` or when no prior
    points exist).
    """
    out: List[np.ndarray | None] = [None] * n_rounds
    if pxy.size == 0 or n_rounds <= 1:
        return out
    pxy64 = np.asarray(pxy, dtype=np.float64)
    prnd = np.asarray(prnd, dtype=np.int64)
    grid = np.linspace(0.0, 1.0, res, dtype=np.float64)
    inv2s2 = 1.0 / (2.0 * bandwidth * bandwidth)

    if len(pxy64) > 1:
        seg = np.linalg.norm(pxy64[1:] - pxy64[:-1], axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
    else:
        cum = np.zeros(len(pxy64), dtype=np.float64)

    v_acc = np.zeros((res, res), dtype=np.float64)
    prev_end_idx = 0
    prev_cum_end = 0.0
    use_decay = (half_life is not None) and (half_life > 0.0)

    for r in range(1, n_rounds):
        idx = int(np.searchsorted(prnd, r, side='left'))
        if idx == 0:
            continue
        cur_cum_end = float(cum[idx - 1])
        if use_decay and prev_end_idx > 0:
            v_acc *= 0.5 ** ((cur_cum_end - prev_cum_end) / half_life)
        if idx > prev_end_idx:
            pts = pxy64[prev_end_idx:idx]
            if use_decay:
                ages = cur_cum_end - cum[prev_end_idx:idx]
                w = 0.5 ** (ages / half_life)
            else:
                w = np.ones(len(pts), dtype=np.float64)
            kx = np.exp(-((grid[:, None] - pts[None, :, 0]) ** 2) * inv2s2)
            ky = np.exp(-((grid[:, None] - pts[None, :, 1]) ** 2) * inv2s2)
            v_acc += (ky * w[None, :]) @ kx.T
        out[r] = v_acc.copy()
        prev_end_idx = idx
        prev_cum_end = cur_cum_end
    return out


def normalized_entropy(dens: np.ndarray) -> float:
    """Normalized Shannon entropy of a density grid in [0, 1] (1 = uniform)."""
    d = np.clip(np.asarray(dens, dtype=np.float64), 0.0, None).ravel()
    s = float(d.sum())
    if s <= 0.0:
        return float('nan')
    p = d[d > 0.0] / s
    return float(-(p * np.log(p)).sum() / math.log(d.size))


def support_area_fraction(dens: np.ndarray, threshold: float = 0.1) -> float:
    """Fraction of grid cells >= threshold * max(dens) (matches classify_round_targets)."""
    d = np.clip(np.asarray(dens, dtype=np.float64), 0.0, None)
    mx = float(d.max())
    if mx <= 0.0:
        return 1.0
    return float((d >= threshold * mx).mean())


def round_target_phi(mu: np.ndarray, sd: np.ndarray, visit: np.ndarray | None, kappa: float, args) -> np.ndarray:
    """Compute exact round planning target ``phi`` reusing ``apply_cfm_belief.debt_density``."""
    import torch
    import apply_cfm_belief as acb

    args.kappa = float(kappa)
    mu_t = torch.from_numpy(np.asarray(mu, dtype=np.float32))
    sd_t = torch.from_numpy(np.asarray(sd, dtype=np.float32))
    vis_t = None if visit is None else torch.from_numpy(np.asarray(visit, dtype=np.float32))
    phi, _ = acb.debt_density(mu_t, sd_t, vis_t, float(kappa), args)
    phi = phi.float()
    if float(phi.max()) < 1e-6:
        phi = torch.ones_like(phi)
    return phi.numpy().astype(np.float64)


def run_e311_round_targets(
    base: Path,
    out_dir: Path,
    n_boot: int = 10_000,
    max_missions_per_run: int | None = None,
) -> dict:
    """Reconstruct exact round targets phi_r and negative GP mass on E1.1 (VAL) and E1.6 (CONF25)."""
    import variant_runner as vr
    from exploration_optimierung.mission import LENGTH_UNIT as _LU

    args, _, _ = vr.build_strategy_args('ucb_tuned_svgd0', 'cpu')
    bw = float(args.visit_bandwidth)
    hl = float(args.visit_halflife * _LU)

    run_specs = [
        ('VAL', True, base / 'runs' / 'e1_1_main_val'),
        ('CONF25', False, base / 'runs' / 'e1_6_conf'),
    ]

    # Collect per-round records
    by_round: Dict[tuple, List[dict]] = defaultdict(list)
    # Per (panel, kernel, method, shape, seed) -> list of round dicts
    mission_rounds: Dict[tuple, List[dict]] = defaultdict(list)
    n_missions_total = 0
    n_rounds_total = 0

    for panel, merge_dup, run_dir in run_specs:
        rounds_csv = run_dir / 'analysis' / 'rounds_info.csv'
        if not rounds_csv.is_file():
            continue
        rinfo_map: Dict[tuple, dict] = {}
        for r in _read_csv(rounds_csv):
            k = (r['kernel'], r['shape'], int(r['seed']), r['method'], int(r['round']))
            rinfo_map[k] = dict(
                h_drop_per_m=float(r['hellinger_drop_per_m']),
                ig_per_m=float(r['info_gain_per_m']),
                realized_len=float(r['realized_len']),
                hellinger_end=float(r['hellinger_end']),
                t_plan=float(r['t_plan']),
            )

        # Build mission file list from unique (kernel, shape, seed, method) in rounds_info
        mission_keys = sorted({(k[0], k[1], k[2], k[3]) for k in rinfo_map})
        if max_missions_per_run is not None:
            mission_keys = mission_keys[:max_missions_per_run]

        # Pre-index npz paths for fast lookup (handles method names like dit630@0 -> dit630_0.npz)
        npz_index: Dict[tuple, Path] = {}
        for p_str in glob.glob(str(run_dir / 'missions' / '*' / '*' / '*.npz')):
            p = Path(p_str)
            kernel = p.parent.parent.name
            shape = p.parent.name
            stem = p.stem  # e.g. s0__dit630_0
            if '__' not in stem:
                continue
            s_part, m_part = stem.split('__', 1)
            seed = int(s_part[1:])
            npz_index[(kernel, shape, seed, m_part)] = p

        for kernel, shape, seed, method in mission_keys:
            m_safe = method.replace('@', '_').replace('+', '_')
            npz_path = npz_index.get((kernel, shape, seed, m_safe))
            if npz_path is None:
                continue
            n_missions_total += 1
            with np.load(npz_path, allow_pickle=True) as z:
                mu = z['mu']  # (R+1, 64, 64)
                sd = z['sd']
                pxy = z['path_xy']
                prnd = z['path_round']
                kap = z['kappa']
                e_init = z['E_init_best']
                e_ref = z['E_ref_best']

            n_r = int(len(kap))
            visits = visit_fast_all(pxy, prnd, n_r, bw, hl, res=mu.shape[-1])
            for r in range(n_r):
                ri = rinfo_map.get((kernel, shape, seed, method, r))
                if ri is None:
                    continue
                phi = round_target_phi(mu[r], sd[r], visits[r], float(kap[r]), args)
                area = support_area_fraction(phi, threshold=0.1)
                is_g0 = 1.0 if area >= AREA_DIFFUSE else 0.0
                ent = normalized_entropy(phi)
                neg_mass = bm.negative_mass_fraction(mu[r + 1])
                rec = dict(
                    round=r,
                    area=area,
                    is_g0=is_g0,
                    entropy=ent,
                    neg_mass=neg_mass,
                    h_drop_per_m=ri['h_drop_per_m'],
                    ig_per_m=ri['ig_per_m'],
                    realized_len=ri['realized_len'],
                    hellinger_end=ri['hellinger_end'],
                    E_init_best=float(e_init[r]) if r < len(e_init) else float('nan'),
                    E_ref_best=float(e_ref[r]) if r < len(e_ref) else float('nan'),
                )
                n_rounds_total += 1
                if r < 12:
                    by_round[(panel, kernel, method, r)].append(
                        dict(shape=shape, seed=seed, **rec)
                    )
                mission_rounds[(panel, kernel, method, shape, seed)].append(rec)

    # --- Output 1: G0 share and Plan P7 negative mass per round (0..11) ---
    round_rows: List[dict] = []
    for (panel, kernel, method, r), recs in sorted(by_round.items()):
        mdup = (panel == 'VAL')
        # Aggregate per density unit first to avoid pseudoreplication
        units = [density_unit(x['shape'], mdup) for x in recs]
        _, u_g0 = st.aggregate_units([x['is_g0'] for x in recs], units, how='mean')
        _, u_area = st.aggregate_units([x['area'] for x in recs], units, how='mean')
        _, u_ent = st.aggregate_units([x['entropy'] for x in recs], units, how='mean')
        _, u_neg = st.aggregate_units([x['neg_mass'] for x in recs], units, how='mean')
        _, u_hd = st.aggregate_units([x['h_drop_per_m'] for x in recs], units, how='mean')
        _, u_ig = st.aggregate_units([x['ig_per_m'] for x in recs], units, how='mean')
        round_rows.append(dict(
            panel=panel, kernel=kernel, method=method, round=r,
            n_rounds=len(recs), n_units=len(u_g0),
            g0_frac_mean=float(np.mean(u_g0)),
            area_median=float(np.median(u_area)),
            entropy_median=float(np.median(u_ent)),
            neg_mass_mean=float(np.mean(u_neg)),
            neg_mass_median=float(np.median(u_neg)),
            neg_mass_p90=float(np.quantile([x['neg_mass'] for x in recs], 0.90)),
            h_drop_per_m_median=float(np.median(u_hd)),
            ig_per_m_median=float(np.median(u_ig)),
        ))
    _write_csv(out_dir / 'e311_g0_and_negmass_by_round.csv', round_rows)

    # --- Output 2: Stratified performance by target regime (G0 vs non-diffuse) & phase ---
    regime_filters = {
        'all_r0_11': lambda x: x['round'] < 12,
        'G0_diffuse': lambda x: x['round'] < 12 and x['is_g0'] >= 0.5,
        'G0_diffuse_r1_11': lambda x: 1 <= x['round'] < 12 and x['is_g0'] >= 0.5,
        'non_diffuse': lambda x: x['round'] < 12 and x['is_g0'] < 0.5,
        'early_r0_2': lambda x: 0 <= x['round'] <= 2,
        'mid_r3_6': lambda x: 3 <= x['round'] <= 6,
        'late_r7_11': lambda x: 7 <= x['round'] <= 11,
    }

    # Build per-(panel, kernel, method, regime) -> unit -> aggregated metrics
    unit_regime: Dict[tuple, Dict[str, dict]] = defaultdict(dict)
    perf_rows: List[dict] = []

    pkm_keys = sorted({(p, k, m) for (p, k, m, _s, _sd) in mission_rounds})
    for panel, kernel, method in pkm_keys:
        mdup = (panel == 'VAL')
        # Group missions by (shape, seed)
        m_items = [(s, sd, mission_rounds[(panel, kernel, method, s, sd)])
                   for (p, k, m, s, sd) in mission_rounds
                   if (p, k, m) == (panel, kernel, method)]
        for reg_name, pred in regime_filters.items():
            by_unit: Dict[str, List[dict]] = defaultdict(list)
            total_r_all = 0
            total_r_reg = 0
            for shape, _sd, rlist in m_items:
                u = density_unit(shape, mdup)
                r12 = [x for x in rlist if x['round'] < 12]
                total_r_all += len(r12)
                sel = [x for x in rlist if pred(x)]
                total_r_reg += len(sel)
                if sel:
                    by_unit[u].extend(sel)

            hd_vals, ig_vals, len_vals, neg_vals, einit_vals, eref_vals = [], [], [], [], [], []
            for u, sel in sorted(by_unit.items()):
                hd_u = float(np.mean([x['h_drop_per_m'] for x in sel]))
                ig_u = float(np.mean([x['ig_per_m'] for x in sel]))
                ln_u = float(np.mean([x['realized_len'] for x in sel]))
                ng_u = float(np.mean([x['neg_mass'] for x in sel]))
                ei_arr = [x['E_init_best'] for x in sel if math.isfinite(x['E_init_best'])]
                er_arr = [x['E_ref_best'] for x in sel if math.isfinite(x['E_ref_best'])]
                unit_regime[(panel, kernel, method, reg_name)][u] = dict(
                    h_drop_per_m=hd_u, ig_per_m=ig_u, realized_len=ln_u, neg_mass=ng_u
                )
                hd_vals.append(hd_u)
                ig_vals.append(ig_u)
                len_vals.append(ln_u)
                neg_vals.append(ng_u)
                if ei_arr:
                    einit_vals.append(float(np.mean(ei_arr)))
                if er_arr:
                    eref_vals.append(float(np.mean(er_arr)))

            hd_m, hd_lo, hd_hi = _boot_ci_median(np.array(hd_vals), seed=41, n_boot=n_boot)
            ig_m, ig_lo, ig_hi = _boot_ci_median(np.array(ig_vals), seed=43, n_boot=n_boot)
            perf_rows.append(dict(
                panel=panel, kernel=kernel, method=method, regime=reg_name,
                n_units=len(by_unit), n_rounds_regime=total_r_reg,
                share_of_r0_11=(total_r_reg / total_r_all) if total_r_all > 0 else float('nan'),
                h_drop_per_m_median=hd_m, h_drop_per_m_ci_lo=hd_lo, h_drop_per_m_ci_hi=hd_hi,
                ig_per_m_median=ig_m, ig_per_m_ci_lo=ig_lo, ig_per_m_ci_hi=ig_hi,
                realized_len_median=float(np.median(len_vals)) if len_vals else float('nan'),
                neg_mass_median=float(np.median(neg_vals)) if neg_vals else float('nan'),
                E_init_best_median=float(np.median(einit_vals)) if einit_vals else float('nan'),
                E_ref_best_median=float(np.median(eref_vals)) if eref_vals else float('nan'),
            ))
    _write_csv(out_dir / 'e311_regime_performance.csv', perf_rows)

    # --- Output 3: Paired contrasts by target regime & phase ---
    contrast_pairs = [
        ('dit630@0', 'dit630+A25'),
        ('old500@0', 'old500+A25'),
        ('dit630@0', 'lin+A100'),
        ('dit630+A25', 'lin+A100'),
        ('dit630@0', 'igreedy'),
        ('dit630+A25', 'igreedy'),
        ('dit630@0', 'lawn'),
    ]
    contrast_rows: List[dict] = []
    for panel in ('VAL', 'CONF25'):
        for kernel in ('ak', 'rbf'):
            for reg_name in ('G0_diffuse_r1_11', 'non_diffuse', 'early_r0_2', 'mid_r3_6', 'late_r7_11'):
                for m_a, m_b in contrast_pairs:
                    ua = unit_regime.get((panel, kernel, m_a, reg_name), {})
                    ub = unit_regime.get((panel, kernel, m_b, reg_name), {})
                    shared = sorted(set(ua) & set(ub))
                    if len(shared) < 5:
                        continue
                    for metric in ('h_drop_per_m', 'ig_per_m'):
                        diffs = np.array([ua[u][metric] - ub[u][metric] for u in shared], dtype=np.float64)
                        med, lo, hi = _boot_ci_median(diffs, seed=53, n_boot=n_boot)
                        w = st.wilcoxon_units(diffs)
                        contrast_rows.append(dict(
                            panel=panel, kernel=kernel, regime=reg_name,
                            method_a=m_a, method_b=m_b, metric=metric,
                            n_units=len(shared),
                            delta_median=med, ci_lo=lo, ci_hi=hi,
                            n_a_higher=int(np.sum(diffs > 0)),
                            n_b_higher=int(np.sum(diffs < 0)),
                            p_raw=w['p'],
                            small_n=w['small_n'],
                        ))
    _write_csv(out_dir / 'e311_regime_contrasts.csv', contrast_rows)

    return dict(
        n_missions_processed=n_missions_total,
        n_rounds_processed=n_rounds_total,
        n_round_rows=len(round_rows),
        n_perf_rows=len(perf_rows),
        n_contrast_rows=len(contrast_rows),
    )


# =============================================================================
# 5. Publication Figures (CLAUDE.md Visualization Aesthetics)
# =============================================================================

def _apply_style(ax) -> None:
    ax.set_facecolor('white')
    ax.grid(True, alpha=0.2, color='#888888')
    for sp in ax.spines.values():
        sp.set_color('#cccccc')
    ax.tick_params(colors='#555555', labelsize=8.5)
    ax.xaxis.label.set_color('#1A1A2E')
    ax.yaxis.label.set_color('#1A1A2E')
    ax.title.set_color('#1A1A2E')


def make_figures(out_dir: Path) -> List[str]:
    """Generate two 2x2 summary figures from the CSVs in ``out_dir``."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    created: List[str] = []

    # --- Figure 1: RQ2 P10 timing interpolation, RQ2.3 equivalence, P12 physical smoothness ---
    interp_p = out_dir / 'p10_interpolation_validation.csv'
    equiv_p = out_dir / 'rq2_naive_equivalence.csv'
    smooth_p = out_dir / 'rq2_smoothness_ratios.csv'
    abs_p = out_dir / 'rq2_smoothness_absolute.csv'

    if interp_p.is_file() and equiv_p.is_file() and smooth_p.is_file() and abs_p.is_file():
        interp = _read_csv(interp_p)
        equiv = _read_csv(equiv_p)
        srat = _read_csv(smooth_p)
        sabs = _read_csv(abs_p)

        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), facecolor='white')

        # (a) P10 interpolation validation across solvers (N=16, K=25, dit630 & ray)
        ax = axes[0, 0]
        _apply_style(ax)
        sols = ['adam', 'tsvec', 'sun']
        x = np.arange(len(sols))
        w = 0.25
        for idx, (model, lbl, col) in enumerate([
            ('proportional_500', 'Proportional K/500 (no setup)', '#C62828'),
            ('linear_0_500', 'Linear 0->500 (dit630, N=16)', '#00C853'),
            ('linear_0_500_ray', 'Linear 0->500 (ray, N=16)', '#1565C0'),
        ]):
            vals = []
            for s in sols:
                if model == 'linear_0_500_ray':
                    m = [r for r in interp if r['dataset'] == 'e2_2t_time_val' and r['solver'] == s
                         and int(r['pool']) == 16 and r['method'] == 'ray'
                         and r['interp_model'] == 'linear_0_500' and int(r['iterations']) == 25]
                else:
                    m = [r for r in interp if r['dataset'] == 'e2_2t_time_val' and r['solver'] == s
                         and int(r['pool']) == 16 and r['method'] == 'dit630'
                         and r['interp_model'] == model and int(r['iterations']) == 25]
                vals.append(100.0 * float(m[0]['abs_rel_err_median']) if m else 0.0)
            ax.bar(x + (idx - 1) * w, vals, width=w, label=lbl, color=col, alpha=0.88)
        ax.axhline(15.0, color='#1A1A2E', ls='--', lw=1.2, label='Plan P10 limit (15%)')
        ax.set_xticks(x)
        ax.set_xticklabels(['Adam', 'TSVEC', 'Sun'])
        ax.set_ylabel('Median |rel. time error| at K=25 (%)')
        ax.set_title('(a) Plan P10 Timing Interpolation Validation (N=16, K=25)')
        ax.legend(fontsize=7.5, frameon=True, facecolor='white')

        # (b) RQ2.3 3-way equivalence breakdown on CONF25 (dit630 vs tsp_fill & ray, E_arclen, N=16)
        ax = axes[0, 1]
        _apply_style(ax)
        bars = [
            ('S1\n(N=1)', 'none', 'S1', 1, 0, 'tsp_fill'),
            ('S1\n(N=16)', 'none', 'S1', 16, 0, 'tsp_fill'),
            ('A25\nvs tsp', 'adam', 'S3', 16, 25, 'tsp_fill'),
            ('A100\nvs tsp', 'adam', 'S3', 16, 100, 'tsp_fill'),
            ('A1000\nvs tsp', 'adam', 'S3', 16, 1000, 'tsp_fill'),
            ('A25\nvs ray', 'adam', 'S3', 16, 25, 'ray'),
            ('A100\nvs ray', 'adam', 'S3', 16, 100, 'ray'),
            ('A1000\nvs ray', 'adam', 'S3', 16, 1000, 'ray'),
        ]
        bx = np.arange(len(bars))
        f_l, f_e, f_n = [], [], []
        for _lbl, sol, stg, pl, it, bm_name in bars:
            m = [r for r in equiv if r['panel'] == 'CONF25' and r['solver'] == sol
                 and r['stage'] == stg and int(r['pool']) == pl and int(r['iterations']) == it
                 and r['network'] == 'dit630' and r['baseline'] == bm_name and r['metric'] == 'E_arclen']
            if m:
                f_l.append(100.0 * float(m[0]['frac_learned_better']))
                f_e.append(100.0 * float(m[0]['frac_equiv_10pct']))
                f_n.append(100.0 * float(m[0]['frac_naive_better']))
            else:
                f_l.append(0.0); f_e.append(0.0); f_n.append(0.0)
        ax.bar(bx, f_l, color='#00C853', alpha=0.9, label='dit630 >10% better')
        ax.bar(bx, f_e, bottom=f_l, color='#90A4AE', alpha=0.85, label='Equivalent (within +/-10%)')
        ax.bar(bx, f_n, bottom=np.array(f_l) + np.array(f_e), color='#1565C0', alpha=0.85, label='Baseline >10% better')
        ax.set_xticks(bx)
        ax.set_xticklabels([b[0] for b in bars], fontsize=7.5)
        ax.set_ylim(0, 105)
        ax.set_ylabel('Share of CONF25 densities (%)')
        ax.set_title('(b) Plan RQ2.3 Equivalence Breakdown (CONF25, E_arclen)')
        ax.legend(fontsize=7.5, frameon=True, facecolor='white', loc='lower right')

        # (c) P12 Constant-duration (T=1) vs Physical unit-speed (v=1) smoothness ratios (dit630 N=1, CONF25)
        ax = axes[1, 0]
        _apply_style(ax)
        metrics_plot = [
            ('jerk_constant', 'Jerk (T=1)'),
            ('jerk_phys', 'Jerk (v=1, /L^3)'),
            ('acc_constant', 'Accel (T=1)'),
            ('acc_phys', 'Accel (v=1, /L^2)'),
            ('curvature_p95', 'Curvature p95'),
            ('jerk_param', 'Jerk (param)'),
        ]
        mx = np.arange(len(metrics_plot))
        mw = 0.25
        for idx, (sol, iters, lbl, col) in enumerate([
            ('adam', 1000, 'Adam (1000)', '#00C853'),
            ('tsvec', 1000, 'TSVEC (1000)', '#1565C0'),
            ('sun', 600, 'Sun (600)', '#EF6C00'),
        ]):
            ests, lo_e, hi_e = [], [], []
            for m_key, _ in metrics_plot:
                r = [x for x in srat if x['panel'] == 'CONF25' and x['solver'] == sol
                     and int(x['pool']) == 1 and int(x['iterations']) == iters
                     and x['method'] == 'dit630' and x['metric'] == m_key]
                if r:
                    e = float(r[0]['estimate'])
                    ests.append(e)
                    lo_e.append(max(0.0, e - float(r[0]['ci_lo'])))
                    hi_e.append(max(0.0, float(r[0]['ci_hi']) - e))
                else:
                    ests.append(np.nan); lo_e.append(0.0); hi_e.append(0.0)
            ax.bar(mx + (idx - 1) * mw, ests, width=mw, yerr=[lo_e, hi_e],
                   capsize=2.5, color=col, alpha=0.88, label=lbl)
        ax.axhline(1.0, color='#1A1A2E', ls='--', lw=1.1)
        ax.set_xticks(mx)
        ax.set_xticklabels([m[1] for m in metrics_plot], fontsize=7.5, rotation=15)
        ax.set_ylabel('Paired ratio After / S1 (median, 95% CI)')
        ax.set_title('(c) Plan P12 Smoothness Scaling: T=1 vs. Physical v=1 (dit630 N=1, CONF25)')
        ax.legend(fontsize=7.5, frameon=True, facecolor='white')

        # (d) Boundary-hit rate across arms before (S1) and after Adam 1000 (CONF25, N=16)
        ax = axes[1, 1]
        _apply_style(ax)
        arms_p = ['dit630', 'unet630', 'old500', 'selfsup', 'tsp_fill', 'ray']
        ax_x = np.arange(len(arms_p))
        bw_bar = 0.25
        for idx, (sol, stg, it, lbl, col) in enumerate([
            ('none', 'S1', 0, 'S1 (raw projected)', '#78909C'),
            ('adam', 'S3', 100, 'Adam 100', '#00C853'),
            ('adam', 'S3', 1000, 'Adam 1000', '#1565C0'),
        ]):
            vals = []
            for arm in arms_p:
                r = [x for x in sabs if x['panel'] == 'CONF25' and x['solver'] == sol
                     and x['stage'] == stg and int(x['pool']) == 16 and int(x['iterations']) == it
                     and x['method'] == arm]
                vals.append(float(r[0]['boundary_mean']) if r else 0.0)
            ax.bar(ax_x + (idx - 1) * bw_bar, vals, width=bw_bar, color=col, alpha=0.88, label=lbl)
        ax.set_xticks(ax_x)
        ax.set_xticklabels(arms_p, fontsize=8)
        ax.set_ylabel('Mean boundary-hit points (<0.01 from edge)')
        ax.set_title('(d) Plan P12 Boundary Hits Before & After Refinement (CONF25, N=16)')
        ax.legend(fontsize=7.5, frameon=True, facecolor='white')

        fig.tight_layout()
        p1 = out_dir / 'fig_rq2_plan_gaps.png'
        fig.savefig(p1, dpi=180, facecolor='white')
        plt.close(fig)
        created.append(str(p1))

    # --- Figure 2: E3.11 Round Targets (G0), Plan P7 Negative Mass, Regime Performance ---
    rnd_p = out_dir / 'e311_g0_and_negmass_by_round.csv'
    perf_p = out_dir / 'e311_regime_performance.csv'
    if rnd_p.is_file() and perf_p.is_file():
        rrows = _read_csv(rnd_p)
        prows = _read_csv(perf_p)

        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), facecolor='white')
        rnds = np.arange(12)

        # (a) G0 diffuse share across rounds (CONF25, AK & RBF)
        ax = axes[0, 0]
        _apply_style(ax)
        for panel, ls in [('VAL', '--'), ('CONF25', '-')]:
            for kern, meth, col, lbl in [
                ('ak', 'dit630@0', '#00C853', f'{panel} AK dit630@0'),
                ('ak', 'dit630+A25', '#1565C0', f'{panel} AK dit630+A25'),
                ('rbf', 'dit630@0', '#EF6C00', f'{panel} RBF dit630@0'),
                ('rbf', 'lin+A100', '#6A1B9A', f'{panel} RBF lin+A100'),
            ]:
                sub = {int(x['round']): 100.0 * float(x['g0_frac_mean'])
                       for x in rrows if x['panel'] == panel and x['kernel'] == kern and x['method'] == meth}
                if sub:
                    ax.plot(rnds, [sub.get(r, np.nan) for r in rnds], ls=ls, marker='o', ms=3.5, lw=1.8, color=col, label=lbl)
        ax.set_xlabel('Mission round r')
        ax.set_ylabel('G0 diffuse-target share (%)')
        ax.set_title('(a) E3.11 Share of Diffuse Round Targets (area >= 50%)')
        ax.set_ylim(-3, 105)
        ax.legend(fontsize=7, ncol=2, frameon=True, facecolor='white')

        # (b) Plan P7 negative GP mean mass fraction across rounds (VAL & CONF25)
        ax = axes[0, 1]
        _apply_style(ax)
        for kern, meth, col, ls, lbl in [
            ('ak', 'dit630@0', '#00C853', '-', 'CONF25 AK dit630@0'),
            ('ak', 'igreedy', '#1565C0', '-', 'CONF25 AK igreedy'),
            ('rbf', 'dit630@0', '#EF6C00', '--', 'CONF25 RBF dit630@0'),
            ('rbf', 'igreedy', '#6A1B9A', '--', 'CONF25 RBF igreedy'),
            ('ak', 'lawn', '#444444', ':', 'CONF25 AK lawn'),
        ]:
            sub = {int(x['round']): 100.0 * float(x['neg_mass_median'])
                   for x in rrows if x['panel'] == 'CONF25' and x['kernel'] == kern and x['method'] == meth}
            if sub:
                ax.plot(rnds, [sub.get(r, np.nan) for r in rnds], ls=ls, marker='s', ms=3.5, lw=1.8, color=col, label=lbl)
        ax.set_xlabel('Mission round r (after round update)')
        ax.set_ylabel('Clipped negative GP mean mass (%)')
        ax.set_title('(b) Plan P7 Negative Posterior Mean Mass Fraction (CONF25)')
        ax.legend(fontsize=7.5, frameon=True, facecolor='white')

        # (c) Diffuse (r=1..11) vs Non-Diffuse round Hellinger drop/m (CONF25 AK & RBF)
        ax = axes[1, 0]
        _apply_style(ax)
        meths_c = ['dit630@0', 'dit630+A25', 'old500@0', 'lin+A100', 'igreedy', 'lawn']
        cx = np.arange(len(meths_c))
        cw = 0.2
        for idx, (kern, reg, col, lbl) in enumerate([
            ('ak', 'G0_diffuse_r1_11', '#00C853', 'AK: G0 diffuse (r>=1)'),
            ('ak', 'non_diffuse', '#1565C0', 'AK: Non-diffuse'),
            ('rbf', 'G0_diffuse_r1_11', '#FFB300', 'RBF: G0 diffuse (r>=1)'),
            ('rbf', 'non_diffuse', '#8E24AA', 'RBF: Non-diffuse'),
        ]):
            vals = []
            for m in meths_c:
                r = [x for x in prows if x['panel'] == 'CONF25' and x['kernel'] == kern
                     and x['method'] == m and x['regime'] == reg]
                vals.append(1000.0 * float(r[0]['h_drop_per_m_median']) if r else np.nan)
            ax.bar(cx + (idx - 1.5) * cw, vals, width=cw, color=col, alpha=0.88, label=lbl)
        ax.axhline(0.0, color='#1A1A2E', lw=0.8)
        ax.set_xticks(cx)
        ax.set_xticklabels(meths_c, fontsize=7.5, rotation=15)
        ax.set_ylabel('Median Hellinger drop per metre (x 10^-3)')
        ax.set_title('(c) E3.11 Efficiency on Diffuse vs. Non-Diffuse Targets (CONF25)')
        ax.legend(fontsize=7.2, frameon=True, facecolor='white')

        # (d) Early (r0-2) vs Mid (r3-6) vs Late (r7-11) efficiency on CONF25 AK
        ax = axes[1, 1]
        _apply_style(ax)
        phases = [('early_r0_2', 'Early (r=0-2)', '#00C853'),
                  ('mid_r3_6', 'Mid (r=3-6)', '#1565C0'),
                  ('late_r7_11', 'Late (r=7-11)', '#78909C')]
        pw = 0.25
        for idx, (reg, lbl, col) in enumerate(phases):
            vals = []
            for m in meths_c:
                r = [x for x in prows if x['panel'] == 'CONF25' and x['kernel'] == 'ak'
                     and x['method'] == m and x['regime'] == reg]
                vals.append(1000.0 * float(r[0]['h_drop_per_m_median']) if r else np.nan)
            ax.bar(cx + (idx - 1) * pw, vals, width=pw, color=col, alpha=0.88, label=lbl)
        ax.axhline(0.0, color='#1A1A2E', lw=0.8)
        ax.set_xticks(cx)
        ax.set_xticklabels(meths_c, fontsize=7.5, rotation=15)
        ax.set_ylabel('Median Hellinger drop per metre (x 10^-3)')
        ax.set_title('(d) E3.11 Round-Phase Efficiency (CONF25, AK)')
        ax.legend(fontsize=7.5, frameon=True, facecolor='white')

        fig.tight_layout()
        p2 = out_dir / 'fig_e311_round_targets_and_negmass.png'
        fig.savefig(p2, dpi=180, facecolor='white')
        plt.close(fig)
        created.append(str(p2))

    return created


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Read-only CPU audit of remaining plan gaps (P10, RQ2.3, P12, E3.11).')
    ap.add_argument('stage', choices=('all', 'p10_timing', 'rq2_equiv', 'e311_targets', 'figures'),
                    help='Which analysis stage to run.')
    ap.add_argument('--base', type=Path, default=DEFAULT_BASE,
                    help='Base research directory containing runs/.')
    ap.add_argument('--out', type=Path, required=True,
                    help='Output directory (must not overwrite archived data).')
    ap.add_argument('--n_boot', type=int, default=10_000,
                    help='Bootstrap replicates for confidence intervals.')
    ap.add_argument('--max_missions', type=int, default=None,
                    help='Optional cap on missions per run for fast smoke tests.')
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    summary = {}
    if a.stage in ('all', 'p10_timing'):
        summary['p10_timing'] = run_p10_timing(a.base, a.out, n_boot=a.n_boot)
    if a.stage in ('all', 'rq2_equiv'):
        summary['rq2_equiv_and_smoothness'] = run_rq2_equiv_and_smoothness(a.base, a.out, n_boot=a.n_boot)
    if a.stage in ('all', 'e311_targets'):
        summary['e311_round_targets'] = run_e311_round_targets(
            a.base, a.out, n_boot=a.n_boot, max_missions_per_run=a.max_missions
        )
    if a.stage in ('all', 'figures'):
        summary['figures'] = make_figures(a.out)

    with (a.out / 'plan_gaps_summary.json').open('w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
