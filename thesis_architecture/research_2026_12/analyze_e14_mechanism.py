"""Mechanistic audit of E1.4: why Sun FM-Stein (+S60) escapes the active-sensing Goodhart trap.

Strictly read-only CPU analysis on the completed E1.1 (VAL) and E1.4 (VAL factorial &
multi-solver) missions. Reuses the exact definitions from:
  - analyze_raw_vs_refined_mechanism.py (sd_rel, mu_rel, cross_revisit_r04,
    within_self_overlap_r04, new_cov_r05_per_m, Rg, turning_per_m, E_ratio)
  - analyze_e1_spatial_mechanism.py (exact additive H^2 = H^2_fg + H^2_bg,
    observation geometry h_fill / d_truth / obs_fg_frac)
  - analyze_e1_truth.py (driven-path ergodicity E_truth(60) arc-length & point mean)
  - analyze_e1_rounds.py (equal-round K1@12 and equal-replanning K2 a(45) controls)
  - analyze_e1_info.py (sustained recovery in rounds RMRT90 at common horizon K=12)

Answers four mechanistic questions about the E1.4 multi-solver breakthrough:
  1. Do TSVEC (+T40/+U40) and Adam (+A25/+A100) share the exact same Goodhart mechanism
     (lower E_ref on imperfect phi_r -> lower sd_rel, more cross-round revisits, worse h_fill),
     and how does Sun FM-Stein (+S60) break out of it?
  2. How does Sun FM-Stein alter the additive H^2_fg / H^2_bg decomposition and covering
     radius h_fill compared to dit630@0, Fourier refiners, lin+S60, and igreedy?
  3. Does dit630+S60 break the H(60) vs. E_truth(60) Pareto frontier (achieving both top
     reconstruction AND strong true-density ergodicity)?
  4. On AK (where dit630+S60 drives shorter rounds: 4.39 vs. 4.88 m for igreedy and 4.93 m
     for lin+S60), do its advantages survive equal-round (RMRT90, K1@12) and equal-replan
     (K2 a(45)) controls?

Usage (CPU-only, strictly read-only on runs/):
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_e14_mechanism.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

_HERE = pathlib.Path(__file__).resolve().parent
_ARCH = _HERE.parent
_REPO = _ARCH.parent
for _p in (
    _HERE,
    _ARCH,
    _ARCH / 'evaluation_full_matrix',
    _ARCH / 'evaluation_full_matrix' / 'phase01_multisolver',
    _ARCH / 'exploration',
    _ARCH / 'exploration' / 'common',
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import solver_adapters as sa  # noqa: E402
from research_2026_12 import analyze_e1_info as e1i  # noqa: E402
from research_2026_12 import analyze_e1_rounds as e1r  # noqa: E402
from research_2026_12 import analyze_e1_spatial_mechanism as e1sm  # noqa: E402
from research_2026_12 import analyze_e1_stats as e1s  # noqa: E402
from research_2026_12 import analyze_e1_truth as e1t  # noqa: E402
from research_2026_12 import analyze_raw_vs_refined_mechanism as raw_mech  # noqa: E402
from research_2026_12 import stats  # noqa: E402

DEFAULT_BASE_RUN = 'e1_1_main_val'
DEFAULT_EXT_RUN = 'e1_4_factorial_val'
DEFAULT_HREF_RUN = 'e1_0_href_val'
DEFAULT_OUT = _REPO / 'Kontext' / '2026-12-19_autonome_forschung' / 'e1_4_factorial' / 'mechanism'

BASE_METHODS = (
    'dit630@0', 'dit630+A25',
    'unet630@0', 'unet630+A25',
    'old500@0', 'old500+A25',
    'lin+A100', 'igreedy', 'lawn',
)
EXT_METHODS = (
    'lin@0', 'lin+A25',
    'dit630+A100', 'unet630+A100', 'old500+A100',
    'lin+T40', 'dit630+T40',
    'lin+U40', 'dit630+U40',
    'lin+S60', 'dit630+S60',
)
ALL_METHODS = (
    'dit630@0', 'dit630+A25', 'dit630+A100', 'dit630+T40', 'dit630+U40', 'dit630+S60',
    'unet630@0', 'unet630+A25', 'unet630+A100',
    'old500@0', 'old500+A25', 'old500+A100',
    'lin@0', 'lin+A25', 'lin+A100', 'lin+T40', 'lin+U40', 'lin+S60',
    'igreedy', 'lawn',
)
TRAJ_METHODS = (
    'dit630@0', 'dit630+A25', 'dit630+A100', 'dit630+T40', 'dit630+S60',
    'lin+S60', 'igreedy', 'lawn',
)
KERNELS = ('rbf', 'ak')

MECH_CONTRAST_PAIRS = (
    ('dit630+S60', 'dit630@0'),
    ('dit630+S60', 'dit630+A25'),
    ('dit630+S60', 'dit630+A100'),
    ('dit630+S60', 'dit630+T40'),
    ('dit630+S60', 'dit630+U40'),
    ('dit630+S60', 'lin+S60'),
    ('dit630+S60', 'igreedy'),
    ('dit630+S60', 'lawn'),
    ('lin+S60', 'lin@0'),
    ('lin+S60', 'lin+A100'),
    ('lin+S60', 'igreedy'),
    ('dit630+A100', 'dit630@0'),
    ('dit630+T40', 'dit630@0'),
    ('dit630+U40', 'dit630@0'),
)

ROUND_CONTROL_PAIRS = (
    ('dit630+S60', 'dit630@0'),
    ('dit630+S60', 'lin+S60'),
    ('dit630+S60', 'igreedy'),
    ('dit630+S60', 'dit630+A100'),
    ('dit630+S60', 'dit630+T40'),
    ('dit630+S60', 'dit630+U40'),
    ('lin+S60', 'lin+A100'),
    ('dit630+A100', 'dit630@0'),
    ('dit630+T40', 'dit630@0'),
)

SUMMARY_METRICS = (
    'RMDT90', 'RMRT90', 'rec90_r12', 'H_mean', 'H_60', 'H_r12',
    'Earc_60', 'Epar_60',
    'sd_rel', 'mu_rel', 'cross_revisit_r04', 'within_self_overlap_r04',
    'new_cov_r05_per_m', 'Rg', 'turning_per_m', 'E_ratio', 'ig_per_m',
    'round_len_r12', 'H2_fg_end', 'H2_bg_end', 'bg_share_end', 'bg_false_mass_end',
    'cap30_end', 'h_fill_60', 'd95_60', 'h_fill_fg_60', 'd_truth_60', 'obs_fg_frac_60',
    't_plan_clean',
)

CONTRAST_METRICS = (
    ('RMDT90', False),
    ('RMRT90', False),
    ('H_60', False),
    ('H_r12', False),
    ('log_Earc_60', True),
    ('sd_rel', False),
    ('mu_rel', False),
    ('cross_revisit_r04', False),
    ('within_self_overlap_r04', False),
    ('new_cov_r05_per_m', False),
    ('Rg', False),
    ('turning_per_m', False),
    ('E_ratio', False),
    ('ig_per_m', False),
    ('H2_fg_end', False),
    ('H2_bg_end', False),
    ('bg_false_mass_end', False),
    ('h_fill_60', False),
    ('d_truth_60', False),
    ('obs_fg_frac_60', False),
)


def _fast_median_ci(vals: np.ndarray, n_boot: int = 10_000, seed: int = 0,
                    alpha: float = 0.05) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    meds = np.median(arr[idx], axis=1)
    lo, hi = np.quantile(meds, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(np.median(arr)), float(lo), float(hi)


def _unit_summary(values_by_key: Dict[Tuple[str, int], float], duplicates: dict,
                  n_boot: int, seed: int) -> dict:
    clean = {k: float(v) for k, v in values_by_key.items() if v is not None and math.isfinite(float(v))}
    if not clean:
        return dict(n_missions=0, n_units=0, median=math.nan, mean=math.nan,
                    ci_lo=math.nan, ci_hi=math.nan)
    units, arr, _ = e1s.two_step_unit_means(clean, duplicates)
    med, lo, hi = _fast_median_ci(arr, n_boot=n_boot, seed=seed)
    return dict(n_missions=len(clean), n_units=len(units), median=med,
                mean=float(np.mean(arr)), ci_lo=lo, ci_hi=hi)


def _paired_summary(vals_a: Dict[Tuple[str, int], float], vals_b: Dict[Tuple[str, int], float],
                    duplicates: dict, n_boot: int, seed: int, is_log: bool = False) -> dict:
    ca = {k: float(v) for k, v in vals_a.items() if v is not None and math.isfinite(float(v))}
    cb = {k: float(v) for k, v in vals_b.items() if v is not None and math.isfinite(float(v))}
    shared = sorted(set(ca) & set(cb))
    if not shared:
        out = dict(n_pairs=0, n_units=0, median_diff=math.nan, ci_lo=math.nan,
                   ci_hi=math.nan, p_wilcoxon=math.nan, frac_neg=math.nan, frac_pos=math.nan)
        if is_log:
            out.update(factor=math.nan, factor_lo=math.nan, factor_hi=math.nan)
        return out
    units, diffs = e1s.paired_unit_diffs({k: ca[k] for k in shared}, {k: cb[k] for k in shared}, duplicates)
    med, lo, hi = _fast_median_ci(diffs, n_boot=n_boot, seed=seed)
    w = stats.wilcoxon_units(diffs)
    out = dict(
        n_pairs=len(shared),
        n_units=len(units),
        median_diff=med,
        ci_lo=lo,
        ci_hi=hi,
        p_wilcoxon=float(w['p']),
        frac_neg=float(np.mean(diffs < 0.0)),
        frac_pos=float(np.mean(diffs > 0.0)),
    )
    if is_log:
        out.update(factor=math.exp(med), factor_lo=math.exp(lo), factor_hi=math.exp(hi))
    return out


def _index_rounds_info(rows: List[dict]) -> Dict[Tuple[str, str, str, int], Dict[int, dict]]:
    idx: Dict[Tuple[str, str, str, int], Dict[int, dict]] = defaultdict(dict)
    for r in rows:
        key = (r['kernel'], r['method'], r['shape'], int(r['seed']))
        idx[key][int(r['round'])] = r
    return idx


def _load_href(href_run: str, runs_root: pathlib.Path) -> Dict[Tuple[str, str], Tuple[float, float]]:
    path = runs_root / href_run / 'h_ref.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    out = {}
    for kernel, shapes in data.items():
        if not isinstance(shapes, dict):
            continue
        for shape, entry in shapes.items():
            if isinstance(entry, dict) and 'H0' in entry and 'H_ref' in entry:
                out[(kernel, shape)] = (float(entry['H0']), float(entry['H_ref']))
    return out


def compute_mission_mechanism(
    npz_path: pathlib.Path,
    mission_row: dict,
    rounds_lookup: Dict[int, dict],
    truth_info: dict,
    target_coeffs: Tuple[np.ndarray, np.ndarray, np.ndarray],
    spec: dict,
    h0_href: Tuple[float, float],
    k_max: int = 12,
    d_max: float = 60.0,
) -> Tuple[dict, List[dict]]:
    """Compute all mechanistic, geometric, spectral, E_truth, and round-recovery fields for one mission."""
    round_rows = raw_mech.compute_round_metrics_from_npz(npz_path, rounds_lookup, max_round=k_max - 1)

    with np.load(npz_path, allow_pickle=True) as z:
        obs_xy = np.asarray(z['obs_xy'], dtype=np.float64)
        obs_cum_dist = np.asarray(z['obs_cum_dist'], dtype=np.float64)
        path_xy = np.asarray(z['path_xy'], dtype=np.float64)
        mu = np.asarray(z['mu'], dtype=np.float64)
        cum_dist = np.asarray(z['cum_dist'], dtype=np.float64)

    def _mean_finite(key: str) -> float:
        vals = [r[key] for r in round_rows if r.get(key) is not None and math.isfinite(float(r[key]))]
        return float(np.mean(vals)) if vals else math.nan

    # Round-based recovery (RMRT90, common horizon k_max = 12)
    h_series = [h0_href[0]] + [float(rounds_lookup[r]['hellinger_end']) for r in sorted(rounds_lookup)]
    if len(h_series) >= k_max + 1:
        ev90, rmrt90, _ = e1i.round_recovery(h_series, h0_href[0], h0_href[1], 0.90, k_max)
        h_r12 = float(h_series[k_max])
    else:
        ev90, rmrt90, h_r12 = False, float(k_max), float(h_series[-1])

    # Spatial H^2 decomposition at round 12 and at final round (first round >= d_max or last)
    r_idx_60 = int(np.searchsorted(cum_dist, d_max - 1e-6, side='left'))
    r_idx_60 = min(r_idx_60, mu.shape[0] - 2)
    dec_end = e1sm.decompose_belief(mu[r_idx_60 + 1], truth_info['truth'], truth_info['fg'], spec)

    # Exact observation geometry at D = 60
    geom60 = e1sm.observation_geometry(
        obs_xy, obs_cum_dist, spec['xy'], truth_info['prob'], truth_info['fg'], d_max
    )

    # Exact driven-path ergodicity at D = 60 (arc-length and point-mean)
    px60 = e1t.prefix(path_xy, d_max)
    if px60 is not None:
        earc_60 = float(sa.ergodic_arclen_batch(px60[None], *target_coeffs)[0])
        epar_60 = float(sa.ergodic_param_batch(px60[None], *target_coeffs)[0])
    else:
        earc_60 = math.nan
        epar_60 = math.nan

    # Distance-based recovery and clean planning time
    rmdt90 = float(mission_row['RMDT90']) if 'RMDT90' in mission_row else e1s.rmdt_value('90', d_max)(mission_row)
    h_mean = float(mission_row['H_mean']) if ('H_mean' in mission_row and str(mission_row['H_mean']) != '') else math.nan
    h_60_str = mission_row.get('H_60', '')
    h_60 = float(h_60_str) if (h_60_str not in ('', None)) else math.nan
    contended = str(mission_row.get('contended', 'False')).strip().lower() == 'true'
    t_plan_vals = [float(rounds_lookup[r]['t_plan']) for r in sorted(rounds_lookup) if 't_plan' in rounds_lookup[r]]
    t_plan_clean = float(np.median(t_plan_vals)) if (t_plan_vals and not contended) else math.nan

    # Round-12 mean realized length
    round_len_r12 = _mean_finite('realized_len')

    rec = dict(
        kernel=mission_row['kernel'],
        method=mission_row['method'],
        shape=mission_row['shape'],
        seed=int(mission_row['seed']),
        RMDT90=rmdt90,
        RMRT90=float(rmrt90),
        rec90_r12=1.0 if ev90 else 0.0,
        H_mean=h_mean,
        H_60=h_60,
        H_r12=h_r12,
        Earc_60=earc_60,
        Epar_60=epar_60,
        log_Earc_60=math.log(earc_60) if (math.isfinite(earc_60) and earc_60 > 0.0) else math.nan,
        sd_rel=_mean_finite('sd_rel'),
        mu_rel=_mean_finite('mu_rel'),
        cross_revisit_r04=_mean_finite('cross_revisit_r04'),
        within_self_overlap_r04=_mean_finite('within_self_overlap_r04'),
        new_cov_r05_per_m=_mean_finite('new_cov_r05_per_m'),
        Rg=_mean_finite('radius_of_gyration'),
        turning_per_m=_mean_finite('turning_per_m'),
        E_ratio=_mean_finite('E_target_ratio'),
        ig_per_m=_mean_finite('info_gain_per_m'),
        round_len_r12=round_len_r12,
        H2_fg_end=dec_end['h2_fg'],
        H2_bg_end=dec_end['h2_bg'],
        bg_share_end=dec_end['bg_error_share'],
        bg_false_mass_end=dec_end['bg_false_mass'],
        cap30_end=dec_end['captured_mass_top30'],
        h_fill_60=geom60['h_fill'],
        d95_60=geom60['d95'],
        h_fill_fg_60=geom60['h_fill_fg'],
        d_truth_60=geom60['d_truth'],
        obs_fg_frac_60=geom60['obs_fg_frac'],
        t_plan_clean=t_plan_clean,
    )
    return rec, round_rows


def compute_round_controls(
    rounds_rows: List[dict],
    horizon_rows: List[dict],
    pairs: Sequence[Tuple[str, str]],
    duplicates: dict,
    n_boot: int,
) -> List[dict]:
    """Compute K1@12 (equal rounds) and K2 a(45) (equal replans at D=45) for arbitrary method pairs."""
    tabs = e1r.round_table(rounds_rows)
    hv = e1r.horizon_values(horizon_rows, horizons=(45,))
    out: List[dict] = []
    for kernel in KERNELS:
        for a, b in pairs:
            ka = {(s, sd) for (k, m, s, sd) in tabs if k == kernel and m == a}
            kb = {(s, sd) for (k, m, s, sd) in tabs if k == kernel and m == b}
            shared = sorted(ka & kb)
            if not shared:
                continue

            # K1 at round 12
            ha, hb, da, db = {}, {}, {}, {}
            carried_a = carried_b = 0
            for s, sd in shared:
                h1, d1, c1 = e1r.h_after_round(tabs[(kernel, a, s, sd)], 12)
                h2, d2, c2 = e1r.h_after_round(tabs[(kernel, b, s, sd)], 12)
                ha[(s, sd)], hb[(s, sd)] = h1, h2
                da[(s, sd)], db[(s, sd)] = d1, d2
                carried_a += int(c1)
                carried_b += int(c2)
            k1_h = e1r._contrast(ha, hb, duplicates, n_boot)
            k1_d = e1r._contrast(da, db, duplicates, n_boot)

            # K2 at D = 45 (equal replanning count intercept + matched subset)
            reg_pairs = []
            ma, mb = {}, {}
            for s, sd in shared:
                if (kernel, a, s, sd, 45.0) not in hv or (kernel, b, s, sd, 45.0) not in hv:
                    continue
                na = e1r.completed_rounds(tabs[(kernel, a, s, sd)], 45.0)
                nb = e1r.completed_rounds(tabs[(kernel, b, s, sd)], 45.0)
                va = hv[(kernel, a, s, sd, 45.0)]
                vb = hv[(kernel, b, s, sd, 45.0)]
                reg_pairs.append((s, sd, float(na - nb), float(va - vb)))
                if na == nb:
                    ma[(s, sd)], mb[(s, sd)] = va, vb
            k2_reg = e1r.regression_control(reg_pairs, duplicates, n_boot, seed=7)
            k2_mat = e1r._contrast(ma, mb, duplicates, n_boot) if ma else dict(
                n_pairs=0, n_units=0, median_diff=math.nan, ci_lo=math.nan, ci_hi=math.nan, p=math.nan
            )

            out.append(dict(
                kernel=kernel,
                method_a=a,
                method_b=b,
                n_pairs=len(shared),
                n_units=k1_h['n_units'],
                k1_dH_med=k1_h['median_diff'],
                k1_dH_lo=k1_h['ci_lo'],
                k1_dH_hi=k1_h['ci_hi'],
                k1_dH_p=k1_h['p'],
                k1_frac_a_better=k1_h['frac_raw_better'],
                k1_dDist_med=k1_d['median_diff'],
                k1_dDist_lo=k1_d['ci_lo'],
                k1_dDist_hi=k1_d['ci_hi'],
                k1_carried=carried_a + carried_b,
                k2_a45=k2_reg['a'],
                k2_a45_lo=k2_reg['a_lo'],
                k2_a45_hi=k2_reg['a_hi'],
                k2_a45_p=k2_reg['p_boot'],
                k2_dn_mean=k2_reg['dn_mean'],
                k2_frac_matched=k2_reg['frac_dn_zero'],
                k2_matched_n_pairs=k2_mat['n_pairs'],
                k2_matched_dH_med=k2_mat['median_diff'],
                k2_matched_p=k2_mat['p'],
            ))
    return out


def make_figure(
    summary_rows: List[dict],
    traj_rows: List[dict],
    out_path: pathlib.Path,
) -> pathlib.Path:
    """Create 2x2 publication figure in CLAUDE.md aesthetics illustrating the Sun FM-Stein mechanism."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'axes.edgecolor': '#cccccc',
        'axes.labelcolor': '#1A1A2E',
        'xtick.color': '#555555',
        'ytick.color': '#555555',
        'text.color': '#1A1A2E',
        'grid.color': '#888888',
        'grid.alpha': 0.2,
    })

    by_km = {(r['kernel'], r['method']): r for r in summary_rows}

    COLORS = {
        'dit630@0': '#00C853',
        'dit630+A25': '#F57C00',
        'dit630+A100': '#D84315',
        'dit630+T40': '#8E24AA',
        'dit630+U40': '#BA68C8',
        'dit630+S60': '#1565C0',
        'lin+S60': '#42A5F5',
        'lin+A100': '#9E9E9E',
        'igreedy': '#1A1A2E',
        'lawn': '#795548',
    }
    LABELS = {
        'dit630@0': 'dit630@0',
        'dit630+A25': 'dit630+A25',
        'dit630+A100': 'dit630+A100',
        'dit630+T40': 'dit630+T40 (TSVEC)',
        'dit630+U40': 'dit630+U40',
        'dit630+S60': 'dit630+S60 (Sun)',
        'lin+S60': 'lin+S60 (Sun)',
        'lin+A100': 'lin+A100',
        'igreedy': 'igreedy',
        'lawn': 'lawn',
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4), dpi=180)
    fig.patch.set_facecolor('white')

    # --- Panel (a): Goodhart trap vs Sun escape (sd_rel vs cross_revisit_r04, RBF & AK) ---
    ax = axes[0, 0]
    plot_methods_a = ['dit630@0', 'dit630+A25', 'dit630+A100', 'dit630+T40', 'dit630+S60', 'lin+S60', 'igreedy']
    offsets_a = {
        ('ak', 'dit630+S60'): (-52, -16),
        ('ak', 'igreedy'): (8, -4),
        ('ak', 'lin+S60'): (-58, -4),
        ('ak', 'dit630@0'): (8, 5),
        ('ak', 'dit630+A25'): (-10, 9),
        ('ak', 'dit630+T40'): (-56, -4),
        ('ak', 'dit630+A100'): (-32, -14),
        ('rbf', 'dit630+S60'): (8, 5),
        ('rbf', 'igreedy'): (8, 3),
        ('rbf', 'lin+S60'): (-32, -14),
        ('rbf', 'dit630@0'): (8, 2),
        ('rbf', 'dit630+T40'): (-48, 7),
        ('rbf', 'dit630+A25'): (-16, 10),
        ('rbf', 'dit630+A100'): (-42, -13),
    }
    for k, marker, ms in (('rbf', 'o', 78), ('ak', 'D', 72)):
        for m in plot_methods_a:
            r = by_km.get((k, m))
            if not r:
                continue
            x = float(r['cross_revisit_r04_med']) * 100.0
            y = float(r['sd_rel_med'])
            ax.scatter(x, y, s=ms, marker=marker, color=COLORS[m], edgecolors='#1A1A2E',
                       linewidths=0.9 if m == 'dit630+S60' else 0.5, zorder=4)
            ox, oy = offsets_a.get((k, m), (7, 4))
            short = m.replace('dit630', 'd')
            ax.annotate(f'{short} ({k.upper()})', (x, y), xytext=(ox, oy),
                        textcoords='offset points', fontsize=7.4, color='#1A1A2E', zorder=5)
    # Arrows from dit630@0 to dit630+A100 (Goodhart) and dit630+S60 (Sun) on RBF & AK
    for k in ('rbf', 'ak'):
        r0 = by_km[(k, 'dit630@0')]
        ra = by_km[(k, 'dit630+A100')]
        rs = by_km[(k, 'dit630+S60')]
        ax.annotate('', xy=(float(ra['cross_revisit_r04_med']) * 100, float(ra['sd_rel_med'])),
                    xytext=(float(r0['cross_revisit_r04_med']) * 100, float(r0['sd_rel_med'])),
                    arrowprops=dict(arrowstyle='->', color='#D84315', lw=1.4, ls='--', alpha=0.85), zorder=3)
        ax.annotate('', xy=(float(rs['cross_revisit_r04_med']) * 100, float(rs['sd_rel_med'])),
                    xytext=(float(r0['cross_revisit_r04_med']) * 100, float(r0['sd_rel_med'])),
                    arrowprops=dict(arrowstyle='->', color='#1565C0', lw=1.7, alpha=0.92), zorder=3)
    ax.axhline(1.0, color='#888888', lw=0.8, ls=':', alpha=0.7)
    ax.set_xlim(70.1, 78.4)
    ax.set_ylim(0.61, 1.26)
    ax.set_xlabel('Cross-round revisit fraction (r <= 0.04) [%]', fontsize=9.5)
    ax.set_ylabel('Relative sampled GP uncertainty (sd_rel)', fontsize=9.5)
    ax.set_title('(a) Goodhart collapse (Adam/TSVEC) vs. Sun FM-Stein escape', fontsize=10.5, fontweight='bold')
    ax.grid(True, alpha=0.2)

    # --- Panel (b): Spatial covering radius h_fill(60) across solvers ---
    ax = axes[0, 1]
    bar_methods = ['igreedy', 'dit630+S60', 'lin+S60', 'dit630@0', 'dit630+A25', 'dit630+A100', 'dit630+T40', 'lawn']
    x_pos = np.arange(len(bar_methods))
    w = 0.36
    rbf_vals = [float(by_km[('rbf', m)]['h_fill_60_med']) for m in bar_methods]
    ak_vals = [float(by_km[('ak', m)]['h_fill_60_med']) for m in bar_methods]
    rbf_err = [[float(by_km[('rbf', m)]['h_fill_60_med']) - float(by_km[('rbf', m)]['h_fill_60_lo']) for m in bar_methods],
               [float(by_km[('rbf', m)]['h_fill_60_hi']) - float(by_km[('rbf', m)]['h_fill_60_med']) for m in bar_methods]]
    ak_err = [[float(by_km[('ak', m)]['h_fill_60_med']) - float(by_km[('ak', m)]['h_fill_60_lo']) for m in bar_methods],
              [float(by_km[('ak', m)]['h_fill_60_hi']) - float(by_km[('ak', m)]['h_fill_60_med']) for m in bar_methods]]
    ax.bar(x_pos - w / 2, rbf_vals, width=w, yerr=rbf_err, capsize=2.5, color='#1565C0', alpha=0.85, label='RBF')
    ax.bar(x_pos + w / 2, ak_vals, width=w, yerr=ak_err, capsize=2.5, color='#00C853', alpha=0.85, label='AK')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([m.replace('dit630', 'd630') for m in bar_methods], rotation=28, ha='right', fontsize=8.5)
    ax.set_ylabel('Global covering radius h_fill at D = 60 (lower = better)', fontsize=9.5)
    ax.set_title('(b) Domain covering radius h_fill(60) by solver regime', fontsize=10.5, fontweight='bold')
    ax.legend(frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8.5, loc='upper left')
    ax.grid(True, axis='y', alpha=0.2)

    # --- Panel (c): Pareto trade-off RMDT90 vs E_truth(60) ---
    ax = axes[1, 0]
    pareto_methods = ['dit630+S60', 'lin+S60', 'dit630@0', 'dit630+A25', 'dit630+A100', 'dit630+T40', 'lin+A100', 'igreedy', 'lawn']
    offsets_c = {
        ('ak', 'dit630+S60'): (10, -4),
        ('ak', 'lin+S60'): (10, -4),
        ('ak', 'dit630@0'): (8, -2),
        ('ak', 'lin+A100'): (8, -9),
        ('ak', 'igreedy'): (8, -4),
        ('ak', 'lawn'): (8, -3),
        ('rbf', 'dit630+S60'): (10, -3),
        ('rbf', 'lin+S60'): (10, -4),
        ('rbf', 'dit630@0'): (8, 3),
        ('rbf', 'igreedy'): (-56, -12),
        ('rbf', 'lawn'): (7, -10),
        ('rbf', 'lin+A100'): (-18, -14),
    }
    for k, marker, alpha in (('rbf', 'o', 0.85), ('ak', 'D', 0.92)):
        for m in pareto_methods:
            r = by_km.get((k, m))
            if not r:
                continue
            ex = float(r['Earc_60_med'])
            ry = float(r['RMDT90_med'])
            tp = float(r['t_plan_clean_med'])
            sz = 55 + 42 * math.sqrt(max(tp, 0.01))
            ax.scatter(ex, ry, s=sz, marker=marker, color=COLORS[m], alpha=alpha,
                       edgecolors='#1A1A2E', linewidths=0.9 if m == 'dit630+S60' else 0.5, zorder=4)
            if m in ('dit630+A25', 'dit630+A100', 'dit630+T40'):
                continue
            ox, oy = offsets_c.get((k, m), (7, 4))
            ax.annotate(f'{m.replace("dit630", "d")} ({k.upper()})', (ex, ry),
                        xytext=(ox, oy), textcoords='offset points', fontsize=7.4, color='#1A1A2E', zorder=5)
    ax.annotate('AK d+A25/A100/T40\n(RMDT90 = 47.0-48.0)', xy=(4.5, 47.6), xytext=(7.8, 46.2),
                fontsize=7.3, color='#D84315',
                arrowprops=dict(arrowstyle='->', color='#D84315', lw=0.9))
    ax.annotate('RBF Adam/TSVEC\n(RMDT90 = 60 ceiling)', xy=(9.5, 60.0), xytext=(14.0, 55.2),
                fontsize=7.3, color='#8E24AA',
                arrowprops=dict(arrowstyle='->', color='#8E24AA', lw=0.9))
    ax.set_xlim(2.5, 24.8)
    ax.set_ylim(28.0, 62.2)
    ax.set_xlabel('Driven-path ergodicity E_truth(60) [arc-length, lower = better]', fontsize=9.5)
    ax.set_ylabel('Sustained recovery distance RMDT90 [m, lower = better]', fontsize=9.5)
    ax.set_title('(c) Joint Pareto front: reconstruction vs. ergodicity (size ~ sqrt(t_plan))', fontsize=10.5, fontweight='bold')
    ax.grid(True, alpha=0.2)

    # --- Panel (d): Equal-round H(r) curves (r = 1..12) on AK & RBF ---
    ax = axes[1, 1]
    curve_methods = ['dit630+S60', 'lin+S60', 'dit630@0', 'dit630+A100', 'dit630+T40', 'igreedy']
    traj_idx = defaultdict(list)
    for tr in traj_rows:
        traj_idx[(tr['kernel'], tr['method'])].append((int(tr['round']) + 1, float(tr['H_end_med'])))
    for k, ls in (('ak', '-'), ('rbf', '--')):
        for m in curve_methods:
            pts = sorted(traj_idx.get((k, m), []))
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            lw = 2.4 if m == 'dit630+S60' else (2.0 if m in ('dit630@0', 'igreedy') else 1.4)
            lbl = f'{LABELS[m]} ({k.upper()})' if k == 'ak' else None
            ax.plot(xs, ys, linestyle=ls, color=COLORS[m], lw=lw, alpha=0.92, label=lbl)
    ax.set_xlabel('Completed planning round k (solid = AK, dashed = RBF)', fontsize=9.5)
    ax.set_ylabel('Median Hellinger error H(k) at round end', fontsize=9.5)
    ax.set_title('(d) Equal-round learning curves H(k), k = 1..12', fontsize=10.5, fontweight='bold')
    ax.set_xticks(range(1, 13))
    ax.legend(frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=7.8, loc='upper right', ncol=2)
    ax.grid(True, alpha=0.2)

    for a in axes.ravel():
        for sp in a.spines.values():
            sp.set_color('#cccccc')

    fig.suptitle('E1.4 Mechanism: Why Sun FM-Stein (+S60) Escapes the Active-Sensing Goodhart Trap (VAL, 24 Densities)',
                 fontsize=12.0, fontweight='bold', color='#1A1A2E', y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return out_path


def run_analysis(
    base_run: str = DEFAULT_BASE_RUN,
    ext_run: str = DEFAULT_EXT_RUN,
    href_run: str = DEFAULT_HREF_RUN,
    out_dir: pathlib.Path = DEFAULT_OUT,
    runs_root: pathlib.Path = e1s.RUNS_ROOT,
    methods_base: Sequence[str] = BASE_METHODS,
    methods_ext: Sequence[str] = EXT_METHODS,
    shapes_filter: Sequence[str] | None = None,
    n_boot: int = 10_000,
    make_plot: bool = True,
) -> dict:
    """Run the full read-only E1.4 mechanistic analysis and write CSVs, JSON, and figure."""
    from research_2026_12 import run_blind_missions as rbm

    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dup = e1s.DEFAULT_DUPLICATES

    base_dir = runs_root / base_run
    ext_dir = runs_root / ext_run
    cfg_base = json.loads((base_dir / 'manifest.json').read_text(encoding='utf-8'))['identity']['config']
    truth_res = int(cfg_base['sensor']['truth_res'])

    truths = e1sm.load_panel_truths('VAL')
    spec = e1sm.make_spectral_basis(e1sm.GRID_RES)
    href_map = _load_href(href_run, runs_root)

    # Exact K=10 Fourier target coefficients matching analyze_e1_truth.py (sa.compute_phi_k at truth_res)
    coeffs_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        sh: sa.compute_phi_k(tr) for sh, tr in rbm.load_shape_set('VAL', None, truth_res)
    }

    shape_set_filter = set(shapes_filter) if shapes_filter is not None else None
    def _keep(r: dict, mset: set) -> bool:
        return (r['method'] in mset) and (shape_set_filter is None or r['shape'] in shape_set_filter)

    # Load base and extension tables
    mb_set, me_set = set(methods_base), set(methods_ext)
    base_missions = [r for r in e1s.read_csv(base_dir / 'analysis' / 'missions.csv') if _keep(r, mb_set)]
    ext_missions = [r for r in e1s.read_csv(ext_dir / 'analysis' / 'missions.csv') if _keep(r, me_set)]
    base_rounds = [r for r in e1s.read_csv(base_dir / 'analysis' / 'rounds_info.csv') if _keep(r, mb_set)]
    ext_rounds = [r for r in e1s.read_csv(ext_dir / 'analysis' / 'rounds_info.csv') if _keep(r, me_set)]
    base_horizons_all = [r for r in e1s.read_csv(base_dir / 'analysis' / 'horizons.csv') if _keep(r, mb_set)]
    ext_horizons_all = [r for r in e1s.read_csv(ext_dir / 'analysis' / 'horizons.csv') if _keep(r, me_set)]
    all_horizons_all = base_horizons_all + ext_horizons_all
    all_horizons_45 = [r for r in all_horizons_all if int(round(float(r['D']))) == 45]

    # Compute H_mean over D = 0..60 (same definition as analyze_e1_factorial)
    h_by_key: Dict[Tuple[str, str, str, int], List[float]] = defaultdict(list)
    for r in all_horizons_all:
        d_val = int(round(float(r['D'])))
        if 0 <= d_val <= 60:
            h_by_key[(r['kernel'], r['method'], r['shape'], int(r['seed']))].append(float(r['hellinger']))
    h_mean_map = {k: (float(np.mean(vs)) if len(vs) == 61 else math.nan) for k, vs in h_by_key.items()}

    all_rounds_info = base_rounds + ext_rounds
    rounds_idx = _index_rounds_info(all_rounds_info)

    # Process every mission .npz
    mission_records: List[dict] = []
    round_buckets: Dict[Tuple[str, str, int, str], Dict[Tuple[str, int], float]] = defaultdict(dict)
    traj_set = set(TRAJ_METHODS)

    sources = [(base_dir, base_missions), (ext_dir, ext_missions)]
    for run_dir, m_rows in sources:
        for row in m_rows:
            k, m, sh, sd = row['kernel'], row['method'], row['shape'], int(row['seed'])
            row = dict(row, H_mean=h_mean_map.get((k, m, sh, sd), math.nan))
            stem = raw_mech.method_to_stem(m)
            npz_path = run_dir / 'missions' / k / sh / f's{sd}__{stem}.npz'
            if not npz_path.is_file():
                raise FileNotFoundError(f'Missing mission file: {npz_path}')
            rec, r_rows = compute_mission_mechanism(
                npz_path=npz_path,
                mission_row=row,
                rounds_lookup=rounds_idx[(k, m, sh, sd)],
                truth_info=truths[sh],
                target_coeffs=coeffs_map[sh],
                spec=spec,
                h0_href=href_map[(k, sh)],
            )
            mission_records.append(rec)
            if m in traj_set:
                for rr in r_rows:
                    r_i = int(rr['round'])
                    key_map = (
                        ('H_end', 'hellinger_end'),
                        ('sd_rel', 'sd_rel'),
                        ('cross_revisit_r04', 'cross_revisit_r04'),
                        ('new_cov_r05_per_m', 'new_cov_r05_per_m'),
                        ('realized_len', 'realized_len'),
                        ('E_ratio', 'E_target_ratio'),
                        ('info_gain_per_m', 'info_gain_per_m'),
                    )
                    for dst_col, src_col in key_map:
                        val = rr.get(src_col)
                        if val is not None and math.isfinite(float(val)):
                            round_buckets[(k, m, r_i, dst_col)][(sh, sd)] = float(val)

    # Index mission records by (kernel, method)
    by_km: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for rec in mission_records:
        by_km[(rec['kernel'], rec['method'])].append(rec)

    # 1. Summary table per (kernel, method)
    summary_rows: List[dict] = []
    ordered_methods = [m for m in ALL_METHODS if any((k, m) in by_km for k in KERNELS)]
    for k_i, k in enumerate(KERNELS):
        for m_i, m in enumerate(ordered_methods):
            recs = by_km.get((k, m), [])
            if not recs:
                continue
            srow: dict = dict(kernel=k, method=m, n_missions=len(recs))
            for col_i, col in enumerate(SUMMARY_METRICS):
                vals = {(r['shape'], r['seed']): r[col] for r in recs}
                st = _unit_summary(vals, dup, n_boot=n_boot, seed=1000 + k_i * 500 + m_i * 31 + col_i)
                srow[f'{col}_med'] = st['median']
                srow[f'{col}_lo'] = st['ci_lo']
                srow[f'{col}_hi'] = st['ci_hi']
                if col == 'RMDT90':
                    srow['n_units'] = st['n_units']
            summary_rows.append(srow)

    # 2. Paired mechanism contrasts
    contrast_rows: List[dict] = []
    for k_i, k in enumerate(KERNELS):
        for p_i, (a, b) in enumerate(MECH_CONTRAST_PAIRS):
            ra = by_km.get((k, a), [])
            rb = by_km.get((k, b), [])
            if not ra or not rb:
                continue
            for col_i, (col, is_log) in enumerate(CONTRAST_METRICS):
                va = {(r['shape'], r['seed']): r[col] for r in ra}
                vb = {(r['shape'], r['seed']): r[col] for r in rb}
                ct = _paired_summary(va, vb, dup, n_boot=n_boot,
                                     seed=5000 + k_i * 1000 + p_i * 37 + col_i, is_log=is_log)
                crow = dict(kernel=k, method_a=a, method_b=b, metric=col,
                            n_pairs=ct['n_pairs'], n_units=ct['n_units'],
                            median_diff=ct['median_diff'], ci_lo=ct['ci_lo'], ci_hi=ct['ci_hi'],
                            p_wilcoxon=ct['p_wilcoxon'], frac_a_lower=ct['frac_neg'],
                            frac_a_higher=ct['frac_pos'],
                            factor=ct.get('factor', math.nan),
                            factor_lo=ct.get('factor_lo', math.nan),
                            factor_hi=ct.get('factor_hi', math.nan))
                contrast_rows.append(crow)

    # 3. Equal-round K1@12 and equal-replan K2 a(45) controls
    round_ctrl_rows = compute_round_controls(all_rounds_info, all_horizons_45, ROUND_CONTROL_PAIRS, dup, n_boot)

    # 4. Per-round trajectories (r = 0..11) for TRAJ_METHODS
    traj_rows: List[dict] = []
    for k_i, k in enumerate(KERNELS):
        for m_i, m in enumerate(TRAJ_METHODS):
            if (k, m) not in by_km:
                continue
            for r_i in range(12):
                trow = dict(kernel=k, method=m, round=r_i)
                for c_i, col in enumerate(('H_end', 'sd_rel', 'cross_revisit_r04', 'new_cov_r05_per_m',
                                           'realized_len', 'E_ratio', 'info_gain_per_m')):
                    vals = round_buckets.get((k, m, r_i, col), {})
                    st = _unit_summary(vals, dup, n_boot=2000, seed=9000 + k_i * 300 + m_i * 20 + r_i + c_i)
                    trow[f'{col}_med'] = st['median']
                    trow[f'{col}_lo'] = st['ci_lo']
                    trow[f'{col}_hi'] = st['ci_hi']
                traj_rows.append(trow)

    # Cross-check Earc_60 on E1.1 shared arms against stored stats_truth/medians.csv (if present)
    etruth_check = {}
    e11_truth_csv = base_dir / 'analysis' / 'stats_truth' / 'medians.csv'
    if e11_truth_csv.is_file():
        ref_rows = {(r['kernel'], r['method']): float(r['Earc_60']) for r in e1s.read_csv(e11_truth_csv)}
        diffs = []
        for srow in summary_rows:
            key = (srow['kernel'], srow['method'])
            if key in ref_rows:
                diffs.append(abs(float(srow['Earc_60_med']) - ref_rows[key]))
        etruth_check = dict(
            n_checked=len(diffs),
            max_abs_diff_vs_e11_stats_truth=float(max(diffs)) if diffs else math.nan,
        )

    # Write outputs
    e1s.write_csv(out_dir / 'e14_mech_summary.csv', summary_rows)
    e1s.write_csv(out_dir / 'e14_mech_contrasts.csv', contrast_rows)
    e1s.write_csv(out_dir / 'e14_round_controls.csv', round_ctrl_rows)
    e1s.write_csv(out_dir / 'e14_round_trajectories.csv', traj_rows)

    fig_path = None
    if make_plot and summary_rows and traj_rows:
        fig_path = str(make_figure(summary_rows, traj_rows, out_dir / 'fig_e1_4_sun_mechanism.png'))

    diag = dict(
        base_run=base_run,
        ext_run=ext_run,
        href_run=href_run,
        n_missions_total=len(mission_records),
        n_methods=len(ordered_methods),
        n_boot=n_boot,
        etruth_crosscheck=etruth_check,
        figure=fig_path,
        git_commit=e1s._git_commit(),
    )
    (out_dir / 'e14_mech_diagnostics.json').write_text(json.dumps(diag, indent=2), encoding='utf-8')
    return diag


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--base', default=DEFAULT_BASE_RUN)
    p.add_argument('--ext', default=DEFAULT_EXT_RUN)
    p.add_argument('--href', default=DEFAULT_HREF_RUN)
    p.add_argument('--out', default=str(DEFAULT_OUT))
    p.add_argument('--n_boot', type=int, default=10_000)
    p.add_argument('--no_plot', action='store_true')
    a = p.parse_args(argv)
    diag = run_analysis(
        base_run=a.base,
        ext_run=a.ext,
        href_run=a.href,
        out_dir=pathlib.Path(a.out),
        n_boot=a.n_boot,
        make_plot=not a.no_plot,
    )
    print(json.dumps(diag, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
