"""Section 7a systematic audit of alternative explanations (RQ1 and RQ2).

Read-only CPU analysis over the finished main runs (``e2_1_curves_val``, ``e2_5_curves_conf``,
``e1_1_main_val``, ``e1_6_conf``). Does not modify any locked or fingerprinted runner and never
writes into existing run directories.

Purpose (spec section 7a)
-------------------------
Quantitatively test and isolate alternative explanations for the claimed RQ2 and RQ1 effects:
1. **RQ2 candidate-pool diversity & best-of-16 selection bias** (``rq2_pool``):
   Evaluates every individual candidate in all stored ``N = 16`` S1 pools (``600`` VAL cells =
   ``9 600`` trajectories, ``450`` CONF25 cells = ``7 200`` trajectories), verifies exact
   reproduction against ``curves.csv``, and decomposes ``N = 16`` contrasts into single-draw
   (``N = 1``), pool-median (no selection), pool-best (``min``), selection-bias delta
   (``best / median``), and ``N = 1`` vs ``N = 16`` after Adam 25/100/1000.
2. **RQ2 path-length confound & S0->S1 projection stage audit** (``rq2_length_stage``):
   Paired trajectory-length ratios alongside ``E_arclen`` and ``E_param`` ratios (including
   ``organic`` vs non-``organic`` breakdown), within-pool ``Spearman(length, E)``, and paired
   S0 (untouched) vs S1 (start-projected) energy/feasibility/correction tables.
3. **RQ2 start-position sensitivity** (``rq2_start``):
   Paired within-shape ``near`` (closest of 3 seeds to target support) vs ``far`` (farthest of 3)
   contrasts for prior advantage and S0->S1 start-projection penalty.
4. **RQ1 start-position sensitivity & replanning/revisit/novelty mediation** (``rq1_confounds``):
   Across all ``2 100`` VAL and ``1 200`` CONF25 missions: (a) paired ``near`` vs ``far``
   start-to-support sensitivity for core ``RMDT90`` and ``H(60)`` contrasts; (b) observation-rate
   integrity (``obs_per_meter``), replanning count up to ``D = 60``, round-to-round revisit
   fraction (observations within ``r = 0.04`` / ``0.08`` of prior rounds), spatial novelty
   (nearest-neighbor distance to prior rounds), and round-length-matched / OLS mediation checks
   for ``raw > +A25`` and ``igreedy`` vs learned planners.

All analyses are **exploratory** (unit = independent base density with ``A`` / ``greek_upper_0``
merged on VAL -> 24 VAL / 25 CONF25 units; 95% unit-clustered percentile bootstrap CIs with
``n_boot = 10 000``; raw two-sided Wilcoxon p-values, no new primary Holm families).

Usage (CPU only, from repository root):
    python thesis_architecture/research_2026_12/analyze_alternative_explanations.py all --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import pathlib
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

_HERE = pathlib.Path(__file__).resolve().parent
for _p in (
    _HERE.parent,
    _HERE.parent / 'evaluation_full_matrix' / 'phase01_multisolver',
    _HERE.parent / 'evaluation_full_matrix',
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from research_2026_12 import analyze_e1_stats as e1s              # noqa: E402
from research_2026_12 import analyze_e2 as e2                     # noqa: E402
from research_2026_12 import analyze_families_and_failures as aff # noqa: E402
from research_2026_12 import belief_metrics as bm                 # noqa: E402
from research_2026_12 import pool_spread                          # noqa: E402
from research_2026_12 import stats                                # noqa: E402
import solver_adapters as sa                                      # noqa: E402

RUNS_ROOT = _HERE.parents[1] / 'Kontext' / '2026-12-19_autonome_forschung' / 'runs'
DEFAULT_OUT = (
    _HERE.parents[1] / 'Kontext' / '2026-12-19_autonome_forschung' / 'section7a_alt_explanations'
)

SUPPORT_REL_THRESH = 0.20
REVISIT_R04 = 0.04
REVISIT_R08 = 0.08
HORIZON_D = 60.0

RQ2_LEARNED = ('dit630', 'unet630', 'old500', 'selfsup')
RQ2_BASELINES = ('tsp_fill', 'ray')
RQ1_START_CONTRASTS = (
    ('dit630+A25', 'igreedy'),
    ('dit630@0', 'dit630+A25'),
    ('old500@0', 'old500+A25'),
    ('dit630@0', 'lin+A100'),
    ('dit630@0', 'lawn'),
    ('dit630@0', 'igreedy'),
)
RQ1_MEDIATION_PAIRS = (
    ('dit630@0', 'dit630+A25'),
    ('old500@0', 'old500+A25'),
    ('unet630@0', 'unet630+A25'),
    ('dit630@0', 'lin+A100'),
    ('dit630@0', 'igreedy'),
    ('dit630+A25', 'igreedy'),
)


@functools.lru_cache(maxsize=2)
def _basis() -> np.ndarray:
    return sa.bspline_basis().copy()


@functools.lru_cache(maxsize=4)
def _grid_xy(res: int = 64) -> np.ndarray:
    """Grid coordinates matching ``shape_library.pdf_on_grid`` (linspace [0,1], xy indexing)."""
    lin = np.linspace(0.0, 1.0, res, dtype=np.float64)
    gx, gy = np.meshgrid(lin, lin, indexing='xy')
    return np.stack([gx.ravel(), gy.ravel()], axis=-1)


def start_support_distance(start_xy: np.ndarray, truth64: np.ndarray,
                           rel_thresh: float = SUPPORT_REL_THRESH) -> dict[str, float]:
    """Distance from ``start_xy`` to target density support and local target mass."""
    s = np.asarray(start_xy, dtype=np.float64).reshape(2)
    t = np.asarray(truth64, dtype=np.float64)
    p = bm.normalize_density(t, alpha=0.0).ravel()
    coords = _grid_xy(t.shape[0])
    d_all = np.linalg.norm(coords - s[None, :], axis=1)
    tmax = float(t.max())
    mask = (t.ravel() >= rel_thresh * tmax) if tmax > 0 else np.ones(p.size, dtype=bool)
    dist_support = float(d_all[mask].min()) if mask.any() else float(d_all.min())
    mass_weighted_dist = float(np.sum(p * d_all))
    nearest_idx = int(np.argmin(d_all))
    p_start = float(p[nearest_idx])
    p_pct = float((p <= p_start).mean())
    return dict(
        dist_to_support=dist_support,
        mass_weighted_dist=mass_weighted_dist,
        p_at_start=p_start,
        p_pct_at_start=p_pct,
    )


def _density_unit(shape: str, dup: dict[str, str]) -> str:
    return dup.get(shape, shape)


def _unit_mean_map(pairs: list[tuple[str, float]], dup: dict[str, str]) -> dict[str, float]:
    """Average values per shape name first, then average duplicate names with equal weight."""
    by_shape: dict[str, list[float]] = defaultdict(list)
    for shp, val in pairs:
        if math.isfinite(val):
            by_shape[shp].append(float(val))
    by_unit: dict[str, list[float]] = defaultdict(list)
    for shp, vals in by_shape.items():
        by_unit[_density_unit(shp, dup)].append(float(np.mean(vals)))
    return {u: float(np.mean(vs)) for u, vs in sorted(by_unit.items())}


def _paired_summary(diffs_by_unit: dict[str, float], n_boot: int,
                    exp_factor: bool = False) -> dict[str, float]:
    units = sorted(diffs_by_unit)
    arr = np.array([diffs_by_unit[u] for u in units], dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    ci = aff._boot_ci(arr, n_boot=n_boot, seed=0, stat_name='median')
    p_raw = float(stats.wilcoxon_units(arr)['p']) if arr.size >= 1 else math.nan
    n_neg = int(np.sum(arr < 0.0))
    n_pos = int(np.sum(arr > 0.0))
    out = dict(
        n_units=int(arr.size),
        med=ci['estimate'],
        lo=ci['lo'],
        hi=ci['hi'],
        mean=float(np.mean(arr)) if arr.size else math.nan,
        n_a_better=n_neg,
        n_b_better=n_pos,
        p_raw=p_raw,
    )
    if exp_factor:
        out['factor'] = math.exp(ci['estimate']) if math.isfinite(ci['estimate']) else math.nan
        out['factor_lo'] = math.exp(ci['lo']) if math.isfinite(ci['lo']) else math.nan
        out['factor_hi'] = math.exp(ci['hi']) if math.isfinite(ci['hi']) else math.nan
    return out


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return math.nan, math.nan
    res = spearmanr(x, y)
    return float(res.statistic), float(res.pvalue)


# ---------------------------------------------------------------------------------------------
# Module 1: RQ2 candidate-pool diversity & best-of-16 selection bias
# ---------------------------------------------------------------------------------------------

def evaluate_pool_candidates(cp: np.ndarray, coeffs: tuple) -> dict[str, np.ndarray]:
    """Render all candidates in ``cp`` (N, 25, 2) and evaluate E_arclen, E_param, length."""
    cp_arr = np.asarray(cp, dtype=np.float64)
    if cp_arr.ndim != 3 or cp_arr.shape[2] != 2:
        raise ValueError(f'expected (N, L, 2) control points, got {cp_arr.shape}')
    xy = sa.render_control_points(cp_arr, _basis())
    return dict(
        E_arclen=np.asarray(sa.ergodic_arclen_batch(xy, *coeffs), dtype=np.float64),
        E_param=np.asarray(sa.ergodic_param_batch(xy, *coeffs), dtype=np.float64),
        length=np.asarray(sa.path_length_batch(xy), dtype=np.float64),
    )


def _load_rq2_s1_pools(run_dir: pathlib.Path, truth_grids: dict[str, np.ndarray]
                       ) -> tuple[dict[tuple[str, str, int], dict], float]:
    """Load all N=16 S1 pools from ``cells/*.json`` and evaluate all 16 candidates individually."""
    coeffs_cache = {name: sa.compute_phi_k(grid.astype(np.float32)) for name, grid in truth_grids.items()}
    # Load R* denominators from curves.csv so ratios match analyze_e2.py identically.
    cur = e2.Curves(e2.read(run_dir / 'curves.csv'))
    ref_map: dict[tuple[str, int], tuple[float, float]] = {}
    for key, cell in cur.cells.items():
        if key[0] == 16 and key[1] == 'S1':
            for r in cell.values():
                ref_map[(r['shape'], int(r['seed']))] = (float(r['R_E_arclen']), float(r['R_E_param']))

    records: dict[tuple[str, str, int], dict] = {}
    max_rel_err = 0.0
    for path in sorted((run_dir / 'cells').glob('*.json')):
        rows = json.loads(path.read_bytes())
        for row in rows:
            if row.get('layout', 'none') != 'none':
                continue
            if int(row['pool']) != 16 or row['stage'] != 'S1':
                continue
            cp = np.asarray(row['candidates_cp'], dtype=np.float64)
            shape = row['shape']
            seed = int(row['seed'])
            method = row['method']
            ev = evaluate_pool_candidates(cp, coeffs_cache[shape])
            ea = ev['E_arclen']
            ep = ev['E_param']
            ln = ev['length']

            # Verify exact reproduction against stored curves.csv winner energy.
            win_idx = int(np.argmin(ea))
            stored_ea = float(row['E_arclen'])
            rel_err = abs(float(ea[win_idx]) - stored_ea) / max(stored_ea, 1e-12)
            if rel_err > max_rel_err:
                max_rel_err = rel_err
            if rel_err > 1e-3:
                raise ValueError(
                    f'pool reproduction mismatch for {run_dir.name} {shape} s{seed} {method}: '
                    f'recomputed={ea[win_idx]:.6e} vs stored={stored_ea:.6e} (rel={rel_err:.2e})'
                )

            r_ea, r_ep = ref_map[(shape, seed)]
            ea_min = float(ea[win_idx])
            ea_med = float(np.median(ea))
            ep_win = float(ep[win_idx])
            ep_min = float(np.min(ep))
            ep_med = float(np.median(ep))
            q25_ea, q75_ea = np.quantile(ea, [0.25, 0.75])
            rho_len_ea, _ = _safe_spearman(ln, ea)
            rho_len_ep, _ = _safe_spearman(ln, ep)
            records[(method, shape, seed)] = dict(
                method=method, shape=shape, seed=seed,
                pool_spread_cp=pool_spread.spread(cp),
                E_arclen_min=ea_min,
                E_arclen_med=ea_med,
                E_arclen_max=float(np.max(ea)),
                E_arclen_iqr_ratio=float((q75_ea - q25_ea) / max(ea_med, 1e-12)),
                sel_gain_arclen=float(ea_min / max(ea_med, 1e-12)),
                E_param_win=ep_win,
                E_param_min=ep_min,
                E_param_med=ep_med,
                sel_gain_param=float(ep_min / max(ep_med, 1e-12)),
                sel_gain_param_by_arclen_win=float(ep_win / max(ep_med, 1e-12)),
                len_winner=float(ln[win_idx]),
                len_med=float(np.median(ln)),
                len_min=float(np.min(ln)),
                len_max=float(np.max(ln)),
                R_E_arclen=r_ea,
                R_E_param=r_ep,
                ratio_E_arclen_min=ea_min / r_ea,
                ratio_E_arclen_med=ea_med / r_ea,
                ratio_E_param_win=ep_win / r_ep,
                ratio_E_param_med=ep_med / r_ep,
                within_pool_rho_len_arclen=rho_len_ea,
                within_pool_rho_len_param=rho_len_ep,
            )
    return records, max_rel_err


def analyze_rq2_pool(panels: list[tuple[str, pathlib.Path, dict[str, str], dict[str, np.ndarray]]],
                     n_boot: int = 10_000) -> tuple[list[dict], list[dict], dict[str, float]]:
    """Compute RQ2 pool diversity summary and selection-bias decomposition contrasts."""
    summary_rows: list[dict] = []
    contrast_rows: list[dict] = []
    repro_errs: dict[str, float] = {}

    for panel_name, run_dir, dup, truth_grids in panels:
        cur = e2.Curves(e2.read(run_dir / 'curves.csv'))
        pools, max_rel_err = _load_rq2_s1_pools(run_dir, truth_grids)
        repro_errs[panel_name] = max_rel_err
        methods = [m for m in (*e2.ALL_NETS, *e2.BASELINES) if m in cur.methods]
        nets = [m for m in RQ2_LEARNED if m in cur.methods]
        bases = [b for b in RQ2_BASELINES if b in cur.methods]

        # 1) Per-method pool diversity & selection-gain summary
        for method in methods:
            recs = [v for (m, _, _), v in pools.items() if m == method]
            if not recs:
                continue
            n1_cell = cur.cells[(1, 'S1', 'none', 0, method)]
            u_spread = _unit_mean_map([(r['shape'], r['pool_spread_cp']) for r in recs], dup)
            u_sga = _unit_mean_map([(r['shape'], math.log(r['sel_gain_arclen'])) for r in recs], dup)
            u_sgp = _unit_mean_map([(r['shape'], math.log(r['sel_gain_param'])) for r in recs], dup)
            u_iqr = _unit_mean_map([(r['shape'], r['E_arclen_iqr_ratio']) for r in recs], dup)
            u_rmin = _unit_mean_map([(r['shape'], math.log(r['ratio_E_arclen_min'])) for r in recs], dup)
            u_rmed = _unit_mean_map([(r['shape'], math.log(r['ratio_E_arclen_med'])) for r in recs], dup)
            u_rn1 = _unit_mean_map([(r['shape'], float(r['log_ratio_E_arclen'])) for r in n1_cell.values()], dup)
            u_lwin = _unit_mean_map([(r['shape'], r['len_winner']) for r in recs], dup)
            u_lmed = _unit_mean_map([(r['shape'], r['len_med']) for r in recs], dup)
            u_rle = _unit_mean_map([(r['shape'], r['within_pool_rho_len_arclen']) for r in recs], dup)
            u_rlp = _unit_mean_map([(r['shape'], r['within_pool_rho_len_param']) for r in recs], dup)

            cs = aff._boot_ci(np.array(list(u_spread.values())), n_boot)
            cga = aff._boot_ci(np.array(list(u_sga.values())), n_boot)
            cgp = aff._boot_ci(np.array(list(u_sgp.values())), n_boot)
            crmin = aff._boot_ci(np.array(list(u_rmin.values())), n_boot)
            crmed = aff._boot_ci(np.array(list(u_rmed.values())), n_boot)
            crn1 = aff._boot_ci(np.array(list(u_rn1.values())), n_boot)

            summary_rows.append(dict(
                panel=panel_name, method=method,
                n_units=len(u_spread), n_cells=len(recs),
                pool_spread_med=cs['estimate'], pool_spread_lo=cs['lo'], pool_spread_hi=cs['hi'],
                sel_gain_arclen_med=math.exp(cga['estimate']),
                sel_gain_arclen_lo=math.exp(cga['lo']),
                sel_gain_arclen_hi=math.exp(cga['hi']),
                sel_gain_param_med=math.exp(cgp['estimate']),
                sel_gain_param_lo=math.exp(cgp['lo']),
                sel_gain_param_hi=math.exp(cgp['hi']),
                iqr_ratio_arclen_med=float(np.median(list(u_iqr.values()))),
                E_arclen_min_over_R_med=math.exp(crmin['estimate']),
                E_arclen_med_over_R_med=math.exp(crmed['estimate']),
                E_arclen_n1_over_R_med=math.exp(crn1['estimate']),
                len_winner_med=float(np.median(list(u_lwin.values()))),
                len_pool_med=float(np.median(list(u_lmed.values()))),
                within_pool_rho_len_arclen_med=float(np.median(list(u_rle.values()))) if u_rle else math.nan,
                within_pool_rho_len_param_med=float(np.median(list(u_rlp.values()))) if u_rlp else math.nan,
                max_repro_rel_err=max_rel_err,
            ))

        # 2) Paired selection-bias & N=1 vs N=16 decomposition contrasts
        for metric in e2.METRICS:
            col = f'log_ratio_{metric}'
            pool_best_field = 'ratio_E_arclen_min' if metric == 'E_arclen' else 'ratio_E_param_win'
            pool_med_field = 'ratio_E_arclen_med' if metric == 'E_arclen' else 'ratio_E_param_med'
            for net in nets:
                for base in bases:
                    # Regimes from curves.csv
                    curve_specs = [
                        ('S1_N1', 1, 'S1', 'none', 0),
                        ('S1_N16_best', 16, 'S1', 'none', 0),
                        ('A25_N1', 1, 'S3', 'adam', 25),
                        ('A25_N16', 16, 'S3', 'adam', 25),
                        ('A100_N1', 1, 'S3', 'adam', 100),
                        ('A100_N16', 16, 'S3', 'adam', 100),
                        ('A1000_N1', 1, 'S3', 'adam', 1000),
                        ('A1000_N16', 16, 'S3', 'adam', 1000),
                    ]
                    for reg, pool, stage, solv, it in curve_specs:
                        ca = cur.cells[(pool, stage, solv, it, net)]
                        cb = cur.cells[(pool, stage, solv, it, base)]
                        pairs = []
                        for k, ra in ca.items():
                            rb = cb[k]
                            pairs.append((ra['shape'], float(ra[col]) - float(rb[col])))
                        du = _unit_mean_map(pairs, dup)
                        st = _paired_summary(du, n_boot, exp_factor=True)
                        contrast_rows.append(dict(
                            panel=panel_name, metric=metric, net=net, baseline=base, regime=reg,
                            **st,
                        ))

                    # Pool median (no best-of-16 selection) and selection-bias delta
                    med_pairs = []
                    sel_delta_pairs = []
                    for (m, shp, seed), ra in pools.items():
                        if m != net:
                            continue
                        rb = pools[(base, shp, seed)]
                        d_med = math.log(ra[pool_med_field]) - math.log(rb[pool_med_field])
                        d_best = math.log(ra[pool_best_field]) - math.log(rb[pool_best_field])
                        med_pairs.append((shp, d_med))
                        sel_delta_pairs.append((shp, d_best - d_med))

                    for reg, prs in (('S1_N16_median', med_pairs),
                                     ('S1_selection_bias_delta', sel_delta_pairs)):
                        du = _unit_mean_map(prs, dup)
                        st = _paired_summary(du, n_boot, exp_factor=True)
                        contrast_rows.append(dict(
                            panel=panel_name, metric=metric, net=net, baseline=base, regime=reg,
                            **st,
                        ))

    return summary_rows, contrast_rows, repro_errs


# ---------------------------------------------------------------------------------------------
# Module 2: RQ2 path-length confound & S0->S1 stage audit
# ---------------------------------------------------------------------------------------------

def analyze_rq2_length_and_stages(
    panels: list[tuple[str, pathlib.Path, dict[str, str], dict[str, np.ndarray]]],
    n_boot: int = 10_000,
) -> tuple[list[dict], list[dict]]:
    """Quantify path-length differences alongside energy ratios and audit S0->S1 projection."""
    len_rows: list[dict] = []
    stage_rows: list[dict] = []

    regimes = (
        ('S1_N1', 1, 'S1', 'none', 0),
        ('S1_N16', 16, 'S1', 'none', 0),
        ('A25_N1', 1, 'S3', 'adam', 25),
        ('A25_N16', 16, 'S3', 'adam', 25),
        ('A100_N1', 1, 'S3', 'adam', 100),
        ('A100_N16', 16, 'S3', 'adam', 100),
        ('A1000_N1', 1, 'S3', 'adam', 1000),
        ('A1000_N16', 16, 'S3', 'adam', 1000),
    )

    for panel_name, run_dir, dup, _ in panels:
        cur = e2.Curves(e2.read(run_dir / 'curves.csv'))
        nets = [m for m in RQ2_LEARNED if m in cur.methods]
        bases = [b for b in RQ2_BASELINES if b in cur.methods]
        methods = [m for m in (*e2.ALL_NETS, *e2.BASELINES) if m in cur.methods]

        # 1) Path-length confound table (overall + organic vs non_organic for dit630)
        subsets = [
            ('all', lambda s: True),
            ('non_organic', lambda s: aff.shape_family(s) != 'organic'),
            ('organic', lambda s: aff.shape_family(s) == 'organic'),
        ]
        for sub_name, pred in subsets:
            sub_nets = nets if sub_name == 'all' else ('dit630',)
            for reg, pool, stage, solv, it in regimes:
                for net in sub_nets:
                    ca = {k: r for k, r in cur.cells[(pool, stage, solv, it, net)].items() if pred(r['shape'])}
                    for base in bases:
                        cb = {k: r for k, r in cur.cells[(pool, stage, solv, it, base)].items() if pred(r['shape'])}
                        d_len = _unit_mean_map(
                            [(ra['shape'], math.log(float(ra['length'])) - math.log(float(cb[k]['length'])))
                             for k, ra in ca.items()], dup
                        )
                        d_ea = _unit_mean_map(
                            [(ra['shape'], float(ra['log_ratio_E_arclen']) - float(cb[k]['log_ratio_E_arclen']))
                             for k, ra in ca.items()], dup
                        )
                        d_ep = _unit_mean_map(
                            [(ra['shape'], float(ra['log_ratio_E_param']) - float(cb[k]['log_ratio_E_param']))
                             for k, ra in ca.items()], dup
                        )
                        u_la = _unit_mean_map([(ra['shape'], float(ra['length'])) for ra in ca.values()], dup)
                        u_lb = _unit_mean_map([(rb['shape'], float(rb['length'])) for rb in cb.values()], dup)

                        sl = _paired_summary(d_len, n_boot, exp_factor=True)
                        sea = _paired_summary(d_ea, n_boot, exp_factor=True)
                        sep = _paired_summary(d_ep, n_boot, exp_factor=True)
                        # Across-density correlation between Δlog(length) and Δlog(E_arclen)
                        units = sorted(d_len)
                        rho_dl_dea, p_dl_dea = _safe_spearman(
                            np.array([d_len[u] for u in units]),
                            np.array([d_ea[u] for u in units]),
                        )
                        len_rows.append(dict(
                            panel=panel_name, subset=sub_name, regime=reg, net=net, baseline=base,
                            n_units=sl['n_units'],
                            net_len_med=float(np.median(list(u_la.values()))),
                            base_len_med=float(np.median(list(u_lb.values()))),
                            len_ratio=sl['factor'], len_ratio_lo=sl['factor_lo'], len_ratio_hi=sl['factor_hi'],
                            n_net_shorter=sl['n_a_better'], len_p_raw=sl['p_raw'],
                            E_arclen_factor=sea['factor'], E_arclen_lo=sea['factor_lo'], E_arclen_hi=sea['factor_hi'],
                            E_arclen_p_raw=sea['p_raw'],
                            E_param_factor=sep['factor'], E_param_lo=sep['factor_lo'], E_param_hi=sep['factor_hi'],
                            E_param_p_raw=sep['p_raw'],
                            spearman_dlen_dEarclen=rho_dl_dea, spearman_p=p_dl_dea,
                        ))

        # 2) S0 -> S1 projection stage audit
        for pool in (1, 16):
            for method in methods:
                if (pool, 'S0', 'none', 0, method) not in cur.cells:
                    continue
                c0 = cur.cells[(pool, 'S0', 'none', 0, method)]
                c1 = cur.cells[(pool, 'S1', 'none', 0, method)]
                d_ea = _unit_mean_map(
                    [(r1['shape'], float(r1['log_ratio_E_arclen']) - float(c0[k]['log_ratio_E_arclen']))
                     for k, r1 in c1.items()], dup
                )
                d_ep = _unit_mean_map(
                    [(r1['shape'], float(r1['log_ratio_E_param']) - float(c0[k]['log_ratio_E_param']))
                     for k, r1 in c1.items()], dup
                )
                d_ln = _unit_mean_map(
                    [(r1['shape'], math.log(float(r1['length'])) - math.log(float(c0[k]['length'])))
                     for k, r1 in c1.items()], dup
                )
                u_rse = _unit_mean_map([(r1['shape'], float(r1['raw_start_error'])) for r1 in c1.values()], dup)
                u_cor = _unit_mean_map([(r1['shape'], float(r1['correction'])) for r1 in c1.values()], dup)

                sea = _paired_summary(d_ea, n_boot, exp_factor=True)
                sep = _paired_summary(d_ep, n_boot, exp_factor=True)
                sln = _paired_summary(d_ln, n_boot, exp_factor=True)
                f0 = sum(1 for r in c0.values() if r['feasible'] == 'True') / len(c0)
                f1 = sum(1 for r in c1.values() if r['feasible'] == 'True') / len(c1)
                stage_rows.append(dict(
                    panel=panel_name, pool=pool, method=method, n_units=sea['n_units'], n_cells=len(c1),
                    raw_start_error_med=float(np.median(list(u_rse.values()))),
                    correction_med=float(np.median(list(u_cor.values()))),
                    E_arclen_S1_over_S0=sea['factor'], E_arclen_lo=sea['factor_lo'], E_arclen_hi=sea['factor_hi'],
                    E_arclen_p_raw=sea['p_raw'],
                    E_param_S1_over_S0=sep['factor'], E_param_lo=sep['factor_lo'], E_param_hi=sep['factor_hi'],
                    E_param_p_raw=sep['p_raw'],
                    len_S1_over_S0=sln['factor'],
                    feasible_S0_frac=f0, feasible_S1_frac=f1,
                ))

    return len_rows, stage_rows


# ---------------------------------------------------------------------------------------------
# Module 3: RQ2 start-position sensitivity (near vs far within each shape)
# ---------------------------------------------------------------------------------------------

def analyze_rq2_start_sensitivity(
    panels: list[tuple[str, pathlib.Path, dict[str, str], dict[str, np.ndarray]]],
    n_boot: int = 10_000,
) -> list[dict]:
    """Paired near-vs-far start-to-support sensitivity for RQ2 prior advantages and projection."""
    rows: list[dict] = []
    contrast_specs = [
        ('S1_N1', 1, 'S1', 'none', 0, 'dit630', 'ray'),
        ('S1_N1', 1, 'S1', 'none', 0, 'dit630', 'tsp_fill'),
        ('S1_N16', 16, 'S1', 'none', 0, 'dit630', 'tsp_fill'),
        ('A25_N16', 16, 'S3', 'adam', 25, 'dit630', 'tsp_fill'),
        ('A100_N16', 16, 'S3', 'adam', 100, 'dit630', 'tsp_fill'),
        ('A100_N16', 16, 'S3', 'adam', 100, 'dit630', 'ray'),
        ('A100_N16', 16, 'S3', 'adam', 100, 'old500', 'tsp_fill'),
    ]

    for panel_name, run_dir, dup, truth_grids in panels:
        cur = e2.Curves(e2.read(run_dir / 'curves.csv'))
        # Determine start distance to support per (shape, seed) from S1 N=1 dit630 (common start).
        ref_cell = cur.cells[(1, 'S1', 'none', 0, 'dit630')]
        start_dist: dict[tuple[str, int], float] = {}
        seeds_by_shape: dict[str, list[tuple[float, int]]] = defaultdict(list)
        for r in ref_cell.values():
            shp = r['shape']
            sd = int(r['seed'])
            d = start_support_distance(
                np.array([float(r['start_x']), float(r['start_y'])]), truth_grids[shp]
            )['dist_to_support']
            start_dist[(shp, sd)] = d
            seeds_by_shape[shp].append((d, sd))

        near_seed = {shp: min(lst)[1] for shp, lst in seeds_by_shape.items()}
        far_seed = {shp: max(lst)[1] for shp, lst in seeds_by_shape.items()}
        near_d_med = float(np.median([min(lst)[0] for lst in seeds_by_shape.values()]))
        far_d_med = float(np.median([max(lst)[0] for lst in seeds_by_shape.values()]))

        for reg, pool, stage, solv, it, a_m, b_m in contrast_specs:
            ca = cur.cells[(pool, stage, solv, it, a_m)]
            cb = cur.cells[(pool, stage, solv, it, b_m)]
            near_pairs, far_pairs, diff_pairs = [], [], []
            all_d, all_v = [], []
            for k, ra in ca.items():
                shp = ra['shape']
                sd = int(ra['seed'])
                val = float(ra['log_ratio_E_arclen']) - float(cb[k]['log_ratio_E_arclen'])
                all_d.append(start_dist[(shp, sd)])
                all_v.append(val)
                if sd == near_seed[shp]:
                    near_pairs.append((shp, val))
                if sd == far_seed[shp]:
                    far_pairs.append((shp, val))
            near_u = _unit_mean_map(near_pairs, dup)
            far_u = _unit_mean_map(far_pairs, dup)
            diff_u = {u: near_u[u] - far_u[u] for u in sorted(near_u)}
            sn = _paired_summary(near_u, n_boot, exp_factor=True)
            sf = _paired_summary(far_u, n_boot, exp_factor=True)
            sdif = _paired_summary(diff_u, n_boot, exp_factor=True)
            rho, rho_p = _safe_spearman(np.array(all_d), np.array(all_v))
            rows.append(dict(
                panel=panel_name, kind='contrast_E_arclen', regime=reg, contrast=f'{a_m}_vs_{b_m}',
                n_units=sn['n_units'], near_dist_med=near_d_med, far_dist_med=far_d_med,
                near_factor=sn['factor'], near_lo=sn['factor_lo'], near_hi=sn['factor_hi'],
                near_n_better=sn['n_a_better'],
                far_factor=sf['factor'], far_lo=sf['factor_lo'], far_hi=sf['factor_hi'],
                far_n_better=sf['n_a_better'],
                near_over_far_factor=sdif['factor'], near_over_far_lo=sdif['factor_lo'],
                near_over_far_hi=sdif['factor_hi'], near_vs_far_p_raw=sdif['p_raw'],
                spearman_dist_logratio=rho, spearman_p=rho_p,
            ))

        # S0 -> S1 projection penalty sensitivity to start distance for old500 & selfsup (N=1)
        for method in ('dit630', 'old500', 'selfsup'):
            c0 = cur.cells[(1, 'S0', 'none', 0, method)]
            c1 = cur.cells[(1, 'S1', 'none', 0, method)]
            near_pairs, far_pairs = [], []
            all_d, all_v = [], []
            for k, r1 in c1.items():
                shp = r1['shape']
                sd = int(r1['seed'])
                val = float(r1['log_ratio_E_arclen']) - float(c0[k]['log_ratio_E_arclen'])
                all_d.append(start_dist[(shp, sd)])
                all_v.append(val)
                if sd == near_seed[shp]:
                    near_pairs.append((shp, val))
                if sd == far_seed[shp]:
                    far_pairs.append((shp, val))
            near_u = _unit_mean_map(near_pairs, dup)
            far_u = _unit_mean_map(far_pairs, dup)
            diff_u = {u: near_u[u] - far_u[u] for u in sorted(near_u)}
            sn = _paired_summary(near_u, n_boot, exp_factor=True)
            sf = _paired_summary(far_u, n_boot, exp_factor=True)
            sdif = _paired_summary(diff_u, n_boot, exp_factor=True)
            rho, rho_p = _safe_spearman(np.array(all_d), np.array(all_v))
            rows.append(dict(
                panel=panel_name, kind='stage_S1_over_S0', regime='S1_N1', contrast=f'{method}_S1_over_S0',
                n_units=sn['n_units'], near_dist_med=near_d_med, far_dist_med=far_d_med,
                near_factor=sn['factor'], near_lo=sn['factor_lo'], near_hi=sn['factor_hi'],
                near_n_better=sn['n_a_better'],
                far_factor=sf['factor'], far_lo=sf['factor_lo'], far_hi=sf['factor_hi'],
                far_n_better=sf['n_a_better'],
                near_over_far_factor=sdif['factor'], near_over_far_lo=sdif['factor_lo'],
                near_over_far_hi=sdif['factor_hi'], near_vs_far_p_raw=sdif['p_raw'],
                spearman_dist_logratio=rho, spearman_p=rho_p,
            ))

    return rows


# ---------------------------------------------------------------------------------------------
# Module 4: RQ1 start-position sensitivity & replanning / revisit / novelty mediation
# ---------------------------------------------------------------------------------------------

def mission_revisit_metrics(obs_xy: np.ndarray, obs_round: np.ndarray,
                            obs_cum_dist: np.ndarray, realized_len: np.ndarray,
                            horizon: float = HORIZON_D) -> dict[str, float]:
    """Compute observation spacing, replanning count, revisit fractions, and spatial novelty <= D."""
    xy = np.asarray(obs_xy, dtype=np.float64)
    rnd = np.asarray(obs_round, dtype=np.int64)
    cd = np.asarray(obs_cum_dist, dtype=np.float64)
    rlen = np.asarray(realized_len, dtype=np.float64)

    mask = cd <= horizon + 1e-9
    xy_h = xy[mask]
    rnd_h = rnd[mask]
    cd_h = cd[mask]
    eff_dist = float(min(float(np.sum(rlen)), horizon)) if rlen.size else (float(cd_h[-1]) if cd_h.size else 0.0)
    obs_per_m = float(xy_h.shape[0] / eff_dist) if eff_dist > 1e-9 else math.nan

    # Rounds that have started strictly before horizon (using cumulative realized length).
    cum_r = np.cumsum(rlen)
    started = int(np.sum((cum_r - rlen) < horizon - 1e-9)) if rlen.size else 0
    full_mask = cum_r <= horizon + 1e-9
    mean_rlen = float(np.mean(rlen[full_mask])) if full_mask.any() else (float(np.mean(rlen)) if rlen.size else math.nan)

    # Round-to-round revisit & spatial novelty: each observation in round r >= 1 vs all obs in < r
    unique_rounds = np.unique(rnd_h)
    nn_list: list[np.ndarray] = []
    for r in unique_rounds:
        if r <= 0:
            continue
        prev_pts = xy_h[rnd_h < r]
        cur_pts = xy_h[rnd_h == r]
        if prev_pts.shape[0] == 0 or cur_pts.shape[0] == 0:
            continue
        dists, _ = cKDTree(prev_pts).query(cur_pts, workers=1)
        nn_list.append(np.asarray(dists, dtype=np.float64))

    if nn_list:
        all_nn = np.concatenate(nn_list)
        rev04 = float(np.mean(all_nn <= REVISIT_R04))
        rev08 = float(np.mean(all_nn <= REVISIT_R08))
        nov = float(np.mean(all_nn))
    else:
        rev04 = rev08 = nov = math.nan

    return dict(
        n_obs_by_60=int(xy_h.shape[0]),
        eff_dist_60=eff_dist,
        obs_per_meter=obs_per_m,
        n_replans_by_60=started,
        mean_round_len=mean_rlen,
        revisit_frac_r04=rev04,
        revisit_frac_r08=rev08,
        novelty_nn=nov,
    )


def _ols_simple(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return (intercept, slope, R^2) for y = intercept + slope * x."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 3 or np.var(x) <= 1e-18:
        return math.nan, math.nan, math.nan
    xm, ym = float(np.mean(x)), float(np.mean(y))
    slope = float(np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2))
    intercept = ym - slope * xm
    yhat = intercept + slope * x
    ss_tot = float(np.sum((y - ym) ** 2))
    r2 = float(1.0 - np.sum((y - yhat) ** 2) / ss_tot) if ss_tot > 1e-18 else math.nan
    return intercept, slope, r2


def analyze_rq1_confounds(
    panels: list[tuple[str, pathlib.Path, dict[str, str], dict[str, np.ndarray]]],
    n_boot: int = 10_000,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Compute RQ1 start-position sensitivity and replanning/revisit/novelty mediation."""
    start_rows: list[dict] = []
    revisit_summary_rows: list[dict] = []
    mediation_rows: list[dict] = []

    for panel_name, run_dir, dup, truth_grids in panels:
        missions = e1s.read_csv(run_dir / 'analysis' / 'missions.csv')
        # Index missions and enrich with .npz start + revisit metrics.
        by_key: dict[tuple[str, str, int, str], dict] = {}
        start_dist: dict[tuple[str, int], float] = {}
        seeds_by_shape: dict[str, list[tuple[float, int]]] = defaultdict(list)

        for row in missions:
            k = row['kernel']
            shp = row['shape']
            sd = int(row['seed'])
            meth = row['method']
            npz_path = aff.mission_npz_path(run_dir, k, shp, sd, meth)
            with np.load(npz_path, allow_pickle=False) as z:
                st_xy = np.asarray(z['start'], dtype=np.float64)
                rm = mission_revisit_metrics(
                    z['obs_xy'], z['obs_round'], z['obs_cum_dist'], z['realized_len'], HORIZON_D
                )
            if (shp, sd) not in start_dist:
                d = start_support_distance(st_xy, truth_grids[shp])['dist_to_support']
                start_dist[(shp, sd)] = d
                seeds_by_shape[shp].append((d, sd))
            rec = dict(row, RMDT90=e1s.rmdt_value('90', HORIZON_D)(row), start_dist=start_dist[(shp, sd)], **rm)
            by_key[(k, shp, sd, meth)] = rec

        near_seed = {shp: min(lst)[1] for shp, lst in seeds_by_shape.items()}
        far_seed = {shp: max(lst)[1] for shp, lst in seeds_by_shape.items()}
        near_d_med = float(np.median([min(lst)[0] for lst in seeds_by_shape.values()]))
        far_d_med = float(np.median([max(lst)[0] for lst in seeds_by_shape.values()]))

        methods_present = [m for m in e1s.METHOD_ORDER if any(k[3] == m for k in by_key)]
        kernels = sorted({k[0] for k in by_key})

        # 1) RQ1 Start-position sensitivity (near vs far within each shape)
        for kern in kernels:
            for a_m, b_m in RQ1_START_CONTRASTS:
                if a_m not in methods_present or b_m not in methods_present:
                    continue
                for col, metric_label in (('RMDT90', 'RMDT90'), ('H_60', 'H_60')):
                    near_pairs, far_pairs = [], []
                    all_d, all_v = [], []
                    for (k, shp, sd, meth), ra in by_key.items():
                        if k != kern or meth != a_m:
                            continue
                        rb = by_key[(k, shp, sd, b_m)]
                        va, vb = float(ra[col]), float(rb[col])
                        if not (math.isfinite(va) and math.isfinite(vb)):
                            continue
                        diff = va - vb
                        all_d.append(start_dist[(shp, sd)])
                        all_v.append(diff)
                        if sd == near_seed[shp]:
                            near_pairs.append((shp, diff))
                        if sd == far_seed[shp]:
                            far_pairs.append((shp, diff))
                    near_u = _unit_mean_map(near_pairs, dup)
                    far_u = _unit_mean_map(far_pairs, dup)
                    common_u = sorted(set(near_u) & set(far_u))
                    diff_u = {u: near_u[u] - far_u[u] for u in common_u}
                    sn = _paired_summary({u: near_u[u] for u in common_u}, n_boot)
                    sf = _paired_summary({u: far_u[u] for u in common_u}, n_boot)
                    sdif = _paired_summary(diff_u, n_boot)
                    rho, rho_p = _safe_spearman(np.array(all_d), np.array(all_v))
                    start_rows.append(dict(
                        panel=panel_name, kernel=kern, metric=metric_label, contrast=f'{a_m}_vs_{b_m}',
                        n_units=len(common_u), near_dist_med=near_d_med, far_dist_med=far_d_med,
                        near_med=sn['med'], near_lo=sn['lo'], near_hi=sn['hi'], near_n_better=sn['n_a_better'],
                        far_med=sf['med'], far_lo=sf['lo'], far_hi=sf['hi'], far_n_better=sf['n_a_better'],
                        near_minus_far_med=sdif['med'], near_minus_far_lo=sdif['lo'],
                        near_minus_far_hi=sdif['hi'], near_vs_far_p_raw=sdif['p_raw'],
                        spearman_dist_diff=rho, spearman_p=rho_p,
                    ))

        # 2) Replanning, observation spacing & revisit/novelty summary per method
        for kern in kernels:
            for meth in methods_present:
                recs = [r for (k, _, _, m), r in by_key.items() if k == kern and m == meth]
                u_rmdt = _unit_mean_map([(r['shape'], float(r['RMDT90'])) for r in recs], dup)
                u_h60 = _unit_mean_map([(r['shape'], float(r['H_60'])) for r in recs], dup)
                u_rep = _unit_mean_map([(r['shape'], float(r['n_replans_by_60'])) for r in recs], dup)
                u_rlen = _unit_mean_map([(r['shape'], float(r['mean_round_len'])) for r in recs], dup)
                u_opm = _unit_mean_map([(r['shape'], float(r['obs_per_meter'])) for r in recs], dup)
                u_r04 = _unit_mean_map([(r['shape'], float(r['revisit_frac_r04'])) for r in recs], dup)
                u_r08 = _unit_mean_map([(r['shape'], float(r['revisit_frac_r08'])) for r in recs], dup)
                u_nov = _unit_mean_map([(r['shape'], float(r['novelty_nn'])) for r in recs], dup)

                c_r04 = aff._boot_ci(np.array(list(u_r04.values())), n_boot)
                c_nov = aff._boot_ci(np.array(list(u_nov.values())), n_boot)
                revisit_summary_rows.append(dict(
                    panel=panel_name, kernel=kern, method=meth,
                    n_units=len(u_rmdt), n_missions=len(recs),
                    RMDT90_med=float(np.median(list(u_rmdt.values()))),
                    H60_med=float(np.median(list(u_h60.values()))) if u_h60 else math.nan,
                    n_replans_by_60_med=float(np.median(list(u_rep.values()))),
                    mean_round_len_med=float(np.median(list(u_rlen.values()))),
                    obs_per_meter_med=float(np.median(list(u_opm.values()))),
                    obs_per_meter_min=float(np.min(list(u_opm.values()))),
                    obs_per_meter_max=float(np.max(list(u_opm.values()))),
                    revisit_r04_med=c_r04['estimate'], revisit_r04_lo=c_r04['lo'], revisit_r04_hi=c_r04['hi'],
                    revisit_r08_med=float(np.median(list(u_r08.values()))),
                    novelty_nn_med=c_nov['estimate'], novelty_nn_lo=c_nov['lo'], novelty_nn_hi=c_nov['hi'],
                ))

        # 3) Paired mediation check (replanning frequency vs revisit / spatial novelty)
        for kern in kernels:
            for a_m, b_m in RQ1_MEDIATION_PAIRS:
                if a_m not in methods_present or b_m not in methods_present:
                    continue
                p_rmdt, p_r04, p_nov, p_rlen, p_rep, p_opm = [], [], [], [], [], []
                for (k, shp, sd, meth), ra in by_key.items():
                    if k != kern or meth != a_m:
                        continue
                    rb = by_key[(k, shp, sd, b_m)]
                    p_rmdt.append((shp, float(ra['RMDT90']) - float(rb['RMDT90'])))
                    p_r04.append((shp, float(ra['revisit_frac_r04']) - float(rb['revisit_frac_r04'])))
                    p_nov.append((shp, float(ra['novelty_nn']) - float(rb['novelty_nn'])))
                    p_rlen.append((shp, float(ra['mean_round_len']) - float(rb['mean_round_len'])))
                    p_rep.append((shp, float(ra['n_replans_by_60']) - float(rb['n_replans_by_60'])))
                    p_opm.append((shp, float(ra['obs_per_meter']) - float(rb['obs_per_meter'])))

                u_rmdt = _unit_mean_map(p_rmdt, dup)
                u_r04 = _unit_mean_map(p_r04, dup)
                u_nov = _unit_mean_map(p_nov, dup)
                u_rlen = _unit_mean_map(p_rlen, dup)
                u_rep = _unit_mean_map(p_rep, dup)
                u_opm = _unit_mean_map(p_opm, dup)

                s_rmdt = _paired_summary(u_rmdt, n_boot)
                s_r04 = _paired_summary(u_r04, n_boot)
                s_nov = _paired_summary(u_nov, n_boot)
                s_rlen = _paired_summary(u_rlen, n_boot)
                s_rep = _paired_summary(u_rep, n_boot)
                s_opm = _paired_summary(u_opm, n_boot)

                units = sorted(u_rmdt)
                y = np.array([u_rmdt[u] for u in units])
                x_len = np.array([u_rlen[u] for u in units])
                x_r04 = np.array([u_r04[u] for u in units])
                int_len, slp_len, r2_len = _ols_simple(x_len, y)
                int_r04, slp_r04, r2_r04 = _ols_simple(x_r04, y)
                rho_len, _ = _safe_spearman(x_len, y)
                rho_r04, _ = _safe_spearman(x_r04, y)

                # Length-matched half split by median |Δmean_round_len|
                abs_gap = np.abs(x_len)
                med_gap = float(np.median(abs_gap))
                matched_mask = abs_gap <= med_gap
                unmatched_mask = abs_gap > med_gap
                rmdt_matched = float(np.median(y[matched_mask])) if matched_mask.any() else math.nan
                rmdt_unmatched = float(np.median(y[unmatched_mask])) if unmatched_mask.any() else math.nan
                gap_matched = float(np.median(abs_gap[matched_mask])) if matched_mask.any() else math.nan
                gap_unmatched = float(np.median(abs_gap[unmatched_mask])) if unmatched_mask.any() else math.nan

                mediation_rows.append(dict(
                    panel=panel_name, kernel=kern, pair=f'{a_m}_vs_{b_m}', n_units=len(units),
                    dRMDT90_med=s_rmdt['med'], dRMDT90_lo=s_rmdt['lo'], dRMDT90_hi=s_rmdt['hi'],
                    dRMDT90_p_raw=s_rmdt['p_raw'],
                    drevisit_r04_med=s_r04['med'], drevisit_r04_lo=s_r04['lo'], drevisit_r04_hi=s_r04['hi'],
                    drevisit_r04_p_raw=s_r04['p_raw'],
                    dnovelty_nn_med=s_nov['med'], dnovelty_nn_p_raw=s_nov['p_raw'],
                    dmean_round_len_med=s_rlen['med'], dn_replans_med=s_rep['med'],
                    dobs_per_meter_med=s_opm['med'],
                    ols_intercept_at_dlen0=int_len, ols_slope_dlen=slp_len, ols_r2_dlen=r2_len,
                    spearman_dlen_dRMDT90=rho_len,
                    ols_intercept_at_dr04_0=int_r04, ols_slope_dr04=slp_r04, ols_r2_dr04=r2_r04,
                    spearman_dr04_dRMDT90=rho_r04,
                    dRMDT90_len_matched_half=rmdt_matched, abs_dlen_matched_half=gap_matched,
                    dRMDT90_len_gap_half=rmdt_unmatched, abs_dlen_gap_half=gap_unmatched,
                ))

    return start_rows, revisit_summary_rows, mediation_rows


# ---------------------------------------------------------------------------------------------
# Module 5: Clean 2x2 diagnostic figure in CLAUDE.md aesthetics
# ---------------------------------------------------------------------------------------------

def plot_alternative_explanations(
    pool_contrasts: list[dict],
    len_rows: list[dict],
    rq1_revisit: list[dict],
    rq1_start: list[dict],
    rq2_start: list[dict],
    out_path: pathlib.Path,
) -> None:
    """Create a 2x2 summary figure of alternative explanations in the project's clean white style."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), facecolor='white')
    for ax in axes.ravel():
        ax.set_facecolor('white')
        ax.grid(True, color='#cccccc', alpha=0.25, linewidth=0.7)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        for sp in ('left', 'bottom'):
            ax.spines[sp].set_color('#cccccc')
        ax.tick_params(colors='#555555', labelsize=9)

    # Panel A: RQ2 pool selection-bias decomposition (dit630 / tsp_fill, E_arclen)
    ax = axes[0, 0]
    reg_order = ['S1_N1', 'S1_N16_median', 'S1_N16_best', 'A25_N1', 'A25_N16', 'A100_N1', 'A100_N16']
    reg_labels = ['S1\nN=1', 'S1 N=16\nmedian', 'S1 N=16\nbest', 'A25\nN=1', 'A25\nN=16', 'A100\nN=1', 'A100\nN=16']
    x = np.arange(len(reg_order), dtype=float)
    for offset, panel_name, col, marker in (
        (-0.16, 'VAL', '#1565C0', 'o'),
        (+0.16, 'CONF25', '#00C853', 's'),
    ):
        lut = {r['regime']: r for r in pool_contrasts
               if r['panel'] == panel_name and r['metric'] == 'E_arclen'
               and r['net'] == 'dit630' and r['baseline'] == 'tsp_fill'}
        ys = np.array([lut[rg]['factor'] for rg in reg_order], dtype=float)
        lo = np.array([lut[rg]['factor_lo'] for rg in reg_order], dtype=float)
        hi = np.array([lut[rg]['factor_hi'] for rg in reg_order], dtype=float)
        ax.errorbar(x + offset, ys, yerr=[ys - lo, hi - ys], fmt=marker, color=col,
                    capsize=3, markersize=6, lw=1.6, label=f'{panel_name} (dit630 / tsp_fill)')
    ax.axhline(1.0, color='#555555', ls='--', lw=1.0, alpha=0.8)
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels, fontsize=8.5)
    ax.set_ylabel('Paired E_arclen ratio (< 1 = dit630 better)', color='#1A1A2E', fontsize=9.5)
    ax.set_title('A. RQ2 Pool Selection Bias vs Prior Quality', color='#1A1A2E', fontsize=10.5, fontweight='bold')
    ax.legend(frameon=False, fontsize=8.5, loc='upper right')

    # Panel B: RQ2 path-length confound (dit630 / baseline length ratio vs E_arclen ratio, CONF25 + VAL)
    ax = axes[0, 1]
    specs_b = [
        ('all', 'S1_N16', 'ray', 'S1 N16\nvs ray'),
        ('all', 'A100_N16', 'ray', 'A100 N16\nvs ray'),
        ('all', 'S1_N16', 'tsp_fill', 'S1 N16\nvs tsp'),
        ('all', 'A100_N16', 'tsp_fill', 'A100 N16\nvs tsp'),
        ('non_organic', 'A100_N16', 'tsp_fill', 'A100 non-org\nvs tsp'),
        ('organic', 'A100_N16', 'tsp_fill', 'A100 organic\nvs tsp'),
    ]
    xb = np.arange(len(specs_b), dtype=float)
    w = 0.28
    for idx_p, (panel_name, col) in enumerate((('VAL', '#1565C0'), ('CONF25', '#00C853'))):
        l_vals, e_vals = [], []
        for sub, rg, bs, _ in specs_b:
            match = [r for r in len_rows if r['panel'] == panel_name and r['subset'] == sub
                     and r['regime'] == rg and r['net'] == 'dit630' and r['baseline'] == bs][0]
            l_vals.append(match['len_ratio'])
            e_vals.append(match['E_arclen_factor'])
        off = -w / 2 if idx_p == 0 else w / 2
        ax.bar(xb + off, l_vals, width=w * 0.9, color=col, alpha=0.45,
               label=f'{panel_name} length ratio')
        ax.plot(xb + off, e_vals, 'o-', color=col, lw=1.6, markersize=5,
                label=f'{panel_name} E_arclen ratio')
    ax.axhline(1.0, color='#555555', ls='--', lw=1.0, alpha=0.8)
    ax.set_xticks(xb)
    ax.set_xticklabels([s[3] for s in specs_b], fontsize=8)
    ax.set_ylabel('Ratio dit630 / baseline (< 1 = shorter / better)', color='#1A1A2E', fontsize=9.5)
    ax.set_title('B. RQ2 Path-Length Ratio vs E_arclen Ratio', color='#1A1A2E', fontsize=10.5, fontweight='bold')
    ax.legend(frameon=False, fontsize=7.8, ncol=2, loc='upper left')

    # Panel C: RQ1 Revisit fraction (r=0.04) vs RMDT90 under AK (VAL & CONF25)
    ax = axes[1, 0]
    label_offsets = {
        ('VAL', 'igreedy'): (6, -3),
        ('CONF25', 'igreedy'): (6, 2),
        ('VAL', 'dit630@0'): (6, 4),
        ('CONF25', 'dit630@0'): (6, -6),
        ('VAL', 'old500@0'): (-48, -2),
        ('CONF25', 'old500@0'): (6, 2),
        ('VAL', 'lin+A100'): (6, -6),
        ('CONF25', 'lin+A100'): (-48, 3),
        ('VAL', 'dit630+A25'): (-56, 7),
        ('CONF25', 'dit630+A25'): (6, -8),
        ('VAL', 'lawn'): (6, -2),
        ('CONF25', 'lawn'): (6, -2),
    }
    for panel_name, col, marker in (('VAL', '#1565C0', 'o'), ('CONF25', '#00C853', 's')):
        sub = [r for r in rq1_revisit if r['panel'] == panel_name and r['kernel'] == 'ak']
        xs = [r['revisit_r04_med'] * 100.0 for r in sub]
        ys = [r['RMDT90_med'] for r in sub]
        ax.scatter(xs, ys, color=col, marker=marker, s=48, alpha=0.9, label=f'{panel_name} (AK)')
        for r, xv, yv in zip(sub, xs, ys):
            key = (panel_name, r['method'])
            if key in label_offsets:
                dx, dy = label_offsets[key]
                ax.annotate(r['method'], (xv, yv), xytext=(dx, dy), textcoords='offset points',
                            fontsize=7.5, color='#1A1A2E')
    ax.set_xlim(64.5, 89.0)
    ax.set_xlabel('Round-to-round revisit fraction within r = 0.04 (%)', color='#1A1A2E', fontsize=9.5)
    ax.set_ylabel('Median RMDT90 (lower = faster recovery)', color='#1A1A2E', fontsize=9.5)
    ax.set_title('C. RQ1 Revisit Rate vs Recovery Time (AK)', color='#1A1A2E', fontsize=10.5, fontweight='bold')
    ax.legend(frameon=False, fontsize=8.5, loc='lower right')

    # Panel D: Start-position sensitivity (Near vs Far starts, CONF25 AK RQ1 & CONF25 RQ2)
    ax = axes[1, 1]
    rq1_items = [
        ('dit630+A25_vs_igreedy', 'AK: dit+A25\nvs igreedy'),
        ('dit630@0_vs_dit630+A25', 'AK: dit@0\nvs dit+A25'),
        ('dit630@0_vs_lin+A100', 'AK: dit@0\nvs lin+A100'),
        ('dit630@0_vs_lawn', 'AK: dit@0\nvs lawn'),
    ]
    xd = np.arange(len(rq1_items), dtype=float)
    lut_c = {r['contrast']: r for r in rq1_start
             if r['panel'] == 'CONF25' and r['kernel'] == 'ak' and r['metric'] == 'RMDT90'}
    near_y = np.array([lut_c[c]['near_med'] for c, _ in rq1_items], dtype=float)
    near_lo = np.array([lut_c[c]['near_lo'] for c, _ in rq1_items], dtype=float)
    near_hi = np.array([lut_c[c]['near_hi'] for c, _ in rq1_items], dtype=float)
    far_y = np.array([lut_c[c]['far_med'] for c, _ in rq1_items], dtype=float)
    far_lo = np.array([lut_c[c]['far_lo'] for c, _ in rq1_items], dtype=float)
    far_hi = np.array([lut_c[c]['far_hi'] for c, _ in rq1_items], dtype=float)
    ax.errorbar(xd - 0.14, near_y, yerr=[near_y - near_lo, near_hi - near_y], fmt='o',
                color='#1565C0', capsize=3, markersize=6, lw=1.6, label='Near start (closest seed)')
    ax.errorbar(xd + 0.14, far_y, yerr=[far_y - far_lo, far_hi - far_y], fmt='s',
                color='#00C853', capsize=3, markersize=6, lw=1.6, label='Far start (farthest seed)')
    ax.axhline(0.0, color='#555555', ls='--', lw=1.0, alpha=0.8)
    ax.set_xticks(xd)
    ax.set_xticklabels([lab for _, lab in rq1_items], fontsize=8.5)
    ax.set_ylabel('Paired ΔRMDT90 (< 0 = first method faster)', color='#1A1A2E', fontsize=9.5)
    ax.set_title('D. RQ1 Start-Position Sensitivity (CONF25, AK)', color='#1A1A2E', fontsize=10.5, fontweight='bold')
    ax.legend(frameon=False, fontsize=8.5, loc='upper right')

    fig.suptitle('Section 7a Audit of Alternative Explanations (RQ1 & RQ2, Exploratory)',
                 color='#1A1A2E', fontsize=12.5, fontweight='bold', y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor='white')
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------

def _default_rq2_panels(truth_val, truth_conf):
    return [
        ('VAL', RUNS_ROOT / 'e2_1_curves_val', e1s.DEFAULT_DUPLICATES, truth_val),
        ('CONF25', RUNS_ROOT / 'e2_5_curves_conf', {}, truth_conf),
    ]


def _default_rq1_panels(truth_val, truth_conf):
    return [
        ('VAL', RUNS_ROOT / 'e1_1_main_val', e1s.DEFAULT_DUPLICATES, truth_val),
        ('CONF25', RUNS_ROOT / 'e1_6_conf', {}, truth_conf),
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('command', choices=('rq2_pool', 'rq2_length_stage', 'rq2_start', 'rq1_confounds', 'all'))
    ap.add_argument('--out', type=pathlib.Path, default=DEFAULT_OUT,
                    help='Output directory (created if missing).')
    ap.add_argument('--n_boot', type=int, default=10_000,
                    help='Bootstrap replicates per CI (default: 10000).')
    a = ap.parse_args(argv)

    truth_val = aff._load_truth_grids('VAL')
    truth_conf = aff._load_truth_grids('CONF25')
    rq2_panels = _default_rq2_panels(truth_val, truth_conf)
    rq1_panels = _default_rq1_panels(truth_val, truth_conf)

    out = a.out
    out.mkdir(parents=True, exist_ok=True)

    pool_contrasts = len_rows = rq1_revisit = rq1_start = rq2_start = None
    if a.command in ('rq2_pool', 'all'):
        ps, pc, rerr = analyze_rq2_pool(rq2_panels, n_boot=a.n_boot)
        aff.write_csv(out / 'rq2_pool_diversity_summary.csv', ps)
        aff.write_csv(out / 'rq2_pool_decomposition_contrasts.csv', pc)
        pool_contrasts = pc
        print(f'[rq2_pool] summary={len(ps)} rows, contrasts={len(pc)} rows, max_repro_rel_err={rerr}')

    if a.command in ('rq2_length_stage', 'all'):
        lr, sr = analyze_rq2_length_and_stages(rq2_panels, n_boot=a.n_boot)
        aff.write_csv(out / 'rq2_length_confound.csv', lr)
        aff.write_csv(out / 'rq2_stage_s0_s1.csv', sr)
        len_rows = lr
        print(f'[rq2_length_stage] length={len(lr)} rows, stage={len(sr)} rows')

    if a.command in ('rq2_start', 'all'):
        st2 = analyze_rq2_start_sensitivity(rq2_panels, n_boot=a.n_boot)
        aff.write_csv(out / 'rq2_start_sensitivity.csv', st2)
        rq2_start = st2
        print(f'[rq2_start] rows={len(st2)}')

    if a.command in ('rq1_confounds', 'all'):
        st1, rev, med = analyze_rq1_confounds(rq1_panels, n_boot=a.n_boot)
        aff.write_csv(out / 'rq1_start_sensitivity.csv', st1)
        aff.write_csv(out / 'rq1_replanning_revisit_summary.csv', rev)
        aff.write_csv(out / 'rq1_replanning_mediation.csv', med)
        rq1_start, rq1_revisit = st1, rev
        print(f'[rq1_confounds] start={len(st1)} rows, revisit={len(rev)} rows, mediation={len(med)} rows')

    if a.command == 'all':
        plot_alternative_explanations(
            pool_contrasts, len_rows, rq1_revisit, rq1_start, rq2_start,
            out / 'fig_alternative_explanations.png',
        )
        print(f'[figure] wrote {out / "fig_alternative_explanations.png"}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
