"""Exploratory mechanistic, smoothness, anytime-Pareto, and 10-seed audit of W6 V2 (CFG=1 + cache).

Read-only CPU analysis over the finished W6 V2 runs (`e6_2_cfg_val`, `e6_2_cfg_conf`, `e6_2_time_val`).
Does not modify any locked/fingerprinted runner or write into any existing run directory.

Modules
-------
1. ``anytime``: Full anytime and wall-clock Pareto curves across K in {0(S1), 10, 25, 35, 50, 75,
   100, 150, 200, 300} for all shapes, GMMs, and non-GMMs (E_arclen and E_param), paired with
   measured wall-clock times from `e6_2_time_val` (explicitly tagging measured vs interpolated K).
2. ``families``: Stratified paired ratios `_c1 / Orig` across canonical shape families
   (`glyph`, `gmm`, `ana_poly`, `organic`, plus `all` and `non_gmm`) at K=0(S0/S1), 25, 100, 300
   and equal-time V2b.
3. ``mechanism``: Pool diversity & candidate geometry from stored `candidates_cp` (16 candidates/cell),
   plus multimodal GMM mode-coverage audit (exact `analyze_e27.missed_modes` on isolated components,
   all-component Mahalanobis coverage, missed probability mass, and target-support fraction).
4. ``smoothness``: P12 constant-speed physical smoothness (`jerk_phys = jerk_constant / L^3`,
   `acc_phys = acc_constant / L^2`, `jerk_param`, `curvature_p95`, `length`, `boundary`, `feasible`)
   at equal iterations (K=0, 25, 100, 300) and equal wall-clock time (V2b).
5. ``ten_seed``: 10-seed one-way random-effects variance decomposition (ICC) on CONF25 (`e6_2_cfg_conf`),
   asymptotic (m -> inf) TOST power audit explaining why V2a fails, non-GMM TOST check, and 3-seed
   vs 10-seed stability comparison.
6. ``figures``: Two publication-grade figures following CLAUDE.md visualization aesthetics.

Usage (CPU-only, read-only on runs/):
    python thesis_architecture/research_2026_12/analyze_w6_v2_mechanism.py all \
        --out Kontext/2026-12-19_autonome_forschung/w6/v2_mechanism
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from evaluation_full_matrix.viz import CMAP  # noqa: E402
from research_2026_12 import analyze_e2 as e2  # noqa: E402
from research_2026_12 import analyze_e27 as e27  # noqa: E402
from research_2026_12 import analyze_families_and_failures as aff  # noqa: E402
from research_2026_12 import analyze_seed_stability_and_rq2_figures as ssr  # noqa: E402
from research_2026_12 import analyze_w6 as w6  # noqa: E402
from research_2026_12 import confirm_shapes as cs  # noqa: E402
from research_2026_12 import ro_db  # noqa: E402
from research_2026_12.stats import (  # noqa: E402
    aggregate_units,
    paired_unit_differences,
    wilcoxon_units,
)

REPO = _HERE.parents[1]
BASE = REPO / 'Kontext' / '2026-12-19_autonome_forschung'
RUNS = BASE / 'runs'
DEFAULT_OUT = BASE / 'w6' / 'v2_mechanism'

NETS = ('old500', 'dit630', 'unet630')
STEPS = (0, 10, 25, 35, 50, 75, 100, 150, 200, 300)
MEASURED_STEPS = frozenset({0, 25, 100, 500})
FAMILIES = ('glyph', 'gmm', 'ana_poly', 'organic')

TEXT_DARK = '#1A1A2E'
TEXT_MUTED = '#555555'
SPINE_GREY = '#CCCCCC'
COLOR_ORIG = '#1565C0'
COLOR_V2 = '#00C853'

NET_COLORS = {
    'old500': '#6A1B9A',
    'dit630': '#00A651',
    'unet630': '#1565C0',
}


def _apply_style(ax):
    ax.set_facecolor('white')
    ax.grid(True, alpha=0.2, color='#888888', linestyle='-', linewidth=0.7)
    for spine in ax.spines.values():
        spine.set_color(SPINE_GREY)
        spine.set_linewidth(0.9)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
    ax.xaxis.label.set_color(TEXT_DARK)
    ax.yaxis.label.set_color(TEXT_DARK)
    ax.title.set_color(TEXT_DARK)


def _write_csv(path: pathlib.Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f'No rows to write for {path}')
    fieldnames = list(rows[0].keys())
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def _subset_match(shape: str, subset: str) -> bool:
    fam = aff.shape_family(shape)
    if subset == 'all':
        return True
    if subset == 'non_gmm':
        return fam != 'gmm'
    return fam == subset


def _time_at(times: dict, method: str, pool: int, it: int, solver: str = 'adam') -> tuple[float, str]:
    """Return (seconds, 'measured' | 'interpolated') at iteration `it` from measured wall times."""
    pts = sorted((k[3], v) for k, v in times.items() if k[:3] == (method, pool, solver))
    its, secs = np.array(pts, float).T
    if not its[0] <= it <= its[-1]:
        raise ValueError(f'iteration {it} outside measured range [{its[0]}, {its[-1]}] for {method}')
    kind = 'measured' if int(it) in {int(x) for x in its} else 'interpolated'
    return float(np.interp(float(it), its, secs)), kind


def _v2b_budgets(times: dict, stored_steps: tuple[int, ...] = STEPS) -> dict[str, dict]:
    """Recompute the pre-registered V2b rounded-down budget K_v2b for each net."""
    out = {}
    for net in NETS:
        target = times[net, 16, 'adam', 25]
        k_eq = w6.equal_time_budget(times, target, f'{net}_c1', 16)
        k_below = w6.neighbours(k_eq, stored_steps)[0]
        t_c1, kind = _time_at(times, f'{net}_c1', 16, k_below)
        out[net] = dict(
            target_seconds=float(target),
            k_equal_time=float(k_eq),
            k_v2b=int(k_below),
            v2b_seconds=float(t_c1),
            v2b_time_kind=kind,
            raw_time_factor=float(times[f'{net}_c1', 16, 'adam', 0] / times[net, 16, 'adam', 0]),
        )
    return out


def _paired_log_ratio(a_map: dict, b_map: dict, n_boot: int = 5000, seed: int = 0) -> dict:
    """Paired unit-aggregated log ratio exp(median(log(a/b))) with 95% cluster-bootstrap CI."""
    la = {k: math.log(v) for k, v in a_map.items() if np.isfinite(v) and v > 0}
    lb = {k: math.log(v) for k, v in b_map.items() if np.isfinite(v) and v > 0}
    keys = sorted(set(la) & set(lb))
    if not keys:
        return dict(n_units=0, n_pairs=0, factor=math.nan, lo=math.nan, hi=math.nan,
                    mean_factor=math.nan, n_better=0, n_worse=0, p_wilcoxon=math.nan)
    la_f = {k: la[k] for k in keys}
    lb_f = {k: lb[k] for k in keys}
    units, diff = paired_unit_differences(la_f, lb_f)
    ci = aff._boot_ci(diff, n_boot=n_boot, seed=seed, stat_name='median')
    w = wilcoxon_units(diff)
    return dict(
        n_units=int(len(units)),
        n_pairs=int(len(keys)),
        factor=float(math.exp(ci['estimate'])),
        lo=float(math.exp(ci['lo'])),
        hi=float(math.exp(ci['hi'])),
        mean_factor=float(math.exp(float(np.mean(diff)))),
        n_better=int(np.sum(diff < 0)),
        n_worse=int(np.sum(diff > 0)),
        p_wilcoxon=float(w['p']),
    )


def _agg_dict(val_map: dict) -> tuple[list, np.ndarray]:
    ks = sorted(val_map)
    return aggregate_units([float(val_map[k]) for k in ks], [k[0] for k in ks])


def _paired_diff(a_map: dict, b_map: dict, n_boot: int = 5000, seed: int = 0) -> dict:
    """Paired unit-aggregated additive difference median(a - b) and mean(a - b) with 95% CI."""
    keys = sorted(set(a_map) & set(b_map))
    if not keys:
        return dict(n_units=0, n_pairs=0, median_a=math.nan, median_b=math.nan,
                    mean_a=math.nan, mean_b=math.nan, diff_median=math.nan,
                    diff_lo=math.nan, diff_hi=math.nan, diff_mean=math.nan,
                    n_lower=0, n_higher=0, p_wilcoxon=math.nan)
    af = {k: float(a_map[k]) for k in keys}
    bf = {k: float(b_map[k]) for k in keys}
    ua, va = _agg_dict(af)
    ub, vb = _agg_dict(bf)
    assert ua == ub
    units, diff = paired_unit_differences(af, bf)
    ci = aff._boot_ci(diff, n_boot=n_boot, seed=seed, stat_name='median')
    w = wilcoxon_units(diff)
    return dict(
        n_units=int(len(units)),
        n_pairs=int(len(keys)),
        median_a=float(np.median(va)),
        median_b=float(np.median(vb)),
        mean_a=float(np.mean(va)),
        mean_b=float(np.mean(vb)),
        diff_median=float(ci['estimate']),
        diff_lo=float(ci['lo']),
        diff_hi=float(ci['hi']),
        diff_mean=float(np.mean(diff)),
        n_lower=int(np.sum(diff < 0)),
        n_higher=int(np.sum(diff > 0)),
        p_wilcoxon=float(w['p']),
    )


def _unit_median_ci(val_map: dict, n_boot: int = 5000, seed: int = 0) -> dict:
    if not val_map:
        return dict(median=math.nan, lo=math.nan, hi=math.nan, n_units=0)
    units, vals = _agg_dict({k: float(v) for k, v in val_map.items()})
    ci = aff._boot_ci(vals, n_boot=n_boot, seed=seed, stat_name='median')
    return dict(median=float(ci['estimate']), lo=float(ci['lo']), hi=float(ci['hi']), n_units=int(len(units)))


def load_density_grids(shape_set: str, resolution: int = 64) -> dict[str, np.ndarray]:
    """Load [0, 1]-normalized target density grids (64x64) read-only for VAL or CONF25."""
    if shape_set == 'CONF25':
        return {name: cs.grid(params, resolution) for name, _, _, params in cs.definitions()}
    with ro_db.ro_connect(cs.DB) as db:
        rows = db.execute(
            "SELECT DISTINCT shape_name, density_params FROM ergodic_pairs WHERE split='val'"
        ).fetchall()
    return {name: cs.grid(json.loads(params), resolution) for name, params in rows}


def _rows_by_key(rows: list[dict]) -> dict[tuple, dict]:
    """Index curves.csv rows by (method, stage, iterations) -> {(shape, seed): row}."""
    out: dict[tuple, dict] = defaultdict(dict)
    for r in rows:
        grp = (r['method'], r['stage'], int(r['iterations']))
        sub = (r['shape'], int(r['seed']))
        if sub in out[grp]:
            raise ValueError(f'Duplicate curve row for {grp + sub}')
        out[grp][sub] = r
    return dict(out)


def _extract_map(indexed: dict, method: str, stage: str, it: int, fn, subset: str = 'all') -> dict:
    """Return {(density(shape), shape, seed): fn(row)} filtered to `subset`."""
    grp = indexed.get((method, stage, it))
    if not grp:
        return {}
    out = {}
    for (shape, seed), r in grp.items():
        if _subset_match(shape, subset):
            val = fn(r)
            if val is not None and np.isfinite(val):
                out[(e2.density(shape), shape, seed)] = float(val)
    return out


def analyze_anytime(panels: dict[str, dict], times: dict, n_boot: int = 5000) -> list[dict]:
    """Full anytime & wall-clock Pareto curves across K=0..300 for all/gmm/non_gmm."""
    out = []
    for panel, idx in panels.items():
        for net in NETS:
            c1 = f'{net}_c1'
            for subset in ('all', 'gmm', 'non_gmm'):
                for metric in ('E_arclen', 'E_param'):
                    for it in STEPS:
                        st = 'S1' if it == 0 else 'S3'
                        orig_m = _extract_map(idx, net, st, it, lambda r, col=metric: float(r[col]), subset)
                        c1_m = _extract_map(idx, c1, st, it, lambda r, col=metric: float(r[col]), subset)
                        mo = _unit_median_ci(orig_m, n_boot=n_boot)
                        mc = _unit_median_ci(c1_m, n_boot=n_boot)
                        ratio = _paired_log_ratio(c1_m, orig_m, n_boot=n_boot)
                        t_orig, k_orig = _time_at(times, net, 16, it)
                        t_c1, k_c1 = _time_at(times, c1, 16, it)
                        out.append(dict(
                            panel=panel, net=net, subset=subset, metric=metric, iterations=it,
                            stage=st,
                            seconds_orig=t_orig, time_kind_orig=k_orig,
                            seconds_c1=t_c1, time_kind_c1=k_c1,
                            median_orig=mo['median'], lo_orig=mo['lo'], hi_orig=mo['hi'],
                            median_c1=mc['median'], lo_c1=mc['lo'], hi_c1=mc['hi'],
                            **ratio,
                        ))
    return out


def analyze_families(panels: dict[str, dict], times: dict, n_boot: int = 5000) -> list[dict]:
    """Family-stratified paired ratios _c1 / Orig across S0, S1, K=25, K=100, K=300, and V2b."""
    v2b = _v2b_budgets(times)
    out = []
    subsets = ('all', 'non_gmm', *FAMILIES)
    for panel, idx in panels.items():
        for net in NETS:
            c1 = f'{net}_c1'
            k_v2b = v2b[net]['k_v2b']
            contrasts = (
                ('K0_S0', 'S0', 0, 'S0', 0),
                ('K0_S1', 'S1', 0, 'S1', 0),
                ('K25', 'S3', 25, 'S3', 25),
                ('K100', 'S3', 100, 'S3', 100),
                ('K300', 'S3', 300, 'S3', 300),
                ('V2b_equal_time', 'S3', k_v2b, 'S3', 25),
            )
            for label, st_a, it_a, st_b, it_b in contrasts:
                for subset in subsets:
                    for metric in ('E_arclen', 'E_param'):
                        am = _extract_map(idx, c1, st_a, it_a, lambda r, col=metric: float(r[col]), subset)
                        bm = _extract_map(idx, net, st_b, it_b, lambda r, col=metric: float(r[col]), subset)
                        res = _paired_log_ratio(am, bm, n_boot=n_boot)
                        out.append(dict(
                            panel=panel, net=net, contrast=label, it_c1=it_a, it_orig=it_b,
                            subset=subset, metric=metric, small_n=bool(res['n_units'] <= 10),
                            **res,
                        ))
    return out


def pool_diversity_cp(candidates_cp: np.ndarray) -> dict:
    """Geometry and diversity of a (N, nxi, 2) candidate control-point pool."""
    cp = np.asarray(candidates_cp, dtype=np.float64)
    if cp.ndim != 3 or cp.shape[0] < 2:
        raise ValueError(f'Expected (N>=2, nxi, 2) candidates_cp, got {cp.shape}')
    n = cp.shape[0]
    flat = cp.reshape(n, -1)
    # Pairwise RMS displacement per control point across all N*(N-1)/2 unordered pairs
    diff = cp[:, None, :, :] - cp[None, :, :, :]  # (N, N, nxi, 2)
    pair_rms = np.sqrt(np.mean(np.sum(diff * diff, axis=-1), axis=-1))  # (N, N)
    iu = np.triu_indices(n, k=1)
    mean_pair_rms = float(np.mean(pair_rms[iu]))
    centroid_rms = float(np.mean(np.sqrt(np.mean(np.sum((cp - cp.mean(axis=0, keepdims=True)) ** 2, axis=-1), axis=-1))))
    # Control-point polygon length & domain violation across pool
    seg = np.linalg.norm(np.diff(cp, axis=1), axis=-1)
    poly_len = np.sum(seg, axis=1)
    oob_mask = np.any((cp < 0.0) | (cp > 1.0), axis=(1, 2))
    oob_max = float(np.max(np.maximum(0.0, np.maximum(-cp, cp - 1.0))))
    # Effective rank of centered candidate matrix (participation ratio of singular values)
    centered = flat - flat.mean(axis=0, keepdims=True)
    if float(np.max(np.abs(centered))) <= 1e-12:
        eff_rank = 0.0
    else:
        s = np.linalg.svd(centered, compute_uv=False)
        s2 = s * s
        eff_rank = float((s2.sum() ** 2) / np.sum(s2 * s2)) if s2.sum() > 1e-24 else 0.0
    return dict(
        pool_pair_rms=mean_pair_rms,
        pool_centroid_rms=centroid_rms,
        pool_eff_rank=eff_rank,
        pool_poly_len_mean=float(np.mean(poly_len)),
        pool_poly_len_cv=float(np.std(poly_len) / np.mean(poly_len)) if np.mean(poly_len) > 0 else 0.0,
        pool_cp_oob_frac=float(np.mean(oob_mask)),
        pool_cp_oob_max=oob_max,
    )


def trajectory_support_metrics(xy: np.ndarray, grid64: np.ndarray, thresh: float = 0.10) -> dict:
    """Evaluate how much of trajectory `xy` lies on the target density support `grid64` (normalized max=1)."""
    pts = np.asarray(xy, dtype=np.float64)
    g = np.asarray(grid64, dtype=np.float64)
    res = g.shape[0]
    in_box = (pts[:, 0] >= 0.0) & (pts[:, 0] <= 1.0) & (pts[:, 1] >= 0.0) & (pts[:, 1] <= 1.0)
    ix = np.clip(np.floor(pts[:, 0] * res).astype(int), 0, res - 1)
    iy = np.clip(np.floor(pts[:, 1] * res).astype(int), 0, res - 1)
    vals = np.where(in_box, g[iy, ix], 0.0)
    return dict(
        fg_support_frac=float(np.mean(vals >= thresh)),
        mean_pdf=float(np.mean(vals)),
        oob_point_frac=float(np.mean(~in_box)),
    )


def all_gmm_mode_coverage(path: np.ndarray, means, covs, weights) -> dict:
    """Evaluate minimum Mahalanobis distance from dense path to ALL GMM components (not only isolated)."""
    x = np.asarray(path, dtype=np.float64)
    mu = np.asarray(means, dtype=np.float64)
    c = np.asarray(covs, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    missed = []
    min_d = []
    for i in range(len(mu)):
        z = np.linalg.solve(np.linalg.cholesky(c[i]), (x - mu[i]).T).T
        a, b = z[:-1], np.diff(z, axis=0)
        norm = (b * b).sum(1)
        t = np.divide(-(a * b).sum(1), norm, out=np.zeros_like(norm), where=norm > 0)
        d2 = float(((a + t.clip(0.0, 1.0)[:, None] * b) ** 2).sum(1).min())
        min_d.append(math.sqrt(max(0.0, d2)))
        missed.append(d2 > 4.0 + 1e-10)
    missed_arr = np.asarray(missed, dtype=bool)
    return dict(
        n_modes=int(len(mu)),
        all_missed_frac=float(np.mean(missed_arr)),
        all_missed_mass=float(np.sum(w[missed_arr])),
        any_mode_missed=float(np.any(missed_arr)),
        mean_min_mahal=float(np.mean(min_d)),
        max_min_mahal=float(np.max(min_d)),
    )


def _gmm_family_parameters(parameters: dict) -> dict:
    """Glyphs also use Gaussian components. Restrict the mode test to the six GMM targets."""
    selected = {name: params for name, params in parameters.items() if _subset_match(name, 'gmm')}
    if len(selected) != 6:
        raise ValueError(f'Expected six GMM-family targets, found {len(selected)}')
    return selected


def analyze_cells_mechanism(
    run_dirs: dict[str, pathlib.Path],
    times: dict,
    n_boot: int = 5000,
) -> tuple[list[dict], list[dict], dict]:
    """Read stored cell JSONs to audit pool diversity, support geometry, and GMM mode coverage."""
    v2b = _v2b_budgets(times)
    pool_rows = []
    gmm_rows = []
    case_store: dict[str, dict] = {}

    for panel, run_dir in run_dirs.items():
        grids = load_density_grids(panel, resolution=64)
        gmms = _gmm_family_parameters(e27.gmm_parameters(panel))
        cells_dir = run_dir / 'cells'

        # Per-cell scalar maps keyed by (metric_name, method) -> {(density, shape, seed): val}
        pool_metrics: dict[tuple[str, str], dict] = defaultdict(dict)
        # GMM mode metrics keyed by (metric_name, method, it) -> {(density, shape, seed): val}
        gmm_metrics: dict[tuple[str, str, int], dict] = defaultdict(dict)

        mode_iters = (0, 10, 25, 50, 75, 100, 200, 300)
        n_cells = 0

        for path in sorted(cells_dir.glob('*.json')):
            cell = json.loads(path.read_text(encoding='utf-8'))
            n_cells += 1
            meta = cell[0]
            shape = meta['shape']
            seed = int(meta['seed'])
            method = meta['method']
            key = (e2.density(shape), shape, seed)

            by_stage_it = {(r['stage'], int(r['iterations'])): r for r in cell}
            s0 = by_stage_it['S0', 0]
            s1 = by_stage_it['S1', 0]
            k25 = by_stage_it['S3', 25]

            # Pool geometry from S1 candidates_cp
            pgeo = pool_diversity_cp(np.asarray(s1['candidates_cp'], dtype=np.float64))
            for k_name, v in pgeo.items():
                pool_metrics[k_name, method][key] = v

            # S0/S1 geometry & feasibility
            pool_metrics['raw_start_error', method][key] = float(s0['raw_start_error'])
            pool_metrics['s0_to_s1_ratio', method][key] = float(s1['E_arclen']) / max(float(s0['E_arclen']), 1e-12)
            pool_metrics['s1_valid_frac', method][key] = float(s1['spatially_valid_count']) / float(s1['pool'])
            pool_metrics['s1_winner_feasible', method][key] = float(bool(s1['feasible']))
            pool_metrics['s1_boundary_hits', method][key] = float(s1['boundary'])
            pool_metrics['s1_length', method][key] = float(s1['length'])
            pool_metrics['k25_length', method][key] = float(k25['length'])

            # Trajectory support on 64x64 target density grid (S1 and K25)
            g64 = grids[shape]
            sup_s1 = trajectory_support_metrics(np.asarray(s1['winner_xy'], dtype=np.float64), g64)
            sup_25 = trajectory_support_metrics(np.asarray(k25['winner_xy'], dtype=np.float64), g64)
            pool_metrics['s1_fg_support', method][key] = sup_s1['fg_support_frac']
            pool_metrics['s1_mean_pdf', method][key] = sup_s1['mean_pdf']
            pool_metrics['k25_fg_support', method][key] = sup_25['fg_support_frac']
            pool_metrics['k25_mean_pdf', method][key] = sup_25['mean_pdf']

            # GMM mode coverage across iterations
            if _subset_match(shape, 'gmm'):
                start = np.array([meta['start_x'], meta['start_y']], dtype=np.float64)
                means, covs, weights = gmms[shape]
                for it in mode_iters:
                    r = by_stage_it[('S1' if it == 0 else 'S3'), it]
                    xy = np.asarray(r['winner_xy'], dtype=np.float64)
                    # Note: winner_xy is already the dense 200-point spline evaluation (let's verify shape)
                    cov_all = all_gmm_mode_coverage(xy, means, covs, weights)
                    iso = list(e27.missed_modes(xy, start, means, covs, weights))
                    iso_miss_frac = float(np.mean([m for _, m, _, _ in iso])) if iso else math.nan
                    sup = trajectory_support_metrics(xy, g64)
                    gmm_metrics['all_missed_frac', method, it][key] = cov_all['all_missed_frac']
                    gmm_metrics['all_missed_mass', method, it][key] = cov_all['all_missed_mass']
                    gmm_metrics['any_mode_missed', method, it][key] = cov_all['any_mode_missed']
                    gmm_metrics['mean_min_mahal', method, it][key] = cov_all['mean_min_mahal']
                    if np.isfinite(iso_miss_frac):
                        gmm_metrics['iso_missed_frac', method, it][key] = iso_miss_frac
                    gmm_metrics['fg_support_frac', method, it][key] = sup['fg_support_frac']
                    gmm_metrics['mean_pdf', method, it][key] = sup['mean_pdf']
                    gmm_metrics['length', method, it][key] = float(r['length'])

            # Store CONF25 case trajectories (seed 0..9) for later worst-GMM / best-old500 figure
            if panel == 'CONF25':
                base_net = method[:-3] if method.endswith('_c1') else method
                k_v2b = v2b[base_net]['k_v2b']
                case_store.setdefault((shape, seed, method), dict(
                    start=(float(meta['start_x']), float(meta['start_y'])),
                    E_arclen_0=float(s1['E_arclen']),
                    E_arclen_25=float(k25['E_arclen']),
                    E_arclen_v2b=float(by_stage_it['S3', k_v2b]['E_arclen']),
                    xy_0=np.asarray(s1['winner_xy'], dtype=np.float32),
                    xy_25=np.asarray(k25['winner_xy'], dtype=np.float32),
                    xy_v2b=np.asarray(by_stage_it['S3', k_v2b]['winner_xy'], dtype=np.float32),
                ))

        # Aggregate pool/geometry metrics across subsets (all, gmm, non_gmm)
        ratio_metrics = (
            'pool_pair_rms', 'pool_centroid_rms', 'pool_eff_rank', 'pool_poly_len_mean',
            'pool_poly_len_cv', 's0_to_s1_ratio', 's1_length', 'k25_length',
            's1_mean_pdf', 'k25_mean_pdf',
        )
        diff_metrics = (
            'pool_pair_rms', 'pool_eff_rank', 'pool_cp_oob_frac', 'raw_start_error',
            's1_valid_frac', 's1_winner_feasible', 's1_boundary_hits',
            's1_fg_support', 'k25_fg_support', 's1_mean_pdf', 'k25_mean_pdf',
            's1_length', 'k25_length', 's0_to_s1_ratio',
        )
        for net in NETS:
            c1 = f'{net}_c1'
            for subset in ('all', 'gmm', 'non_gmm'):
                for mname in diff_metrics:
                    am = {k: v for k, v in pool_metrics[mname, c1].items() if _subset_match(k[1], subset)}
                    bm = {k: v for k, v in pool_metrics[mname, net].items() if _subset_match(k[1], subset)}
                    dres = _paired_diff(am, bm, n_boot=n_boot)
                    rres = (_paired_log_ratio(am, bm, n_boot=n_boot)
                            if mname in ratio_metrics else dict(factor=math.nan, lo=math.nan, hi=math.nan))
                    pool_rows.append(dict(
                        panel=panel, net=net, subset=subset, metric=mname,
                        median_c1=dres['median_a'], median_orig=dres['median_b'],
                        mean_c1=dres['mean_a'], mean_orig=dres['mean_b'],
                        diff_median=dres['diff_median'], diff_lo=dres['diff_lo'], diff_hi=dres['diff_hi'],
                        diff_mean=dres['diff_mean'],
                        ratio_factor=rres['factor'], ratio_lo=rres['lo'], ratio_hi=rres['hi'],
                        n_units=dres['n_units'], n_pairs=dres['n_pairs'],
                        n_lower=dres['n_lower'], n_higher=dres['n_higher'],
                        p_wilcoxon=dres['p_wilcoxon'],
                    ))

        # Aggregate GMM mode metrics across iterations + equal-time V2b
        gmm_metric_names = (
            'all_missed_frac', 'all_missed_mass', 'any_mode_missed',
            'iso_missed_frac', 'mean_min_mahal', 'fg_support_frac', 'mean_pdf', 'length',
        )
        for net in NETS:
            c1 = f'{net}_c1'
            k_v2b = v2b[net]['k_v2b']
            eval_pairs = [(f'K{it}', it, it) for it in mode_iters] + [('V2b_equal_time', k_v2b, 25)]
            for label, it_a, it_b in eval_pairs:
                for mname in gmm_metric_names:
                    am = gmm_metrics[mname, c1, it_a]
                    bm = gmm_metrics[mname, net, it_b]
                    if mname != 'iso_missed_frac':
                        expected = {(e2.density(s), s, i) for s in gmms
                                    for i in range(10 if panel == 'CONF25' else 3)}
                        if am.keys() != expected or bm.keys() != expected:
                            raise ValueError(f'Incomplete GMM panel for {panel} {net} {label} {mname}')
                    dres = _paired_diff(am, bm, n_boot=n_boot)
                    gmm_rows.append(dict(
                        panel=panel, net=net, contrast=label, it_c1=it_a, it_orig=it_b,
                        metric=mname,
                        median_c1=dres['median_a'], median_orig=dres['median_b'],
                        mean_c1=dres['mean_a'], mean_orig=dres['mean_b'],
                        diff_median=dres['diff_median'], diff_lo=dres['diff_lo'], diff_hi=dres['diff_hi'],
                        diff_mean=dres['diff_mean'],
                        n_units=dres['n_units'], n_pairs=dres['n_pairs'],
                        n_lower=dres['n_lower'], n_higher=dres['n_higher'],
                        p_wilcoxon=dres['p_wilcoxon'],
                    ))

    return pool_rows, gmm_rows, case_store


def analyze_smoothness(panels: dict[str, dict], times: dict, n_boot: int = 5000) -> list[dict]:
    """P12 physical smoothness & feasibility comparison of _c1 vs Orig (same K and equal-time V2b)."""
    v2b = _v2b_budgets(times)
    out = []

    def _phys_acc(r):
        L = float(r['length'])
        return float(r['acc_constant']) / (L * L) if L > 0 else math.nan

    def _phys_jerk(r):
        L = float(r['length'])
        return float(r['jerk_constant']) / (L * L * L) if L > 0 else math.nan

    metrics = (
        ('jerk_param', lambda r: float(r['jerk_param']), True),
        ('jerk_constant', lambda r: float(r['jerk_constant']), True),
        ('jerk_phys', _phys_jerk, True),
        ('acc_phys', _phys_acc, True),
        ('curvature_p95', lambda r: float(r['curvature_p95']), True),
        ('length', lambda r: float(r['length']), True),
        ('boundary', lambda r: float(r['boundary']), False),
        ('feasible', lambda r: 1.0 if str(r['feasible']) == 'True' else 0.0, False),
    )

    for panel, idx in panels.items():
        for net in NETS:
            c1 = f'{net}_c1'
            k_v2b = v2b[net]['k_v2b']
            contrasts = (
                ('K0_S1', 'S1', 0, 'S1', 0),
                ('K25', 'S3', 25, 'S3', 25),
                ('K100', 'S3', 100, 'S3', 100),
                ('K300', 'S3', 300, 'S3', 300),
                ('V2b_equal_time', 'S3', k_v2b, 'S3', 25),
            )
            for label, st_a, it_a, st_b, it_b in contrasts:
                for mname, fn, is_pos in metrics:
                    am = _extract_map(idx, c1, st_a, it_a, fn, 'all')
                    bm = _extract_map(idx, net, st_b, it_b, fn, 'all')
                    dres = _paired_diff(am, bm, n_boot=n_boot)
                    rres = (_paired_log_ratio(am, bm, n_boot=n_boot)
                            if is_pos else dict(factor=math.nan, lo=math.nan, hi=math.nan, mean_factor=math.nan))
                    out.append(dict(
                        panel=panel, net=net, contrast=label, it_c1=it_a, it_orig=it_b,
                        metric=mname,
                        median_c1=dres['median_a'], median_orig=dres['median_b'],
                        mean_c1=dres['mean_a'], mean_orig=dres['mean_b'],
                        ratio_factor=rres['factor'], ratio_lo=rres['lo'], ratio_hi=rres['hi'],
                        diff_median=dres['diff_median'], diff_mean=dres['diff_mean'],
                        n_units=dres['n_units'], n_pairs=dres['n_pairs'],
                        n_lower=dres['n_lower'], n_higher=dres['n_higher'],
                        p_wilcoxon=dres['p_wilcoxon'],
                    ))
    return out


def analyze_ten_seed_icc_tost(conf_idx: dict, times: dict, n_boot: int = 5000) -> list[dict]:
    """10-seed ANOVA ICC, asymptotic TOST power, non-GMM TOST, and 3-seed vs 10-seed check on CONF25."""
    v2b = _v2b_budgets(times)
    out = []
    for net in NETS:
        c1 = f'{net}_c1'
        k_v2b = v2b[net]['k_v2b']
        contrasts = (
            ('K0_S1', 'S1', 0, 'S1', 0),
            ('K25', 'S3', 25, 'S3', 25),
            ('K100', 'S3', 100, 'S3', 100),
            ('V2b_equal_time', 'S3', k_v2b, 'S3', 25),
        )
        for label, st_a, it_a, st_b, it_b in contrasts:
            for subset in ('all', 'non_gmm', 'gmm'):
                am = _extract_map(conf_idx, c1, st_a, it_a, lambda r: float(r['E_arclen']), subset)
                bm = _extract_map(conf_idx, net, st_b, it_b, lambda r: float(r['E_arclen']), subset)
                keys = sorted(set(am) & set(bm))
                # Per-observation log ratios
                vals = [math.log(am[k] / bm[k]) for k in keys]
                units = [k[0] for k in keys]
                icc = ssr.unbalanced_anova_icc(vals, units, m_nominal=10)
                # Unit-level TOST at 10 seeds
                la = {k: math.log(am[k]) for k in keys}
                lb = {k: math.log(bm[k]) for k in keys}
                _, unit_diff = paired_unit_differences(la, lb)
                t05 = w6.tost(unit_diff, 0.05)
                t10 = w6.tost(unit_diff, 0.10)
                # Asymptotic m -> inf TOST power (using between-shape SD only)
                sd_b = float(icc['sd_between'])
                n_u = int(icc['n_units'])
                pow05_10 = w6.tost_power(t05['sd_log'], n_u, 0.05) if t05['sd_log'] > 0 else 1.0
                pow05_inf = w6.tost_power(sd_b, n_u, 0.05) if (np.isfinite(sd_b) and sd_b > 0) else 1.0
                pow10_inf = w6.tost_power(sd_b, n_u, 0.10) if (np.isfinite(sd_b) and sd_b > 0) else 1.0
                # 3-seed (seeds 0..2) vs 10-seed (seeds 0..9) comparison
                am3 = {k: v for k, v in am.items() if k[2] in (0, 1, 2)}
                bm3 = {k: v for k, v in bm.items() if k[2] in (0, 1, 2)}
                r10 = _paired_log_ratio(am, bm, n_boot=n_boot)
                r3 = _paired_log_ratio(am3, bm3, n_boot=n_boot)
                ci_w10 = math.log(r10['hi'] / r10['lo']) if r10['lo'] > 0 else math.nan
                ci_w3 = math.log(r3['hi'] / r3['lo']) if r3['lo'] > 0 else math.nan
                out.append(dict(
                    net=net, contrast=label, subset=subset,
                    n_units=n_u, n_obs=int(icc['n_obs']),
                    var_between=float(icc['var_between']),
                    var_within=float(icc['var_within']),
                    sd_between=sd_b,
                    sd_within=float(icc['sd_within']),
                    icc=float(icc['icc']),
                    shape_var_share_at_10=float(icc['shape_var_share_at_m']),
                    se_gain_10_to_inf_pct=float(icc['se_gain_m_to_inf_pct']),
                    tost_mean_factor=t05['mean_factor'],
                    tost_lo90=t05['lo90'], tost_hi90=t05['hi90'],
                    tost_sd_log=t05['sd_log'],
                    p_tost_05=t05['p_tost'], p_tost_10=t10['p_tost'],
                    power_05_at_10=pow05_10, power_05_at_inf=pow05_inf, power_10_at_inf=pow10_inf,
                    factor_10seeds=r10['factor'], lo_10seeds=r10['lo'], hi_10seeds=r10['hi'],
                    factor_3seeds=r3['factor'], lo_3seeds=r3['lo'], hi_3seeds=r3['hi'],
                    rel_diff_3_vs_10_pct=100.0 * (r3['factor'] / r10['factor'] - 1.0) if r10['factor'] > 0 else math.nan,
                    ci_width_ratio_3_over_10=ci_w3 / ci_w10 if (ci_w10 and ci_w10 > 0) else math.nan,
                ))
    return out


def verify_reproduction(out_dir: pathlib.Path, fam_rows: list[dict], times: dict) -> dict:
    """Verify exact reproduction of existing w6/v2_conf/v2_primary.csv and w6/v2_val/v2_primary.csv."""
    max_diff = 0.0
    checked = 0
    for panel, sub in (('CONF25', 'v2_conf'), ('VAL', 'v2_val')):
        ref_path = BASE / 'w6' / sub / 'v2_primary.csv'
        if not ref_path.exists():
            continue
        ref_rows = e2.read(ref_path)
        by_key = {(r['panel'], r['net'], r['contrast'], r['subset'], r['metric']): r for r in fam_rows}
        for rr in ref_rows:
            net = rr['b']
            cname = 'K25' if rr['family'] == 'V2a' else 'V2b_equal_time'
            mine = by_key.get((panel, net, cname, 'all', rr['metric']))
            if mine is not None:
                d = abs(float(mine['factor']) - float(rr['factor']))
                max_diff = max(max_diff, d)
                checked += 1
    return dict(checked_primary_cells=checked, max_abs_factor_diff=max_diff)


def plot_mechanism_pareto(
    out_path: pathlib.Path,
    anytime_rows: list[dict],
    fam_rows: list[dict],
    gmm_rows: list[dict],
    smooth_rows: list[dict],
):
    """2x2 summary figure: wall-clock Pareto, family breakdown, GMM mode coverage, P12 smoothness."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.4), layout='constrained')
    fig.patch.set_facecolor('white')
    fig.suptitle(
        'W6 V2 (CFG=1 + Cached Conditioning) · CONF25 quality and VAL timing',
        fontsize=11.5, fontweight='bold', color=TEXT_DARK,
    )

    # Panel (a): CONF25 Wall-clock Pareto (all shapes, E_arclen)
    ax = axes[0, 0]
    _apply_style(ax)
    for net in NETS:
        sub = [r for r in anytime_rows
               if r['panel'] == 'CONF25' and r['net'] == net and r['subset'] == 'all' and r['metric'] == 'E_arclen']
        sub.sort(key=lambda r: int(r['iterations']))
        col = NET_COLORS[net]
        ax.plot([r['seconds_orig'] for r in sub], [r['median_orig'] for r in sub],
                color=col, ls='--', lw=1.7, marker='o', ms=4.0, alpha=0.65, label=f'{net} CFG=2')
        ax.plot([r['seconds_c1'] for r in sub], [r['median_c1'] for r in sub],
                color=col, ls='-', lw=2.3, marker='s', ms=4.5, alpha=0.95, label=f'{net} CFG=1 (V2)')
    ax.set_yscale('log')
    ax.set_xlabel('VAL time [s], measured or interpolated (N = 16, K = 0..300)')
    ax.set_ylabel('Median E_arclen (CONF25, 25 densities, 10 starts)')
    ax.set_title('(a) Quality vs. time (lower left is better)', fontsize=10, fontweight='bold')
    ax.legend(fontsize=7.5, ncol=2, frameon=True, facecolor='white', edgecolor=SPINE_GREY)

    # Panel (b): CONF25 Family breakdown at K=25 vs V2b equal-time (E_arclen)
    ax = axes[0, 1]
    _apply_style(ax)
    fams = ('glyph', 'ana_poly', 'organic', 'gmm')
    fam_labels = ['Glyph\n(n=8)', 'Ana. Poly\n(n=7)', 'Organic\n(n=4)', 'GMM\n(n=6)']
    x = np.arange(len(fams))
    width = 0.25
    by_f = {(r['net'], r['contrast'], r['subset']): r for r in fam_rows
            if r['panel'] == 'CONF25' and r['metric'] == 'E_arclen'}
    for i, net in enumerate(NETS):
        col = NET_COLORS[net]
        k25_vals = [by_f[net, 'K25', f]['factor'] for f in fams]
        v2b_vals = [by_f[net, 'V2b_equal_time', f]['factor'] for f in fams]
        offs = (i - 1) * width
        ax.bar(x + offs, k25_vals, width=width * 0.88, color=col, alpha=0.45,
               edgecolor=col, lw=1.1, label=f'{net} K=25')
        ax.scatter(x + offs, v2b_vals, color=col, marker='D', s=44, zorder=5,
                   edgecolor='white', lw=0.7, label=f'{net} V2b (VAL-timed)')
    ax.axhline(1.0, color='#333333', ls='--', lw=1.0)
    ax.axhspan(1.0 / 1.05, 1.05, color='#888888', alpha=0.12, label='±5% band')
    ax.set_xticks(x)
    ax.set_xticklabels(fam_labels, fontsize=8.5)
    ax.set_ylabel('Paired median ratio E_arclen (_c1 / Orig)')
    ax.set_title('(b) Family Heterogeneity: K=25 (bars) vs V2b (diamonds)', fontsize=10, fontweight='bold')
    ax.legend(fontsize=7.0, ncol=2, loc='upper left', frameon=True, facecolor='white', edgecolor=SPINE_GREY)

    # Panel (c): CONF25 GMM path share on the target support (Orig vs _c1)
    ax = axes[1, 0]
    _apply_style(ax)
    gmm_its = (0, 10, 25, 50, 75, 100, 200, 300)
    by_g = {(r['net'], r['contrast']): r for r in gmm_rows
            if r['panel'] == 'CONF25' and r['metric'] == 'fg_support_frac'}
    n_missed = sum(r['mean_c1'] > 0 or r['mean_orig'] > 0 for r in gmm_rows
                   if r['panel'] == 'CONF25' and r['metric'] == 'any_mode_missed')
    for net in NETS:
        col = NET_COLORS[net]
        ax.plot(gmm_its, [100.0 * by_g[net, f'K{it}']['mean_orig'] for it in gmm_its],
                color=col, ls='--', lw=1.7, marker='o', ms=4.0, alpha=0.65, label=f'{net} CFG=2')
        ax.plot(gmm_its, [100.0 * by_g[net, f'K{it}']['mean_c1'] for it in gmm_its],
                color=col, ls='-', lw=2.3, marker='s', ms=4.5, alpha=0.95, label=f'{net} CFG=1 (V2)')
    ax.set_xlabel('Adam-SVGD iterations K')
    ax.set_ylabel('Sample points above density threshold [%]')
    ax.set_title('(c) GMM Support Share (CONF25, 6 GMMs × 10 starts)', fontsize=10, fontweight='bold')
    ax.text(0.98, 0.27, f'Net/budget contrasts with any missed component: {n_missed}', transform=ax.transAxes,
            ha='right', fontsize=8, color=TEXT_DARK)
    ax.legend(fontsize=7.5, ncol=2, frameon=True, facecolor='white', edgecolor=SPINE_GREY)

    # Panel (d): P12 Smoothness-Quality Trade-off at K=25 vs V2b (CONF25)
    ax = axes[1, 1]
    _apply_style(ax)
    by_s = {(r['net'], r['contrast'], r['metric']): r for r in smooth_rows if r['panel'] == 'CONF25'}
    metrics_p = ('jerk_phys', 'acc_phys', 'curvature_p95', 'length')
    mlabs = ['Physical Jerk\n(v=1)', 'Physical Acc\n(v=1)', 'Curvature\np95', 'Path Length\nL']
    xp = np.arange(len(metrics_p))
    for i, net in enumerate(NETS):
        col = NET_COLORS[net]
        offs = (i - 1) * width
        k25_r = [by_s[net, 'K25', m]['ratio_factor'] for m in metrics_p]
        v2b_r = [by_s[net, 'V2b_equal_time', m]['ratio_factor'] for m in metrics_p]
        ax.bar(xp + offs, v2b_r, width=width * 0.88, color=col, alpha=0.75,
               edgecolor=TEXT_DARK, lw=0.6, label=f'{net} V2b (VAL-timed)')
        ax.scatter(xp + offs, k25_r, color='white', edgecolor=col, marker='o', s=42, lw=1.6, zorder=5,
                   label=f'{net} K=25 (same steps)')
    ax.axhline(1.0, color='#333333', ls='--', lw=1.0)
    ax.set_ylim(0.0, 1.68)
    ax.set_xticks(xp)
    ax.set_xticklabels(mlabs, fontsize=8.5)
    ax.set_ylabel('Paired median ratio (_c1 / Orig)')
    ax.set_title('(d) P12 Smoothness Trade-off: Same K=25 (circles) vs V2b (bars)', fontsize=10, fontweight='bold')
    ax.legend(fontsize=6.9, ncol=2, loc='upper left', frameon=True, facecolor='white', edgecolor=SPINE_GREY)

    fig.savefig(out_path, dpi=180, facecolor='white')
    plt.close(fig)


def plot_case_trajectories(
    out_path: pathlib.Path,
    case_store: dict,
    grids: dict[str, np.ndarray],
    times: dict,
) -> dict:
    """2x3 trajectory panel in CLAUDE.md style: worst CONF25 GMM (dit630) vs best old500 win."""
    v2b = _v2b_budgets(times)

    # Select deterministically:
    # Row 1: CONF25 GMM (shape, seed) with largest K=25 ratio E(dit630_c1) / E(dit630)
    gmm_candidates = []
    for (shape, seed, method), rec in case_store.items():
        if method == 'dit630' and aff.shape_family(shape) == 'gmm':
            c1 = case_store.get((shape, seed, 'dit630_c1'))
            if c1 is not None:
                gmm_candidates.append((c1['E_arclen_25'] / rec['E_arclen_25'], shape, seed))
    gmm_candidates.sort(reverse=True)
    gmm_ratio, gmm_shape, gmm_seed = gmm_candidates[0]

    # Row 2: CONF25 non-GMM (shape, seed) with smallest K=0 S1 ratio E(old500_c1) / E(old500)
    old_candidates = []
    for (shape, seed, method), rec in case_store.items():
        if method == 'old500' and aff.shape_family(shape) != 'gmm':
            c1 = case_store.get((shape, seed, 'old500_c1'))
            if c1 is not None:
                old_candidates.append((c1['E_arclen_0'] / rec['E_arclen_0'], shape, seed))
    old_candidates.sort()
    old_ratio, old_shape, old_seed = old_candidates[0]

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 8.2), layout='constrained')
    fig.patch.set_facecolor('white')
    fig.suptitle(
        'W6 V2 Qualitative Cases (CONF25): Multimodal GMM Deficit at K=25 Recovered at V2b vs old500 CFG=1 Gain',
        fontsize=11.0, fontweight='bold', color=TEXT_DARK,
    )

    specs = [
        (0, 'dit630', gmm_shape, gmm_seed, v2b['dit630']['k_v2b'], 'Multimodal GMM'),
        (1, 'old500', old_shape, old_seed, v2b['old500']['k_v2b'], 'Non-GMM (old500 gain)'),
    ]
    cols = [
        (0, '0', '0', 'Raw (S1, K = 0)'),
        (1, '25', '25', 'Same steps (K = 25)'),
        (2, 'v2b', '25', 'Equal wall time (V2b vs Orig K = 25)'),
    ]

    for row_i, net, shape, seed, k_v2b, tag in specs:
        g64 = grids[shape]
        orig = case_store[shape, seed, net]
        c1 = case_store[shape, seed, f'{net}_c1']
        sx, sy = orig['start']
        for col_i, c1_tag, orig_tag, col_title in cols:
            ax = axes[row_i, col_i]
            _apply_style(ax)
            ax.imshow(g64, origin='lower', cmap=CMAP, alpha=0.55, extent=(0, 1, 0, 1))
            xy_o = orig[f'xy_{orig_tag}']
            xy_c = c1[f'xy_{c1_tag}']
            eo = orig[f'E_arclen_{orig_tag}']
            ec = c1[f'E_arclen_{c1_tag}']
            ax.plot(xy_o[:, 0], xy_o[:, 1], color=COLOR_ORIG, lw=2.3, alpha=0.88,
                    label=f'{net} CFG=2 (K={orig_tag}): E={eo:.3f}')
            k_lbl = k_v2b if c1_tag == 'v2b' else int(c1_tag)
            ax.plot(xy_c[:, 0], xy_c[:, 1], color=COLOR_V2, lw=2.2, alpha=0.95,
                    label=f'{net}_c1 CFG=1 (K={k_lbl}): E={ec:.3f}')
            ax.scatter([sx], [sy], color='#1A1A2E', marker='*', s=95, zorder=6, edgecolor='white', lw=0.6)
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.03, 1.03)
            ax.set_aspect('equal')
            ratio = ec / eo
            short_name = shape.removeprefix('conf_')
            ax.set_title(
                f'{tag}: {short_name} (s={seed})\n{col_title} · ratio = {ratio:.2f}×',
                fontsize=8.8, fontweight='bold',
            )
            ax.legend(loc='lower right', fontsize=7.0, frameon=True, facecolor='white', framealpha=0.9,
                      edgecolor=SPINE_GREY)

    fig.savefig(out_path, dpi=180, facecolor='white')
    plt.close(fig)
    return dict(
        gmm_case=dict(net='dit630', shape=gmm_shape, seed=gmm_seed, k25_ratio=float(gmm_ratio)),
        old500_case=dict(net='old500', shape=old_shape, seed=old_seed, k0_ratio=float(old_ratio)),
    )


def run_all(
    val_dir: pathlib.Path,
    conf_dir: pathlib.Path,
    time_dir: pathlib.Path,
    out_dir: pathlib.Path,
    n_boot: int = 5000,
    overwrite: bool = False,
) -> dict:
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f'{out_dir} already exists; pass --overwrite or a new --out')
    out_dir.mkdir(parents=True, exist_ok=True)

    times = w6.median_times(e2.read(time_dir / 'timing.csv'))
    v2b = _v2b_budgets(times)
    val_rows = e2.read(val_dir / 'curves.csv')
    conf_rows = e2.read(conf_dir / 'curves.csv')
    panels = dict(VAL=_rows_by_key(val_rows), CONF25=_rows_by_key(conf_rows))

    anytime_rows = analyze_anytime(panels, times, n_boot=n_boot)
    fam_rows = analyze_families(panels, times, n_boot=n_boot)
    pool_rows, gmm_rows, case_store = analyze_cells_mechanism(
        dict(VAL=val_dir, CONF25=conf_dir), times, n_boot=n_boot,
    )
    smooth_rows = analyze_smoothness(panels, times, n_boot=n_boot)
    icc_rows = analyze_ten_seed_icc_tost(panels['CONF25'], times, n_boot=n_boot)

    _write_csv(out_dir / 'v2_anytime_pareto.csv', anytime_rows)
    _write_csv(out_dir / 'v2_family_breakdown.csv', fam_rows)
    _write_csv(out_dir / 'v2_pool_and_geometry.csv', pool_rows)
    _write_csv(out_dir / 'v2_gmm_modes.csv', gmm_rows)
    _write_csv(out_dir / 'v2_smoothness_tradeoff.csv', smooth_rows)
    _write_csv(out_dir / 'v2_ten_seed_icc_tost.csv', icc_rows)

    repro = verify_reproduction(out_dir, fam_rows, times)
    conf_grids = load_density_grids('CONF25', resolution=64)

    plot_mechanism_pareto(
        out_dir / 'fig_w6_v2_mechanism_pareto.png',
        anytime_rows, fam_rows, gmm_rows, smooth_rows,
    )
    cases = plot_case_trajectories(
        out_dir / 'fig_w6_v2_gmm_vs_old500_cases.png',
        case_store, conf_grids, times,
    )

    diag = dict(
        val_dir=str(val_dir),
        conf_dir=str(conf_dir),
        time_dir=str(time_dir),
        n_boot=int(n_boot),
        v2b_budgets=v2b,
        reproduction_check=repro,
        selected_cases=cases,
        row_counts=dict(
            anytime=len(anytime_rows),
            families=len(fam_rows),
            pool_geometry=len(pool_rows),
            gmm_modes=len(gmm_rows),
            smoothness=len(smooth_rows),
            ten_seed_icc_tost=len(icc_rows),
        ),
    )
    (out_dir / 'diagnostics.json').write_text(json.dumps(diag, indent=2), encoding='utf-8')
    return diag


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cmd', choices=['all'], help='Run full W6 V2 mechanistic, smoothness & 10-seed audit')
    ap.add_argument('--val_dir', type=pathlib.Path, default=RUNS / 'e6_2_cfg_val')
    ap.add_argument('--conf_dir', type=pathlib.Path, default=RUNS / 'e6_2_cfg_conf')
    ap.add_argument('--time_dir', type=pathlib.Path, default=RUNS / 'e6_2_time_val')
    ap.add_argument('--out', type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument('--n_boot', type=int, default=5000)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args(argv)
    diag = run_all(args.val_dir, args.conf_dir, args.time_dir, args.out, n_boot=args.n_boot, overwrite=args.overwrite)
    print(json.dumps(diag, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
