"""Section 7a robustness check: Non-Fourier RQ2 metrics (Sinkhorn / RBF-MMD) & 25-shape panels.

Read-only CPU analysis over the finished main runs (`e2_1_curves_val`, `e2_5_curves_conf`,
`e1_1_main_val`, `e1_6_conf`). Does not touch any locked or fingerprinted runner and never
writes into existing run directories or allocates GPU tensors.

Subcommands
-----------
* ``nonfourier``: Evaluates stored RQ2 winner trajectories (``winner_xy``, resampled to
  128 arc-length-equidistant points) with two sample-based non-Fourier distribution
  discrepancies:
    1. Debiased entropic Wasserstein-2 Sinkhorn divergence (``geomloss.SamplesLoss``,
       ``p=2``, ``blur=0.05``, ``scaling=0.8``) against the exact 32x32 block-integrated
       target density.
    2. Multi-scale isotropic RBF Maximum Mean Discrepancy (``sigma in {0.03, 0.06, 0.12,
       0.24}``) against the 64x64 target masses placed at cell centers.
  Computes within-shape and pooled rank correlations (Spearman, Kendall) against
  ``E_arclen`` and ``E_param``, plus paired learned-vs-baseline ratios with per-base-shape
  aggregation (merging ``A`` and ``greek_upper_0`` on VAL), 95% cluster-bootstrap CIs, and
  exploratory two-sided Wilcoxon p-values.
* ``panels``: Generates full 5x5 overview panels over all 25 VAL and all 25 CONF25 shapes
  in the project's CLAUDE.md visualization style for RQ2 (``dit630@0`` vs ``dit630+A100``)
  and RQ1 (AK kernel, ``dit630@0`` vs ``igreedy`` at D <= 60), together with compact
  Mean / Median / Max summary CSV tables across all 25 shapes.
* ``all``: Runs both ``nonfourier`` and ``panels``.

Usage (CPU only, from repo root):
    python thesis_architecture/research_2026_12/analyze_nonfourier_and_panels.py all --out <dir>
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
from scipy import stats as sp_stats

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import analyze_e1_stats as e1s  # noqa: E402
from research_2026_12 import analyze_families_and_failures as aff  # noqa: E402
from research_2026_12 import belief_metrics as bm  # noqa: E402
from research_2026_12 import stats  # noqa: E402

RUNS_ROOT = _HERE.parents[1] / 'Kontext' / '2026-12-19_autonome_forschung' / 'runs'
DEFAULT_OUT = _HERE.parents[1] / 'Kontext' / '2026-12-19_autonome_forschung' / 'section7a_nonfourier_panels'

MMD_SIGMAS: tuple[float, ...] = (0.03, 0.06, 0.12, 0.24)
SINKHORN_BLUR: float = 0.05
SINKHORN_SCALING: float = 0.8
RESAMPLE_M: int = 128

# (regime_id, pool, stage, solver, iterations)
RQ2_REGIMES: tuple[tuple[str, int, str, str, int], ...] = (
    ('N1_S1', 1, 'S1', 'none', 0),
    ('N16_S1', 16, 'S1', 'none', 0),
    ('N16_A25', 16, 'S3', 'adam', 25),
    ('N16_A100', 16, 'S3', 'adam', 100),
    ('N16_A1000', 16, 'S3', 'adam', 1000),
)

LEARNED_METHODS: tuple[str, ...] = ('dit630', 'old500', 'unet630', 'selfsup')
BASELINE_METHODS: tuple[str, ...] = ('tsp_fill', 'ray')


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def resample_arclen(xy: np.ndarray, m: int = RESAMPLE_M) -> np.ndarray:
    """Resample a 2D polyline to ``m`` equidistant points along arc length."""
    pts = np.asarray(xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0:
        raise ValueError(f'expected (N, 2) polyline, got {pts.shape}')
    if pts.shape[0] == 1:
        return np.repeat(pts, m, axis=0)
    diffs = np.diff(pts, axis=0)
    seg = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    total = float(cum[-1])
    if total <= 1e-12:
        return np.repeat(pts[:1], m, axis=0)
    targets = np.linspace(0.0, total, m)
    rx = np.interp(targets, cum, pts[:, 0])
    ry = np.interp(targets, cum, pts[:, 1])
    return np.stack([rx, ry], axis=-1)


def block_sum_32(grid64: np.ndarray) -> np.ndarray:
    """Exactly integrate a 64x64 non-negative density onto a 32x32 grid."""
    p64 = bm.normalize_density(grid64, alpha=0.0)
    if p64.shape != (64, 64):
        raise ValueError(f'expected (64, 64) grid, got {p64.shape}')
    p32 = p64.reshape(32, 2, 32, 2).sum(axis=(1, 3))
    s = float(p32.sum())
    return p32 / s if s > 0.0 else np.full((32, 32), 1.0 / 1024.0, dtype=np.float64)


@functools.lru_cache(maxsize=4)
def _grid_xy(n: int) -> np.ndarray:
    # This sensitivity analysis interprets samples as pixel masses. The
    # original density generator samples both endpoints of the unit interval.
    c = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    gx, gy = np.meshgrid(c, c, indexing='xy')
    return np.stack([gx.ravel(), gy.ravel()], axis=-1)


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast pairwise squared Euclidean distances via BLAS matmul, clamped >= 0."""
    aa = np.sum(a * a, axis=1, keepdims=True)
    bb = np.sum(b * b, axis=1, keepdims=True).T
    d2 = aa + bb - 2.0 * (a @ b.T)
    np.maximum(d2, 0.0, out=d2)
    return d2


class TargetMetricCache:
    """Precomputed target representations for fast CPU Sinkhorn and multi-scale RBF-MMD."""

    def __init__(self, truth64: np.ndarray, sigmas: tuple[float, ...] = MMD_SIGMAS) -> None:
        import torch

        self.sigmas = tuple(float(s) for s in sigmas)
        self.inv_2s2 = tuple(1.0 / (2.0 * s * s) for s in self.sigmas)

        # 64x64 active support for multi-scale RBF-MMD
        p64 = bm.normalize_density(truth64, alpha=0.0).ravel()
        pts64 = _grid_xy(truth64.shape[0])
        m64 = p64 > 1e-12
        self.y64 = np.ascontiguousarray(pts64[m64], dtype=np.float64)
        wy64 = p64[m64]
        self.wy64 = np.ascontiguousarray(wy64 / wy64.sum(), dtype=np.float64)

        # Precompute target self-kernel term k(Y, Y) once per shape
        d2_yy = _sq_dists(self.y64, self.y64)
        k_yy = 0.0
        for inv in self.inv_2s2:
            k_yy += float(self.wy64 @ (np.exp(-d2_yy * inv) @ self.wy64))
        self.k_yy = k_yy / float(len(self.sigmas))

        # 32x32 block-integrated active support for debiased quadratic-cost Sinkhorn
        p32 = block_sum_32(truth64).ravel() if truth64.shape == (64, 64) else p64
        pts32 = _grid_xy(32 if truth64.shape == (64, 64) else truth64.shape[0])
        m32 = p32 > 1e-12
        w32 = p32[m32]
        w32 = w32 / w32.sum()
        self.y32_t = torch.from_numpy(np.ascontiguousarray(pts32[m32], dtype=np.float32))
        self.w32_t = torch.from_numpy(np.ascontiguousarray(w32, dtype=np.float32))

    def mmd(self, traj_xy: np.ndarray, weights: np.ndarray | None = None) -> float:
        """Multi-scale isotropic RBF-MMD (>= 0) against the 64x64 target masses placed at cell centers."""
        x = np.asarray(traj_xy, dtype=np.float64)
        m = x.shape[0]
        if weights is None:
            wx = np.full(m, 1.0 / float(m), dtype=np.float64)
        else:
            wx = np.asarray(weights, dtype=np.float64)
            wx = wx / wx.sum()
        d2_xx = _sq_dists(x, x)
        d2_xy = _sq_dists(x, self.y64)
        k_xx = 0.0
        k_xy = 0.0
        for inv in self.inv_2s2:
            k_xx += float(wx @ (np.exp(-d2_xx * inv) @ wx))
            k_xy += float(wx @ (np.exp(-d2_xy * inv) @ self.wy64))
        inv_n = 1.0 / float(len(self.sigmas))
        mmd2 = max(0.0, k_xx * inv_n - 2.0 * k_xy * inv_n + self.k_yy)
        return float(math.sqrt(mmd2))

    def sinkhorn_batch(self, trajs_xy: np.ndarray, loss_fn) -> np.ndarray:
        """Evaluate debiased Sinkhorn divergence for a batch of (B, M, 2) trajectories."""
        import torch

        arr = np.asarray(trajs_xy, dtype=np.float32)
        b, m, _ = arr.shape
        x_t = torch.from_numpy(np.ascontiguousarray(arr))
        wx_t = torch.full((b, m), 1.0 / float(m), dtype=torch.float32)
        y_t = self.y32_t.unsqueeze(0).expand(b, -1, -1).contiguous()
        wy_t = self.w32_t.unsqueeze(0).expand(b, -1).contiguous()
        with torch.no_grad():
            vals = loss_fn(wx_t, x_t, wy_t, y_t).cpu().numpy()
        return np.maximum(0.0, np.asarray(vals, dtype=np.float64))


def _make_sinkhorn_loss():
    from geomloss import SamplesLoss
    return SamplesLoss(
        'sinkhorn', p=2, blur=SINKHORN_BLUR, scaling=SINKHORN_SCALING, backend='tensorized'
    )


def _load_rq2_cells(run_dir: pathlib.Path, regimes: tuple[tuple[str, int, str, str, int], ...] = RQ2_REGIMES
                    ) -> list[dict]:
    """Load matching RQ2 winner_xy rows from read-only cell JSON files."""
    wanted = {(pool, stage, solver, it): rid for rid, pool, stage, solver, it in regimes}
    cells_dir = run_dir / 'cells'
    out: list[dict] = []
    for jf in sorted(cells_dir.glob('*.json')):
        with jf.open(encoding='utf-8') as fh:
            rows = json.load(fh)
        for r in rows:
            key = (int(r['pool']), str(r['stage']), str(r['solver']), int(r['iterations']))
            rid = wanted.get(key)
            if rid is None:
                continue
            wxy = r.get('winner_xy')
            if not wxy:
                continue
            out.append(dict(
                regime=rid,
                shape=str(r['shape']),
                seed=int(r['seed']),
                method=str(r['method']),
                pool=int(r['pool']),
                stage=str(r['stage']),
                solver=str(r['solver']),
                iterations=int(r['iterations']),
                E_arclen=float(r['E_arclen']),
                E_param=float(r['E_param']),
                length=float(r['length']),
                jerk_constant=float(r.get('jerk_constant', math.nan)),
                winner_xy=np.asarray(wxy, dtype=np.float64),
            ))
    return out


def _unit_key(panel: str, shape: str) -> str:
    if panel == 'VAL' and shape == 'greek_upper_0':
        return 'A'
    return shape


def _aggregate_units(rows: list[dict], panel: str, value_key: str) -> dict[str, float]:
    by_u: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        v = float(r[value_key])
        if math.isfinite(v):
            by_u[_unit_key(panel, r['shape'])].append(v)
    return {u: float(np.mean(vs)) for u, vs in sorted(by_u.items())}


def _unit_summary(vals: np.ndarray, n_boot: int = 2000) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return dict(n_units=0, mean=math.nan, median=math.nan, ci_lo=math.nan, ci_hi=math.nan,
                    min=math.nan, max=math.nan)
    ci = aff._boot_ci(arr, n_boot=n_boot, seed=0, stat_name='median')
    return dict(
        n_units=int(arr.size),
        mean=float(arr.mean()),
        median=float(ci['estimate']),
        ci_lo=float(ci['lo']),
        ci_hi=float(ci['hi']),
        min=float(arr.min()),
        max=float(arr.max()),
    )


def analyze_nonfourier(panels: list[tuple[str, pathlib.Path, str]],
                       out_dir: pathlib.Path,
                       truth_by_panel: dict[str, dict[str, np.ndarray]] | None = None,
                       n_boot: int = 2000) -> dict[str, list[dict]]:
    """Run Sinkhorn & multi-scale RBF-MMD evaluation over stored RQ2 winner trajectories."""
    loss_fn = _make_sinkhorn_loss()
    all_rows: list[dict] = []

    for panel_name, run_dir, shape_set in panels:
        truths = truth_by_panel[panel_name] if truth_by_panel is not None else aff._load_truth_grids(shape_set)
        cell_rows = _load_rq2_cells(run_dir)
        by_shape: dict[str, list[dict]] = defaultdict(list)
        for r in cell_rows:
            by_shape[r['shape']].append(r)

        for sh, srows in sorted(by_shape.items()):
            cache = TargetMetricCache(truths[sh])
            resampled = np.stack([resample_arclen(r['winner_xy'], RESAMPLE_M) for r in srows], axis=0)
            # Chunk Sinkhorn batches to keep CPU memory modest
            sink_vals = np.empty(len(srows), dtype=np.float64)
            chunk = 64
            for i0 in range(0, len(srows), chunk):
                i1 = min(len(srows), i0 + chunk)
                sink_vals[i0:i1] = cache.sinkhorn_batch(resampled[i0:i1], loss_fn)
            for idx, r in enumerate(srows):
                mmd_v = cache.mmd(resampled[idx])
                all_rows.append(dict(
                    panel=panel_name,
                    regime=r['regime'],
                    shape=sh,
                    unit=_unit_key(panel_name, sh),
                    seed=r['seed'],
                    method=r['method'],
                    E_arclen=r['E_arclen'],
                    E_param=r['E_param'],
                    sinkhorn_32=float(sink_vals[idx]),
                    mmd_64=float(mmd_v),
                    length=r['length'],
                ))

    # 1. Summary table per (panel, regime, method, metric)
    summary_rows: list[dict] = []
    by_prm: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in all_rows:
        by_prm[(r['panel'], r['regime'], r['method'])].append(r)

    metrics = ('sinkhorn_32', 'mmd_64', 'E_arclen', 'E_param')
    for (panel_name, regime, method), rows in sorted(by_prm.items()):
        rec = dict(panel=panel_name, regime=regime, method=method)
        for mk in metrics:
            uvals = _aggregate_units(rows, panel_name, mk)
            sm = _unit_summary(np.asarray(list(uvals.values()), dtype=np.float64), n_boot=n_boot)
            rec['n_units'] = sm['n_units']
            rec[f'{mk}_mean'] = sm['mean']
            rec[f'{mk}_median'] = sm['median']
            rec[f'{mk}_ci_lo'] = sm['ci_lo']
            rec[f'{mk}_ci_hi'] = sm['ci_hi']
            rec[f'{mk}_max'] = sm['max']
        summary_rows.append(rec)

    # 2. Rank correlations (within-shape across methods x seeds, and pooled per regime)
    corr_rows: list[dict] = []
    pairs = (
        ('sinkhorn_32', 'E_arclen'),
        ('sinkhorn_32', 'E_param'),
        ('mmd_64', 'E_arclen'),
        ('mmd_64', 'E_param'),
        ('sinkhorn_32', 'mmd_64'),
    )
    by_pr: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_p: dict[str, list[dict]] = defaultdict(list)
    for r in all_rows:
        by_pr[(r['panel'], r['regime'])].append(r)
        by_p[r['panel']].append(r)

    def _corr_record(panel_name: str, scope: str, rows: list[dict], m1: str, m2: str) -> dict:
        x = np.asarray([r[m1] for r in rows], dtype=np.float64)
        y = np.asarray([r[m2] for r in rows], dtype=np.float64)
        sp_all = float(sp_stats.spearmanr(x, y).statistic)
        kt_all = float(sp_stats.kendalltau(x, y).statistic)

        # Within-unit rank correlation (one value per base-shape unit)
        by_u: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_u[r['unit']].append(r)
        u_sp, u_kt = [], []
        for urows in by_u.values():
            ux = np.asarray([r[m1] for r in urows], dtype=np.float64)
            uy = np.asarray([r[m2] for r in urows], dtype=np.float64)
            if ux.size >= 3 and np.std(ux) > 0 and np.std(uy) > 0:
                u_sp.append(float(sp_stats.spearmanr(ux, uy).statistic))
                u_kt.append(float(sp_stats.kendalltau(ux, uy).statistic))
        ci_sp = aff._boot_ci(np.asarray(u_sp, dtype=np.float64), n_boot=n_boot, seed=0)
        ci_kt = aff._boot_ci(np.asarray(u_kt, dtype=np.float64), n_boot=n_boot, seed=0)
        return dict(
            panel=panel_name, scope=scope, metric_a=m1, metric_b=m2,
            n_trajs=len(rows), n_units=len(u_sp),
            pooled_spearman=sp_all, pooled_kendall=kt_all,
            within_unit_spearman_med=ci_sp['estimate'],
            within_unit_spearman_ci_lo=ci_sp['lo'],
            within_unit_spearman_ci_hi=ci_sp['hi'],
            within_unit_kendall_med=ci_kt['estimate'],
            within_unit_kendall_ci_lo=ci_kt['lo'],
            within_unit_kendall_ci_hi=ci_kt['hi'],
        )

    for (panel_name, regime), rows in sorted(by_pr.items()):
        for m1, m2 in pairs:
            corr_rows.append(_corr_record(panel_name, regime, rows, m1, m2))
    for panel_name, rows in sorted(by_p.items()):
        for m1, m2 in pairs:
            corr_rows.append(_corr_record(panel_name, 'ALL_REGIMES', rows, m1, m2))

    # 3. Paired learned-vs-baseline log-ratio contrasts per (panel, regime, learned, baseline, metric)
    contrast_rows: list[dict] = []
    indexed: dict[tuple[str, str, str, int, str], dict] = {
        (r['panel'], r['regime'], r['shape'], r['seed'], r['method']): r for r in all_rows
    }
    eps = 1e-12
    for (panel_name, regime), rows in sorted(by_pr.items()):
        methods_here = {r['method'] for r in rows}
        shapes_seeds = sorted({(r['shape'], r['seed']) for r in rows})
        for learned in LEARNED_METHODS:
            if learned not in methods_here:
                continue
            for base in BASELINE_METHODS:
                if base not in methods_here:
                    continue
                med_ratios: dict[str, float] = {}
                per_metric_rec: dict[str, dict] = {}
                for mk in metrics:
                    by_u_diff: dict[str, list[float]] = defaultdict(list)
                    for sh, sd in shapes_seeds:
                        ra = indexed.get((panel_name, regime, sh, sd, learned))
                        rb = indexed.get((panel_name, regime, sh, sd, base))
                        if ra is None or rb is None:
                            continue
                        va, vb = float(ra[mk]), float(rb[mk])
                        if va >= 0.0 and vb >= 0.0:
                            by_u_diff[_unit_key(panel_name, sh)].append(
                                math.log((va + eps) / (vb + eps))
                            )
                    u_diffs = np.asarray([float(np.mean(vs)) for _, vs in sorted(by_u_diff.items())],
                                         dtype=np.float64)
                    ci = aff._boot_ci(u_diffs, n_boot=n_boot, seed=0)
                    w = stats.wilcoxon_units(u_diffs)
                    med_ratio = float(math.exp(ci['estimate']))
                    med_ratios[mk] = med_ratio
                    per_metric_rec[mk] = dict(
                        panel=panel_name, regime=regime, learned=learned, baseline=base,
                        metric=mk, n_units=int(u_diffs.size),
                        median_ratio=med_ratio,
                        ci_lo=float(math.exp(ci['lo'])),
                        ci_hi=float(math.exp(ci['hi'])),
                        p_raw=float(w['p']),
                        n_learned_better=int(np.sum(u_diffs < 0.0)),
                    )
                for mk in metrics:
                    rec = per_metric_rec[mk]
                    rec['same_direction_vs_E_arclen'] = bool(
                        (med_ratios[mk] < 1.0) == (med_ratios['E_arclen'] < 1.0)
                    )
                    rec['same_direction_vs_E_param'] = bool(
                        (med_ratios[mk] < 1.0) == (med_ratios['E_param'] < 1.0)
                    )
                    contrast_rows.append(rec)

    write_csv(out_dir / 'rq2_nonfourier_summary.csv', summary_rows)
    write_csv(out_dir / 'rq2_nonfourier_correlations.csv', corr_rows)
    write_csv(out_dir / 'rq2_nonfourier_contrasts.csv', contrast_rows)
    plot_nonfourier_comparison(contrast_rows, corr_rows, out_dir / 'fig_rq2_nonfourier_comparison.png')
    return dict(summary=summary_rows, correlations=corr_rows, contrasts=contrast_rows)


def plot_nonfourier_comparison(contrast_rows: list[dict], corr_rows: list[dict],
                               out_png: pathlib.Path) -> None:
    """2x2 summary figure: learned-vs-tsp_fill ratios across metrics & within-shape correlations."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    regimes = [r[0] for r in RQ2_REGIMES]
    x = np.arange(len(regimes))
    metric_specs = [
        ('E_arclen', 'Fourier E_arclen', '#1565C0', 'o'),
        ('sinkhorn_32', 'Sinkhorn, p=2 (32x32)', '#00C853', 's'),
        ('mmd_64', 'RBF-MMD (64x64)', '#E65100', '^'),
        ('E_param', 'Fourier E_param', '#6A1B9A', 'd'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), facecolor='white', layout='constrained')
    for col_idx, panel_name in enumerate(('VAL', 'CONF25')):
        ax = axes[0, col_idx]
        ax.set_facecolor('white')
        ax.axhline(1.0, color='#555', ls='--', lw=1.0, alpha=0.8)
        for j, (mk, lbl, col, mkr) in enumerate(metric_specs):
            offset = (j - 1.5) * 0.14
            ys, lo_e, hi_e = [], [], []
            for reg in regimes:
                match = [r for r in contrast_rows
                         if r['panel'] == panel_name and r['regime'] == reg
                         and r['learned'] == 'dit630' and r['baseline'] == 'tsp_fill'
                         and r['metric'] == mk]
                if match:
                    r0 = match[0]
                    ys.append(r0['median_ratio'])
                    lo_e.append(max(0.0, r0['median_ratio'] - r0['ci_lo']))
                    hi_e.append(max(0.0, r0['ci_hi'] - r0['median_ratio']))
                else:
                    ys.append(math.nan); lo_e.append(0.0); hi_e.append(0.0)
            ax.errorbar(x + offset, ys, yerr=[lo_e, hi_e], fmt=f'{mkr}-', color=col,
                        lw=1.6, ms=5.5, capsize=2.5, label=lbl, alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels(regimes, fontsize=8.5, color='#1A1A2E')
        ax.set_yscale('log')
        ax.set_ylabel('Median ratio dit630 / tsp_fill (< 1 favors dit630)', fontsize=8.5, color='#1A1A2E')
        ax.set_title(f'{panel_name}: dit630 vs tsp_fill across Fourier & Non-Fourier metrics',
                     fontsize=9.5, color='#1A1A2E', fontweight='bold')
        ax.grid(True, alpha=0.2, color='#888')
        for sp in ax.spines.values():
            sp.set_color('#ccc')
        if col_idx == 0:
            ax.legend(fontsize=7.5, frameon=True, facecolor='white', edgecolor='#ccc')

    # Bottom row: within-unit Spearman correlation per regime
    pair_specs = [
        (('sinkhorn_32', 'E_arclen'), 'Sinkhorn vs E_arclen', '#00C853', 's'),
        (('mmd_64', 'E_arclen'), 'MMD vs E_arclen', '#E65100', '^'),
        (('sinkhorn_32', 'E_param'), 'Sinkhorn vs E_param', '#1565C0', 'o'),
        (('mmd_64', 'E_param'), 'MMD vs E_param', '#6A1B9A', 'd'),
    ]
    scopes = list(regimes) + ['ALL_REGIMES']
    xs = np.arange(len(scopes))
    for col_idx, panel_name in enumerate(('VAL', 'CONF25')):
        ax = axes[1, col_idx]
        ax.set_facecolor('white')
        ax.axhline(0.0, color='#555', ls=':', lw=0.9, alpha=0.7)
        for j, ((ma, mb), lbl, col, mkr) in enumerate(pair_specs):
            offset = (j - 1.5) * 0.14
            ys, lo_e, hi_e = [], [], []
            for sc in scopes:
                match = [r for r in corr_rows
                         if r['panel'] == panel_name and r['scope'] == sc
                         and r['metric_a'] == ma and r['metric_b'] == mb]
                if match:
                    r0 = match[0]
                    ys.append(r0['within_unit_spearman_med'])
                    lo_e.append(max(0.0, r0['within_unit_spearman_med'] - r0['within_unit_spearman_ci_lo']))
                    hi_e.append(max(0.0, r0['within_unit_spearman_ci_hi'] - r0['within_unit_spearman_med']))
                else:
                    ys.append(math.nan); lo_e.append(0.0); hi_e.append(0.0)
            ax.errorbar(xs + offset, ys, yerr=[lo_e, hi_e], fmt=f'{mkr}-', color=col,
                        lw=1.5, ms=5.0, capsize=2.5, label=lbl, alpha=0.92)
        ax.set_xticks(xs)
        ax.set_xticklabels(['N1', 'N16', 'A25', 'A100', 'A1000', 'All'], fontsize=8.5, color='#1A1A2E')
        ax.set_ylim(-0.1, 1.05)
        ax.set_ylabel('Within-shape Spearman rho (median + 95% CI)', fontsize=8.5, color='#1A1A2E')
        ax.set_title(f'{panel_name}: Within-shape rank agreement (Fourier vs Non-Fourier)',
                     fontsize=9.5, color='#1A1A2E', fontweight='bold')
        ax.grid(True, alpha=0.2, color='#888')
        for sp in ax.spines.values():
            sp.set_color('#ccc')
        if col_idx == 0:
            ax.legend(fontsize=7.5, frameon=True, facecolor='white', edgecolor='#ccc', loc='lower left')

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor='white')
    plt.close(fig)


def _clip_path_to_d(path_xy: np.ndarray, d_max: float = 60.0) -> np.ndarray:
    pts = np.asarray(path_xy, dtype=np.float64)
    if pts.shape[0] <= 1:
        return pts
    diffs = np.diff(pts, axis=0)
    seg = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    idx = int(np.searchsorted(cum, d_max, side='right'))
    return pts[:max(2, min(idx, pts.shape[0]))]


def plot_panel25_rq2(panel_name: str, shape_order: list[str], truths: dict[str, np.ndarray],
                     cell_rows: list[dict], out_png: pathlib.Path, seed: int = 0) -> None:
    """5x5 panel over all 25 shapes: target density + dit630+A100 (blue) vs dit630@0 (green)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from evaluation_full_matrix import viz

    idx = {(r['shape'], r['seed'], r['method'], r['regime']): r for r in cell_rows}
    fig, axes = plt.subplots(5, 5, figsize=(13.5, 13.8), facecolor='white', layout='constrained')
    for i, sh in enumerate(shape_order[:25]):
        ax = axes[i // 5, i % 5]
        viz.style_axes(ax)
        truth = truths[sh]
        viz.draw_density(ax, truth)
        r_ref = idx.get((sh, seed, 'dit630', 'N16_A100'))
        r_raw = idx.get((sh, seed, 'dit630', 'N16_S1'))
        e_raw, e_ref = math.nan, math.nan
        if r_ref is not None:
            p_ref = r_ref['winner_xy']
            ax.plot(p_ref[:, 0], p_ref[:, 1], color='#1565C0', lw=2.2, alpha=0.90, label='dit630+A100')
            e_ref = r_ref['E_arclen']
        if r_raw is not None:
            p_raw = r_raw['winner_xy']
            ax.plot(p_raw[:, 0], p_raw[:, 1], color='#00C853', lw=1.9, alpha=0.92, label='dit630@0 (N=16)')
            ax.scatter([p_raw[0, 0]], [p_raw[0, 1]], color='#1A1A2E', s=18, zorder=5)
            e_raw = r_raw['E_arclen']
        short_name = sh.replace('conf_', '').replace('rand_ana_poly_', 'poly_').replace('rand_gmm_', 'gmm_')
        ax.set_title(f'{short_name}\nE: {e_raw:.2f} -> {e_ref:.2f}', fontsize=7.5, color='#1A1A2E', pad=2)
        ax.set_xticks([]); ax.set_yticks([])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f'RQ2 Full 25-Shape Panel ({panel_name}, seed {seed}): dit630@0 (green) vs dit630+A100 (blue)',
                 fontsize=11.5, color='#1A1A2E', fontweight='bold')
    if handles:
        fig.legend(handles, labels, loc='lower center', ncol=2, frameon=True,
                   facecolor='white', edgecolor='#ccc', fontsize=9)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, facecolor='white')
    plt.close(fig)


def plot_panel25_rq1(panel_name: str, shape_order: list[str], truths: dict[str, np.ndarray],
                     run_dir: pathlib.Path, out_png: pathlib.Path,
                     kernel: str = 'ak', seed: int = 0) -> None:
    """5x5 panel over all 25 shapes: target density + driven path at D<=60 (dit630@0 vs igreedy)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from evaluation_full_matrix import viz

    missions = e1s.read_csv(run_dir / 'analysis' / 'missions.csv')
    h_map = {(m['kernel'], m['shape'], int(m['seed']), m['method']): float(m['H_60']) for m in missions}

    fig, axes = plt.subplots(5, 5, figsize=(13.5, 13.8), facecolor='white', layout='constrained')
    for i, sh in enumerate(shape_order[:25]):
        ax = axes[i // 5, i % 5]
        viz.style_axes(ax)
        viz.draw_density(ax, truths[sh])
        for meth, col, lw, alp in (('igreedy', '#1565C0', 1.3, 0.80), ('dit630@0', '#00C853', 1.5, 0.90)):
            npz = aff.mission_npz_path(run_dir, kernel, sh, seed, meth)
            if npz.is_file():
                with np.load(npz) as d:
                    p = _clip_path_to_d(d['path_xy'], 60.0)
                    st = np.asarray(d['start'], dtype=np.float64)
                ax.plot(p[:, 0], p[:, 1], color=col, lw=lw, alpha=alp, label=meth)
                if meth == 'dit630@0':
                    ax.scatter([st[0]], [st[1]], color='#1A1A2E', s=18, zorder=5)
        h_dit = h_map.get((kernel, sh, seed, 'dit630@0'), math.nan)
        h_ig = h_map.get((kernel, sh, seed, 'igreedy'), math.nan)
        short_name = sh.replace('conf_', '').replace('rand_ana_poly_', 'poly_').replace('rand_gmm_', 'gmm_')
        ax.set_title(f'{short_name}\nH60: {h_dit:.2f} vs {h_ig:.2f}', fontsize=7.5, color='#1A1A2E', pad=2)
        ax.set_xticks([]); ax.set_yticks([])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f'RQ1 Full 25-Shape Panel ({panel_name}, {kernel.upper()}, seed {seed}, D<=60): dit630@0 (green) vs igreedy (blue)',
                 fontsize=11.0, color='#1A1A2E', fontweight='bold')
    if handles:
        fig.legend(handles, labels, loc='lower center', ncol=2, frameon=True,
                   facecolor='white', edgecolor='#ccc', fontsize=9)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, facecolor='white')
    plt.close(fig)


def summarize_25shape_tables(rq2_panels: list[tuple[str, pathlib.Path, str]],
                             rq1_panels: list[tuple[str, pathlib.Path, str]],
                             out_dir: pathlib.Path,
                             truth_by_panel: dict[str, dict[str, np.ndarray]] | None = None) -> tuple[list[dict], list[dict]]:
    """Build compact Mean / Median / Max summary CSVs across all 25 shapes and render 5x5 panels."""
    rq2_table: list[dict] = []
    for panel_name, run_dir, shape_set in rq2_panels:
        truths = truth_by_panel[panel_name] if truth_by_panel is not None else aff._load_truth_grids(shape_set)
        shape_order = list(truths.keys())
        cell_rows = _load_rq2_cells(run_dir)
        plot_panel25_rq2(panel_name, shape_order, truths, cell_rows,
                         out_dir / f'fig_panel25_rq2_{panel_name.lower()}.png', seed=0)

        by_rm: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in cell_rows:
            by_rm[(r['regime'], r['method'])].append(r)
        for (reg, meth), rows in sorted(by_rm.items()):
            # Per-shape mean across seeds (all 25 shapes) and per-base-unit mean (24 on VAL)
            rec = dict(panel=panel_name, regime=reg, method=meth)
            for mk in ('E_arclen', 'E_param', 'length', 'jerk_constant'):
                by_s: dict[str, list[float]] = defaultdict(list)
                for r in rows:
                    v = float(r[mk])
                    if math.isfinite(v):
                        by_s[r['shape']].append(v)
                svals = np.asarray([float(np.mean(vs)) for vs in by_s.values()], dtype=np.float64)
                rec['n_shapes'] = int(svals.size)
                rec[f'{mk}_mean'] = float(svals.mean()) if svals.size else math.nan
                rec[f'{mk}_median'] = float(np.median(svals)) if svals.size else math.nan
                rec[f'{mk}_max'] = float(svals.max()) if svals.size else math.nan
            rq2_table.append(rec)

    rq1_table: list[dict] = []
    for panel_name, run_dir, shape_set in rq1_panels:
        truths = truth_by_panel[panel_name] if truth_by_panel is not None else aff._load_truth_grids(shape_set)
        shape_order = list(truths.keys())
        plot_panel25_rq1(panel_name, shape_order, truths, run_dir,
                         out_dir / f'fig_panel25_rq1_{panel_name.lower()}_ak.png', kernel='ak', seed=0)

        missions = e1s.read_csv(run_dir / 'analysis' / 'missions.csv')
        et_path = run_dir / 'analysis' / 'stats_truth' / 'e_truth.csv'
        et_map: dict[tuple[str, str, int, str], float] = {}
        if et_path.is_file():
            for er in e1s.read_csv(et_path):
                v_et = float(er.get('Earc_60', math.nan))
                if math.isfinite(v_et):
                    et_map[(er['kernel'], er['shape'], int(er['seed']), er['method'])] = v_et

        by_km: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for m in missions:
            by_km[(m['kernel'], m['method'])].append(m)
        for (k, meth), rows in sorted(by_km.items()):
            rec = dict(panel=panel_name, kernel=k, method=meth)
            for mk, getter in (
                ('rmdt90', lambda r: float(r['time90']) if bool(r['rec90']) else 60.0),
                ('rec90', lambda r: 1.0 if bool(r['rec90']) else 0.0),
                ('H_60', lambda r: float(r['H_60'])),
                ('E_truth_60', lambda r: et_map.get((r['kernel'], r['shape'], int(r['seed']), r['method']), math.nan)),
                ('final_cum_dist', lambda r: float(r['final_cum_dist'])),
            ):
                by_s: dict[str, list[float]] = defaultdict(list)
                for r in rows:
                    v = getter(r)
                    if math.isfinite(v):
                        by_s[r['shape']].append(v)
                svals = np.asarray([float(np.mean(vs)) for vs in by_s.values()], dtype=np.float64)
                rec['n_shapes'] = int(svals.size) if mk == 'rmdt90' else rec.get('n_shapes', int(svals.size))
                rec[f'{mk}_mean'] = float(svals.mean()) if svals.size else math.nan
                rec[f'{mk}_median'] = float(np.median(svals)) if svals.size else math.nan
                rec[f'{mk}_max'] = float(svals.max()) if svals.size else math.nan
            rq1_table.append(rec)

    write_csv(out_dir / 'table_panel25_rq2_stats.csv', rq2_table)
    write_csv(out_dir / 'table_panel25_rq1_stats.csv', rq1_table)
    return rq2_table, rq1_table


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Section 7a non-Fourier RQ2 check & 25-shape overview panels (CPU).')
    ap.add_argument('cmd', choices=['nonfourier', 'panels', 'all'])
    ap.add_argument('--out', type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument('--runs_root', type=pathlib.Path, default=RUNS_ROOT)
    ap.add_argument('--n_boot', type=int, default=2000)
    args = ap.parse_args(argv)

    rq2_panels = [
        ('VAL', args.runs_root / 'e2_1_curves_val', 'VAL'),
        ('CONF25', args.runs_root / 'e2_5_curves_conf', 'CONF25'),
    ]
    rq1_panels = [
        ('VAL', args.runs_root / 'e1_1_main_val', 'VAL'),
        ('CONF25', args.runs_root / 'e1_6_conf', 'CONF25'),
    ]
    truths = {p: aff._load_truth_grids(ss) for p, _, ss in rq2_panels}

    if args.cmd in ('nonfourier', 'all'):
        res = analyze_nonfourier(rq2_panels, args.out, truth_by_panel=truths, n_boot=args.n_boot)
        print(f"[nonfourier] summary={len(res['summary'])} corrs={len(res['correlations'])} contrasts={len(res['contrasts'])}")
    if args.cmd in ('panels', 'all'):
        rq2_t, rq1_t = summarize_25shape_tables(rq2_panels, rq1_panels, args.out, truth_by_panel=truths)
        print(f'[panels] rq2_rows={len(rq2_t)} rq1_rows={len(rq1_t)} out={args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
