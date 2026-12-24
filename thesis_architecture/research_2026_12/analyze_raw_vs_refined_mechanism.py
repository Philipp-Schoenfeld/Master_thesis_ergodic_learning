"""Mechanistic Goodhart-law audit of RQ1 (raw @0 vs. refined +A25) and acquisition comparison.

Dissects *why* unrefined flow-matching trajectories (``dit630@0``, ``old500@0``,
``unet630@0``) consistently recover the ground-truth density faster than Adam-25
refined trajectories (``+A25``) in blind active sensing (E1.1 VAL and E1.6 CONF25),
even under RBF where round lengths are nearly identical.

Computes round-by-round (r = 0..11) from the stored read-only mission ``.npz``
files and ``rounds_info.csv``:
  1. Planning-target optimization (``E_ref_best / E_init_best`` on imperfect belief
     target ``phi_r``) vs. actual exploration yield (``info_gain_per_m``,
     ``hellinger_drop_per_m``, ``new_cov_r05_per_m``).
  2. Exploration vs. exploitation targeting at newly sampled points: normalized
     prior-round uncertainty ``sd_rel`` and positive mean ``mu_rel``.
  3. Trajectory geometry: within-round self-overlap (``r <= 0.04``), cross-round
     revisit fraction (``r <= 0.04``), spatial radius of gyration ``Rg``, and
     cumulative turning angle per unit length ``turning_per_m``.
  4. Offline acquisition-function diagnostic (``03_related_work.md`` §3.3): compares
     the actually deployed ``debt_ucb`` target against ``phi_ucb``, ``phi_mi``,
     ``phi_lse``, ``phi_ei``, and ``phi_eid`` on the exact stored round beliefs.

Strictly read-only on all run directories; modifies no locked or fingerprinted files.

    .venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_raw_vs_refined_mechanism.py all
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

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

import torch  # noqa: E402
from exploration.common import acquisition as acq  # noqa: E402
from research_2026_12 import belief_metrics as bm  # noqa: E402
from research_2026_12.analyze_e27 import density  # noqa: E402
from research_2026_12.stats import holm, paired_unit_differences, wilcoxon_units  # noqa: E402

DEFAULT_BASE = _REPO_ROOT / 'Kontext' / '2026-12-19_autonome_forschung'
DEFAULT_OUT = DEFAULT_BASE / 'e1_raw_vs_refined_mechanism'

VAL_METHODS = (
    'dit630@0', 'dit630+A25',
    'old500@0', 'old500+A25',
    'unet630@0', 'unet630+A25',
    'lin+A100', 'lawn', 'igreedy',
)
CONF_METHODS = (
    'dit630@0', 'dit630+A25',
    'old500@0', 'old500+A25',
    'unet630+A25', 'lin+A100', 'lawn', 'igreedy',
)
RAW_PAIRS_VAL = (('dit630@0', 'dit630+A25'), ('old500@0', 'old500+A25'), ('unet630@0', 'unet630+A25'))
RAW_PAIRS_CONF = (('dit630@0', 'dit630+A25'), ('old500@0', 'old500+A25'))

PHASES = (
    ('all_0_11', 0, 11),
    ('early_0_3', 0, 3),
    ('mid_4_7', 4, 7),
    ('late_8_11', 8, 11),
)

GRID_RES = 64
_AX = np.linspace(0.0, 1.0, GRID_RES, dtype=np.float64)
_GY, _GX = np.meshgrid(_AX, _AX, indexing='ij')
GRID_PTS = np.stack([_GX.ravel(), _GY.ravel()], axis=-1)  # (4096, 2) in (x, y)


def method_to_stem(method: str) -> str:
    """Convert canonical method name to mission filename stem used by run_blind_missions."""
    return method.replace('@', '_').replace('+', '_')


def _read_csv(path: Path) -> List[dict]:
    with path.open('r', newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: List[dict], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if not rows:
            raise ValueError(f'No rows to write for {path}')
        fieldnames = list(rows[0].keys())
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _boot_ci_median(vals: np.ndarray, seed: int = 0, n_boot: int = 10_000,
                    alpha: float = 0.05) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float('nan'), float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, arr.size, size=(n_boot, arr.size))
    meds = np.median(arr[picks], axis=1)
    lo, hi = np.quantile(meds, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(np.median(arr)), float(lo), float(hi)


def sample_grid_bilinear(grid: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinearly interpolate a (R, R) grid (row=y, col=x on [0,1]^2) at xy (N, 2)."""
    if xy.size == 0:
        return np.zeros((0,), dtype=np.float64)
    res = grid.shape[0]
    x = np.clip(xy[:, 0], 0.0, 1.0) * (res - 1)
    y = np.clip(xy[:, 1], 0.0, 1.0) * (res - 1)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, res - 1)
    y1 = np.minimum(y0 + 1, res - 1)
    fx = x - x0
    fy = y - y0
    v00 = grid[y0, x0]
    v10 = grid[y0, x1]
    v01 = grid[y1, x0]
    v11 = grid[y1, x1]
    return ((1.0 - fy) * ((1.0 - fx) * v00 + fx * v10)
            + fy * ((1.0 - fx) * v01 + fx * v11)).astype(np.float64)


def compute_turning_per_m(pts: np.ndarray, realized_len: float) -> float:
    """Cumulative absolute turning angle (radians) along a polyline divided by length."""
    if pts.shape[0] < 3 or realized_len <= 1e-9:
        return float('nan')
    diffs = np.diff(pts.astype(np.float64), axis=0)
    norms = np.linalg.norm(diffs, axis=1)
    keep = norms > 1e-8
    diffs = diffs[keep]
    norms = norms[keep]
    if diffs.shape[0] < 2:
        return 0.0
    unit = diffs / norms[:, None]
    dots = np.clip(np.sum(unit[:-1] * unit[1:], axis=1), -1.0, 1.0)
    angles = np.arccos(dots)
    return float(np.sum(angles) / realized_len)


def compute_within_round_self_overlap(xy: np.ndarray, radius: float = 0.04, min_gap: int = 2) -> float:
    """Fraction of round observations within ``radius`` of an earlier non-adjacent point in the same round."""
    n = xy.shape[0]
    if n <= min_gap:
        return 0.0
    # Pairwise distances among ~64 points is tiny (64x64) -> fast exact matrix check
    d2 = np.sum((xy[:, None, :] - xy[None, :, :]) ** 2, axis=-1)
    r2 = radius * radius
    hits = 0
    for i in range(min_gap, n):
        if np.any(d2[i, : i - min_gap + 1] <= r2):
            hits += 1
    return float(hits) / float(n)


def compute_round_metrics_from_npz(
    npz_path: Path,
    rounds_info_lookup: Dict[int, dict],
    max_round: int = 11,
) -> List[dict]:
    """Extract per-round geometric, targeting, and information metrics from one mission ``.npz``."""
    with np.load(npz_path, allow_pickle=True) as z:
        obs_xy = np.asarray(z['obs_xy'], dtype=np.float64)
        obs_round = np.asarray(z['obs_round'], dtype=np.int32)
        path_xy = np.asarray(z['path_xy'], dtype=np.float64)
        path_round = np.asarray(z['path_round'], dtype=np.int32)
        mu = np.asarray(z['mu'], dtype=np.float64)
        sd = np.asarray(z['sd'], dtype=np.float64)
        realized_len = np.asarray(z['realized_len'], dtype=np.float64)
        e_init = np.asarray(z['E_init_best'], dtype=np.float64)
        e_ref = np.asarray(z['E_ref_best'], dtype=np.float64)

    n_rounds = min(int(len(realized_len)), max_round + 1)
    covered_mask = np.zeros(GRID_PTS.shape[0], dtype=bool)
    prev_obs_list: List[np.ndarray] = []
    out: List[dict] = []

    for r in range(n_rounds):
        obs_r = obs_xy[obs_round == r]
        path_r = path_xy[path_round == r]
        L_r = float(realized_len[r])
        mu_before = mu[r]
        sd_before = sd[r]

        # Prior-round belief targeting at newly sampled points
        sd_vals = sample_grid_bilinear(sd_before, obs_r)
        sd_grid_mean = float(np.mean(sd_before))
        sd_rel = float(np.mean(sd_vals) / sd_grid_mean) if (obs_r.size > 0 and sd_grid_mean > 1e-12) else float('nan')

        mu_pos = np.maximum(mu_before, 0.0)
        mu_grid_mean = float(np.mean(mu_pos))
        if obs_r.size > 0 and mu_grid_mean > 1e-8:
            mu_vals = sample_grid_bilinear(mu_pos, obs_r)
            mu_rel = float(np.mean(mu_vals) / mu_grid_mean)
        else:
            mu_rel = float('nan')

        # Within-round self-overlap & cross-round revisit
        self_ov = compute_within_round_self_overlap(obs_r, radius=0.04, min_gap=2)
        if prev_obs_list and obs_r.size > 0:
            prev_all = np.vstack(prev_obs_list)
            tree_prev = cKDTree(prev_all)
            d_prev, _ = tree_prev.query(obs_r, k=1)
            cross_rev = float(np.mean(d_prev <= 0.04))
        else:
            cross_rev = 0.0

        # Newly covered 64x64 domain cells within r=0.05 per meter of path
        if obs_r.size > 0:
            tree_r = cKDTree(obs_r)
            d_grid, _ = tree_r.query(GRID_PTS, k=1)
            hit_r = d_grid <= 0.05
            newly_hit = hit_r & (~covered_mask)
            new_cov_frac = float(np.mean(newly_hit))
            covered_mask |= hit_r
            prev_obs_list.append(obs_r)
        else:
            new_cov_frac = 0.0
        new_cov_per_m = (new_cov_frac / L_r) if L_r > 1e-9 else float('nan')

        # Path spread & tortuosity
        if path_r.shape[0] >= 2:
            centroid = np.mean(path_r, axis=0)
            rg = float(np.sqrt(np.mean(np.sum((path_r - centroid) ** 2, axis=1))))
            turn_m = compute_turning_per_m(path_r, L_r)
        else:
            rg = float('nan')
            turn_m = float('nan')

        e_i = float(e_init[r]) if r < len(e_init) else float('nan')
        e_f = float(e_ref[r]) if r < len(e_ref) else float('nan')
        e_rat = (e_f / e_i) if (math.isfinite(e_i) and math.isfinite(e_f) and e_i > 1e-12) else float('nan')

        info_row = rounds_info_lookup.get(r, {})
        ig_m = float(info_row['info_gain_per_m']) if 'info_gain_per_m' in info_row else float('nan')
        hd_m = float(info_row['hellinger_drop_per_m']) if 'hellinger_drop_per_m' in info_row else float('nan')
        bc_m = float(info_row['belief_change_per_m']) if 'belief_change_per_m' in info_row else float('nan')
        h_end = float(info_row['hellinger_end']) if 'hellinger_end' in info_row else float('nan')

        out.append(dict(
            round=r,
            realized_len=L_r,
            E_init_best=e_i,
            E_ref_best=e_f,
            E_target_ratio=e_rat,
            sd_rel=sd_rel,
            mu_rel=mu_rel,
            within_self_overlap_r04=self_ov,
            cross_revisit_r04=cross_rev,
            new_cov_r05_per_m=new_cov_per_m,
            radius_of_gyration=rg,
            turning_per_m=turn_m,
            info_gain_per_m=ig_m,
            hellinger_drop_per_m=hd_m,
            belief_change_per_m=bc_m,
            hellinger_end=h_end,
        ))
    return out


def _norm_prob(arr: np.ndarray) -> np.ndarray:
    a = np.maximum(np.asarray(arr, dtype=np.float64), 0.0)
    s = float(np.sum(a))
    if s <= 1e-12:
        return np.full_like(a, 1.0 / a.size)
    return a / s


def _hellinger(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)))


def _eff_area(p: np.ndarray) -> float:
    """Inverse participation ratio normalized to [0, 1] (1 = uniform, small = sharp peaks)."""
    return float(1.0 / (p.size * np.sum(p * p)))


def _visit_field_fast(obs_xy: np.ndarray, sigma: float = 0.05) -> np.ndarray:
    """Normalized Gaussian visit density on the 64x64 grid matching apply_cfm_belief._visit_field."""
    if obs_xy.size == 0:
        return np.zeros((GRID_RES, GRID_RES), dtype=np.float64)
    # Separable 1D exponentials per observation: exact & ~100x faster than 4096xN
    inv2s2 = 0.5 / (sigma * sigma)
    dx2 = (_AX[None, :] - obs_xy[:, 0:1]) ** 2  # (N, 64)
    dy2 = (_AX[None, :] - obs_xy[:, 1:2]) ** 2  # (N, 64)
    ex = np.exp(-dx2 * inv2s2)  # (N, 64)
    ey = np.exp(-dy2 * inv2s2)  # (N, 64)
    v = ey.T @ ex  # (64, 64) row=y, col=x
    vmax = float(np.max(v))
    return v / vmax if vmax > 1e-12 else v


def debt_ucb_grid(mu: np.ndarray, sd: np.ndarray, prev_obs: np.ndarray, kappa: float) -> np.ndarray:
    """Reproduce apply_cfm_belief.debt_density on a 64x64 grid."""
    if prev_obs.size == 0:
        phi = np.maximum(mu + kappa * sd, 0.0) + 1e-6
    else:
        v = _visit_field_fast(prev_obs, sigma=0.05)
        sd_eff = np.maximum(sd * (1.0 - v), 1e-6)
        mu_eff = np.maximum(mu, 0.0) * (1.0 - 0.6 * v * (1.0 - np.clip(sd, 0.0, 1.0)))
        phi = np.maximum(mu_eff + kappa * sd_eff, 0.0) + 1e-6
    mx = float(np.max(phi))
    return phi / mx if mx > 1e-12 else phi


def load_truth_grids(panel: str) -> Dict[str, np.ndarray]:
    """Load normalized 64x64 ground-truth probability grids for VAL or CONF25."""
    from research_2026_12 import run_blind_missions as rbm
    shapes = rbm.load_shape_set(panel, None, truth_res=GRID_RES)
    out: Dict[str, np.ndarray] = {}
    for s, t in shapes:
        t64 = np.asarray(rbm.truth_on_grid(t), dtype=np.float64)
        out[s] = _norm_prob(t64)
    return out


def compute_acquisition_diagnostic(
    base: Path,
    panels: Sequence[Tuple[str, str, bool]] = (('VAL', 'e1_1_main_val', True), ('CONF25', 'e1_6_conf', False)),
    methods: Sequence[str] = ('dit630@0', 'dit630+A25'),
    rounds_check: Sequence[int] = (1, 3, 6, 10),
) -> List[dict]:
    """Compare deployed ``debt_ucb`` vs. alternative acquisition functions from ``acquisition.py``."""
    acq_names = ('debt_ucb', 'phi_ucb', 'phi_mi', 'phi_lse', 'phi_ei', 'phi_eid')
    grouped: Dict[Tuple[str, str, str, int, str], Dict[Tuple[str, str, int], Tuple[float, float, float, float, float]]] = defaultdict(dict)

    for panel, run_id, merge_dup in panels:
        truths = load_truth_grids(panel)
        m_root = base / 'runs' / run_id / 'missions'
        for kernel in ('rbf', 'ak'):
            for shape, p_truth in truths.items():
                u = density(shape) if merge_dup else shape
                for seed in (0, 1, 2):
                    for method in methods:
                        npz_p = m_root / kernel / shape / f's{seed}__{method_to_stem(method)}.npz'
                        if not npz_p.exists():
                            continue
                        with np.load(npz_p, allow_pickle=True) as z:
                            mu_all = np.asarray(z['mu'], dtype=np.float64)
                            sd_all = np.asarray(z['sd'], dtype=np.float64)
                            obs_xy = np.asarray(z['obs_xy'], dtype=np.float64)
                            obs_r = np.asarray(z['obs_round'], dtype=np.int32)
                            kappas = np.asarray(z['kappa'], dtype=np.float64)

                        for r in rounds_check:
                            if r >= len(kappas) or r >= mu_all.shape[0]:
                                continue
                            mu_r = mu_all[r]
                            sd_r = sd_all[r]
                            kap = float(kappas[r])
                            prev_obs = obs_xy[obs_r < r]
                            p_sd = _norm_prob(sd_r)
                            top20_sd = sd_r >= np.quantile(sd_r, 0.80)
                            mu_pos = np.maximum(mu_r, 0.0)
                            top20_mu = mu_pos >= np.quantile(mu_pos, 0.80) if np.max(mu_pos) > 1e-8 else np.zeros_like(top20_sd)

                            mu_t = torch.from_numpy(mu_r.astype(np.float32))
                            sd_t = torch.from_numpy(sd_r.astype(np.float32))
                            # gamma for GP-MI approximated by cumulative variance reduction (1 - mean(sd^2))
                            gamma = max(0.0, float(1.0 - np.mean(sd_r ** 2)))
                            phis = {
                                'debt_ucb': debt_ucb_grid(mu_r, sd_r, prev_obs, kap),
                                'phi_ucb': acq.phi_ucb(mu_t, sd_t, kappa=kap).numpy().astype(np.float64),
                                'phi_mi': acq.phi_mi(mu_t, sd_t, kappa=kap, gamma=gamma).numpy().astype(np.float64),
                                'phi_lse': acq.phi_lse(mu_t, sd_t, tau=0.25).numpy().astype(np.float64),
                                'phi_ei': acq.phi_ei(mu_t, sd_t, xi=0.01).numpy().astype(np.float64),
                                'phi_eid': acq.phi_eid(mu_t, sd_t, kappa=kap, noise=0.05).numpy().astype(np.float64),
                            }
                            for aname in acq_names:
                                p_phi = _norm_prob(phis[aname])
                                ea = _eff_area(p_phi)
                                h_sd = _hellinger(p_phi, p_sd)
                                h_tr = _hellinger(p_phi, p_truth)
                                m_sd = float(np.sum(p_phi[top20_sd]))
                                m_mu = float(np.sum(p_phi[top20_mu])) if np.any(top20_mu) else float('nan')
                                grouped[(panel, kernel, method, r, aname)][(u, shape, seed)] = (ea, h_sd, h_tr, m_sd, m_mu)

    rows: List[dict] = []
    for (panel, kernel, method, r, aname), umap in sorted(grouped.items()):
        # Aggregate per unit
        by_u: Dict[str, Dict[str, List[Tuple[float, float, float, float, float]]]] = defaultdict(lambda: defaultdict(list))
        for (u, s, _sd), tup in umap.items():
            by_u[u][s].append(tup)
        unit_vals = []
        for u in sorted(by_u):
            s_means = [np.nanmean(np.asarray(vs, dtype=np.float64), axis=0) for vs in by_u[u].values()]
            unit_vals.append(np.nanmean(np.asarray(s_means, dtype=np.float64), axis=0))
        mat = np.asarray(unit_vals, dtype=np.float64)
        ea_m, ea_lo, ea_hi = _boot_ci_median(mat[:, 0], seed=31)
        hsd_m, _, _ = _boot_ci_median(mat[:, 1], seed=32)
        htr_m, _, _ = _boot_ci_median(mat[:, 2], seed=33)
        msd_m, _, _ = _boot_ci_median(mat[:, 3], seed=34)
        mmu_m, _, _ = _boot_ci_median(mat[:, 4], seed=35)
        rows.append(dict(
            panel=panel,
            kernel=kernel,
            source_method=method,
            round=r,
            acquisition=aname,
            n_units=mat.shape[0],
            eff_area_median=ea_m,
            eff_area_ci_lo=ea_lo,
            eff_area_ci_hi=ea_hi,
            hellinger_to_sd_median=hsd_m,
            hellinger_to_truth_median=htr_m,
            mass_on_top20_sd_median=msd_m,
            mass_on_top20_mu_median=mmu_m,
        ))
    return rows


def _aggregate_unit_dict(vals: Dict[Tuple[str, str, int], float]) -> Tuple[List[str], np.ndarray]:
    by_u: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for (u, s, _seed), v in vals.items():
        if math.isfinite(v):
            by_u[u][s].append(float(v))
    units = sorted(by_u)
    out = []
    for u in units:
        s_means = [float(np.mean(vs)) for vs in by_u[u].values()]
        out.append(float(np.mean(s_means)))
    return units, np.asarray(out, dtype=np.float64)


def make_figure(
    out_png: Path,
    round_rows: List[dict],
    paired_rows: List[dict],
    acq_rows: List[dict],
) -> None:
    """Create a 2x2 publication-grade diagnostic figure in CLAUDE.md Visualization Aesthetics."""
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
        'font.size': 9,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=180)
    fig.patch.set_facecolor('white')

    # Panel (a): Goodhart paradox — E_ref_best (target error) vs new_cov_r05_per_m across rounds (CONF25, AK)
    ax = axes[0, 0]
    ax2 = ax.twinx()
    styles = {
        'dit630@0': ('#00C853', '-', 'o'),
        'dit630+A25': ('#1565C0', '--', 's'),
        'igreedy': ('#D32F2F', ':', '^'),
    }
    for m, (col, ls, mk) in styles.items():
        sub = [r for r in round_rows if r['panel'] == 'CONF25' and r['kernel'] == 'ak' and r['method'] == m]
        sub.sort(key=lambda x: x['round'])
        rs = [r['round'] + 1 for r in sub]
        cov = [100.0 * r['new_cov_r05_per_m_median'] for r in sub]
        ax.plot(rs, cov, color=col, ls=ls, marker=mk, lw=2.1, ms=4.5, label=f'{m} (new cov %/m)')
        if m != 'igreedy':
            eref = [r['E_ref_best_median'] for r in sub]
            ax2.plot(rs, eref, color=col, ls='-.', lw=1.2, alpha=0.55)
    ax.set_xlabel('Round (1..12)')
    ax.set_ylabel('Newly covered domain cells (r=0.05) per meter (%)')
    ax2.set_ylabel('Planning-target E_ref_best (dash-dot, lower = tighter fit)', color='#666666')
    ax2.tick_params(axis='y', colors='#666666')
    ax.set_title('(a) CONF25 AK: +A25 fits phi_t tighter (dash-dot) yet explores less per meter')
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=8, loc='upper right', framealpha=0.92)

    # Panel (b): Paired relative mechanism shift (dit630@0 vs dit630+A25, all rounds 1..12)
    ax = axes[0, 1]
    labels_b = ['VAL RBF', 'VAL AK', 'CONF25 RBF', 'CONF25 AK']
    pairs_b = [('VAL', 'rbf'), ('VAL', 'ak'), ('CONF25', 'rbf'), ('CONF25', 'ak')]
    x = np.arange(len(labels_b))
    w = 0.20

    def _rel_pct(panel, kernel, metric):
        for r in paired_rows:
            if (r['panel'] == panel and r['kernel'] == kernel and r['phase'] == 'all_0_11'
                    and r['method_a'] == 'dit630@0' and r['method_b'] == 'dit630+A25'
                    and r['metric'] == metric):
                return 100.0 * r['median_diff'] / max(abs(r['b_median']), 1e-12)
        return float('nan')

    v_sd = [_rel_pct(p, k, 'sd_rel') for p, k in pairs_b]
    v_ig = [_rel_pct(p, k, 'info_gain_per_m') for p, k in pairs_b]
    v_cov = [_rel_pct(p, k, 'new_cov_r05_per_m') for p, k in pairs_b]
    v_rev = [_rel_pct(p, k, 'cross_revisit_r04') for p, k in pairs_b]
    ax.bar(x - 1.5 * w, v_sd, width=w, color='#00C853', alpha=0.90, label='Uncertainty targeting (sd_rel)')
    ax.bar(x - 0.5 * w, v_ig, width=w, color='#1565C0', alpha=0.88, label='Joint info gain / m')
    ax.bar(x + 0.5 * w, v_cov, width=w, color='#26A69A', alpha=0.88, label='New domain coverage / m')
    ax.bar(x + 1.5 * w, v_rev, width=w, color='#FF6F00', alpha=0.88, label='Cross-round revisit (r=0.04)')
    ax.axhline(0.0, color='#333333', lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b)
    ax.set_ylabel('Relative shift: (dit630@0 - dit630+A25) / dit630+A25 (%)')
    ax.set_title('(b) Paired shift (rounds 1..12): raw seeks higher sigma & avoids revisits')
    ax.grid(True, axis='y', alpha=0.2)
    ax.legend(fontsize=7.6, loc='upper right', framealpha=0.92)

    # Panel (c): Exploration targeting (sd_rel) across rounds (CONF25, RBF vs AK)
    ax = axes[1, 0]
    for kern, mk, alpha_l in (('ak', 'o', 0.95), ('rbf', 's', 0.65)):
        for m, col, ls in (('dit630@0', '#00C853', '-'), ('dit630+A25', '#1565C0', '--'), ('igreedy', '#D32F2F', ':')):
            sub = [r for r in round_rows if r['panel'] == 'CONF25' and r['kernel'] == kern and r['method'] == m]
            sub.sort(key=lambda x: x['round'])
            rs = [r['round'] + 1 for r in sub]
            sdr = [r['sd_rel_median'] for r in sub]
            ax.plot(rs, sdr, color=col, ls=ls, marker=mk, ms=4.0, lw=1.8, alpha=alpha_l,
                    label=f'{kern.upper()} {m}')
    ax.axhline(1.0, color='#555555', ls='--', lw=1.0, label='Uniform random (1.0)')
    ax.set_ylim(0.48, 1.46)
    ax.set_xlabel('Round (1..12)')
    ax.set_ylabel('Normalized uncertainty at sampled points (sd_rel)')
    ax.set_title('(c) CONF25 uncertainty targeting ratio: raw samples higher-sigma space')
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=7.3, ncol=2, loc='upper right', framealpha=0.92)

    # Panel (d): Acquisition-function diagnostic on stored CONF25 AK beliefs (dit630@0)
    ax = axes[1, 1]
    acq_order = ['debt_ucb', 'phi_ucb', 'phi_mi', 'phi_lse', 'phi_ei', 'phi_eid']
    acq_cols = ['#1565C0', '#42A5F5', '#00C853', '#FF6F00', '#D32F2F', '#7B1FA2']
    for aname, col in zip(acq_order, acq_cols):
        sub = [r for r in acq_rows if r['panel'] == 'CONF25' and r['kernel'] == 'ak'
               and r['source_method'] == 'dit630@0' and r['acquisition'] == aname]
        sub.sort(key=lambda x: x['round'])
        if not sub:
            continue
        rs = [r['round'] + 1 for r in sub]
        ea = [100.0 * r['eff_area_median'] for r in sub]
        ax.plot(rs, ea, marker='o', lw=2.0, color=col, label=aname)
    ax.set_xlabel('Round (before execution)')
    ax.set_ylabel('Effective target support area (%)')
    ax.set_title('(d) Acquisition concentration on stored CONF25 AK beliefs (100% = uniform)')
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=8, loc='upper right', framealpha=0.92)

    fig.suptitle('RQ1 Mechanism Audit: Goodhart Over-Optimization of Imperfect Belief Targets (Raw @0 vs. +A25)',
                 fontsize=12.2, fontweight='bold', color='#1A1A2E', y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor='white')
    plt.close(fig)


def run_all(base: Path, out_dir: Path) -> dict:
    panels = [
        ('VAL', 'e1_1_main_val', True, VAL_METHODS, RAW_PAIRS_VAL),
        ('CONF25', 'e1_6_conf', False, CONF_METHODS, RAW_PAIRS_CONF),
    ]
    metric_cols = (
        'realized_len', 'E_init_best', 'E_ref_best', 'E_target_ratio',
        'sd_rel', 'mu_rel', 'within_self_overlap_r04', 'cross_revisit_r04',
        'new_cov_r05_per_m', 'radius_of_gyration', 'turning_per_m',
        'info_gain_per_m', 'hellinger_drop_per_m', 'belief_change_per_m',
    )

    method_phase_rows: List[dict] = []
    paired_rows: List[dict] = []
    round_curve_rows: List[dict] = []
    n_missions_loaded = 0

    for panel, run_id, merge_dup, methods, raw_pairs in panels:
        run_dir = base / 'runs' / run_id
        # Index rounds_info.csv
        ri_lookup: Dict[Tuple[str, str, int, str], Dict[int, dict]] = defaultdict(dict)
        for r in _read_csv(run_dir / 'analysis' / 'rounds_info.csv'):
            ri_lookup[(r['kernel'], r['shape'], int(r['seed']), r['method'])][int(r['round'])] = r

        m_root = run_dir / 'missions'
        for kernel in ('rbf', 'ak'):
            shapes = sorted(p.name for p in (m_root / kernel).iterdir() if p.is_dir())
            # Store per-method -> per-phase -> metric -> {(u, shape, seed): val}
            phase_data: Dict[Tuple[str, str, str], Dict[Tuple[str, str, int], float]] = defaultdict(dict)
            round_data: Dict[Tuple[str, int, str], Dict[Tuple[str, str, int], float]] = defaultdict(dict)

            for shape in shapes:
                u = density(shape) if merge_dup else shape
                for seed in (0, 1, 2):
                    uk = (u, shape, seed)
                    for method in methods:
                        npz_p = m_root / kernel / shape / f's{seed}__{method_to_stem(method)}.npz'
                        if not npz_p.exists():
                            continue
                        n_missions_loaded += 1
                        r_metrics = compute_round_metrics_from_npz(
                            npz_p, ri_lookup.get((kernel, shape, seed, method), {}), max_round=11,
                        )
                        for rm in r_metrics:
                            rr = rm['round']
                            for mc in metric_cols:
                                v = rm[mc]
                                if math.isfinite(v):
                                    round_data[(method, rr, mc)][uk] = v
                        for ph_name, r_lo, r_hi in PHASES:
                            sub = [rm for rm in r_metrics if r_lo <= rm['round'] <= r_hi]
                            if not sub:
                                continue
                            for mc in metric_cols:
                                vs = [rm[mc] for rm in sub if math.isfinite(rm[mc])]
                                if vs:
                                    phase_data[(method, ph_name, mc)][uk] = float(np.mean(vs))

            # Summarize method x phase
            for method in methods:
                for ph_name, _, _ in PHASES:
                    row = dict(panel=panel, kernel=kernel, method=method, phase=ph_name)
                    has_any = False
                    for mc in metric_cols:
                        dmap = phase_data.get((method, ph_name, mc), {})
                        if dmap:
                            has_any = True
                            units, arr = _aggregate_unit_dict(dmap)
                            med, lo, hi = _boot_ci_median(arr, seed=41)
                            row['n_units'] = len(units)
                            row[f'{mc}_median'] = med
                            row[f'{mc}_ci_lo'] = lo
                            row[f'{mc}_ci_hi'] = hi
                        else:
                            row[f'{mc}_median'] = float('nan')
                            row[f'{mc}_ci_lo'] = float('nan')
                            row[f'{mc}_ci_hi'] = float('nan')
                    if has_any:
                        method_phase_rows.append(row)

            # Summarize round curves (rounds 0..11)
            for method in methods:
                for rr in range(12):
                    row = dict(panel=panel, kernel=kernel, method=method, round=rr)
                    has_any = False
                    for mc in ('realized_len', 'E_ref_best', 'sd_rel', 'mu_rel',
                               'within_self_overlap_r04', 'cross_revisit_r04',
                               'new_cov_r05_per_m', 'turning_per_m', 'info_gain_per_m',
                               'hellinger_drop_per_m'):
                        dmap = round_data.get((method, rr, mc), {})
                        if dmap:
                            has_any = True
                            units, arr = _aggregate_unit_dict(dmap)
                            med, lo, hi = _boot_ci_median(arr, seed=51)
                            row['n_units'] = len(units)
                            row[f'{mc}_median'] = med
                            row[f'{mc}_ci_lo'] = lo
                            row[f'{mc}_ci_hi'] = hi
                        else:
                            row[f'{mc}_median'] = float('nan')
                            row[f'{mc}_ci_lo'] = float('nan')
                            row[f'{mc}_ci_hi'] = float('nan')
                    if has_any:
                        round_curve_rows.append(row)

            # Paired contrasts raw @0 minus refined +A25
            for ma, mb in raw_pairs:
                for ph_name, _, _ in PHASES:
                    for mc in ('realized_len', 'E_ref_best', 'sd_rel', 'mu_rel',
                               'within_self_overlap_r04', 'cross_revisit_r04',
                               'new_cov_r05_per_m', 'radius_of_gyration', 'turning_per_m',
                               'info_gain_per_m', 'hellinger_drop_per_m'):
                        da = phase_data.get((ma, ph_name, mc), {})
                        db = phase_data.get((mb, ph_name, mc), {})
                        common = sorted(set(da) & set(db))
                        if len(common) < 6:
                            continue
                        sub_a = {k: da[k] for k in common}
                        sub_b = {k: db[k] for k in common}
                        units, diff = paired_unit_differences(sub_a, sub_b)
                        med, lo, hi = _boot_ci_median(diff, seed=61)
                        w = wilcoxon_units(diff)
                        paired_rows.append(dict(
                            panel=panel,
                            kernel=kernel,
                            phase=ph_name,
                            method_a=ma,
                            method_b=mb,
                            metric=mc,
                            n_units=len(units),
                            n_pairs=len(common),
                            a_median=float(np.median(_aggregate_unit_dict(sub_a)[1])),
                            b_median=float(np.median(_aggregate_unit_dict(sub_b)[1])),
                            median_diff=med,
                            ci_lo=lo,
                            ci_hi=hi,
                            mean_diff=float(np.mean(diff)),
                            n_a_higher=int(np.sum(diff > 0)),
                            n_a_lower=int(np.sum(diff < 0)),
                            p_wilcoxon=w['p'],
                        ))

    acq_rows = compute_acquisition_diagnostic(base)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / 'mechanism_by_method_phase.csv', method_phase_rows)
    _write_csv(out_dir / 'mechanism_paired_raw_vs_a25.csv', paired_rows)
    _write_csv(out_dir / 'mechanism_round_curves.csv', round_curve_rows)
    _write_csv(out_dir / 'acquisition_comparison.csv', acq_rows)

    make_figure(out_dir / 'fig_raw_vs_refined_mechanism.png', round_curve_rows, paired_rows, acq_rows)

    # Compact headline summary
    headlines = {}
    for p in ('VAL', 'CONF25'):
        for k in ('rbf', 'ak'):
            key = f'{p}_{k}_dit630_raw_vs_a25'
            sub = {r['metric']: r for r in paired_rows
                   if r['panel'] == p and r['kernel'] == k and r['phase'] == 'all_0_11'
                   and r['method_a'] == 'dit630@0' and r['method_b'] == 'dit630+A25'}
            headlines[key] = {
                mc: dict(
                    a_med=round(sub[mc]['a_median'], 5),
                    b_med=round(sub[mc]['b_median'], 5),
                    diff=round(sub[mc]['median_diff'], 5),
                    p=round(sub[mc]['p_wilcoxon'], 6),
                )
                for mc in ('E_ref_best', 'within_self_overlap_r04', 'cross_revisit_r04',
                           'new_cov_r05_per_m', 'sd_rel', 'turning_per_m', 'info_gain_per_m',
                           'hellinger_drop_per_m')
                if mc in sub
            }

    diag = dict(
        n_missions_loaded=n_missions_loaded,
        n_method_phase_rows=len(method_phase_rows),
        n_paired_rows=len(paired_rows),
        n_round_curve_rows=len(round_curve_rows),
        n_acq_rows=len(acq_rows),
        headlines=headlines,
    )
    (out_dir / 'diagnostics.json').write_text(json.dumps(diag, indent=2), encoding='utf-8')
    return diag


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Mechanistic Goodhart-law audit of RQ1 raw @0 vs refined +A25.')
    ap.add_argument('cmd', choices=['all'], help='Subcommand to execute.')
    ap.add_argument('--base', type=Path, default=DEFAULT_BASE, help='Research output base directory.')
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT, help='Output directory for CSVs and figure.')
    args = ap.parse_args(argv)
    diag = run_all(args.base, args.out)
    print(json.dumps(diag, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
