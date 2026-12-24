"""Mechanistic spatial, spectral, observation-geometry, and AK-lengthscale analysis for RQ1.

Pure read-only CPU analysis on the completed blind active-sensing missions:
  - VAL:    Kontext/2026-12-19_autonome_forschung/runs/e1_1_main_val (2,100 missions, 24 merged units)
  - CONF25: Kontext/2026-12-19_autonome_forschung/runs/e1_6_conf     (1,200 missions, 25 units)

Computes:
  1. Registered secondary endpoints from horizons.csv (`captured_mass` in top-30% belief cells and
     `kl_truth_belief`) at D in {10, 20, 30, 45, 60} with unit medians and 95% cluster-bootstrap CIs.
  2. Exact additive foreground vs. background Hellinger^2 decomposition:
         H^2(p_truth, p_t) = H^2_fg + H^2_bg   (exact to machine precision),
     plus background false-positive mass, foreground TV overlap, and top-30% captured truth mass.
  3. Exact additive 2D cosine (ergodic K=10) spatial-frequency error decomposition of the belief
     into low (0 < ||k|| <= 3), mid (3 < ||k|| <= 6), and high (||k|| > 6) frequency bands.
  4. Exact observation geometry at cumulative distances D in {15, 30, 60}: global covering radius
     (fill distance h_fill), d95, foreground covering radius h_fill_fg, truth-weighted nearest
     observation distance d_truth, and foreground observation fraction.
  5. Exact Attentive Kernel (AK) local effective lengthscale adaptation ell_bg / ell_fg evaluated
     from the stored AK network parameters across rounds r in {0, 2, 5, 11} and final round.
  6. Paired mechanism contrasts and within-shape Spearman correlations linking spatial geometry
     and kernel adaptation to H(60), RMDT90, and E_truth(60).
  7. Publication-quality 2x2 summary figure in CLAUDE.md aesthetics.

Usage (CPU-only, read-only):
    python thesis_architecture/research_2026_12/analyze_e1_spatial_mechanism.py --out <out_dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

_HERE = pathlib.Path(__file__).resolve().parent
_ARCH = _HERE.parent
_REPO = _ARCH.parent
for p in (_ARCH, _ARCH / 'exploration', _ARCH / 'evaluation_full_matrix'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ergodic_energy_torch import K_DEFAULT, W_ERGODIC, make_k_grid  # noqa: E402
from research_2026_12 import analyze_e1_stats as base  # noqa: E402
from research_2026_12 import belief_metrics as bm  # noqa: E402
from research_2026_12 import run_blind_missions as rbm  # noqa: E402
from research_2026_12 import stats  # noqa: E402

DEFAULT_OUT = _REPO / 'Kontext/2026-12-19_autonome_forschung/e1_spatial_mechanism'
FG_REL_THRESH = 0.01
GRID_RES = 64
HORIZON_D = (10, 20, 30, 45, 60)
GEOM_D = (15.0, 30.0, 60.0)
AK_ROUNDS = (0, 2, 5, 11)
CONTRAST_PAIRS = (
    ('dit630@0', 'igreedy'),
    ('old500@0', 'igreedy'),
    ('dit630@0', 'dit630+A25'),
    ('old500@0', 'old500+A25'),
    ('dit630@0', 'lin+A100'),
    ('dit630@0', 'lawn'),
    ('igreedy', 'lawn'),
    ('dit630+A25', 'igreedy'),
)


def make_grid_xy(res: int = GRID_RES) -> np.ndarray:
    """Flattened (res*res, 2) grid coordinates (x, y) matching [row=y, col=x]."""
    g = np.linspace(0.0, 1.0, res, dtype=np.float64)
    yy, xx = np.meshgrid(g, g, indexing='ij')
    return np.stack([xx.ravel(), yy.ravel()], axis=-1)


def make_spectral_basis(res: int = GRID_RES, K: int = K_DEFAULT) -> dict:
    """Precompute the 2D cosine basis (res*res, K^2) and band masks matching ErgodicEnergyTorch."""
    xy = make_grid_xy(res)
    k_idx, lam = make_k_grid(K)
    # F_k(x, y) = cos(pi * k1 * x) * cos(pi * k2 * y)
    F = np.cos(math.pi * xy[:, 0:1] * k_idx[None, :, 0]) * np.cos(
        math.pi * xy[:, 1:2] * k_idx[None, :, 1]
    )
    knorm = np.sqrt((k_idx ** 2).sum(axis=1))
    bands = {
        'low': (knorm > 0.0) & (knorm <= 3.0),
        'mid': (knorm > 3.0) & (knorm <= 6.0),
        'high': knorm > 6.0,
    }
    return dict(xy=xy, k_idx=k_idx, lam=lam, F=F, bands=bands)


def foreground_mask(truth: np.ndarray, rel_thresh: float = FG_REL_THRESH) -> np.ndarray:
    """Boolean mask of the true support S_fg = {q_truth > rel_thresh * max(q_truth)}."""
    t = np.clip(np.asarray(truth, dtype=np.float64), 0.0, None)
    tmax = float(t.max())
    if tmax <= 0.0:
        return np.ones(t.shape, dtype=bool)
    return t > (rel_thresh * tmax)


def decompose_belief(mu: np.ndarray, truth: np.ndarray, fg_mask: np.ndarray,
                     spec: dict, alpha: float = bm.ALPHA) -> dict:
    """Exact additive H^2 foreground/background and K=10 spectral-band decomposition."""
    p_b = bm.normalize_density(mu, alpha).ravel()
    p_t = bm.normalize_density(truth, alpha).ravel()
    fg = fg_mask.ravel()
    bg = ~fg

    diff_sq = 0.5 * (np.sqrt(p_t) - np.sqrt(p_b)) ** 2
    h2_fg = float(diff_sq[fg].sum())
    h2_bg = float(diff_sq[bg].sum())
    h2_tot = float(diff_sq.sum())
    hell = math.sqrt(max(0.0, h2_tot))

    bg_false_mass = float(p_b[bg].sum())
    fg_tv_recall = float(np.minimum(p_t[fg], p_b[fg]).sum())
    cap30 = bm.captured_truth_mass(mu, truth, bm.TOP_FRAC)

    # Exact K=10 Fourier coefficients of normalized densities p_b and p_t
    delta_c = (p_b - p_t) @ spec['F']
    weighted = 0.5 * W_ERGODIC * spec['lam'] * (delta_c ** 2)
    e_low = float(weighted[spec['bands']['low']].sum())
    e_mid = float(weighted[spec['bands']['mid']].sum())
    e_high = float(weighted[spec['bands']['high']].sum())
    e_tot = float(weighted.sum())

    # Unweighted RMS coefficient error per band
    rms_low = float(np.sqrt(np.mean(delta_c[spec['bands']['low']] ** 2)))
    rms_mid = float(np.sqrt(np.mean(delta_c[spec['bands']['mid']] ** 2)))
    rms_high = float(np.sqrt(np.mean(delta_c[spec['bands']['high']] ** 2)))

    return dict(
        hellinger=hell,
        h2_total=h2_tot,
        h2_fg=h2_fg,
        h2_bg=h2_bg,
        bg_error_share=(h2_bg / h2_tot) if h2_tot > 0.0 else 0.0,
        bg_false_mass=bg_false_mass,
        fg_tv_recall=fg_tv_recall,
        captured_mass_top30=cap30,
        e_belief_total=e_tot,
        e_belief_low=e_low,
        e_belief_mid=e_mid,
        e_belief_high=e_high,
        low_error_share=(e_low / e_tot) if e_tot > 0.0 else 0.0,
        high_error_share=(e_high / e_tot) if e_tot > 0.0 else 0.0,
        rms_low=rms_low,
        rms_mid=rms_mid,
        rms_high=rms_high,
    )


def observation_geometry(obs_xy: np.ndarray, obs_cum_dist: np.ndarray,
                         grid_xy: np.ndarray, truth_prob: np.ndarray,
                         fg_mask: np.ndarray, d_limit: float) -> dict:
    """Exact observation geometry metrics for all observations with cum_dist <= d_limit."""
    sel = obs_cum_dist <= (float(d_limit) + 1e-9)
    pts = np.asarray(obs_xy[sel], dtype=np.float64).reshape(-1, 2)
    n_obs = int(pts.shape[0])
    if n_obs == 0:
        return dict(n_obs=0, h_fill=float('nan'), d95=float('nan'), d_mean=float('nan'),
                    h_fill_fg=float('nan'), d_truth=float('nan'),
                    obs_fg_frac=float('nan'), obs_bg_frac=float('nan'))
    tree = cKDTree(pts)
    dists, _ = tree.query(grid_xy, k=1)
    fg = fg_mask.ravel()
    tp = truth_prob.ravel()

    # Map each observation to its nearest grid cell to test foreground membership
    res = fg_mask.shape[0]
    col = np.clip(np.rint(pts[:, 0] * (res - 1)).astype(int), 0, res - 1)
    row = np.clip(np.rint(pts[:, 1] * (res - 1)).astype(int), 0, res - 1)
    in_fg = fg_mask[row, col]
    fg_frac = float(np.mean(in_fg))

    return dict(
        n_obs=n_obs,
        h_fill=float(dists.max()),
        d95=float(np.percentile(dists, 95)),
        d_mean=float(dists.mean()),
        h_fill_fg=float(dists[fg].max()) if np.any(fg) else float('nan'),
        d_truth=float(np.sum(tp * dists)),
        obs_fg_frac=fg_frac,
        obs_bg_frac=1.0 - fg_frac,
    )


def ak_local_lengthscales(npz_obj, round_tag: str, grid_xy: np.ndarray,
                          fg_mask: np.ndarray) -> dict | None:
    """Evaluate exact AK local effective lengthscale ell_eff(x) = sum_p z_p(x)^2 * (0.5 * ls_p).

    In BatchedAttentiveKernelGP, inputs are scaled to [-1, 1] via 2*x - 1, so primitive
    lengthscales in [0, 1] domain units are 0.5 * lengthscales (range 0.005..0.25).
    At x = x', attention z @ z^T = ||z||^2 = 1 and each RBF primitive p has weight z_p(x)^2.
    """
    prefix = f'ak_{round_tag}__'
    if f'{prefix}nn_w1' not in npz_obj.files:
        return None
    w1 = np.asarray(npz_obj[f'{prefix}nn_w1'][0], dtype=np.float64)
    b1 = np.asarray(npz_obj[f'{prefix}nn_b1'][0], dtype=np.float64)
    w2 = np.asarray(npz_obj[f'{prefix}nn_w2'][0], dtype=np.float64)
    b2 = np.asarray(npz_obj[f'{prefix}nn_b2'][0], dtype=np.float64)
    w3 = np.asarray(npz_obj[f'{prefix}nn_w3'][0], dtype=np.float64)
    b3 = np.asarray(npz_obj[f'{prefix}nn_b3'][0], dtype=np.float64)
    ls_domain = 0.5 * np.asarray(npz_obj[f'{prefix}lengthscales'], dtype=np.float64)

    xs = 2.0 * grid_xy - 1.0
    h1 = np.tanh(xs @ w1 + b1)
    h2 = np.tanh(h1 @ w2 + b2)
    logits = h2 @ w3 + b3
    logits -= logits.max(axis=-1, keepdims=True)
    z_soft = np.exp(logits)
    z_soft /= z_soft.sum(axis=-1, keepdims=True)
    z_norm = z_soft / np.linalg.norm(z_soft, axis=-1, keepdims=True)
    weights = z_norm ** 2  # (4096, 10), rows sum to 1.0
    ell = weights @ ls_domain  # (4096,)

    fg = fg_mask.ravel()
    bg = ~fg
    ell_fg = float(ell[fg].mean()) if np.any(fg) else float('nan')
    ell_bg = float(ell[bg].mean()) if np.any(bg) else float('nan')
    return dict(
        ak_ell_mean=float(ell.mean()),
        ak_ell_std=float(ell.std()),
        ak_ell_fg=ell_fg,
        ak_ell_bg=ell_bg,
        ak_ell_ratio=(ell_bg / ell_fg) if (ell_fg > 0.0 and np.isfinite(ell_bg)) else float('nan'),
    )


def _shape_family(name: str) -> str:
    n = name.replace('conf_', '')
    if 'gmm' in n:
        return 'gmm'
    if 'ana_poly' in n:
        return 'analytic_polygon'
    if 'organic' in n:
        return 'organic'
    return 'glyph'


def _fast_median_ci(arr: np.ndarray, n_boot: int, seed: int, alpha: float = 0.05) -> tuple[float, float]:
    """Vectorized percentile bootstrap CI for the median of 1-per-unit independent unit values.

    Mathematically identical to stats.cluster_bootstrap_ci(arr, units, np.median) when each unit
    appears once, while ~300x faster for large tables.
    """
    a = np.asarray(arr, dtype=np.float64)
    n = len(a)
    if n == 0:
        return float('nan'), float('nan')
    if n == 1:
        return float(a[0]), float(a[0])
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boots = np.median(a[idx], axis=1)
    lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def _boot_unit_summary(values_by_key: dict, duplicates: dict, n_boot: int, seed: int) -> dict:
    """Two-step unit aggregation (seed mean -> duplicate merge) + median & cluster bootstrap CI."""
    clean = {k: float(v) for k, v in values_by_key.items() if v is not None and np.isfinite(v)}
    if not clean:
        return dict(n_missions=0, n_units=0, median=float('nan'), mean=float('nan'),
                    ci_lo=float('nan'), ci_hi=float('nan'))
    units, arr, _ = base.two_step_unit_means(clean, duplicates)
    lo, hi = _fast_median_ci(arr, n_boot=n_boot, seed=seed)
    return dict(
        n_missions=len(clean),
        n_units=len(units),
        median=float(np.median(arr)),
        mean=float(np.mean(arr)),
        ci_lo=lo,
        ci_hi=hi,
    )


def _paired_contrast(vals_a: dict, vals_b: dict, duplicates: dict, n_boot: int, seed: int) -> dict:
    """Paired A - B contrast aggregated per base density unit."""
    ca = {k: float(v) for k, v in vals_a.items() if v is not None and np.isfinite(v)}
    cb = {k: float(v) for k, v in vals_b.items() if v is not None and np.isfinite(v)}
    shared = sorted(set(ca) & set(cb))
    if not shared:
        return dict(n_pairs=0, n_units=0, median_diff=float('nan'), ci_lo=float('nan'),
                    ci_hi=float('nan'), p_wilcoxon=float('nan'), frac_neg=float('nan'))
    units, diffs = base.paired_unit_diffs({k: ca[k] for k in shared}, {k: cb[k] for k in shared}, duplicates)
    lo, hi = _fast_median_ci(diffs, n_boot=n_boot, seed=seed)
    w = stats.wilcoxon_units(diffs)
    return dict(
        n_pairs=len(shared),
        n_units=len(units),
        median_diff=float(np.median(diffs)),
        ci_lo=lo,
        ci_hi=hi,
        p_wilcoxon=float(w['p']),
        frac_neg=float(np.mean(diffs < 0.0)),
    )


def load_panel_truths(shape_set: str) -> dict[str, dict]:
    """Load 64x64 truth grids, normalized probabilities, and foreground masks."""
    out = {}
    for name, grid in rbm.load_shape_set(shape_set, None, GRID_RES):
        arr = np.asarray(grid, dtype=np.float64)
        pos = np.clip(arr, 0.0, None)
        s = float(pos.sum())
        prob = pos / s if s > 0 else np.full(pos.shape, 1.0 / pos.size)
        fg = foreground_mask(arr, FG_REL_THRESH)
        out[name] = dict(
            truth=arr,
            prob=prob,
            fg=fg,
            fg_area_frac=float(fg.mean()),
            fg_mass_frac=float(prob[fg].sum()),
            family=_shape_family(name),
        )
    return out


def analyze_secondary_horizons(panel: str, run_id: str, duplicates: dict,
                               n_boot: int) -> list[dict]:
    """Summarize registered secondary endpoints (captured_mass, kl_truth_belief, hellinger) from horizons.csv."""
    hz_path = base.RUNS_ROOT / run_id / 'analysis' / 'horizons.csv'
    buckets: dict[tuple[str, str, int, str], dict] = defaultdict(dict)
    with open(hz_path, 'r', encoding='utf-8', newline='') as fh:
        for row in csv.DictReader(fh):
            d = int(round(float(row['D'])))
            if d not in HORIZON_D:
                continue
            key = (row['shape'], int(row['seed']))
            k, m = row['kernel'], row['method']
            for col in ('captured_mass', 'kl_truth_belief', 'hellinger', 'uncertainty_proxy'):
                v = float(row[col])
                buckets[(k, m, d, col)][key] = v

    rows = []
    km_pairs = sorted({(k, m) for (k, m, _, _) in buckets})
    for idx, (k, m) in enumerate(km_pairs):
        for d in HORIZON_D:
            rec = dict(panel=panel, kernel=k, method=m, D=d)
            for c_idx, col in enumerate(('captured_mass', 'kl_truth_belief', 'hellinger', 'uncertainty_proxy')):
                s = _boot_unit_summary(buckets[(k, m, d, col)], duplicates, n_boot, seed=100 + idx * 17 + d + c_idx)
                if col == 'captured_mass':
                    rec['n_missions'] = s['n_missions']
                    rec['n_units'] = s['n_units']
                rec[f'{col}_med'] = s['median']
                rec[f'{col}_ci_lo'] = s['ci_lo']
                rec[f'{col}_ci_hi'] = s['ci_hi']
            rows.append(rec)
    return rows


def process_missions(panel: str, run_id: str, truths: dict[str, dict], spec: dict) -> dict:
    """Read all mission npz files (strictly read-only) and extract spatial/spectral/geometry/AK rows."""
    run_dir = base.RUNS_ROOT / run_id
    missions_csv = base.read_csv(run_dir / 'analysis' / 'missions.csv')
    # Also load E_truth(60) if available
    etruth_map: dict[tuple[str, str, str, int], float] = {}
    et_path = run_dir / 'analysis' / 'stats_truth' / 'e_truth.csv'
    if et_path.exists():
        for r in base.read_csv(et_path):
            v = r.get('Earc_60')
            if v is not None and v != '':
                etruth_map[(r['kernel'], r['method'], r['shape'], int(r['seed']))] = float(v)

    # Also grab captured_mass & kl_truth_belief at D=60 from horizons.csv for contrast table
    hz60: dict[tuple[str, str, str, int], dict] = {}
    with open(run_dir / 'analysis' / 'horizons.csv', 'r', encoding='utf-8', newline='') as fh:
        for row in csv.DictReader(fh):
            if int(round(float(row['D']))) == 60:
                hz60[(row['kernel'], row['method'], row['shape'], int(row['seed']))] = dict(
                    captured_mass_60=float(row['captured_mass']),
                    kl_truth_60=float(row['kl_truth_belief']),
                    hellinger_60=float(row['hellinger']),
                )

    decomp_rows: list[dict] = []
    geom_rows: list[dict] = []
    ak_rows: list[dict] = []
    mission_table: list[dict] = []

    grid_xy = spec['xy']
    for mr in missions_csv:
        k, shape, seed, method = mr['kernel'], mr['shape'], int(mr['seed']), mr['method']
        safe_m = method.replace('@', '_').replace('+', '_')
        npz_path = run_dir / 'missions' / k / shape / f's{seed}__{safe_m}.npz'
        tinfo = truths[shape]
        with np.load(npz_path, allow_pickle=False) as z:
            mu_all = z['mu']                 # (n_rounds + 1, 64, 64); index 0 is prior, index r+1 is after round r
            cum_dist = z['cum_dist']         # (n_rounds,)
            obs_xy = z['obs_xy']
            obs_cd = z['obs_cum_dist']
            n_rounds = int(len(cum_dist))

            # Select belief snapshots:
            # - round12: mu[12] (exact round 12 = index 12 if n_rounds >= 12)
            # - final: mu[n_rounds] (end of mission, typically D >= 60)
            # - D<=15 and D<=30: last completed round with cum_dist <= D (index idx+1)
            snaps = {}
            if n_rounds >= 12:
                snaps['r12'] = (12, float(cum_dist[11]))
            snaps['final'] = (n_rounds, float(cum_dist[-1]))
            for d_tag, d_val in (('d15', 15.0), ('d30', 30.0)):
                le = np.nonzero(cum_dist <= d_val + 1e-9)[0]
                if len(le) > 0:
                    ri = int(le[-1])
                    snaps[d_tag] = (ri + 1, float(cum_dist[ri]))

            snap_res = {}
            for tag, (mu_idx, cd_val) in snaps.items():
                dec = decompose_belief(mu_all[mu_idx], tinfo['truth'], tinfo['fg'], spec)
                dec.update(panel=panel, kernel=k, shape=shape, seed=seed, method=method,
                           checkpoint=tag, cum_dist_actual=cd_val)
                decomp_rows.append(dec)
                snap_res[tag] = dec

            # Observation geometry at exact D in {15, 30, 60}
            geom_res = {}
            for d_val in GEOM_D:
                g = observation_geometry(obs_xy, obs_cd, grid_xy, tinfo['prob'], tinfo['fg'], d_val)
                g.update(panel=panel, kernel=k, shape=shape, seed=seed, method=method, D=int(d_val))
                geom_rows.append(g)
                geom_res[int(d_val)] = g

            # AK local lengthscale adaptation
            ak_final = None
            if k == 'ak':
                for r_idx in AK_ROUNDS:
                    if r_idx < n_rounds:
                        ak_m = ak_local_lengthscales(z, f'r{r_idx}', grid_xy, tinfo['fg'])
                        if ak_m is not None:
                            ak_m.update(panel=panel, kernel=k, shape=shape, seed=seed, method=method,
                                        round_label=f'r{r_idx + 1}', cum_dist_actual=float(cum_dist[r_idx]))
                            ak_rows.append(ak_m)
                ak_m = ak_local_lengthscales(z, f'r{n_rounds - 1}', grid_xy, tinfo['fg'])
                if ak_m is not None:
                    ak_m.update(panel=panel, kernel=k, shape=shape, seed=seed, method=method,
                                round_label='final', cum_dist_actual=float(cum_dist[-1]))
                    ak_rows.append(ak_m)
                    ak_final = ak_m

        # Unified per-mission summary row for contrasts & within-shape correlations
        h60_info = hz60.get((k, method, shape, seed), {})
        dec_f = snap_res['final']
        dec_12 = snap_res.get('r12', {})
        g60 = geom_res[60]
        rec90 = bool(mr['rec90'])
        rmdt90 = float(mr['time90']) if rec90 else 60.0
        mission_table.append(dict(
            panel=panel, kernel=k, shape=shape, seed=seed, method=method,
            rmdt90=rmdt90,
            H_60=h60_info.get('hellinger_60', float('nan')),
            captured_mass_60=h60_info.get('captured_mass_60', float('nan')),
            kl_truth_60=h60_info.get('kl_truth_60', float('nan')),
            E_truth_60=etruth_map.get((k, method, shape, seed), float('nan')),
            h2_fg_final=dec_f['h2_fg'],
            h2_bg_final=dec_f['h2_bg'],
            bg_error_share_final=dec_f['bg_error_share'],
            bg_false_mass_final=dec_f['bg_false_mass'],
            fg_tv_recall_final=dec_f['fg_tv_recall'],
            e_low_final=dec_f['e_belief_low'],
            e_mid_final=dec_f['e_belief_mid'],
            e_high_final=dec_f['e_belief_high'],
            h2_fg_r12=dec_12.get('h2_fg', float('nan')),
            h2_bg_r12=dec_12.get('h2_bg', float('nan')),
            bg_false_mass_r12=dec_12.get('bg_false_mass', float('nan')),
            h_fill_60=g60['h_fill'],
            d95_60=g60['d95'],
            d_mean_60=g60['d_mean'],
            h_fill_fg_60=g60['h_fill_fg'],
            d_truth_60=g60['d_truth'],
            obs_fg_frac_60=g60['obs_fg_frac'],
            ak_ell_fg_final=ak_final['ak_ell_fg'] if ak_final else float('nan'),
            ak_ell_bg_final=ak_final['ak_ell_bg'] if ak_final else float('nan'),
            ak_ell_ratio_final=ak_final['ak_ell_ratio'] if ak_final else float('nan'),
        ))

    return dict(decomp=decomp_rows, geom=geom_rows, ak=ak_rows, missions=mission_table)


def aggregate_table(rows: list[dict], group_cols: tuple[str, ...], metrics: tuple[str, ...],
                    duplicates: dict, n_boot: int) -> list[dict]:
    """Aggregate mission-level rows to (group_cols) unit medians + 95% cluster-bootstrap CIs."""
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        grouped[tuple(r[c] for c in group_cols)].append(r)
    out = []
    for idx, gkey in enumerate(sorted(grouped)):
        sub = grouped[gkey]
        rec = {c: v for c, v in zip(group_cols, gkey)}
        for m_idx, m in enumerate(metrics):
            vmap = {(r['shape'], int(r['seed'])): r[m] for r in sub}
            s = _boot_unit_summary(vmap, duplicates, n_boot, seed=500 + idx * 31 + m_idx)
            if m_idx == 0:
                rec['n_missions'] = s['n_missions']
                rec['n_units'] = s['n_units']
            rec[f'{m}_med'] = s['median']
            rec[f'{m}_ci_lo'] = s['ci_lo']
            rec[f'{m}_ci_hi'] = s['ci_hi']
        out.append(rec)
    return out


def compute_contrasts(panel: str, mission_table: list[dict], duplicates: dict, n_boot: int) -> list[dict]:
    """Compute paired mechanism contrasts for the key planner pairs."""
    metrics = (
        'captured_mass_60', 'kl_truth_60', 'H_60',
        'h2_fg_final', 'h2_bg_final', 'bg_error_share_final', 'bg_false_mass_final',
        'e_low_final', 'e_mid_final', 'e_high_final',
        'h_fill_60', 'd95_60', 'd_truth_60', 'obs_fg_frac_60',
        'ak_ell_fg_final', 'ak_ell_bg_final', 'ak_ell_ratio_final',
    )
    by_km: dict[tuple[str, str], dict[str, dict]] = defaultdict(lambda: defaultdict(dict))
    for r in mission_table:
        key = (r['shape'], int(r['seed']))
        for m in metrics:
            by_km[(r['kernel'], r['method'])][m][key] = r[m]

    rows = []
    for k_idx, k in enumerate(('rbf', 'ak')):
        for p_idx, (ma, mb) in enumerate(CONTRAST_PAIRS):
            if (k, ma) not in by_km or (k, mb) not in by_km:
                continue
            for m_idx, m in enumerate(metrics):
                if m.startswith('ak_') and k != 'ak':
                    continue
                c = _paired_contrast(by_km[(k, ma)][m], by_km[(k, mb)][m],
                                     duplicates, n_boot, seed=900 + k_idx * 300 + p_idx * 29 + m_idx)
                rows.append(dict(panel=panel, kernel=k, method_a=ma, method_b=mb, metric=m, **c))
    return rows


def compute_within_shape_correlations(panel: str, mission_table: list[dict],
                                      duplicates: dict, n_boot: int) -> list[dict]:
    """Within-shape Spearman correlation across methods linking mechanism features to outcomes."""
    predictors = (
        'h_fill_60', 'd95_60', 'd_mean_60', 'h_fill_fg_60', 'd_truth_60', 'obs_fg_frac_60',
        'h2_fg_final', 'h2_bg_final', 'bg_false_mass_final',
        'e_low_final', 'e_high_final', 'ak_ell_ratio_final',
    )
    outcomes = ('H_60', 'rmdt90', 'E_truth_60')

    # First aggregate per (kernel, method, unit) via seed mean + duplicate merge
    unit_vals: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
    raw_by_km: dict[tuple[str, str], dict[str, dict]] = defaultdict(lambda: defaultdict(dict))
    for r in mission_table:
        km = (r['kernel'], r['method'])
        key = (r['shape'], int(r['seed']))
        for col in predictors + outcomes:
            raw_by_km[km][col][key] = r[col]

    for (k, meth), col_map in raw_by_km.items():
        for col, vmap in col_map.items():
            clean = {kk: float(vv) for kk, vv in vmap.items() if vv is not None and np.isfinite(vv)}
            if not clean:
                continue
            units, arr, _ = base.two_step_unit_means(clean, duplicates)
            for u, val in zip(units, arr):
                unit_vals[(k, u, col)][meth] = float(val)

    rows = []
    for k_idx, k in enumerate(('rbf', 'ak')):
        all_units = sorted({u for (kk, u, _) in unit_vals if kk == k})
        for o_idx, out_col in enumerate(outcomes):
            for p_idx, pred_col in enumerate(predictors):
                if pred_col.startswith('ak_') and k != 'ak':
                    continue
                rhos, used_units, n_methods_list = [], [], []
                for u in all_units:
                    pmap = unit_vals.get((k, u, pred_col), {})
                    omap = unit_vals.get((k, u, out_col), {})
                    shared_m = sorted(set(pmap) & set(omap))
                    if len(shared_m) < 4:
                        continue
                    xs = np.array([pmap[m] for m in shared_m], dtype=np.float64)
                    ys = np.array([omap[m] for m in shared_m], dtype=np.float64)
                    if np.std(xs) < 1e-12 or np.std(ys) < 1e-12:
                        continue
                    rho = float(spearmanr(xs, ys).statistic)
                    if np.isfinite(rho):
                        rhos.append(rho)
                        used_units.append(u)
                        n_methods_list.append(len(shared_m))
                if not rhos:
                    continue
                arr = np.asarray(rhos, dtype=np.float64)
                lo, hi = _fast_median_ci(arr, n_boot=n_boot, seed=2000 + k_idx * 500 + o_idx * 50 + p_idx)
                w = stats.wilcoxon_units(arr)
                rows.append(dict(
                    panel=panel, kernel=k, outcome=out_col, predictor=pred_col,
                    n_units=len(used_units),
                    n_methods_med=int(np.median(n_methods_list)),
                    rho_med=float(np.median(arr)),
                    rho_ci_lo=lo,
                    rho_ci_hi=hi,
                    p_wilcoxon=float(w['p']),
                ))
    return rows


def make_figure(fg_bg_rows: list[dict], geom_rows: list[dict], ak_rows: list[dict],
                corr_rows: list[dict], out_path: pathlib.Path) -> None:
    """Create a 2x2 publication-quality figure in CLAUDE.md white-background aesthetics."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8), facecolor='white')
    for ax in axes.ravel():
        ax.set_facecolor('white')
        ax.grid(True, alpha=0.22, color='#888888', linestyle='-', linewidth=0.7)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        for sp in ('bottom', 'left'):
            ax.spines[sp].set_color('#cccccc')
        ax.tick_params(colors='#333333', labelsize=9)

    methods_order = ['igreedy', 'dit630@0', 'old500@0', 'lin+A100', 'dit630+A25', 'lawn']
    labels = ['igreedy', 'dit630@0', 'old500@0', 'lin+A100', 'dit630+A25', 'lawn']

    # Panel A: Stacked H^2 = H^2_fg + H^2_bg at final (D~60) on CONF25 (AK vs RBF)
    ax = axes[0, 0]
    lookup_fg = {(r['panel'], r['kernel'], r['method'], r['checkpoint']): r for r in fg_bg_rows}
    x = np.arange(len(methods_order))
    w = 0.36
    for k_i, (k, off, fg_col, bg_col, k_lbl) in enumerate([
        ('ak', -w / 2, '#1565C0', '#90CAF9', 'AK'),
        ('rbf', w / 2, '#00897B', '#B2DFDB', 'RBF'),
    ]):
        fg_vals = [lookup_fg[('CONF25', k, m, 'final')]['h2_fg_med'] for m in methods_order]
        bg_vals = [lookup_fg[('CONF25', k, m, 'final')]['h2_bg_med'] for m in methods_order]
        ax.bar(x + off, fg_vals, width=w, color=fg_col, edgecolor='#333333', linewidth=0.5,
               label=f'{k_lbl} foreground $H^2_{{fg}}$')
        ax.bar(x + off, bg_vals, width=w, bottom=fg_vals, color=bg_col, edgecolor='#333333',
               linewidth=0.5, hatch='//' if k == 'rbf' else '', label=f'{k_lbl} background $H^2_{{bg}}$')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha='right')
    ax.set_ylabel('Squared Hellinger error $H^2$ (median, CONF25)', color='#1A1A2E', fontsize=9.5)
    ax.set_title('A. Exact foreground vs. background $H^2$ decomposition (CONF25, final)',
                 color='#1A1A2E', fontsize=10.5, fontweight='bold', pad=8)
    ax.legend(frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=7.8, ncol=2, loc='upper left')

    # Panel B: Observation geometry trade-off at D=60 (CONF25): covering radius h_fill vs truth distance d_truth
    ax = axes[0, 1]
    lookup_g = {(r['panel'], r['kernel'], r['method'], int(r['D'])): r for r in geom_rows}
    colors = {
        'igreedy': '#1565C0', 'dit630@0': '#00C853', 'old500@0': '#2E7D32',
        'lin+A100': '#FB8C00', 'dit630+A25': '#C62828', 'lawn': '#6A1B9A',
    }
    offsets_ak = {
        'igreedy': (-4, -14),
        'dit630@0': (7, -11),
        'old500@0': (7, 5),
        'lin+A100': (-10, 8),
        'dit630+A25': (6, -12),
        'lawn': (7, 4),
    }
    for k, marker, ms in (('ak', 'o', 8), ('rbf', 's', 7)):
        for m in methods_order:
            r = lookup_g[('CONF25', k, m, 60)]
            ax.scatter(r['h_fill_med'], r['d_truth_med'], color=colors[m], marker=marker,
                       s=ms * 10, edgecolor='#1A1A2E', linewidth=0.7, zorder=4)
            if k == 'ak':
                ox, oy = offsets_ak[m]
                ax.annotate(m, (r['h_fill_med'], r['d_truth_med']),
                            xytext=(ox, oy), textcoords='offset points',
                            fontsize=8.2, color='#1A1A2E', fontweight='bold')
    ax.set_xlim(0.058, 0.178)
    ax.set_ylim(0.0144, 0.0201)
    # Annotate igreedy (RBF) cleanly since it sits at the upper-left corner
    r_ig_rbf = lookup_g[('CONF25', 'rbf', 'igreedy', 60)]
    ax.annotate('igreedy (RBF)', (r_ig_rbf['h_fill_med'], r_ig_rbf['d_truth_med']),
                xytext=(7, -4), textcoords='offset points', fontsize=8.0, color='#444444')
    # Legend proxies for kernels
    ax.scatter([], [], color='#555555', marker='o', s=60, label='Attentive Kernel (AK)')
    ax.scatter([], [], color='#555555', marker='s', s=50, label='Stationary RBF')
    ax.set_xlabel('Global covering radius / fill distance $h_{fill}$ at $D=60$ (lower = fewer blind spots)',
                  color='#1A1A2E', fontsize=9)
    ax.set_ylabel('Truth-weighted nearest-obs distance $d_{truth}$ at $D=60$',
                  color='#1A1A2E', fontsize=9)
    ax.set_title('B. Workspace fill distance vs. target-support tightness (CONF25, $D=60$)',
                 color='#1A1A2E', fontsize=10.5, fontweight='bold', pad=8)
    ax.legend(frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8.5, loc='upper right')

    # Panel C: AK local effective lengthscale adaptation ratio ell_bg / ell_fg across rounds (CONF25)
    ax = axes[1, 0]
    lookup_ak = {(r['panel'], r['method'], r['round_label']): r for r in ak_rows}
    r_tags = ['r1', 'r3', 'r6', 'r12', 'final']
    r_pos = np.arange(len(r_tags))
    for m in methods_order:
        ys = [lookup_ak[('CONF25', m, rt)]['ak_ell_ratio_med'] for rt in r_tags]
        lo = [lookup_ak[('CONF25', m, rt)]['ak_ell_ratio_ci_lo'] for rt in r_tags]
        hi = [lookup_ak[('CONF25', m, rt)]['ak_ell_ratio_ci_hi'] for rt in r_tags]
        lw = 2.2 if m in ('igreedy', 'dit630@0') else 1.5
        ax.plot(r_pos, ys, marker='o', lw=lw, color=colors[m], label=m)
        if m in ('igreedy', 'dit630@0', 'lawn'):
            ax.fill_between(r_pos, lo, hi, color=colors[m], alpha=0.12)
    ax.axhline(1.0, color='#777777', linestyle='--', linewidth=0.9)
    ax.set_xticks(r_pos)
    ax.set_xticklabels(['Round 1', 'Round 3', 'Round 6', 'Round 12', 'Final'])
    ax.set_ylabel('AK lengthscale ratio $\\bar{\\ell}_{bg} / \\bar{\\ell}_{fg}$ (>1 = sharper on target)',
                  color='#1A1A2E', fontsize=9)
    ax.set_title('C. Learned AK spatial lengthscale contrast across rounds (CONF25)',
                 color='#1A1A2E', fontsize=10.5, fontweight='bold', pad=8)
    ax.legend(frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8, ncol=2, loc='upper left')

    # Panel D: Within-shape Spearman correlation of mechanism features with H(60) vs E_truth(60) (VAL 14 methods)
    ax = axes[1, 1]
    lookup_c = {(r['panel'], r['kernel'], r['outcome'], r['predictor']): r for r in corr_rows}
    preds = ['h_fill_60', 'd95_60', 'bg_false_mass_final', 'h2_bg_final', 'h2_fg_final',
             'd_truth_60', 'obs_fg_frac_60', 'ak_ell_ratio_final']
    p_lbls = ['Global fill $h_{fill}$', 'Grid $d_{95}$', 'BG false mass', 'BG $H^2_{bg}$',
              'FG $H^2_{fg}$', 'Truth dist $d_{truth}$', 'Obs on FG frac', 'AK $\\ell_{bg}/\\ell_{fg}$']
    y_pos = np.arange(len(preds))
    bh = 0.27
    for idx_b, (k, out_c, off, col, lbl) in enumerate([
        ('ak', 'H_60', -bh, '#1565C0', 'AK: corr with $H(60)$'),
        ('rbf', 'H_60', 0.0, '#00C853', 'RBF: corr with $H(60)$'),
        ('ak', 'E_truth_60', bh, '#E65100', 'AK: corr with $E_{truth}(60)$'),
    ]):
        vals, err_lo, err_hi = [], [], []
        for pr in preds:
            rec = lookup_c.get(('VAL', k, out_c, pr))
            if rec is None:
                vals.append(np.nan); err_lo.append(0.0); err_hi.append(0.0)
            else:
                v = rec['rho_med']
                vals.append(v)
                err_lo.append(max(0.0, v - rec['rho_ci_lo']))
                err_hi.append(max(0.0, rec['rho_ci_hi'] - v))
        vals_arr = np.asarray(vals, dtype=np.float64)
        mask = np.isfinite(vals_arr)
        ax.barh(y_pos[mask] + off, vals_arr[mask], height=bh, color=col, alpha=0.88, label=lbl,
                xerr=[np.asarray(err_lo)[mask], np.asarray(err_hi)[mask]],
                error_kw=dict(ecolor='#333333', lw=0.8, capsize=2))
    ax.axvline(0.0, color='#333333', linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(p_lbls)
    ax.invert_yaxis()
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel('Within-shape Spearman $\\rho$ across 14 VAL methods (median & 95% CI)',
                  color='#1A1A2E', fontsize=9)
    ax.set_title('D. Why $H(60)$ and $E_{truth}(60)$ decouple (VAL, 24 densities)',
                 color='#1A1A2E', fontsize=10.5, fontweight='bold', pad=8)
    ax.legend(frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=7.8, loc='lower left')

    fig.suptitle('RQ1 Spatial, Spectral & Attentive-Kernel Mechanism of Active-Sensing Reconstruction',
                 fontsize=13, fontweight='bold', color='#1A1A2E', y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor='white')
    plt.close(fig)


def run_all(out_dir: pathlib.Path, n_boot: int = 4000, panels: tuple[str, ...] = ('VAL', 'CONF25')) -> dict:
    """Run full read-only spatial/spectral/AK mechanism analysis and write CSVs, JSON, and figure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = make_spectral_basis(GRID_RES, K_DEFAULT)

    panel_cfg = {
        'VAL': ('e1_1_main_val', base.DEFAULT_DUPLICATES),
        'CONF25': ('e1_6_conf', {}),
    }

    sec_rows, fg_bg_all, geom_all, ak_all, contrast_all, corr_all, support_all = [], [], [], [], [], [], []
    diag = dict(fg_rel_thresh=FG_REL_THRESH, alpha=bm.ALPHA, K=K_DEFAULT, panels={})

    for panel in panels:
        run_id, dups = panel_cfg[panel]
        truths = load_panel_truths(panel)
        for sname, ti in sorted(truths.items()):
            support_all.append(dict(
                panel=panel, shape=sname, family=ti['family'],
                fg_area_frac=ti['fg_area_frac'], fg_mass_frac=ti['fg_mass_frac'],
            ))

        print(f'[spatial] {panel}: reading secondary horizons...', flush=True)
        sec_rows.extend(analyze_secondary_horizons(panel, run_id, dups, n_boot))
        print(f'[spatial] {panel}: processing missions...', flush=True)
        res = process_missions(panel, run_id, truths, spec)
        print(f'[spatial] {panel}: aggregating {len(res["missions"])} missions...', flush=True)

        # Verify exact additivity identities across every analyzed belief snapshot
        max_h2_err = max(abs((r['h2_fg'] + r['h2_bg']) - r['h2_total']) for r in res['decomp'])
        max_spec_err = max(
            abs((r['e_belief_low'] + r['e_belief_mid'] + r['e_belief_high']) - r['e_belief_total'])
            for r in res['decomp']
        )
        diag['panels'][panel] = dict(
            run_id=run_id,
            n_missions=len(res['missions']),
            n_decomp_rows=len(res['decomp']),
            n_ak_rows=len(res['ak']),
            max_h2_additivity_err=float(max_h2_err),
            max_spectral_additivity_err=float(max_spec_err),
            fg_mass_frac_min=float(min(ti['fg_mass_frac'] for ti in truths.values())),
            fg_area_frac_med=float(np.median([ti['fg_area_frac'] for ti in truths.values()])),
        )

        fg_bg_all.extend(aggregate_table(
            res['decomp'],
            ('panel', 'kernel', 'method', 'checkpoint'),
            ('hellinger', 'h2_total', 'h2_fg', 'h2_bg', 'bg_error_share', 'bg_false_mass',
             'fg_tv_recall', 'captured_mass_top30', 'e_belief_total', 'e_belief_low',
             'e_belief_mid', 'e_belief_high', 'low_error_share', 'high_error_share'),
            dups, n_boot,
        ))
        geom_all.extend(aggregate_table(
            res['geom'],
            ('panel', 'kernel', 'method', 'D'),
            ('n_obs', 'h_fill', 'd95', 'd_mean', 'h_fill_fg', 'd_truth', 'obs_fg_frac'),
            dups, n_boot,
        ))
        ak_all.extend(aggregate_table(
            res['ak'],
            ('panel', 'method', 'round_label'),
            ('ak_ell_mean', 'ak_ell_std', 'ak_ell_fg', 'ak_ell_bg', 'ak_ell_ratio'),
            dups, n_boot,
        ))
        contrast_all.extend(compute_contrasts(panel, res['missions'], dups, n_boot))
        corr_all.extend(compute_within_shape_correlations(panel, res['missions'], dups, n_boot))

    base.write_csv(out_dir / 'secondary_horizons.csv', sec_rows)
    base.write_csv(out_dir / 'fg_bg_spectral_by_method.csv', fg_bg_all)
    base.write_csv(out_dir / 'obs_geometry_by_method.csv', geom_all)
    base.write_csv(out_dir / 'ak_lengthscale_adaptation.csv', ak_all)
    base.write_csv(out_dir / 'paired_mechanism_contrasts.csv', contrast_all)
    base.write_csv(out_dir / 'within_shape_correlations.csv', corr_all)
    base.write_csv(out_dir / 'shape_support_summary.csv', support_all)
    (out_dir / 'diagnostics.json').write_text(json.dumps(diag, indent=2), encoding='utf-8')

    if 'VAL' in panels and 'CONF25' in panels:
        make_figure(fg_bg_all, geom_all, ak_all, corr_all, out_dir / 'fig_e1_spatial_mechanism.png')

    return diag


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='Spatial, spectral, geometry, and AK lengthscale analysis for RQ1.')
    p.add_argument('--out', default=str(DEFAULT_OUT), help='Output directory for CSVs, JSON, and figure.')
    p.add_argument('--n_boot', type=int, default=4000, help='Number of cluster bootstrap resamples.')
    p.add_argument('--panels', default='VAL,CONF25', help='Comma-separated panels to analyze (VAL,CONF25).')
    a = p.parse_args(argv)
    panels = tuple(x.strip() for x in a.panels.split(',') if x.strip())
    diag = run_all(pathlib.Path(a.out), n_boot=a.n_boot, panels=panels)
    print(json.dumps(diag, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
