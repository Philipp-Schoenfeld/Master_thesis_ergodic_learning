"""E1.2 read-only archive belief replay and qualitative comparison with blind E1.1/E1.6.

Implements plan 02 (section 1, E1.2) strictly read-only on archived exploration-comparison
SQLite databases via ``ro_db.ro_connect``. Decodes every stored 64x64 float16 ``mu``/``sd``
belief grid across the canonical 2D, budget-screen, 126-shape OOD stress, 2D-obstacle and
3D-flat active-sensing archives (~127,550 rounds across 25,510 runs), computes all P7 belief
metrics (matching ``belief_metrics.belief_row``), cross-checks ``belief_rmse`` against the
stored DB column, evaluates both per-round curves (rounds 0..5) and common cumulative-distance
horizons via the last completed round <= D (plan §1 / §3a.3), and compares qualitatively
against the clean blind E1.1 (VAL) and E1.6 (CONF25) runs while quantifying protocol
differences (sensor ring / ``thin(64)`` observation density, truth-conditioned start,
short 5-round horizon, kappa schedule, solver refinement).

Usage (CPU-only, read-only on all archives):
    CUDA_VISIBLE_DEVICES=-1 PYTORCH_NVML_BASED_CUDA_CHECK=1 \\
        .venv/Scripts/python.exe thesis_architecture/research_2026_12/replay_archive_beliefs.py \\
        --out Kontext/2026-12-19_autonome_forschung/e1_2_archive_replay
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

_HERE = pathlib.Path(__file__).resolve().parent
_ARCH = _HERE.parent
_REPO = _ARCH.parent
if str(_ARCH) not in sys.path:
    sys.path.insert(0, str(_ARCH))

from research_2026_12 import belief_metrics as bm  # noqa: E402
from research_2026_12.replay_belief_metrics import resample_bilinear  # noqa: E402
from research_2026_12.ro_db import ro_connect  # noqa: E402

_TRANSFER_PLOTS = (
    _REPO
    / 'transfer'
    / '15_12_26'
    / 'unpacked'
    / '2026-12-15_intermediate_dbs'
    / 'evaluation_full_matrix'
    / 'plots'
)
_LOCAL_PLOTS = _ARCH / 'evaluation_full_matrix' / 'plots'
DEFAULT_OUT = _REPO / 'Kontext' / '2026-12-19_autonome_forschung' / 'e1_2_archive_replay'
DEFAULT_E1_1 = _REPO / 'Kontext' / '2026-12-19_autonome_forschung' / 'runs' / 'e1_1_main_val'
DEFAULT_E1_6 = _REPO / 'Kontext' / '2026-12-19_autonome_forschung' / 'runs' / 'e1_6_conf'

ARCHIVE_SPECS: dict[str, dict] = {
    'val2d_L61': dict(
        path=_LOCAL_PLOTS / 'exploration_comparison' / 'exploration_comparison.db',
        label='VAL 2D (L=6.1)',
        shape_kind='val',
        budget_L=6.1,
        protocol_note='5 rounds, L=6.1, thin(64)/round, ring sensor, TCS var0, 500 iters',
    ),
    'val2d_budget5': dict(
        path=_LOCAL_PLOTS / 'exploration_comparison_budget5' / 'exploration_comparison_budget5.db',
        label='VAL 2D (budget 5.0)',
        shape_kind='val',
        budget_L=5.0,
        protocol_note='5 rounds, seg_budget=5.0, RBF only, thin(64)/round, ring sensor, 500 iters',
    ),
    'screen_s13_L40': dict(
        path=_TRANSFER_PLOTS / 'exploration_comparison_screen_s13_as_L40' / 'exploration_comparison_screen_s13_as_L40.db',
        label='VAL 2D s13 (L=4.0, 500 it)',
        shape_kind='val',
        budget_L=4.0,
        protocol_note='5 rounds, seg_budget=4.0, RBF only, thin(64)/round, 500 iters',
    ),
    'screen_s14_L50': dict(
        path=_TRANSFER_PLOTS / 'exploration_comparison_screen_s14_as_L50' / 'exploration_comparison_screen_s14_as_L50.db',
        label='VAL 2D s14 (L=5.0, 500 it)',
        shape_kind='val',
        budget_L=5.0,
        protocol_note='5 rounds, seg_budget=5.0, RBF only, thin(64)/round, 500 iters',
    ),
    'screen_s15_L40_it25': dict(
        path=_TRANSFER_PLOTS / 'exploration_comparison_screen_s15_as_L40_it25' / 'exploration_comparison_screen_s15_as_L40_it25.db',
        label='VAL 2D s15 (L=4.0, 25 it)',
        shape_kind='val',
        budget_L=4.0,
        protocol_note='5 rounds, seg_budget=4.0, RBF only, thin(64)/round, 25 iters',
    ),
    'stress_active': dict(
        path=_TRANSFER_PLOTS / 'exploration_comparison_stress_active' / 'exploration_comparison_stress_active.db',
        label='Stress-126 OOD (L=6.1)',
        shape_kind='stress',
        budget_L=6.1,
        protocol_note='126 OOD shapes (7 families), 5 rounds, L=6.1, thin(64)/round, RBF+AK, 15 methods',
    ),
    'obstacles_dice6': dict(
        path=_TRANSFER_PLOTS / 'exploration_comparison_obstacles_dice6_r0.08' / 'exploration_comparison_obstacles_dice6_r0.08.db',
        label='VAL 2D dice6 obstacles',
        shape_kind='val',
        budget_L=6.1,
        protocol_note='5 rounds, dice6 r=0.08, obstacle guidance=20, RBF+AK, 13 methods',
    ),
    'flat3d': dict(
        path=_TRANSFER_PLOTS / 'exploration_comparison_3d_flat' / 'exploration_comparison.db',
        label='VAL 3D flat plane',
        shape_kind='val',
        budget_L=5.2,
        protocol_note='5 rounds, 3D flat plane (scale 0.72), RBF+AK, 12 methods',
    ),
    'flat3d_dice6': dict(
        path=_TRANSFER_PLOTS / 'exploration_comparison_3d_flat_obstacles_dice6_r0.08' / 'exploration_comparison.db',
        label='VAL 3D flat + dice6',
        shape_kind='val',
        budget_L=5.2,
        protocol_note='5 rounds, 3D flat plane + dice6 r=0.08, RBF+AK, 12 methods',
    ),
}

HORIZONS = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0)


def stress_family(shape: str) -> str:
    if shape.startswith('stress_'):
        parts = shape.split('_')
        if len(parts) >= 2:
            return parts[1]
    return shape


def unit_key(shape: str, merge_a_greek: bool) -> str:
    if merge_a_greek and shape in ('A', 'greek_upper_0'):
        return 'A__greek_upper_0'
    return shape


def normalize_density_batch(mu: np.ndarray, alpha: float = bm.ALPHA) -> np.ndarray:
    """Vectorized equivalent of ``belief_metrics.normalize_density`` over axis -1."""
    m = np.clip(np.asarray(mu, dtype=np.float64), 0.0, None)
    if not np.all(np.isfinite(m)):
        raise ValueError('non-finite values in density batch')
    n_cells = m.shape[-1]
    u = 1.0 / n_cells
    mass = m.sum(axis=-1, keepdims=True)
    q = np.where(mass > 0.0, np.divide(m, np.where(mass > 0.0, mass, 1.0)), u)
    return (1.0 - alpha) * q + alpha * u


def belief_metrics_batch(
    mu: np.ndarray,
    sd: np.ndarray,
    truth_flat: np.ndarray,
    pt_flat: np.ndarray,
    sqrt_pt: np.ndarray,
    log_pt: np.ndarray,
    truth_pos_norm: np.ndarray,
    p_prev: np.ndarray | None = None,
    alpha: float = bm.ALPHA,
    top_frac: float = bm.TOP_FRAC,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute P7 belief metrics for a batch (B, N) matching ``belief_metrics.belief_row``.

    Returns (metrics_dict_of_1d_arrays, normalized_p_batch).
    """
    mu64 = np.asarray(mu, dtype=np.float64)
    sd64 = np.asarray(sd, dtype=np.float64)
    p = normalize_density_batch(mu64, alpha=alpha)
    sqrt_p = np.sqrt(p)
    hellinger = np.sqrt(np.clip(0.5 * np.sum((sqrt_pt - sqrt_p) ** 2, axis=-1), 0.0, None))
    log_p = np.log(p)
    kl_truth_belief = np.sum(pt_flat * (log_pt - log_p), axis=-1)
    belief_rmse = np.sqrt(np.mean((mu64 - truth_flat) ** 2, axis=-1))

    k = int(round(top_frac * mu64.shape[-1]))
    order = np.argsort(-mu64, axis=-1, kind='stable')[:, :k]
    captured_mass = np.sum(np.take_along_axis(truth_pos_norm, order, axis=-1), axis=-1)

    uncertainty_proxy = np.sum(sd64 * sd64, axis=-1)
    abs_tot = np.sum(np.abs(mu64), axis=-1)
    neg_sum = np.sum(np.clip(-mu64, 0.0, None), axis=-1)
    neg_mass_frac = np.where(abs_tot > 0.0, np.divide(neg_sum, np.where(abs_tot > 0.0, abs_tot, 1.0)), 0.0)

    if p_prev is None:
        bchange = np.full(mu64.shape[0], np.nan, dtype=np.float64)
    else:
        bchange = np.sum(p * (log_p - np.log(p_prev)), axis=-1)

    out = dict(
        hellinger=hellinger,
        kl_truth_belief=kl_truth_belief,
        belief_rmse=belief_rmse,
        captured_mass=captured_mass,
        uncertainty_proxy=uncertainty_proxy,
        neg_mass_frac=neg_mass_frac,
        belief_change=bchange,
    )
    return out, p


def cluster_median_ci(
    values_by_cluster: dict[str, list[float]],
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float, int]:
    """Median across unit means with cluster-level percentile bootstrap 95% CI.

    First averages finite values within each unit, then resamples clusters with replacement.
    """
    clusters = []
    for k in sorted(values_by_cluster):
        arr = [v for v in values_by_cluster[k] if math.isfinite(v)]
        if arr:
            clusters.append(np.asarray(arr, dtype=np.float64))
    n_cl = len(clusters)
    if n_cl == 0:
        return float('nan'), float('nan'), float('nan'), 0
    all_vals = np.concatenate(clusters)
    est = float(np.median(all_vals))
    if n_cl == 1:
        return est, est, est, 1
    rng = np.random.default_rng(seed)
    # Fast vectorized path when every cluster has size 1 (the common shape-level case)
    if all(c.size == 1 for c in clusters):
        u = np.array([c[0] for c in clusters], dtype=np.float64)
        idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
        boots = np.median(u[idx], axis=1)
    else:
        boots = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            pick = rng.integers(0, n_cl, size=n_cl)
            boots[b] = float(np.median(np.concatenate([clusters[i] for i in pick])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, float(lo), float(hi), n_cl


def _prepare_truth_cache(con, grid_size: int) -> tuple[dict[str, dict], bool]:
    rows = con.execute('SELECT shape, res, truth FROM truths').fetchall()
    raw_blobs = {s: blob for s, _, blob in rows}
    merge_a_greek = (
        'A' in raw_blobs and 'greek_upper_0' in raw_blobs and raw_blobs['A'] == raw_blobs['greek_upper_0']
    )
    cache: dict[str, dict] = {}
    for shape, res, blob in rows:
        t_raw = np.frombuffer(blob, dtype=np.float32).astype(np.float64).reshape(int(res), int(res))
        t_grid = resample_bilinear(t_raw, grid_size) if int(res) != grid_size else t_raw
        t_flat = t_grid.ravel()
        pt = bm.normalize_density(t_flat)
        t_pos = np.clip(t_flat, 0.0, None)
        t_pos_sum = float(t_pos.sum())
        t_pos_norm = (t_pos / t_pos_sum) if t_pos_sum > 0 else np.full_like(t_pos, np.nan)
        cache[shape] = dict(
            truth_flat=t_flat,
            pt=pt,
            sqrt_pt=np.sqrt(pt),
            log_pt=np.log(pt),
            truth_pos_norm=t_pos_norm,
        )
    return cache, merge_a_greek


def replay_single_db(
    db_name: str,
    db_path: pathlib.Path,
    spec: dict,
    *,
    horizons: tuple[float, ...] = HORIZONS,
    prior_var: float = 1.0,
    n_boot: int = 2000,
    seed: int = 0,
    max_runs: int | None = None,
) -> dict:
    """Stream one archive DB read-only and compute round curves, horizon curves, and diagnostics."""
    t0 = time.perf_counter()
    with ro_connect(str(db_path)) as con:
        sample = con.execute('SELECT length(mu) FROM rounds WHERE mu IS NOT NULL LIMIT 1').fetchone()
        if sample is None:
            raise ValueError(f'{db_name}: no non-null mu blobs')
        n_cells = int(sample[0]) // 2
        grid_size = int(round(math.sqrt(n_cells)))
        if grid_size * grid_size != n_cells:
            raise ValueError(f'{db_name}: non-square mu blob ({n_cells} float16 values)')
        truth_cache, merge_a_greek = _prepare_truth_cache(con, grid_size)

        run_sql = 'SELECT id, shape, kernel, method, variant, seed FROM runs ORDER BY id'
        if max_runs is not None:
            run_sql += f' LIMIT {int(max_runs)}'
        runs_meta = {
            int(r[0]): (str(r[1]), str(r[2]), str(r[3]), int(r[4]), int(r[5]))
            for r in con.execute(run_sql).fetchall()
        }
        if not runs_meta:
            raise ValueError(f'{db_name}: no runs')

        # Stream rounds ordered by (run_id, round); batch decode per chunk of runs to stay low-RAM.
        min_rid = min(runs_meta)
        max_rid = max(runs_meta)
        cur = con.execute(
            'SELECT run_id, round, path_len, seg_len, n_obs, E_truth, belief_rmse, mu, sd '
            'FROM rounds WHERE run_id BETWEEN ? AND ? ORDER BY run_id, round',
            (min_rid, max_rid),
        )

        # Accumulators keyed by (kernel, method, unit_shape) -> list of run-level values
        # For rounds r=0..5: metrics per (kernel, method, r, unit_shape)
        rnd_acc: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        # For horizons D: metrics per (kernel, method, D, unit_shape)
        hor_acc: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        # For within-shape rank diagnostics: (kernel, horizon_tag, unit_shape, method) -> lists
        rank_acc: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        # Stress family accumulator (only if shape_kind == 'stress')
        fam_acc: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

        max_rmse_diff = 0.0
        rmse_diffs: list[float] = []
        n_rounds_total = 0
        n_missing = 0
        r1_lens: list[float] = []
        final_lens: list[float] = []
        obs_per_m_all: list[float] = []
        seen_runs: set[int] = set()
        seen_kernels: set[str] = set()
        seen_methods: set[str] = set()

        u_prior = np.full((1, n_cells), 1.0 / n_cells, dtype=np.float64)
        mu_zero = np.zeros((1, n_cells), dtype=np.float64)
        sd_prior = np.full((1, n_cells), math.sqrt(prior_var), dtype=np.float64)

        # Cache prior (round 0) metrics per shape
        prior_cache: dict[str, dict[str, float]] = {}
        for shp, tc in truth_cache.items():
            pm, _ = belief_metrics_batch(
                mu_zero, sd_prior,
                tc['truth_flat'][None, :], tc['pt'][None, :],
                tc['sqrt_pt'][None, :], tc['log_pt'][None, :],
                tc['truth_pos_norm'][None, :], p_prev=None,
            )
            prior_cache[shp] = {k: float(v[0]) for k, v in pm.items()}

        def _flush_run(rid: int, rlist: list[tuple]):
            nonlocal max_rmse_diff, n_rounds_total, n_missing
            if rid not in runs_meta or not rlist:
                return
            shp, kern, meth, _var, _sd = runs_meta[rid]
            tc = truth_cache[shp]
            uk = unit_key(shp, merge_a_greek)
            seen_runs.add(rid)
            seen_kernels.add(kern)
            seen_methods.add(meth)

            # Filter valid blobs
            valid = [x for x in rlist if x[7] is not None and x[8] is not None]
            n_missing += len(rlist) - len(valid)
            if not valid:
                return
            n_r = len(valid)
            n_rounds_total += n_r

            mu_mat = np.empty((n_r, n_cells), dtype=np.float64)
            sd_mat = np.empty((n_r, n_cells), dtype=np.float64)
            plen = np.empty(n_r, dtype=np.float64)
            slen = np.empty(n_r, dtype=np.float64)
            nobs = np.empty(n_r, dtype=np.float64)
            etruth = np.empty(n_r, dtype=np.float64)
            st_rmse = np.empty(n_r, dtype=np.float64)
            for idx, item in enumerate(valid):
                plen[idx] = float(item[2]) if item[2] is not None else float('nan')
                slen[idx] = float(item[3]) if item[3] is not None else float('nan')
                nobs[idx] = float(item[4]) if item[4] is not None else float('nan')
                etruth[idx] = float(item[5]) if item[5] is not None else float('nan')
                st_rmse[idx] = float(item[6]) if item[6] is not None else float('nan')
                mu_mat[idx] = np.frombuffer(item[7], dtype=np.float16).astype(np.float64)
                sd_mat[idx] = np.frombuffer(item[8], dtype=np.float16).astype(np.float64)

            p_norm = normalize_density_batch(mu_mat)
            p_prev = np.vstack([u_prior, p_norm[:-1]])
            tf = np.broadcast_to(tc['truth_flat'][None, :], (n_r, n_cells))
            pt = np.broadcast_to(tc['pt'][None, :], (n_r, n_cells))
            spt = np.broadcast_to(tc['sqrt_pt'][None, :], (n_r, n_cells))
            lpt = np.broadcast_to(tc['log_pt'][None, :], (n_r, n_cells))
            tpn = np.broadcast_to(tc['truth_pos_norm'][None, :], (n_r, n_cells))
            bm_out, _ = belief_metrics_batch(mu_mat, sd_mat, tf, pt, spt, lpt, tpn, p_prev=p_prev)

            # Audit belief_rmse vs stored
            diffs = np.abs(bm_out['belief_rmse'] - st_rmse)
            fin_d = diffs[np.isfinite(diffs)]
            if fin_d.size:
                dm = float(fin_d.max())
                if dm > max_rmse_diff:
                    max_rmse_diff = dm
                rmse_diffs.append(dm)

            r1_lens.append(float(slen[0]))
            final_lens.append(float(plen[-1]))
            if math.isfinite(plen[-1]) and plen[-1] > 0 and math.isfinite(nobs[-1]):
                obs_per_m_all.append(float(nobs[-1] / plen[-1]))

            # Record Round 0 (prior)
            pr = prior_cache[shp]
            k0 = (kern, meth, 0, uk)
            rnd_acc[k0]['hellinger'].append(pr['hellinger'])
            rnd_acc[k0]['kl_truth_belief'].append(pr['kl_truth_belief'])
            rnd_acc[k0]['belief_rmse'].append(pr['belief_rmse'])
            rnd_acc[k0]['captured_mass'].append(pr['captured_mass'])
            rnd_acc[k0]['uncertainty_proxy'].append(pr['uncertainty_proxy'])
            rnd_acc[k0]['neg_mass_frac'].append(0.0)
            rnd_acc[k0]['belief_change'].append(float('nan'))
            rnd_acc[k0]['cum_len'].append(0.0)
            rnd_acc[k0]['obs_per_m'].append(float('nan'))
            rnd_acc[k0]['E_truth'].append(float('nan'))

            cum_bc = np.cumsum(bm_out['belief_change'])
            for i in range(n_r):
                rnum = i + 1
                kr = (kern, meth, rnum, uk)
                rnd_acc[kr]['hellinger'].append(float(bm_out['hellinger'][i]))
                rnd_acc[kr]['kl_truth_belief'].append(float(bm_out['kl_truth_belief'][i]))
                rnd_acc[kr]['belief_rmse'].append(float(bm_out['belief_rmse'][i]))
                rnd_acc[kr]['captured_mass'].append(float(bm_out['captured_mass'][i]))
                rnd_acc[kr]['uncertainty_proxy'].append(float(bm_out['uncertainty_proxy'][i]))
                rnd_acc[kr]['neg_mass_frac'].append(float(bm_out['neg_mass_frac'][i]))
                rnd_acc[kr]['belief_change'].append(float(bm_out['belief_change'][i]))
                rnd_acc[kr]['cum_len'].append(float(plen[i]))
                opm = float(nobs[i] / plen[i]) if (plen[i] > 0 and math.isfinite(nobs[i])) else float('nan')
                rnd_acc[kr]['obs_per_m'].append(opm)
                rnd_acc[kr]['E_truth'].append(float(etruth[i]))

            # Round-final rank diagnostic record
            rk_end = (kern, 'round_final', uk, meth)
            rank_acc[rk_end]['hellinger'].append(float(bm_out['hellinger'][-1]))
            rank_acc[rk_end]['uncertainty_proxy'].append(float(bm_out['uncertainty_proxy'][-1]))
            rank_acc[rk_end]['cum_belief_change'].append(float(cum_bc[-1]))
            rank_acc[rk_end]['E_truth'].append(float(etruth[-1]))

            # Common cumulative-distance horizons via last completed round <= D
            # Prepend round 0 (cum_len = 0.0)
            cum_all = np.concatenate([[0.0], plen])
            for D in horizons:
                # Index in cum_all of last round with cum_len <= D + 1e-9
                j = int(np.searchsorted(cum_all, D + 1e-9, side='right')) - 1
                j = max(0, min(j, n_r))
                kh = (kern, meth, D, uk)
                if j == 0:
                    h_val = pr['hellinger']
                    kl_val = pr['kl_truth_belief']
                    up_val = pr['uncertainty_proxy']
                    cm_val = pr['captured_mass']
                    rm_val = pr['belief_rmse']
                    cbc_val = 0.0
                    et_val = float('nan')
                    rlen = 0.0
                    opm_h = float('nan')
                    at_pr = 1.0
                else:
                    idx = j - 1
                    h_val = float(bm_out['hellinger'][idx])
                    kl_val = float(bm_out['kl_truth_belief'][idx])
                    up_val = float(bm_out['uncertainty_proxy'][idx])
                    cm_val = float(bm_out['captured_mass'][idx])
                    rm_val = float(bm_out['belief_rmse'][idx])
                    cbc_val = float(cum_bc[idx])
                    et_val = float(etruth[idx])
                    rlen = float(plen[idx])
                    opm_h = float(nobs[idx] / plen[idx]) if (plen[idx] > 0 and math.isfinite(nobs[idx])) else float('nan')
                    at_pr = 0.0
                hor_acc[kh]['hellinger'].append(h_val)
                hor_acc[kh]['kl_truth_belief'].append(kl_val)
                hor_acc[kh]['uncertainty_proxy'].append(up_val)
                hor_acc[kh]['captured_mass'].append(cm_val)
                hor_acc[kh]['belief_rmse'].append(rm_val)
                hor_acc[kh]['cum_belief_change'].append(cbc_val)
                hor_acc[kh]['E_truth'].append(et_val)
                hor_acc[kh]['realized_len'].append(rlen)
                hor_acc[kh]['lag_D'].append(float(D - rlen))
                hor_acc[kh]['obs_per_m'].append(opm_h)
                hor_acc[kh]['at_prior'].append(at_pr)

                if abs(D - 20.0) < 1e-9:
                    rk_d20 = (kern, 'D20', uk, meth)
                    rank_acc[rk_d20]['hellinger'].append(h_val)
                    rank_acc[rk_d20]['uncertainty_proxy'].append(up_val)
                    rank_acc[rk_d20]['cum_belief_change'].append(cbc_val)
                    rank_acc[rk_d20]['E_truth'].append(et_val)

                    if spec['shape_kind'] == 'stress':
                        sf = stress_family(shp)
                        kf = (kern, sf, meth, 'D20', uk)
                        fam_acc[kf]['hellinger'].append(h_val)
                        fam_acc[kf]['E_truth'].append(et_val)
                        fam_acc[kf]['uncertainty_proxy'].append(up_val)
                        fam_acc[kf]['realized_len'].append(rlen)

            if spec['shape_kind'] == 'stress':
                sf = stress_family(shp)
                kf5 = (kern, sf, meth, 'round_final', uk)
                fam_acc[kf5]['hellinger'].append(float(bm_out['hellinger'][-1]))
                fam_acc[kf5]['E_truth'].append(float(etruth[-1]))
                fam_acc[kf5]['uncertainty_proxy'].append(float(bm_out['uncertainty_proxy'][-1]))
                fam_acc[kf5]['realized_len'].append(float(plen[-1]))

        cur_rid: int | None = None
        cur_rows: list[tuple] = []
        while True:
            chunk = cur.fetchmany(2000)
            if not chunk:
                break
            for row in chunk:
                rid = int(row[0])
                if cur_rid is None:
                    cur_rid = rid
                elif rid != cur_rid:
                    _flush_run(cur_rid, cur_rows)
                    cur_rid = rid
                    cur_rows = []
                cur_rows.append(row)
        if cur_rid is not None and cur_rows:
            _flush_run(cur_rid, cur_rows)

    # Aggregate into output tables
    def _unit_mean_by_cluster(
        acc_map: dict[tuple, dict[str, list[float]]],
        key_prefix: tuple,
        metric: str,
        units: list[str],
        cluster_by_stress_fam: bool = False,
    ) -> tuple[float, float, float, int]:
        by_cl: dict[str, list[float]] = defaultdict(list)
        for u in units:
            vals = acc_map[key_prefix + (u,)].get(metric, [])
            fin = [v for v in vals if math.isfinite(v)]
            if not fin:
                continue
            umean = float(np.mean(fin))
            cl = stress_family(u) if cluster_by_stress_fam else u
            by_cl[cl].append(umean)
        return cluster_median_ci(by_cl, n_boot=n_boot, seed=seed)

    is_stress = spec['shape_kind'] == 'stress'
    units_by_kmr: dict[tuple, list[str]] = defaultdict(list)
    for kern, meth, rnum, uk in rnd_acc:
        units_by_kmr[(kern, meth, rnum)].append(uk)

    round_rows: list[dict] = []
    for kern, meth, rnum in sorted(units_by_kmr):
        units = sorted(set(units_by_kmr[(kern, meth, rnum)]))
        row = dict(
            db=db_name, label=spec['label'], kernel=kern, method=meth, round=rnum,
            n_units=len(units), n_clusters=(7 if is_stress else len(units)),
            cluster_level=('stress_family' if is_stress else 'density'),
        )
        for m in ('hellinger', 'kl_truth_belief', 'belief_change', 'uncertainty_proxy',
                  'captured_mass', 'belief_rmse', 'neg_mass_frac', 'cum_len', 'obs_per_m', 'E_truth'):
            med, lo, hi, _ = _unit_mean_by_cluster(rnd_acc, (kern, meth, rnum), m, units, is_stress)
            row[f'{m}_med'] = med
            if m in ('hellinger', 'kl_truth_belief', 'belief_change', 'uncertainty_proxy', 'E_truth'):
                row[f'{m}_lo'] = lo
                row[f'{m}_hi'] = hi
        round_rows.append(row)

    units_by_kmh: dict[tuple, list[str]] = defaultdict(list)
    for kern, meth, D, uk in hor_acc:
        units_by_kmh[(kern, meth, D)].append(uk)

    horizon_rows: list[dict] = []
    for kern, meth, D in sorted(units_by_kmh):
        units = sorted(set(units_by_kmh[(kern, meth, D)]))
        row = dict(
            db=db_name, label=spec['label'], kernel=kern, method=meth, D=D,
            n_units=len(units), n_clusters=(7 if is_stress else len(units)),
            cluster_level=('stress_family' if is_stress else 'density'),
        )
        for m in ('hellinger', 'kl_truth_belief', 'uncertainty_proxy', 'captured_mass',
                  'belief_rmse', 'cum_belief_change', 'E_truth', 'realized_len', 'lag_D', 'obs_per_m'):
            med, lo, hi, _ = _unit_mean_by_cluster(hor_acc, (kern, meth, D), m, units, is_stress)
            row[f'{m}_med'] = med
            if m in ('hellinger', 'kl_truth_belief', 'uncertainty_proxy', 'E_truth'):
                row[f'{m}_lo'] = lo
                row[f'{m}_hi'] = hi
        # Fraction of runs still at prior (j == 0)
        at_pr_vals = [v for u in units for v in hor_acc[(kern, meth, D, u)]['at_prior']]
        row['frac_at_prior'] = float(np.mean(at_pr_vals)) if at_pr_vals else float('nan')
        horizon_rows.append(row)

    # Within-shape Spearman rank correlations across methods
    rank_rows: list[dict] = []
    by_kt: dict[tuple, dict[str, dict[str, dict[str, float]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for (kern, tag, uk, meth), mdict in rank_acc.items():
        by_kt[(kern, tag)][uk][meth] = {
            m: (float(np.mean([v for v in vs if math.isfinite(v)])) if any(math.isfinite(v) for v in vs) else float('nan'))
            for m, vs in mdict.items()
        }
    for (kern, tag), unit_map in sorted(by_kt.items()):
        # Pair definitions: (metric_name, x_key, y_key, sign_for_y)
        # Positive sign means "lower Hellinger (better reconstruction) aligns with better metric".
        # For uncertainty_proxy: lower variance <-> lower H => corr(uncertainty_proxy, H) > 0.
        # For cum_belief_change: larger belief_change <-> lower H => corr(cum_belief_change, -H) > 0.
        # For E_truth: lower E_truth <-> lower H => corr(E_truth, H) > 0.
        pairs = [
            ('uncertainty_proxy_vs_H', 'uncertainty_proxy', 'hellinger', +1.0),
            ('cum_belief_change_vs_negH', 'cum_belief_change', 'hellinger', -1.0),
            ('E_truth_vs_H', 'E_truth', 'hellinger', +1.0),
        ]
        n_meth_list = [len(md) for md in unit_map.values()]
        for pname, xk, yk, ysgn in pairs:
            rhos_by_cl: dict[str, list[float]] = defaultdict(list)
            for uk, md in sorted(unit_map.items()):
                xs, ys = [], []
                for mname in sorted(md):
                    xv, yv = md[mname].get(xk, float('nan')), md[mname].get(yk, float('nan'))
                    if math.isfinite(xv) and math.isfinite(yv):
                        xs.append(xv)
                        ys.append(ysgn * yv)
                if len(xs) >= 3 and np.std(xs) > 0 and np.std(ys) > 0:
                    r_val = float(spearmanr(xs, ys).statistic)
                    if math.isfinite(r_val):
                        cl = stress_family(uk) if is_stress else uk
                        rhos_by_cl[cl].append(r_val)
            med, lo, hi, n_cl = cluster_median_ci(rhos_by_cl, n_boot=n_boot, seed=seed)
            rank_rows.append(dict(
                db=db_name, label=spec['label'], kernel=kern, horizon=tag,
                pair=pname, n_methods_med=int(np.median(n_meth_list)) if n_meth_list else 0,
                n_units=sum(len(v) for v in rhos_by_cl.values()), n_clusters=n_cl,
                rho_med=med, rho_lo=lo, rho_hi=hi,
            ))

    # Stress-family stratified rows (if stress_active)
    fam_rows: list[dict] = []
    if is_stress:
        units_by_kf: dict[tuple, list[str]] = defaultdict(list)
        for kern, sf, meth, tag, uk in fam_acc:
            units_by_kf[(kern, sf, meth, tag)].append(uk)
        for kern, sf, meth, tag in sorted(units_by_kf):
            units = sorted(set(units_by_kf[(kern, sf, meth, tag)]))
            row = dict(db=db_name, kernel=kern, stress_family=sf, method=meth, horizon=tag, n_shapes=len(units))
            for m in ('hellinger', 'E_truth', 'uncertainty_proxy', 'realized_len'):
                med, lo, hi, _ = _unit_mean_by_cluster(fam_acc, (kern, sf, meth, tag), m, units, False)
                row[f'{m}_med'] = med
                if m in ('hellinger', 'E_truth'):
                    row[f'{m}_lo'] = lo
                    row[f'{m}_hi'] = hi
            fam_rows.append(row)

    elapsed = time.perf_counter() - t0
    audit = dict(
        db=db_name,
        label=spec['label'],
        path=str(db_path.relative_to(_REPO)).replace('\\', '/'),
        n_runs=len(seen_runs),
        n_rounds=n_rounds_total,
        n_missing_blobs=n_missing,
        n_shapes=len(truth_cache),
        n_unique_densities=(len(truth_cache) - 1 if merge_a_greek else len(truth_cache)),
        merged_a_greek=bool(merge_a_greek),
        kernels=','.join(sorted(seen_kernels)),
        n_methods=len(seen_methods),
        methods=','.join(sorted(seen_methods)),
        budget_L=spec['budget_L'],
        round1_len_med=float(np.nanmedian(r1_lens)) if r1_lens else float('nan'),
        final_len_med=float(np.nanmedian(final_lens)) if final_lens else float('nan'),
        obs_per_m_med=float(np.nanmedian(obs_per_m_all)) if obs_per_m_all else float('nan'),
        max_abs_rmse_diff=max_rmse_diff,
        p99_abs_rmse_diff=float(np.percentile(rmse_diffs, 99)) if rmse_diffs else float('nan'),
        seconds=round(elapsed, 2),
        protocol_note=spec['protocol_note'],
    )
    return dict(
        audit=audit,
        round_rows=round_rows,
        horizon_rows=horizon_rows,
        rank_rows=rank_rows,
        fam_rows=fam_rows,
    )


def summarize_blind_run(
    run_dir: pathlib.Path,
    run_label: str,
    *,
    merge_a_greek: bool,
    horizons: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 60.0),
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[list[dict], list[dict]]:
    """Aggregate clean blind E1.1 or E1.6 horizons.csv + e_truth.csv at matched horizons."""
    hor_p = run_dir / 'analysis' / 'horizons.csv'
    et_p = run_dir / 'analysis' / 'stats_truth' / 'e_truth.csv'
    if not hor_p.is_file():
        return [], []
    wanted_D = {int(round(d)) for d in horizons}

    # Load E_truth at D=10, 20, 30, 45, 60 if present
    et_map: dict[tuple, float] = {}
    if et_p.is_file():
        with et_p.open(encoding='utf-8') as fh:
            for r in csv.DictReader(fh):
                for D_int in (10, 20, 30, 45, 60):
                    col = f'Earc_{D_int}'
                    if col in r and r[col] != '':
                        et_map[(r['kernel'], r['method'], r['shape'], int(r['seed']), D_int)] = float(r[col])

    acc: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    rank_acc: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    # Track cumulative belief_change along integer horizons per (kernel, method, shape, seed)
    bc_cum: dict[tuple, float] = defaultdict(float)

    with hor_p.open(encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            d_val = float(r['D'])
            d_int = int(round(d_val))
            key_run = (r['kernel'], r['method'], r['shape'], int(r['seed']))
            bc = float(r['belief_change']) if r['belief_change'] not in ('', 'nan', 'NaN') else 0.0
            if math.isfinite(bc) and d_int > 0:
                bc_cum[key_run] += bc
            if d_int not in wanted_D:
                continue
            uk = unit_key(r['shape'], merge_a_greek)
            kh = (r['kernel'], r['method'], float(d_int), uk)
            h_v = float(r['hellinger'])
            kl_v = float(r['kl_truth_belief'])
            up_v = float(r['uncertainty_proxy'])
            cm_v = float(r['captured_mass'])
            rm_v = float(r['belief_rmse'])
            n_obs = float(r['n_obs'])
            opm = (n_obs / d_val) if d_val > 0 else float('nan')
            et_v = et_map.get((r['kernel'], r['method'], r['shape'], int(r['seed']), d_int), float('nan'))
            acc[kh]['hellinger'].append(h_v)
            acc[kh]['kl_truth_belief'].append(kl_v)
            acc[kh]['uncertainty_proxy'].append(up_v)
            acc[kh]['captured_mass'].append(cm_v)
            acc[kh]['belief_rmse'].append(rm_v)
            acc[kh]['obs_per_m'].append(opm)
            acc[kh]['E_truth'].append(et_v)
            acc[kh]['cum_belief_change'].append(bc_cum[key_run])
            if d_int in (20, 60):
                tag = f'D{d_int}'
                rk = (r['kernel'], tag, uk, r['method'])
                rank_acc[rk]['hellinger'].append(h_v)
                rank_acc[rk]['uncertainty_proxy'].append(up_v)
                rank_acc[rk]['cum_belief_change'].append(bc_cum[key_run])
                rank_acc[rk]['E_truth'].append(et_v)

    units_by_kmh: dict[tuple, list[str]] = defaultdict(list)
    for kern, meth, D, uk in acc:
        units_by_kmh[(kern, meth, D)].append(uk)

    h_rows: list[dict] = []
    for kern, meth, D in sorted(units_by_kmh):
        units = sorted(set(units_by_kmh[(kern, meth, D)]))
        row = dict(
            db=run_label, label=f'Blind {run_label}', kernel=kern, method=meth, D=D,
            n_units=len(units), n_clusters=len(units), cluster_level='density',
            realized_len_med=D, lag_D_med=0.0, frac_at_prior=0.0,
        )
        for m in ('hellinger', 'kl_truth_belief', 'uncertainty_proxy', 'captured_mass',
                  'belief_rmse', 'cum_belief_change', 'E_truth', 'obs_per_m'):
            by_cl: dict[str, list[float]] = defaultdict(list)
            for u in units:
                fin = [v for v in acc[(kern, meth, D, u)][m] if math.isfinite(v)]
                if fin:
                    by_cl[u].append(float(np.mean(fin)))
            med, lo, hi, _ = cluster_median_ci(by_cl, n_boot=n_boot, seed=seed)
            row[f'{m}_med'] = med
            if m in ('hellinger', 'kl_truth_belief', 'uncertainty_proxy', 'E_truth'):
                row[f'{m}_lo'] = lo
                row[f'{m}_hi'] = hi
        h_rows.append(row)

    # Rank diagnostics for blind runs at D=20 and D=60
    r_rows: list[dict] = []
    by_kt: dict[tuple, dict[str, dict[str, dict[str, float]]]] = defaultdict(lambda: defaultdict(dict))
    for (kern, tag, uk, meth), mdict in rank_acc.items():
        by_kt[(kern, tag)][uk][meth] = {
            m: (float(np.mean([v for v in vs if math.isfinite(v)])) if any(math.isfinite(v) for v in vs) else float('nan'))
            for m, vs in mdict.items()
        }
    for (kern, tag), unit_map in sorted(by_kt.items()):
        n_meth_list = [len(md) for md in unit_map.values()]
        for pname, xk, yk, ysgn in (
            ('uncertainty_proxy_vs_H', 'uncertainty_proxy', 'hellinger', +1.0),
            ('cum_belief_change_vs_negH', 'cum_belief_change', 'hellinger', -1.0),
            ('E_truth_vs_H', 'E_truth', 'hellinger', +1.0),
        ):
            rhos_by_cl: dict[str, list[float]] = defaultdict(list)
            for uk, md in sorted(unit_map.items()):
                xs, ys = [], []
                for mname in sorted(md):
                    xv, yv = md[mname].get(xk, float('nan')), md[mname].get(yk, float('nan'))
                    if math.isfinite(xv) and math.isfinite(yv):
                        xs.append(xv)
                        ys.append(ysgn * yv)
                if len(xs) >= 3 and np.std(xs) > 0 and np.std(ys) > 0:
                    r_val = float(spearmanr(xs, ys).statistic)
                    if math.isfinite(r_val):
                        rhos_by_cl[uk].append(r_val)
            med, lo, hi, n_cl = cluster_median_ci(rhos_by_cl, n_boot=n_boot, seed=seed)
            r_rows.append(dict(
                db=run_label, label=f'Blind {run_label}', kernel=kern, horizon=tag,
                pair=pname, n_methods_med=int(np.median(n_meth_list)) if n_meth_list else 0,
                n_units=n_cl, n_clusters=n_cl, rho_med=med, rho_lo=lo, rho_hi=hi,
            ))
    return h_rows, r_rows


def build_e1_1_comparison(
    archive_hor: list[dict],
    blind_hor: list[dict],
    horizons_cmp: tuple[float, ...] = (15.0, 20.0, 30.0),
) -> list[dict]:
    """Compare archived methods against blind E1.1 (VAL) at common cumulative distance D."""
    # Map archive method names to closest E1.1 counterparts (explicitly labelled refined vs raw)
    METHOD_MAP = [
        ('igreedy', 'igreedy', 'exact_same_family'),
        ('cgreedy', 'cgreedy', 'exact_same_family'),
        ('lawn', 'lawn', 'exact_same_family'),
        ('rw', 'rw', 'exact_same_family'),
        ('dit630', 'dit630+A25', 'archive_refined_vs_E1_A25'),
        ('dit630', 'dit630@0', 'archive_refined_vs_E1_raw'),
        ('old500', 'old500+A25', 'archive_refined_vs_E1_A25'),
        ('old500', 'old500@0', 'archive_refined_vs_E1_raw'),
        ('unet630', 'unet630+A25', 'archive_refined_vs_E1_A25'),
        ('unet630', 'unet630@0', 'archive_refined_vs_E1_raw'),
        ('selfsup', 'selfsup+A25', 'archive_refined_vs_E1_A25'),
        ('linadam', 'lin+A500', 'archive_linadam500_vs_E1_linA500'),
        ('linadam', 'lin+A100', 'archive_linadam500_vs_E1_linA100'),
        ('lintsvec', 'lin+A500', 'archive_lintsvec_vs_E1_linA500'),
    ]
    e1_idx = {(r['kernel'], r['method'], float(r['D'])): r for r in blind_hor if r['db'] == 'e1_1_main_val'}
    ar_idx = {(r['db'], r['kernel'], r['method'], float(r['D'])): r for r in archive_hor}
    dbs = sorted({r['db'] for r in archive_hor})
    out: list[dict] = []
    for db in dbs:
        for kern in ('rbf', 'ak'):
            for D in horizons_cmp:
                for am, em, relation in METHOD_MAP:
                    ra = ar_idx.get((db, kern, am, D))
                    re = e1_idx.get((kern, em, D))
                    if ra is None or re is None:
                        continue
                    ha, he = ra['hellinger_med'], re['hellinger_med']
                    opm_a, opm_e = ra['obs_per_m_med'], re['obs_per_m_med']
                    out.append(dict(
                        db=db, kernel=kern, D=D, archive_method=am, e1_1_method=em, relation=relation,
                        H_archive=ha, H_archive_lo=ra['hellinger_lo'], H_archive_hi=ra['hellinger_hi'],
                        H_e1_1=he, H_e1_1_lo=re['hellinger_lo'], H_e1_1_hi=re['hellinger_hi'],
                        delta_H_archive_minus_e1_1=(ha - he),
                        ratio_H_archive_over_e1_1=(ha / he) if he > 0 else float('nan'),
                        uncertainty_archive=ra['uncertainty_proxy_med'],
                        uncertainty_e1_1=re['uncertainty_proxy_med'],
                        realized_len_archive=ra['realized_len_med'],
                        lag_D_archive=ra['lag_D_med'],
                        obs_per_m_archive=opm_a,
                        obs_per_m_e1_1=opm_e,
                        obs_per_m_ratio=(opm_a / opm_e) if (math.isfinite(opm_a) and opm_e > 0) else float('nan'),
                        E_truth_archive=ra['E_truth_med'],
                        E_truth_e1_1=re['E_truth_med'],
                    ))
    return out


def build_budget_table(archive_hor: list[dict], archive_rnd: list[dict]) -> list[dict]:
    """Compare round budgets L in {4.0, 5.0, 6.1} on VAL 2D RBF at D=20 and round 5."""
    budget_dbs = ('screen_s13_L40', 'screen_s15_L40_it25', 'screen_s14_L50', 'val2d_budget5', 'val2d_L61')
    hor_idx = {(r['db'], r['method']): r for r in archive_hor if r['kernel'] == 'rbf' and abs(r['D'] - 20.0) < 1e-9}
    rnd_idx = {(r['db'], r['method']): r for r in archive_rnd if r['kernel'] == 'rbf' and r['round'] == 5}
    rows: list[dict] = []
    for db in budget_dbs:
        methods = sorted({m for d, m in rnd_idx if d == db})
        for m in methods:
            rh = hor_idx.get((db, m))
            r5 = rnd_idx.get((db, m))
            if rh is None or r5 is None:
                continue
            rows.append(dict(
                db=db, budget_L=ARCHIVE_SPECS[db]['budget_L'], method=m,
                H_D20=rh['hellinger_med'], H_D20_lo=rh['hellinger_lo'], H_D20_hi=rh['hellinger_hi'],
                len_D20=rh['realized_len_med'], lag_D20=rh['lag_D_med'], obs_per_m_D20=rh['obs_per_m_med'],
                E_truth_D20=rh['E_truth_med'],
                H_round5=r5['hellinger_med'], len_round5=r5['cum_len_med'],
                obs_per_m_round5=r5['obs_per_m_med'], E_truth_round5=r5['E_truth_med'],
                uncertainty_round5=r5['uncertainty_proxy_med'],
            ))
    return rows


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def make_figures(
    out_dir: pathlib.Path,
    archive_hor: list[dict],
    blind_hor: list[dict],
    rank_all: list[dict],
    fam_rows: list[dict],
    audit_rows: list[dict],
) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Figure 1: E1.1 (VAL, blind) vs val2d_L61 and stress_active along cumulative distance D <= 30
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), facecolor='white')
    colors = {
        'igreedy': '#00C853',
        'dit630@0': '#1565C0',
        'dit630+A25': '#1E88E5',
        'dit630': '#1565C0',
        'lin+A500': '#6A1B9A',
        'lintsvec': '#6A1B9A',
        'lawn': '#555555',
        'rw': '#D84315',
        'gpgoal': '#E65100',
    }
    panels = [
        ('e1_1_main_val', 'Blind E1.1 (VAL, P3-P6, exact D)',
         [('igreedy', 'igreedy'), ('dit630@0', 'dit630@0'), ('dit630+A25', 'dit630+A25'),
          ('lin+A500', 'lin+A500'), ('lawn', 'lawn'), ('rw', 'rw')], blind_hor),
        ('val2d_L61', 'Archive VAL 2D (L=6.1, last round <= D)',
         [('dit630', 'dit630'), ('lintsvec', 'lintsvec'), ('lawn', 'lawn'),
          ('rw', 'rw'), ('gpgoal', 'gpgoal')], archive_hor),
        ('stress_active', 'Archive Stress-126 OOD (last round <= D)',
         [('igreedy', 'igreedy'), ('dit630', 'dit630'), ('lintsvec', 'lintsvec'),
          ('lawn', 'lawn'), ('rw', 'rw'), ('gpgoal', 'gpgoal')], archive_hor),
    ]
    for row_i, kern in enumerate(('rbf', 'ak')):
        for col_i, (db_key, title, mspecs, source) in enumerate(panels):
            ax = axes[row_i, col_i]
            ax.set_facecolor('white')
            for mkey, mlab in mspecs:
                sub = sorted(
                    [r for r in source if r['db'] == db_key and r['kernel'] == kern
                     and r['method'] == mkey and float(r['D']) <= 30.0 + 1e-9],
                    key=lambda r: float(r['D']),
                )
                if not sub:
                    continue
                xs = [float(r['D']) for r in sub]
                ys = [float(r['hellinger_med']) for r in sub]
                lo = [float(r['hellinger_lo']) for r in sub]
                hi = [float(r['hellinger_hi']) for r in sub]
                c = colors.get(mkey, '#333333')
                ls = '--' if mkey in ('dit630+A25', 'gpgoal') else '-'
                lw = 2.3 if mkey in ('igreedy', 'dit630@0', 'dit630') else 1.7
                ax.plot(xs, ys, color=c, ls=ls, lw=lw, marker='o', ms=3.5, label=mlab)
                ax.fill_between(xs, lo, hi, color=c, alpha=0.10)
            ax.set_title(f'{kern.upper()} | {title}', fontsize=9.5, color='#1A1A2E', fontweight='bold')
            ax.set_xlabel('Cumulative path length D', fontsize=8.5, color='#555')
            if col_i == 0:
                ax.set_ylabel('Median Hellinger(truth, belief)', fontsize=8.5, color='#555')
            ax.set_xlim(4.5, 30.5)
            ax.set_ylim(0.0, 0.85)
            ax.grid(alpha=0.2)
            for sp in ax.spines.values():
                sp.set_color('#ccc')
            if row_i == 0:
                ax.legend(fontsize=7.2, loc='upper right', frameon=True, facecolor='white', framealpha=0.85)
    fig.suptitle(
        'E1.2 Belief Reconstruction: Blind E1.1 vs Read-Only Archive Replay (2D VAL & 126-Shape Stress OOD)',
        fontsize=11.5, color='#1A1A2E', fontweight='bold',
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / 'fig_e1_2_archive_vs_e1_1.png', dpi=150, facecolor='white')
    plt.close(fig)

    # Figure 2: 3-panel summary across all 9 archives + E1.1/E1.6
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), facecolor='white')

    # Panel A: Within-shape rank correlations across contexts (round_final / D60)
    ax = axes[0]
    ax.set_facecolor('white')
    order_dbs = [
        ('e1_1_main_val', 'D60', 'E1.1 VAL (D=60)'),
        ('e1_6_conf', 'D60', 'E1.6 CONF25 (D=60)'),
        ('val2d_L61', 'round_final', 'Arch VAL 2D (L=6.1)'),
        ('screen_s13_L40', 'round_final', 'Arch s13 (L=4.0)'),
        ('screen_s14_L50', 'round_final', 'Arch s14 (L=5.0)'),
        ('stress_active', 'round_final', 'Arch Stress-126 OOD'),
        ('obstacles_dice6', 'round_final', 'Arch 2D dice6'),
        ('flat3d', 'round_final', 'Arch 3D flat'),
        ('flat3d_dice6', 'round_final', 'Arch 3D dice6'),
    ]
    rk_idx = {(r['db'], r['kernel'], r['horizon'], r['pair']): r for r in rank_all}
    y_pos = np.arange(len(order_dbs))
    pair_specs = [
        ('uncertainty_proxy_vs_H', 'Variance proxy vs H', '#1565C0', -0.22),
        ('E_truth_vs_H', 'E_truth vs H', '#00C853', 0.0),
        ('cum_belief_change_vs_negH', 'Belief change vs -H', '#D84315', +0.22),
    ]
    for pname, plab, col, off in pair_specs:
        xs, xerr_lo, xerr_hi, ys = [], [], [], []
        for i, (dbk, htag, _lab) in enumerate(order_dbs):
            # Prefer AK when available, else RBF
            rec = rk_idx.get((dbk, 'ak', htag, pname)) or rk_idx.get((dbk, 'rbf', htag, pname))
            if rec is None or not math.isfinite(rec['rho_med']):
                continue
            xs.append(rec['rho_med'])
            xerr_lo.append(max(0.0, rec['rho_med'] - rec['rho_lo']))
            xerr_hi.append(max(0.0, rec['rho_hi'] - rec['rho_med']))
            ys.append(i + off)
        ax.errorbar(xs, ys, xerr=[xerr_lo, xerr_hi], fmt='o', color=col, ms=4.5, lw=1.3, capsize=2, label=plab)
    ax.axvline(0.0, color='#888', lw=1.0, ls='--')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[2] for x in order_dbs], fontsize=7.8, color='#1A1A2E')
    ax.invert_yaxis()
    ax.set_xlabel('Within-shape Spearman rho (95% CI)', fontsize=8.5, color='#555')
    ax.set_title('A. Metric alignment across 11 datasets\n(AK where available, else RBF)', fontsize=9.5, color='#1A1A2E', fontweight='bold')
    ax.set_xlim(-0.85, 1.05)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7.3, loc='lower left', frameon=True, facecolor='white')
    for sp in ax.spines.values():
        sp.set_color('#ccc')

    # Panel B: Observation density (obs/m) across archives vs E1.1 P5 exact 12.80/m
    ax = axes[1]
    ax.set_facecolor('white')
    aud_order = ['screen_s13_L40', 'screen_s15_L40_it25', 'screen_s14_L50', 'val2d_budget5',
                 'flat3d', 'flat3d_dice6', 'obstacles_dice6', 'val2d_L61', 'stress_active']
    aud_map = {r['db']: r for r in audit_rows}
    labs_b, vals_b = [], []
    for k in aud_order:
        if k in aud_map:
            labs_b.append(aud_map[k]['label'])
            vals_b.append(aud_map[k]['obs_per_m_med'])
    yb = np.arange(len(labs_b))
    bars = ax.barh(yb, vals_b, color='#1565C0', alpha=0.82, height=0.62)
    ax.axvline(12.8, color='#00C853', lw=2.2, ls='--', label='Blind E1.1/E1.6 P5 (12.80 obs/m)')
    for rect, v in zip(bars, vals_b):
        ax.text(v + 0.25, rect.get_y() + rect.get_height() / 2, f'{v:.1f}', va='center', fontsize=7.5, color='#1A1A2E')
    ax.set_yticks(yb)
    ax.set_yticklabels(labs_b, fontsize=7.8, color='#1A1A2E')
    ax.invert_yaxis()
    ax.set_xlabel('Median observations per unit path length', fontsize=8.5, color='#555')
    ax.set_title('B. Protocol gap: thin(64)/round vs P5\n(shorter L -> denser sampling in archives)', fontsize=9.5, color='#1A1A2E', fontweight='bold')
    ax.set_xlim(0, 20.0)
    ax.grid(alpha=0.2, axis='x')
    ax.legend(fontsize=7.3, loc='lower right', frameon=True, facecolor='white')
    for sp in ax.spines.values():
        sp.set_color('#ccc')

    # Panel C: Stress-126 OOD H(D=20) by stress family (AK)
    ax = axes[2]
    ax.set_facecolor('white')
    fams = sorted({r['stress_family'] for r in fam_rows if r['kernel'] == 'ak' and r['horizon'] == 'D20'})
    show_m = [('igreedy', '#00C853', 'o'), ('dit630', '#1565C0', 's'), ('old500', '#42A5F5', '^'),
              ('lintsvec', '#6A1B9A', 'D'), ('lawn', '#555555', 'v'), ('gpgoal', '#E65100', 'x')]
    f_idx = {(r['stress_family'], r['method']): r for r in fam_rows if r['kernel'] == 'ak' and r['horizon'] == 'D20'}
    x_f = np.arange(len(fams))
    for mname, col, mk in show_m:
        ys = [f_idx[(sf, mname)]['hellinger_med'] if (sf, mname) in f_idx else float('nan') for sf in fams]
        ax.plot(x_f, ys, color=col, marker=mk, lw=1.7, ms=5.0, label=mname)
    ax.set_xticks(x_f)
    ax.set_xticklabels(fams, fontsize=8.0, color='#1A1A2E', rotation=25, ha='right')
    ax.set_ylabel('Median Hellinger at D=20 (AK)', fontsize=8.5, color='#555')
    ax.set_title('C. Stress-126 OOD by family (AK, D=20)\n(archive descriptive, n=18 shapes/family)', fontsize=9.5, color='#1A1A2E', fontweight='bold')
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7.2, loc='upper right', ncol=2, frameon=True, facecolor='white')
    for sp in ax.spines.values():
        sp.set_color('#ccc')

    fig.tight_layout()
    fig.savefig(out_dir / 'fig_e1_2_diagnostics_across_archives.png', dpi=150, facecolor='white')
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='E1.2 read-only archive belief replay and E1.1 comparison.')
    p.add_argument('--out', default=str(DEFAULT_OUT), help='Output directory for CSVs and figures.')
    p.add_argument(
        '--dbs', default='all',
        help="Comma list of archive keys from ARCHIVE_SPECS, or 'all' (default).",
    )
    p.add_argument('--e1_1_dir', default=str(DEFAULT_E1_1))
    p.add_argument('--e1_6_dir', default=str(DEFAULT_E1_6))
    p.add_argument('--n_boot', type=int, default=2000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max_runs', type=int, default=None, help='Limit runs per DB (smoke/test only).')
    p.add_argument('--no_plots', action='store_true')
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_keys = list(ARCHIVE_SPECS) if a.dbs == 'all' else [x.strip() for x in a.dbs.split(',') if x.strip()]
    for k in db_keys:
        if k not in ARCHIVE_SPECS:
            raise ValueError(f'unknown archive key {k!r}; valid: {sorted(ARCHIVE_SPECS)}')

    audit_rows: list[dict] = []
    round_rows: list[dict] = []
    horizon_rows: list[dict] = []
    rank_rows: list[dict] = []
    fam_rows: list[dict] = []

    t_all = time.perf_counter()
    for k in db_keys:
        spec = ARCHIVE_SPECS[k]
        p = pathlib.Path(spec['path'])
        if not p.is_file():
            raise FileNotFoundError(f'archive DB missing: {p}')
        res = replay_single_db(
            k, p, spec, n_boot=a.n_boot, seed=a.seed, max_runs=a.max_runs,
        )
        audit_rows.append(res['audit'])
        round_rows.extend(res['round_rows'])
        horizon_rows.extend(res['horizon_rows'])
        rank_rows.extend(res['rank_rows'])
        fam_rows.extend(res['fam_rows'])
        aud = res['audit']
        print(
            f"[E1.2] {k}: runs={aud['n_runs']} rounds={aud['n_rounds']} "
            f"max|dRMSE|={aud['max_abs_rmse_diff']:.2e} obs/m={aud['obs_per_m_med']:.2f} "
            f"({aud['seconds']:.1f}s)",
            flush=True,
        )

    # Summarize blind E1.1 and E1.6 runs for comparison
    blind_hor: list[dict] = []
    blind_rank: list[dict] = []
    e1_1_dir = pathlib.Path(a.e1_1_dir)
    if e1_1_dir.is_dir():
        h1, r1 = summarize_blind_run(e1_1_dir, 'e1_1_main_val', merge_a_greek=True, n_boot=a.n_boot, seed=a.seed)
        blind_hor.extend(h1)
        blind_rank.extend(r1)
    e1_6_dir = pathlib.Path(a.e1_6_dir)
    if e1_6_dir.is_dir():
        h6, r6 = summarize_blind_run(e1_6_dir, 'e1_6_conf', merge_a_greek=False, n_boot=a.n_boot, seed=a.seed)
        blind_hor.extend(h6)
        blind_rank.extend(r6)

    rank_all = rank_rows + blind_rank
    cmp_rows = build_e1_1_comparison(horizon_rows, blind_hor)
    budget_rows = build_budget_table(horizon_rows, round_rows)

    write_csv(out_dir / 'e1_2_db_audit.csv', audit_rows)
    write_csv(out_dir / 'e1_2_round_curves.csv', round_rows)
    write_csv(out_dir / 'e1_2_horizon_curves.csv', horizon_rows)
    write_csv(out_dir / 'e1_2_rank_diagnostics.csv', rank_all)
    write_csv(out_dir / 'e1_2_vs_e1_1_comparison.csv', cmp_rows)
    if fam_rows:
        write_csv(out_dir / 'e1_2_stress_families.csv', fam_rows)
    if budget_rows:
        write_csv(out_dir / 'e1_2_budget_comparison.csv', budget_rows)

    summary = dict(
        total_dbs=len(audit_rows),
        total_runs=sum(r['n_runs'] for r in audit_rows),
        total_rounds=sum(r['n_rounds'] for r in audit_rows),
        max_abs_rmse_diff_all=max((r['max_abs_rmse_diff'] for r in audit_rows), default=0.0),
        total_seconds=round(time.perf_counter() - t_all, 2),
        n_boot=a.n_boot,
        seed=a.seed,
    )
    (out_dir / 'e1_2_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    if not a.no_plots:
        make_figures(out_dir, horizon_rows, blind_hor, rank_all, fam_rows, audit_rows)

    print(
        f"[E1.2] DONE: {summary['total_dbs']} DBs, {summary['total_runs']} runs, "
        f"{summary['total_rounds']} rounds, max|dRMSE|={summary['max_abs_rmse_diff_all']:.2e} "
        f"in {summary['total_seconds']:.1f}s -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
