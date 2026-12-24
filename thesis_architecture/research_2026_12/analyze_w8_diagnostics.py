"""Read-only CPU diagnostic analysis of the W8 backbone screening (BB0-BB8 + BB7 rescue).

Explores four open scientific questions directly from the already-collected W8 screening
artifacts (``runs/w8/BB{0..8}-s42`` and ``runs/w8_rescue/BB7-s42-lr3e-5``) without touching
any locked/fingerprinted file or using the GPU:

1. **Training dynamics & optimization diagnostics** (``train_log.jsonl``, 13 320 updates/run):
   CFM loss, ergodic auxiliary loss, total loss, gradient-norm quantiles, clipping rates,
   late-window trends, and spike counts. Separates optimization instability from capacity
   underfitting (BB7, BB7 lr=3e-5) and inspects late-epoch behavior of BB2 / U-Nets.
2. **Training-loss surrogate validity**:
   Spearman rank correlations between windowed training losses (CFM, ergodic, total) and
   VAL performance (raw E_arclen/E_param, Adam 25, Q, Q_param) across architectures and
   across snapshots within each backbone.
3. **Snapshot-to-snapshot variance decomposition & rank stability**:
   Closes the open note in ``07_architecture_study.md`` ("Q dampens volatility across three
   snapshots, by how much is unmeasured") via exact two-way log-space variance components
   (unit, snapshot, residual), exact 3-snapshot SE reduction, per-unit multiplicative swing,
   and cross-snapshot rank concordance (Kendall's W and pairwise Spearman).
4. **Inductive bias, E_arclen vs E_param asymmetry, Plan-P12 physical smoothness & families**:
   Quantifies why 1D U-Nets (BB1, BB2) trail Transformers on Q_param while matching BB0 on
   Q (E_arclen): raw E_param/E_arclen asymmetry, cross-metric selection/refinement penalties,
   parameter-vs-constant-speed roughness proxy, physical smoothness (acc/L^2, jerk/L^3),
   pool selection gain, early-vs-late selection (bom16/Q), and per-shape-family profiles.

All statistics are exploratory (1 training seed, 24 merged VAL density units with A and
greek_upper_0 geometrically combined as in ``eval_w8.q_value``).

Usage (CPU only, from repo root):
    CUDA_VISIBLE_DEVICES=-1 PYTORCH_NVML_BASED_CUDA_CHECK=1 \\
      .venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w8_diagnostics.py \\
      --out Kontext/2026-12-19_autonome_forschung/w8_diagnostics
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
from scipy import stats as sp_stats

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import analyze_families_and_failures as aff  # noqa: E402
from research_2026_12 import stats as rstats                       # noqa: E402
from research_2026_12.w8 import eval_w8                            # noqa: E402
from research_2026_12 import w8_screen_summary as wss              # noqa: E402

REPO_ROOT = _HERE.parents[1]
K_ROOT = REPO_ROOT / 'Kontext' / '2026-12-19_autonome_forschung'
RUNS_W8 = K_ROOT / 'runs' / 'w8'
RUNS_RESCUE = K_ROOT / 'runs' / 'w8_rescue'
DEFAULT_OUT = K_ROOT / 'w8_diagnostics'

BACKBONES = tuple(f'BB{i}' for i in range(9))
ALL_SNAPSHOTS = (1998, 3996, 6660, 9990, 11655, 13320)
LATE_SNAPSHOTS = tuple(eval_w8.LATE_SNAPSHOTS)  # (9990, 11655, 13320)
STEPS_PER_EPOCH = 666
TOTAL_STEPS = 13320
N_EPOCHS = 20

ARCH_FAMILY = {
    'BB0': 'Transformer (DiT-12)',
    'BB1': '1D U-Net (old)',
    'BB2': '1D U-Net (unet2)',
    'BB3': 'Transformer (DiT-6)',
    'BB4': 'Transformer (U-ViT)',
    'BB5': 'Transformer (MM-DiT)',
    'BB6': 'Latent (Perceiver)',
    'BB7': 'MLP (ResMLP)',
    'BB7_lr3e-5': 'MLP (ResMLP 3e-5)',
    'BB8': 'SSM (SelScan)',
}
ARCH_GROUP = {
    'BB0': 'transformer',
    'BB1': 'unet',
    'BB2': 'unet',
    'BB3': 'transformer',
    'BB4': 'transformer',
    'BB5': 'transformer',
    'BB6': 'latent',
    'BB7': 'mlp',
    'BB7_lr3e-5': 'mlp',
    'BB8': 'ssm',
}


def discover_run_dirs(w8_dir: pathlib.Path = RUNS_W8,
                      rescue_dir: pathlib.Path = RUNS_RESCUE) -> dict[str, pathlib.Path]:
    """Locate the 9 standard backbone runs plus the BB7 lr=3e-5 rescue run."""
    found: dict[str, pathlib.Path] = {}
    for bb in BACKBONES:
        d = w8_dir / f'{bb}-s42'
        if not d.is_dir():
            raise FileNotFoundError(f'Missing W8 backbone directory: {d}')
        found[bb] = d
    rescue = rescue_dir / 'BB7-s42-lr3e-5'
    if rescue.is_dir():
        found['BB7_lr3e-5'] = rescue
    return found


def load_train_log(run_dir: pathlib.Path) -> list[dict]:
    """Read train_log.jsonl deduplicating by step (last record wins, matching w8_screen_summary)."""
    path = run_dir / 'train_log.jsonl'
    if not path.is_file():
        raise FileNotFoundError(f'Missing train_log.jsonl: {path}')
    by_step: dict[int, dict] = {}
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            by_step[int(rec['step'])] = rec
    steps = sorted(by_step)
    return [by_step[s] for s in steps]


def load_eval_rows(run_dir: pathlib.Path) -> tuple[list[dict], list[dict]]:
    """Load full (late) and reduced (all 6 snapshots) VAL eval CSVs read-only."""
    full_p = run_dir / 'eval' / 'VAL_full_raw' / 'rows.csv'
    red_p = run_dir / 'eval' / 'VAL_reduced_raw' / 'rows.csv'
    if not full_p.is_file() or not red_p.is_file():
        raise FileNotFoundError(f'Missing VAL eval rows in {run_dir}')
    return wss.read_rows(full_p), wss.read_rows(red_p)


def linear_slope_per_1k(steps: np.ndarray, values: np.ndarray) -> float:
    """OLS slope per 1 000 updates."""
    if len(steps) < 2:
        return float('nan')
    x = (steps - steps.mean()) / 1000.0
    denom = float(np.dot(x, x))
    if denom <= 0.0:
        return float('nan')
    return float(np.dot(x, values - values.mean()) / denom)


def summarize_training_dynamics(
    run_dirs: dict[str, pathlib.Path],
) -> tuple[list[dict], list[dict], dict[str, dict[int, dict[str, float]]]]:
    """Compute per-run and per-epoch training dynamics plus trailing-window losses per snapshot."""
    summary_rows: list[dict] = []
    epoch_rows: list[dict] = []
    snap_losses: dict[str, dict[int, dict[str, float]]] = {}

    for label, rdir in run_dirs.items():
        recs = load_train_log(rdir)
        steps = np.array([int(r['step']) for r in recs], dtype=np.int64)
        cfm = np.array([float(r['cfm']) for r in recs], dtype=np.float64)
        erg = np.array([float(r['erg']) for r in recs], dtype=np.float64)
        loss = np.array([float(r['loss']) for r in recs], dtype=np.float64)
        gnorm = np.array([float(r['grad_norm']) for r in recs], dtype=np.float64)
        clipped = np.array([1.0 if bool(r['clipped']) else 0.0 for r in recs], dtype=np.float64)
        sec_upd = np.array([float(r['seconds_update']) for r in recs], dtype=np.float64)
        lrs = np.array([float(r['lr']) for r in recs], dtype=np.float64)

        if len(steps) != TOTAL_STEPS or int(steps[0]) != 1 or int(steps[-1]) != TOTAL_STEPS:
            raise ValueError(
                f'{label}: expected steps 1..{TOTAL_STEPS}, got n={len(steps)} '
                f'[{steps[0]}..{steps[-1]}]'
            )

        early = steps <= 3330
        mid = (steps > 3330) & (steps <= 9990)
        late = steps > 9990
        final_w = steps > (TOTAL_STEPS - 333)
        prev_w = (steps > 11655 - 333) & (steps <= 11655)

        summary_rows.append({
            'label': label,
            'arch_group': ARCH_GROUP[label],
            'arch_name': ARCH_FAMILY[label],
            'n_steps': int(len(steps)),
            'lr_start': float(lrs[0]),
            'lr_end': float(lrs[-1]),
            'cfm_early_med': float(np.median(cfm[early])),
            'cfm_late_med': float(np.median(cfm[late])),
            'cfm_late_mean': float(np.mean(cfm[late])),
            'cfm_final333_mean': float(np.mean(cfm[final_w])),
            'cfm_u11655_333_mean': float(np.mean(cfm[prev_w])),
            'cfm_late_std': float(np.std(cfm[late], ddof=1)),
            'cfm_late_slope_per_1k': linear_slope_per_1k(steps[late], cfm[late]),
            'erg_early_med': float(np.median(erg[early])),
            'erg_late_med': float(np.median(erg[late])),
            'erg_late_mean': float(np.mean(erg[late])),
            'erg_final333_mean': float(np.mean(erg[final_w])),
            'erg_u11655_333_mean': float(np.mean(erg[prev_w])),
            'erg_late_std': float(np.std(erg[late], ddof=1)),
            'erg_late_slope_per_1k': linear_slope_per_1k(steps[late], erg[late]),
            'loss_late_med': float(np.median(loss[late])),
            'loss_final333_mean': float(np.mean(loss[final_w])),
            'loss_late_slope_per_1k': linear_slope_per_1k(steps[late], loss[late]),
            'grad_norm_all_med': float(np.median(gnorm)),
            'grad_norm_early_med': float(np.median(gnorm[early])),
            'grad_norm_mid_med': float(np.median(gnorm[mid])),
            'grad_norm_late_med': float(np.median(gnorm[late])),
            'grad_norm_late_p95': float(np.percentile(gnorm[late], 95)),
            'grad_norm_late_p99': float(np.percentile(gnorm[late], 99)),
            'grad_norm_late_max': float(np.max(gnorm[late])),
            'grad_norm_final333_med': float(np.median(gnorm[final_w])),
            'grad_norm_final333_max': float(np.max(gnorm[final_w])),
            'clipped_rate_all': float(np.mean(clipped)),
            'clipped_rate_early': float(np.mean(clipped[early])),
            'clipped_rate_late': float(np.mean(clipped[late])),
            'late_spikes_gt10': int(np.sum(gnorm[late] > 10.0)),
            'late_spikes_gt25': int(np.sum(gnorm[late] > 25.0)),
            'seconds_update_med': float(np.median(sec_upd)),
            'seconds_update_p95': float(np.percentile(sec_upd, 95)),
            'total_update_hours': float(np.sum(sec_upd) / 3600.0),
        })

        for ep in range(1, N_EPOCHS + 1):
            s0 = (ep - 1) * STEPS_PER_EPOCH + 1
            s1 = ep * STEPS_PER_EPOCH
            mask = (steps >= s0) & (steps <= s1)
            epoch_rows.append({
                'label': label,
                'arch_group': ARCH_GROUP[label],
                'epoch': ep,
                'step_end': s1,
                'cfm_mean': float(np.mean(cfm[mask])),
                'cfm_med': float(np.median(cfm[mask])),
                'erg_mean': float(np.mean(erg[mask])),
                'erg_med': float(np.median(erg[mask])),
                'loss_mean': float(np.mean(loss[mask])),
                'grad_norm_med': float(np.median(gnorm[mask])),
                'grad_norm_p95': float(np.percentile(gnorm[mask], 95)),
                'clipped_rate': float(np.mean(clipped[mask])),
            })

        snap_losses[label] = {}
        for snap in ALL_SNAPSHOTS:
            mask = (steps > snap - 333) & (steps <= snap)
            snap_losses[label][snap] = {
                'cfm': float(np.mean(cfm[mask])),
                'erg': float(np.mean(erg[mask])),
                'loss': float(np.mean(loss[mask])),
                'grad_norm_med': float(np.median(gnorm[mask])),
                'clipped_rate': float(np.mean(clipped[mask])),
            }

    return summary_rows, epoch_rows, snap_losses


def unit_snapshot_matrix(
    rows: list[dict],
    column: str,
    snapshots: tuple[int, ...] = LATE_SNAPSHOTS,
    transform: str = 'log',
) -> tuple[list[str], np.ndarray]:
    """Return sorted unit names (24 VAL units) and (U, K) matrix.

    For duplicate density shapes (A / greek_upper_0), computes geometric mean per snapshot
    (arithmetic mean in log space), matching ``eval_w8.q_value``.
    """
    per_unit_snap: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        snap = int(r['snapshot'])
        if snap not in snapshots:
            continue
        val_s = r.get(column, '')
        if val_s in ('', None):
            continue
        unit = eval_w8.unit_of(r['shape'])
        per_unit_snap[unit][snap].append(float(val_s))

    units = sorted(per_unit_snap)
    mat = np.empty((len(units), len(snapshots)), dtype=np.float64)
    for i, u in enumerate(units):
        for j, s in enumerate(snapshots):
            vals = per_unit_snap[u].get(s, [])
            if not vals:
                raise ValueError(f'Missing {column} for unit {u} at snapshot {s}')
            if transform == 'log':
                if any(v <= 0.0 for v in vals):
                    raise ValueError(f'Non-positive value in {column} for {u}@{s}: {vals}')
                mat[i, j] = float(np.mean(np.log(vals)))
            elif transform == 'linear':
                mat[i, j] = float(np.mean(vals))
            else:
                raise ValueError(f'Unknown transform: {transform}')
    return units, mat


def two_way_variance_components(mat: np.ndarray) -> dict[str, float]:
    """Exact balanced two-way random-effects variance decomposition for (U units x K snapshots).

    Model: Y_{ij} = mu + u_i + s_j + e_{ij}.
    Returns variance components (var_unit, var_snap, var_resid), within-unit snapshot SD
    (``sqrt(var_snap + var_resid)``), 3-snapshot damped within-unit SD, relative SE
    reduction for the unit mean when averaging K snapshots vs 1 snapshot, and empirical
    per-unit max-min swing.
    """
    U, K = mat.shape
    if U < 2 or K < 2:
        raise ValueError(f'Need U >= 2 and K >= 2, got {mat.shape}')
    grand = float(np.mean(mat))
    row_means = np.mean(mat, axis=1)
    col_means = np.mean(mat, axis=0)

    ss_unit = float(K * np.sum((row_means - grand) ** 2))
    ss_snap = float(U * np.sum((col_means - grand) ** 2))
    resid = mat - row_means[:, None] - col_means[None, :] + grand
    ss_resid = float(np.sum(resid ** 2))

    ms_unit = ss_unit / (U - 1)
    ms_snap = ss_snap / (K - 1)
    ms_resid = ss_resid / ((U - 1) * (K - 1))

    var_unit = max(0.0, (ms_unit - ms_resid) / K)
    var_snap = max(0.0, (ms_snap - ms_resid) / U)
    var_resid = max(0.0, ms_resid)
    var_within = var_snap + var_resid
    var_total = var_unit + var_within

    within_sd_1 = math.sqrt(var_within)
    within_sd_k = math.sqrt(var_within / K)

    # Variance of sample mean across U units with 1 snapshot vs K snapshots:
    # Var(mean_1) = var_unit/U + var_snap + var_resid/U
    # Var(mean_K) = var_unit/U + var_snap/K + var_resid/(U*K)
    v_mean_1 = var_unit / U + var_snap + var_resid / U
    v_mean_k = var_unit / U + var_snap / K + var_resid / (U * K)
    se_red_mean = 1.0 - math.sqrt(v_mean_k / v_mean_1) if v_mean_1 > 0 else 0.0

    # Variance of a single-unit estimate across 1 vs K snapshots (holding unit fixed):
    within_se_red = 1.0 - (1.0 / math.sqrt(K))

    per_unit_swing = np.max(mat, axis=1) - np.min(mat, axis=1)
    col_medians = np.median(mat, axis=0)
    med_swing = float(np.max(col_medians) - np.min(col_medians))

    return {
        'n_units': int(U),
        'n_snapshots': int(K),
        'var_unit': var_unit,
        'var_snap': var_snap,
        'var_resid': var_resid,
        'icc_unit': (var_unit / var_total) if var_total > 0 else float('nan'),
        'within_share': (var_within / var_total) if var_total > 0 else float('nan'),
        'within_sd_1snap': within_sd_1,
        'within_factor_1snap': math.exp(within_sd_1),
        'within_sd_ksnap': within_sd_k,
        'within_factor_ksnap': math.exp(within_sd_k),
        'within_se_reduction': within_se_red,
        'mean_se_reduction': se_red_mean,
        'unit_swing_med_log': float(np.median(per_unit_swing)),
        'unit_swing_med_factor': float(math.exp(float(np.median(per_unit_swing)))),
        'unit_swing_p90_factor': float(math.exp(float(np.percentile(per_unit_swing, 90)))),
        'snap_median_swing_factor': float(math.exp(med_swing)),
    }


def kendalls_w(rank_matrix: np.ndarray) -> float:
    """Kendall's coefficient of concordance W across m judges (rows) ranking n items (cols)."""
    m, n = rank_matrix.shape
    if m < 2 or n < 2:
        return float('nan')
    ranks = np.array([sp_stats.rankdata(row) for row in rank_matrix], dtype=np.float64)
    col_sums = np.sum(ranks, axis=0)
    mean_sum = m * (n + 1) / 2.0
    s_stat = float(np.sum((col_sums - mean_sum) ** 2))
    # Tie correction per judge
    tie_corr = 0.0
    for row in ranks:
        _, counts = np.unique(row, return_counts=True)
        tie_corr += float(np.sum(counts ** 3 - counts))
    denom = m * m * (n ** 3 - n) - m * tie_corr
    return (12.0 * s_stat / denom) if denom > 0 else float('nan')


def analyze_volatility_and_ranks(
    eval_data: dict[str, tuple[list[dict], list[dict]]],
) -> tuple[list[dict], list[dict], dict[str, dict[str, dict[int, float]]]]:
    """Compute snapshot-to-snapshot volatility and cross-snapshot rank stability."""
    vol_rows: list[dict] = []
    # snap_medians[metric][label][snap] = median over 24 units
    snap_medians: dict[str, dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    # late_q[metric][label] = Q (median over 24 units of 3-snap geom mean)
    late_q: dict[str, dict[str, float]] = defaultdict(dict)

    late_metrics = ('q_e_arc_it200', 'qp_e_par_it200', 'raw_e_arc_sel', 'raw_e_par_sel',
                    'q_e_arc_it25', 'qp_e_par_it25')
    for label, (full_rows, red_rows) in eval_data.items():
        for col in late_metrics:
            units, mat = unit_snapshot_matrix(full_rows, col, LATE_SNAPSHOTS, transform='log')
            vc = two_way_variance_components(mat)
            col_meds = np.median(np.exp(mat), axis=0)
            q_val = float(np.median(np.exp(np.mean(mat, axis=1))))
            late_q[col][label] = q_val
            for idx, s in enumerate(LATE_SNAPSHOTS):
                snap_medians[col][label][s] = float(col_meds[idx])
            vol_rows.append({
                'label': label,
                'arch_group': ARCH_GROUP[label],
                'metric': col,
                'q_3snap_median': q_val,
                'u9990_median': float(col_meds[0]),
                'u11655_median': float(col_meds[1]),
                'u13320_median': float(col_meds[2]),
                'u13320_over_u11655': float(col_meds[2] / col_meds[1]),
                **vc,
            })

        # Also fill early snapshots (1998, 3996, 6660) from reduced rows for curve metrics
        for col in ('raw_e_arc_sel', 'raw_e_par_sel', 'q_e_arc_it25', 'qp_e_par_it25'):
            _, mat_early = unit_snapshot_matrix(red_rows, col, (1998, 3996, 6660), transform='log')
            meds_early = np.median(np.exp(mat_early), axis=0)
            for idx, s in enumerate((1998, 3996, 6660)):
                snap_medians[col][label][s] = float(meds_early[idx])

    # Cross-snapshot rank stability over the 9 standard backbones (BB0..BB8)
    rank_rows: list[dict] = []
    q_ref_vec = np.array([late_q['q_e_arc_it200'][b] for b in BACKBONES], dtype=np.float64)
    qp_ref_vec = np.array([late_q['qp_e_par_it200'][b] for b in BACKBONES], dtype=np.float64)

    for col in late_metrics:
        snaps = ALL_SNAPSHOTS if col in ('raw_e_arc_sel', 'raw_e_par_sel', 'q_e_arc_it25', 'qp_e_par_it25') else LATE_SNAPSHOTS
        mat_ranks = np.array([[snap_medians[col][b][s] for b in BACKBONES] for s in snaps], dtype=np.float64)
        w_all = kendalls_w(mat_ranks)
        late_idx = [snaps.index(s) for s in LATE_SNAPSHOTS]
        w_late = kendalls_w(mat_ranks[late_idx])
        for i, s in enumerate(snaps):
            vec = mat_ranks[i]
            rho_q, p_q = sp_stats.spearmanr(vec, q_ref_vec)
            rho_qp, p_qp = sp_stats.spearmanr(vec, qp_ref_vec)
            rank_rows.append({
                'metric': col,
                'snapshot': s,
                'kendall_w_all_snaps': w_all,
                'kendall_w_late3': w_late,
                'spearman_vs_Q': float(rho_q),
                'p_vs_Q': float(p_q),
                'spearman_vs_Q_param': float(rho_qp),
                'p_vs_Q_param': float(p_qp),
                'top1_backbone': BACKBONES[int(np.argmin(vec))],
                'worst1_backbone': BACKBONES[int(np.argmax(vec))],
            })

    return vol_rows, rank_rows, snap_medians


def analyze_loss_val_correlation(
    snap_losses: dict[str, dict[int, dict[str, float]]],
    snap_medians: dict[str, dict[str, dict[int, float]]],
    eval_data: dict[str, tuple[list[dict], list[dict]]],
) -> list[dict]:
    """Check whether training CFM/erg/total loss predicts VAL performance across backbones & time."""
    rows: list[dict] = []

    # 1. Cross-architecture at each snapshot and at late-3 average (9 standard backbones)
    late_q = {}
    for col in ('q_e_arc_it200', 'qp_e_par_it200', 'raw_e_arc_sel', 'raw_e_par_sel'):
        late_q[col] = {
            b: float(np.median(np.exp(np.mean(
                unit_snapshot_matrix(eval_data[b][0], col, LATE_SNAPSHOTS, 'log')[1], axis=1))))
            for b in BACKBONES
        }

    for loss_key in ('cfm', 'erg', 'loss'):
        # Late-3 average loss vs late-3 Q/Q_param/raw
        x_late = np.array([
            float(np.mean([snap_losses[b][s][loss_key] for s in LATE_SNAPSHOTS]))
            for b in BACKBONES
        ])
        for val_col in ('q_e_arc_it200', 'qp_e_par_it200', 'raw_e_arc_sel', 'raw_e_par_sel'):
            y = np.array([late_q[val_col][b] for b in BACKBONES])
            rho, pval = sp_stats.spearmanr(x_late, y)
            # Also exclude BB7 (outlier MLP) to test discrimination among the top 8
            top8 = [i for i, b in enumerate(BACKBONES) if b != 'BB7']
            rho8, p8 = sp_stats.spearmanr(x_late[top8], y[top8])
            rows.append({
                'scope': 'cross_backbone_late3',
                'label_or_snap': 'late3',
                'loss_key': loss_key,
                'val_metric': val_col,
                'n': 9,
                'spearman_rho': float(rho),
                'p_raw': float(pval),
                'n_no_bb7': 8,
                'spearman_rho_no_bb7': float(rho8),
                'p_raw_no_bb7': float(p8),
            })

        # Per snapshot cross-backbone (1998..13320)
        for s in ALL_SNAPSHOTS:
            x_s = np.array([snap_losses[b][s][loss_key] for b in BACKBONES])
            for val_col in ('raw_e_arc_sel', 'raw_e_par_sel', 'q_e_arc_it25', 'qp_e_par_it25'):
                y_s = np.array([snap_medians[val_col][b][s] for b in BACKBONES])
                rho, pval = sp_stats.spearmanr(x_s, y_s)
                top8 = [i for i, b in enumerate(BACKBONES) if b != 'BB7']
                rho8, p8 = sp_stats.spearmanr(x_s[top8], y_s[top8])
                rows.append({
                    'scope': 'cross_backbone_snap',
                    'label_or_snap': f'u{s}',
                    'loss_key': loss_key,
                    'val_metric': val_col,
                    'n': 9,
                    'spearman_rho': float(rho),
                    'p_raw': float(pval),
                    'n_no_bb7': 8,
                    'spearman_rho_no_bb7': float(rho8),
                    'p_raw_no_bb7': float(p8),
                })

        # Within-backbone across 6 snapshots (does loss decline track VAL decline?)
        for b in BACKBONES:
            x_b = np.array([snap_losses[b][s][loss_key] for s in ALL_SNAPSHOTS])
            for val_col in ('raw_e_arc_sel', 'raw_e_par_sel', 'q_e_arc_it25', 'qp_e_par_it25'):
                y_b = np.array([snap_medians[val_col][b][s] for s in ALL_SNAPSHOTS])
                rho, pval = sp_stats.spearmanr(x_b, y_b)
                rows.append({
                    'scope': 'within_backbone_6snaps',
                    'label_or_snap': b,
                    'loss_key': loss_key,
                    'val_metric': val_col,
                    'n': 6,
                    'spearman_rho': float(rho),
                    'p_raw': float(pval),
                    'n_no_bb7': '',
                    'spearman_rho_no_bb7': '',
                    'p_raw_no_bb7': '',
                })

    return rows


def _unit_derived_late(full_rows: list[dict], fn) -> dict[str, float]:
    """Compute geometric mean over 3 late snapshots (and duplicate shapes) of fn(row) > 0."""
    per_unit_snap: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in full_rows:
        s = int(r['snapshot'])
        if s not in LATE_SNAPSHOTS:
            continue
        val = float(fn(r))
        per_unit_snap[eval_w8.unit_of(r['shape'])][s].append(val)
    out = {}
    for u, smap in sorted(per_unit_snap.items()):
        snap_vals = [float(np.mean(np.log(smap[s]))) for s in LATE_SNAPSHOTS]
        out[u] = float(math.exp(float(np.mean(snap_vals))))
    return out


def _unit_linear_late(full_rows: list[dict], fn) -> dict[str, float]:
    """Compute arithmetic mean over 3 late snapshots (and duplicate shapes) of fn(row)."""
    per_unit_snap: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in full_rows:
        s = int(r['snapshot'])
        if s not in LATE_SNAPSHOTS:
            continue
        per_unit_snap[eval_w8.unit_of(r['shape'])][s].append(float(fn(r)))
    out = {}
    for u, smap in sorted(per_unit_snap.items()):
        snap_vals = [float(np.mean(smap[s])) for s in LATE_SNAPSHOTS]
        out[u] = float(np.mean(snap_vals))
    return out


def _boot_median_ci(values: np.ndarray, seed: int = 20261224, n_boot: int = 10000) -> tuple[float, float, float]:
    """Vectorized percentile bootstrap CI for median over independent units (matches stats.cluster_bootstrap_ci)."""
    v = np.asarray(values, dtype=np.float64)
    k = v.size
    med = float(np.median(v))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    reps = np.median(v[idx], axis=1)
    lo, hi = np.quantile(reps, [0.025, 0.975])
    return med, float(lo), float(hi)


def _paired_ratio_stats(
    vals_a: dict[str, float],
    vals_b: dict[str, float],
    seed: int = 20261224,
) -> dict[str, float]:
    units = sorted(set(vals_a) & set(vals_b))
    log_diff = np.array([math.log(vals_a[u] / vals_b[u]) for u in units], dtype=np.float64)
    med, lo, hi = _boot_median_ci(log_diff, seed=seed)
    # Round to 12 decimals for exact tie handling in Wilcoxon (as in #109)
    w_res = rstats.wilcoxon_units(np.round(log_diff, 12))
    return {
        'ratio_vs_bb0': math.exp(med),
        'ratio_ci_lo': math.exp(lo),
        'ratio_ci_hi': math.exp(hi),
        'p_raw_vs_bb0': float(w_res['p']),
        'wins_vs_bb0': int(np.sum(log_diff < 0.0)),
        'n_units': len(units),
    }


def analyze_inductive_bias_and_families(
    eval_data: dict[str, tuple[list[dict], list[dict]]],
) -> tuple[list[dict], list[dict]]:
    """Compute metric asymmetry, P12 physical smoothness, pool gains, and shape-family profiles."""
    # Derived positive metrics per row
    derived_specs = {
        'Q_arclen': lambda r: float(r['q_e_arc_it200']),
        'Q_param': lambda r: float(r['qp_e_par_it200']),
        'raw_e_arc_sel': lambda r: float(r['raw_e_arc_sel']),
        'raw_e_par_sel': lambda r: float(r['raw_e_par_sel']),
        'raw_par_to_arc': lambda r: float(r['raw_e_par_sel']) / float(r['raw_e_arc_sel']),
        'sel_cross_par_penalty': lambda r: float(r['raw_e_par_at_arc']) / float(r['raw_e_par_sel']),
        'sel_cross_arc_penalty': lambda r: float(r['raw_e_arc_at_par']) / float(r['raw_e_arc_sel']),
        'q_cross_par_penalty': lambda r: float(r['q_e_par_it200']) / float(r['qp_e_par_it200']),
        'qp_cross_arc_penalty': lambda r: float(r['qp_e_arc_it200']) / float(r['q_e_arc_it200']),
        'pool_sel_gain_arc': lambda r: float(r['raw_e_arc_best']) / float(r['raw_e_arc_median']),
        'pool_sel_gain_par': lambda r: float(r['raw_e_par_best']) / float(r['raw_e_par_median']),
        'refine_gain_arc': lambda r: float(r['q_e_arc_it200']) / float(r['raw_e_arc_sel']),
        'refine_gain_par': lambda r: float(r['qp_e_par_it200']) / float(r['raw_e_par_sel']),
        'late_vs_early_sel': lambda r: float(r['bom16_e_arc_it200']) / float(r['q_e_arc_it200']),
        'diversity': lambda r: float(r['diversity']),
        'raw_len_sel': lambda r: float(r['raw_len_sel']),
        'q_len_it200': lambda r: float(r['q_len_it200']),
        'len_growth_it200': lambda r: float(r['q_len_it200']) / float(r['raw_len_sel']),
        'raw_acc_phys': lambda r: float(r['raw_acc_constant']) / (float(r['raw_len_sel']) ** 2),
        'q_acc_phys': lambda r: float(r['q_acc_constant']) / (float(r['q_len_it200']) ** 2),
        'acc_phys_ratio': lambda r: (float(r['q_acc_constant']) / (float(r['q_len_it200']) ** 2))
                                    / (float(r['raw_acc_constant']) / (float(r['raw_len_sel']) ** 2)),
        'raw_jerk_phys': lambda r: float(r['raw_jerk_constant']) / (float(r['raw_len_sel']) ** 3),
        'q_jerk_phys': lambda r: float(r['q_jerk_constant']) / (float(r['q_len_it200']) ** 3),
        'jerk_phys_ratio': lambda r: (float(r['q_jerk_constant']) / (float(r['q_len_it200']) ** 3))
                                     / (float(r['raw_jerk_constant']) / (float(r['raw_len_sel']) ** 3)),
        'speed_nonunif_jerk': lambda r: float(r['raw_jerk_param']) / float(r['raw_jerk_constant']),
        'speed_nonunif_acc': lambda r: float(r['raw_acc_param']) / float(r['raw_acc_constant']),
        'raw_curvature_p95': lambda r: float(r['raw_curvature_p95']),
        'q_curvature_p95': lambda r: float(r['q_curvature_p95']),
        'curv_ratio': lambda r: float(r['q_curvature_p95']) / float(r['raw_curvature_p95']),
    }

    per_run_unit: dict[str, dict[str, dict[str, float]]] = {}
    for label, (full_rows, _) in eval_data.items():
        per_run_unit[label] = {
            mname: _unit_derived_late(full_rows, fn)
            for mname, fn in derived_specs.items()
        }
        per_run_unit[label]['boundary_frac_sel'] = _unit_linear_late(
            full_rows, lambda r: float(r['boundary_frac_sel']))

    bias_rows: list[dict] = []
    bb0_cache = per_run_unit['BB0']
    for label in eval_data:
        for mname in derived_specs:
            vals = per_run_unit[label][mname]
            arr = np.array([vals[u] for u in sorted(vals)], dtype=np.float64)
            med, lo, hi = _boot_median_ci(arr)
            row = {
                'label': label,
                'arch_group': ARCH_GROUP[label],
                'metric': mname,
                'median': med,
                'ci_lo': lo,
                'ci_hi': hi,
            }
            if label == 'BB0':
                row.update({
                    'ratio_vs_bb0': 1.0,
                    'ratio_ci_lo': 1.0,
                    'ratio_ci_hi': 1.0,
                    'p_raw_vs_bb0': 1.0,
                    'wins_vs_bb0': 0,
                    'n_units': len(vals),
                })
            else:
                row.update(_paired_ratio_stats(vals, bb0_cache[mname]))
            bias_rows.append(row)

        # Linear boundary fraction summary
        bf = per_run_unit[label]['boundary_frac_sel']
        bf_arr = np.array([bf[u] for u in sorted(bf)], dtype=np.float64)
        bias_rows.append({
            'label': label,
            'arch_group': ARCH_GROUP[label],
            'metric': 'boundary_frac_sel_mean',
            'median': float(np.mean(bf_arr)),
            'ci_lo': float(np.min(bf_arr)),
            'ci_hi': float(np.max(bf_arr)),
            'ratio_vs_bb0': float(np.mean(bf_arr > 0.0)),  # fraction of units with any boundary contact
            'ratio_ci_lo': float('nan'),
            'ratio_ci_hi': float('nan'),
            'p_raw_vs_bb0': float('nan'),
            'wins_vs_bb0': int(np.sum(bf_arr == 0.0)),
            'n_units': len(bf_arr),
        })

    # Shape-family profiles (glyph n=7, gmm n=6, ana_poly n=7, organic n=4)
    fam_rows: list[dict] = []
    fam_metrics = ('Q_arclen', 'Q_param', 'raw_e_arc_sel', 'raw_e_par_sel')
    units_by_fam: dict[str, list[str]] = defaultdict(list)
    for u in sorted(bb0_cache['Q_arclen']):
        units_by_fam[aff.shape_family(u)].append(u)

    for fam in aff.FAMILIES:
        f_units = units_by_fam[fam]
        for label in eval_data:
            for mname in fam_metrics:
                vals_a = {u: per_run_unit[label][mname][u] for u in f_units}
                vals_b = {u: bb0_cache[mname][u] for u in f_units}
                arr = np.array([vals_a[u] for u in f_units], dtype=np.float64)
                med, lo, hi = _boot_median_ci(arr)
                row = {
                    'family': fam,
                    'n_units': len(f_units),
                    'small_n': len(f_units) <= 10,
                    'label': label,
                    'arch_group': ARCH_GROUP[label],
                    'metric': mname,
                    'median': med,
                    'ci_lo': lo,
                    'ci_hi': hi,
                }
                if label == 'BB0':
                    row.update({
                        'ratio_vs_bb0': 1.0,
                        'ratio_ci_lo': 1.0,
                        'ratio_ci_hi': 1.0,
                        'wins_vs_bb0': 0,
                    })
                else:
                    pr = _paired_ratio_stats(vals_a, vals_b)
                    row.update({
                        'ratio_vs_bb0': pr['ratio_vs_bb0'],
                        'ratio_ci_lo': pr['ratio_ci_lo'],
                        'ratio_ci_hi': pr['ratio_ci_hi'],
                        'wins_vs_bb0': pr['wins_vs_bb0'],
                    })
                fam_rows.append(row)

    return bias_rows, fam_rows


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(path, 'w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def make_diagnostic_figure(
    out_path: pathlib.Path,
    epoch_rows: list[dict],
    bias_rows: list[dict],
    vol_rows: list[dict],
    run_dirs: dict[str, pathlib.Path],
) -> None:
    """Create a 2x2 publication-style diagnostic figure following CLAUDE.md aesthetics."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'axes.edgecolor': '#CCCCCC',
        'axes.labelcolor': '#1A1A2E',
        'xtick.color': '#555555',
        'ytick.color': '#555555',
        'text.color': '#1A1A2E',
        'font.size': 9.5,
    })

    colors = {
        'BB0': '#1565C0',      # deep blue (baseline DiT-12)
        'BB1': '#D84315',      # burnt orange (old U-Net)
        'BB2': '#00C853',      # bright green (unet2, frozen R)
        'BB3': '#1E88E5',      # light blue (DiT-6)
        'BB4': '#3949AB',      # indigo (U-ViT)
        'BB5': '#6A1B9A',      # purple (MM-DiT)
        'BB6': '#00897B',      # teal (Perceiver)
        'BB7': '#757575',      # grey (MLP)
        'BB7_lr3e-5': '#BDBDBD',
        'BB8': '#F9A825',      # amber (SSM)
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.6), dpi=170)
    for ax in axes.flat:
        ax.grid(True, color='#CCCCCC', alpha=0.35, linewidth=0.7)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)

    # Panel A: Training CFM & Ergodic loss trajectories over epochs 1..20
    ax = axes[0, 0]
    by_lbl_ep: dict[str, list[dict]] = defaultdict(list)
    for r in epoch_rows:
        by_lbl_ep[r['label']].append(r)
    for lbl in list(BACKBONES) + (['BB7_lr3e-5'] if 'BB7_lr3e-5' in by_lbl_ep else []):
        pts = sorted(by_lbl_ep[lbl], key=lambda x: x['epoch'])
        xs = [p['step_end'] / 1000.0 for p in pts]
        ys = [p['cfm_mean'] for p in pts]
        ls = '--' if lbl in ('BB1', 'BB2', 'BB7_lr3e-5') else '-'
        lw = 2.2 if lbl in ('BB0', 'BB1', 'BB2', 'BB7') else 1.3
        ax.plot(xs, ys, label=lbl, color=colors[lbl], linestyle=ls, linewidth=lw, alpha=0.9)
    ax.set_xlabel('Training updates (thousands)')
    ax.set_ylabel('Epoch mean CFM loss')
    ax.set_title('A. Training CFM Loss Trajectories (13 320 updates)')
    ax.set_ylim(0.28, 0.78)
    ax.legend(ncol=2, fontsize=7.5, frameon=True, facecolor='white', framealpha=0.85, loc='upper right')

    # Panel B: Paired ratio to BB0 on Q (E_arclen) vs Q_param (E_param)
    ax = axes[0, 1]
    bias_idx = {(r['label'], r['metric']): r for r in bias_rows}
    ax.axvline(1.0, color='#888888', linestyle=':', linewidth=1.0)
    ax.axhline(1.0, color='#888888', linestyle=':', linewidth=1.0)
    ax.axvspan(0.95, 1.05, color='#00C853', alpha=0.07, label='±5% Q band')
    for lbl in BACKBONES:
        qa = bias_idx[(lbl, 'Q_arclen')]
        qp = bias_idx[(lbl, 'Q_param')]
        x, y = qa['ratio_vs_bb0'], qp['ratio_vs_bb0']
        xerr = [[x - qa['ratio_ci_lo']], [qa['ratio_ci_hi'] - x]]
        yerr = [[y - qp['ratio_ci_lo']], [qp['ratio_ci_hi'] - y]]
        marker = 's' if ARCH_GROUP[lbl] == 'unet' else ('^' if lbl == 'BB7' else 'o')
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt=marker, color=colors[lbl],
                    markersize=7.5, elinewidth=1.1, capsize=2.5, alpha=0.9)
        dx, dy = (0.010, 0.014)
        if lbl == 'BB0':
            dx, dy = (-0.040, -0.042)
        elif lbl == 'BB1':
            dx, dy = (-0.052, 0.016)
        elif lbl == 'BB2':
            dx, dy = (-0.048, 0.022)
        elif lbl == 'BB3':
            dx, dy = (0.014, 0.022)
        elif lbl == 'BB4':
            dx, dy = (0.016, -0.032)
        elif lbl == 'BB5':
            dx, dy = (0.014, -0.002)
        elif lbl == 'BB6':
            dx, dy = (0.014, -0.042)
        elif lbl == 'BB7':
            dx, dy = (0.014, 0.018)
        elif lbl == 'BB8':
            dx, dy = (-0.048, 0.020)
        ax.annotate(lbl, (x, y), xytext=(x + dx, y + dy), fontsize=8.5,
                    fontweight='bold' if lbl in ('BB0', 'BB1', 'BB2', 'BB6') else 'normal',
                    color=colors[lbl])
    ax.set_xlabel('Paired ratio to BB0 on Q (E_arclen, <1 better)')
    ax.set_ylabel('Paired ratio to BB0 on Q_param (E_param, <1 better)')
    ax.set_title('B. Metric Asymmetry: 1D U-Nets Lose Specifically on Q_param')
    ax.set_xlim(0.84, 1.46)
    ax.set_ylim(0.88, 1.70)

    # Panel C: Snapshot-to-snapshot volatility (u9990 -> u11655 -> u13320) & within-unit SD
    ax = axes[1, 0]
    vol_q = {r['label']: r for r in vol_rows if r['metric'] == 'q_e_arc_it200'}
    snap_x = [9.990, 11.655, 13.320]
    for lbl in BACKBONES:
        r = vol_q[lbl]
        ys = [r['u9990_median'], r['u11655_median'], r['u13320_median']]
        ls = '--' if lbl in ('BB1', 'BB2') else '-'
        lw = 2.3 if lbl in ('BB0', 'BB1', 'BB2', 'BB4') else 1.3
        ax.plot(snap_x, ys, marker='o', markersize=5.0, label=f"{lbl} (1-snap SD ×{r['within_factor_1snap']:.2f})",
                color=colors[lbl], linestyle=ls, linewidth=lw, alpha=0.9)
    ax.set_xticks(snap_x)
    ax.set_xticklabels(['9 990', '11 655', '13 320'])
    ax.set_ylim(0.086, 0.156)
    ax.set_xlabel('Late screening snapshot (updates)')
    ax.set_ylabel('VAL median E_arclen after Adam 200')
    ax.set_title('C. Late-Snapshot Volatility (3-Snap Q Cuts Noise SD by 42.3%)')
    ax.legend(ncol=3, fontsize=6.7, frameon=True, facecolor='white', framealpha=0.9, loc='upper center')

    # Panel D: Cost-Quality Pareto frontier (warm inference ms vs Q, size ~ params)
    ax = axes[1, 1]
    pts_pareto = []
    for lbl in BACKBONES:
        info = wss.train_info(run_dirs[lbl])
        ms = float(info.get('infer_ms_median', float('nan')))
        params_m = float(info.get('params', 0)) / 1e6
        qv = float(vol_q[lbl]['q_3snap_median'])
        pts_pareto.append((ms, qv, params_m, lbl))
        marker = 's' if ARCH_GROUP[lbl] == 'unet' else ('^' if lbl == 'BB7' else 'o')
        ax.scatter(ms, qv, s=max(45.0, params_m * 4.5), color=colors[lbl], marker=marker,
                   edgecolors='#1A1A2E', linewidths=0.8, alpha=0.9, zorder=4)
        offset = (8, 5)
        if lbl == 'BB0':
            offset = (-36, 12)
        elif lbl == 'BB6':
            offset = (8, -2)
        elif lbl == 'BB3':
            offset = (8, 4)
        elif lbl == 'BB4':
            offset = (8, -11)
        elif lbl == 'BB1':
            offset = (-42, 13)
        elif lbl == 'BB8':
            offset = (-44, -15)
        ax.annotate(f'{lbl} ({params_m:.0f}M)', (ms, qv), xytext=offset,
                    textcoords='offset points', fontsize=8.0,
                    fontweight='bold' if lbl in ('BB0', 'BB2', 'BB7') else 'normal',
                    color=colors[lbl])

    # Compute Pareto-optimal frontier (minimize ms and minimize Q)
    pts_sorted = sorted(pts_pareto, key=lambda t: t[0])
    frontier = []
    best_q = float('inf')
    for ms, qv, pm, lbl in pts_sorted:
        if qv < best_q - 1e-12:
            frontier.append((ms, qv, lbl))
            best_q = qv
    ax.plot([p[0] for p in frontier], [p[1] for p in frontier],
            color='#1A1A2E', linestyle='--', linewidth=1.4, alpha=0.75, zorder=3,
            label='Pareto frontier (' + ' → '.join(p[2] for p in frontier) + ')')
    ax.axhline(min(p[1] for p in pts_pareto) * 1.05, color='#00C853', linestyle=':',
               linewidth=1.1, label='5% tie threshold (0.1068)')
    ax.set_xscale('log')
    ax.set_xlabel('Warm GPU inference latency for 16 paths (ms, log scale)')
    ax.set_ylabel('Screening metric Q (E_arclen, 3-snap geom. mean)')
    ax.set_title('D. Cost–Quality Pareto Frontier (Bubble Size ∝ Parameters)')
    ax.legend(fontsize=7.8, frameon=True, facecolor='white', framealpha=0.85, loc='upper right')

    fig.suptitle('W8 Backbone Screening Diagnostics (BB0–BB8, Seed 42, 24 Merged VAL Densities)',
                 fontsize=12.0, fontweight='bold', y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, facecolor='white')
    plt.close(fig)


def run_all(out_dir: pathlib.Path,
            w8_dir: pathlib.Path = RUNS_W8,
            rescue_dir: pathlib.Path = RUNS_RESCUE,
            make_plot: bool = True) -> dict:
    run_dirs = discover_run_dirs(w8_dir, rescue_dir)
    eval_data = {lbl: load_eval_rows(rdir) for lbl, rdir in run_dirs.items()}

    train_summary, epoch_rows, snap_losses = summarize_training_dynamics(run_dirs)
    vol_rows, rank_rows, snap_medians = analyze_volatility_and_ranks(eval_data)
    corr_rows = analyze_loss_val_correlation(snap_losses, snap_medians, eval_data)
    bias_rows, fam_rows = analyze_inductive_bias_and_families(eval_data)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / 'w8_train_dynamics.csv', train_summary)
    write_csv(out_dir / 'w8_train_epochs.csv', epoch_rows)
    write_csv(out_dir / 'w8_snapshot_volatility.csv', vol_rows)
    write_csv(out_dir / 'w8_rank_stability.csv', rank_rows)
    write_csv(out_dir / 'w8_loss_val_correlation.csv', corr_rows)
    write_csv(out_dir / 'w8_inductive_bias.csv', bias_rows)
    write_csv(out_dir / 'w8_family_profiles.csv', fam_rows)

    if make_plot:
        make_diagnostic_figure(
            out_dir / 'fig_w8_backbone_diagnostics.png',
            epoch_rows, bias_rows, vol_rows, run_dirs,
        )

    # Cross-check reproduced Q values against eval_w8.q_value
    q_check = {}
    for b in BACKBONES:
        full_rows = eval_data[b][0]
        qv_map = eval_w8.q_value(full_rows)
        assert len(qv_map) == 1, f'Expected single key for {b}, got {list(qv_map)}'
        ref_q = next(iter(qv_map.values()))['q']
        our_q = next(r['q_3snap_median'] for r in vol_rows
                     if r['label'] == b and r['metric'] == 'q_e_arc_it200')
        q_check[b] = abs(ref_q - our_q)

    diag = {
        'n_runs': len(run_dirs),
        'runs': list(run_dirs.keys()),
        'max_abs_q_diff_vs_eval_w8': max(q_check.values()),
        'q_diffs': q_check,
        'median_within_factor_1snap_Q': float(np.median([
            r['within_factor_1snap'] for r in vol_rows
            if r['label'] in BACKBONES and r['metric'] == 'q_e_arc_it200'
        ])),
        'median_within_factor_3snap_Q': float(np.median([
            r['within_factor_ksnap'] for r in vol_rows
            if r['label'] in BACKBONES and r['metric'] == 'q_e_arc_it200'
        ])),
        'median_mean_se_reduction_Q': float(np.median([
            r['mean_se_reduction'] for r in vol_rows
            if r['label'] in BACKBONES and r['metric'] == 'q_e_arc_it200'
        ])),
    }
    (out_dir / 'diagnostics.json').write_text(
        json.dumps(diag, indent=2, sort_keys=True), encoding='utf-8')
    return diag


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument('--w8_dir', type=pathlib.Path, default=RUNS_W8)
    ap.add_argument('--rescue_dir', type=pathlib.Path, default=RUNS_RESCUE)
    ap.add_argument('--no_plot', action='store_true')
    args = ap.parse_args()
    diag = run_all(args.out, args.w8_dir, args.rescue_dir, make_plot=not args.no_plot)
    print(json.dumps(diag, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
