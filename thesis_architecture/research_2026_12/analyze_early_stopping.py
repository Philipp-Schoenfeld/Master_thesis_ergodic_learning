"""Offline audit of W6 Reserve #4: adaptive early-stopping refinement schedules.

Evaluates the reserve hypothesis documented in ``03_related_work.md`` §6.6
("Adam stops when E_arclen drops by < 1 % over 5 iterations; <= 5 % quality loss
at <= 60 % of iterations vs. fixed K = 100") strictly read-only on the stored
RQ2 curves (E2.1 VAL, E2.5 CONF25, E2.1-T / E2.5-T TSVEC controls) and measured
E2.2T wall-clock timings, plus a 5-shape exact-5-iteration CPU verification run.

Read-only on all run folders; modifies no locked or fingerprinted files.

    .venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_early_stopping.py all
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon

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

from research_2026_12.analyze_e27 import density  # noqa: E402
from research_2026_12.stats import holm, paired_unit_differences, wilcoxon_units  # noqa: E402

DEFAULT_BASE = _REPO_ROOT / 'Kontext' / '2026-12-19_autonome_forschung'
DEFAULT_OUT = DEFAULT_BASE / 'e2_early_stopping'

EQ_MARGIN = math.log(1.05)
ITER_FRAC_TARGET = 0.60
DEFAULT_TAUS = (0.005, 0.01, 0.02, 0.05)
DENSE5_SHAPES = (
    'A',
    'rand_gmm_complex_30',
    'rand_ana_poly_10',
    'rand_ana_poly_complex_30',
    'organic_30',
)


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


def _boot_ci_mean(vals: np.ndarray, seed: int = 0, n_boot: int = 10_000,
                  alpha: float = 0.10) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float('nan'), float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[picks], axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(np.mean(arr)), float(lo), float(hi)


def _one_sided_wilcoxon(d: np.ndarray, alternative: str) -> float:
    """One-sided exact Wilcoxon signed-rank p-value handling all-zero differences safely."""
    arr = np.asarray(d, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    nz = arr[arr != 0.0]
    if nz.size == 0:
        return 1.0
    res = wilcoxon(nz, alternative=alternative, zero_method='wilcox', method='auto')
    return float(res.pvalue)


def tost_wilcoxon(d: np.ndarray, margin: float = EQ_MARGIN) -> Dict[str, float]:
    """Two-one-sided Wilcoxon test for |median(d)| < margin (equivalence)."""
    arr = np.asarray(d, dtype=np.float64)
    p_upper = _one_sided_wilcoxon(arr - margin, alternative='less')
    p_lower = _one_sided_wilcoxon(arr + margin, alternative='greater')
    return dict(p_upper=p_upper, p_lower=p_lower, p_tost=max(p_upper, p_lower))


def per5_drop_rate(e_prev: float, e_curr: float, dk: int) -> float:
    """Geometric per-5-iteration relative energy reduction over interval dk > 0.

    Matches ``1 - e_curr / e_prev`` identically when ``dk == 5`` and equals the
    constant per-5-iteration drop rate that yields ``e_curr / e_prev`` over ``dk``
    iterations. Negative values indicate an energy increase (divergence).
    """
    if dk <= 0:
        raise ValueError(f'dk must be positive, got {dk}')
    if e_prev <= 0.0 or e_curr <= 0.0 or not (math.isfinite(e_prev) and math.isfinite(e_curr)):
        return float('nan')
    ratio = e_curr / e_prev
    return 1.0 - (ratio ** (5.0 / float(dk)))


def apply_stopping_rule(
    steps: Sequence[int],
    e_mon: Sequence[float],
    cap: int,
    rule: str,
    tau: float = 0.01,
) -> Tuple[int, int, bool]:
    """Apply an offline stopping rule to a single (steps, e_mon) curve up to ``cap``.

    Parameters
    ----------
    steps:
        Strictly increasing sequence of recorded iteration checkpoints starting at 0.
    e_mon:
        Monitored energy values (typically ``E_arclen``) at each checkpoint.
    cap:
        Maximum iteration budget ``K_cap`` (must appear in ``steps``).
    rule:
        - ``'rate5'``: stop at first ``K_i <= cap`` with ``per5_drop_rate < tau``;
          returns ``(K_stop, K_eval, triggered)`` where ``K_eval == K_stop``.
        - ``'rate5_best'``: same stopping trigger, but returns the best-so-far
          checkpoint ``<= K_stop`` as ``K_eval`` (zero extra solver cost).
        - ``'interval'``: stop at first ``K_i <= cap`` with ``1 - E_i/E_{i-1} < tau``.
        - ``'monotone'``: stop at first ``K_i <= cap`` where ``E_i > E_{i-1}`` and
          return best-so-far ``K_eval`` (guards against late divergence such as
          TSVEC beta=1).
    tau:
        Relative drop threshold (ignored by ``'monotone'``).

    Returns
    -------
    (k_stop, k_eval, triggered):
        ``k_stop`` is the iteration where optimization terminates (determines cost),
        ``k_eval`` is the checkpoint evaluated as the output (equals ``k_stop`` unless
        a best-so-far rule rolls back to an earlier checkpoint), and ``triggered`` is
        True if stopping occurred strictly before ``cap`` (or at ``cap`` via rule).
    """
    pts = [(int(k), float(e)) for k, e in zip(steps, e_mon) if int(k) <= int(cap)]
    if not pts or pts[0][0] != 0 or pts[-1][0] != int(cap):
        raise ValueError(f'curve must start at 0 and include cap={cap}; got {[k for k, _ in pts]}')

    best_k, best_e = pts[0]
    for i in range(1, len(pts)):
        k_prev, e_prev = pts[i - 1]
        k_curr, e_curr = pts[i]
        dk = k_curr - k_prev
        if rule in ('rate5', 'rate5_best'):
            drop = per5_drop_rate(e_prev, e_curr, dk)
            fire = (not math.isfinite(drop)) or (drop < tau)
        elif rule == 'interval':
            drop = 1.0 - (e_curr / e_prev) if e_prev > 0 else float('nan')
            fire = (not math.isfinite(drop)) or (drop < tau)
        elif rule == 'monotone':
            fire = e_curr > e_prev
        else:
            raise ValueError(f'unknown stopping rule {rule!r}')

        if e_curr < best_e:
            best_k, best_e = k_curr, e_curr

        if fire:
            if rule in ('rate5_best', 'monotone'):
                return k_curr, best_k, True
            return k_curr, k_curr, True

    if rule in ('rate5_best', 'monotone'):
        return int(cap), best_k, False
    return int(cap), int(cap), False


def load_curves_by_trajectory(curves_csv: Path) -> Dict[Tuple[str, int, str, int, str], Dict[int, dict]]:
    """Group ``curves.csv`` into per-trajectory maps ``iter -> row`` (layout='none').

    Keys are ``(shape, seed, method, pool, solver)``. The S1 raw row (``solver='none'``,
    ``iterations=0``) is attached as iteration ``0`` to every solver present for the
    same ``(shape, seed, method, pool)``.
    """
    raw_s1: Dict[Tuple[str, int, str, int], dict] = {}
    s3_rows: Dict[Tuple[str, int, str, int, str], Dict[int, dict]] = defaultdict(dict)
    for r in _read_csv(curves_csv):
        if r.get('layout', 'none') != 'none':
            continue
        shape = r['shape']
        seed = int(r['seed'])
        method = r['method']
        pool = int(r['pool'])
        stage = r['stage']
        solver = r['solver']
        it = int(r['iterations'])
        if stage == 'S1' and solver == 'none' and it == 0:
            raw_s1[(shape, seed, method, pool)] = r
        elif stage == 'S3':
            s3_rows[(shape, seed, method, pool, solver)][it] = r

    out: Dict[Tuple[str, int, str, int, str], Dict[int, dict]] = {}
    for key, it_map in s3_rows.items():
        shape, seed, method, pool, solver = key
        base = raw_s1.get((shape, seed, method, pool))
        if base is None:
            raise ValueError(f'missing S1 raw row for {key} in {curves_csv}')
        merged = dict(it_map)
        merged[0] = base
        out[key] = merged
    return out


def load_e22t_timing_medians(timing_csv: Path) -> Dict[Tuple[str, int, str], Dict[int, float]]:
    """Return ``(method, pool, solver) -> {budget: median_seconds}`` from E2.2T."""
    grouped: Dict[Tuple[str, int, str, int], List[float]] = defaultdict(list)
    for r in _read_csv(timing_csv):
        if r.get('layout', 'none') != 'none':
            continue
        method = r['method']
        pool = int(r['pool'])
        solver = r['solver']
        it = int(r['iterations'])
        t = float(r['measured_seconds'])
        grouped[(method, pool, solver, it)].append(t)

    # First median over repeats/shapes per (method, pool, solver, it)
    out: Dict[Tuple[str, int, str], Dict[int, float]] = defaultdict(dict)
    for (method, pool, solver, it), vals in grouped.items():
        out[(method, pool, solver)][it] = float(np.median(vals))
    return out


def estimate_wall_seconds(time_map: Dict[int, float] | None, k: int) -> float:
    """Piecewise-linear wall-clock estimate at iteration ``k`` from measured E2.2T budgets."""
    if not time_map:
        return float('nan')
    pts = sorted(time_map.items())
    if k in time_map:
        return float(time_map[k])
    if k < pts[0][0]:
        return float(pts[0][1])
    for (k0, t0), (k1, t1) in zip(pts[:-1], pts[1:]):
        if k0 <= k <= k1:
            frac = (k - k0) / float(k1 - k0)
            return float(t0 + frac * (t1 - t0))
    # Extrapolate above max measured budget (500 -> 1000) using last measured segment
    (k0, t0), (k1, t1) = pts[-2], pts[-1]
    slope = (t1 - t0) / float(k1 - k0)
    return float(t1 + slope * (k - k1))


def _unit_key(shape: str, seed: int, merge_val_dup: bool) -> Tuple[str, str, int]:
    unit = density(shape) if merge_val_dup else shape
    return unit, shape, seed


def aggregate_by_unit(vals: Dict[Tuple[str, str, int], float]) -> Tuple[List[str], np.ndarray]:
    """Average within shape across seeds, then equally across duplicate shapes per base density."""
    by_unit_shape: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for (u, s, _seed), v in vals.items():
        by_unit_shape[u][s].append(float(v))
    units = sorted(by_unit_shape)
    out = []
    for u in units:
        shape_means = [float(np.mean(vs)) for vs in by_unit_shape[u].values()]
        out.append(float(np.mean(shape_means)))
    return units, np.asarray(out, dtype=np.float64)


def evaluate_panel_rule(
    trajs: Dict[Tuple[str, int, str, int, str], Dict[int, dict]],
    panel: str,
    solver_label: str,
    solver_key: str,
    pool: int,
    cap: int,
    rule: str,
    tau: float,
    merge_val_dup: bool,
    timing_medians: Dict[Tuple[str, int, str], Dict[int, float]],
    methods_filter: Sequence[str] | None = None,
) -> Tuple[List[dict], Dict[str, Dict[Tuple[str, str, int], dict]]]:
    """Evaluate one stopping rule across all methods in a panel for a fixed solver/pool/cap."""
    by_method: Dict[str, List[Tuple[str, int, Dict[int, dict]]]] = defaultdict(list)
    for (shape, seed, method, p, solv), it_map in trajs.items():
        if p != pool or solv != solver_key:
            continue
        if methods_filter is not None and method not in methods_filter:
            continue
        by_method[method].append((shape, seed, it_map))

    summary_rows: List[dict] = []
    per_cell_out: Dict[str, Dict[Tuple[str, str, int], dict]] = {}

    for method in sorted(by_method):
        entries = by_method[method]
        t_solver_key = 'tsvec' if solver_key == 'tsvec' else solver_key
        t_map = timing_medians.get((method, pool, t_solver_key))
        t_cap = estimate_wall_seconds(t_map, cap)

        log_r_arc: Dict[Tuple[str, str, int], float] = {}
        log_r_par: Dict[Tuple[str, str, int], float] = {}
        k_stop_map: Dict[Tuple[str, str, int], float] = {}
        k_eval_map: Dict[Tuple[str, str, int], float] = {}
        k_frac_map: Dict[Tuple[str, str, int], float] = {}
        t_frac_map: Dict[Tuple[str, str, int], float] = {}
        trig_count = 0
        better_count = 0
        eq5_count = 0
        cell_records: Dict[Tuple[str, str, int], dict] = {}

        for shape, seed, it_map in entries:
            steps = sorted(it_map.keys())
            if cap not in it_map:
                continue
            e_mon = [float(it_map[k]['E_arclen']) for k in steps]
            k_stop, k_eval, triggered = apply_stopping_rule(steps, e_mon, cap=cap, rule=rule, tau=tau)
            row_eval = it_map[k_eval]
            row_cap = it_map[cap]
            e_arc_eval = float(row_eval['E_arclen'])
            e_arc_cap = float(row_cap['E_arclen'])
            e_par_eval = float(row_eval['E_param'])
            e_par_cap = float(row_cap['E_param'])
            lr_arc = math.log(e_arc_eval / e_arc_cap)
            lr_par = math.log(e_par_eval / e_par_cap)

            uk = _unit_key(shape, seed, merge_val_dup)
            log_r_arc[uk] = lr_arc
            log_r_par[uk] = lr_par
            k_stop_map[uk] = float(k_stop)
            k_eval_map[uk] = float(k_eval)
            k_frac_map[uk] = float(k_stop) / float(cap)
            t_stop = estimate_wall_seconds(t_map, k_stop)
            t_frac = (t_stop / t_cap) if (math.isfinite(t_stop) and math.isfinite(t_cap) and t_cap > 0) else float('nan')
            t_frac_map[uk] = t_frac

            if triggered:
                trig_count += 1
            if e_arc_eval < e_arc_cap:
                better_count += 1
            if abs(lr_arc) <= EQ_MARGIN:
                eq5_count += 1
            cell_records[uk] = dict(
                k_stop=k_stop,
                k_eval=k_eval,
                k_frac=float(k_stop) / float(cap),
                t_stop=t_stop,
                t_cap=t_cap,
                t_frac=t_frac,
                e_arc_eval=e_arc_eval,
                e_arc_cap=e_arc_cap,
                log_r_arc=lr_arc,
                log_r_par=lr_par,
            )

        if not log_r_arc:
            continue
        per_cell_out[method] = cell_records
        units, u_lr_arc = aggregate_by_unit(log_r_arc)
        _, u_lr_par = aggregate_by_unit(log_r_par)
        _, u_k_stop = aggregate_by_unit(k_stop_map)
        _, u_k_eval = aggregate_by_unit(k_eval_map)
        _, u_k_frac = aggregate_by_unit(k_frac_map)
        _, u_t_frac = aggregate_by_unit(t_frac_map)

        med_lr, lo_lr, hi_lr = _boot_ci_median(u_lr_arc, seed=11)
        mean_lr, mlo90_lr, mhi90_lr = _boot_ci_mean(u_lr_arc, seed=12, alpha=0.10)
        med_par, lo_par, hi_par = _boot_ci_median(u_lr_par, seed=13)
        med_ks, lo_ks, hi_ks = _boot_ci_median(u_k_stop, seed=14)
        med_kf, lo_kf, hi_kf = _boot_ci_median(u_k_frac, seed=15)
        med_tf, lo_tf, hi_tf = _boot_ci_median(u_t_frac, seed=16)

        tost = tost_wilcoxon(u_lr_arc, margin=EQ_MARGIN)
        w_two = wilcoxon_units(u_lr_arc)
        # Acceptance of Reserve #4 hypothesis: TOST p < 0.05 AND mean iteration fraction <= 0.60
        accept_r4 = bool(tost['p_tost'] < 0.05 and float(np.mean(u_k_frac)) <= ITER_FRAC_TARGET)

        summary_rows.append(dict(
            panel=panel,
            solver=solver_label,
            pool=pool,
            cap=cap,
            rule=rule,
            tau=tau,
            method=method,
            n_units=len(units),
            n_cells=len(log_r_arc),
            triggered_frac=trig_count / float(len(log_r_arc)),
            within_5pct_cell_frac=eq5_count / float(len(log_r_arc)),
            better_than_cap_cell_frac=better_count / float(len(log_r_arc)),
            k_stop_median=med_ks,
            k_stop_ci_lo=lo_ks,
            k_stop_ci_hi=hi_ks,
            k_stop_mean=float(np.mean(u_k_stop)),
            k_eval_mean=float(np.mean(u_k_eval)),
            iter_frac_median=med_kf,
            iter_frac_ci_lo=lo_kf,
            iter_frac_ci_hi=hi_kf,
            iter_frac_mean=float(np.mean(u_k_frac)),
            time_frac_median=med_tf,
            time_frac_ci_lo=lo_tf,
            time_frac_ci_hi=hi_tf,
            time_frac_mean=float(np.nanmean(u_t_frac)) if np.any(np.isfinite(u_t_frac)) else float('nan'),
            e_arclen_factor_median=math.exp(med_lr),
            e_arclen_factor_lo=math.exp(lo_lr),
            e_arclen_factor_hi=math.exp(hi_lr),
            e_arclen_factor_mean=math.exp(mean_lr),
            e_arclen_mean_ci90_lo=math.exp(mlo90_lr),
            e_arclen_mean_ci90_hi=math.exp(mhi90_lr),
            e_param_factor_median=math.exp(med_par),
            e_param_factor_lo=math.exp(lo_par),
            e_param_factor_hi=math.exp(hi_par),
            p_wilcoxon_two_sided=w_two['p'],
            p_tost_upper_5pct=tost['p_upper'],
            p_tost_lower_5pct=tost['p_lower'],
            p_tost_5pct=tost['p_tost'],
            accept_reserve4=accept_r4,
        ))

    return summary_rows, per_cell_out


def compute_prior_vs_naive_stopping(
    per_cell: Dict[str, Dict[Tuple[str, str, int], dict]],
    panel: str,
    solver_label: str,
    pool: int,
    cap: int,
    rule: str,
    tau: float,
    nets: Sequence[str] = ('dit630', 'unet630', 'old500'),
    baselines: Sequence[str] = ('ray', 'tsp_fill'),
) -> List[dict]:
    """Paired contrast of stopping iteration and wall-clock fraction: learned vs naive."""
    rows: List[dict] = []
    for net in nets:
        if net not in per_cell:
            continue
        for base in baselines:
            if base not in per_cell:
                continue
            k_a = {u: c['k_stop'] for u, c in per_cell[net].items()}
            k_b = {u: c['k_stop'] for u, c in per_cell[base].items()}
            units, dk = paired_unit_differences(k_a, k_b)
            med_dk, lo_dk, hi_dk = _boot_ci_median(dk, seed=21)
            w_k = wilcoxon_units(dk)

            e_a = {u: math.log(c['e_arc_eval']) for u, c in per_cell[net].items()}
            e_b = {u: math.log(c['e_arc_eval']) for u, c in per_cell[base].items()}
            _, de = paired_unit_differences(e_a, e_b)
            med_de, lo_de, hi_de = _boot_ci_median(de, seed=22)
            w_e = wilcoxon_units(de)

            rows.append(dict(
                panel=panel,
                solver=solver_label,
                pool=pool,
                cap=cap,
                rule=rule,
                tau=tau,
                method_a=net,
                method_b=base,
                n_units=len(units),
                k_stop_a_mean=float(np.mean(aggregate_by_unit(k_a)[1])),
                k_stop_b_mean=float(np.mean(aggregate_by_unit(k_b)[1])),
                delta_k_stop_median=med_dk,
                delta_k_stop_ci_lo=lo_dk,
                delta_k_stop_ci_hi=hi_dk,
                delta_k_stop_mean=float(np.mean(dk)),
                n_a_stops_earlier=int(np.sum(dk < 0)),
                n_b_stops_earlier=int(np.sum(dk > 0)),
                p_k_stop=w_k['p'],
                e_stop_ratio_median=math.exp(med_de),
                e_stop_ratio_lo=math.exp(lo_de),
                e_stop_ratio_hi=math.exp(hi_de),
                p_e_stop=w_e['p'],
            ))
    if rows:
        hk = holm([r['p_k_stop'] for r in rows])
        he = holm([r['p_e_stop'] for r in rows])
        for r, pk, pe in zip(rows, hk['p_adj'], he['p_adj']):
            r['p_k_stop_holm'] = float(pk)
            r['p_e_stop_holm'] = float(pe)
    return rows


def run_dense5_cpu_verification(
    shapes: Sequence[str] = DENSE5_SHAPES,
    methods: Sequence[str] = ('dit630', 'ray'),
    seed: int = 0,
    pool: int = 16,
    cap: int = 100,
    tau: float = 0.01,
) -> List[dict]:
    """Run exact 5-iteration logged AdamSvgd on CPU for 5 VAL shapes to check grid discretization.

    Reuses ``run_prior_quality`` helpers read-only on CPU (no GPU tensors allocated).
    """
    import torch
    from research_2026_12 import run_prior_quality as rpq
    from research_2026_12.rng_streams import RngStreams, common_start

    dense_steps = list(range(0, cap + 1, 5))
    pos_steps = [k for k in dense_steps if k > 0]
    grid_steps = [k for k in (0, 5, 10, 25, 50, 100) if k <= cap]
    device = torch.device('cpu')
    all_targets = dict(rpq.targets('VAL'))
    rows: List[dict] = []

    for shape in shapes:
        phi = all_targets[shape]
        start = common_start('RQ2', shape, seed)
        coeffs = rpq.sa.compute_phi_k(phi)
        for method in methods:
            streams = RngStreams('RQ2', shape, seed)
            raw = rpq.generate(method, pool, 16, phi, start, streams, device)
            s1_cp = rpq.project(raw, start)
            s1_x = rpq.sa.render_control_points(s1_cp, rpq.B)
            e0 = float(rpq.describe(s1_x, coeffs, start, None, None)['E_arclen'])

            solver_seed = int(streams.seed_of('solver'))
            torch.manual_seed(solver_seed)
            e_dense: Dict[int, float] = {0: e0}
            for k, x_k in rpq.solve('adam', s1_cp, phi, coeffs[0], start, pos_steps, device, arc=True):
                e_dense[int(k)] = float(rpq.describe(x_k, coeffs, start, None, None)['E_arclen'])

            k_d, _, trig_d = apply_stopping_rule(dense_steps, [e_dense[k] for k in dense_steps],
                                                 cap=cap, rule='rate5', tau=tau)
            k_g, _, trig_g = apply_stopping_rule(grid_steps, [e_dense[k] for k in grid_steps],
                                                 cap=cap, rule='rate5', tau=tau)
            rows.append(dict(
                shape=shape,
                seed=seed,
                method=method,
                pool=pool,
                cap=cap,
                tau=tau,
                e_0=e_dense[0],
                e_cap=e_dense[cap],
                k_stop_dense5=k_d,
                e_stop_dense5=e_dense[k_d],
                factor_dense5=e_dense[k_d] / e_dense[cap],
                iter_frac_dense5=k_d / float(cap),
                triggered_dense5=trig_d,
                k_stop_grid=k_g,
                e_stop_grid=e_dense[k_g],
                factor_grid=e_dense[k_g] / e_dense[cap],
                iter_frac_grid=k_g / float(cap),
                triggered_grid=trig_g,
                delta_k_grid_minus_dense=k_g - k_d,
                ratio_e_grid_over_dense=e_dense[k_g] / e_dense[k_d],
                dense_curve_json=json.dumps({str(k): round(v, 6) for k, v in e_dense.items()}),
            ))
    return rows


def make_figure(
    out_png: Path,
    sweep_rows: List[dict],
    primary_rows: List[dict],
    tsvec_rows: List[dict],
    dense5_rows: List[dict],
) -> None:
    """Create a 2x2 summary figure following CLAUDE.md Visualization Aesthetics."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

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

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), dpi=180)
    fig.patch.set_facecolor('white')

    colors = {
        'dit630': '#00C853',
        'unet630': '#1565C0',
        'old500': '#FF6F00',
        'selfsup': '#7B1FA2',
        'tsp_fill': '#455A64',
        'ray': '#D32F2F',
        'rw': '#8D6E63',
    }

    # Panel (a): CONF25 Adam N=16 threshold sweep at K_cap=100 vs acceptance box
    ax = axes[0, 0]
    ax.add_patch(Rectangle((0.0, 0.90), 0.60, 0.15, facecolor='#E8F5E9', edgecolor='#00C853',
                           linestyle='--', linewidth=1.2, alpha=0.65, label='Target zone (<=0.60 iters, <=1.05x E)'))
    for m in ('dit630', 'unet630', 'old500', 'tsp_fill', 'ray'):
        sub = [r for r in sweep_rows if r['panel'] == 'CONF25' and r['solver'] == 'adam'
               and r['pool'] == 16 and r['cap'] == 100 and r['rule'] == 'rate5' and r['method'] == m]
        sub.sort(key=lambda x: x['tau'])
        if not sub:
            continue
        xs = [r['iter_frac_mean'] for r in sub]
        ys = [r['e_arclen_factor_median'] for r in sub]
        ax.plot(xs, ys, marker='o', lw=2.0, color=colors.get(m, '#555555'), label=m)
        for r in sub:
            if abs(r['tau'] - 0.01) < 1e-9:
                ax.scatter([r['iter_frac_mean']], [r['e_arclen_factor_median']],
                           s=75, facecolors='none', edgecolors='#1A1A2E', lw=1.6, zorder=5)
    ax.axhline(1.05, color='#888888', ls=':', lw=1.0)
    ax.axvline(0.60, color='#888888', ls=':', lw=1.0)
    ax.set_xlabel('Mean stopping budget fraction (K_stop / 100)')
    ax.set_ylabel('Median E_arclen(K_stop) / E_arclen(100)')
    ax.set_title('(a) CONF25 Adam N=16: threshold sweep tau in {0.5%, 1%, 2%, 5%}\n(circled = pre-stated tau = 1% / 5 iters)')
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=7.8, loc='center left', framealpha=0.92)

    # Panel (b): CONF25 Adam N=16 K_cap=100 and 500 stopping fractions & wall-clock fractions at tau=1%
    ax = axes[0, 1]
    methods_b = ['dit630', 'unet630', 'old500', 'selfsup', 'tsp_fill', 'ray']
    sub100 = {r['method']: r for r in primary_rows if r['panel'] == 'CONF25' and r['solver'] == 'adam'
              and r['pool'] == 16 and r['cap'] == 100 and r['rule'] == 'rate5'}
    sub500 = {r['method']: r for r in primary_rows if r['panel'] == 'CONF25' and r['solver'] == 'adam'
              and r['pool'] == 16 and r['cap'] == 500 and r['rule'] == 'rate5'}
    x = np.arange(len(methods_b))
    w = 0.26
    y100_k = [sub100[m]['iter_frac_mean'] if m in sub100 else np.nan for m in methods_b]
    y500_k = [sub500[m]['iter_frac_mean'] if m in sub500 else np.nan for m in methods_b]
    y500_t = [sub500[m]['time_frac_mean'] if m in sub500 else np.nan for m in methods_b]
    ax.bar(x - w, y100_k, width=w, color='#1565C0', alpha=0.88, label='K_stop / 100 (iters)')
    ax.bar(x, y500_k, width=w, color='#00C853', alpha=0.88, label='K_stop / 500 (iters)')
    ax.bar(x + w, y500_t, width=w, color='#FF6F00', alpha=0.82, label='t_est(K_stop) / t_est(500) (wall)')
    ax.axhline(0.60, color='#D32F2F', ls='--', lw=1.2, label='<= 0.60 target')
    ax.set_xticks(x)
    ax.set_xticklabels(methods_b, rotation=20)
    ax.set_ylim(0, 1.28)
    ax.set_ylabel('Fraction of fixed budget used')
    ax.set_title('(b) CONF25 Adam N=16 (tau = 1% / 5 iters): iterations vs. E2.2T wall time')
    ax.grid(True, axis='y', alpha=0.2)
    ax.legend(fontsize=7.6, ncol=2, loc='upper right', framealpha=0.92)

    # Panel (c): TSVEC beta=1 late-drift rescue via monotone stopping guard (K_cap=1000)
    ax = axes[1, 0]
    methods_c = ['dit630', 'unet630', 'old500', 'selfsup', 'tsp_fill', 'ray']
    sub_val = {r['method']: r for r in tsvec_rows if r['panel'] == 'VAL' and r['rule'] == 'monotone'}
    sub_conf = {r['method']: r for r in tsvec_rows if r['panel'] == 'CONF25' and r['rule'] == 'monotone'}
    x = np.arange(len(methods_c))
    w = 0.35
    yv = [sub_val[m]['e_arclen_factor_median'] if m in sub_val else np.nan for m in methods_c]
    yc = [sub_conf[m]['e_arclen_factor_median'] if m in sub_conf else np.nan for m in methods_c]
    ax.bar(x - w / 2, yv, width=w, color='#1565C0', alpha=0.88, label='VAL (24 densities)')
    ax.bar(x + w / 2, yc, width=w, color='#00C853', alpha=0.88, label='CONF25 (25 densities)')
    ax.axhline(1.0, color='#555555', ls='--', lw=1.1)
    for i, m in enumerate(methods_c):
        if m in sub_conf:
            ks = sub_conf[m]['k_stop_median']
            ax.text(i + w / 2, yc[i] + 0.03, f'K={ks:.0f}', ha='center', va='bottom', fontsize=7.5, color='#1A1A2E')
    ax.set_xticks(x)
    ax.set_xticklabels(methods_c, rotation=20)
    ax.set_ylim(0, max(1.15, float(np.nanmax(yv + yc)) + 0.18))
    ax.set_ylabel('Median E_arclen(monotone) / E_arclen(1000)')
    ax.set_title('(c) TSVEC beta=1 (N=16, cap=1000): monotone stopping rescues late drift')
    ax.grid(True, axis='y', alpha=0.2)
    ax.legend(fontsize=8, loc='upper right', framealpha=0.92)

    # Panel (d): Exact 5-iter CPU verification trajectories (dit630 vs ray on 5 VAL shapes)
    ax = axes[1, 1]
    if dense5_rows:
        for m, col, ls in (('dit630', '#00C853', '-'), ('ray', '#D32F2F', '--')):
            sub = [r for r in dense5_rows if r['method'] == m]
            ks = sorted(int(k) for k in json.loads(sub[0]['dense_curve_json']).keys())
            curves = []
            for r in sub:
                c = json.loads(r['dense_curve_json'])
                e100 = c['100']
                curves.append([c[str(k)] / e100 for k in ks])
            med_curve = np.median(curves, axis=0)
            ax.plot(ks, med_curve, color=col, ls=ls, lw=2.2, label=f'{m} median (5 VAL shapes)')
            for r in sub:
                c = json.loads(r['dense_curve_json'])
                e100 = c['100']
                ax.scatter([r['k_stop_dense5']], [c[str(r['k_stop_dense5'])] / e100],
                           color=col, marker='o', s=42, alpha=0.85, zorder=5)
                ax.scatter([r['k_stop_grid']], [c[str(r['k_stop_grid'])] / e100],
                           facecolors='none', edgecolors=col, marker='s', s=62, lw=1.4, zorder=6)
        ax.scatter([], [], color='#555555', marker='o', s=40, label='Exact 5-iter stop')
        ax.scatter([], [], facecolors='none', edgecolors='#555555', marker='s', s=58, lw=1.4, label='Checkpoint-grid stop')
        ax.set_yscale('log')
        ax.axhline(1.05, color='#888888', ls=':', lw=1.0)
        ax.set_xlabel('Adam-SVGD iteration K (N=16, CPU exact 5-step log)')
        ax.set_ylabel('E_arclen(K) / E_arclen(100)')
        ax.set_title('(d) Dense 5-iter verification vs. checkpoint-grid discretization (tau=1%)')
        ax.grid(True, alpha=0.2)
        ax.legend(fontsize=7.5, loc='upper right', framealpha=0.92)
    else:
        ax.text(0.5, 0.5, 'Dense 5-iter verification skipped', ha='center', va='center')
        ax.set_axis_off()

    fig.suptitle('W6 Reserve #4: Offline Audit of Adaptive Early-Stopping Refinement Schedules',
                 fontsize=12.5, fontweight='bold', color='#1A1A2E', y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor='white')
    plt.close(fig)


def run_all(base: Path, out_dir: Path, skip_dense5: bool = False) -> dict:
    runs = base / 'runs'
    timing_medians = load_e22t_timing_medians(runs / 'e2_2t_time_val' / 'timing.csv')

    sources = [
        ('VAL', True, runs / 'e2_1_curves_val' / 'curves.csv',
         [('adam', 'adam', (100, 500, 1000)),
          ('tsvec_b1', 'tsvec', (100, 500, 1000)),
          ('sun', 'sun', (100, 600))]),
        ('CONF25', False, runs / 'e2_5_curves_conf' / 'curves.csv',
         [('adam', 'adam', (100, 500, 1000)),
          ('tsvec_b1', 'tsvec', (100, 500, 1000)),
          ('sun', 'sun', (100, 600))]),
        ('VAL', True, runs / 'e2_1t_tsvec_b100_val' / 'curves.csv',
         [('tsvec_b100', 'tsvec', (100, 500, 1000))]),
        ('CONF25', False, runs / 'e2_5t_tsvec_b100_conf' / 'curves.csv',
         [('tsvec_b100', 'tsvec', (100, 500, 1000))]),
        ('VAL', True, runs / 'e2_1t_tsvec_free_val' / 'curves.csv',
         [('tsvec_free', 'tsvec', (100, 500, 1000))]),
        ('CONF25', False, runs / 'e2_5t_tsvec_free_conf' / 'curves.csv',
         [('tsvec_free', 'tsvec', (100, 500, 1000))]),
    ]

    primary_rows: List[dict] = []
    sweep_rows: List[dict] = []
    prior_vs_naive_rows: List[dict] = []
    tsvec_rescue_rows: List[dict] = []

    for panel, merge_dup, csv_path, solver_specs in sources:
        if not csv_path.exists():
            continue
        trajs = load_curves_by_trajectory(csv_path)
        for solver_label, solver_key, caps in solver_specs:
            pools = sorted({p for (_s, _sd, _m, p, sv) in trajs if sv == solver_key})
            for pool in pools:
                for cap in caps:
                    # Pre-stated tau=0.01 (rate5) + monotone guard
                    rows_p, per_cell = evaluate_panel_rule(
                        trajs, panel, solver_label, solver_key, pool, cap,
                        rule='rate5', tau=0.01, merge_val_dup=merge_dup,
                        timing_medians=timing_medians,
                    )
                    primary_rows.extend(rows_p)
                    if solver_label == 'adam' and pool == 16 and cap in (100, 500):
                        prior_vs_naive_rows.extend(compute_prior_vs_naive_stopping(
                            per_cell, panel, solver_label, pool, cap, rule='rate5', tau=0.01,
                        ))
                    if solver_label == 'tsvec_b1' and pool == 16 and cap == 1000:
                        for rule_t, tau_t in (('monotone', 0.0), ('rate5_best', 0.01), ('rate5', 0.01)):
                            rt, _ = evaluate_panel_rule(
                                trajs, panel, solver_label, solver_key, pool, cap,
                                rule=rule_t, tau=tau_t, merge_val_dup=merge_dup,
                                timing_medians=timing_medians,
                            )
                            tsvec_rescue_rows.extend(rt)
                # Threshold sweep on Adam N=16 for K_cap in (100, 500)
                if solver_label == 'adam' and pool == 16:
                    for cap_s in (100, 500):
                        for tau_s in DEFAULT_TAUS:
                            rs, _ = evaluate_panel_rule(
                                trajs, panel, solver_label, solver_key, pool, cap_s,
                                rule='rate5', tau=tau_s, merge_val_dup=merge_dup,
                                timing_medians=timing_medians,
                            )
                            sweep_rows.extend(rs)
                        rs_iv, _ = evaluate_panel_rule(
                            trajs, panel, solver_label, solver_key, pool, cap_s,
                            rule='interval', tau=0.01, merge_val_dup=merge_dup,
                            timing_medians=timing_medians,
                        )
                        sweep_rows.extend(rs_iv)

    dense5_rows: List[dict] = []
    if not skip_dense5:
        dense5_rows = run_dense5_cpu_verification()

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / 'early_stop_primary.csv', primary_rows)
    _write_csv(out_dir / 'early_stop_sweep.csv', sweep_rows)
    _write_csv(out_dir / 'early_stop_prior_vs_naive.csv', prior_vs_naive_rows)
    _write_csv(out_dir / 'early_stop_tsvec_rescue.csv', tsvec_rescue_rows)
    if dense5_rows:
        _write_csv(out_dir / 'early_stop_dense5_check.csv', dense5_rows)

    make_figure(out_dir / 'fig_early_stopping_audit.png', sweep_rows, primary_rows,
                tsvec_rescue_rows, dense5_rows)

    # Compact summary diagnostics
    conf_adam100 = [r for r in primary_rows if r['panel'] == 'CONF25' and r['solver'] == 'adam'
                    and r['pool'] == 16 and r['cap'] == 100 and r['rule'] == 'rate5']
    conf_adam500 = [r for r in primary_rows if r['panel'] == 'CONF25' and r['solver'] == 'adam'
                    and r['pool'] == 16 and r['cap'] == 500 and r['rule'] == 'rate5']
    diag = dict(
        n_primary_rows=len(primary_rows),
        n_sweep_rows=len(sweep_rows),
        n_prior_vs_naive_rows=len(prior_vs_naive_rows),
        n_tsvec_rescue_rows=len(tsvec_rescue_rows),
        n_dense5_rows=len(dense5_rows),
        conf25_adam_n16_cap100_accept_any=any(r['accept_reserve4'] for r in conf_adam100),
        conf25_adam_n16_cap500_accept_any=any(r['accept_reserve4'] for r in conf_adam500),
        conf25_adam_n16_cap100={
            r['method']: dict(
                iter_frac_mean=round(r['iter_frac_mean'], 4),
                time_frac_mean=round(r['time_frac_mean'], 4),
                e_factor=round(r['e_arclen_factor_median'], 4),
                p_tost=round(r['p_tost_5pct'], 5),
                accept=r['accept_reserve4'],
            )
            for r in conf_adam100
        },
        conf25_adam_n16_cap500={
            r['method']: dict(
                iter_frac_mean=round(r['iter_frac_mean'], 4),
                time_frac_mean=round(r['time_frac_mean'], 4),
                e_factor=round(r['e_arclen_factor_median'], 4),
                p_tost=round(r['p_tost_5pct'], 5),
                accept=r['accept_reserve4'],
            )
            for r in conf_adam500
        },
        tsvec_b1_conf25_monotone={
            r['method']: dict(
                k_stop_median=r['k_stop_median'],
                e_factor=round(r['e_arclen_factor_median'], 4),
                better_frac=round(r['better_than_cap_cell_frac'], 4),
            )
            for r in tsvec_rescue_rows if r['panel'] == 'CONF25' and r['rule'] == 'monotone'
        },
    )
    (out_dir / 'diagnostics.json').write_text(json.dumps(diag, indent=2), encoding='utf-8')
    return diag


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Offline audit of adaptive early-stopping refinement schedules (W6 Reserve #4).')
    ap.add_argument('cmd', choices=['all'], help='Subcommand to execute.')
    ap.add_argument('--base', type=Path, default=DEFAULT_BASE, help='Research output base directory.')
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT, help='Output directory for CSVs and figure.')
    ap.add_argument('--skip_dense5', action='store_true', help='Skip the 5-shape exact-5-iter CPU verification.')
    args = ap.parse_args(argv)
    diag = run_all(args.base, args.out, skip_dense5=args.skip_dense5)
    print(json.dumps(diag, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
