"""Exploratory quantitative evidence map of where learned ergodic priors help most.

Reads existing, already-reviewed RQ2, OOD, obstacle, timing, and W6 V2 CSV outputs
read-only (pure NumPy/SciPy/Matplotlib, no PyTorch/JAX, no GPU usage) and computes:

1. Joint multi-objective dominance (E_arclen, jerk_constant, jerk_phys, length),
   extending codex_phase2/joint.py across VAL, CONF25, OOD Stress-126, and 4 obstacle
   layouts, for Adam, Sun FM-Stein, and uncoupled TSVEC (N=1 and N=16), including an
   exact non-author reproduction check of codex_phase2/joint.csv.
2. Tail risk, success rates (<= 1.5x / 2.0x / 3.0x R*, > 5.0x R*), and start-to-start
   variance across seeds.
3. Per-family OOD Stress-126 (7 families x 18 shapes) and VAL/CONF25 family breakdowns
   identifying Anti-TSP vs Anti-Prior target geometries.
4. Offline MISO-style Selection-Before-Optimization (SBO) using strictly pre-solver S1
   (or feasibility-first S2 on obstacles) energy to choose between tsp_fill and dit630,
   alongside the post-hoc complementarity oracle min(tsp_fill, dit630).
5. Equal-or-faster measured wall-clock comparisons combining W6 V2 fast CFG=1 inference
   (dit630_c1, old500_c1, unet630_c1) + Adam, selfsup + Adam, and Sun FM-Stein against
   tsp_fill and ray on VAL and CONF25.
6. Multi-panel summary figure in the project's clean visual style.

All outputs are strictly exploratory (post-hoc synthesis of existing runs) and clearly
labelled as such.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

# Ensure thesis_architecture is on sys.path when invoked as a script.
_THIS = Path(__file__).resolve()
_TA_ROOT = _THIS.parents[1]
if str(_TA_ROOT) not in sys.path:
    sys.path.insert(0, str(_TA_ROOT))

from research_2026_12 import stats  # noqa: E402

REPO_ROOT = _THIS.parents[2]
RESEARCH_DIR = REPO_ROOT / "Kontext" / "2026-12-19_autonome_forschung"
RUNS_DIR = RESEARCH_DIR / "runs"

VAL_DUPLICATE_MAP = {"A": "A__greek_upper_0", "greek_upper_0": "A__greek_upper_0"}
OBSTACLE_LAYOUTS = ("narrow_gate", "diagonal_barrier", "u_trap", "dice6")
NETWORKS = ("dit630", "unet630", "old500", "selfsup")
BASELINES = ("ray", "tsp_fill")


def density_unit(shape: str, merge_val_duplicate: bool) -> str:
    """Return independent base-density unit identifier."""
    if merge_val_duplicate and shape in VAL_DUPLICATE_MAP:
        return VAL_DUPLICATE_MAP[shape]
    return shape


def shape_family(shape: str) -> str:
    """Classify a VAL, CONF25, or Stress-126 shape name into its geometry family."""
    if shape.startswith("stress_"):
        return shape.split("_")[1]
    if shape.startswith("conf_"):
        if shape.startswith("conf_U"):
            return "glyph"
        if shape.startswith("conf_gmm"):
            return "gmm"
        if shape.startswith("conf_ana_poly"):
            return "analytic_polygon"
        if shape.startswith("conf_organic"):
            return "organic"
        raise ValueError(f"Unrecognized CONF25 shape family: {shape}")
    if shape in {"A", "a_lc", "digit_5", "greek_upper_0", "korean_5"} or shape.startswith("cjk_"):
        return "glyph"
    if shape.startswith("rand_gmm"):
        return "gmm"
    if shape.startswith("rand_ana_poly"):
        return "analytic_polygon"
    if shape.startswith("organic_"):
        return "organic"
    raise ValueError(f"Unrecognized shape family: {shape}")


def _to_float(val: str) -> float:
    if val is None or val == "":
        return float("nan")
    return float(val)


def _to_bool(val: str) -> bool:
    return str(val).strip().lower() == "true"


def load_curves(csv_path: Path, seeds: set[int] | None = None) -> list[dict]:
    """Load curves.csv into lightweight typed records."""
    rows: list[dict] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            seed = int(raw["seed"])
            if seeds is not None and seed not in seeds:
                continue
            length = _to_float(raw["length"])
            jerk_c = _to_float(raw["jerk_constant"])
            jerk_phys = jerk_c / (length ** 3) if (math.isfinite(length) and length > 0) else float("nan")
            e_arclen = _to_float(raw["E_arclen"])
            e_param = _to_float(raw["E_param"])
            r_arclen = _to_float(raw.get("R_E_arclen", ""))
            r_param = _to_float(raw.get("R_E_param", ""))
            rows.append(
                dict(
                    shape=raw["shape"],
                    seed=seed,
                    start_x=_to_float(raw["start_x"]),
                    start_y=_to_float(raw["start_y"]),
                    layout=raw.get("layout", "none"),
                    method=raw["method"],
                    pool=int(raw["pool"]),
                    stage=raw["stage"],
                    solver=raw["solver"],
                    iterations=int(raw["iterations"]),
                    E_arclen=e_arclen,
                    E_param=e_param,
                    length=length,
                    jerk_constant=jerk_c,
                    jerk_phys=jerk_phys,
                    feasible=_to_bool(raw["feasible"]),
                    R_E_arclen=r_arclen,
                    R_E_param=r_param,
                )
            )
    return rows


def load_timing_medians(csv_path: Path) -> dict[tuple[str, str, int, int], dict]:
    """Aggregate timing.csv by (solver, method, pool, iterations)."""
    grouped: dict[tuple[str, str, int, int], list[float]] = defaultdict(list)
    by_shape: dict[tuple[str, str, int, int, str], list[float]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            key = (raw["solver"], raw["method"], int(raw["pool"]), int(raw["iterations"]))
            t = _to_float(raw["measured_seconds"])
            grouped[key].append(t)
            by_shape[(*key, raw["shape"])].append(t)
    out: dict[tuple[str, str, int, int], dict] = {}
    for key, vals in grouped.items():
        arr = np.asarray(vals, dtype=np.float64)
        # Per-shape median first, then median across shapes (robust to repeat clustering)
        shape_meds = [float(np.median(v)) for k, v in by_shape.items() if k[:4] == key]
        out[key] = dict(
            median_s=float(np.median(arr)),
            shape_median_s=float(np.median(shape_meds)),
            iqr_lo_s=float(np.quantile(arr, 0.25)),
            iqr_hi_s=float(np.quantile(arr, 0.75)),
            n_obs=int(arr.size),
            n_shapes=len(shape_meds),
        )
    return out


def index_slice(
    rows: list[dict],
    *,
    method: str,
    pool: int,
    stage: str,
    solver: str,
    iterations: int,
    key_fn: Callable[[dict], tuple] = lambda r: (r["shape"], r["seed"]),
) -> dict[tuple, dict]:
    """Index unique rows for a fixed (method, pool, stage, solver, iterations) slice."""
    out: dict[tuple, dict] = {}
    for r in rows:
        if (
            r["method"] == method
            and r["pool"] == pool
            and r["stage"] == stage
            and r["solver"] == solver
            and r["iterations"] == iterations
        ):
            k = key_fn(r)
            if k in out:
                raise ValueError(f"Duplicate row for key {k} in slice {(method, pool, stage, solver, iterations)}")
            out[k] = r
    return out


def verify_start_pairing(a: dict[tuple, dict], b: dict[tuple, dict], atol: float = 1e-6) -> list[tuple]:
    """Assert identical key sets and matching (start_x, start_y) coordinates."""
    if set(a) != set(b):
        missing = sorted(set(a) ^ set(b), key=str)[:5]
        raise ValueError(f"Unpaired keys between slices, e.g. {missing}")
    keys = sorted(a, key=str)
    for k in keys:
        ra, rb = a[k], b[k]
        if abs(ra["start_x"] - rb["start_x"]) > atol or abs(ra["start_y"] - rb["start_y"]) > atol:
            raise ValueError(
                f"Start coordinate mismatch for {k}: "
                f"({ra['start_x']}, {ra['start_y']}) vs ({rb['start_x']}, {rb['start_y']})"
            )
    return keys


def _bootstrap_ci(
    values,
    clusters=None,
    stat: str = "median",
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Fast vectorized equivalent of stats.cluster_bootstrap_ci when clusters is None.

    Uses the exact same PCG64 draw sequence as stats.cluster_bootstrap_ci for unclustered
    units, and delegates to stats.cluster_bootstrap_ci whenever clusters is provided.
    """
    stat_fn = np.median if stat == "median" else np.mean
    if clusters is not None:
        return stats.cluster_bootstrap_ci(values, clusters=clusters, stat=stat_fn, n_boot=n_boot, alpha=alpha, seed=seed)
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        raise ValueError("no values")
    k = v.size
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, k, size=(n_boot, k))
    samples = v[picks]
    reps = np.median(samples, axis=1) if stat == "median" else np.mean(samples, axis=1)
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return dict(
        estimate=float(stat_fn(v)),
        lo=float(lo),
        hi=float(hi),
        n_units=int(k),
        n_clusters=int(k),
        n_boot=int(n_boot),
    )


def paired_log_ratio_summary(
    a: dict[tuple, dict],
    b: dict[tuple, dict],
    metric: str,
    *,
    merge_val_duplicate: bool,
    cluster_fn: Callable[[str], str] | None = None,
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict:
    """Compute paired log-ratio summary exp(median(unit_mean(log(a/b)))) with cluster CI and Wilcoxon."""
    keys = verify_start_pairing(a, b)
    log_a: dict[tuple, float] = {}
    log_b: dict[tuple, float] = {}
    for k in keys:
        va, vb = a[k][metric], b[k][metric]
        if not (math.isfinite(va) and math.isfinite(vb) and va > 0 and vb > 0):
            raise ValueError(f"Non-positive or non-finite value for {metric} at {k}: {va}, {vb}")
        log_a[k] = math.log(va)
        log_b[k] = math.log(vb)
    units, diffs = stats.paired_unit_differences(
        log_a, log_b, unit_of=lambda k: density_unit(k[0], merge_val_duplicate), how="mean"
    )
    clusters = None if cluster_fn is None else [cluster_fn(u) for u in units]
    ci = _bootstrap_ci(diffs, clusters=clusters, stat="median", n_boot=n_boot, seed=seed)
    w = stats.wilcoxon_units(np.round(diffs, 12))
    out = dict(
        ratio_median=float(math.exp(ci["estimate"])),
        ratio_ci_lo=float(math.exp(ci["lo"])),
        ratio_ci_hi=float(math.exp(ci["hi"])),
        n_pairs=len(keys),
        n_units=int(len(units)),
        n_clusters=int(ci["n_clusters"]),
        units_better=int(np.sum(np.round(diffs, 12) < 0)),
        units_worse=int(np.sum(np.round(diffs, 12) > 0)),
        pairs_better=int(sum(log_a[k] < log_b[k] for k in keys)),
        wilcoxon_p=float(w["p"]),
        small_n=bool(w["small_n"]),
    )
    if cluster_fn is not None:
        # Also compute cluster-level mean sign-flip p-value
        cl_labels, cl_means = stats.aggregate_units(diffs, clusters, how="mean")
        sf = stats.sign_flip_test(cl_means, seed=seed)
        out["cluster_sign_flip_p"] = float(sf["p"])
        out["clusters_better"] = int(np.sum(np.round(cl_means, 12) < 0))
    else:
        out["cluster_sign_flip_p"] = float("nan")
        out["clusters_better"] = -1
    return out


def strict_dominance_counts(
    a: dict[tuple, dict],
    b: dict[tuple, dict],
    metrics: tuple[str, ...],
    *,
    feasibility_first: bool = False,
) -> tuple[int, int, int, dict[tuple, float]]:
    """Count strict paired dominance of A over B across all metrics (lower is better).

    Returns (wins, losses, mixed, per_pair_score) where per_pair_score is +1 for win,
    -1 for loss, 0 for mixed/tie.
    """
    keys = verify_start_pairing(a, b)
    wins = losses = 0
    scores: dict[tuple, float] = {}
    for k in keys:
        ra, rb = a[k], b[k]
        if feasibility_first and (ra["feasible"] != rb["feasible"]):
            if ra["feasible"]:
                wins += 1
                scores[k] = 1.0
            else:
                losses += 1
                scores[k] = -1.0
            continue
        if feasibility_first and (not ra["feasible"] and not rb["feasible"]):
            scores[k] = 0.0
            continue
        va = [ra[m] for m in metrics]
        vb = [rb[m] for m in metrics]
        if not (all(math.isfinite(x) for x in va) and all(math.isfinite(x) for x in vb)):
            scores[k] = 0.0
            continue
        if all(x < y for x, y in zip(va, vb)):
            wins += 1
            scores[k] = 1.0
        elif all(y < x for x, y in zip(va, vb)):
            losses += 1
            scores[k] = -1.0
        else:
            scores[k] = 0.0
    mixed = len(keys) - wins - losses
    return wins, losses, mixed, scores


def verify_codex_joint_csv(conf_rows: list[dict], codex_csv: Path) -> dict:
    """Independently reproduce all 16 rows of codex_phase2/joint.csv bit-for-bit."""
    expected: list[dict] = []
    with codex_csv.open("r", encoding="utf-8", newline="") as fh:
        expected = list(csv.DictReader(fh))
    mismatches: list[dict] = []
    for row in expected:
        it = int(row["iterations"])
        base = row["baseline"]
        net = row["network"]
        a = index_slice(conf_rows, method=net, pool=1, stage="S3", solver="adam", iterations=it)
        b = index_slice(conf_rows, method=base, pool=1, stage="S3", solver="adam", iterations=it)
        w2, l2, m2, _ = strict_dominance_counts(a, b, ("E_arclen", "jerk_constant"))
        w3, l3, m3, _ = strict_dominance_counts(a, b, ("E_arclen", "jerk_constant", "length"))
        got = dict(wins2=w2, losses2=l2, mixed2=m2, wins3=w3, losses3=l3, mixed3=m3)
        exp = {k: int(row[k]) for k in got}
        if got != exp:
            mismatches.append(dict(row=row, got=got, expected=exp))
    return dict(n_rows=len(expected), n_mismatches=len(mismatches), mismatches=mismatches)


def compute_joint_dominance_table(
    datasets: dict[str, tuple[list[dict], bool, bool]],
    *,
    n_boot: int = 10_000,
) -> list[dict]:
    """Compute strict multi-objective dominance across datasets, solvers, pools, and budgets.

    datasets maps label -> (rows, merge_val_duplicate, is_obstacle).
    """
    specs = [
        # (dataset_label, solver, stage, pool, iterations)
        ("VAL", "none", "S1", 1, 0),
        ("VAL", "none", "S1", 16, 0),
        ("VAL", "adam", "S3", 1, 25),
        ("VAL", "adam", "S3", 1, 100),
        ("VAL", "adam", "S3", 1, 1000),
        ("VAL", "adam", "S3", 16, 25),
        ("VAL", "adam", "S3", 16, 100),
        ("VAL", "adam", "S3", 16, 1000),
        ("VAL", "sun", "S3", 16, 25),
        ("VAL", "sun", "S3", 16, 100),
        ("VAL", "sun", "S3", 16, 600),
        ("CONF25", "none", "S1", 1, 0),
        ("CONF25", "none", "S1", 16, 0),
        ("CONF25", "adam", "S3", 1, 25),
        ("CONF25", "adam", "S3", 1, 100),
        ("CONF25", "adam", "S3", 1, 1000),
        ("CONF25", "adam", "S3", 16, 25),
        ("CONF25", "adam", "S3", 16, 100),
        ("CONF25", "adam", "S3", 16, 1000),
        ("CONF25", "sun", "S3", 16, 25),
        ("CONF25", "sun", "S3", 16, 100),
        ("CONF25", "sun", "S3", 16, 600),
        ("CONF25_TSVEC_FREE", "tsvec", "S3", 16, 25),
        ("CONF25_TSVEC_FREE", "tsvec", "S3", 16, 100),
        ("CONF25_TSVEC_FREE", "tsvec", "S3", 16, 1000),
        ("OOD_STRESS", "none", "S1", 16, 0),
        ("OOD_STRESS", "adam", "S3", 16, 25),
        ("OOD_STRESS", "adam", "S3", 16, 100),
        ("OOD_STRESS", "adam", "S3", 16, 1000),
        ("OBS_4LAYOUTS", "adam", "S3", 16, 25),
        ("OBS_4LAYOUTS", "adam", "S3", 16, 100),
    ]
    out: list[dict] = []
    for ds_label, solver, stage, pool, iters in specs:
        if ds_label not in datasets:
            continue
        rows, merge_dup, is_obs = datasets[ds_label]
        key_fn = (
            (lambda r: (r["shape"], r["layout"], r["seed"]))
            if is_obs
            else (lambda r: (r["shape"], r["seed"]))
        )
        cluster_fn = (lambda u: shape_family(u)) if ds_label == "OOD_STRESS" else None
        for base in BASELINES:
            b = index_slice(rows, method=base, pool=pool, stage=stage, solver=solver, iterations=iters, key_fn=key_fn)
            if not b:
                continue
            for net in NETWORKS:
                a = index_slice(rows, method=net, pool=pool, stage=stage, solver=solver, iterations=iters, key_fn=key_fn)
                if not a:
                    continue
                w2, l2, m2, s2 = strict_dominance_counts(a, b, ("E_arclen", "jerk_constant"), feasibility_first=is_obs)
                wp, lp, mp, sp = strict_dominance_counts(a, b, ("E_arclen", "jerk_phys"), feasibility_first=is_obs)
                w3, l3, m3, s3 = strict_dominance_counts(
                    a, b, ("E_arclen", "jerk_constant", "length"), feasibility_first=is_obs
                )
                # Per-unit net win-minus-loss advantage for 2-way (E_arclen, jerk_constant)
                units, unit_scores = stats.aggregate_units(
                    [s2[k] for k in sorted(s2, key=str)],
                    [density_unit(k[0], merge_dup) for k in sorted(s2, key=str)],
                    how="mean",
                )
                clusters = None if cluster_fn is None else [cluster_fn(u) for u in units]
                ci = _bootstrap_ci(unit_scores, clusters=clusters, stat="mean", n_boot=n_boot, seed=0)
                wtest = stats.wilcoxon_units(np.round(unit_scores, 12))
                out.append(
                    dict(
                        dataset=ds_label,
                        solver=solver,
                        stage=stage,
                        pool=pool,
                        iterations=iters,
                        baseline=base,
                        network=net,
                        n_pairs=len(a),
                        n_units=len(units),
                        wins_ej=w2,
                        losses_ej=l2,
                        mixed_ej=m2,
                        wins_ejphys=wp,
                        losses_ejphys=lp,
                        mixed_ejphys=mp,
                        wins_ejl=w3,
                        losses_ejl=l3,
                        mixed_ejl=m3,
                        net_adv_ej_mean=round(ci["estimate"], 4),
                        net_adv_ej_ci_lo=round(ci["lo"], 4),
                        net_adv_ej_ci_hi=round(ci["hi"], 4),
                        wilcoxon_p_ej=wtest["p"],
                    )
                )
    return out


def compute_tail_risk_and_variance(
    datasets: dict[str, tuple[list[dict], bool, bool]],
) -> tuple[list[dict], list[dict]]:
    """Compute tail quantiles (p50/p75/p90/p95/max of E/R*), failure rates, and seed dispersion."""
    specs = [
        ("VAL", "none", "S1", 1, 0),
        ("VAL", "none", "S1", 16, 0),
        ("VAL", "adam", "S3", 1, 25),
        ("VAL", "adam", "S3", 16, 25),
        ("VAL", "adam", "S3", 16, 100),
        ("VAL", "adam", "S3", 16, 1000),
        ("VAL", "sun", "S3", 16, 25),
        ("VAL", "sun", "S3", 16, 100),
        ("CONF25", "none", "S1", 1, 0),
        ("CONF25", "none", "S1", 16, 0),
        ("CONF25", "adam", "S3", 1, 25),
        ("CONF25", "adam", "S3", 16, 25),
        ("CONF25", "adam", "S3", 16, 100),
        ("CONF25", "adam", "S3", 16, 1000),
        ("CONF25", "sun", "S3", 16, 25),
        ("CONF25", "sun", "S3", 16, 100),
        ("OOD_STRESS", "none", "S1", 16, 0),
        ("OOD_STRESS", "adam", "S3", 16, 25),
        ("OOD_STRESS", "adam", "S3", 16, 100),
        ("OOD_STRESS", "adam", "S3", 16, 1000),
        ("OBS_4LAYOUTS", "adam", "S3", 16, 25),
        ("OBS_4LAYOUTS", "adam", "S3", 16, 100),
    ]
    tail_rows: list[dict] = []
    var_rows: list[dict] = []
    methods_all = ("dit630", "unet630", "old500", "selfsup", "tsp_fill", "ray")
    for ds_label, solver, stage, pool, iters in specs:
        if ds_label not in datasets:
            continue
        rows, merge_dup, is_obs = datasets[ds_label]
        key_fn = (
            (lambda r: (r["shape"], r["layout"], r["seed"]))
            if is_obs
            else (lambda r: (r["shape"], r["seed"]))
        )
        per_method_sd: dict[str, dict[str, float]] = {}
        for m in methods_all:
            sl = index_slice(rows, method=m, pool=pool, stage=stage, solver=solver, iterations=iters, key_fn=key_fn)
            if not sl:
                continue
            recs = list(sl.values())
            n_tot = len(recs)
            feas = [r for r in recs if r["feasible"]]
            feas_rate = len(feas) / n_tot
            ratios_arc = np.asarray(
                [r["E_arclen"] / r["R_E_arclen"] for r in recs if math.isfinite(r["R_E_arclen"]) and r["R_E_arclen"] > 0],
                dtype=np.float64,
            )
            ratios_par = np.asarray(
                [r["E_param"] / r["R_E_param"] for r in recs if math.isfinite(r["R_E_param"]) and r["R_E_param"] > 0],
                dtype=np.float64,
            )
            # For obstacles, count infeasible trajectories as failing the <= threshold criteria
            def _succ(th: float) -> float:
                ok = sum(
                    1
                    for r in recs
                    if r["feasible"]
                    and math.isfinite(r["R_E_arclen"])
                    and r["R_E_arclen"] > 0
                    and (r["E_arclen"] / r["R_E_arclen"]) <= th
                )
                return ok / n_tot

            catastrophic = sum(
                1
                for r in recs
                if (not r["feasible"])
                or (math.isfinite(r["R_E_arclen"]) and r["R_E_arclen"] > 0 and (r["E_arclen"] / r["R_E_arclen"]) > 5.0)
            ) / n_tot
            tail_rows.append(
                dict(
                    dataset=ds_label,
                    solver=solver,
                    stage=stage,
                    pool=pool,
                    iterations=iters,
                    method=m,
                    n_pairs=n_tot,
                    feasible_rate=round(feas_rate, 4),
                    e_arc_over_R_p50=round(float(np.quantile(ratios_arc, 0.50)), 4) if ratios_arc.size else float("nan"),
                    e_arc_over_R_p75=round(float(np.quantile(ratios_arc, 0.75)), 4) if ratios_arc.size else float("nan"),
                    e_arc_over_R_p90=round(float(np.quantile(ratios_arc, 0.90)), 4) if ratios_arc.size else float("nan"),
                    e_arc_over_R_p95=round(float(np.quantile(ratios_arc, 0.95)), 4) if ratios_arc.size else float("nan"),
                    e_arc_over_R_max=round(float(np.max(ratios_arc)), 4) if ratios_arc.size else float("nan"),
                    e_param_over_R_p50=round(float(np.quantile(ratios_par, 0.50)), 4) if ratios_par.size else float("nan"),
                    e_param_over_R_p90=round(float(np.quantile(ratios_par, 0.90)), 4) if ratios_par.size else float("nan"),
                    succ_le_1p5R=round(_succ(1.5), 4),
                    succ_le_2p0R=round(_succ(2.0), 4),
                    succ_le_3p0R=round(_succ(3.0), 4),
                    fail_gt_5p0R_or_infeas=round(catastrophic, 4),
                    jerk_const_p50=round(float(np.median([r["jerk_constant"] for r in recs])), 2),
                    jerk_const_p90=round(float(np.quantile([r["jerk_constant"] for r in recs], 0.90)), 2),
                )
            )
            # Within-shape dispersion across multiple starts/seeds (VAL / CONF25)
            if ds_label in ("VAL", "CONF25"):
                by_unit: dict[str, list[float]] = defaultdict(list)
                for r in recs:
                    if math.isfinite(r["E_arclen"]) and r["E_arclen"] > 0:
                        by_unit[density_unit(r["shape"], merge_dup)].append(math.log(r["E_arclen"]))
                sds = {u: float(np.std(v, ddof=1)) for u, v in by_unit.items() if len(v) >= 2}
                if sds:
                    per_method_sd[m] = sds
        if ds_label in ("VAL", "CONF25") and "dit630" in per_method_sd:
            for base in BASELINES:
                if base not in per_method_sd:
                    continue
                units = sorted(per_method_sd["dit630"])
                diffs = np.asarray([per_method_sd["dit630"][u] - per_method_sd[base][u] for u in units], dtype=np.float64)
                ci = _bootstrap_ci(diffs, stat="median", n_boot=10_000, seed=0)
                w = stats.wilcoxon_units(np.round(diffs, 12))
                var_rows.append(
                    dict(
                        dataset=ds_label,
                        solver=solver,
                        stage=stage,
                        pool=pool,
                        iterations=iters,
                        network="dit630",
                        baseline=base,
                        n_units=len(units),
                        sd_logE_net_med=round(float(np.median(list(per_method_sd["dit630"].values()))), 4),
                        sd_logE_base_med=round(float(np.median(list(per_method_sd[base].values()))), 4),
                        delta_sd_med=round(ci["estimate"], 4),
                        delta_sd_ci_lo=round(ci["lo"], 4),
                        delta_sd_ci_hi=round(ci["hi"], 4),
                        wilcoxon_p=w["p"],
                    )
                )
    return tail_rows, var_rows


def compute_family_breakdowns(
    stress_rows: list[dict],
    val_rows: list[dict],
    conf_rows: list[dict],
    *,
    n_boot: int = 10_000,
) -> list[dict]:
    """Per-family paired ratios net/tsp_fill and net/ray across OOD Stress-126, VAL, and CONF25."""
    out: list[dict] = []
    panels = [
        ("OOD_STRESS", stress_rows, False, [(16, "none", "S1", 0), (16, "adam", "S3", 25), (16, "adam", "S3", 100), (16, "adam", "S3", 1000), (1, "adam", "S3", 100)]),
        ("VAL", val_rows, True, [(16, "none", "S1", 0), (16, "adam", "S3", 25), (16, "adam", "S3", 100)]),
        ("CONF25", conf_rows, False, [(16, "none", "S1", 0), (16, "adam", "S3", 25), (16, "adam", "S3", 100), (16, "sun", "S3", 25), (16, "sun", "S3", 100)]),
    ]
    for ds_label, rows, merge_dup, cfgs in panels:
        families = sorted({shape_family(r["shape"]) for r in rows})
        for pool, solver, stage, iters in cfgs:
            for fam in families:
                sub = [r for r in rows if shape_family(r["shape"]) == fam]
                for base in BASELINES:
                    b = index_slice(sub, method=base, pool=pool, stage=stage, solver=solver, iterations=iters)
                    if not b:
                        continue
                    for net in ("dit630", "unet630", "old500", "selfsup"):
                        a = index_slice(sub, method=net, pool=pool, stage=stage, solver=solver, iterations=iters)
                        if not a:
                            continue
                        sa = paired_log_ratio_summary(a, b, "E_arclen", merge_val_duplicate=merge_dup, n_boot=n_boot)
                        sp = paired_log_ratio_summary(a, b, "E_param", merge_val_duplicate=merge_dup, n_boot=n_boot)
                        sj = paired_log_ratio_summary(a, b, "jerk_constant", merge_val_duplicate=merge_dup, n_boot=n_boot)
                        out.append(
                            dict(
                                dataset=ds_label,
                                family=fam,
                                pool=pool,
                                solver=solver,
                                stage=stage,
                                iterations=iters,
                                baseline=base,
                                network=net,
                                n_units=sa["n_units"],
                                e_arc_ratio=round(sa["ratio_median"], 4),
                                e_arc_ci_lo=round(sa["ratio_ci_lo"], 4),
                                e_arc_ci_hi=round(sa["ratio_ci_hi"], 4),
                                e_arc_units_better=sa["units_better"],
                                e_arc_p=sa["wilcoxon_p"],
                                e_param_ratio=round(sp["ratio_median"], 4),
                                jerk_ratio=round(sj["ratio_median"], 4),
                                small_n=sa["small_n"],
                            )
                        )
    return out


def compute_miso_sbo_offline(
    datasets: dict[str, tuple[list[dict], bool, bool]],
    *,
    n_boot: int = 10_000,
) -> tuple[list[dict], list[dict]]:
    """Offline MISO Selection-Before-Optimization (SBO) using strictly pre-solver S1/S2 energy.

    Selection rule (zero peeking at solver output):
      - Unconstrained (VAL, CONF25, OOD_STRESS): choose between tsp_fill and net by lower
        E_arclen at stage S1 (raw start-projected executable trajectory).
      - Obstacles (OBS_4LAYOUTS): choose by S2 feasibility first, then lower E_arclen at S2.
    Also evaluates the post-hoc complementarity oracle min(tsp_fill, net) at the target S3 budget.
    """
    summary_rows: list[dict] = []
    contrast_rows: list[dict] = []
    specs = [
        ("VAL", "adam", 1, (0, 25, 100, 1000)),
        ("VAL", "adam", 16, (0, 25, 100, 1000)),
        ("CONF25", "adam", 1, (0, 25, 100, 1000)),
        ("CONF25", "adam", 16, (0, 25, 100, 1000)),
        ("CONF25", "sun", 16, (25, 100, 600)),
        ("OOD_STRESS", "adam", 16, (0, 25, 100, 1000)),
        ("OBS_4LAYOUTS", "adam", 16, (25, 100)),
    ]
    for ds_label, solver, pool, iter_list in specs:
        if ds_label not in datasets:
            continue
        rows, merge_dup, is_obs = datasets[ds_label]
        key_fn = (
            (lambda r: (r["shape"], r["layout"], r["seed"]))
            if is_obs
            else (lambda r: (r["shape"], r["seed"]))
        )
        sel_stage = "S2" if is_obs else "S1"
        cluster_fn = (lambda u: shape_family(u)) if ds_label == "OOD_STRESS" else None

        sel_tsp = index_slice(rows, method="tsp_fill", pool=pool, stage=sel_stage, solver="none", iterations=0, key_fn=key_fn)
        sel_net = index_slice(rows, method="dit630", pool=pool, stage=sel_stage, solver="none", iterations=0, key_fn=key_fn)
        keys = verify_start_pairing(sel_tsp, sel_net)

        # Pre-solver selection decision (identical across all downstream iterations K)
        chosen: dict[tuple, str] = {}
        for k in keys:
            rt, rn = sel_tsp[k], sel_net[k]
            if is_obs and (rt["feasible"] != rn["feasible"]):
                chosen[k] = "dit630" if rn["feasible"] else "tsp_fill"
            else:
                chosen[k] = "dit630" if rn["E_arclen"] < rt["E_arclen"] else "tsp_fill"
        frac_net_picked = sum(1 for v in chosen.values() if v == "dit630") / len(keys)

        for iters in iter_list:
            st = sel_stage if iters == 0 else "S3"
            sv = "none" if iters == 0 else solver
            sl_tsp = index_slice(rows, method="tsp_fill", pool=pool, stage=st, solver=sv, iterations=iters, key_fn=key_fn)
            sl_net = index_slice(rows, method="dit630", pool=pool, stage=st, solver=sv, iterations=iters, key_fn=key_fn)
            verify_start_pairing(sl_tsp, sl_net)

            sl_sbo = {k: (sl_net[k] if chosen[k] == "dit630" else sl_tsp[k]) for k in keys}
            sl_oracle: dict[tuple, dict] = {}
            for k in keys:
                rt, rn = sl_tsp[k], sl_net[k]
                if is_obs and (rt["feasible"] != rn["feasible"]):
                    sl_oracle[k] = rn if rn["feasible"] else rt
                else:
                    sl_oracle[k] = rn if rn["E_arclen"] <= rt["E_arclen"] else rt

            for label, sl in (("tsp_fill", sl_tsp), ("dit630", sl_net), ("miso_sbo", sl_sbo), ("oracle_min", sl_oracle)):
                recs = [sl[k] for k in keys]
                ratios = np.asarray([r["E_arclen"] / r["R_E_arclen"] for r in recs], dtype=np.float64)
                feas_rate = sum(1 for r in recs if r["feasible"]) / len(recs)
                succ2 = sum(1 for r in recs if r["feasible"] and (r["E_arclen"] / r["R_E_arclen"]) <= 2.0) / len(recs)
                summary_rows.append(
                    dict(
                        dataset=ds_label,
                        solver=solver,
                        pool=pool,
                        iterations=iters,
                        policy=label,
                        n_pairs=len(keys),
                        frac_picked_dit630=round(frac_net_picked, 4) if label == "miso_sbo" else float("nan"),
                        feasible_rate=round(feas_rate, 4),
                        e_arc_over_R_p50=round(float(np.quantile(ratios, 0.50)), 4),
                        e_arc_over_R_p90=round(float(np.quantile(ratios, 0.90)), 4),
                        e_arc_over_R_p95=round(float(np.quantile(ratios, 0.95)), 4),
                        e_arc_over_R_max=round(float(np.max(ratios)), 4),
                        succ_le_2p0R=round(succ2, 4),
                    )
                )

            for policy_name, sl_pol in (("miso_sbo", sl_sbo), ("oracle_min", sl_oracle)):
                for ref_name, sl_ref in (("tsp_fill", sl_tsp), ("dit630", sl_net)):
                    sa = paired_log_ratio_summary(
                        sl_pol,
                        sl_ref,
                        "E_arclen",
                        merge_val_duplicate=merge_dup,
                        cluster_fn=cluster_fn,
                        n_boot=n_boot,
                    )
                    sp = paired_log_ratio_summary(
                        sl_pol,
                        sl_ref,
                        "E_param",
                        merge_val_duplicate=merge_dup,
                        cluster_fn=cluster_fn,
                        n_boot=n_boot,
                    )
                    contrast_rows.append(
                        dict(
                            dataset=ds_label,
                            solver=solver,
                            pool=pool,
                            iterations=iters,
                            policy=policy_name,
                            vs_method=ref_name,
                            n_pairs=sa["n_pairs"],
                            n_units=sa["n_units"],
                            e_arc_ratio=round(sa["ratio_median"], 4),
                            e_arc_ci_lo=round(sa["ratio_ci_lo"], 4),
                            e_arc_ci_hi=round(sa["ratio_ci_hi"], 4),
                            units_better=sa["units_better"],
                            units_worse=sa["units_worse"],
                            wilcoxon_p=sa["wilcoxon_p"],
                            cluster_sign_flip_p=sa["cluster_sign_flip_p"],
                            e_param_ratio=round(sp["ratio_median"], 4),
                        )
                    )
    return summary_rows, contrast_rows


def compute_wallclock_v2_and_solvers(
    val_rows: list[dict],
    conf_rows: list[dict],
    v2_val_rows: list[dict],
    v2_conf_rows: list[dict],
    e22t_medians: dict[tuple[str, str, int, int], dict],
    e62t_medians: dict[tuple[str, str, int, int], dict],
    *,
    n_boot: int = 10_000,
) -> list[dict]:
    """Compare V2 fast-inference networks, selfsup, and Sun FM-Stein at matched-or-faster wall time.

    Time budgets come from measured timing CSVs (e6_2_time_val for *_c1, e2_2t_time_val for
    base models, selfsup, tsp_fill, ray, and Sun). When a comparison uses an intermediate
    iteration count (e.g., K=75 or K=150 in e6_2_cfg_conf), its time is linearly interpolated
    between the surrounding measured e6_2_time_val points (25->100 or 100->500) and explicitly
    flagged as ``time_source='interpolated_from_measured'``.
    """

    def _time_est(solver: str, method: str, pool: int, iters: int) -> tuple[float, str]:
        src = e62t_medians if method.endswith("_c1") else e22t_medians
        key = (solver, method, pool, iters)
        if key in src:
            return src[key]["median_s"], "measured"
        # Linear interpolation between measured anchor points
        anchors = sorted(k[3] for k in src if k[:3] == (solver, method, pool))
        for lo, hi in zip(anchors, anchors[1:]):
            if lo < iters < hi:
                t_lo = src[(solver, method, pool, lo)]["median_s"]
                t_hi = src[(solver, method, pool, hi)]["median_s"]
                frac = (iters - lo) / (hi - lo)
                return t_lo + frac * (t_hi - t_lo), f"interp_{lo}_{hi}"
        raise KeyError(f"No measured or interpolatable time for {key}")

    # Each comparison: (label, dataset, solver_a, method_a, iters_a, solver_b, method_b, iters_b, pool)
    comparisons = [
        # --- V2 fast CFG=1 + Adam vs tsp_fill + Adam (matched-or-faster wall clock!) ---
        ("V2_dit_c1@25_vs_tsp@0", "VAL", "adam", "dit630_c1", 25, "adam", "tsp_fill", 0, 16),
        ("V2_dit_c1@25_vs_tsp@25", "VAL", "adam", "dit630_c1", 25, "adam", "tsp_fill", 25, 16),
        ("V2_dit_c1@75_vs_tsp@25", "VAL", "adam", "dit630_c1", 75, "adam", "tsp_fill", 25, 16),
        ("V2_dit_c1@100_vs_tsp@100", "VAL", "adam", "dit630_c1", 100, "adam", "tsp_fill", 100, 16),
        ("V2_dit_c1@150_vs_tsp@100", "VAL", "adam", "dit630_c1", 150, "adam", "tsp_fill", 100, 16),
        ("V2_old_c1@25_vs_tsp@25", "VAL", "adam", "old500_c1", 25, "adam", "tsp_fill", 25, 16),
        ("V2_old_c1@100_vs_tsp@100", "VAL", "adam", "old500_c1", 100, "adam", "tsp_fill", 100, 16),
        ("V2_old_c1@150_vs_tsp@100", "VAL", "adam", "old500_c1", 150, "adam", "tsp_fill", 100, 16),
        ("V2_unet_c1@25_vs_tsp@25", "VAL", "adam", "unet630_c1", 25, "adam", "tsp_fill", 25, 16),
        ("V2_unet_c1@100_vs_tsp@100", "VAL", "adam", "unet630_c1", 100, "adam", "tsp_fill", 100, 16),
        ("V2_unet_c1@150_vs_tsp@100", "VAL", "adam", "unet630_c1", 150, "adam", "tsp_fill", 100, 16),
        ("V2_dit_c1@25_vs_ray@100", "VAL", "adam", "dit630_c1", 25, "adam", "ray", 100, 16),
        ("V2_dit_c1@100_vs_ray@200", "VAL", "adam", "dit630_c1", 100, "adam", "ray", 200, 16),
        # Same on CONF25 (seeds 0-2 exact start-paired between e6_2_cfg_conf and e2_5_curves_conf!)
        ("V2_dit_c1@25_vs_tsp@0", "CONF25", "adam", "dit630_c1", 25, "adam", "tsp_fill", 0, 16),
        ("V2_dit_c1@25_vs_tsp@25", "CONF25", "adam", "dit630_c1", 25, "adam", "tsp_fill", 25, 16),
        ("V2_dit_c1@75_vs_tsp@25", "CONF25", "adam", "dit630_c1", 75, "adam", "tsp_fill", 25, 16),
        ("V2_dit_c1@100_vs_tsp@100", "CONF25", "adam", "dit630_c1", 100, "adam", "tsp_fill", 100, 16),
        ("V2_dit_c1@150_vs_tsp@100", "CONF25", "adam", "dit630_c1", 150, "adam", "tsp_fill", 100, 16),
        ("V2_old_c1@25_vs_tsp@25", "CONF25", "adam", "old500_c1", 25, "adam", "tsp_fill", 25, 16),
        ("V2_old_c1@100_vs_tsp@100", "CONF25", "adam", "old500_c1", 100, "adam", "tsp_fill", 100, 16),
        ("V2_old_c1@150_vs_tsp@100", "CONF25", "adam", "old500_c1", 150, "adam", "tsp_fill", 100, 16),
        ("V2_unet_c1@25_vs_tsp@25", "CONF25", "adam", "unet630_c1", 25, "adam", "tsp_fill", 25, 16),
        ("V2_unet_c1@100_vs_tsp@100", "CONF25", "adam", "unet630_c1", 100, "adam", "tsp_fill", 100, 16),
        ("V2_unet_c1@150_vs_tsp@100", "CONF25", "adam", "unet630_c1", 150, "adam", "tsp_fill", 100, 16),
        ("V2_dit_c1@25_vs_ray@100", "CONF25", "adam", "dit630_c1", 25, "adam", "ray", 100, 16),
        ("V2_dit_c1@100_vs_ray@200", "CONF25", "adam", "dit630_c1", 100, "adam", "ray", 200, 16),
        # --- Ultra-fast 1-step selfsup + Adam vs ray and tsp_fill ---
        ("selfsup@25_vs_ray@25", "CONF25", "adam", "selfsup", 25, "adam", "ray", 25, 16),
        ("selfsup@100_vs_ray@100", "CONF25", "adam", "selfsup", 100, "adam", "ray", 100, 16),
        ("selfsup@100_vs_tsp@25", "CONF25", "adam", "selfsup", 100, "adam", "tsp_fill", 25, 16),
        ("selfsup@200_vs_tsp@100", "CONF25", "adam", "selfsup", 200, "adam", "tsp_fill", 100, 16),
        # --- Expensive solver: Sun FM-Stein at equal-or-faster wall clock ---
        ("sun_dit@25_vs_tsp@25", "VAL", "sun", "dit630", 25, "sun", "tsp_fill", 25, 16),
        ("sun_dit@25_vs_tsp@100", "VAL", "sun", "dit630", 25, "sun", "tsp_fill", 100, 16),
        ("sun_dit@100_vs_tsp@100", "VAL", "sun", "dit630", 100, "sun", "tsp_fill", 100, 16),
        ("sun_dit@100_vs_ray@500", "VAL", "sun", "dit630", 100, "sun", "ray", 500, 16),
        ("sun_dit@25_vs_tsp@25", "CONF25", "sun", "dit630", 25, "sun", "tsp_fill", 25, 16),
        ("sun_dit@25_vs_tsp@100", "CONF25", "sun", "dit630", 25, "sun", "tsp_fill", 100, 16),
        ("sun_dit@100_vs_tsp@100", "CONF25", "sun", "dit630", 100, "sun", "tsp_fill", 100, 16),
        ("sun_dit@100_vs_tsp@500", "CONF25", "sun", "dit630", 100, "sun", "tsp_fill", 500, 16),
        ("sun_dit@100_vs_ray@500", "CONF25", "sun", "dit630", 100, "sun", "ray", 500, 16),
        ("sun_old@25_vs_tsp@100", "CONF25", "sun", "old500", 25, "sun", "tsp_fill", 100, 16),
        ("sun_old@100_vs_tsp@100", "CONF25", "sun", "old500", 100, "sun", "tsp_fill", 100, 16),
        ("sun_unet@25_vs_tsp@100", "CONF25", "sun", "unet630", 25, "sun", "tsp_fill", 100, 16),
    ]

    out: list[dict] = []
    for label, ds, sa, ma, ia, sb, mb, ib, pool in comparisons:
        merge_dup = ds == "VAL"
        rows_base = val_rows if ds == "VAL" else conf_rows
        rows_v2 = v2_val_rows if ds == "VAL" else v2_conf_rows
        rows_a = rows_v2 if ma.endswith("_c1") else rows_base
        rows_b = rows_v2 if mb.endswith("_c1") else rows_base

        st_a, sv_a = ("S1", "none") if ia == 0 else ("S3", sa)
        st_b, sv_b = ("S1", "none") if ib == 0 else ("S3", sb)
        sl_a = index_slice(rows_a, method=ma, pool=pool, stage=st_a, solver=sv_a, iterations=ia)
        sl_b = index_slice(rows_b, method=mb, pool=pool, stage=st_b, solver=sv_b, iterations=ib)
        if not sl_a or not sl_b:
            continue
        ta, ta_src = _time_est(sa, ma, pool, ia)
        tb, tb_src = _time_est(sb, mb, pool, ib)

        s_arc = paired_log_ratio_summary(sl_a, sl_b, "E_arclen", merge_val_duplicate=merge_dup, n_boot=n_boot)
        s_par = paired_log_ratio_summary(sl_a, sl_b, "E_param", merge_val_duplicate=merge_dup, n_boot=n_boot)
        s_jrk = paired_log_ratio_summary(sl_a, sl_b, "jerk_constant", merge_val_duplicate=merge_dup, n_boot=n_boot)
        w2, l2, m2, _ = strict_dominance_counts(sl_a, sl_b, ("E_arclen", "jerk_constant"))
        out.append(
            dict(
                comparison=label,
                dataset=ds,
                method_a=f"{ma}@{ia}({sa})",
                method_b=f"{mb}@{ib}({sb})",
                time_a_s=round(ta, 4),
                time_a_src=ta_src,
                time_b_s=round(tb, 4),
                time_b_src=tb_src,
                time_ratio_a_over_b=round(ta / tb, 3),
                n_units=s_arc["n_units"],
                e_arc_ratio=round(s_arc["ratio_median"], 4),
                e_arc_ci_lo=round(s_arc["ratio_ci_lo"], 4),
                e_arc_ci_hi=round(s_arc["ratio_ci_hi"], 4),
                e_arc_units_better=s_arc["units_better"],
                e_arc_p=s_arc["wilcoxon_p"],
                e_param_ratio=round(s_par["ratio_median"], 4),
                e_param_ci_lo=round(s_par["ratio_ci_lo"], 4),
                e_param_ci_hi=round(s_par["ratio_ci_hi"], 4),
                jerk_ratio=round(s_jrk["ratio_median"], 4),
                joint_ej_wins=w2,
                joint_ej_losses=l2,
                joint_ej_mixed=m2,
            )
        )
    return out


def compute_solver_independence_matrix(
    conf_rows: list[dict],
    tsvec_free_conf: list[dict],
    tsvec_b100_conf: list[dict],
    *,
    n_boot: int = 10_000,
) -> list[dict]:
    """Compare the SAME learned priors across Adam, Sun, TSVEC-free, and TSVEC-b100 on CONF25."""
    regimes = [
        ("adam", conf_rows, 25),
        ("adam", conf_rows, 100),
        ("adam", conf_rows, 1000),
        ("sun", conf_rows, 25),
        ("sun", conf_rows, 100),
        ("sun", conf_rows, 600),
        ("tsvec_free", tsvec_free_conf, 25),
        ("tsvec_free", tsvec_free_conf, 100),
        ("tsvec_free", tsvec_free_conf, 1000),
        ("tsvec_b100", tsvec_b100_conf, 25),
        ("tsvec_b100", tsvec_b100_conf, 100),
        ("tsvec_b100", tsvec_b100_conf, 1000),
    ]
    out: list[dict] = []
    for label, rows, iters in regimes:
        sv = "tsvec" if label.startswith("tsvec") else label
        for base in BASELINES:
            b = index_slice(rows, method=base, pool=16, stage="S3", solver=sv, iterations=iters)
            if not b:
                continue
            for net in NETWORKS:
                a = index_slice(rows, method=net, pool=16, stage="S3", solver=sv, iterations=iters)
                if not a:
                    continue
                sa = paired_log_ratio_summary(a, b, "E_arclen", merge_val_duplicate=False, n_boot=n_boot)
                sp = paired_log_ratio_summary(a, b, "E_param", merge_val_duplicate=False, n_boot=n_boot)
                out.append(
                    dict(
                        solver_regime=label,
                        iterations=iters,
                        baseline=base,
                        network=net,
                        n_units=sa["n_units"],
                        e_arc_ratio=round(sa["ratio_median"], 4),
                        e_arc_ci_lo=round(sa["ratio_ci_lo"], 4),
                        e_arc_ci_hi=round(sa["ratio_ci_hi"], 4),
                        e_arc_units_better=sa["units_better"],
                        e_arc_p=sa["wilcoxon_p"],
                        e_param_ratio=round(sp["ratio_median"], 4),
                        e_param_ci_lo=round(sp["ratio_ci_lo"], 4),
                        e_param_ci_hi=round(sp["ratio_ci_hi"], 4),
                    )
                )
    return out


def make_summary_figure(
    out_path: Path,
    *,
    conf_rows: list[dict],
    v2_conf_rows: list[dict],
    e22t_medians: dict[tuple[str, str, int, int], dict],
    e62t_medians: dict[tuple[str, str, int, int], dict],
    family_rows: list[dict],
    miso_summary: list[dict],
    joint_rows: list[dict],
) -> None:
    """Create a 4-panel evidence-map figure in the project's clean white style."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#cccccc",
            "axes.labelcolor": "#1A1A2E",
            "xtick.color": "#555555",
            "ytick.color": "#555555",
            "text.color": "#1A1A2E",
            "font.size": 9,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.patch.set_facecolor("white")

    # --- Panel A: Anytime wall-clock curves on CONF25 (N=16, Adam V2 + Sun) ---
    ax = axes[0, 0]

    def _med_ratio(rows: list[dict], method: str, solver: str, iters: int) -> float:
        st = "S1" if iters == 0 else "S3"
        sv = "none" if iters == 0 else solver
        sl = index_slice(rows, method=method, pool=16, stage=st, solver=sv, iterations=iters)
        # Merge R_E_arclen from conf_rows if missing (v2_conf_rows omits R_E_arclen)
        ref_sl = index_slice(conf_rows, method="tsp_fill", pool=16, stage="S1", solver="none", iterations=0)
        vals = [sl[k]["E_arclen"] / ref_sl[k]["R_E_arclen"] for k in sorted(sl)]
        return float(np.median(vals))

    def _t_val(solver: str, method: str, iters: int) -> float:
        src = e62t_medians if method.endswith("_c1") else e22t_medians
        key = (solver, method, 16, iters)
        if key in src:
            return src[key]["median_s"]
        anchors = sorted(k[3] for k in src if k[:3] == (solver, method, 16))
        for lo, hi in zip(anchors, anchors[1:]):
            if lo < iters < hi:
                t_lo = src[(solver, method, 16, lo)]["median_s"]
                t_hi = src[(solver, method, 16, hi)]["median_s"]
                return t_lo + (iters - lo) / (hi - lo) * (t_hi - t_lo)
        return float("nan")

    adam_series = [
        ("dit630_c1 + Adam (V2)", v2_conf_rows, "dit630_c1", "adam", [0, 25, 100, 200], "#00C853", "o", "-"),
        ("dit630 + Adam (CFG=2)", conf_rows, "dit630", "adam", [0, 25, 100, 500], "#1565C0", "s", "--"),
        ("tsp_fill + Adam", conf_rows, "tsp_fill", "adam", [0, 25, 100, 500], "#E65100", "^", "-"),
        ("ray + Adam", conf_rows, "ray", "adam", [0, 25, 100, 500], "#757575", "d", ":"),
        ("dit630 + Sun FM-Stein", conf_rows, "dit630", "sun", [0, 25, 100], "#00897B", "P", "-."),
        ("tsp_fill + Sun FM-Stein", conf_rows, "tsp_fill", "sun", [0, 25, 100], "#AD1457", "X", "-."),
    ]
    for name, src_rows, meth, sv, its, col, mk, ls in adam_series:
        xs = [_t_val(sv, meth, k) for k in its]
        ys = [_med_ratio(src_rows, meth, sv, k) for k in its]
        ax.plot(xs, ys, marker=mk, linestyle=ls, color=col, lw=2.0, markersize=5.5, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Measured / VAL-interpolated wall-clock time (s, N=16)")
    ax.set_ylabel("Median E_arclen / R* on CONF25 (lower is better)")
    ax.set_title("A. Anytime Trade-off: Fast V2 Inference & Sun vs Baselines (CONF25)")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(fontsize=7.5, frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper right")

    # --- Panel B: OOD Stress-126 per-family dit630 / tsp_fill (N=16, Adam 100) ---
    ax = axes[0, 1]
    ood_sub = [
        r
        for r in family_rows
        if r["dataset"] == "OOD_STRESS"
        and r["network"] == "dit630"
        and r["baseline"] == "tsp_fill"
        and r["pool"] == 16
        and r["solver"] == "adam"
        and r["iterations"] == 100
    ]
    ood_sub.sort(key=lambda r: r["e_arc_ratio"])
    fams = [r["family"] for r in ood_sub]
    y_pos = np.arange(len(fams))
    vals = np.array([r["e_arc_ratio"] for r in ood_sub], dtype=np.float64)
    lo = np.array([r["e_arc_ci_lo"] for r in ood_sub], dtype=np.float64)
    hi = np.array([r["e_arc_ci_hi"] for r in ood_sub], dtype=np.float64)
    colors = ["#00C853" if h < 1.0 else ("#D32F2F" if l > 1.0 else "#1565C0") for l, h in zip(lo, hi)]
    ax.axvline(1.0, color="#444444", linestyle="--", lw=1.2)
    ax.errorbar(
        vals,
        y_pos,
        xerr=[vals - lo, hi - vals],
        fmt="o",
        ecolor="#555555",
        capsize=3,
        markersize=6,
        color="#1A1A2E",
        zorder=3,
    )
    for y, v, c, r in zip(y_pos, vals, colors, ood_sub):
        ax.scatter([v], [y], color=c, s=55, zorder=4)
        ax.text(max(hi[int(y)] * 1.04, 1.05), y, f"{v:.2f}x ({r['e_arc_units_better']}/18)", va="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(fams)
    ax.set_xlim(0.42, 16.0)
    ax.set_xlabel("Paired median ratio E_arclen(dit630) / E_arclen(tsp_fill) (< 1 favors prior)")
    ax.set_title("B. OOD Stress-126 by Family (N=16, Adam 100): Anti-TSP vs Hollow Rings")
    ax.grid(True, axis="x", alpha=0.2)

    # --- Panel C: Offline MISO-SBO (tsp_fill + dit630) p50 and p90 ---
    ax = axes[1, 0]
    miso_panels = [
        ("CONF25\nAdam 100", "CONF25", "adam", 16, 100),
        ("OOD-126\nAdam 100", "OOD_STRESS", "adam", 16, 100),
        ("Obstacles\nAdam 100", "OBS_4LAYOUTS", "adam", 16, 100),
        ("CONF25\nSun 100", "CONF25", "sun", 16, 100),
    ]
    pol_styles = [
        ("tsp_fill", "tsp_fill", "#E65100"),
        ("dit630", "dit630", "#1565C0"),
        ("miso_sbo", "MISO-SBO (pre-solver)", "#00C853"),
        ("oracle_min", "Oracle min", "#7B1FA2"),
    ]
    x_grp = np.arange(len(miso_panels))
    width = 0.19
    miso_idx = {(r["dataset"], r["solver"], r["pool"], r["iterations"], r["policy"]): r for r in miso_summary}
    for j, (pol, lbl, col) in enumerate(pol_styles):
        p90s = [miso_idx[(ds, sv, pl, it, pol)]["e_arc_over_R_p90"] for _, ds, sv, pl, it in miso_panels]
        p50s = [miso_idx[(ds, sv, pl, it, pol)]["e_arc_over_R_p50"] for _, ds, sv, pl, it in miso_panels]
        offs = x_grp + (j - 1.5) * width
        ax.bar(offs, p90s, width=width * 0.92, color=col, alpha=0.35, edgecolor=col, lw=1.0)
        ax.bar(offs, p50s, width=width * 0.92, color=col, alpha=0.90, label=lbl)
    ax.axhline(2.0, color="#555555", linestyle=":", lw=1.0)
    ax.set_xticks(x_grp)
    ax.set_xticklabels([p[0] for p in miso_panels])
    ax.set_yscale("log")
    ax.set_ylabel("E_arclen / R* (solid: median, faded: p90 tail)")
    ax.set_title("C. Offline MISO Selection-Before-Optimization: Tail-Risk Reduction")
    ax.grid(True, axis="y", alpha=0.2)
    ax.legend(fontsize=7.5, frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper left")

    # --- Panel D: Joint Multi-Objective Dominance (E_arclen & jerk_constant) ---
    ax = axes[1, 1]
    dom_specs = [
        ("CONF25 N=1\nAdam 25 vs ray", "CONF25", "adam", 1, 25, "ray", "dit630"),
        ("CONF25 N=1\nAdam 25 vs tsp", "CONF25", "adam", 1, 25, "tsp_fill", "dit630"),
        ("CONF25 N=16\nAdam 100 vs tsp", "CONF25", "adam", 16, 100, "tsp_fill", "dit630"),
        ("CONF25 N=16\nSun 25 vs tsp", "CONF25", "sun", 16, 25, "tsp_fill", "dit630"),
        ("CONF25 N=16\nTSVEC-free 25 vs tsp", "CONF25_TSVEC_FREE", "tsvec", 16, 25, "tsp_fill", "dit630"),
        ("OOD-126 N=16\nAdam 100 vs tsp", "OOD_STRESS", "adam", 16, 100, "tsp_fill", "dit630"),
        ("Obstacles N=16\nAdam 100 vs tsp", "OBS_4LAYOUTS", "adam", 16, 100, "tsp_fill", "dit630"),
    ]
    j_idx = {
        (r["dataset"], r["solver"], r["pool"], r["iterations"], r["baseline"], r["network"]): r
        for r in joint_rows
    }
    labels_d = [s[0] for s in dom_specs]
    y_d = np.arange(len(dom_specs))
    win_pct = np.array([100.0 * j_idx[s[1:]]["wins_ej"] / j_idx[s[1:]]["n_pairs"] for s in dom_specs])
    mix_pct = np.array([100.0 * j_idx[s[1:]]["mixed_ej"] / j_idx[s[1:]]["n_pairs"] for s in dom_specs])
    los_pct = np.array([100.0 * j_idx[s[1:]]["losses_ej"] / j_idx[s[1:]]["n_pairs"] for s in dom_specs])
    ax.barh(y_d, win_pct, color="#00C853", alpha=0.88, label="Strict win (lower E & lower jerk)")
    ax.barh(y_d, mix_pct, left=win_pct, color="#CFD8DC", alpha=0.9, label="Mixed / trade-off")
    ax.barh(y_d, los_pct, left=win_pct + mix_pct, color="#D32F2F", alpha=0.82, label="Strict loss")
    for y, wp, lp in zip(y_d, win_pct, los_pct):
        if wp >= 10:
            ax.text(wp / 2, y, f"{wp:.0f}%", va="center", ha="center", fontsize=8, color="#1A1A2E", fontweight="bold")
        if lp >= 10:
            ax.text(100 - lp / 2, y, f"{lp:.0f}%", va="center", ha="center", fontsize=8, color="white", fontweight="bold")
    ax.set_yticks(y_d)
    ax.set_yticklabels(labels_d, fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(dom_specs) - 0.35)
    ax.set_xlabel("Share of paired instances (%)")
    ax.set_title("D. Joint Dominance (E_arclen & Jerk; Feasibility-First on Obstacles)", pad=22)
    ax.legend(
        fontsize=7.5,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
    )
    ax.invert_yaxis()

    for a in axes.flat:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def run_all(out_dir: Path, runs_dir: Path = RUNS_DIR, codex_csv: Path | None = None, n_boot: int = 10_000) -> dict:
    """Run all evidence-map computations read-only and write CSVs + summary JSON + figure."""
    val_rows = load_curves(runs_dir / "e2_1_curves_val" / "curves.csv")
    conf_rows = load_curves(runs_dir / "e2_5_curves_conf" / "curves.csv")
    stress_rows = load_curves(runs_dir / "e2_3_stress" / "curves.csv")
    obs_rows: list[dict] = []
    for lay in OBSTACLE_LAYOUTS:
        obs_rows.extend(load_curves(runs_dir / f"e2_3_{lay}" / "curves.csv"))

    v2_val_rows = load_curves(runs_dir / "e6_2_cfg_val" / "curves.csv", seeds={0, 1, 2})
    v2_conf_rows = load_curves(runs_dir / "e6_2_cfg_conf" / "curves.csv", seeds={0, 1, 2})
    tsvec_free_conf = load_curves(runs_dir / "e2_5t_tsvec_free_conf" / "curves.csv")
    tsvec_b100_conf = load_curves(runs_dir / "e2_5t_tsvec_b100_conf" / "curves.csv")

    e22t_medians = load_timing_medians(runs_dir / "e2_2t_time_val" / "timing.csv")
    e62t_medians = load_timing_medians(runs_dir / "e6_2_time_val" / "timing.csv")

    datasets = {
        "VAL": (val_rows, True, False),
        "CONF25": (conf_rows, False, False),
        "CONF25_TSVEC_FREE": (tsvec_free_conf, False, False),
        "OOD_STRESS": (stress_rows, False, False),
        "OBS_4LAYOUTS": (obs_rows, True, True),
    }

    codex_check = None
    if codex_csv is not None and codex_csv.exists():
        codex_check = verify_codex_joint_csv(conf_rows, codex_csv)

    joint_rows = compute_joint_dominance_table(datasets, n_boot=n_boot)
    tail_rows, var_rows = compute_tail_risk_and_variance(datasets)
    family_rows = compute_family_breakdowns(stress_rows, val_rows, conf_rows, n_boot=n_boot)
    miso_summary, miso_contrasts = compute_miso_sbo_offline(datasets, n_boot=n_boot)
    wallclock_rows = compute_wallclock_v2_and_solvers(
        val_rows, conf_rows, v2_val_rows, v2_conf_rows, e22t_medians, e62t_medians, n_boot=n_boot
    )
    solver_rows = compute_solver_independence_matrix(conf_rows, tsvec_free_conf, tsvec_b100_conf, n_boot=n_boot)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "joint_dominance.csv", joint_rows)
    write_csv(out_dir / "tail_risk.csv", tail_rows)
    write_csv(out_dir / "start_variance.csv", var_rows)
    write_csv(out_dir / "family_breakdown.csv", family_rows)
    write_csv(out_dir / "miso_sbo_summary.csv", miso_summary)
    write_csv(out_dir / "miso_sbo_contrasts.csv", miso_contrasts)
    write_csv(out_dir / "wallclock_v2_solvers.csv", wallclock_rows)
    write_csv(out_dir / "solver_independence_conf25.csv", solver_rows)

    make_summary_figure(
        out_dir / "fig_prior_evidence_map.png",
        conf_rows=conf_rows,
        v2_conf_rows=v2_conf_rows,
        e22t_medians=e22t_medians,
        e62t_medians=e62t_medians,
        family_rows=family_rows,
        miso_summary=miso_summary,
        joint_rows=joint_rows,
    )

    meta = dict(
        status="exploratory_post_hoc_read_only",
        n_boot=n_boot,
        codex_joint_check=codex_check,
        counts=dict(
            joint_dominance=len(joint_rows),
            tail_risk=len(tail_rows),
            start_variance=len(var_rows),
            family_breakdown=len(family_rows),
            miso_sbo_summary=len(miso_summary),
            miso_sbo_contrasts=len(miso_contrasts),
            wallclock_v2_solvers=len(wallclock_rows),
            solver_independence_conf25=len(solver_rows),
        ),
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the read-only exploratory evidence map of learned ergodic prior advantages."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=RESEARCH_DIR / "prior_advantages",
        help="Output directory for CSV tables, meta.json, and fig_prior_evidence_map.png.",
    )
    parser.add_argument(
        "--runs_dir",
        type=Path,
        default=RUNS_DIR,
        help="Directory containing read-only run folders.",
    )
    parser.add_argument(
        "--codex_joint_csv",
        type=Path,
        default=RESEARCH_DIR / "codex_phase2" / "joint.csv",
        help="Optional path to codex_phase2/joint.csv for exact reproduction verification.",
    )
    parser.add_argument(
        "--n_boot",
        type=int,
        default=10_000,
        help="Number of cluster bootstrap replicates (default: 10000).",
    )
    args = parser.parse_args(argv)
    meta = run_all(args.out, runs_dir=args.runs_dir, codex_csv=args.codex_joint_csv, n_boot=args.n_boot)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
