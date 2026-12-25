"""E2.3 obstacle benchmark (VAL x 4 obstacle layouts) synthesis, failure-case diagnostics,
obstacle-penalty comparison against obstacle-free VAL, and publication figures.

Read-only on run directories and existing analyze_e2_ext outputs; CPU-only.

Usage:
    python thesis_architecture/research_2026_12/analyze_e23_obs_report.py \
        --out Kontext/2026-12-19_autonome_forschung/e2_main/obstacles_val
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

_HERE = pathlib.Path(__file__).resolve().parent
_THESIS = _HERE.parent
_REPO = _THESIS.parent
if str(_THESIS) not in sys.path:
    sys.path.insert(0, str(_THESIS))
if str(_THESIS / "evaluation_full_matrix") not in sys.path:
    sys.path.insert(0, str(_THESIS / "evaluation_full_matrix"))

from research_2026_12 import analyze_e2_ext  # noqa: E402
from research_2026_12.analyze_e27 import density  # noqa: E402
from research_2026_12.analyze_families_and_failures import shape_family  # noqa: E402
from research_2026_12.fingerprint import canonical_json  # noqa: E402
from research_2026_12.stats import cluster_bootstrap_ci, paired_unit_differences, wilcoxon_units  # noqa: E402

DEFAULT_RESEARCH = _REPO / "Kontext/2026-12-19_autonome_forschung"
DEFAULT_RUNS = DEFAULT_RESEARCH / "runs"
DEFAULT_E2_MAIN = DEFAULT_RESEARCH / "e2_main"
DEFAULT_OUT = DEFAULT_E2_MAIN / "obstacles_val"

LAYOUTS_ORDER = ("narrow_gate", "diagonal_barrier", "u_trap", "dice6")
LAYOUT_LABELS = {
    "narrow_gate": "Narrow gate",
    "diagonal_barrier": "Diagonal barrier",
    "u_trap": "U-trap (concave)",
    "dice6": "Dice-6 (6 circles)",
    "all_layouts": "All 4 layouts",
}
ARMS_ORDER = ("dit630", "unet630", "old500", "selfsup", "tsp_fill", "ray")
NETS_ALL = ("dit630", "unet630", "old500", "selfsup")
NETS_PRIMARY = ("dit630", "unet630", "old500")
FAMILIES_ORDER = ("glyph", "gmm", "ana_poly", "organic")
ARM_LABELS = {
    "dit630": "DiT (dit630)",
    "unet630": "U-Net (unet630)",
    "old500": "U-Net (old500)",
    "selfsup": "Self-sup",
    "tsp_fill": "tsp_fill",
    "ray": "ray",
}
ARM_COLORS = {
    "dit630": "#00C853",
    "unet630": "#1565C0",
    "old500": "#00838F",
    "selfsup": "#6A1B9A",
    "tsp_fill": "#E65100",
    "ray": "#616161",
}
STAGE_CHECKPOINTS = (
    ("S0", "none", 0),
    ("S1", "none", 0),
    ("S2", "none", 0),
    ("S3", "adam", 25),
    ("S3", "adam", 100),
    ("S3", "adam", 1000),
    ("S3", "tsvec", 25),
    ("S3", "tsvec", 100),
    ("S3", "tsvec", 1000),
)
DECOMP_STATES = (
    ("S2", "none", 0),
    ("S3", "adam", 25),
    ("S3", "adam", 100),
    ("S3", "adam", 1000),
    ("S3", "tsvec", 100),
    ("S3", "tsvec", 1000),
)


def make_white_inferno() -> LinearSegmentedColormap:
    """CLAUDE.md WHITE_INFERNO colormap (white fading into inferno)."""
    base = plt.get_cmap("inferno")
    colors = [base(x) for x in np.linspace(0.98, 0.08, 256)]
    colors[0] = (1.0, 1.0, 1.0, 1.0)
    for i in range(1, 32):
        t = i / 32.0
        r, g, b, _ = colors[i]
        colors[i] = (1.0 * (1.0 - t) + r * t, 1.0 * (1.0 - t) + g * t, 1.0 * (1.0 - t) + b * t, 1.0)
    return LinearSegmentedColormap.from_list("WHITE_INFERNO", colors)


def _read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: pathlib.Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    cols = fieldnames or list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _is_true(val: str | bool) -> bool:
    return val is True or str(val) == "True"


def _median_or_nan(vals: list[float]) -> float:
    arr = [float(v) for v in vals if math.isfinite(float(v))]
    return float(np.median(arr)) if arr else float("nan")


def _p90_or_nan(vals: list[float]) -> float:
    arr = [float(v) for v in vals if math.isfinite(float(v))]
    return float(np.percentile(arr, 90)) if arr else float("nan")


def _jerk_phys(row: dict[str, str]) -> float:
    length = float(row["length"])
    if length <= 1e-12:
        return float("nan")
    return float(row["jerk_constant"]) / (length ** 3)


def _acc_phys(row: dict[str, str]) -> float:
    length = float(row["length"])
    if length <= 1e-12:
        return float("nan")
    return float(row["acc_constant"]) / (length ** 2)


def load_obs_rows(
    runs_dir: pathlib.Path,
    layouts: tuple[str, ...] = LAYOUTS_ORDER,
    validate_full: bool = True,
) -> tuple[list[dict[str, str]], dict[str, pathlib.Path]]:
    """Load complete obstacle curve CSVs read-only and verify status/panel completeness."""
    all_rows: list[dict[str, str]] = []
    run_folders: dict[str, pathlib.Path] = {}
    run_names: list[str] = []
    for lay in layouts:
        name = f"e2_3_{lay}"
        folder = runs_dir / name
        status_path = folder / "status.json"
        if not status_path.exists():
            raise FileNotFoundError(f"missing status.json for {name}: {status_path}")
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st["complete_cells"] != st["total_cells"] or st["total_cells"] <= 0:
            raise ValueError(f"incomplete run {name}: {st}")
        rows = _read_csv(folder / "curves.csv")
        all_rows.extend(rows)
        run_folders[lay] = folder
        run_names.append(name)

    if validate_full and tuple(layouts) == LAYOUTS_ORDER:
        analyze_e2_ext.validate_panel("obs", all_rows)
        old_runs = analyze_e2_ext.RUNS
        try:
            analyze_e2_ext.RUNS = runs_dir
            analyze_e2_ext.check_manifests("obs", run_names, None)
        finally:
            analyze_e2_ext.RUNS = old_runs
    return all_rows, run_folders


def verify_obs_primary(
    rows: list[dict[str, str]],
    existing_primary_csv: pathlib.Path | None = None,
) -> dict:
    """Independently recompute registered F-OBS from curves.csv and compare with primary.csv."""
    recomputed = analyze_e2_ext.obs_primary(rows)
    out = {
        "n_tests": len(recomputed),
        "recomputed": [
            {
                "a": r["a"],
                "b": r["b"],
                "pool": int(r["pool"]),
                "iterations": int(r["iterations"]),
                "median_diff": float(r["median_diff"]),
                "ci_lo": float(r["ci_lo"]),
                "ci_hi": float(r["ci_hi"]),
                "p": float(r["p"]),
                "p_holm": float(r["p_holm"]),
                "reject_holm": bool(r["reject_holm"]),
                "feasible_a": float(r["feasible_a"]),
                "feasible_b": float(r["feasible_b"]),
                "n_both_feasible": int(r["n_both_feasible"]),
                "factor": float(r["factor"]) if "factor" in r and r["factor"] != "" else None,
            }
            for r in recomputed
        ],
        "verified_against_existing": False,
        "max_abs_diff_median": None,
        "max_abs_diff_p_holm": None,
    }
    if existing_primary_csv is not None and existing_primary_csv.exists():
        existing = _read_csv(existing_primary_csv)
        if len(existing) != len(recomputed):
            raise ValueError(f"primary.csv row count mismatch: {len(existing)} vs {len(recomputed)}")
        max_dm = 0.0
        max_dp = 0.0
        for rec, ex in zip(recomputed, existing):
            if (rec["a"], rec["b"], int(rec["pool"]), int(rec["iterations"])) != (
                ex["a"], ex["b"], int(ex["pool"]), int(ex["iterations"])
            ):
                raise ValueError(f"row order/key mismatch in primary.csv: {rec['a']} vs {ex['a']}")
            max_dm = max(max_dm, abs(float(rec["median_diff"]) - float(ex["median_diff"])))
            max_dp = max(max_dp, abs(float(rec["p_holm"]) - float(ex["p_holm"])))
        out["verified_against_existing"] = True
        out["max_abs_diff_median"] = max_dm
        out["max_abs_diff_p_holm"] = max_dp
    return out


def compute_stage_progression(
    rows: list[dict[str, str]],
    layouts: tuple[str, ...] = LAYOUTS_ORDER,
) -> list[dict]:
    """Summarize feasibility, collision, energy, repair cost, and P12 smoothness per stage."""
    groups: dict[tuple, list[dict[str, str]]] = defaultdict(list)
    allowed = set(STAGE_CHECKPOINTS)
    for r in rows:
        st = (r["stage"], r["solver"], int(r["iterations"]))
        if st not in allowed:
            continue
        lay = r["layout"]
        if lay not in layouts:
            continue
        key = (lay, r["method"], int(r["pool"]), *st)
        groups[key].append(r)
        groups[("all_layouts", r["method"], int(r["pool"]), *st)].append(r)

    out: list[dict] = []
    layout_scopes = (*layouts, "all_layouts") if len(layouts) > 1 else tuple(layouts)
    for lay in layout_scopes:
        for method in ARMS_ORDER:
            for pool in (1, 16):
                for stage, solver, it in STAGE_CHECKPOINTS:
                    part = groups.get((lay, method, pool, stage, solver, it), [])
                    if not part:
                        continue
                    feas_rows = [r for r in part if _is_true(r["feasible"])]
                    n = len(part)
                    n_units = len({density(r["shape"]) for r in part})
                    ratios_arc = [
                        math.exp(float(r["log_ratio_E_arclen"]))
                        for r in feas_rows
                        if r.get("log_ratio_E_arclen")
                    ]
                    ratios_par = [
                        math.exp(float(r["log_ratio_E_param"]))
                        for r in feas_rows
                        if r.get("log_ratio_E_param")
                    ]
                    beats_arc = [r for r in feas_rows if _is_true(r.get("beats_E_arclen", "False"))]
                    out.append({
                        "layout": lay,
                        "method": method,
                        "pool": pool,
                        "stage": stage,
                        "solver": solver,
                        "iterations": it,
                        "n_cells": n,
                        "n_units": n_units,
                        "feasible_rate": float(len(feas_rows) / n),
                        "collision_rate": float(sum(_is_true(r["collision"]) for r in part) / n),
                        "outside_rate": float(sum(float(r["outside"]) > 0.0 for r in part) / n),
                        "boundary_rate": float(sum(int(float(r["boundary"])) > 0 for r in part) / n),
                        "valid_pool_frac_med": _median_or_nan(
                            [float(r["spatially_valid_count"]) / pool for r in part]
                        ),
                        "E_arclen_med_all": _median_or_nan([float(r["E_arclen"]) for r in part]),
                        "E_arclen_med_feas": _median_or_nan([float(r["E_arclen"]) for r in feas_rows]),
                        "E_param_med_all": _median_or_nan([float(r["E_param"]) for r in part]),
                        "E_param_med_feas": _median_or_nan([float(r["E_param"]) for r in feas_rows]),
                        "ratio_R_arclen_feas": _median_or_nan(ratios_arc),
                        "ratio_R_param_feas": _median_or_nan(ratios_par),
                        "beats_R_arclen_feas_rate": float(len(beats_arc) / len(feas_rows)) if feas_rows else float("nan"),
                        "length_med_all": _median_or_nan([float(r["length"]) for r in part]),
                        "length_med_feas": _median_or_nan([float(r["length"]) for r in feas_rows]),
                        "correction_med": _median_or_nan([float(r["correction"]) for r in part]),
                        "polish_seconds_med": _median_or_nan([float(r["polish_seconds"]) for r in part]),
                        "polish_seconds_p90": _p90_or_nan([float(r["polish_seconds"]) for r in part]),
                        "polish_grad_calls_med": _median_or_nan([float(r["polish_grad_calls"]) for r in part]),
                        "jerk_param_med_feas": _median_or_nan([float(r["jerk_param"]) for r in feas_rows]),
                        "jerk_constant_med_feas": _median_or_nan([float(r["jerk_constant"]) for r in feas_rows]),
                        "jerk_phys_med_feas": _median_or_nan([_jerk_phys(r) for r in feas_rows]),
                        "acc_phys_med_feas": _median_or_nan([_acc_phys(r) for r in feas_rows]),
                        "curv95_med_feas": _median_or_nan([float(r["curvature_p95"]) for r in feas_rows]),
                    })
    return out


def _decompose_pair(
    cells_a: dict[tuple, dict[str, str]],
    cells_b: dict[tuple, dict[str, str]],
    metric: str,
    n_boot: int = 5000,
) -> dict:
    """Exact decomposition of F-OBS win_score into feasibility vs. energy outcomes."""
    if set(cells_a) != set(cells_b):
        raise ValueError("unpaired obstacle cells in win decomposition")
    keys = sorted(cells_a)
    n = len(keys)
    win_feas = 0
    win_energy = 0
    tie_infeas = 0
    tie_energy = 0
    loss_energy = 0
    loss_feas = 0
    scores: dict[tuple, float] = {}
    both_a: dict[tuple, float] = {}
    both_b: dict[tuple, float] = {}

    for k in keys:
        ra, rb = cells_a[k], cells_b[k]
        fa, fb = _is_true(ra["feasible"]), _is_true(rb["feasible"])
        sc = analyze_e2_ext.win_score(ra, rb, metric)
        scores[k] = sc
        if fa and not fb:
            win_feas += 1
        elif not fa and fb:
            loss_feas += 1
        elif not fa and not fb:
            tie_infeas += 1
        else:
            va, vb = float(ra[metric]), float(rb[metric])
            both_a[k] = math.log(va)
            both_b[k] = math.log(vb)
            if va < vb:
                win_energy += 1
            elif va > vb:
                loss_energy += 1
            else:
                tie_energy += 1

    if win_feas + win_energy + tie_infeas + tie_energy + loss_energy + loss_feas != n:
        raise AssertionError("win decomposition counts do not sum to n_cells")

    units, u = paired_unit_differences(scores, {k: 0.0 for k in scores})
    ci = cluster_bootstrap_ci(u, n_boot=n_boot)
    w = wilcoxon_units(u)

    cond_factor = float("nan")
    cond_lo = float("nan")
    cond_hi = float("nan")
    cond_p = float("nan")
    cond_units = 0
    if both_a:
        c_units, c_diff = paired_unit_differences(both_a, both_b)
        cond_units = len(c_units)
        c_ci = cluster_bootstrap_ci(c_diff, n_boot=n_boot)
        c_w = wilcoxon_units(c_diff)
        cond_factor = float(math.exp(c_ci["estimate"]))
        cond_lo = float(math.exp(c_ci["lo"]))
        cond_hi = float(math.exp(c_ci["hi"]))
        cond_p = float(c_w["p"])

    return {
        "n_cells": n,
        "n_units": len(units),
        "mean_win_score": float(np.mean(list(scores.values()))),
        "median_unit_win_score": float(ci["estimate"]),
        "ci_lo": float(ci["lo"]),
        "ci_hi": float(ci["hi"]),
        "p_wilcoxon": float(w["p"]),
        "feasible_a": float(sum(_is_true(cells_a[k]["feasible"]) for k in keys) / n),
        "feasible_b": float(sum(_is_true(cells_b[k]["feasible"]) for k in keys) / n),
        "n_both_feasible": len(both_a),
        "win_feas_only": win_feas,
        "win_energy_both_feas": win_energy,
        "tie_both_infeas": tie_infeas,
        "tie_exact_energy": tie_energy,
        "loss_energy_both_feas": loss_energy,
        "loss_feas_only": loss_feas,
        "frac_win_feas_only": float(win_feas / n),
        "frac_win_energy": float(win_energy / n),
        "frac_tie_infeas": float(tie_infeas / n),
        "frac_loss_energy": float(loss_energy / n),
        "frac_loss_feas_only": float(loss_feas / n),
        "cond_n_units": cond_units,
        "cond_factor": cond_factor,
        "cond_factor_lo": cond_lo,
        "cond_factor_hi": cond_hi,
        "cond_p_wilcoxon": cond_p,
    }


def compute_win_decomposition(
    rows: list[dict[str, str]],
    layouts: tuple[str, ...] = LAYOUTS_ORDER,
    n_boot: int = 5000,
) -> list[dict]:
    """Decompose win scores across layouts, states, pools, baselines, and metrics."""
    # Index rows by (layout, method, pool, stage, solver, iterations)
    indexed: dict[tuple, dict[tuple, dict[str, str]]] = defaultdict(dict)
    for r in rows:
        lay = r["layout"]
        if lay not in layouts:
            continue
        st = (r["stage"], r["solver"], int(r["iterations"]))
        if st not in DECOMP_STATES:
            continue
        cell_key = (density(r["shape"]), r["shape"], lay, int(r["seed"]))
        indexed[(lay, r["method"], int(r["pool"]), *st)][cell_key] = r
        indexed[("all_layouts", r["method"], int(r["pool"]), *st)][cell_key] = r

    layout_scopes = (*layouts, "all_layouts") if len(layouts) > 1 else tuple(layouts)
    out: list[dict] = []
    for lay in layout_scopes:
        for pool in (1, 16):
            for stage, solver, it in DECOMP_STATES:
                for net in NETS_ALL:
                    ca = indexed.get((lay, net, pool, stage, solver, it), {})
                    if not ca:
                        continue
                    for base in ("tsp_fill", "ray"):
                        cb = indexed.get((lay, base, pool, stage, solver, it), {})
                        if not cb:
                            continue
                        for metric in ("E_arclen", "E_param"):
                            dec = _decompose_pair(ca, cb, metric=metric, n_boot=n_boot)
                            out.append({
                                "layout": lay,
                                "a": net,
                                "b": base,
                                "pool": pool,
                                "stage": stage,
                                "solver": solver,
                                "iterations": it,
                                "metric": metric,
                                **dec,
                            })
    return out


def compute_solver_transitions(
    rows: list[dict[str, str]],
    layouts: tuple[str, ...] = LAYOUTS_ORDER,
) -> list[dict]:
    """Track cell-level feasibility transitions: S0->S2 (polish) and S2->Adam/TSVEC."""
    by_state: dict[tuple, dict[tuple, bool]] = defaultdict(dict)
    for r in rows:
        lay = r["layout"]
        if lay not in layouts:
            continue
        st = (r["stage"], r["solver"], int(r["iterations"]))
        if st not in STAGE_CHECKPOINTS:
            continue
        key = (r["shape"], lay, int(r["seed"]))
        by_state[(lay, r["method"], int(r["pool"]), *st)][key] = _is_true(r["feasible"])
        by_state[("all_layouts", r["method"], int(r["pool"]), *st)][key] = _is_true(r["feasible"])

    transitions = [
        ("S0_to_S2_polish", ("S0", "none", 0), ("S2", "none", 0)),
        ("S2_to_adam_25", ("S2", "none", 0), ("S3", "adam", 25)),
        ("S2_to_adam_100", ("S2", "none", 0), ("S3", "adam", 100)),
        ("S2_to_adam_1000", ("S2", "none", 0), ("S3", "adam", 1000)),
        ("S2_to_tsvec_25", ("S2", "none", 0), ("S3", "tsvec", 25)),
        ("S2_to_tsvec_100", ("S2", "none", 0), ("S3", "tsvec", 100)),
        ("S2_to_tsvec_1000", ("S2", "none", 0), ("S3", "tsvec", 1000)),
    ]
    layout_scopes = (*layouts, "all_layouts") if len(layouts) > 1 else tuple(layouts)
    out: list[dict] = []
    for lay in layout_scopes:
        for method in ARMS_ORDER:
            for pool in (1, 16):
                for label, st_from, st_to in transitions:
                    a = by_state.get((lay, method, pool, *st_from), {})
                    b = by_state.get((lay, method, pool, *st_to), {})
                    if not a or set(a) != set(b):
                        continue
                    n = len(a)
                    ff = sum(a[k] and b[k] for k in a)
                    fi = sum(a[k] and not b[k] for k in a)
                    if_ = sum((not a[k]) and b[k] for k in a)
                    ii = sum((not a[k]) and (not b[k]) for k in a)
                    out.append({
                        "layout": lay,
                        "method": method,
                        "pool": pool,
                        "transition": label,
                        "n_cells": n,
                        "from_feas_rate": float((ff + fi) / n),
                        "to_feas_rate": float((ff + if_) / n),
                        "feas_to_feas": ff,
                        "feas_to_infeas_regression": fi,
                        "infeas_to_feas_rescue": if_,
                        "infeas_to_infeas": ii,
                        "regression_rate": float(fi / n),
                        "rescue_rate": float(if_ / n),
                        "net_feas_delta": float((if_ - fi) / n),
                    })
    return out


def compute_obs_vs_free_penalty(
    obs_rows: list[dict[str, str]],
    free_adam_csv: pathlib.Path,
    free_tsvec_b100_csv: pathlib.Path | None = None,
    layouts: tuple[str, ...] = LAYOUTS_ORDER,
    n_boot: int = 5000,
) -> list[dict]:
    """Pair each obstacle cell (seed 0) against obstacle-free VAL (e2_1_curves_val / e2_1t_tsvec_b100_val)."""
    free_idx: dict[tuple, dict[str, str]] = {}
    for r in _read_csv(free_adam_csv):
        if int(r["seed"]) != 0:
            continue
        st = (r["stage"], r["solver"], int(r["iterations"]))
        if st in (("S1", "none", 0), ("S3", "adam", 25), ("S3", "adam", 100), ("S3", "adam", 1000)):
            free_idx[(r["shape"], r["method"], int(r["pool"]), *st)] = r

    if free_tsvec_b100_csv is not None and free_tsvec_b100_csv.exists():
        for r in _read_csv(free_tsvec_b100_csv):
            if int(r["seed"]) != 0 or r.get("tsvec_coupling") != "fixed":
                continue
            if abs(float(r.get("tsvec_beta", "0")) - 100.0) > 1e-6:
                continue
            st = (r["stage"], r["solver"], int(r["iterations"]))
            if st in (("S3", "tsvec", 100), ("S3", "tsvec", 1000)):
                free_idx[(r["shape"], r["method"], int(r["pool"]), *st)] = r

    # Map obstacle state -> corresponding free state (S2 pairs with S1, S3 pairs with S3)
    state_pairs = [
        ("S2_vs_S1", ("S2", "none", 0), ("S1", "none", 0)),
        ("adam_25", ("S3", "adam", 25), ("S3", "adam", 25)),
        ("adam_100", ("S3", "adam", 100), ("S3", "adam", 100)),
        ("adam_1000", ("S3", "adam", 1000), ("S3", "adam", 1000)),
        ("tsvec_100", ("S3", "tsvec", 100), ("S3", "tsvec", 100)),
        ("tsvec_1000", ("S3", "tsvec", 1000), ("S3", "tsvec", 1000)),
    ]
    obs_by_key: dict[tuple, list[dict[str, str]]] = defaultdict(list)
    for r in obs_rows:
        if r["layout"] not in layouts or int(r["seed"]) != 0:
            continue
        obs_by_key[(r["layout"], r["method"], int(r["pool"]), r["stage"], r["solver"], int(r["iterations"]))].append(r)

    out: list[dict] = []
    for lay in layouts:
        for method in ARMS_ORDER:
            for pool in (1, 16):
                for label, st_obs, st_free in state_pairs:
                    part = obs_by_key.get((lay, method, pool, *st_obs), [])
                    if not part:
                        continue
                    paired_all: list[tuple[dict[str, str], dict[str, str], bool]] = []
                    for ro in part:
                        rf = free_idx.get((ro["shape"], method, pool, *st_free))
                        if rf is None:
                            continue
                        same_start = (
                            abs(float(ro["start_x"]) - float(rf["start_x"])) < 1e-9
                            and abs(float(ro["start_y"]) - float(rf["start_y"])) < 1e-9
                        )
                        paired_all.append((ro, rf, same_start))
                    if not paired_all:
                        continue

                    for subset_name, subset in (
                        ("all_shapes", paired_all),
                        ("same_start_only", [t for t in paired_all if t[2]]),
                    ):
                        if not subset:
                            continue
                        feas_pairs = [(ro, rf) for ro, rf, _ in subset if _is_true(ro["feasible"])]
                        n_sub = len(subset)
                        n_feas = len(feas_pairs)

                        def _ratio_ci(fn, with_ci: bool = True):
                            if not feas_pairs:
                                return (float("nan"), float("nan"), float("nan"))
                            da = {(density(ro["shape"]), ro["shape"]): math.log(fn(ro)) for ro, _ in feas_pairs}
                            db = {(density(ro["shape"]), ro["shape"]): math.log(fn(rf)) for ro, rf in feas_pairs}
                            _, d = paired_unit_differences(da, db)
                            if not with_ci:
                                return (float(math.exp(float(np.median(d)))), float("nan"), float("nan"))
                            ci = cluster_bootstrap_ci(d, n_boot=n_boot)
                            return (float(math.exp(ci["estimate"])), float(math.exp(ci["lo"])), float(math.exp(ci["hi"])))

                        arc_f, arc_lo, arc_hi = _ratio_ci(lambda r: float(r["E_arclen"]), with_ci=True)
                        par_f, par_lo, par_hi = _ratio_ci(lambda r: float(r["E_param"]), with_ci=True)
                        len_f, _, _ = _ratio_ci(lambda r: float(r["length"]), with_ci=False)
                        jp_f, _, _ = _ratio_ci(_jerk_phys, with_ci=False)
                        c95_f, _, _ = _ratio_ci(lambda r: max(float(r["curvature_p95"]), 1e-9), with_ci=False)

                        out.append({
                            "layout": lay,
                            "method": method,
                            "pool": pool,
                            "comparison": label,
                            "subset": subset_name,
                            "n_shapes": n_sub,
                            "n_same_start": sum(t[2] for t in subset),
                            "n_obs_feasible": n_feas,
                            "obs_feasible_rate": float(n_feas / n_sub),
                            "ratio_E_arclen_feas": arc_f,
                            "ratio_E_arclen_lo": arc_lo,
                            "ratio_E_arclen_hi": arc_hi,
                            "ratio_E_param_feas": par_f,
                            "ratio_E_param_lo": par_lo,
                            "ratio_E_param_hi": par_hi,
                            "ratio_length_feas": len_f,
                            "ratio_jerk_phys_feas": jp_f,
                            "ratio_curv95_feas": c95_f,
                        })
    return out


def compute_by_family(
    rows: list[dict[str, str]],
    layouts: tuple[str, ...] = LAYOUTS_ORDER,
    n_boot: int = 3000,
) -> list[dict]:
    """Stratify F-OBS win scores and feasibility by VAL shape family."""
    indexed: dict[tuple, dict[tuple, dict[str, str]]] = defaultdict(dict)
    for r in rows:
        lay = r["layout"]
        if lay not in layouts:
            continue
        st = (r["stage"], r["solver"], int(r["iterations"]))
        if st not in (("S2", "none", 0), ("S3", "adam", 100)):
            continue
        fam = shape_family(r["shape"])
        cell_key = (density(r["shape"]), r["shape"], lay, int(r["seed"]))
        indexed[(lay, fam, r["method"], int(r["pool"]), *st)][cell_key] = r
        indexed[("all_layouts", fam, r["method"], int(r["pool"]), *st)][cell_key] = r

    layout_scopes = (*layouts, "all_layouts") if len(layouts) > 1 else tuple(layouts)
    out: list[dict] = []
    for lay in layout_scopes:
        for fam in FAMILIES_ORDER:
            for pool, st in ((1, ("S2", "none", 0)), (16, ("S3", "adam", 100))):
                for net in NETS_ALL:
                    ca = indexed.get((lay, fam, net, pool, *st), {})
                    cb = indexed.get((lay, fam, "tsp_fill", pool, *st), {})
                    if not ca or not cb:
                        continue
                    dec = _decompose_pair(ca, cb, metric="E_arclen", n_boot=n_boot)
                    out.append({
                        "layout": lay,
                        "shape_family": fam,
                        "a": net,
                        "b": "tsp_fill",
                        "pool": pool,
                        "stage": st[0],
                        "solver": st[1],
                        "iterations": st[2],
                        "small_n": dec["n_units"] < 10,
                        **dec,
                    })
    return out


def load_cell_path(
    folder: pathlib.Path,
    row: dict[str, str],
    stage: str,
    solver: str,
    iterations: int,
) -> tuple[np.ndarray, dict]:
    """Load and verify a stored winner_xy trajectory from a cell JSON."""
    meta = {k: row[k] for k in ("shape", "layout", "method", "tsvec_coupling")}
    meta.update({k: int(row[k]) for k in ("seed", "pool", "steps")})
    meta.update({k: float(row[k]) for k in ("start_x", "start_y", "tsvec_beta")})
    stem = hashlib.sha256(canonical_json(meta).encode()).hexdigest()[:24]
    cell = json.loads((folder / "cells" / f"{stem}.json").read_bytes())
    matches = [
        item for item in cell
        if (item["stage"], item["solver"], int(item["iterations"])) == (stage, solver, iterations)
    ]
    if len(matches) != 1:
        raise ValueError(f"expected 1 entry for {(stage, solver, iterations)} in {folder.name}/{stem}, got {len(matches)}")
    item = matches[0]
    path = np.asarray(item["winner_xy"], dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or not np.isfinite(path).all():
        raise ValueError(f"invalid winner_xy in {folder.name}/{stem}")
    return path, item


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(True, alpha=0.2, color="#999999", linestyle="-", linewidth=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cccccc")
    ax.tick_params(colors="#555555", labelsize=8)


def plot_obs_overview(
    stage_rows: list[dict],
    decomp_rows: list[dict],
    trans_rows: list[dict],
    out_path: pathlib.Path,
    layouts: tuple[str, ...] = LAYOUTS_ORDER,
) -> None:
    """Create 2x2 overview figure of feasibility, F-OBS decomposition, Pareto, and repair/TSVEC cost."""
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.2), facecolor="white")
    fig.subplots_adjust(hspace=0.48, wspace=0.28, top=0.90, bottom=0.08, left=0.07, right=0.97)

    # Panel (a): Feasibility at N=16 across layouts (S2, Adam@100, TSVEC@1000) for each arm
    ax = axes[0, 0]
    _style_axis(ax)
    st_idx = {(r["layout"], r["method"], r["pool"], r["stage"], r["solver"], r["iterations"]): r for r in stage_rows}
    x = np.arange(len(layouts))
    width = 0.13
    for i, m in enumerate(ARMS_ORDER):
        vals = [
            100.0 * st_idx[(lay, m, 16, "S3", "adam", 100)]["feasible_rate"]
            if (lay, m, 16, "S3", "adam", 100) in st_idx else float("nan")
            for lay in layouts
        ]
        offset = (i - (len(ARMS_ORDER) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width * 0.92, color=ARM_COLORS[m], label=ARM_LABELS[m], alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels([LAYOUT_LABELS[lay] for lay in layouts], fontsize=8.5, color="#1A1A2E")
    ax.set_ylim(0, 124)
    ax.set_ylabel("Feasible cells (%)", fontsize=9.5, color="#1A1A2E")
    ax.set_title("(a) Feasibility after N = 16, Adam@100 across layouts", fontsize=10.5, color="#1A1A2E", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dddddd", fontsize=7.5, ncol=3, loc="upper center")

    # Panel (b): F-OBS win-score stacked decomposition (N=16, Adam@100 vs tsp_fill, pooled all_layouts)
    ax = axes[0, 1]
    _style_axis(ax)
    scope = "all_layouts" if len(layouts) > 1 else layouts[0]
    dec_idx = {
        (r["layout"], r["a"], r["b"], r["pool"], r["stage"], r["solver"], r["iterations"], r["metric"]): r
        for r in decomp_rows
    }
    y = np.arange(len(NETS_ALL))
    cats = [
        ("frac_win_feas_only", "#00C853", "Win: net feasible only (+1)"),
        ("frac_win_energy", "#69F0AE", "Win: both feasible, lower E (+1)"),
        ("frac_tie_infeas", "#CFD8DC", "Tie: both infeasible (0)"),
        ("frac_loss_energy", "#FFB74D", "Loss: both feasible, higher E (-1)"),
        ("frac_loss_feas_only", "#D32F2F", "Loss: tsp_fill feasible only (-1)"),
    ]
    left = np.zeros(len(NETS_ALL))
    for col, color, label in cats:
        vals = np.array([
            100.0 * dec_idx[(scope, m, "tsp_fill", 16, "S3", "adam", 100, "E_arclen")][col]
            if (scope, m, "tsp_fill", 16, "S3", "adam", 100, "E_arclen") in dec_idx else 0.0
            for m in NETS_ALL
        ])
        ax.barh(y, vals, left=left, height=0.56, color=color, label=label, edgecolor="white", linewidth=0.5)
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels([ARM_LABELS[m] for m in NETS_ALL], fontsize=8.5, color="#1A1A2E")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of paired cells (%)", fontsize=9.5, color="#1A1A2E")
    ax.set_title(f"(b) F-OBS win decomposition vs. tsp_fill (N = 16, Adam@100, {LAYOUT_LABELS[scope]})",
                 fontsize=10.0, color="#1A1A2E", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2)

    # Panel (c): Feasibility vs. conditional E_arclen (N=16, Adam@100) per layout
    ax = axes[1, 0]
    _style_axis(ax)
    markers = {"narrow_gate": "o", "diagonal_barrier": "s", "u_trap": "^", "dice6": "D"}
    for lay in layouts:
        for m in ARMS_ORDER:
            r = st_idx.get((lay, m, 16, "S3", "adam", 100))
            if not r or not math.isfinite(r["E_arclen_med_feas"]):
                continue
            ax.scatter(
                100.0 * r["feasible_rate"],
                r["E_arclen_med_feas"],
                color=ARM_COLORS[m],
                marker=markers.get(lay, "o"),
                s=62,
                alpha=0.88,
                edgecolors="white",
                linewidths=0.6,
            )
    # Build two compact legends (marker = layout, color = arm)
    lay_handles = [
        plt.Line2D([0], [0], marker=markers.get(lay, "o"), color="none", markerfacecolor="#555555",
                   markersize=6.5, label=LAYOUT_LABELS[lay])
        for lay in layouts
    ]
    ax.set_yscale("log")
    ax.set_xlim(-2, 105)
    ax.set_xlabel("Feasible cells (%)", fontsize=9.5, color="#1A1A2E")
    ax.set_ylabel("Median E_arclen on feasible cells (log)", fontsize=9.5, color="#1A1A2E")
    ax.set_title("(c) Feasibility vs. ergodicity trade-off (N = 16, Adam@100)",
                 fontsize=10.5, color="#1A1A2E", fontweight="bold")
    ax.legend(handles=lay_handles, frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dddddd", fontsize=7.8, loc="lower left")

    # Panel (d): Solver feasibility progression S0 -> S2 -> Adam 100 -> TSVEC 1000 (pooled, N=16)
    ax = axes[1, 1]
    _style_axis(ax)
    stages_plot = [
        ("S0", "none", 0, "S0\n(raw)"),
        ("S2", "none", 0, "S2\n(polish)"),
        ("S3", "adam", 25, "Adam\n25"),
        ("S3", "adam", 100, "Adam\n100"),
        ("S3", "adam", 1000, "Adam\n1000"),
        ("S3", "tsvec", 100, "TSVEC\n100"),
        ("S3", "tsvec", 1000, "TSVEC\n1000"),
    ]
    xs = np.arange(len(stages_plot))
    for m in ARMS_ORDER:
        ys = [
            100.0 * st_idx[(scope, m, 16, st, sv, it)]["feasible_rate"]
            if (scope, m, 16, st, sv, it) in st_idx else float("nan")
            for st, sv, it, _ in stages_plot
        ]
        lw = 2.4 if m in ("dit630", "tsp_fill") else 1.7
        ax.plot(xs, ys, marker="o", markersize=4.5, linewidth=lw, color=ARM_COLORS[m], label=ARM_LABELS[m])
    ax.axvline(4.5, color="#cccccc", linestyle="--", linewidth=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for *_, lbl in stages_plot], fontsize=8.0, color="#1A1A2E")
    ax.set_ylim(-3, 105)
    ax.set_ylabel("Feasible cells (%)", fontsize=9.5, color="#1A1A2E")
    ax.set_title(f"(d) Feasibility trajectory across stages & solvers (N = 16, {LAYOUT_LABELS[scope]})",
                 fontsize=10.0, color="#1A1A2E", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dddddd", fontsize=7.5, ncol=2, loc="lower left")

    fig.suptitle("E2.3 Obstacle Benchmark (VAL): Feasibility, Win Decomposition, and Solver Regimes",
                 fontsize=13, color="#1A1A2E", fontweight="bold", y=0.97)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)


def select_failure_cases(
    rows: list[dict[str, str]],
    layouts: tuple[str, ...] = LAYOUTS_ORDER,
) -> list[dict]:
    """Deterministically pick 4 illustrative cases per layout for the failure-case panel."""
    idx: dict[tuple, dict[str, str]] = {}
    for r in rows:
        if r["layout"] not in layouts or int(r["pool"]) != 16:
            continue
        idx[(r["layout"], r["shape"], r["method"], r["stage"], r["solver"], int(r["iterations"]))] = r

    shapes = sorted({r["shape"] for r in rows if r["layout"] in layouts})
    chosen: list[dict] = []
    for lay in layouts:
        # 1. Best dit630 vs tsp_fill win at Adam@100 (prefer feasibility win, then largest energy advantage)
        best_win = None
        worst_loss = None
        polish_rescue = None
        tsvec_regress = None

        for sh in shapes:
            rd = idx.get((lay, sh, "dit630", "S3", "adam", 100))
            rt = idx.get((lay, sh, "tsp_fill", "S3", "adam", 100))
            if rd and rt:
                ws = analyze_e2_ext.win_score(rd, rt, "E_arclen")
                fd, ft = _is_true(rd["feasible"]), _is_true(rt["feasible"])
                log_r = math.log(float(rd["E_arclen"]) / float(rt["E_arclen"]))
                # Score for best dit630 win: highest ws, prefer feas-only then lowest log_r
                w_key = (ws, int(fd and not ft), -log_r, sh)
                if best_win is None or w_key > best_win[0]:
                    best_win = (w_key, sh, rd, rt)
                # Score for worst dit630 case: lowest ws, prefer tsp_fill-feas-only then highest log_r
                l_key = (-ws, int(ft and not fd), log_r, sh)
                if worst_loss is None or l_key > worst_loss[0]:
                    worst_loss = (l_key, sh, rd, rt)

            # 3. Polish/Adam rescue vs S2 collision on dit630 or unet630
            for m in ("unet630", "dit630"):
                rs2 = idx.get((lay, sh, m, "S2", "none", 0))
                ra100 = idx.get((lay, sh, m, "S3", "adam", 100))
                if rs2 and ra100:
                    f2, f100 = _is_true(rs2["feasible"]), _is_true(ra100["feasible"])
                    r_key = (int((not f2) and f100), int(f100), float(rs2["polish_seconds"]), m == "dit630", sh)
                    if polish_rescue is None or r_key > polish_rescue[0]:
                        polish_rescue = (r_key, sh, m, rs2, ra100)

            # 4. TSVEC regression: Adam@100 feasible -> TSVEC@1000 infeasible (prefer dit630/unet630)
            for m in ("dit630", "unet630", "ray"):
                ra100 = idx.get((lay, sh, m, "S3", "adam", 100))
                rt1000 = idx.get((lay, sh, m, "S3", "tsvec", 1000))
                if ra100 and rt1000:
                    fa, ftv = _is_true(ra100["feasible"]), _is_true(rt1000["feasible"])
                    t_key = (int(fa and not ftv), int(m == "dit630"), float(rt1000["E_arclen"]) / max(float(ra100["E_arclen"]), 1e-9), sh)
                    if tsvec_regress is None or t_key > tsvec_regress[0]:
                        tsvec_regress = (t_key, sh, m, ra100, rt1000)

        chosen.append({
            "layout": lay,
            "best_win": {"shape": best_win[1], "dit630": best_win[2], "tsp_fill": best_win[3]} if best_win else None,
            "worst_loss": {"shape": worst_loss[1], "dit630": worst_loss[2], "tsp_fill": worst_loss[3]} if worst_loss else None,
            "polish_rescue": {"shape": polish_rescue[1], "method": polish_rescue[2], "s2": polish_rescue[3], "a100": polish_rescue[4]} if polish_rescue else None,
            "tsvec_regress": {"shape": tsvec_regress[1], "method": tsvec_regress[2], "a100": tsvec_regress[3], "t1000": tsvec_regress[4]} if tsvec_regress else None,
        })
    return chosen


def plot_obs_failure_cases(
    chosen: list[dict],
    run_folders: dict[str, pathlib.Path],
    out_path: pathlib.Path,
) -> list[dict]:
    """Render len(chosen) x 4 trajectory panel in CLAUDE.md style showing obstacle wins & failure modes."""
    from research_2026_12 import run_prior_quality as rq

    targets = dict(rq.targets("VAL"))
    cmap = make_white_inferno()
    n_rows = len(chosen)
    fig, axes = plt.subplots(n_rows, 4, figsize=(14.6, 3.65 * n_rows + 1.2), squeeze=False, facecolor="white")
    top_margin = 0.90 if n_rows >= 3 else 0.76
    fig.subplots_adjust(hspace=0.44, wspace=0.22, top=top_margin, bottom=0.04, left=0.06, right=0.98)

    col_titles = [
        "1. dit630 win vs. tsp_fill (Adam@100)",
        "2. dit630 failure / tsp_fill win (Adam@100)",
        "3. S2 polish vs. Adam@100 recovery",
        "4. Adam@100 (valid) vs. TSVEC@1000 regression",
    ]
    manifest_rows: list[dict] = []

    for r_idx, entry in enumerate(chosen):
        lay = entry["layout"]
        folder = run_folders[lay]
        obst, _ = rq.layout(lay)

        def _draw_base(ax, sh):
            ax.set_facecolor("white")
            ax.imshow(targets[sh], origin="lower", extent=[0, 1, 0, 1], cmap=cmap, alpha=0.55, aspect="equal")
            if obst is not None:
                obst.draw(ax, zorder=2.0, show_margin=False)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#cccccc")

        # Col 0 & Col 1: dit630 (#00C853) vs tsp_fill (#E65100)
        for c_idx, slot in ((0, "best_win"), (1, "worst_loss")):
            ax = axes[r_idx, c_idx]
            item = entry[slot]
            if item is None:
                ax.axis("off")
                continue
            sh, rd, rt = item["shape"], item["dit630"], item["tsp_fill"]
            _draw_base(ax, sh)
            p_t, _ = load_cell_path(folder, rt, "S3", "adam", 100)
            p_d, _ = load_cell_path(folder, rd, "S3", "adam", 100)
            ax.plot(p_t[:, 0], p_t[:, 1], color="#E65100", lw=1.8, alpha=0.82, linestyle="--", zorder=3, label="tsp_fill")
            ax.plot(p_d[:, 0], p_d[:, 1], color="#00C853", lw=2.2, alpha=0.95, zorder=4, label="dit630")
            ax.scatter(p_d[0, 0], p_d[0, 1], s=26, c="#1A1A2E", edgecolors="white", linewidths=0.7, zorder=5)
            fd = "OK" if _is_true(rd["feasible"]) else "COL"
            ft = "OK" if _is_true(rt["feasible"]) else "COL"
            ax.set_title(
                f"{sh}\ndit:{fd} ({float(rd['E_arclen']):.2f}) vs tsp:{ft} ({float(rt['E_arclen']):.2f})",
                fontsize=7.6, color="#1A1A2E",
            )
            if r_idx == 0:
                ax.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=6.8, loc="lower right")
            manifest_rows.append({
                "layout": lay, "slot": slot, "shape": sh, "arm_a": "dit630", "arm_b": "tsp_fill",
                "feas_a": fd, "feas_b": ft, "E_a": float(rd["E_arclen"]), "E_b": float(rt["E_arclen"]),
            })

        # Col 2: S2 polish (#1565C0 dashed) -> Adam@100 (#00C853 solid)
        ax = axes[r_idx, 2]
        item = entry["polish_rescue"]
        if item is not None:
            sh, m, rs2, ra = item["shape"], item["method"], item["s2"], item["a100"]
            _draw_base(ax, sh)
            p_s2, _ = load_cell_path(folder, rs2, "S2", "none", 0)
            p_a, _ = load_cell_path(folder, ra, "S3", "adam", 100)
            ax.plot(p_s2[:, 0], p_s2[:, 1], color="#1565C0", lw=1.7, alpha=0.78, linestyle="--", zorder=3, label="S2 polish")
            ax.plot(p_a[:, 0], p_a[:, 1], color="#00C853", lw=2.2, alpha=0.95, zorder=4, label="Adam@100")
            ax.scatter(p_a[0, 0], p_a[0, 1], s=26, c="#1A1A2E", edgecolors="white", linewidths=0.7, zorder=5)
            f2 = "OK" if _is_true(rs2["feasible"]) else "COL"
            fa = "OK" if _is_true(ra["feasible"]) else "COL"
            ax.set_title(
                f"{sh} ({m})\nS2:{f2} ({float(rs2['E_arclen']):.2f}) -> A100:{fa} ({float(ra['E_arclen']):.2f})",
                fontsize=7.5, color="#1A1A2E",
            )
            if r_idx == 0:
                ax.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=6.8, loc="lower right")
            manifest_rows.append({
                "layout": lay, "slot": "polish_rescue", "shape": sh, "arm_a": f"{m}_S2", "arm_b": f"{m}_A100",
                "feas_a": f2, "feas_b": fa, "E_a": float(rs2["E_arclen"]), "E_b": float(ra["E_arclen"]),
            })
        else:
            ax.axis("off")

        # Col 3: Adam@100 (#00C853) vs TSVEC@1000 (#D32F2F dashed)
        ax = axes[r_idx, 3]
        item = entry["tsvec_regress"]
        if item is not None:
            sh, m, ra, rt = item["shape"], item["method"], item["a100"], item["t1000"]
            _draw_base(ax, sh)
            p_a, _ = load_cell_path(folder, ra, "S3", "adam", 100)
            p_t, _ = load_cell_path(folder, rt, "S3", "tsvec", 1000)
            ax.plot(p_t[:, 0], p_t[:, 1], color="#D32F2F", lw=1.8, alpha=0.85, linestyle="--", zorder=3, label="TSVEC@1000")
            ax.plot(p_a[:, 0], p_a[:, 1], color="#00C853", lw=2.2, alpha=0.95, zorder=4, label="Adam@100")
            ax.scatter(p_a[0, 0], p_a[0, 1], s=26, c="#1A1A2E", edgecolors="white", linewidths=0.7, zorder=5)
            fa = "OK" if _is_true(ra["feasible"]) else "COL"
            ft = "OK" if _is_true(rt["feasible"]) else "COL"
            ax.set_title(
                f"{sh} ({m})\nA100:{fa} ({float(ra['E_arclen']):.2f}) vs T1000:{ft} ({float(rt['E_arclen']):.2f})",
                fontsize=7.5, color="#1A1A2E",
            )
            if r_idx == 0:
                ax.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=6.8, loc="lower right")
            manifest_rows.append({
                "layout": lay, "slot": "tsvec_regress", "shape": sh, "arm_a": f"{m}_A100", "arm_b": f"{m}_T1000",
                "feas_a": fa, "feas_b": ft, "E_a": float(ra["E_arclen"]), "E_b": float(rt["E_arclen"]),
            })
        else:
            ax.axis("off")

        axes[r_idx, 0].set_ylabel(LAYOUT_LABELS[lay], fontsize=9.5, color="#1A1A2E", fontweight="bold")

    for c_idx, title in enumerate(col_titles):
        axes[0, c_idx].text(
            0.5, 1.18, title, transform=axes[0, c_idx].transAxes,
            ha="center", va="bottom", fontsize=8.8, color="#1A1A2E", fontweight="bold",
        )

    fig.suptitle("E2.3 Obstacle Trajectories (VAL, N = 16): Wins, Failures, Polish Recovery, and TSVEC Regressions",
                 fontsize=12.5, color="#1A1A2E", fontweight="bold", y=0.975)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=165, facecolor="white")
    plt.close(fig)
    return manifest_rows


def run_report(
    runs_dir: pathlib.Path = DEFAULT_RUNS,
    out_dir: pathlib.Path = DEFAULT_OUT,
    layouts: tuple[str, ...] = LAYOUTS_ORDER,
    validate_full: bool = True,
    n_boot: int = 5000,
    no_figures: bool = False,
) -> dict:
    """Execute the full E2.3 obstacle synthesis and write CSVs, JSON diagnostics, and figures."""
    rows, run_folders = load_obs_rows(runs_dir, layouts=layouts, validate_full=validate_full)
    out_dir.mkdir(parents=True, exist_ok=True)

    primary_check = None
    if set(layouts) == set(LAYOUTS_ORDER):
        existing_prim = out_dir / "primary.csv"
        primary_check = verify_obs_primary(rows, existing_prim if existing_prim.exists() else None)

    stage_rows = compute_stage_progression(rows, layouts=layouts)
    decomp_rows = compute_win_decomposition(rows, layouts=layouts, n_boot=n_boot)
    trans_rows = compute_solver_transitions(rows, layouts=layouts)
    fam_rows = compute_by_family(rows, layouts=layouts, n_boot=min(n_boot, 3000))

    free_adam = runs_dir / "e2_1_curves_val" / "curves.csv"
    free_tsvec = runs_dir / "e2_1t_tsvec_b100_val" / "curves.csv"
    penalty_rows = (
        compute_obs_vs_free_penalty(
            rows,
            free_adam_csv=free_adam,
            free_tsvec_b100_csv=free_tsvec if free_tsvec.exists() else None,
            layouts=layouts,
            n_boot=n_boot,
        )
        if free_adam.exists() else []
    )

    _write_csv(out_dir / "obs_stage_progression.csv", stage_rows)
    _write_csv(out_dir / "obs_win_decomposition.csv", decomp_rows)
    _write_csv(out_dir / "obs_solver_transitions.csv", trans_rows)
    _write_csv(out_dir / "obs_by_family.csv", fam_rows)
    if penalty_rows:
        _write_csv(out_dir / "obs_vs_free_penalty.csv", penalty_rows)

    case_manifest: list[dict] = []
    if not no_figures:
        plot_obs_overview(stage_rows, decomp_rows, trans_rows, out_dir / "fig_e2_3_obs_overview.png", layouts=layouts)
        chosen = select_failure_cases(rows, layouts=layouts)
        case_manifest = plot_obs_failure_cases(chosen, run_folders, out_dir / "fig_e2_3_obs_failure_cases.png")
        _write_csv(out_dir / "obs_panel_cases.csv", case_manifest)

    diagnostics = {
        "layouts": list(layouts),
        "n_curve_rows": len(rows),
        "primary_verification": primary_check,
        "n_stage_rows": len(stage_rows),
        "n_decomp_rows": len(decomp_rows),
        "n_transition_rows": len(trans_rows),
        "n_family_rows": len(fam_rows),
        "n_penalty_rows": len(penalty_rows),
        "panel_cases": case_manifest,
    }
    (out_dir / "obs_diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    return diagnostics


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", type=pathlib.Path, default=DEFAULT_RUNS, help="Root runs directory")
    p.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT, help="Output directory for CSVs and figures")
    p.add_argument(
        "--layouts",
        default=",".join(LAYOUTS_ORDER),
        help="Comma-separated obstacle layouts (default: all 4 registered layouts)",
    )
    p.add_argument("--skip_full_validation", action="store_true", help="Allow partial layout subsets (for testing)")
    p.add_argument("--n_boot", type=int, default=5000, help="Bootstrap resamples for CIs")
    p.add_argument("--no_figures", action="store_true", help="Skip figure generation")
    args = p.parse_args(argv)
    layouts = tuple(x.strip() for x in args.layouts.split(",") if x.strip())
    diag = run_report(
        runs_dir=args.runs,
        out_dir=args.out,
        layouts=layouts,
        validate_full=not args.skip_full_validation,
        n_boot=args.n_boot,
        no_figures=args.no_figures,
    )
    pv = diag["primary_verification"]
    if pv:
        print(f"[E2.3 obs] F-OBS verified={pv['verified_against_existing']} "
              f"max_d_med={pv['max_abs_diff_median']} max_d_pholm={pv['max_abs_diff_p_holm']}")
        for r in pv["recomputed"]:
            print(f"  {r['a']:8s} vs {r['b']} N={r['pool']:2d} it={r['iterations']:3d}: "
                  f"med={r['median_diff']:+.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}] "
                  f"p_holm={r['p_holm']:.4g} feas={r['feasible_a']:.2f}/{r['feasible_b']:.2f}")
    else:
        print(f"[E2.3 obs] partial subset {layouts}: {diag['n_curve_rows']} rows processed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
