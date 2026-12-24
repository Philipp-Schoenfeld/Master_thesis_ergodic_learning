"""E2.3 out-of-distribution (126 stress shapes) synthesis, failure-case diagnostics,
in-distribution vs. OOD comparison, and publication figures.

Read-only on run directories and existing analyze_e2_ext outputs; CPU-only.

Usage:
    python thesis_architecture/research_2026_12/analyze_e23_ood_report.py \
        --out Kontext/2026-12-19_autonome_forschung/e2_main/ood_stress
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import statistics
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.spatial import cKDTree

_HERE = pathlib.Path(__file__).resolve().parent
_THESIS = _HERE.parent
_REPO = _THESIS.parent
if str(_THESIS) not in sys.path:
    sys.path.insert(0, str(_THESIS))
if str(_THESIS / "evaluation_full_matrix") not in sys.path:
    sys.path.insert(0, str(_THESIS / "evaluation_full_matrix"))

from evaluation_full_matrix import stress_shapes  # noqa: E402
from research_2026_12 import analyze_e2_ext  # noqa: E402

DEFAULT_RESEARCH = _REPO / "Kontext/2026-12-19_autonome_forschung"
DEFAULT_RUNS = DEFAULT_RESEARCH / "runs"
DEFAULT_E2_MAIN = DEFAULT_RESEARCH / "e2_main"
DEFAULT_OUT = DEFAULT_E2_MAIN / "ood_stress"

ARMS_ORDER = ("dit630", "unet630", "old500", "selfsup", "tsp_fill", "ray")
NETS_ORDER = ("dit630", "unet630", "old500", "selfsup")
FAMILIES_ORDER = ("far", "imbalance", "islands", "thin", "multiscale", "strokes", "rings")
FAMILY_LABELS = {
    "far": "Far target",
    "imbalance": "Imbalanced modes",
    "islands": "Disconnected islands",
    "thin": "Thin polyline",
    "multiscale": "Multi-scale",
    "strokes": "Short strokes",
    "rings": "Hollow rings",
}
LEVEL_ORDER = {
    "far": ("d0.15", "d0.3", "d0.45"),
    "imbalance": ("rho0.3", "rho0.1", "rho0.03"),
    "islands": ("k2", "k4", "k8"),
    "thin": ("sigma0.04", "sigma0.02", "sigma0.012"),
    "multiscale": ("f0.1", "f0.25", "f0.5"),
    "strokes": ("n3", "n6", "n10"),
    "rings": ("r0.15", "r0.28", "r0.4"),
}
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


def _geomean_from_logs(vals: list[float]) -> float:
    return float(math.exp(float(np.median(vals)))) if vals else float("nan")


def verify_ood_primary(
    stress_run: pathlib.Path,
    existing_primary_csv: pathlib.Path,
) -> dict:
    """Independently recompute F-OOD from runs/e2_3_stress/curves.csv and verify against primary.csv."""
    status = json.loads((stress_run / "status.json").read_text(encoding="utf-8"))
    rows = _read_csv(stress_run / "curves.csv")
    recomputed = analyze_e2_ext.ood_primary(rows)
    existing = _read_csv(existing_primary_csv)
    assert len(recomputed) == len(existing), f"Primary row count mismatch: {len(recomputed)} vs {len(existing)}"
    max_diff_factor = 0.0
    max_diff_p = 0.0
    for r_new, r_old in zip(recomputed, existing):
        assert (r_new["a"], r_new["b"], int(r_new["pool"]), int(r_new["iterations"])) == (
            r_old["a"], r_old["b"], int(r_old["pool"]), int(r_old["iterations"])
        )
        max_diff_factor = max(max_diff_factor, abs(float(r_new["factor"]) - float(r_old["factor"])))
        max_diff_p = max(max_diff_p, abs(float(r_new["p_holm"]) - float(r_old["p_holm"])))
    return {
        "complete_cells": int(status["complete_cells"]),
        "total_cells": int(status["total_cells"]),
        "curve_rows": len(rows),
        "primary_rows": len(recomputed),
        "max_abs_diff_factor": max_diff_factor,
        "max_abs_diff_p_holm": max_diff_p,
        "exact_match": max_diff_factor <= 1e-12 and max_diff_p <= 1e-12,
    }


def compute_overall_arms(curve_rows: list[dict[str, str]]) -> list[dict]:
    """Summarize all 6 arms across the 126 stress shapes at canonical stages/budgets."""
    by_state: dict[tuple, list[dict[str, str]]] = defaultdict(list)
    for r in curve_rows:
        key = (r["method"], int(r["pool"]), r["stage"], r["solver"], int(r["iterations"]))
        by_state[key].append(r)

    states = (
        (1, "S0", "none", 0),
        (1, "S1", "none", 0),
        (16, "S0", "none", 0),
        (16, "S1", "none", 0),
        (16, "S3", "adam", 25),
        (16, "S3", "adam", 100),
        (16, "S3", "adam", 1000),
        (16, "S3", "tsvec", 100),
        (16, "S3", "tsvec", 1000),
    )
    out = []
    for method in ARMS_ORDER:
        s0_map = {}
        for pool in (1, 16):
            s0_map[pool] = {r["shape"]: float(r["E_arclen"]) for r in by_state[(method, pool, "S0", "none", 0)]}
        for pool, stage, solver, it in states:
            part = by_state[(method, pool, stage, solver, it)]
            if not part:
                continue
            ea = [float(r["E_arclen"]) for r in part]
            ep = [float(r["E_param"]) for r in part]
            la = [float(r["log_ratio_E_arclen"]) for r in part if r.get("log_ratio_E_arclen")]
            lp = [float(r["log_ratio_E_param"]) for r in part if r.get("log_ratio_E_param")]
            lengths = [float(r["length"]) for r in part]
            jc = [float(r["jerk_constant"]) for r in part]
            jp = [float(r["jerk_param"]) for r in part]
            jphys = [float(r["jerk_constant"]) / (max(float(r["length"]), 1e-6) ** 3) for r in part]
            c95 = [float(r["curvature_p95"]) for r in part]
            se = [float(r["raw_start_error"]) for r in part]
            s1_vs_s0 = ""
            if stage == "S1":
                ratios = [float(r["E_arclen"]) / s0_map[pool][r["shape"]] for r in part if s0_map[pool].get(r["shape"], 0) > 0]
                s1_vs_s0 = float(np.median(ratios)) if ratios else ""
            out.append({
                "method": method,
                "pool": pool,
                "stage": stage,
                "solver": solver,
                "iterations": it,
                "n_shapes": len(part),
                "feasible_rate": float(np.mean([r["feasible"] == "True" for r in part])),
                "outside_rate": float(np.mean([r["outside"] == "True" for r in part])),
                "median_E_arclen": float(np.median(ea)),
                "median_E_param": float(np.median(ep)),
                "ratio_R_arclen_8x1000": _geomean_from_logs(la),
                "ratio_R_param_8x1000": _geomean_from_logs(lp),
                "undercut_R_arclen_rate": float(np.mean([v < 0.0 for v in la])) if la else 0.0,
                "undercut_R_param_rate": float(np.mean([v < 0.0 for v in lp])) if lp else 0.0,
                "median_length": float(np.median(lengths)),
                "median_jerk_constant": float(np.median(jc)),
                "median_jerk_param": float(np.median(jp)),
                "median_jerk_phys": float(np.median(jphys)),
                "median_curv_p95": float(np.median(c95)),
                "median_raw_start_error": float(np.median(se)),
                "median_s1_over_s0_E_arclen": s1_vs_s0,
            })
    return out


def build_family_and_level_tables(exploratory_rows: list[dict[str, str]]) -> tuple[list[dict], list[dict]]:
    """Extract compact per-family summary and 7x3 difficulty-level degradation tables."""
    fam_rows = []
    lvl_rows = []
    keep_states = (
        (1, "none", 0),
        (16, "none", 0),
        (16, "adam", 25),
        (16, "adam", 100),
        (16, "adam", 1000),
        (16, "tsvec", 100),
        (16, "tsvec", 1000),
    )
    index = {
        (r["group"], r["a"], r["b"], int(r["pool"]), r["solver"], int(r["iterations"]), r["metric"]): r
        for r in exploratory_rows
    }
    for group in ("all", *FAMILIES_ORDER):
        for b in ("tsp_fill", "ray"):
            for a in NETS_ORDER:
                for pool, solver, it in keep_states:
                    for metric in ("E_arclen", "E_param"):
                        r = index.get((group, a, b, pool, solver, it, metric))
                        if r is None:
                            continue
                        fam_rows.append({
                            "group": group,
                            "a": a,
                            "b": b,
                            "pool": pool,
                            "solver": solver,
                            "iterations": it,
                            "metric": metric,
                            "n_units": int(r["n_units"]),
                            "n_lower": int(r["n_lower"]),
                            "n_higher": int(r["n_higher"]),
                            "factor": float(r["factor"]),
                            "factor_lo": float(r["factor_lo"]),
                            "factor_hi": float(r["factor_hi"]),
                            "p": float(r["p"]),
                        })

    for fam in FAMILIES_ORDER:
        for rank_idx, lvl in enumerate(LEVEL_ORDER[fam]):
            grp = f"{fam}/{lvl}"
            for a in ("dit630", "unet630", "old500", "selfsup"):
                for b in ("tsp_fill", "ray"):
                    for pool, solver, it in ((1, "none", 0), (16, "none", 0), (16, "adam", 100), (16, "adam", 1000)):
                        r = index.get((grp, a, b, pool, solver, it, "E_arclen"))
                        if r is None:
                            continue
                        lvl_rows.append({
                            "family": fam,
                            "difficulty_rank": rank_idx,
                            "level": lvl,
                            "a": a,
                            "b": b,
                            "pool": pool,
                            "solver": solver,
                            "iterations": it,
                            "n_units": int(r["n_units"]),
                            "n_lower": int(r["n_lower"]),
                            "n_higher": int(r["n_higher"]),
                            "factor": float(r["factor"]),
                            "factor_lo": float(r["factor_lo"]),
                            "factor_hi": float(r["factor_hi"]),
                            "p": float(r["p"]),
                        })
    return fam_rows, lvl_rows


def build_id_vs_ood_table(e2_main: pathlib.Path) -> list[dict]:
    """Compare VAL (24 densities), CONF25 (25 densities), and Stress-126 OOD (42 units)."""
    sources = (
        ("VAL", e2_main / "val/exploratory.csv", None),
        ("CONF25", e2_main / "conf/exploratory.csv", None),
        ("Stress126_OOD", e2_main / "ood_stress/exploratory.csv", "all"),
    )
    out = []
    states = (
        (1, "none", 0),
        (16, "none", 0),
        (16, "adam", 25),
        (16, "adam", 100),
        (16, "adam", 1000),
    )
    for panel, path, group_filter in sources:
        rows = _read_csv(path)
        idx = {}
        for r in rows:
            if group_filter is not None and r.get("group") != group_filter:
                continue
            if not r.get("iterations"):
                continue
            if r.get("kind") and r["kind"] not in ("raw", "fixed_budget"):
                continue
            key = (r["a"], r["b"], int(r["pool"]), r["solver"], int(r["iterations"]), r["metric"])
            idx[key] = r
        for metric in ("E_arclen", "E_param"):
            for b in ("tsp_fill", "ray"):
                for a in NETS_ORDER:
                    for pool, solver, it in states:
                        r = idx.get((a, b, pool, solver, it, metric))
                        if r is None:
                            continue
                        out.append({
                            "panel": panel,
                            "metric": metric,
                            "a": a,
                            "b": b,
                            "pool": pool,
                            "solver": solver,
                            "iterations": it,
                            "n_units": int(r["n_units"]),
                            "n_lower": int(r["n_lower"]),
                            "n_higher": int(r["n_higher"]),
                            "factor": float(r["factor"]),
                            "factor_lo": float(r["factor_lo"]),
                            "factor_hi": float(r["factor_hi"]),
                            "p": float(r["p"]),
                        })
    return out


def resample_arclength(xy: np.ndarray, m: int = 128) -> np.ndarray:
    """Resample a polyline (T, 2) at m equal arc-length intervals."""
    pts = np.asarray(xy, dtype=np.float64)
    if len(pts) < 2:
        return np.repeat(pts[:1], m, axis=0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= 1e-12:
        return np.repeat(pts[:1], m, axis=0)
    s = np.linspace(0.0, total, m)
    x = np.interp(s, cum, pts[:, 0])
    y = np.interp(s, cum, pts[:, 1])
    return np.stack([x, y], axis=1)


def trajectory_geometry_metrics(xy: np.ndarray, grid: np.ndarray) -> dict[str, float]:
    """Compute interpretable geometric alignment metrics between a path and a [y, x] density grid."""
    pts = resample_arclength(xy, m=128)
    res = grid.shape[0]
    phi = np.asarray(grid, dtype=np.float64)
    phi_max = float(phi.max())
    if phi_max <= 0.0:
        return {"target_dwell_frac": 0.0, "low_density_frac": 1.0, "mean_dist_to_target": 1.0, "target_mass_cov_r05": 0.0}
    phi_norm = phi / phi_max
    # Bilinear-nearest lookup on [0, 1]^2 where axis 0 = y, axis 1 = x
    ix = np.clip(np.rint(pts[:, 0] * (res - 1)).astype(int), 0, res - 1)
    iy = np.clip(np.rint(pts[:, 1] * (res - 1)).astype(int), 0, res - 1)
    vals = phi_norm[iy, ix]
    dwell = float(np.mean(vals >= 0.10))
    low_dens = float(np.mean(vals < 0.05))

    # Distance from trajectory points to target support (phi_norm >= 0.10) and coverage of target mass within r = 0.05
    g = np.linspace(0.0, 1.0, res)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    mask = phi_norm >= 0.10
    supp_xy = np.stack([xx[mask], yy[mask]], axis=1)
    if len(supp_xy) > 0:
        d_path_to_supp, _ = cKDTree(supp_xy).query(pts)
        mean_dist = float(np.mean(d_path_to_supp))
    else:
        mean_dist = float("nan")

    all_xy = np.stack([xx.ravel(), yy.ravel()], axis=1)
    w_all = phi.ravel()
    w_sum = float(w_all.sum())
    d_grid_to_path, _ = cKDTree(pts).query(all_xy)
    mass_cov = float(w_all[d_grid_to_path <= 0.05].sum() / w_sum) if w_sum > 0 else 0.0
    return {
        "target_dwell_frac": dwell,
        "low_density_frac": low_dens,
        "mean_dist_to_target": mean_dist,
        "target_mass_cov_r05": mass_cov,
    }


def load_stress_grids() -> dict[str, tuple[dict, np.ndarray]]:
    """Build exact 64x64 [y, x] grids for all 126 stress shapes (identical to run_prior_quality)."""
    out = {}
    for s in stress_shapes.build(6):
        g = stress_shapes.island_grids(s["shape_def"], s["islands"], 64).sum(0)
        g = (g / g.max()).astype(np.float32)
        out[s["name"]] = (s, g)
    return out


def load_winner_paths(
    stress_run: pathlib.Path,
    methods: tuple[str, ...] = ("dit630", "tsp_fill"),
    targets: set[str] | None = None,
) -> dict[tuple, np.ndarray]:
    """Read stored winner_xy from runs/e2_3_stress/cells/*.json for selected methods/states."""
    want_states = {(1, "S1", "none", 0), (16, "S1", "none", 0), (16, "S3", "adam", 100)}
    paths: dict[tuple, np.ndarray] = {}
    for jf in sorted((stress_run / "cells").glob("*.json")):
        data = json.loads(jf.read_text(encoding="utf-8"))
        if not data:
            continue
        r0 = data[0]
        if r0["method"] not in methods:
            continue
        if targets is not None and r0["shape"] not in targets:
            continue
        if int(r0["pool"]) not in (1, 16):
            continue
        for r in data:
            st = (int(r["pool"]), r["stage"], r["solver"], int(r["iterations"]))
            if st in want_states and "winner_xy" in r:
                paths[(r["shape"], r["method"], *st)] = np.asarray(r["winner_xy"], dtype=np.float64)
    return paths


def compute_failure_and_win_cases(
    curve_rows: list[dict[str, str]],
    grids: dict[str, tuple[dict, np.ndarray]],
    paths: dict[tuple, np.ndarray],
) -> list[dict]:
    """Per-shape diagnostic table across all 126 stress shapes with geometric mechanism metrics."""
    idx = {
        (r["shape"], r["method"], int(r["pool"]), r["stage"], r["solver"], int(r["iterations"])): r
        for r in curve_rows
    }
    rows = []
    for name, (meta, grid) in sorted(grids.items()):
        d_s1 = idx[(name, "dit630", 1, "S1", "none", 0)]
        t_s1 = idx[(name, "tsp_fill", 1, "S1", "none", 0)]
        u_s1 = idx[(name, "unet630", 1, "S1", "none", 0)]
        o_s1 = idx[(name, "old500", 1, "S1", "none", 0)]
        d_a100 = idx[(name, "dit630", 16, "S3", "adam", 100)]
        t_a100 = idx[(name, "tsp_fill", 16, "S3", "adam", 100)]
        u_a100 = idx[(name, "unet630", 16, "S3", "adam", 100)]
        o_a100 = idx[(name, "old500", 16, "S3", "adam", 100)]

        gd_s1 = trajectory_geometry_metrics(paths[(name, "dit630", 1, "S1", "none", 0)], grid)
        gt_s1 = trajectory_geometry_metrics(paths[(name, "tsp_fill", 1, "S1", "none", 0)], grid)
        gd_a = trajectory_geometry_metrics(paths[(name, "dit630", 16, "S3", "adam", 100)], grid)
        gt_a = trajectory_geometry_metrics(paths[(name, "tsp_fill", 16, "S3", "adam", 100)], grid)

        ratio_s1 = float(d_s1["E_arclen"]) / float(t_s1["E_arclen"])
        ratio_a100 = float(d_a100["E_arclen"]) / float(t_a100["E_arclen"])
        rows.append({
            "shape": name,
            "family": meta["family"],
            "level": f"{stress_shapes.FAMILIES[meta['family']][0]}{meta['value']:g}",
            "instance": int(meta["seed"]),
            "start_x": float(d_s1["start_x"]),
            "start_y": float(d_s1["start_y"]),
            "dit_s1_E_arclen": float(d_s1["E_arclen"]),
            "tsp_s1_E_arclen": float(t_s1["E_arclen"]),
            "ratio_dit_tsp_s1": ratio_s1,
            "ratio_unet_tsp_s1": float(u_s1["E_arclen"]) / float(t_s1["E_arclen"]),
            "ratio_old_tsp_s1": float(o_s1["E_arclen"]) / float(t_s1["E_arclen"]),
            "dit_a100_E_arclen": float(d_a100["E_arclen"]),
            "tsp_a100_E_arclen": float(t_a100["E_arclen"]),
            "ratio_dit_tsp_a100": ratio_a100,
            "ratio_unet_tsp_a100": float(u_a100["E_arclen"]) / float(t_a100["E_arclen"]),
            "ratio_old_tsp_a100": float(o_a100["E_arclen"]) / float(t_a100["E_arclen"]),
            "dit_s1_length": float(d_s1["length"]),
            "tsp_s1_length": float(t_s1["length"]),
            "dit_a100_length": float(d_a100["length"]),
            "tsp_a100_length": float(t_a100["length"]),
            "dit_s1_dwell": gd_s1["target_dwell_frac"],
            "tsp_s1_dwell": gt_s1["target_dwell_frac"],
            "dit_s1_low_dens": gd_s1["low_density_frac"],
            "tsp_s1_low_dens": gt_s1["low_density_frac"],
            "dit_s1_cov_r05": gd_s1["target_mass_cov_r05"],
            "tsp_s1_cov_r05": gt_s1["target_mass_cov_r05"],
            "dit_a100_dwell": gd_a["target_dwell_frac"],
            "tsp_a100_dwell": gt_a["target_dwell_frac"],
            "dit_a100_low_dens": gd_a["low_density_frac"],
            "tsp_a100_low_dens": gt_a["low_density_frac"],
            "dit_a100_cov_r05": gd_a["target_mass_cov_r05"],
            "tsp_a100_cov_r05": gt_a["target_mass_cov_r05"],
        })
    rows.sort(key=lambda r: r["ratio_dit_tsp_a100"], reverse=True)
    return rows


def plot_ood_overview(
    primary_rows: list[dict[str, str]],
    fam_rows: list[dict],
    lvl_rows: list[dict],
    curve_rows: list[dict[str, str]],
    id_ood_rows: list[dict],
    out_path: pathlib.Path,
) -> None:
    """2x2 overview figure: (A) F-OOD & 7-family CIs, (B) 7x3 difficulty heatmap,
    (C) OOD anytime Adam vs TSVEC, (D) In-distribution vs OOD shift."""
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.2), facecolor="white")
    plt.subplots_adjust(wspace=0.36, hspace=0.34)

    def _style(ax):
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.2, color="#999999", linestyle="-")
        for sp in ax.spines.values():
            sp.set_color("#cccccc")
        ax.tick_params(colors="#555555", labelsize=9)

    # --- Panel A: Forest plot of dit630 / tsp_fill across 7 families + overall F-OOD ---
    ax = axes[0, 0]
    _style(ax)
    fam_idx = {(r["group"], r["a"], r["b"], r["pool"], r["solver"], r["iterations"], r["metric"]): r for r in fam_rows}
    y_groups = ["all", *FAMILIES_ORDER]
    y_labels = ["All 42 units (F-OOD)", *[FAMILY_LABELS[f] for f in FAMILIES_ORDER]]
    y_pos = np.arange(len(y_groups))
    for offset, (pool, solver, it, label, color, marker) in (
        (-0.16, (1, "none", 0, "Raw S1 (N=1)", "#1565C0", "o")),
        (0.16, (16, "adam", 100, "Adam@100 (N=16)", "#00C853", "s")),
    ):
        xs, xlo, xhi = [], [], []
        for g in y_groups:
            r = fam_idx[(g, "dit630", "tsp_fill", pool, solver, it, "E_arclen")]
            xs.append(r["factor"])
            xlo.append(r["factor"] - r["factor_lo"])
            xhi.append(r["factor_hi"] - r["factor"])
        ax.errorbar(
            xs, y_pos + offset, xerr=[xlo, xhi], fmt=marker, color=color,
            ecolor=color, elinewidth=1.6, capsize=3, markersize=6, label=label, zorder=4,
        )
    ax.axvline(1.0, color="#444444", linestyle="--", lw=1.2, zorder=2)
    ax.set_xscale("log")
    ax.set_xticks([0.2, 0.5, 1.0, 2.0, 5.0])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0.15, 7.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9, color="#1A1A2E")
    ax.invert_yaxis()
    ax.set_xlabel("Median E_arclen ratio (dit630 / tsp_fill, < 1 favors dit630)", fontsize=9.5, color="#1A1A2E")
    ax.set_title("A. OOD Family Breakdown & F-OOD Primary (42 units)", fontsize=10.5, fontweight="bold", color="#1A1A2E", pad=8)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.5)
    ax.text(0.96, 0.72, "F-OOD dit630 N=16 A100:\n0.887x (p_Holm = 0.033)", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.8, color="#1A1A2E",
            bbox=dict(boxstyle="round,pad=0.3", fc="#F5F7FA", ec="#cccccc"))

    # --- Panel B: 7x3 difficulty degradation heatmap (dit630 / tsp_fill at N=16 Adam@100) ---
    ax = axes[0, 1]
    _style(ax)
    lvl_idx = {(r["family"], r["difficulty_rank"], r["a"], r["b"], r["pool"], r["solver"], r["iterations"]): r for r in lvl_rows}
    mat_a100 = np.zeros((len(FAMILIES_ORDER), 3))
    mat_s1 = np.zeros((len(FAMILIES_ORDER), 3))
    lvl_txt = []
    for i, fam in enumerate(FAMILIES_ORDER):
        row_txt = []
        for j in range(3):
            r_a = lvl_idx[(fam, j, "dit630", "tsp_fill", 16, "adam", 100)]
            r_s = lvl_idx[(fam, j, "dit630", "tsp_fill", 1, "none", 0)]
            mat_a100[i, j] = r_a["factor"]
            mat_s1[i, j] = r_s["factor"]
            row_txt.append(f"{r_a['level']}\n{r_a['factor']:.2f}x\n(S1:{r_s['factor']:.2f}x)")
        lvl_txt.append(row_txt)
    log_mat = np.log2(np.clip(mat_a100, 0.25, 8.0))
    norm = TwoSlopeNorm(vmin=-1.5, vcenter=0.0, vmax=2.5)
    im = ax.imshow(log_mat, cmap="RdYlGn_r", norm=norm, aspect="auto")
    ax.grid(False)
    for i in range(len(FAMILIES_ORDER)):
        for j in range(3):
            val = log_mat[i, j]
            txt_col = "white" if (val > 1.4 or val < -1.1) else "#1A1A2E"
            ax.text(j, i, lvl_txt[i][j], ha="center", va="center", fontsize=7.6, color=txt_col, fontweight="bold" if i == 6 and j == 2 else "normal")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Easy level", "Medium level", "Hard level"], fontsize=9, color="#1A1A2E")
    ax.set_yticks(np.arange(len(FAMILIES_ORDER)))
    ax.set_yticklabels([FAMILY_LABELS[f] for f in FAMILIES_ORDER], fontsize=9, color="#1A1A2E")
    ax.set_title("B. Difficulty-Level Degradation (dit630 / tsp_fill, A100 & S1)", fontsize=10.5, fontweight="bold", color="#1A1A2E", pad=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("log2(E_arclen ratio at N=16 A100)", fontsize=8.5, color="#555555")

    # --- Panel C: OOD Anytime curves (Adam vs TSVEC beta=100, N=16, median E_arclen) ---
    ax = axes[1, 0]
    _style(ax)
    budgets = (0, 5, 10, 25, 50, 100, 200, 500, 1000)
    by_key = defaultdict(list)
    for r in curve_rows:
        if int(r["pool"]) != 16:
            continue
        if r["stage"] == "S1" and int(r["iterations"]) == 0:
            by_key[(r["method"], "adam", 0)].append(float(r["E_arclen"]))
            by_key[(r["method"], "tsvec", 0)].append(float(r["E_arclen"]))
        elif r["stage"] == "S3":
            by_key[(r["method"], r["solver"], int(r["iterations"]))].append(float(r["E_arclen"]))
    x_pos = np.arange(len(budgets))
    for m in ("dit630", "unet630", "old500", "tsp_fill", "ray"):
        ys_adam = [float(np.median(by_key[(m, "adam", k)])) for k in budgets]
        lw = 2.4 if m in ("dit630", "tsp_fill") else 1.6
        ax.plot(x_pos, ys_adam, "-o", color=ARM_COLORS[m], lw=lw, markersize=4.5, label=f"{ARM_LABELS[m]} (Adam)")
    for m in ("dit630", "tsp_fill"):
        ys_tsv = [float(np.median(by_key[(m, "tsvec", k)])) for k in budgets]
        ax.plot(x_pos, ys_tsv, "--^", color=ARM_COLORS[m], lw=1.7, alpha=0.8, markersize=4.5, label=f"{ARM_LABELS[m]} (TSVEC β=100)")
    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(b) for b in budgets], fontsize=8.5)
    ax.set_xlabel("Refinement iterations K (N = 16 pool)", fontsize=9.5, color="#1A1A2E")
    ax.set_ylabel("Median E_arclen across 126 stress shapes", fontsize=9.5, color="#1A1A2E")
    ax.set_title("C. OOD Anytime Curves: Adam vs. Coupled TSVEC (β=100)", fontsize=10.5, fontweight="bold", color="#1A1A2E", pad=8)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.5, ncol=2)

    # --- Panel D: In-distribution (VAL, CONF25) vs OOD (Stress-126) shift ---
    ax = axes[1, 1]
    _style(ax)
    io_idx = {(r["panel"], r["metric"], r["a"], r["b"], r["pool"], r["solver"], r["iterations"]): r for r in id_ood_rows}
    regimes = [
        ("Raw N=1", (1, "none", 0)),
        ("Raw N=16", (16, "none", 0)),
        ("Adam@25", (16, "adam", 25)),
        ("Adam@100", (16, "adam", 100)),
        ("Adam@1000", (16, "adam", 1000)),
    ]
    rx = np.arange(len(regimes))
    panel_styles = (
        ("VAL", "VAL (24 densities)", "#1565C0", "o", -0.18),
        ("CONF25", "CONF25 (25 densities)", "#00C853", "s", 0.0),
        ("Stress126_OOD", "Stress-126 OOD (42 units)", "#E65100", "^", 0.18),
    )
    for pnl, lbl, col, mrk, off in panel_styles:
        ys, lo, hi = [], [], []
        for _, (pool, slv, it) in regimes:
            r = io_idx[(pnl, "E_arclen", "dit630", "tsp_fill", pool, slv, it)]
            ys.append(r["factor"])
            lo.append(r["factor"] - r["factor_lo"])
            hi.append(r["factor_hi"] - r["factor"])
        ax.errorbar(rx + off, ys, yerr=[lo, hi], fmt=f"-{mrk}", color=col, ecolor=col,
                    lw=1.7, capsize=3, markersize=5.5, label=lbl)
    ax.axhline(1.0, color="#444444", linestyle="--", lw=1.1)
    ax.set_xticks(rx)
    ax.set_xticklabels([r[0] for r in regimes], fontsize=8.8, color="#1A1A2E")
    ax.set_ylabel("Median E_arclen ratio (dit630 / tsp_fill)", fontsize=9.5, color="#1A1A2E")
    ax.set_title("D. Distribution Shift: VAL vs. CONF25 vs. Stress-126 (dit630)", fontsize=10.5, fontweight="bold", color="#1A1A2E", pad=8)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.3)
    ax.set_ylim(0.35, 2.05)

    fig.suptitle("E2.3 Out-of-Distribution Stress Benchmark (126 Shapes, 7 Families, 42 Independent Units)",
                 fontsize=12.5, fontweight="bold", color="#1A1A2E", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_failure_and_win_panel(
    cases: list[dict],
    grids: dict[str, tuple[dict, np.ndarray]],
    paths: dict[tuple, np.ndarray],
    out_path: pathlib.Path,
) -> dict[str, list[str]]:
    """2x4 trajectory panel in CLAUDE.md aesthetics: top row 4 OOD failures, bottom row 4 OOD wins."""
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for c in cases:
        by_fam[c["family"]].append(c)

    # Select representative diverse failures (top row) and wins (bottom row) deterministically
    ring_worst = sorted(by_fam["rings"], key=lambda r: r["ratio_dit_tsp_a100"], reverse=True)
    stroke_worst = sorted(by_fam["strokes"], key=lambda r: r["ratio_dit_tsp_s1"], reverse=True)
    ms_worst = sorted(by_fam["multiscale"], key=lambda r: r["ratio_dit_tsp_a100"], reverse=True)
    fail_picks = [ring_worst[0], ring_worst[2], stroke_worst[0], ms_worst[0]]

    far_best = sorted(by_fam["far"], key=lambda r: r["ratio_dit_tsp_s1"])
    imb_best = sorted(by_fam["imbalance"], key=lambda r: r["ratio_dit_tsp_s1"])
    isl_best = sorted(by_fam["islands"], key=lambda r: r["ratio_dit_tsp_s1"])
    thin_best = sorted(by_fam["thin"], key=lambda r: r["ratio_dit_tsp_a100"])
    win_picks = [far_best[0], imb_best[0], isl_best[0], thin_best[0]]

    cmap = make_white_inferno()
    fig, axes = plt.subplots(2, 4, figsize=(14.4, 7.6), facecolor="white")
    plt.subplots_adjust(wspace=0.14, hspace=0.34)

    for row_idx, (picks, row_title) in enumerate((
        (fail_picks, "OOD Failure Cases (dit630 loses to tsp_fill)"),
        (win_picks, "OOD Advantage Cases (dit630 beats tsp_fill)"),
    )):
        for col_idx, case in enumerate(picks):
            ax = axes[row_idx, col_idx]
            ax.set_facecolor("white")
            name = case["shape"]
            _, grid = grids[name]
            ax.imshow(grid, origin="lower", extent=[0, 1, 0, 1], cmap=cmap, alpha=0.55, vmin=0.0, vmax=1.0)

            p_tsp_a = paths[(name, "tsp_fill", 16, "S3", "adam", 100)]
            p_dit_s1 = paths[(name, "dit630", 1, "S1", "none", 0)]
            p_dit_a = paths[(name, "dit630", 16, "S3", "adam", 100)]

            ax.plot(p_tsp_a[:, 0], p_tsp_a[:, 1], color="#1565C0", lw=2.3, alpha=0.88, label="tsp_fill + Adam@100")
            ax.plot(p_dit_s1[:, 0], p_dit_s1[:, 1], color="#00C853", lw=1.3, alpha=0.45, linestyle="--", label="dit630 raw S1 (N=1)")
            ax.plot(p_dit_a[:, 0], p_dit_a[:, 1], color="#00C853", lw=2.2, alpha=0.95, label="dit630 + Adam@100")
            ax.scatter([case["start_x"]], [case["start_y"]], color="#1A1A2E", s=34, zorder=6, marker="o",
                       edgecolors="white", linewidths=0.8, label="Shared start")

            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.2, color="#999999")
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_yticks([0.0, 0.5, 1.0])
            ax.tick_params(labelsize=7.5, colors="#555555")
            for sp in ax.spines.values():
                sp.set_color("#cccccc")
            short = f"{case['family']}/{case['level']} (s{case['instance']})"
            ax.set_title(
                f"{short}\nA100: {case['ratio_dit_tsp_a100']:.2f}x | S1: {case['ratio_dit_tsp_s1']:.2f}x",
                fontsize=9.0, fontweight="bold", color="#1A1A2E", pad=5,
            )
            ax.text(
                0.02, 0.03,
                f"E_a A100: dit={case['dit_a100_E_arclen']:.3f}, tsp={case['tsp_a100_E_arclen']:.3f}",
                transform=ax.transAxes, fontsize=7.2, color="#1A1A2E",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.88),
            )
            if col_idx == 0:
                ax.set_ylabel(row_title, fontsize=9.2, fontweight="bold", color="#1A1A2E")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=4,
               frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.0)
    fig.suptitle("E2.3 OOD Trajectory Comparison: Hollow-Ring & Multi-Stroke Failures vs. Far & Imbalanced Wins",
                 fontsize=12.0, fontweight="bold", color="#1A1A2E", y=1.00)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "failure_panel_shapes": [c["shape"] for c in fail_picks],
        "win_panel_shapes": [c["shape"] for c in win_picks],
    }


def compute_mechanism_summary(cases: list[dict]) -> dict:
    """Summarize geometric mechanism differences per family (rings vs far vs all)."""
    summary = {}
    for fam in ("all", *FAMILIES_ORDER):
        part = cases if fam == "all" else [c for c in cases if c["family"] == fam]
        summary[fam] = {
            "n_shapes": len(part),
            "median_ratio_s1": float(np.median([c["ratio_dit_tsp_s1"] for c in part])),
            "median_ratio_a100": float(np.median([c["ratio_dit_tsp_a100"] for c in part])),
            "dit_s1_dwell_med": float(np.median([c["dit_s1_dwell"] for c in part])),
            "tsp_s1_dwell_med": float(np.median([c["tsp_s1_dwell"] for c in part])),
            "dit_s1_low_dens_med": float(np.median([c["dit_s1_low_dens"] for c in part])),
            "tsp_s1_low_dens_med": float(np.median([c["tsp_s1_low_dens"] for c in part])),
            "dit_s1_cov_r05_med": float(np.median([c["dit_s1_cov_r05"] for c in part])),
            "tsp_s1_cov_r05_med": float(np.median([c["tsp_s1_cov_r05"] for c in part])),
            "dit_a100_dwell_med": float(np.median([c["dit_a100_dwell"] for c in part])),
            "tsp_a100_dwell_med": float(np.median([c["tsp_a100_dwell"] for c in part])),
            "dit_a100_cov_r05_med": float(np.median([c["dit_a100_cov_r05"] for c in part])),
            "tsp_a100_cov_r05_med": float(np.median([c["tsp_a100_cov_r05"] for c in part])),
            "dit_s1_length_med": float(np.median([c["dit_s1_length"] for c in part])),
            "tsp_s1_length_med": float(np.median([c["tsp_s1_length"] for c in part])),
        }
    return summary


def run_all(
    runs_dir: pathlib.Path,
    e2_main: pathlib.Path,
    out_dir: pathlib.Path,
) -> dict:
    stress_run = runs_dir / "e2_3_stress"
    ood_src = e2_main / "ood_stress"
    primary_csv = ood_src / "primary.csv"
    exploratory_csv = ood_src / "exploratory.csv"

    verification = verify_ood_primary(stress_run, primary_csv)
    curve_rows = _read_csv(stress_run / "curves.csv")
    primary_rows = _read_csv(primary_csv)
    exploratory_rows = _read_csv(exploratory_csv)

    overall_arms = compute_overall_arms(curve_rows)
    fam_rows, lvl_rows = build_family_and_level_tables(exploratory_rows)
    id_ood_rows = build_id_vs_ood_table(e2_main)
    grids = load_stress_grids()
    paths = load_winner_paths(stress_run, methods=("dit630", "tsp_fill"))
    cases = compute_failure_and_win_cases(curve_rows, grids, paths)
    mech = compute_mechanism_summary(cases)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "ood_overall_arms.csv", overall_arms)
    _write_csv(out_dir / "ood_family_summary.csv", fam_rows)
    _write_csv(out_dir / "ood_level_degradation.csv", lvl_rows)
    _write_csv(out_dir / "ood_id_vs_ood_comparison.csv", id_ood_rows)
    _write_csv(out_dir / "ood_failure_and_win_cases.csv", cases)

    plot_ood_overview(
        primary_rows, fam_rows, lvl_rows, curve_rows, id_ood_rows,
        out_dir / "fig_e2_3_ood_overview.png",
    )
    panel_picks = plot_failure_and_win_panel(
        cases, grids, paths, out_dir / "fig_e2_3_ood_failure_cases.png",
    )

    diagnostics = {
        "verification": verification,
        "panel_picks": panel_picks,
        "mechanism_by_family": mech,
        "worst_5_a100": [
            {"shape": c["shape"], "ratio_a100": c["ratio_dit_tsp_a100"], "ratio_s1": c["ratio_dit_tsp_s1"]}
            for c in cases[:5]
        ],
        "best_5_a100": [
            {"shape": c["shape"], "ratio_a100": c["ratio_dit_tsp_a100"], "ratio_s1": c["ratio_dit_tsp_s1"]}
            for c in cases[-5:][::-1]
        ],
        "worst_5_s1": [
            {"shape": c["shape"], "ratio_s1": c["ratio_dit_tsp_s1"], "ratio_a100": c["ratio_dit_tsp_a100"]}
            for c in sorted(cases, key=lambda r: r["ratio_dit_tsp_s1"], reverse=True)[:5]
        ],
    }
    (out_dir / "ood_diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    return diagnostics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=pathlib.Path, default=DEFAULT_RUNS, help="Path to runs directory")
    parser.add_argument("--e2_main", type=pathlib.Path, default=DEFAULT_E2_MAIN, help="Path to e2_main directory")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT, help="Output directory")
    args = parser.parse_args(argv)

    diag = run_all(args.runs, args.e2_main, args.out)
    v = diag["verification"]
    print(f"Verified F-OOD: {v['complete_cells']}/{v['total_cells']} cells, exact_match={v['exact_match']}, "
          f"max_diff_factor={v['max_abs_diff_factor']:.2e}, max_diff_p_holm={v['max_abs_diff_p_holm']:.2e}")
    print("Panel failure picks:", diag["panel_picks"]["failure_panel_shapes"])
    print("Panel win picks:", diag["panel_picks"]["win_panel_shapes"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
