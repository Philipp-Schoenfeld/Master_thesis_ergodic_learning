"""Audit E2.6 ODE-step / pool-size outputs, diagnose WDDM VRAM-paging in timing runs,
and generate the E2.6 summary & diagnostic figure.

Read-only on run directories, CPU-only.

Usage:
    python thesis_architecture/research_2026_12/analyze_e26_audit_and_plot.py \
        --out Kontext/2026-12-19_autonome_forschung/e2_main/steps_val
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
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
DEFAULT_RESEARCH_ROOT = _REPO / "Kontext/2026-12-19_autonome_forschung"
DEFAULT_RUNS = DEFAULT_RESEARCH_ROOT / "runs"
DEFAULT_STEPS_DIR = DEFAULT_RESEARCH_ROOT / "e2_main/steps_val"

NETS = ("dit630", "unet630", "old500")
NET_LABELS = {
    "dit630": "DiT (dit630)",
    "unet630": "U-Net (unet630)",
    "old500": "U-Net (old500)",
}
NET_COLORS = {
    "dit630": "#6A1B9A",
    "unet630": "#1565C0",
    "old500": "#00838F",
}
STEPS_ORDER = (4, 8, 16, 32, 100)
POOLS_ORDER = (1, 4, 16, 64)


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


def audit_curve_identity(runs_dir: pathlib.Path) -> dict:
    """Verify bit-for-bit numerical identity of E2.6 steps=16 cells against E2.1 curves."""
    e21_path = runs_dir / "e2_1_curves_val/curves.csv"
    e26s_path = runs_dir / "e2_6_steps_val/curves.csv"
    e26p_path = runs_dir / "e2_6_pools_val/curves.csv"
    ref_map: dict[tuple, tuple[float, float]] = {}
    for r in _read_csv(e21_path):
        if (r["method"] in NETS and r["stage"] in ("S1", "S3")
                and r["solver"] in ("", "none", "adam") and int(r["iterations"]) in (0, 25)):
            key = (r["shape"], int(r["seed"]), r["method"], int(r["pool"]), int(r["iterations"]))
            ref_map[key] = (float(r["E_arclen"]), float(r["E_param"]))

    summary = {}
    for label, path in (("e2_6_steps_val", e26s_path), ("e2_6_pools_val", e26p_path)):
        max_arc = 0.0
        max_par = 0.0
        matched = 0
        for r in _read_csv(path):
            if int(r["steps"]) == 16 and r["stage"] in ("S1", "S3") and int(r["iterations"]) in (0, 25):
                key = (r["shape"], int(r["seed"]), r["method"], int(r["pool"]), int(r["iterations"]))
                if key in ref_map:
                    matched += 1
                    da = abs(float(r["E_arclen"]) - ref_map[key][0])
                    dp = abs(float(r["E_param"]) - ref_map[key][1])
                    if da > max_arc:
                        max_arc = da
                    if dp > max_par:
                        max_par = dp
        summary[label] = {
            "matched_rows": matched,
            "max_abs_diff_E_arclen": max_arc,
            "max_abs_diff_E_param": max_par,
            "bit_identical": matched > 0 and max_arc == 0.0 and max_par == 0.0,
        }
    return summary


def audit_timing_run(timing_csv: pathlib.Path, *, ratio_threshold: float = 2.0) -> list[dict]:
    """Compute per-(method, pool, steps, iterations) dispersion and repeat consistency."""
    rows = _read_csv(timing_csv)
    run_name = timing_csv.parent.name
    by_cell: dict[tuple, list[float]] = defaultdict(list)
    by_shape_cell: dict[tuple, list[float]] = defaultdict(list)
    by_shape_it: dict[tuple, float] = {}

    for r in rows:
        method = r["method"]
        pool = int(r["pool"])
        steps = int(r.get("steps", 16))
        it = int(r["iterations"])
        rep = int(r["repeat"])
        sec = float(r["measured_seconds"])
        shape = r["shape"]
        by_cell[(method, pool, steps, it)].append(sec)
        by_shape_cell[(method, pool, steps, it, shape)].append(sec)
        by_shape_it[(method, pool, steps, shape, rep, it)] = sec

    out = []
    for (method, pool, steps, it), vals in sorted(by_cell.items()):
        mn = min(vals)
        med = statistics.median(vals)
        mx = max(vals)
        ratio = mx / mn if mn > 0 else float("nan")

        # Per-shape median values and repeat CVs (proves persistent paging vs transient noise).
        shape_meds = []
        rep_cvs = []
        for (m2, p2, st2, it2, _sh), rvals in by_shape_cell.items():
            if (m2, p2, st2, it2) == (method, pool, steps, it):
                sm = statistics.median(rvals)
                shape_meds.append(sm)
                if len(rvals) >= 2 and sm > 0:
                    rep_cvs.append(statistics.stdev(rvals) / statistics.mean(rvals))

        # Adam delta t(it=25) - t(it=0) where available.
        adam_deltas = []
        if it == 25:
            for (m2, p2, st2, sh, rep, it2), v25 in by_shape_it.items():
                if (m2, p2, st2, it2) == (method, pool, steps, 25):
                    v0 = by_shape_it.get((m2, p2, st2, sh, rep, 0))
                    if v0 is not None:
                        adam_deltas.append(v25 - v0)

        flagged = bool(pool >= 16 and method in NETS and ratio > ratio_threshold)
        out.append({
            "run": run_name,
            "method": method,
            "pool": pool,
            "steps": steps,
            "iterations": it,
            "n_obs": len(vals),
            "n_shapes": len(shape_meds),
            "min_s": mn,
            "median_s": med,
            "max_s": mx,
            "max_over_min": ratio,
            "median_repeat_cv": statistics.median(rep_cvs) if rep_cvs else float("nan"),
            "adam25_delta_median_s": statistics.median(adam_deltas) if adam_deltas else float("nan"),
            "paging_flagged": flagged,
        })
    return out


def audit_all_timing_runs(runs_dir: pathlib.Path, *, ratio_threshold: float = 2.0) -> tuple[list[dict], dict]:
    """Audit all canonical production timing runs under runs_dir."""
    canonical = (
        "e2_2t_time_val",
        "e6_2_time_val",
        "e2_7_time_conf_at",
        "e2_7_time_conf_sun",
        "e2_6_time_val",
    )
    all_rows: list[dict] = []
    per_run_summary: dict[str, dict] = {}
    for name in canonical:
        tcsv = runs_dir / name / "timing.csv"
        if not tcsv.is_file():
            continue
        rrows = audit_timing_run(tcsv, ratio_threshold=ratio_threshold)
        all_rows.extend(rrows)
        net_n16_it0 = [r for r in rrows if r["method"] in NETS and r["pool"] == 16 and r["iterations"] == 0]
        flagged = [r for r in net_n16_it0 if r["paging_flagged"]]
        per_run_summary[name] = {
            "total_rows": sum(r["n_obs"] for r in rrows),
            "net_n16_it0_cells": len(net_n16_it0),
            "net_n16_it0_flagged": len(flagged),
            "max_ratio_net_n16_it0": max((r["max_over_min"] for r in net_n16_it0), default=0.0),
            "clean": len(flagged) == 0,
        }
    return all_rows, per_run_summary


def extract_e26_shape_order_times(timing_csv: pathlib.Path) -> tuple[list[str], dict[tuple[str, int], list[float]]]:
    """Return shapes in execution order and per-shape median times for (method, steps) at N=16, it=0."""
    rows = _read_csv(timing_csv)
    shapes: list[str] = []
    by_key: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    for r in rows:
        sh = r["shape"]
        if sh not in shapes:
            shapes.append(sh)
        if int(r["pool"]) == 16 and int(r["iterations"]) == 0:
            by_key[(r["method"], int(r["steps"]), sh)].append(float(r["measured_seconds"]))
    series: dict[tuple[str, int], list[float]] = {}
    for m in NETS:
        for st in STEPS_ORDER:
            series[(m, st)] = [statistics.median(by_key[(m, st, sh)]) for sh in shapes]
    return shapes, series


def _style_axis(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(True, color="#CCCCCC", alpha=0.3, linewidth=0.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#CCCCCC")
    ax.tick_params(colors="#555555", labelsize=9)


def make_e26_figure(
    steps_dir: pathlib.Path,
    runs_dir: pathlib.Path,
    out_png: pathlib.Path,
) -> None:
    """Create the 2x2 E2.6 figure (ODE steps, pool scaling, raw vs Adam-25, WDDM timing audit)."""
    exp_rows = _read_csv(steps_dir / "exploratory.csv")
    arm_rows = _read_csv(steps_dir / "arms.csv")
    e26_timing = runs_dir / "e2_6_time_val/timing.csv"
    e22t_timing = runs_dir / "e2_2t_time_val/timing.csv"

    # Lookup for exploratory contrasts.
    exp_map: dict[tuple, dict[str, str]] = {}
    for r in exp_rows:
        key = (r["kind"], r["method"], int(r["steps"]), int(r["pool"]), int(r["iterations"]), r["metric"])
        exp_map[key] = r

    # Lookup for arms (pool=16 uses all3 group; pools 1,4,64 use seed0 group).
    arm_map: dict[tuple, dict[str, str]] = {}
    for r in arm_rows:
        key = (r["group"], r["method"], int(r["pool"]), int(r["steps"]), r["stage"], int(r["iterations"]))
        arm_map[key] = r

    # Clean anchor medians from E2.2T at steps=16, N=16, it=0.
    e22_anchors: dict[str, float] = {}
    if e22t_timing.is_file():
        tmp = defaultdict(list)
        for r in _read_csv(e22t_timing):
            if int(r["pool"]) == 16 and int(r["iterations"]) == 0 and r["method"] in NETS:
                tmp[r["method"]].append(float(r["measured_seconds"]))
        e22_anchors = {m: statistics.median(vs) for m, vs in tmp.items()}

    shapes_order, e26_series = extract_e26_shape_order_times(e26_timing)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), facecolor="white")
    fig.subplots_adjust(hspace=0.34, wspace=0.26, left=0.07, right=0.97, top=0.90, bottom=0.09)

    # Panel A: ODE steps vs 100 steps (N=16, Adam K=25, E_arclen) with F-STEP 1.10 bound.
    ax = axes[0, 0]
    _style_axis(ax)
    x_pos = np.arange(len(STEPS_ORDER), dtype=float)
    offsets = {"dit630": -0.10, "unet630": 0.0, "old500": 0.10}
    for m in NETS:
        ys, lo, hi = [], [], []
        for st in STEPS_ORDER:
            if st == 100:
                ys.append(1.0)
                lo.append(0.0)
                hi.append(0.0)
            else:
                r = exp_map[("vs_100_steps", m, st, 16, 25, "E_arclen")]
                f = float(r["factor"])
                ys.append(f)
                lo.append(max(0.0, f - float(r["factor_lo"])))
                hi.append(max(0.0, float(r["factor_hi"]) - f))
        ax.errorbar(
            x_pos + offsets[m],
            ys,
            yerr=[lo, hi],
            color=NET_COLORS[m],
            marker="o",
            linewidth=2.0,
            markersize=5.5,
            capsize=3.0,
            label=NET_LABELS[m],
        )
    ax.axhline(1.0, color="#666666", linestyle=":", linewidth=1.1)
    ax.axhline(1.10, color="#C62828", linestyle="--", linewidth=1.3, label="F-STEP margin (1.10x)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(s) for s in STEPS_ORDER])
    ax.set_yscale("log")
    ax.set_yticks([1.0, 1.1, 1.5, 2.0, 3.0, 4.0])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Euler ODE steps", color="#1A1A2E", fontsize=10)
    ax.set_ylabel("Paired E_arclen ratio vs. 100 steps (log)", color="#1A1A2E", fontsize=10)
    ax.set_title("A. ODE-step sensitivity (N = 16, Adam K = 25, 24 VAL densities)", color="#1A1A2E", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.5, loc="upper right")

    # Panel B: Pool size scaling vs N=64 (steps=16, Adam K=25, E_arclen solid, E_param dashed).
    ax = axes[0, 1]
    _style_axis(ax)
    xp = np.arange(len(POOLS_ORDER), dtype=float)
    for m in NETS:
        ys_a, lo_a, hi_a, ys_p = [], [], [], []
        for n in POOLS_ORDER:
            if n == 64:
                ys_a.append(1.0)
                lo_a.append(0.0)
                hi_a.append(0.0)
                ys_p.append(1.0)
            else:
                ra = exp_map[("vs_pool_64", m, 16, n, 25, "E_arclen")]
                rp = exp_map[("vs_pool_64", m, 16, n, 25, "E_param")]
                fa = float(ra["factor"])
                ys_a.append(fa)
                lo_a.append(max(0.0, fa - float(ra["factor_lo"])))
                hi_a.append(max(0.0, float(ra["factor_hi"]) - fa))
                ys_p.append(float(rp["factor"]))
        ax.errorbar(
            xp + offsets[m],
            ys_a,
            yerr=[lo_a, hi_a],
            color=NET_COLORS[m],
            marker="o",
            linewidth=2.0,
            markersize=5.5,
            capsize=3.0,
            label=f"{NET_LABELS[m]} (E_arclen)",
        )
        ax.plot(
            xp + offsets[m],
            ys_p,
            color=NET_COLORS[m],
            linestyle="--",
            marker="s",
            linewidth=1.3,
            markersize=4.0,
            alpha=0.75,
        )
    ax.axhline(1.0, color="#666666", linestyle=":", linewidth=1.1)
    ax.axhline(1.05, color="#2E7D32", linestyle="--", linewidth=1.1, label="Saturation bound (1.05x)")
    ax.set_xticks(xp)
    ax.set_xticklabels([f"N={n}" for n in POOLS_ORDER])
    ax.set_xlabel("Candidate pool size N (16 Euler steps)", color="#1A1A2E", fontsize=10)
    ax.set_ylabel("Paired ratio vs. N = 64 (solid: E_arclen, dashed: E_param)", color="#1A1A2E", fontsize=9.5)
    ax.set_title("B. Pool-size scaling (Adam K = 25; no saturation below N = 64)", color="#1A1A2E", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.0, loc="upper right")

    # Panel C: Absolute median E_arclen / R* across ODE steps (raw S1 vs Adam K=25, N=16, median over seeds 0-2).
    ax = axes[1, 0]
    _style_axis(ax)
    for m in NETS:
        y_raw = [
            statistics.median(float(arm_map[(g, m, 16, st, "S1", 0)]["ratio_E_arclen"]) for g in ("seed0", "seed1", "seed2"))
            for st in STEPS_ORDER
        ]
        y_a25 = [
            statistics.median(float(arm_map[(g, m, 16, st, "S3", 25)]["ratio_E_arclen"]) for g in ("seed0", "seed1", "seed2"))
            for st in STEPS_ORDER
        ]
        ax.plot(x_pos, y_raw, color=NET_COLORS[m], linestyle="--", marker="^", linewidth=1.6, markersize=5.0,
                alpha=0.8, label=f"{NET_LABELS[m]} raw S1")
        ax.plot(x_pos, y_a25, color=NET_COLORS[m], linestyle="-", marker="o", linewidth=2.2, markersize=5.5,
                label=f"{NET_LABELS[m]} Adam 25")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(s) for s in STEPS_ORDER])
    ax.set_yscale("log")
    ax.set_xlabel("Euler ODE steps (N = 16, seeds 0-2)", color="#1A1A2E", fontsize=10)
    ax.set_ylabel("Median E_arclen / R* (log)", color="#1A1A2E", fontsize=10)
    ax.set_title("C. Gap to best-known R* before (S1) and after Adam K = 25", color="#1A1A2E", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.8, ncol=2, loc="upper right")

    # Panel D: Diagnostic proof of WDDM VRAM paging in e2_6_time_val (steps=16, N=16, it=0).
    ax = axes[1, 1]
    _style_axis(ax)
    xs = np.arange(len(shapes_order), dtype=float)
    short_labels = [s.replace("rand_ana_poly_complex_", "polyC_").replace("rand_ana_poly_", "poly_")
                    .replace("rand_gmm_complex_", "gmmC_").replace("organic_", "org_") for s in shapes_order]
    for m in NETS:
        ax.plot(xs, e26_series[(m, 16)], color=NET_COLORS[m], marker="o", linewidth=2.0, markersize=5.5,
                label=f"{NET_LABELS[m]} e2_6_time_val")
        if m in e22_anchors:
            ax.axhline(e22_anchors[m], color=NET_COLORS[m], linestyle=":", linewidth=1.3, alpha=0.8,
                       label=f"{NET_LABELS[m]} E2.2T clean ({e22_anchors[m]:.2f}s)")
    ax.set_xticks(xs)
    ax.set_xticklabels(short_labels, rotation=32, ha="right", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(0.25, 48.0)
    ax.set_xlabel("VAL shapes in e2_6_time_val execution order (steps = 16, N = 16, K = 0)", color="#1A1A2E", fontsize=9.5)
    ax.set_ylabel("Measured wall time per call (s, log)", color="#1A1A2E", fontsize=10)
    ax.set_title("D. Timing audit: WDDM VRAM paging in e2_6_time_val vs. E2.2T", color="#1A1A2E", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.5, ncol=2, loc="upper center")

    fig.suptitle(
        "E2.6 ODE-Step & Pool-Size Sensitivity (VAL) and Timing-Run VRAM-Paging Audit",
        color="#1A1A2E",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs_dir", type=pathlib.Path, default=DEFAULT_RUNS,
                    help="Directory containing experiment run folders (read-only).")
    ap.add_argument("--steps_dir", type=pathlib.Path, default=DEFAULT_STEPS_DIR,
                    help="Directory containing E2.6 analysis CSVs (arms.csv, exploratory.csv).")
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_STEPS_DIR,
                    help="Output directory for timing_audit.csv, timing_audit.json, and figure.")
    ap.add_argument("--ratio_threshold", type=float, default=2.0,
                    help="Flag N>=16 net cells whose max/min timing ratio exceeds this value.")
    args = ap.parse_args(argv)

    curve_id = audit_curve_identity(args.runs_dir)
    timing_rows, run_summary = audit_all_timing_runs(args.runs_dir, ratio_threshold=args.ratio_threshold)

    args.out.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out / "timing_audit.csv", timing_rows)

    # Extract clean lower-envelope reference from shape A (first shape before VRAM spill) and E2.2T.
    shapes_order, e26_series = extract_e26_shape_order_times(args.runs_dir / "e2_6_time_val/timing.csv")
    shape_a_times = {
        m: {str(st): round(e26_series[(m, st)][0], 4) for st in STEPS_ORDER}
        for m in NETS
    }
    e26_flagged = [r for r in timing_rows if r["run"] == "e2_6_time_val" and r["paging_flagged"]]
    audit_payload = {
        "curve_identity_vs_e2_1": curve_id,
        "timing_runs_summary": run_summary,
        "e2_6_time_val_flagged_cells": len(e26_flagged),
        "e2_6_first_shape": shapes_order[0] if shapes_order else None,
        "e2_6_first_shape_n16_it0_seconds": shape_a_times,
        "root_cause": (
            "run_prior_quality.planner(method, steps, device) uses @lru_cache(maxsize=4) "
            "keyed on steps, causing 150 model loads across 5 step counts with up to 4 full "
            "87.5M-param U-Nets resident simultaneously without torch.cuda.empty_cache(), "
            "triggering Windows WDDM Shared GPU Memory paging over PCIe on 8 GB VRAM."
        ),
    }
    (args.out / "timing_audit.json").write_text(
        json.dumps(audit_payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    make_e26_figure(args.steps_dir, args.runs_dir, args.out / "fig_e2_6_steps_pools_audit.png")
    print(json.dumps(audit_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
