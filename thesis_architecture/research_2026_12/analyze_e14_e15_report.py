"""E1.4 (prior x refinement factorial & multi-solver active sensing) and E1.5 (dice6 obstacle
active sensing) synthesis, paired obstacle-penalty diagnostics, and publication figures.

Read-only on run directories and existing analyze_e1_* outputs; CPU-only.

Usage:
    python thesis_architecture/research_2026_12/analyze_e14_e15_report.py e14 \
        --base e1_1_main_val --ext e1_4_factorial_val \
        --out Kontext/2026-12-19_autonome_forschung/e1_4_factorial
    python thesis_architecture/research_2026_12/analyze_e14_e15_report.py e15 \
        --base e1_1_main_val --obs e1_5_dice6_val \
        --out Kontext/2026-12-19_autonome_forschung/e1_5_obstacles
"""
from __future__ import annotations

import argparse
import csv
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
from scipy.stats import spearmanr

_HERE = pathlib.Path(__file__).resolve().parent
_THESIS = _HERE.parent
_REPO = _THESIS.parent
if str(_THESIS) not in sys.path:
    sys.path.insert(0, str(_THESIS))
if str(_THESIS / "evaluation_full_matrix") not in sys.path:
    sys.path.insert(0, str(_THESIS / "evaluation_full_matrix"))

from research_2026_12 import analyze_e1_factorial as fac  # noqa: E402
from research_2026_12 import analyze_e1_stats as e1s  # noqa: E402
from research_2026_12 import recovery  # noqa: E402
from research_2026_12 import stats  # noqa: E402

DEFAULT_RESEARCH = _REPO / "Kontext/2026-12-19_autonome_forschung"
DEFAULT_RUNS = DEFAULT_RESEARCH / "runs"

INIT_COLORS = {
    "dit630": "#00C853",
    "unet630": "#1565C0",
    "old500": "#00838F",
    "lin": "#E65100",
}
INIT_LABELS = {
    "dit630": "DiT (dit630)",
    "unet630": "U-Net (unet630)",
    "old500": "U-Net (old500)",
    "lin": "Linear rays (lin)",
}
METHOD_COLORS = {
    "dit630@0": "#00C853",
    "old500@0": "#00838F",
    "dit630+A25": "#2E7D32",
    "old500+A25": "#006064",
    "unet630+A25": "#1565C0",
    "selfsup+A25": "#6A1B9A",
    "lin+A100": "#E65100",
    "igreedy": "#D32F2F",
    "cgreedy": "#AD1457",
    "lawn": "#455A64",
    "rw": "#9E9E9E",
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


def _write_csv(path: pathlib.Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    cols = fieldnames or list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _read_raw_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(True, alpha=0.2, color="#999999", linestyle="-", linewidth=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cccccc")
    ax.tick_params(colors="#555555", labelsize=8)


def _mission_aux_stats(
    missions: list[dict],
    rounds_rows: list[dict[str, str]] | None = None,
) -> dict[tuple[str, str], dict[str, float]]:
    """Compute rec90_rate, mean_round_len, mean_n_rounds, and clean planning time per (kernel, method)."""
    by_km: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for m in missions:
        by_km[(m["kernel"], m["method"])].append(m)

    plan_by_km: dict[tuple[str, str], list[float]] = defaultdict(list)
    len_by_km: dict[tuple[str, str], list[float]] = defaultdict(list)
    ig_by_km: dict[tuple[str, str], list[float]] = defaultdict(list)
    if rounds_rows:
        contended_keys = {
            (m["kernel"], m["method"], m["shape"], int(m["seed"]))
            for m in missions
            if bool(m.get("contended", False))
        }
        for r in rounds_rows:
            k = (r["kernel"], r["method"])
            rl = float(r.get("realized_len", "nan"))
            if math.isfinite(rl):
                len_by_km[k].append(rl)
            ig = float(r.get("info_gain_per_m", "nan"))
            if math.isfinite(ig):
                ig_by_km[k].append(ig)
            mk = (r["kernel"], r["method"], r["shape"], int(r["seed"]))
            r_cont = str(r.get("contended", "False")) == "True"
            if mk not in contended_keys and not r_cont:
                pt = float(r.get("t_plan", r.get("plan_seconds", r.get("plan_sec", "nan"))))
                if math.isfinite(pt) and pt >= 0.0:
                    plan_by_km[k].append(pt)

    out: dict[tuple[str, str], dict[str, float]] = {}
    for km, ms in by_km.items():
        rec90 = [1.0 if bool(m["rec90"]) else 0.0 for m in ms]
        n_rounds = [float(m.get("n_rounds", float("nan"))) for m in ms]
        n_rounds = [v for v in n_rounds if math.isfinite(v)]
        lens = len_by_km.get(km, [])
        if not lens:
            lens = [
                float(m.get("final_cum_dist", m.get("total_dist", float("nan")))) / max(float(m["n_rounds"]), 1.0)
                for m in ms
                if math.isfinite(float(m.get("final_cum_dist", m.get("total_dist", float("nan")))))
                and float(m.get("n_rounds", 0)) > 0
            ]
        pts = plan_by_km.get(km, [])
        igs = ig_by_km.get(km, [])
        out[km] = {
            "n_missions": len(ms),
            "rec90_rate": float(np.mean(rec90)) if rec90 else float("nan"),
            "mean_n_rounds": float(np.mean(n_rounds)) if n_rounds else float("nan"),
            "mean_round_len": float(np.mean(lens)) if lens else float("nan"),
            "plan_sec_med": float(np.median(pts)) if pts else float("nan"),
            "info_gain_per_m_med": float(np.median(igs)) if igs else float("nan"),
            "n_clean_rounds": len(pts),
        }
    return out


# =============================================================================
# E1.4: Prior x Refinement Factorial + Multi-Solver Active Sensing
# =============================================================================

def verify_e14_primary(
    missions: list[dict],
    horizons: list[dict],
    existing_primary_csv: pathlib.Path | None,
    duplicates: dict[str, str],
    n_boot: int,
) -> dict:
    """Recompute F-E14 primary interactions and verify exact agreement with e14_primary.csv."""
    values = fac.endpoint_values(missions, horizons)
    for r in missions:
        values[r["kernel"], r["method"]].setdefault("last_observed", {})[r["shape"], r["seed"]] = r["last_observed"]
    recomputed = fac.primary_rows(values, duplicates, n_boot)
    out = {
        "n_tests": len(recomputed),
        "verified_against_existing": False,
        "max_abs_diff_median": None,
        "max_abs_diff_p_holm": None,
        "recomputed": [
            {
                "family": r["family"],
                "kernel": r["kernel"],
                "net": r["net"],
                "endpoint": r["endpoint"],
                "median_diff": float(r["median_diff"]),
                "ci_lo": float(r["ci_lo"]),
                "ci_hi": float(r["ci_hi"]),
                "p": float(r["p"]),
                "p_holm": float(r["p_holm"]),
                "reject_holm": bool(r["reject_holm"]),
                "short_window_missions": int(r["short_window_missions"]) if r.get("short_window_missions") not in (None, "") else 0,
                "p_observed": float(r["p_observed"]) if r.get("p_observed") not in (None, "") else float(r["p"]),
            }
            for r in recomputed
        ],
    }
    if existing_primary_csv is not None and existing_primary_csv.exists():
        existing = _read_raw_csv(existing_primary_csv)
        if len(existing) != len(recomputed):
            raise ValueError(f"e14_primary.csv row count mismatch: {len(existing)} vs {len(recomputed)}")
        max_dm = 0.0
        max_dp = 0.0
        for rec, ex in zip(recomputed, existing):
            if (rec["family"], rec["kernel"], rec["net"], rec["endpoint"]) != (
                ex["family"], ex["kernel"], ex["net"], ex["endpoint"]
            ):
                raise ValueError("row key mismatch in e14_primary.csv")
            max_dm = max(max_dm, abs(float(rec["median_diff"]) - float(ex["median_diff"])))
            max_dp = max(max_dp, abs(float(rec["p_holm"]) - float(ex["p_holm"])))
        out["verified_against_existing"] = True
        out["max_abs_diff_median"] = max_dm
        out["max_abs_diff_p_holm"] = max_dp
    return out


def compute_e14_matrix(
    missions: list[dict],
    horizons: list[dict],
    rounds_rows: list[dict[str, str]] | None,
    duplicates: dict[str, str],
    n_boot: int = 5000,
) -> tuple[list[dict], list[dict]]:
    """Build (1) Init x K factorial matrix and (2) multi-solver active-sensing comparison table."""
    values = fac.endpoint_values(missions, horizons)
    for r in missions:
        values[r["kernel"], r["method"]].setdefault("last_observed", {})[r["shape"], r["seed"]] = r["last_observed"]
    aux = _mission_aux_stats(missions, rounds_rows)
    endpoints = ("RMDT90", "RMDT75", "H_mean", "H_early", "H_mid", "H_late")

    matrix_rows: list[dict] = []
    for k in e1s.KERNELS:
        for init in fac.INITS:
            for budget in fac.BUDGETS:
                meth = fac.cell(init, budget)
                if (k, meth) not in values:
                    continue
                ax_info = aux.get((k, meth), {})
                for ep in endpoints:
                    units, u, _ = e1s.two_step_unit_means(values[k, meth][ep], duplicates)
                    ci = stats.cluster_bootstrap_ci(u, n_boot=n_boot)
                    matrix_rows.append({
                        "kernel": k,
                        "init": init,
                        "budget": budget,
                        "method": meth,
                        "endpoint": ep,
                        "n_units": len(units),
                        "median": float(ci["estimate"]),
                        "ci_lo": float(ci["lo"]),
                        "ci_hi": float(ci["hi"]),
                        "mean": float(np.mean(u)),
                        "rec90_rate": ax_info.get("rec90_rate", float("nan")),
                        "mean_round_len": ax_info.get("mean_round_len", float("nan")),
                        "mean_n_rounds": ax_info.get("mean_n_rounds", float("nan")),
                        "plan_sec_med": ax_info.get("plan_sec_med", float("nan")),
                        "info_gain_per_m_med": ax_info.get("info_gain_per_m_med", float("nan")),
                    })

    solver_specs = [
        ("raw_0", "dit630@0", "lin@0"),
        ("adam_25", "dit630+A25", "lin+A25"),
        ("adam_100", "dit630+A100", "lin+A100"),
        ("tsvec_b100_40", "dit630+T40", "lin+T40"),
        ("tsvec_free_40", "dit630+U40", "lin+U40"),
        ("sun_60", "dit630+S60", "lin+S60"),
    ]
    solver_rows: list[dict] = []
    for k in e1s.KERNELS:
        for label, m_net, m_lin in solver_specs:
            if (k, m_net) not in values or (k, m_lin) not in values:
                continue
            ax_net = aux.get((k, m_net), {})
            ax_lin = aux.get((k, m_lin), {})
            for ep in ("RMDT90", "H_mean"):
                # Paired prior benefit: dit630 - lin (negative = prior helps)
                eff = fac.effect_row(
                    values, k, f"prior_{label}", [(1, m_net), (-1, m_lin)],
                    ep, duplicates, n_boot,
                )
                # Paired vs raw dit630@0 (positive = solver hurts vs raw)
                vs_raw = (
                    fac.effect_row(
                        values, k, f"{label}_vs_raw", [(1, m_net), (-1, "dit630@0")],
                        ep, duplicates, n_boot,
                    )
                    if (k, "dit630@0") in values and m_net != "dit630@0"
                    else None
                )
                _, u_net, _ = e1s.two_step_unit_means(values[k, m_net][ep], duplicates)
                _, u_lin, _ = e1s.two_step_unit_means(values[k, m_lin][ep], duplicates)
                solver_rows.append({
                    "kernel": k,
                    "solver_setting": label,
                    "method_net": m_net,
                    "method_lin": m_lin,
                    "endpoint": ep,
                    "n_units": eff["n_units"],
                    "net_median": float(np.median(u_net)),
                    "lin_median": float(np.median(u_lin)),
                    "prior_diff_median": float(eff["median_diff"]),
                    "prior_diff_lo": float(eff["ci_lo"]),
                    "prior_diff_hi": float(eff["ci_hi"]),
                    "prior_p": float(eff["p"]),
                    "prior_short_window": int(eff["short_window_missions"]) if eff.get("short_window_missions") not in (None, "") else 0,
                    "prior_p_observed": float(eff["p_observed"]) if eff.get("p_observed") not in (None, "") else float(eff["p"]),
                    "vs_dit630_raw_median": float(vs_raw["median_diff"]) if vs_raw else 0.0,
                    "vs_dit630_raw_lo": float(vs_raw["ci_lo"]) if vs_raw else 0.0,
                    "vs_dit630_raw_hi": float(vs_raw["ci_hi"]) if vs_raw else 0.0,
                    "vs_dit630_raw_p": float(vs_raw["p"]) if vs_raw else 1.0,
                    "vs_dit630_raw_short_window": int(vs_raw["short_window_missions"]) if (vs_raw and vs_raw.get("short_window_missions") not in (None, "")) else 0,
                    "vs_dit630_raw_p_observed": float(vs_raw["p_observed"]) if (vs_raw and vs_raw.get("p_observed") not in (None, "")) else (float(vs_raw["p"]) if vs_raw else 1.0),
                    "net_rec90_rate": ax_net.get("rec90_rate", float("nan")),
                    "lin_rec90_rate": ax_lin.get("rec90_rate", float("nan")),
                    "net_plan_sec_med": ax_net.get("plan_sec_med", float("nan")),
                    "lin_plan_sec_med": ax_lin.get("plan_sec_med", float("nan")),
                    "net_ig_per_m_med": ax_net.get("info_gain_per_m_med", float("nan")),
                    "lin_ig_per_m_med": ax_lin.get("info_gain_per_m_med", float("nan")),
                })
    return matrix_rows, solver_rows


def compute_e14_vs_baselines(
    missions: list[dict],
    horizons: list[dict],
    duplicates: dict[str, str],
    n_boot: int = 5000,
) -> tuple[list[dict], dict[tuple[str, str], float]]:
    """Exploratory paired comparison of E1.4 multi-solver arms against E1.1 baselines (igreedy, lawn)."""
    values = fac.endpoint_values(missions, horizons)
    for r in missions:
        values[r["kernel"], r["method"]].setdefault("last_observed", {})[r["shape"], r["seed"]] = r["last_observed"]
    candidates = ("dit630@0", "dit630+A100", "dit630+T40", "dit630+U40", "dit630+S60", "lin+S60")
    baselines = ("igreedy", "lawn")
    ref_medians: dict[tuple[str, str], float] = {}
    for k in e1s.KERNELS:
        for b in baselines:
            if (k, b) in values:
                _, u_b, _ = e1s.two_step_unit_means(values[k, b]["RMDT90"], duplicates)
                ref_medians[(k, b)] = float(np.median(u_b))
    rows: list[dict] = []
    for k in e1s.KERNELS:
        for m in candidates:
            if (k, m) not in values:
                continue
            for b in baselines:
                if (k, b) not in values:
                    continue
                for ep in ("RMDT90", "H_mean"):
                    eff = fac.effect_row(values, k, f"{m}_vs_{b}", [(1, m), (-1, b)], ep, duplicates, n_boot)
                    _, u_m, _ = e1s.two_step_unit_means(values[k, m][ep], duplicates)
                    _, u_b, _ = e1s.two_step_unit_means(values[k, b][ep], duplicates)
                    rows.append({
                        "kernel": k,
                        "method": m,
                        "baseline": b,
                        "endpoint": ep,
                        "n_units": eff["n_units"],
                        "method_median": float(np.median(u_m)),
                        "baseline_median": float(np.median(u_b)),
                        "diff_median": float(eff["median_diff"]),
                        "ci_lo": float(eff["ci_lo"]),
                        "ci_hi": float(eff["ci_hi"]),
                        "p": float(eff["p"]),
                        "short_window_missions": int(eff["short_window_missions"]) if eff.get("short_window_missions") not in (None, "") else 0,
                        "p_observed": float(eff["p_observed"]) if eff.get("p_observed") not in (None, "") else float(eff["p"]),
                    })
    return rows, ref_medians


def plot_e14_factorial(
    matrix_rows: list[dict],
    solver_rows: list[dict],
    primary_rows: list[dict],
    out_path: pathlib.Path,
    ref_medians: dict[tuple[str, str], float] | None = None,
) -> None:
    """Render 2x2 publication figure for E1.4 prior x refinement factorial and multi-solver comparison."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.5), facecolor="white")
    fig.subplots_adjust(hspace=0.35, wspace=0.28, top=0.90, bottom=0.09, left=0.07, right=0.97)
    m_idx = {(r["kernel"], r["init"], r["budget"], r["endpoint"]): r for r in matrix_rows}
    xs = np.arange(len(fac.BUDGETS))

    # (a) RBF H_mean interaction plot
    ax = axes[0, 0]
    _style_axis(ax)
    for init in fac.INITS:
        ys = [m_idx[("rbf", init, k, "H_mean")]["median"] for k in fac.BUDGETS if ("rbf", init, k, "H_mean") in m_idx]
        lo = [m_idx[("rbf", init, k, "H_mean")]["ci_lo"] for k in fac.BUDGETS if ("rbf", init, k, "H_mean") in m_idx]
        hi = [m_idx[("rbf", init, k, "H_mean")]["ci_hi"] for k in fac.BUDGETS if ("rbf", init, k, "H_mean") in m_idx]
        if len(ys) == len(xs):
            ax.plot(xs, ys, marker="o", lw=2.3 if init in ("dit630", "lin") else 1.8,
                    color=INIT_COLORS[init], label=INIT_LABELS[init])
            ax.fill_between(xs, lo, hi, color=INIT_COLORS[init], alpha=0.10)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"K = {k}" for k in fac.BUDGETS], fontsize=8.5, color="#1A1A2E")
    ax.set_ylabel("Mean Hellinger H(1..60) (lower = better)", fontsize=9.2, color="#1A1A2E")
    ax.set_title("(a) RBF: Prior x Adam refinement interaction (H_mean)", fontsize=10.3, color="#1A1A2E", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.8, loc="best")

    # (b) AK RMDT90 interaction plot
    ax = axes[0, 1]
    _style_axis(ax)
    for init in fac.INITS:
        ys = [m_idx[("ak", init, k, "RMDT90")]["median"] for k in fac.BUDGETS if ("ak", init, k, "RMDT90") in m_idx]
        lo = [m_idx[("ak", init, k, "RMDT90")]["ci_lo"] for k in fac.BUDGETS if ("ak", init, k, "RMDT90") in m_idx]
        hi = [m_idx[("ak", init, k, "RMDT90")]["ci_hi"] for k in fac.BUDGETS if ("ak", init, k, "RMDT90") in m_idx]
        if len(ys) == len(xs):
            ax.plot(xs, ys, marker="o", lw=2.3 if init in ("dit630", "lin") else 1.8,
                    color=INIT_COLORS[init], label=INIT_LABELS[init])
            ax.fill_between(xs, lo, hi, color=INIT_COLORS[init], alpha=0.10)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"K = {k}" for k in fac.BUDGETS], fontsize=8.5, color="#1A1A2E")
    ax.set_ylabel("RMDT90 distance (lower = faster recovery)", fontsize=9.2, color="#1A1A2E")
    ax.set_title("(b) Attentive Kernel: Prior x Adam refinement (RMDT90)", fontsize=10.3, color="#1A1A2E", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.8, loc="best")

    # (c) Multi-solver comparison on AK RMDT90 (dit630 vs lin)
    ax = axes[1, 0]
    _style_axis(ax)
    s_ak = [r for r in solver_rows if r["kernel"] == "ak" and r["endpoint"] == "RMDT90"]
    if s_ak:
        sx = np.arange(len(s_ak))
        w = 0.36
        ax.bar(sx - w / 2, [r["net_median"] for r in s_ak], width=w, color="#00C853", label="dit630 init")
        ax.bar(sx + w / 2, [r["lin_median"] for r in s_ak], width=w, color="#E65100", label="Linear rays init")
        if ref_medians and ("ak", "igreedy") in ref_medians:
            ig_med = ref_medians[("ak", "igreedy")]
            ax.axhline(ig_med, color="#D32F2F", linestyle="--", lw=1.5, label=f"igreedy ref ({ig_med:.1f})")
        ax.set_xticks(sx)
        ax.set_xticklabels([r["solver_setting"].replace("_", "\n") for r in s_ak], fontsize=7.8, color="#1A1A2E")
        ax.set_ylim(0.0, 68.0)
        ax.set_ylabel("Median RMDT90 (AK)", fontsize=9.2, color="#1A1A2E")
        ax.set_title("(c) Multi-solver active sensing on AK: dit630 vs. lin", fontsize=10.3, color="#1A1A2E", fontweight="bold")
        ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.6, ncol=2, loc="upper right")
    else:
        ax.text(0.5, 0.5, "No solver rows", ha="center", va="center", transform=ax.transAxes)

    # (d) Registered DiD forest plot (H_mean)
    ax = axes[1, 1]
    _style_axis(ax)
    p_hm = [r for r in primary_rows if r["endpoint"] == "H_mean"]
    if p_hm:
        py = np.arange(len(p_hm))
        ax.axvline(0.0, color="#888888", linestyle="--", linewidth=1.0)
        for i, r in enumerate(p_hm):
            col = "#00C853" if r["reject_holm"] else "#1565C0"
            ax.errorbar(
                r["median_diff"], i,
                xerr=[[r["median_diff"] - r["ci_lo"]], [r["ci_hi"] - r["median_diff"]]],
                fmt="o", color=col, capsize=3.5, lw=1.8, markersize=5.5,
            )
            sw = int(r.get("short_window_missions", 0))
            if sw > 0:
                lbl = f"p_H=1 ({sw} short; p_obs={r.get('p_observed', float('nan')):.2g})"
            else:
                lbl = f"p_H={r['p_holm']:.3g}"
            ax.text(r["ci_hi"] + 0.0018, i, lbl, va="center", fontsize=7.3, color="#1A1A2E")
        ax.set_yticks(py)
        ax.set_yticklabels([f"{r['kernel'].upper()} {r['net']}" for r in p_hm], fontsize=8.5, color="#1A1A2E")
        lo_x, hi_x = ax.get_xlim()
        span = max(hi_x - lo_x, 1e-3)
        ax.set_xlim(lo_x - 0.04 * span, hi_x + 0.36 * span)
        ax.set_xlabel("DiD = (net+A100 - lin+A100) - (net@0 - lin@0)  [>0: prior shrinks]", fontsize=8.6, color="#1A1A2E")
        ax.set_title("(d) Registered interaction F-E14-H_mean (95% CI, Holm)", fontsize=10.3, color="#1A1A2E", fontweight="bold")
    else:
        ax.text(0.5, 0.5, "No primary rows", ha="center", va="center", transform=ax.transAxes)

    fig.suptitle("E1.4 Active Sensing Factorial (VAL): Learned Prior vs. Ergodic Refinement & Solvers",
                 fontsize=13, color="#1A1A2E", fontweight="bold", y=0.97)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)


def run_e14_report(
    base_run: str = "e1_1_main_val",
    ext_run: str = "e1_4_factorial_val",
    runs_dir: pathlib.Path = DEFAULT_RUNS,
    out_dir: pathlib.Path = DEFAULT_RESEARCH / "e1_4_factorial",
    n_boot: int = 5000,
    no_figures: bool = False,
) -> dict:
    """Run E1.4 verification, decomposition tables, and figures."""
    old_root = e1s.RUNS_ROOT
    try:
        e1s.RUNS_ROOT = runs_dir
        man_a, cfg_a, ms_a, hz_a = fac.read_run(base_run)
        man_b, cfg_b, ms_b, hz_b = fac.read_run(ext_run)
    finally:
        e1s.RUNS_ROOT = old_root

    fac.check_compatible(man_a, man_b, cfg_a, cfg_b)
    missions = ms_a + ms_b
    horizons = hz_a + hz_b

    rounds_rows: list[dict[str, str]] = []
    for rname in (base_run, ext_run):
        rip = runs_dir / rname / "analysis/rounds_info.csv"
        rp = runs_dir / rname / "rounds.csv"
        src = rip if rip.exists() else rp
        if src.exists():
            rounds_rows.extend(_read_raw_csv(src))

    existing_prim = runs_dir / ext_run / "analysis/factorial/e14_primary.csv"
    pv = verify_e14_primary(missions, horizons, existing_prim if existing_prim.exists() else None, e1s.DEFAULT_DUPLICATES, n_boot)
    matrix_rows, solver_rows = compute_e14_matrix(missions, horizons, rounds_rows, e1s.DEFAULT_DUPLICATES, n_boot)
    vs_base_rows, ref_medians = compute_e14_vs_baselines(missions, horizons, e1s.DEFAULT_DUPLICATES, n_boot)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "e14_prior_vs_refine_matrix.csv", matrix_rows)
    _write_csv(out_dir / "e14_solver_comparison.csv", solver_rows)
    if vs_base_rows:
        _write_csv(out_dir / "e14_solvers_vs_baselines.csv", vs_base_rows)
    if not no_figures:
        plot_e14_factorial(matrix_rows, solver_rows, pv["recomputed"], out_dir / "fig_e1_4_factorial.png", ref_medians=ref_medians)

    diag = {
        "base_run": base_run,
        "ext_run": ext_run,
        "primary_verification": pv,
        "n_matrix_rows": len(matrix_rows),
        "n_solver_rows": len(solver_rows),
        "n_vs_baseline_rows": len(vs_base_rows),
    }
    (out_dir / "e14_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    return diag


# =============================================================================
# E1.5: Active Sensing with dice6 Obstacles
# =============================================================================

def compute_e15_vs_free(
    free_missions: list[dict],
    free_horizons: list[dict],
    obs_missions: list[dict],
    obs_horizons: list[dict],
    obs_feas_rows: list[dict[str, str]],
    duplicates: dict[str, str],
    n_boot: int = 5000,
) -> list[dict]:
    """Paired obstacle penalty E1.5 (dice6) - E1.1 (free) on shared methods, all vs. same-start."""
    free_vals = fac.endpoint_values(free_missions, free_horizons)
    obs_vals = fac.endpoint_values(obs_missions, obs_horizons)

    # Extract H(60) per (kernel, method, shape, seed)
    def _h60(horizons: list[dict]) -> dict[tuple[str, str], dict[tuple[str, int], float]]:
        out: dict[tuple[str, str], dict[tuple[str, int], float]] = defaultdict(dict)
        for h in horizons:
            if int(h["D"]) == 60:
                out[(h["kernel"], h["method"])][(h["shape"], int(h["seed"]))] = float(h["hellinger"])
        return out

    free_h60 = _h60(free_horizons)
    obs_h60 = _h60(obs_horizons)
    for km, d in free_h60.items():
        if km in free_vals:
            free_vals[km]["H_60"] = d
    for km, d in obs_h60.items():
        if km in obs_vals:
            obs_vals[km]["H_60"] = d

    redrawn_keys = {
        (r["kernel"], r["method"], r["shape"], int(r["seed"]))
        for r in obs_feas_rows
        if str(r.get("start_redrawn", "False")) == "True"
    }
    obs_rec90 = {
        (m["kernel"], m["method"], m["shape"], int(m["seed"])): 1.0 if bool(m["rec90"]) else 0.0
        for m in obs_missions
    }
    free_rec90 = {
        (m["kernel"], m["method"], m["shape"], int(m["seed"])): 1.0 if bool(m["rec90"]) else 0.0
        for m in free_missions
    }

    shared_kms = sorted(set(free_vals) & set(obs_vals))
    rows_out: list[dict] = []
    for k, meth in shared_kms:
        for ep in ("RMDT90", "H_mean", "H_60"):
            if ep not in free_vals[k, meth] or ep not in obs_vals[k, meth]:
                continue
            a_all = obs_vals[k, meth][ep]
            b_all = free_vals[k, meth][ep]
            common = sorted(set(a_all) & set(b_all))
            if not common:
                continue
            for subset_name, sub_keys in (
                ("all_missions", common),
                ("same_start_only", [sk for sk in common if (k, meth, sk[0], sk[1]) not in redrawn_keys]),
            ):
                valid_keys = [sk for sk in sub_keys if math.isfinite(a_all[sk]) and math.isfinite(b_all[sk])]
                if not valid_keys:
                    continue
                diffs = {sk: a_all[sk] - b_all[sk] for sk in valid_keys}
                units, u, _ = e1s.two_step_unit_means(diffs, duplicates)
                ci = stats.cluster_bootstrap_ci(u, n_boot=n_boot)
                w = stats.wilcoxon_units(u)
                _, u_obs, _ = e1s.two_step_unit_means({sk: a_all[sk] for sk in valid_keys}, duplicates)
                _, u_free, _ = e1s.two_step_unit_means({sk: b_all[sk] for sk in valid_keys}, duplicates)
                rec_o = float(np.mean([obs_rec90[(k, meth, sk[0], sk[1])] for sk in valid_keys]))
                rec_f = float(np.mean([free_rec90[(k, meth, sk[0], sk[1])] for sk in valid_keys]))
                rows_out.append({
                    "kernel": k,
                    "method": meth,
                    "endpoint": ep,
                    "subset": subset_name,
                    "n_pairs": len(valid_keys),
                    "n_units": len(units),
                    "obs_median": float(np.median(u_obs)),
                    "free_median": float(np.median(u_free)),
                    "delta_median": float(ci["estimate"]),
                    "ci_lo": float(ci["lo"]),
                    "ci_hi": float(ci["hi"]),
                    "p_wilcoxon": float(w["p"]),
                    "obs_rec90_rate": rec_o,
                    "free_rec90_rate": rec_f,
                    "delta_rec90_rate": rec_o - rec_f,
                })
    return rows_out


def compute_e15_mass_sensitivity(
    obs_missions: list[dict],
    obs_horizons: list[dict],
    truth_mass_rows: list[dict[str, str]],
    duplicates: dict[str, str],
) -> list[dict]:
    """Correlate obstacle-occluded truth mass per density with RMDT90 and H(60)."""
    mass_by_shape = {r["shape"]: float(r["truth_mass_in_obstacles"]) for r in truth_mass_rows}
    obs_vals = fac.endpoint_values(obs_missions, obs_horizons)
    h60_by_km: dict[tuple[str, str], dict[tuple[str, int], float]] = defaultdict(dict)
    for h in obs_horizons:
        if int(h["D"]) == 60:
            h60_by_km[(h["kernel"], h["method"])][(h["shape"], int(h["seed"]))] = float(h["hellinger"])

    out: list[dict] = []
    for k, meth in sorted(obs_vals):
        for ep, src in (("RMDT90", obs_vals[k, meth]["RMDT90"]), ("H_60", h60_by_km[k, meth])):
            finite_src = {sk: v for sk, v in src.items() if math.isfinite(v) and sk[0] in mass_by_shape}
            if not finite_src:
                continue
            units, u_val, _ = e1s.two_step_unit_means(finite_src, duplicates)
            # Unit-level occluded truth mass (A and greek_upper_0 share the exact same density)
            mass_map = {sk: mass_by_shape[sk[0]] for sk in finite_src}
            u_m_names, u_mass, _ = e1s.two_step_unit_means(mass_map, duplicates)
            if list(units) != list(u_m_names):
                raise AssertionError("unit mismatch in mass sensitivity")
            if len(units) >= 3 and np.std(u_mass) > 0 and np.std(u_val) > 0:
                sp = spearmanr(u_mass, u_val)
                rho, pval = float(sp.statistic), float(sp.pvalue)
            else:
                rho, pval = float("nan"), float("nan")
            high_mask = u_mass >= float(np.median(u_mass))
            out.append({
                "kernel": k,
                "method": meth,
                "endpoint": ep,
                "n_units": len(units),
                "spearman_rho": rho,
                "spearman_p": pval,
                "median_low_mass": float(np.median(u_val[~high_mask])) if (~high_mask).any() else float("nan"),
                "median_high_mass": float(np.median(u_val[high_mask])) if high_mask.any() else float("nan"),
            })
    return out


def plot_e15_obstacles(
    obs_missions: list[dict],
    obs_by_method: list[dict[str, str]],
    penalty_rows: list[dict],
    out_path: pathlib.Path,
) -> None:
    """Render 2x2 publication figure for E1.5 active sensing with dice6 obstacles."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.5), facecolor="white")
    fig.subplots_adjust(hspace=0.35, wspace=0.28, top=0.90, bottom=0.09, left=0.07, right=0.97)

    # (a) AK survival curve (fraction recovered r>=0.90 vs D)
    ax = axes[0, 0]
    _style_axis(ax)
    ak_ms = [m for m in obs_missions if m["kernel"] == "ak"]
    methods_ak = sorted({m["method"] for m in ak_ms})
    grid_d = np.arange(0, 61, 1)
    for meth in methods_ak:
        part = [m for m in ak_ms if m["method"] == meth]
        if not part:
            continue
        frac = [
            float(np.mean([bool(m["rec90"]) and float(m["time90"]) <= d for m in part]))
            for d in grid_d
        ]
        lw = 2.4 if meth in ("dit630@0", "dit630+A25", "igreedy", "lawn") else 1.5
        ax.plot(grid_d, 100.0 * np.asarray(frac), lw=lw, color=METHOD_COLORS.get(meth, "#555555"), label=meth)
    ax.set_xlim(0, 60)
    ax.set_ylim(-2, 103)
    ax.set_xlabel("Cumulative path distance D", fontsize=9.2, color="#1A1A2E")
    ax.set_ylabel("Sustained recovery r >= 0.90 (%)", fontsize=9.2, color="#1A1A2E")
    ax.set_title("(a) E1.5 dice6 (AK): Recovery curves vs. cumulative distance", fontsize=10.2, color="#1A1A2E", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.2, ncol=2, loc="lower right")

    # (b) Paired obstacle penalty delta RMDT90 (dice6 - free) on AK and RBF
    ax = axes[0, 1]
    _style_axis(ax)
    p_ak = [r for r in penalty_rows if r["kernel"] == "ak" and r["endpoint"] == "RMDT90" and r["subset"] == "all_missions"]
    p_ak.sort(key=lambda r: r["delta_median"])
    if p_ak:
        py = np.arange(len(p_ak))
        ax.axvline(0.0, color="#888888", linestyle="--", linewidth=1.0)
        for i, r in enumerate(p_ak):
            col = METHOD_COLORS.get(r["method"], "#1565C0")
            ax.errorbar(
                r["delta_median"], i,
                xerr=[[max(0.0, r["delta_median"] - r["ci_lo"])], [max(0.0, r["ci_hi"] - r["delta_median"])]],
                fmt="o", color=col, capsize=3.5, lw=1.8, markersize=5.5,
            )
        ax.set_yticks(py)
        ax.set_yticklabels([r["method"] for r in p_ak], fontsize=8.4, color="#1A1A2E")
        ax.set_xlabel("Paired delta RMDT90 = dice6 - free  (descriptive: H_ref differs between runs)", fontsize=8.8, color="#1A1A2E")
        ax.set_title("(b) Paired obstacle penalty on AK RMDT90 (95% CI)", fontsize=10.2, color="#1A1A2E", fontweight="bold")
    else:
        ax.text(0.5, 0.5, "No paired AK penalty rows", ha="center", va="center", transform=ax.transAxes)

    # (c) Paired obstacle penalty on H_mean (RBF vs AK)
    ax = axes[1, 0]
    _style_axis(ax)
    p_hm_rbf = {r["method"]: r for r in penalty_rows if r["kernel"] == "rbf" and r["endpoint"] == "H_mean" and r["subset"] == "all_missions"}
    p_hm_ak = {r["method"]: r for r in penalty_rows if r["kernel"] == "ak" and r["endpoint"] == "H_mean" and r["subset"] == "all_missions"}
    meths = sorted(set(p_hm_rbf) & set(p_hm_ak))
    if meths:
        sx = np.arange(len(meths))
        w = 0.36
        ax.axhline(0.0, color="#888888", linestyle="--", linewidth=1.0)
        ax.bar(sx - w / 2, [p_hm_rbf[m]["delta_median"] for m in meths], width=w, color="#1565C0", label="RBF")
        ax.bar(sx + w / 2, [p_hm_ak[m]["delta_median"] for m in meths], width=w, color="#00C853", label="AK")
        ax.set_xticks(sx)
        ax.set_xticklabels(meths, rotation=28, ha="right", fontsize=7.8, color="#1A1A2E")
        ax.set_ylabel("Paired delta H_mean (dice6 - free)", fontsize=9.2, color="#1A1A2E")
        ax.set_title("(c) Reconstruction penalty delta H_mean by kernel", fontsize=10.2, color="#1A1A2E", fontweight="bold")
        lo_y, hi_y = ax.get_ylim()
        ax.set_ylim(lo_y, hi_y + 0.18 * max(hi_y - lo_y, 1e-3))
        ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dddddd", fontsize=8.2, loc="upper right")
    else:
        ax.text(0.5, 0.5, "No paired H_mean rows", ha="center", va="center", transform=ax.transAxes)

    # (d) Detour fallback rate & infeasible winner fraction (AK)
    ax = axes[1, 1]
    _style_axis(ax)
    by_ak = [r for r in obs_by_method if r["kernel"] == "ak"]
    if by_ak:
        by_ak.sort(key=lambda r: float(r["fallback_frac"]) if r["fallback_frac"] not in ("", "nan") else -1.0, reverse=True)
        sx = np.arange(len(by_ak))
        fb = [100.0 * float(r["fallback_frac"]) if r["fallback_frac"] not in ("", "nan") else 0.0 for r in by_ak]
        iw = [100.0 * float(r["infeasible_winner_frac"]) if r["infeasible_winner_frac"] not in ("", "nan") else 0.0 for r in by_ak]
        w = 0.38
        ax.bar(sx - w / 2, fb, width=w, color="#E65100", label="Geometric detour fallback (%)")
        ax.bar(sx + w / 2, iw, width=w, color="#D32F2F", label="Infeasible winner before clearance (%)")
        for i, r in enumerate(by_ak):
            if r["infeasible_winner_frac"] in ("", "nan"):  # geometric baselines have no clearance step
                ax.text(i, 1.5, "n/a", ha="center", va="bottom", fontsize=8.0, color="#555555")
        ax.set_xticks(sx)
        ax.set_xticklabels([r["method"] for r in by_ak], rotation=28, ha="right", fontsize=7.8, color="#1A1A2E")
        ax.set_ylabel("Share of planning rounds (%)", fontsize=9.2, color="#1A1A2E")
        ax.set_title("(d) E1.5 dice6 (AK): Obstacle repair & fallback load", fontsize=10.2, color="#1A1A2E", fontweight="bold")
        lo_y, hi_y = ax.get_ylim()
        ax.set_ylim(lo_y, hi_y + 0.20 * max(hi_y - lo_y, 1e-3))
        ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dddddd", fontsize=7.8, loc="upper right")
    else:
        ax.text(0.5, 0.5, "No obstacle feasibility rows", ha="center", va="center", transform=ax.transAxes)

    fig.suptitle("E1.5 Active Sensing with Obstacles (dice6, VAL): Recovery, Penalty, and Clearance Load",
                 fontsize=13, color="#1A1A2E", fontweight="bold", y=0.97)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)


def compute_e15_href_sensitivity(
    obs_missions: list[dict],
    obs_horizons: list[dict],
    target_kernel: str = "rbf",
    target_shape: str = "rand_gmm_complex_0",
    alt_href_value: float = 0.0999,
    href_json: dict | None = None,
    d_max: float = 60.0,
    duplicates: dict[str, str] = e1s.DEFAULT_DUPLICATES,
    n_boot: int = 5000,
) -> tuple[list[dict], list[dict], dict]:
    """Check sensitivity of E1.5 RMDT90 and F1 Holm verdicts to replacing H_ref on one target.

    Implements the pre-mission sensitivity registered in decisions.md (2026-12-25 23:55) for the
    1/50 dice6 H_ref spread exception (rbf:rand_gmm_complex_0, 15-seed median 0.0999 vs frozen
    3-seed median 0.1049). First verifies exact reproduction of stored rec90/time90 under the
    frozen H_ref before substituting alt_href_value.
    """
    if not (math.isfinite(alt_href_value) and alt_href_value > 0.0):
        raise ValueError(f"alt_href_value must be finite and positive, got {alt_href_value!r}")

    hz_by_key: dict[tuple[str, str, str, int], list[tuple[float, float]]] = defaultdict(list)
    for h in obs_horizons:
        if h["kernel"] == target_kernel and h["shape"] == target_shape:
            hz_by_key[(h["kernel"], h["method"], h["shape"], int(h["seed"]))].append(
                (float(h["D"]), float(h["hellinger"]))
            )

    target_missions = [
        m for m in obs_missions if m["kernel"] == target_kernel and m["shape"] == target_shape
    ]
    if not target_missions:
        raise ValueError(f"no missions found for {target_kernel}:{target_shape}")

    if href_json is not None:
        entry = href_json[target_kernel][target_shape]
        h0_ref = float(entry["H0"])
        href_frozen = float(entry["H_ref"])
    else:
        h0_ref = float(target_missions[0]["H0"])
        href_frozen = float(target_missions[0]["H_ref"])

    if not (h0_ref > alt_href_value):
        raise ValueError(f"H0 ({h0_ref}) must exceed alt_href_value ({alt_href_value})")

    alt_missions: list[dict] = []
    per_method: dict[str, list[dict]] = defaultdict(list)
    frozen_exact_match = True
    max_frozen_err = 0.0
    n_missions_changed = 0

    for m in obs_missions:
        if m["kernel"] != target_kernel or m["shape"] != target_shape:
            alt_missions.append(m)
            continue

        key = (m["kernel"], m["method"], m["shape"], int(m["seed"]))
        pts = sorted(hz_by_key.get(key, []), key=lambda x: x[0])
        if not pts:
            raise ValueError(f"missing horizon curve for {key}")
        grid = np.array([p[0] for p in pts], dtype=np.float64)
        h_vals = np.array([p[1] for p in pts], dtype=np.float64)

        # Verify exact agreement with stored mission summary under frozen H_ref.
        r_froz = recovery.recovery_ratio(h_vals, h0_ref, href_frozen)
        res_froz = recovery.sustained_recovery(grid, r_froz, 0.90, d_max, require_full_followup=True)
        rmdt_stored = min(float(m["time90"]), d_max) if bool(m["rec90"]) else d_max
        rmdt_froz = min(float(res_froz.time), d_max) if res_froz.recovered else d_max
        err = abs(rmdt_stored - rmdt_froz)
        max_frozen_err = max(max_frozen_err, err)
        if bool(res_froz.recovered) != bool(m["rec90"]) or err > 1e-9:
            frozen_exact_match = False

        # Recompute sustained recovery under the alternative 15-seed H_ref.
        r_alt = recovery.recovery_ratio(h_vals, h0_ref, alt_href_value)
        res_alt = recovery.sustained_recovery(grid, r_alt, 0.90, d_max, require_full_followup=True)
        rmdt_alt = min(float(res_alt.time), d_max) if res_alt.recovered else d_max
        changed = (bool(res_alt.recovered) != bool(m["rec90"])) or (abs(rmdt_alt - rmdt_stored) > 1e-9)
        if changed:
            n_missions_changed += 1

        m_alt = dict(m)
        m_alt["H_ref"] = alt_href_value
        m_alt["rec90"] = bool(res_alt.recovered)
        m_alt["time90"] = float(res_alt.time)
        m_alt["first90"] = float(res_alt.first_hit)
        alt_missions.append(m_alt)

        per_method[m["method"]].append({
            "rmdt_frozen": rmdt_stored,
            "rmdt_alt": rmdt_alt,
            "rec_frozen": 1.0 if bool(m["rec90"]) else 0.0,
            "rec_alt": 1.0 if res_alt.recovered else 0.0,
            "changed": 1 if changed else 0,
        })

    if not frozen_exact_match:
        raise AssertionError(
            f"frozen H_ref recomputation did not match stored missions.csv (max_err={max_frozen_err})"
        )

    mission_rows: list[dict] = []
    for meth in sorted(per_method):
        items = per_method[meth]
        rf = float(np.mean([x["rmdt_frozen"] for x in items]))
        ra = float(np.mean([x["rmdt_alt"] for x in items]))
        mission_rows.append({
            "kernel": target_kernel,
            "shape": target_shape,
            "method": meth,
            "n_seeds": len(items),
            "h0": h0_ref,
            "href_frozen": href_frozen,
            "href_alt": alt_href_value,
            "rmdt90_frozen": rf,
            "rmdt90_alt": ra,
            "delta_rmdt90": ra - rf,
            "rec90_rate_frozen": float(np.mean([x["rec_frozen"] for x in items])),
            "rec90_rate_alt": float(np.mean([x["rec_alt"] for x in items])),
            "n_changed_missions": int(sum(x["changed"] for x in items)),
        })

    f1_frozen = e1s.primary_family(obs_missions, d_max, duplicates, n_boot)
    f1_alt = e1s.primary_family(alt_missions, d_max, duplicates, n_boot)
    idx_f = {(r["kernel"], r["method_a"], r["method_b"]): r for r in f1_frozen}
    idx_a = {(r["kernel"], r["method_a"], r["method_b"]): r for r in f1_alt}
    if set(idx_f) != set(idx_a):
        raise AssertionError("F1 contrast keys differ between frozen and alternative H_ref")

    f1_rows: list[dict] = []
    for key in sorted(idx_f):
        rf = idx_f[key]
        ra = idx_a[key]
        f1_rows.append({
            "kernel": key[0],
            "method_a": key[1],
            "method_b": key[2],
            "median_frozen": float(rf["median_diff"]),
            "median_alt": float(ra["median_diff"]),
            "delta_median": float(ra["median_diff"]) - float(rf["median_diff"]),
            "p_frozen": float(rf["p"]),
            "p_alt": float(ra["p"]),
            "p_holm_frozen": float(rf["p_holm"]),
            "p_holm_alt": float(ra["p_holm"]),
            "reject_frozen": bool(rf["reject_holm"]),
            "reject_alt": bool(ra["reject_holm"]),
            "verdict_changed": bool(rf["reject_holm"]) != bool(ra["reject_holm"]),
        })

    summary = {
        "target_kernel": target_kernel,
        "target_shape": target_shape,
        "h0": h0_ref,
        "href_frozen": href_frozen,
        "href_alt": alt_href_value,
        "frozen_exact_match": frozen_exact_match,
        "max_frozen_err": max_frozen_err,
        "n_target_missions": len(target_missions),
        "n_missions_changed": n_missions_changed,
        "n_f1_contrasts": len(f1_rows),
        "n_f1_verdicts_changed": sum(1 for r in f1_rows if r["verdict_changed"]),
        "max_abs_delta_f1_median": max((abs(r["delta_median"]) for r in f1_rows), default=0.0),
        "max_abs_delta_f1_p_holm": max((abs(r["p_holm_alt"] - r["p_holm_frozen"]) for r in f1_rows), default=0.0),
    }
    return mission_rows, f1_rows, summary


def run_e15_report(
    base_run: str = "e1_1_main_val",
    obs_run: str = "e1_5_dice6_val",
    href_run: str = "e1_0_href_val_dice6",
    alt_href_kernel: str = "rbf",
    alt_href_shape: str = "rand_gmm_complex_0",
    alt_href_value: float | None = 0.0999,
    runs_dir: pathlib.Path = DEFAULT_RUNS,
    out_dir: pathlib.Path = DEFAULT_RESEARCH / "e1_5_obstacles",
    n_boot: int = 5000,
    no_figures: bool = False,
) -> dict:
    """Run E1.5 paired obstacle-penalty, occluded-mass sensitivity, H_ref sensitivity, and figures."""
    free_ms = e1s.read_csv(runs_dir / base_run / "analysis/missions.csv")
    free_hz = e1s.read_csv(runs_dir / base_run / "analysis/horizons.csv")
    obs_ms = e1s.read_csv(runs_dir / obs_run / "analysis/missions.csv")
    obs_hz = e1s.read_csv(runs_dir / obs_run / "analysis/horizons.csv")
    obs_feas_ms = _read_raw_csv(runs_dir / obs_run / "analysis/obstacles/missions.csv")
    obs_by_method = _read_raw_csv(runs_dir / obs_run / "analysis/obstacles/by_method.csv")
    truth_mass = _read_raw_csv(runs_dir / obs_run / "analysis/obstacles/truth_mass.csv")

    penalty_rows = compute_e15_vs_free(
        free_ms, free_hz, obs_ms, obs_hz, obs_feas_ms, e1s.DEFAULT_DUPLICATES, n_boot=n_boot
    )
    mass_rows = compute_e15_mass_sensitivity(obs_ms, obs_hz, truth_mass, e1s.DEFAULT_DUPLICATES)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "e15_vs_free_penalty.csv", penalty_rows)
    _write_csv(out_dir / "e15_mass_obstruction_sensitivity.csv", mass_rows)

    href_sens_summary = None
    if alt_href_value is not None and alt_href_value > 0.0:
        href_path = runs_dir / href_run / "h_ref.json"
        href_json = json.loads(href_path.read_text(encoding="utf-8")) if href_path.exists() else None
        hm_rows, hf1_rows, href_sens_summary = compute_e15_href_sensitivity(
            obs_ms,
            obs_hz,
            target_kernel=alt_href_kernel,
            target_shape=alt_href_shape,
            alt_href_value=float(alt_href_value),
            href_json=href_json,
            d_max=60.0,
            duplicates=e1s.DEFAULT_DUPLICATES,
            n_boot=n_boot,
        )
        _write_csv(out_dir / "e15_href_sensitivity_missions.csv", hm_rows)
        _write_csv(out_dir / "e15_href_sensitivity_f1.csv", hf1_rows)

    if not no_figures:
        plot_e15_obstacles(obs_ms, obs_by_method, penalty_rows, out_dir / "fig_e1_5_obstacles.png")

    diag = {
        "base_run": base_run,
        "obs_run": obs_run,
        "href_run": href_run,
        "n_obs_missions": len(obs_ms),
        "n_penalty_rows": len(penalty_rows),
        "n_mass_rows": len(mass_rows),
        "total_collisions": sum(int(r["n_collision"]) for r in obs_by_method),
        "href_sensitivity": href_sens_summary,
    }
    (out_dir / "e15_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    return diag


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    p14 = sub.add_parser("e14", help="Analyze E1.4 prior x refinement factorial")
    p14.add_argument("--base", default="e1_1_main_val")
    p14.add_argument("--ext", default="e1_4_factorial_val")
    p14.add_argument("--runs", type=pathlib.Path, default=DEFAULT_RUNS)
    p14.add_argument("--out", type=pathlib.Path, default=DEFAULT_RESEARCH / "e1_4_factorial")
    p14.add_argument("--n_boot", type=int, default=5000)
    p14.add_argument("--no_figures", action="store_true")

    p15 = sub.add_parser("e15", help="Analyze E1.5 dice6 obstacle active sensing")
    p15.add_argument("--base", default="e1_1_main_val")
    p15.add_argument("--obs", default="e1_5_dice6_val")
    p15.add_argument("--href_run", default="e1_0_href_val_dice6")
    p15.add_argument("--alt_href_kernel", default="rbf")
    p15.add_argument("--alt_href_shape", default="rand_gmm_complex_0")
    p15.add_argument("--alt_href_value", type=float, default=0.0999,
                     help="15-seed H_ref sensitivity value (set <= 0 to skip)")
    p15.add_argument("--runs", type=pathlib.Path, default=DEFAULT_RUNS)
    p15.add_argument("--out", type=pathlib.Path, default=DEFAULT_RESEARCH / "e1_5_obstacles")
    p15.add_argument("--n_boot", type=int, default=5000)
    p15.add_argument("--no_figures", action="store_true")

    args = p.parse_args(argv)
    if args.cmd == "e14":
        diag = run_e14_report(
            base_run=args.base, ext_run=args.ext, runs_dir=args.runs,
            out_dir=args.out, n_boot=args.n_boot, no_figures=args.no_figures,
        )
        pv = diag["primary_verification"]
        print(f"[E1.4 report] verified={pv['verified_against_existing']} "
              f"matrix_rows={diag['n_matrix_rows']} solver_rows={diag['n_solver_rows']}")
    else:
        diag = run_e15_report(
            base_run=args.base, obs_run=args.obs, href_run=args.href_run,
            alt_href_kernel=args.alt_href_kernel, alt_href_shape=args.alt_href_shape,
            alt_href_value=args.alt_href_value if args.alt_href_value > 0 else None,
            runs_dir=args.runs, out_dir=args.out, n_boot=args.n_boot, no_figures=args.no_figures,
        )
        hs = diag.get("href_sensitivity")
        hs_msg = (
            f" href_sens_changed={hs['n_missions_changed']}/{hs['n_target_missions']} "
            f"f1_verdicts_changed={hs['n_f1_verdicts_changed']}"
            if hs else ""
        )
        print(f"[E1.5 report] missions={diag['n_obs_missions']} collisions={diag['total_collisions']} "
              f"penalty_rows={diag['n_penalty_rows']} mass_rows={diag['n_mass_rows']}{hs_msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
