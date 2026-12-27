"""Turnkey synthesis, training/gradient diagnostics, GF2 few-step comparison, and publication
figures for the W8.3a axis screening on the frozen reference backbone R (BB2).

Read-only on runs/w8 and runs/w8_rescue; CPU-only; does not modify any locked or fingerprinted
file (lives outside w8/).

Usage (CPU only, from repo root):
    CUDA_VISIBLE_DEVICES=-1 PYTORCH_NVML_BASED_CUDA_CHECK=1 \\
      .venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w8_axis_report.py \\
      --include_tr1 \\
      --reference_out Kontext/2026-12-19_autonome_forschung/w8/axis \\
      --out Kontext/2026-12-19_autonome_forschung/w8/axis_report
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
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_THESIS = _HERE.parent
_REPO = _THESIS.parent
if str(_THESIS) not in sys.path:
    sys.path.insert(0, str(_THESIS))

from research_2026_12 import analyze_w8_diagnostics as w8d  # noqa: E402
from research_2026_12 import w8_axis  # noqa: E402
from research_2026_12 import w8_screen_summary as summ  # noqa: E402
from research_2026_12.analyze_families_and_failures import shape_family  # noqa: E402

DEFAULT_RESEARCH = _REPO / "Kontext/2026-12-19_autonome_forschung"
DEFAULT_RUNS = DEFAULT_RESEARCH / "runs" / "w8"
DEFAULT_RESCUE = DEFAULT_RESEARCH / "runs" / "w8_rescue"
DEFAULT_REF_FILE = DEFAULT_RESEARCH / "w8" / "axis_reference.json"

AXIS_COLORS = {
    "BB": "#1565C0",
    "CE": "#00838F",
    "GF": "#00C853",
    "TR": "#E65100",
    "NOISE": "#757575",
}
FAMILIES_ORDER = ("glyph", "gmm", "ana_poly", "organic")
FEW_STEP_BUDGETS = (1, 2, 4, 16)


def _write_csv(path: pathlib.Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    if fieldnames is None:
        cols: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    cols.append(k)
    else:
        cols = fieldnames
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(True, alpha=0.2, color="#999999", linestyle="-", linewidth=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cccccc")
    ax.tick_params(colors="#555555", labelsize=8)


def _safe_float(val) -> float:
    try:
        x = float(val)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _train_log_summary(run_dir: pathlib.Path) -> dict[str, float]:
    """Extract late-window loss and gradient-norm stability statistics from train_log.jsonl."""
    log_path = run_dir / "train_log.jsonl"
    if not log_path.is_file():
        return {
            "cfm_late_med": float("nan"),
            "erg_late_med": float("nan"),
            "grad_norm_med": float("nan"),
            "grad_norm_p95": float("nan"),
            "spikes_gt10": 0,
            "spikes_gt25": 0,
            "s_per_update_med": float("nan"),
        }
    recs = w8d.load_train_log(run_dir)
    if not recs:
        return {
            "cfm_late_med": float("nan"),
            "erg_late_med": float("nan"),
            "grad_norm_med": float("nan"),
            "grad_norm_p95": float("nan"),
            "spikes_gt10": 0,
            "spikes_gt25": 0,
            "s_per_update_med": float("nan"),
        }
    late = [r for r in recs if int(r["step"]) >= 9990] or recs[-max(1, len(recs) // 4):]
    cfm_vals = [_safe_float(r.get("cfm", r.get("loss_cfm"))) for r in late]
    erg_vals = [_safe_float(r.get("erg", r.get("loss_erg"))) for r in late]
    gn_vals = [_safe_float(r.get("grad_norm")) for r in recs]
    sec_vals = [_safe_float(r.get("seconds_update")) for r in recs]

    cfm_f = [x for x in cfm_vals if math.isfinite(x)]
    erg_f = [x for x in erg_vals if math.isfinite(x)]
    gn_f = [x for x in gn_vals if math.isfinite(x)]
    sec_f = [x for x in sec_vals if math.isfinite(x)]
    return {
        "cfm_late_med": float(np.median(cfm_f)) if cfm_f else float("nan"),
        "erg_late_med": float(np.median(erg_f)) if erg_f else float("nan"),
        "grad_norm_med": float(np.median(gn_f)) if gn_f else float("nan"),
        "grad_norm_p95": float(np.percentile(gn_f, 95)) if gn_f else float("nan"),
        "spikes_gt10": int(sum(1 for x in gn_f if x > 10.0)),
        "spikes_gt25": int(sum(1 for x in gn_f if x > 25.0)),
        "s_per_update_med": float(np.median(sec_f)) if sec_f else float("nan"),
    }


def _last_snapshot_metrics(full_rows: list[dict[str, str]], snapshot: int = w8_axis.UPDATES) -> dict[str, float]:
    """Compute unit-level medians (A/greek_upper_0 merged) at the final snapshot including P12 jerk_phys."""
    sub = [r for r in full_rows if int(r["snapshot"]) == snapshot]
    if not sub:
        return {}

    def _unit_med(fn) -> float:
        by_u: dict[str, list[float]] = defaultdict(list)
        for r in sub:
            v = fn(r)
            if math.isfinite(v):
                by_u[summ.eval_w8.unit_of(r["shape"])].append(v)
        if not by_u:
            return float("nan")
        vals = [float(np.mean(vs)) for vs in by_u.values()]
        return float(np.median(vals))

    raw_jp = _unit_med(lambda r: _safe_float(r.get("raw_jerk_constant")) / max(_safe_float(r.get("raw_len_sel")) ** 3, 1e-12))
    q_jp = _unit_med(lambda r: _safe_float(r.get("q_jerk_constant")) / max(_safe_float(r.get("q_len_it200")) ** 3, 1e-12))
    return {
        "raw_e_arc_sel": _unit_med(lambda r: _safe_float(r.get("raw_e_arc_sel"))),
        "raw_e_par_sel": _unit_med(lambda r: _safe_float(r.get("raw_e_par_sel"))),
        "raw_e_arc_first": _unit_med(lambda r: _safe_float(r.get("raw_e_arc_first"))),
        "diversity": _unit_med(lambda r: _safe_float(r.get("diversity"))),
        "start_err_max": _unit_med(lambda r: _safe_float(r.get("start_err_max"))),
        "boundary_frac_sel": _unit_med(lambda r: _safe_float(r.get("boundary_frac_sel"))),
        "raw_jerk_phys": raw_jp,
        "q_jerk_phys": q_jp,
        "jerk_phys_ratio_a200_vs_raw": float(q_jp / raw_jp) if (math.isfinite(raw_jp) and raw_jp > 0 and math.isfinite(q_jp)) else float("nan"),
        "raw_curv95": _unit_med(lambda r: _safe_float(r.get("raw_curvature_p95"))),
        "q_curv95": _unit_med(lambda r: _safe_float(r.get("q_curvature_p95"))),
    }


def _compare_axis_csv(computed: list[dict], ref_csv: pathlib.Path) -> dict:
    if not ref_csv.is_file():
        return {"checked": False, "reason": f"missing {ref_csv}"}
    ref_rows = _read_csv(ref_csv)
    by_ref = {r["candidate"]: r for r in ref_rows}
    by_new = {r["candidate"]: r for r in computed}
    if set(by_ref) != set(by_new):
        return {
            "checked": True,
            "matched_keys": False,
            "missing": sorted(set(by_ref) - set(by_new)),
            "extra": sorted(set(by_new) - set(by_ref)),
        }
    cols = ("q_ratio", "q_p_wilcoxon", "q_wins", "qp_ratio", "qp_p_wilcoxon", "qp_wins", "n_units")
    max_diff = 0.0
    worst = None
    for cand, r_ref in by_ref.items():
        r_new = by_new[cand]
        for c in cols:
            a, b = _safe_float(r_ref.get(c)), _safe_float(r_new.get(c))
            if math.isnan(a) and math.isnan(b):
                continue
            d = abs(a - b)
            if d > max_diff:
                max_diff = d
                worst = {"candidate": cand, "col": c, "ref": a, "new": b, "abs_diff": d}
    return {"checked": True, "matched_keys": True, "n_rows": len(computed), "max_abs_diff": float(max_diff), "worst": worst}


def compute_gf2_few_step(
    ref_run: dict,
    gf2_run: dict | None,
    reference: str,
    n_boot: int,
) -> list[dict]:
    """Paired comparison of GF2 vs R at 1, 2, 4, and 16 ODE steps (snapshot 13320, 24 VAL units)."""
    if gf2_run is None:
        return []
    rows_out: list[dict] = []
    metrics = ("raw_e_arc_sel", "raw_e_par_sel", "q_e_arc_it25", "q_e_arc_it200", "qp_e_par_it200", "sample_ms")

    def _load_step(run: dict, steps: int) -> list[dict[str, str]]:
        if steps == 16:
            return [r for r in run["full"] if int(r["snapshot"]) == w8_axis.UPDATES]
        p = run["dir"] / "eval" / f"VAL_full_raw_steps{steps}" / "rows.csv"
        return summ.read_rows(p) if p.is_file() else []

    for steps in FEW_STEP_BUDGETS:
        r_ref = _load_step(ref_run, steps)
        r_gf2 = _load_step(gf2_run, steps)
        if not r_ref or not r_gf2:
            continue
        for col in metrics:
            u_ref = summ.unit_values(r_ref, col, snapshots=(w8_axis.UPDATES,))
            u_gf2 = summ.unit_values(r_gf2, col, snapshots=(w8_axis.UPDATES,))
            if set(u_ref) != set(u_gf2) or not u_ref:
                continue
            pr = summ.paired_ratio(u_gf2, u_ref, n_boot=n_boot)
            rows_out.append({
                "steps": steps,
                "metric": col,
                "reference": reference,
                "gf2_median": float(np.median(list(u_gf2.values()))),
                "ref_median": float(np.median(list(u_ref.values()))),
                "ratio_gf2_vs_ref": pr["ratio"],
                "ci_lo": pr["lo"],
                "ci_hi": pr["hi"],
                "p_wilcoxon": pr["p"],
                "gf2_wins": pr["wins"],
                "n_units": pr["n"],
            })
    return rows_out


def compute_axis_family_breakdown(
    pool: dict[str, dict],
    ref_run: dict,
    reference: str,
    n_boot: int,
) -> list[dict]:
    """Paired Q ratio to R stratified by shape family (A/greek_upper_0 merged inside glyph)."""
    base_q = summ.unit_values(ref_run["full"], summ.Q_COL)
    base_qp = summ.unit_values(ref_run["full"], summ.Q_COLS[1])
    fam_units: dict[str, set[str]] = defaultdict(set)
    for u in base_q:
        fam_units[shape_family(u)].add(u)

    rows: list[dict] = []
    for cand, run in sorted(pool.items()):
        if not summ.complete(run["full"]):
            continue
        cq = summ.unit_values(run["full"], summ.Q_COL)
        cqp = summ.unit_values(run["full"], summ.Q_COLS[1])
        for fam in FAMILIES_ORDER:
            us = fam_units.get(fam, set())
            if not us:
                continue
            pr_q = summ.paired_ratio({u: cq[u] for u in us}, {u: base_q[u] for u in us}, n_boot=n_boot)
            pr_qp = summ.paired_ratio({u: cqp[u] for u in us}, {u: base_qp[u] for u in us}, n_boot=n_boot)
            rows.append({
                "candidate": cand,
                "axis": summ.family(cand)[:2],
                "reference": reference,
                "shape_family": fam,
                "n_units": pr_q["n"],
                "small_n": bool(pr_q["n"] < 6),
                "q_ratio": pr_q["ratio"],
                "q_lo": pr_q["lo"],
                "q_hi": pr_q["hi"],
                "q_wins": pr_q["wins"],
                "qp_ratio": pr_qp["ratio"],
                "qp_lo": pr_qp["lo"],
                "qp_hi": pr_qp["hi"],
                "qp_wins": pr_qp["wins"],
            })
    return rows


def _log_ticks(axis, ticks) -> None:
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    axis.set_minor_formatter(NullFormatter())


def _label_points(ax: plt.Axes, pts: list[tuple[float, float, str]], group_px: float = 25.0, gap_pt: float = 9.5) -> None:
    """Label scatter points; three or more crowded points at nearly the same x get a label column on the left."""
    ax.figure.canvas.draw()
    to_pt = 72.0 / ax.figure.dpi
    disp = sorted((*ax.transData.transform((x, y)), x, y, name) for x, y, name in pts)
    groups: list[list] = []
    for d in disp:
        if groups and d[0] - groups[-1][-1][0] < group_px * ax.figure.dpi / 100.0:
            groups[-1].append(d)
        else:
            groups.append([d])
    for g in groups:
        spread_pt = (max(d[1] for d in g) - min(d[1] for d in g)) * to_pt
        if len(g) < 3 or spread_pt > 2 * gap_pt * (len(g) - 1):
            for _, _, x, y, name in g:
                ax.annotate(name, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7.6, color="#1A1A2E")
            continue
        g.sort(key=lambda d: d[1])
        ys = [d[1] * to_pt for d in g]
        start = float(np.mean(ys)) - gap_pt * (len(g) - 1) / 2
        for i, (_, _, x, y, name) in enumerate(g):
            ax.annotate(name, (x, y), xytext=(-20, start + i * gap_pt - ys[i]), textcoords="offset points",
                        fontsize=7.6, color="#1A1A2E", ha="right", va="center",
                        arrowprops=dict(arrowstyle="-", color="#999999", linewidth=0.6))


def plot_axis_overview(
    full_rows: list[dict],
    curve_rows: list[dict],
    reference: str,
    sys1_components: list[str],
    out_png: pathlib.Path,
) -> None:
    """2x2 CLAUDE.md-style overview of W8 axis screening on R."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.0), facecolor="white")
    fig.subplots_adjust(hspace=0.34, wspace=0.28, top=0.90, bottom=0.08, left=0.10, right=0.97)

    cand_rows = [r for r in full_rows if r["candidate"] != reference and math.isfinite(_safe_float(r.get("q_ratio_vs_R")))]
    axis_order = {"NOISE": 0, "CE": 1, "GF": 2, "TR": 3}

    def _sort_key(r):
        ax_k = "NOISE" if r["role"] == "seed replication of R" else r["axis"]
        return (axis_order.get(ax_k, 9), _safe_float(r["q_ratio_vs_R"]))

    cand_rows.sort(key=_sort_key)

    tr3a = next((r for r in cand_rows if r["role"] == "seed replication of R"), None)
    tr3a_q = _safe_float(tr3a["q_ratio_vs_R"]) if tr3a else float("nan")
    tr3a_qp = _safe_float(tr3a["qp_ratio_vs_R"]) if tr3a else float("nan")

    # Panels A (Q) and B (Q_param) forest plots
    for ax, r_col, lo_col, hi_col, noise_val, title in (
        (axes[0, 0], "q_ratio_vs_R", "q_lo", "q_hi", tr3a_q, f"A. Paired Q (E_arclen) Ratio vs {reference} (< 1 better)"),
        (axes[0, 1], "qp_ratio_vs_R", "qp_lo", "qp_hi", tr3a_qp, f"B. Paired Q_param (E_param) Ratio vs {reference} (< 1 better)"),
    ):
        _style_axis(ax)
        if math.isfinite(noise_val) and noise_val > 0:
            lo_band, hi_band = min(noise_val, 1.0 / noise_val), max(noise_val, 1.0 / noise_val)
            ax.axvspan(lo_band, hi_band, color="#9E9E9E", alpha=0.14, label="TR3a seed-43 band")
        ax.axvline(1.0, color="#1A1A2E", linestyle="--", linewidth=1.1, alpha=0.8)
        if cand_rows:
            y = np.arange(len(cand_rows))
            for i, r in enumerate(cand_rows):
                val = _safe_float(r[r_col])
                lo = _safe_float(r[lo_col])
                hi = _safe_float(r[hi_col])
                grp = "NOISE" if r["role"] == "seed replication of R" else r["axis"]
                color = AXIS_COLORS.get(grp, "#333333")
                marker = "D" if r["candidate"] in sys1_components else ("s" if grp == "NOISE" else "o")
                ax.errorbar(
                    val, i,
                    xerr=[[max(0.0, val - lo)], [max(0.0, hi - val)]],
                    fmt=marker, color=color, ecolor=color, elinewidth=1.6, capsize=3, markersize=6.0,
                )
                badge = " [SYS1]" if (r["candidate"] in sys1_components and r_col == "q_ratio_vs_R") else ""
                ax.text(hi * 1.02, i, f"{val:.3f}{badge}", va="center", fontsize=7.4, color="#1A1A2E",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.8))
            ax.set_yticks(y)
            ax.set_yticklabels([f"{r['candidate']} ({r['axis']})" for r in cand_rows], fontsize=8.0)
            ax.invert_yaxis()
            lo_x = min(_safe_float(r[lo_col]) for r in cand_rows)
            hi_x = max(_safe_float(r[hi_col]) for r in cand_rows)
            ax.set_xscale("log")
            _log_ticks(ax.xaxis, [0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0])
            ax.set_xlim(lo_x / 1.06, hi_x * max(1.12, (hi_x / lo_x) ** 0.16))
        ax.set_title(title, fontsize=10.2, fontweight="bold", color="#1A1A2E", pad=8)
        ax.set_xlabel(f"Paired ratio to {reference} (log scale, 95% cluster bootstrap CI)", fontsize=9, color="#333333")
        if math.isfinite(noise_val) and noise_val > 0 and r_col == "q_ratio_vs_R":
            ax.legend(fontsize=7.6, frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper right")

    # Panel C: Pareto (infer_ms vs Q)
    ax_c = axes[1, 0]
    _style_axis(ax_c)
    ms_vals: list[float] = []
    points: list[tuple[float, float, str]] = []
    for r in full_rows:
        ms = _safe_float(r.get("infer_ms_median"))
        qv = _safe_float(r.get("Q"))
        if not (math.isfinite(ms) and ms > 0 and math.isfinite(qv)):
            continue
        ms_vals.append(ms)
        grp = "BB" if r["candidate"] == reference else ("NOISE" if r["role"] == "seed replication of R" else r["axis"])
        color = AXIS_COLORS.get(grp, "#333333")
        marker = "*" if r["candidate"] == reference else ("D" if r["candidate"] in sys1_components else "o")
        size = 135 if marker == "*" else (78 if marker == "D" else 55)
        ax_c.scatter([ms], [qv], color=color, marker=marker, s=size, edgecolors="#1A1A2E", linewidths=0.7, zorder=4)
        points.append((ms, qv, r["candidate"]))
    if ms_vals:
        lo_m, hi_m = min(ms_vals), max(ms_vals)
        pad_m = max((hi_m - lo_m) * 0.14, 2.0)
        ax_c.set_xlim(lo_m - 0.06 * max(hi_m - lo_m, 10.0), hi_m + pad_m)
        ax_c.set_yscale("log")
        _log_ticks(ax_c.yaxis, [0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.3, 0.4])
        lo_q, hi_q = min(p[1] for p in points), max(p[1] for p in points)
        ax_c.set_ylim(lo_q / 1.15, hi_q * 1.12)
        _label_points(ax_c, points)
    ax_c.set_title(f"C. Warm Inference Latency vs Q (* = {reference}, diamond = SYS1)", fontsize=10.0, fontweight="bold", color="#1A1A2E", pad=8)
    ax_c.set_xlabel("Warm GPU inference time for N=16 (ms, lower better)", fontsize=9, color="#333333")
    ax_c.set_ylabel("Q = median E_arclen at Adam@200 (lower better)", fontsize=9, color="#333333")

    # Panel D: Learning curves (q_e_arc_it25 vs updates) for R, TR3a, and best candidate per axis
    ax_d = axes[1, 1]
    _style_axis(ax_d)
    featured = [reference]
    if tr3a is not None:
        featured.append(tr3a["candidate"])
    for ax_code in ("CE", "GF", "TR"):
        ax_cands = [r for r in cand_rows if r["axis"] == ax_code and r["role"] == "candidate"]
        if ax_cands:
            best = min(ax_cands, key=lambda x: _safe_float(x["q_ratio_vs_R"]))["candidate"]
            if best not in featured:
                featured.append(best)
    for cand in featured:
        sub = sorted([r for r in curve_rows if r["candidate"] == cand], key=lambda x: int(x["snapshot"]))
        if not sub:
            continue
        xs = np.array([int(r["snapshot"]) for r in sub], dtype=float)
        ys = np.array([_safe_float(r["q_e_arc_it25"]) for r in sub], dtype=float)
        grp = "BB" if cand == reference else ("NOISE" if cand == "TR3a" else summ.family(cand)[:2])
        color = AXIS_COLORS.get(grp, "#333333")
        ls = "--" if cand == "TR3a" else "-"
        lw = 2.3 if cand == reference else 1.8
        ax_d.plot(xs, ys, marker="o", markersize=4.2, color=color, linestyle=ls, linewidth=lw, label=cand)
    ax_d.axvline(w8_axis.RESCUE_SNAPSHOT, color="#888888", linestyle=":", linewidth=1.0, label="rescue check (3996)")
    ax_d.set_title("D. Learning Curves (Reduced Protocol: Adam@25 E_arclen)", fontsize=10.0, fontweight="bold", color="#1A1A2E", pad=8)
    ax_d.set_xlabel("Training updates", fontsize=9, color="#333333")
    ax_d.set_ylabel("Median E_arclen at Adam@25 (lower better)", fontsize=9, color="#333333")
    ax_d.legend(fontsize=7.6, frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper right")

    fig.suptitle(f"W8.3a · Axis Screening on Frozen Reference {reference} (VAL, 24 Merged Units)", fontsize=12.5, fontweight="bold", color="#1A1A2E", y=0.965)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_gf2_few_step(gf2_rows: list[dict], reference: str, out_png: pathlib.Path) -> None:
    """1x2 CLAUDE.md-style figure comparing GF2 vs R across 1, 2, 4, and 16 ODE steps."""
    if not gf2_rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), facecolor="white")
    fig.subplots_adjust(wspace=0.26, top=0.84, bottom=0.14, left=0.08, right=0.97)

    panels = (
        (axes[0], (("raw_e_arc_sel", "Raw (S1)", ":"), ("q_e_arc_it25", "Adam@25", "--"), ("q_e_arc_it200", "Adam@200", "-")),
         f"A. E_arclen Across Few Steps (GF2 vs {reference})", "Median E_arclen (lower better)"),
        (axes[1], (("raw_e_par_sel", "Raw (S1)", ":"), ("qp_e_par_it200", "Adam@200", "-")),
         f"B. E_param Across Few Steps (GF2 vs {reference})", "Median E_param (lower better)"),
    )
    for ax, spec, title, ylabel in panels:
        _style_axis(ax)
        for col, lbl, ls in spec:
            sub = sorted([r for r in gf2_rows if r["metric"] == col], key=lambda x: int(x["steps"]))
            if not sub:
                continue
            xs = np.array([int(r["steps"]) for r in sub], dtype=float)
            y_gf2 = np.array([_safe_float(r["gf2_median"]) for r in sub], dtype=float)
            y_ref = np.array([_safe_float(r["ref_median"]) for r in sub], dtype=float)
            ax.plot(xs, y_gf2, marker="o", color="#00C853", linestyle=ls, linewidth=2.0, label=f"GF2 · {lbl}")
            ax.plot(xs, y_ref, marker="s", color="#1565C0", linestyle=ls, linewidth=1.8, alpha=0.85, label=f"{reference} · {lbl}")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        _log_ticks(ax.yaxis, [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
        ax.set_xticks([1, 2, 4, 16])
        ax.set_xticklabels(["1", "2", "4", "16"])
        ax.set_title(title, fontsize=10.2, fontweight="bold", color="#1A1A2E", pad=8)
        ax.set_xlabel("Sampling ODE steps (log2 scale)", fontsize=9, color="#333333")
        ax.set_ylabel(ylabel, fontsize=9, color="#333333")
        ax.legend(fontsize=7.6, frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper right")

    fig.suptitle(f"W8.3a · Few-Step Evaluation: GF2 Shortcut/Consistency vs {reference} CFM (Snapshot 13320)", fontsize=11.8, fontweight="bold", color="#1A1A2E", y=0.96)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor="white")
    plt.close(fig)


def run_axis_report(
    out_dir: pathlib.Path,
    *,
    runs_dir: pathlib.Path = DEFAULT_RUNS,
    rescue_dir: pathlib.Path = DEFAULT_RESCUE,
    reference_file: pathlib.Path = DEFAULT_REF_FILE,
    include_tr1: bool = True,
    reference_out: pathlib.Path | None = None,
    n_boot: int = 10_000,
) -> dict:
    """Run complete W8 axis screening synthesis, diagnostics, and publication figures."""
    reference = w8_axis.load_reference(reference_file)
    runs_42 = summ.load_runs(runs_dir, 42)
    runs_43 = summ.load_runs(runs_dir, 43)
    seed_rep = runs_43.get("TR3a")
    rescues = w8_axis.load_rescues(rescue_dir) if rescue_dir.is_dir() else {}

    comp = w8_axis.compare(runs_42, seed_rep, reference, n_boot=n_boot, include_tr1=include_tr1, rescues=rescues)
    comp_rows = comp["rows"]
    comp_summary = comp["summary"]

    # Build effective run pool (matching compare's rescue replacements)
    eligible = w8_axis.ORDER + (w8_axis.LOCKED if include_tr1 else ())
    pool: dict[str, dict] = {c: r for c, r in runs_42.items() if c in eligible and c not in w8_axis.SEEDS}
    if seed_rep is not None:
        pool["TR3a"] = seed_rep
    for c in comp_summary["rescue_replaced"]:
        if c in rescues:
            pool[c] = rescues[c]

    ref_run = runs_42[reference]
    by_cand_comp = {r["candidate"]: r for r in comp_rows}
    tr3a_row = by_cand_comp.get("TR3a")
    tr3a_abs_log_q = abs(math.log(tr3a_row["q_ratio"])) if tr3a_row and tr3a_row["q_ratio"] > 0 else float("nan")

    full_rows: list[dict] = []
    all_runs_for_table = [(reference, ref_run, "reference")] + [
        (c, pool[c], "seed replication of R" if c in w8_axis.SEEDS else "candidate")
        for c in sorted(pool)
        if summ.complete(pool[c]["full"])
    ]
    for cand, run, role in all_runs_for_table:
        u_q = summ.unit_values(run["full"], summ.Q_COL)
        u_qp = summ.unit_values(run["full"], summ.Q_COLS[1])
        u_q25 = summ.unit_values(run["full"], summ.Q_COLS[2])
        u_qp25 = summ.unit_values(run["full"], summ.Q_COLS[3])
        tinfo = run["train"]
        tlog = _train_log_summary(run["dir"])
        last_m = _last_snapshot_metrics(run["full"])
        cr = by_cand_comp.get(cand, {})
        q_rat = _safe_float(cr.get("q_ratio", 1.0 if cand == reference else float("nan")))
        exceeds_noise = (
            bool(abs(math.log(q_rat)) > tr3a_abs_log_q)
            if (cand != reference and role == "candidate" and math.isfinite(q_rat) and q_rat > 0 and math.isfinite(tr3a_abs_log_q))
            else False
        )
        full_rows.append({
            "candidate": cand,
            "axis": summ.family(cand)[:2],
            "role": role,
            "params": tinfo.get("params", ""),
            "s_per_update_med": tlog["s_per_update_med"],
            "train_min_measured": float(_safe_float(tinfo.get("train_seconds_measured")) / 60.0),
            "infer_ms_median": _safe_float(tinfo.get("infer_ms_median")),
            "Q": float(np.median(list(u_q.values()))),
            "Q_param": float(np.median(list(u_qp.values()))),
            "Q25_arc": float(np.median(list(u_q25.values()))),
            "Q25_par": float(np.median(list(u_qp25.values()))),
            "q_ratio_vs_R": q_rat,
            "q_lo": _safe_float(cr.get("q_lo", 1.0 if cand == reference else float("nan"))),
            "q_hi": _safe_float(cr.get("q_hi", 1.0 if cand == reference else float("nan"))),
            "q_p_wilcoxon": _safe_float(cr.get("q_p_wilcoxon", float("nan"))),
            "q_wins": cr.get("q_wins", ""),
            "qp_ratio_vs_R": _safe_float(cr.get("qp_ratio", 1.0 if cand == reference else float("nan"))),
            "qp_lo": _safe_float(cr.get("qp_lo", 1.0 if cand == reference else float("nan"))),
            "qp_hi": _safe_float(cr.get("qp_hi", 1.0 if cand == reference else float("nan"))),
            "qp_p_wilcoxon": _safe_float(cr.get("qp_p_wilcoxon", float("nan"))),
            "qp_wins": cr.get("qp_wins", ""),
            **last_m,
            "cfm_late_med": tlog["cfm_late_med"],
            "erg_late_med": tlog["erg_late_med"],
            "grad_norm_med": tlog["grad_norm_med"],
            "grad_norm_p95": tlog["grad_norm_p95"],
            "spikes_gt10": tlog["spikes_gt10"],
            "spikes_gt25": tlog["spikes_gt25"],
            "exceeds_tr3a_noise_floor": exceeds_noise,
            "beats_R_ci": bool(cand != reference and role == "candidate" and _safe_float(cr.get("q_hi")) < 1.0),
            "selected_for_sys1": bool(cand in comp_summary["sys1_components"]),
            "excluded_from_sys1": bool(cand in comp_summary["sys1_excluded"]),
            "rescue_triggered": bool(cand in comp_summary["rescue_triggers"]),
            "rescue_replaced": bool(cand in comp_summary["rescue_replaced"]),
        })

    # Learning curves across all completed runs + R
    curve_pool = {reference: ref_run, **{c: r for c, r in pool.items() if summ.complete(r["full"])}}
    curve_rows = summ.curves(curve_pool)
    ref_3996 = next(
        (_safe_float(r[w8_axis.RESCUE_COL]) for r in curve_rows if r["candidate"] == reference and int(r["snapshot"]) == w8_axis.RESCUE_SNAPSHOT),
        float("nan"),
    )
    for r in curve_rows:
        v = _safe_float(r.get(w8_axis.RESCUE_COL))
        r["ratio_vs_R_at_3996"] = (
            float(v / ref_3996)
            if (int(r["snapshot"]) == w8_axis.RESCUE_SNAPSHOT and math.isfinite(v) and math.isfinite(ref_3996) and ref_3996 > 0)
            else float("nan")
        )

    fam_rows = compute_axis_family_breakdown(pool, ref_run, reference, n_boot=n_boot)
    gf2_rows = compute_gf2_few_step(ref_run, pool.get("GF2"), reference, n_boot=n_boot)

    repro_check = {"checked": False}
    if reference_out is not None:
        repro_check = _compare_axis_csv(comp_rows, reference_out / "axis_vs_R.csv")

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "axis_vs_R_repro.csv", comp_rows)
    _write_csv(out_dir / "axis_full_table.csv", full_rows)
    _write_csv(out_dir / "axis_learning_curves.csv", curve_rows)
    _write_csv(out_dir / "axis_family_breakdown.csv", fam_rows)
    if gf2_rows:
        _write_csv(out_dir / "gf2_few_step_comparison.csv", gf2_rows)

    fig_overview = out_dir / "fig_w8_axis_overview.png"
    plot_axis_overview(full_rows, curve_rows, reference, comp_summary["sys1_components"], fig_overview)
    figures = [str(fig_overview)]
    if gf2_rows:
        fig_gf2 = out_dir / "fig_w8_gf2_fewstep.png"
        plot_gf2_few_step(gf2_rows, reference, fig_gf2)
        figures.append(str(fig_gf2))

    diag = {
        "reference": reference,
        "status": comp_summary["status"],
        "n_completed_candidates": len([r for r in comp_rows if r["role"] == "candidate"]),
        "tr3a_noise_floor": {
            "present": tr3a_row is not None,
            "q_ratio": tr3a_row["q_ratio"] if tr3a_row else None,
            "qp_ratio": tr3a_row["qp_ratio"] if tr3a_row else None,
        },
        "sys1_components": comp_summary["sys1_components"],
        "sys1_needed": comp_summary["sys1_needed"],
        "sys1_excluded": comp_summary["sys1_excluded"],
        "rescue_triggers": comp_summary["rescue_triggers"],
        "rescue_replaced": comp_summary["rescue_replaced"],
        "missing": comp_summary["missing"],
        "gf2_few_step_present": bool(gf2_rows),
        "repro_check": repro_check,
        "figures": figures,
    }
    (out_dir / "axis_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    return diag


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Turnkey synthesis, diagnostics, and figures for W8 axis screening.")
    ap.add_argument("--runs_dir", type=pathlib.Path, default=DEFAULT_RUNS)
    ap.add_argument("--rescue_dir", type=pathlib.Path, default=DEFAULT_RESCUE)
    ap.add_argument("--reference_file", type=pathlib.Path, default=DEFAULT_REF_FILE)
    ap.add_argument("--include_tr1", action="store_true", help="include TR1 (approved in review #111)")
    ap.add_argument("--reference_out", type=pathlib.Path, default=None, help="optional directory containing axis_vs_R.csv to cross-check")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--n_boot", type=int, default=10_000)
    a = ap.parse_args(argv)
    diag = run_axis_report(
        a.out,
        runs_dir=a.runs_dir,
        rescue_dir=a.rescue_dir,
        reference_file=a.reference_file,
        include_tr1=a.include_tr1,
        reference_out=a.reference_out,
        n_boot=a.n_boot,
    )
    print(json.dumps(diag, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
