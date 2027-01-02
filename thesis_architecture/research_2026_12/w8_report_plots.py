"""Post-analysis, C4 log-ratio sensitivity, and publication plots for W8 full-budget runs.

Consumes the read-only outputs of ``w8_confirm.py`` (``units.csv``, ``contrasts.csv``,
``inputs.json``), ``w8/frozen_conf25/rows.csv``, and ``runs/w8/*/`` training/eval logs
without touching any fingerprinted W8 module or running GPU job.

Features:
1. ``confirm``:
   - Implements the C4 log-ratio Wilcoxon sensitivity analysis from
     ``reviews/w8_confirm_review_r1.md`` alongside ``w8_confirm.py``'s primary
     absolute-difference Wilcoxon test, preserving the fixed Holm family size ``m``
     (including ``incomplete_at_cutoff`` candidates with ``p = 1.0`` per M1/M2).
   - Writes ``log_ratio_sensitivity.csv``, ``confirm_summary.csv``, and
     ``fig_w8_confirm.png`` (CLAUDE.md white-background style).
2. ``curves``:
   - Reads multi-seed ``train_log.jsonl``, ``summaries.jsonl``, and optional
     ``eval/VAL_reduced_raw/rows.csv`` + ``eval/VAL_full_ema0.9999/rows.csv``.
   - Writes ``full_progress_summary.csv``, ``full_learning_curves.csv``, and
     ``fig_w8_full_learning_curves.png`` (gracefully handling in-progress runs).
3. ``frozen_summary``:
   - Summarizes the matched Stage-A frozen CONF25 benchmark panel
     (``dit630``, ``old500``, ``selfsup``) with medians, IQRs, latencies, and
     paired diff vs. log-ratio contrasts.

CPU-only (standard library + NumPy + Matplotlib + ``research_2026_12.stats``;
no PyTorch or JAX imports).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_RESEARCH = Path(__file__).resolve().parent
_THESIS = _RESEARCH.parent
if str(_THESIS) not in sys.path:
    sys.path.insert(0, str(_THESIS))

from research_2026_12 import stats  # noqa: E402

REPO_ROOT = _THESIS.parent
KONTEXT = REPO_ROOT / "Kontext" / "2026-12-19_autonome_forschung"
DEFAULT_SELECTION = KONTEXT / "w8" / "full_budget_selection.json"
DEFAULT_RUNS_ROOT = KONTEXT / "runs" / "w8"
DEFAULT_FROZEN = KONTEXT / "w8" / "frozen_conf25" / "rows.csv"

Q_METRIC = "q_e_arc_it200"
QP_METRIC = "qp_e_par_it200"
Q25_METRIC = "q_e_arc_it25"
QP25_METRIC = "qp_e_par_it25"
METRICS = (Q_METRIC, QP_METRIC, Q25_METRIC, QP25_METRIC)
FROZEN_NAMES = ("dit630", "old500", "selfsup")
FULL_UPDATES = 119_880
SCREEN_UPDATES = 13_320

# Visualization palette following CLAUDE.md
COLOR_TEXT = "#1A1A2E"
COLOR_MUTED = "#555555"
COLOR_SPINE = "#CCCCCC"
COLOR_BLUE = "#1565C0"
COLOR_GREEN = "#00C853"
COLOR_GREEN_DARK = "#008B3A"
COLOR_RED = "#C62828"
COLOR_AMBER = "#E65100"
COLOR_PURPLE = "#6A1B9A"
COLOR_SLATE = "#607D8B"

CANDIDATE_COLORS = {
    "BB0": COLOR_BLUE,
    "CE4": COLOR_GREEN_DARK,
    "BB2": COLOR_AMBER,
    "CE1": COLOR_PURPLE,
    "GF2": "#00838F",
    "dit630": "#37474F",
    "old500": "#78909C",
    "selfsup": "#90A4AE",
}


def _apply_axis_style(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(True, color="#888888", alpha=0.2, linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLOR_SPINE)
        ax.spines[side].set_linewidth(0.9)
    ax.tick_params(colors=COLOR_MUTED, labelsize=9)


def _gmean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all() or np.any(arr <= 0):
        raise ValueError(f"Invalid positive values for geometric mean: {values!r}")
    return float(np.exp(np.mean(np.log(arr))))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if not rows:
            raise ValueError(f"Cannot infer fieldnames for empty CSV: {path}")
        fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _parse_optional_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    x = float(val)
    return x if math.isfinite(x) else None


def load_units_table(path: Path) -> tuple[list[str], dict[str, dict[str, np.ndarray]]]:
    """Load ``w8_confirm.py``'s ``units.csv`` into shape-aligned metric arrays."""
    rows = _read_csv(path)
    if not rows:
        raise ValueError(f"Empty units.csv: {path}")
    by_cand: dict[str, dict[str, dict[str, float]]] = {}
    for row in rows:
        cand = row["candidate"]
        shape = row["shape"]
        bucket = by_cand.setdefault(cand, {})
        if shape in bucket:
            raise ValueError(f"Duplicate shape {shape!r} for candidate {cand!r} in {path}")
        bucket[shape] = {m: float(row[m]) for m in METRICS}

    shape_sets = {cand: set(tbl.keys()) for cand, tbl in by_cand.items()}
    first_cand = next(iter(shape_sets))
    expected_shapes = shape_sets[first_cand]
    for cand, sset in shape_sets.items():
        if sset != expected_shapes:
            raise ValueError(f"Mismatched shape set for {cand!r} vs {first_cand!r}")
    shapes = sorted(expected_shapes)
    if len(shapes) != 25:
        raise ValueError(f"Expected 25 CONF25 shapes in {path}, got {len(shapes)}")

    units: dict[str, dict[str, np.ndarray]] = {}
    for cand, tbl in by_cand.items():
        units[cand] = {
            m: np.asarray([tbl[s][m] for s in shapes], dtype=np.float64)
            for m in METRICS
        }
        for m, arr in units[cand].items():
            if not np.isfinite(arr).all() or np.any(arr <= 0):
                raise ValueError(f"Non-positive or non-finite values for {cand}/{m}")
    return shapes, units


def load_frozen_table(
    path: Path,
    expected_shapes: list[str] | None = None,
) -> tuple[list[str], dict[str, dict[str, np.ndarray]], dict[str, dict[str, float]]]:
    """Load matched Stage-A frozen CONF25 panel rows and extra diagnostics."""
    rows = _read_csv(path)
    if not rows:
        raise ValueError(f"Empty frozen CSV: {path}")
    by_cand: dict[str, dict[str, dict[str, str]]] = {}
    for row in rows:
        cand = row["candidate"]
        shape = row["shape"]
        bucket = by_cand.setdefault(cand, {})
        if shape in bucket:
            raise ValueError(f"Duplicate frozen row {cand}/{shape} in {path}")
        bucket[shape] = row

    if set(by_cand.keys()) != set(FROZEN_NAMES):
        raise ValueError(f"Expected frozen candidates {FROZEN_NAMES}, got {sorted(by_cand)}")
    shapes = expected_shapes if expected_shapes is not None else sorted(by_cand[FROZEN_NAMES[0]])
    for cand in FROZEN_NAMES:
        if set(by_cand[cand].keys()) != set(shapes):
            raise ValueError(f"Frozen candidate {cand} shapes do not match expected 25 shapes")

    units: dict[str, dict[str, np.ndarray]] = {}
    extras: dict[str, dict[str, float]] = {}
    for cand in FROZEN_NAMES:
        tbl = by_cand[cand]
        units[cand] = {
            m: np.asarray([float(tbl[s][m]) for s in shapes], dtype=np.float64)
            for m in METRICS
        }
        sample_ms = [float(tbl[s]["sample_ms"]) for s in shapes if tbl[s].get("sample_ms", "") != ""]
        raw_arc = [float(tbl[s]["raw_e_arc_sel"]) for s in shapes if tbl[s].get("raw_e_arc_sel", "") != ""]
        raw_par = [float(tbl[s]["raw_e_par_sel"]) for s in shapes if tbl[s].get("raw_e_par_sel", "") != ""]
        start_err = [
            float(tbl[s]["start_err_untouched"])
            for s in shapes
            if tbl[s].get("start_err_untouched", "") != ""
        ]
        sampler_diff = [
            float(tbl[s]["sampler_max_diff"])
            for s in shapes
            if tbl[s].get("sampler_max_diff", "") != ""
        ]
        extras[cand] = {
            "sample_ms_median": float(np.median(sample_ms)) if sample_ms else float("nan"),
            "sample_ms_p90": float(np.quantile(sample_ms, 0.90)) if sample_ms else float("nan"),
            "raw_e_arc_median": float(np.median(raw_arc)) if raw_arc else float("nan"),
            "raw_e_par_median": float(np.median(raw_par)) if raw_par else float("nan"),
            "start_err_untouched_median": float(np.median(start_err)) if start_err else float("nan"),
            "sampler_max_diff_max": float(np.max(sampler_diff)) if sampler_diff else float("nan"),
        }
    return shapes, units, extras


def compute_log_ratio_sensitivity(
    contrasts_rows: list[dict[str, str]],
    units: dict[str, dict[str, np.ndarray]],
    frozen_units: dict[str, dict[str, np.ndarray]] | None = None,
    n_boot: int = 10_000,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Compute Review #50 C4 log-ratio Wilcoxon sensitivity alongside w8_confirm contrasts.

    Preserves the exact fixed Holm family size ``m`` on ``(baseline == 'BB0', metric == Q_METRIC)``,
    keeping ``incomplete_at_cutoff`` candidates at ``p_log = 1.0``.
    """
    all_units: dict[str, dict[str, np.ndarray]] = dict(units)
    if frozen_units:
        all_units.update(frozen_units)

    out: list[dict[str, Any]] = []
    primary_indices: list[int] = []

    for row in contrasts_rows:
        cand = row["candidate"]
        base = row["baseline"]
        metric = row["metric"]
        status = row.get("status", "complete") or "complete"
        is_primary = base == "BB0" and metric == Q_METRIC

        p_diff_stored = _parse_optional_float(row.get("p"))
        p_holm_diff = _parse_optional_float(row.get("p_holm"))

        if status == "incomplete_at_cutoff":
            entry = {
                "candidate": cand,
                "baseline": base,
                "metric": metric,
                "status": status,
                "n": 0,
                "median_ratio": "",
                "ratio_lo": "",
                "ratio_hi": "",
                "gmean_ratio": "",
                "gmean_lo": "",
                "gmean_hi": "",
                "p_diff": 1.0,
                "p_holm_diff": 1.0 if p_holm_diff is None else p_holm_diff,
                "p_log": 1.0,
                "p_holm_log": "",
                "disagrees_at_005": False,
            }
            if is_primary:
                primary_indices.append(len(out))
            out.append(entry)
            continue

        if cand not in all_units or base not in all_units:
            raise ValueError(f"Missing unit arrays for contrast {cand} vs {base} ({metric})")

        x = all_units[cand][metric]
        y = all_units[base][metric]
        log_r = np.log(x / y)
        w_log = stats.wilcoxon_units(log_r)
        w_diff = stats.wilcoxon_units(x - y)
        ci_log = stats.cluster_bootstrap_ci(log_r, stat=np.mean, n_boot=n_boot, seed=seed)

        p_diff_use = w_diff["p"] if p_diff_stored is None else p_diff_stored
        entry = {
            "candidate": cand,
            "baseline": base,
            "metric": metric,
            "status": status,
            "n": int(x.size),
            "median_ratio": _parse_optional_float(row.get("ratio")) or float(np.median(x / y)),
            "ratio_lo": _parse_optional_float(row.get("lo")) or "",
            "ratio_hi": _parse_optional_float(row.get("hi")) or "",
            "gmean_ratio": float(math.exp(ci_log["estimate"])),
            "gmean_lo": float(math.exp(ci_log["lo"])),
            "gmean_hi": float(math.exp(ci_log["hi"])),
            "p_diff": float(p_diff_use),
            "p_holm_diff": "" if p_holm_diff is None else float(p_holm_diff),
            "p_log": float(w_log["p"]),
            "p_holm_log": "",
            "disagrees_at_005": (float(p_diff_use) < 0.05) != (float(w_log["p"]) < 0.05),
        }
        if is_primary:
            primary_indices.append(len(out))
        out.append(entry)

    if primary_indices:
        p_adj = stats.holm([float(out[i]["p_log"]) for i in primary_indices])["p_adj"]
        for idx, padj in zip(primary_indices, p_adj):
            out[idx]["p_holm_log"] = float(padj)
            ph_diff = _parse_optional_float(out[idx]["p_holm_diff"])
            if ph_diff is not None:
                out[idx]["disagrees_at_005"] = (ph_diff < 0.05) != (float(padj) < 0.05)
    return out


def collect_run_metadata(run_dirs: list[Path]) -> dict[str, dict[str, float]]:
    """Collect per-candidate parameter counts and warm inference ms from summaries.jsonl."""
    by_cand_ms: dict[str, list[float]] = {}
    by_cand_params: dict[str, list[int]] = {}
    by_cand_su: dict[str, list[float]] = {}

    for rdir in run_dirs:
        sfile = rdir / "summaries.jsonl"
        if not sfile.is_file():
            continue
        lines = [ln.strip() for ln in sfile.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            continue
        last = json.loads(lines[-1])
        cand = str(last.get("candidate", ""))
        if not cand:
            continue
        if "infer_ms_median" in last and last["infer_ms_median"] is not None:
            by_cand_ms.setdefault(cand, []).append(float(last["infer_ms_median"]))
        if "params" in last and last["params"] is not None:
            by_cand_params.setdefault(cand, []).append(int(last["params"]))
        if "s_update_median" in last and last["s_update_median"] is not None:
            by_cand_su.setdefault(cand, []).append(float(last["s_update_median"]))

    meta: dict[str, dict[str, float]] = {}
    for cand in set(by_cand_ms) | set(by_cand_params) | set(by_cand_su):
        meta[cand] = {
            "params": int(by_cand_params[cand][0]) if cand in by_cand_params else "",
            "infer_ms_median": float(np.median(by_cand_ms[cand])) if cand in by_cand_ms else float("nan"),
            "s_update_median": float(np.median(by_cand_su[cand])) if cand in by_cand_su else float("nan"),
        }
    return meta


def build_confirm_summary(
    units: dict[str, dict[str, np.ndarray]],
    contrasts_rows: list[dict[str, str]],
    sensitivity_rows: list[dict[str, Any]],
    frozen_units: dict[str, dict[str, np.ndarray]] | None = None,
    frozen_extras: dict[str, dict[str, float]] | None = None,
    run_meta: dict[str, dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    """Build a compact one-row-per-candidate thesis summary table."""
    c_idx = {(r["candidate"], r["baseline"], r["metric"]): r for r in contrasts_rows}
    s_idx = {(r["candidate"], r["baseline"], r["metric"]): r for r in sensitivity_rows}
    run_meta = run_meta or {}
    frozen_extras = frozen_extras or {}

    incomplete = [
        r["candidate"]
        for r in contrasts_rows
        if r.get("status") == "incomplete_at_cutoff" and r["baseline"] == "BB0" and r["metric"] == Q_METRIC
    ]

    summary: list[dict[str, Any]] = []
    ordered_full = ["BB0"] + [c for c in units if c != "BB0"]
    for cand in ordered_full:
        c_bb0 = c_idx.get((cand, "BB0", Q_METRIC))
        s_bb0 = s_idx.get((cand, "BB0", Q_METRIC))
        c_dit = c_idx.get((cand, "dit630", Q_METRIC))
        m_info = run_meta.get(cand, {})
        infer_ms = m_info.get("infer_ms_median")
        summary.append(
            {
                "candidate": cand,
                "group": "full_budget",
                "status": "complete",
                "n_shapes": int(units[cand][Q_METRIC].size),
                "q_median": float(np.median(units[cand][Q_METRIC])),
                "qp_median": float(np.median(units[cand][QP_METRIC])),
                "q25_median": float(np.median(units[cand][Q25_METRIC])),
                "qp25_median": float(np.median(units[cand][QP25_METRIC])),
                "ratio_vs_bb0": 1.0 if cand == "BB0" else (_parse_optional_float(c_bb0["ratio"]) if c_bb0 else ""),
                "ci_lo_bb0": 1.0 if cand == "BB0" else (_parse_optional_float(c_bb0["lo"]) if c_bb0 else ""),
                "ci_hi_bb0": 1.0 if cand == "BB0" else (_parse_optional_float(c_bb0["hi"]) if c_bb0 else ""),
                "wins_vs_bb0": "" if cand == "BB0" else (int(c_bb0["wins"]) if c_bb0 and c_bb0["wins"] != "" else ""),
                "p_holm_diff_bb0": "" if cand == "BB0" else (s_bb0["p_holm_diff"] if s_bb0 else ""),
                "p_holm_log_bb0": "" if cand == "BB0" else (s_bb0["p_holm_log"] if s_bb0 else ""),
                "c4_disagrees": "" if cand == "BB0" else (bool(s_bb0["disagrees_at_005"]) if s_bb0 else ""),
                "ratio_vs_dit630": _parse_optional_float(c_dit["ratio"]) if c_dit else "",
                "ci_lo_dit630": _parse_optional_float(c_dit["lo"]) if c_dit else "",
                "ci_hi_dit630": _parse_optional_float(c_dit["hi"]) if c_dit else "",
                "downstream_triggered": (str(c_dit.get("downstream", "")).lower() == "true") if c_dit else "",
                "params": m_info.get("params", ""),
                "infer_ms_median": "" if infer_ms is None or not math.isfinite(infer_ms) else round(infer_ms, 2),
            }
        )

    for cand in incomplete:
        s_bb0 = s_idx.get((cand, "BB0", Q_METRIC))
        summary.append(
            {
                "candidate": cand,
                "group": "full_budget",
                "status": "incomplete_at_cutoff",
                "n_shapes": 0,
                "q_median": "",
                "qp_median": "",
                "q25_median": "",
                "qp25_median": "",
                "ratio_vs_bb0": "",
                "ci_lo_bb0": "",
                "ci_hi_bb0": "",
                "wins_vs_bb0": "",
                "p_holm_diff_bb0": 1.0,
                "p_holm_log_bb0": float(s_bb0["p_holm_log"]) if s_bb0 else 1.0,
                "c4_disagrees": False,
                "ratio_vs_dit630": "",
                "ci_lo_dit630": "",
                "ci_hi_dit630": "",
                "downstream_triggered": False,
                "params": run_meta.get(cand, {}).get("params", ""),
                "infer_ms_median": "",
            }
        )

    if frozen_units:
        for cand in FROZEN_NAMES:
            ex = frozen_extras.get(cand, {})
            ms = ex.get("sample_ms_median")
            summary.append(
                {
                    "candidate": cand,
                    "group": "frozen_benchmark",
                    "status": "frozen_descriptive",
                    "n_shapes": int(frozen_units[cand][Q_METRIC].size),
                    "q_median": float(np.median(frozen_units[cand][Q_METRIC])),
                    "qp_median": float(np.median(frozen_units[cand][QP_METRIC])),
                    "q25_median": float(np.median(frozen_units[cand][Q25_METRIC])),
                    "qp25_median": float(np.median(frozen_units[cand][QP25_METRIC])),
                    "ratio_vs_bb0": "",
                    "ci_lo_bb0": "",
                    "ci_hi_bb0": "",
                    "wins_vs_bb0": "",
                    "p_holm_diff_bb0": "",
                    "p_holm_log_bb0": "",
                    "c4_disagrees": "",
                    "ratio_vs_dit630": 1.0 if cand == "dit630" else "",
                    "ci_lo_dit630": "",
                    "ci_hi_dit630": "",
                    "downstream_triggered": "",
                    "params": "",
                    "infer_ms_median": "" if ms is None or not math.isfinite(ms) else round(ms, 2),
                }
            )
    return summary


def plot_w8_confirm(
    out_path: Path,
    units: dict[str, dict[str, np.ndarray]],
    contrasts_rows: list[dict[str, str]],
    sensitivity_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    frozen_units: dict[str, dict[str, np.ndarray]] | None = None,
) -> Path:
    """Render 3-panel CONF25 confirmation figure in CLAUDE.md white-background style."""
    c_idx = {(r["candidate"], r["baseline"], r["metric"]): r for r in contrasts_rows}
    s_idx = {(r["candidate"], r["baseline"], r["metric"]): r for r in sensitivity_rows}
    comp_cands = [
        r["candidate"]
        for r in contrasts_rows
        if r["baseline"] == "BB0" and r["metric"] == Q_METRIC
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), dpi=150, facecolor="white")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.14, wspace=0.30)

    # --- Panel A: Paired ratios vs BB0 (Q and Q') ---
    ax_a = axes[0]
    _apply_axis_style(ax_a)
    ax_a.axvline(1.0, color=COLOR_MUTED, linestyle="--", linewidth=1.1, zorder=1)
    y_positions = np.arange(len(comp_cands))[::-1]
    x_vals_a = [0.7, 1.3]

    for y_pos, cand in zip(y_positions, comp_cands):
        q_row = c_idx.get((cand, "BB0", Q_METRIC))
        qp_row = c_idx.get((cand, "BB0", QP_METRIC))
        sens_q = s_idx.get((cand, "BB0", Q_METRIC))
        if q_row and q_row.get("status") == "incomplete_at_cutoff":
            ax_a.text(
                0.52,
                y_pos,
                "incomplete at cutoff (p_Holm = 1.00)",
                transform=ax_a.get_yaxis_transform(),
                ha="center",
                va="center",
                fontsize=8.3,
                color=COLOR_RED,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FDEDED", "edgecolor": COLOR_RED, "lw": 0.9},
            )
            continue

        if q_row:
            r_val = float(q_row["ratio"])
            lo, hi = float(q_row["lo"]), float(q_row["hi"])
            x_vals_a.extend([lo, hi])
            ax_a.errorbar(
                r_val,
                y_pos + 0.14,
                xerr=[[max(0.0, r_val - lo)], [max(0.0, hi - r_val)]],
                fmt="o",
                color=COLOR_BLUE,
                ecolor=COLOR_BLUE,
                elinewidth=2.0,
                capsize=4,
                markersize=6.5,
                label="Q (E_arclen @200, primary)" if y_pos == y_positions[0] else None,
                zorder=4,
            )
            ph = float(q_row["p_holm"]) if q_row.get("p_holm", "") != "" else float("nan")
            ph_log = _parse_optional_float(sens_q.get("p_holm_log")) if sens_q else None
            txt = f"{r_val:.3f} [{lo:.2f}, {hi:.2f}]  p_H={ph:.3g}"
            if ph_log is not None and sens_q and sens_q.get("disagrees_at_005"):
                txt += f" (log {ph_log:.3g}!)"
            ax_a.text(
                hi + 0.02,
                y_pos + 0.14,
                txt,
                va="center",
                ha="left",
                fontsize=7.8,
                color=COLOR_TEXT,
            )

        if qp_row and qp_row.get("status", "complete") != "incomplete_at_cutoff":
            r_val = float(qp_row["ratio"])
            lo, hi = float(qp_row["lo"]), float(qp_row["hi"])
            x_vals_a.extend([lo, hi])
            ax_a.errorbar(
                r_val,
                y_pos - 0.16,
                xerr=[[max(0.0, r_val - lo)], [max(0.0, hi - r_val)]],
                fmt="s",
                color=COLOR_GREEN_DARK,
                ecolor=COLOR_GREEN_DARK,
                elinewidth=1.6,
                capsize=3.5,
                markersize=5.5,
                label="Q' (E_param @200, secondary)" if y_pos == y_positions[0] else None,
                zorder=3,
            )

    xmin_a = max(0.35, min(x_vals_a) * 0.88)
    xmax_a = max(x_vals_a) * 1.48
    ax_a.set_xlim(xmin_a, xmax_a)
    ax_a.set_ylim(-0.6, max(0.6, len(comp_cands) - 0.4))
    ax_a.set_yticks(y_positions)
    ax_a.set_yticklabels([f"{c} / BB0" for c in comp_cands], color=COLOR_TEXT, fontweight="bold")
    ax_a.set_xlabel("Paired Ratio vs BB0 (< 1 improves)", color=COLOR_TEXT, fontsize=9.5)
    ax_a.set_title("A. Primary F8 Contrasts (CONF25, n = 25)", color=COLOR_TEXT, fontsize=10.5, fontweight="bold", pad=8)
    handles_a, labels_a = ax_a.get_legend_handles_labels()
    if handles_a:
        ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=COLOR_SPINE, fontsize=8)

    # --- Panel B: Per-shape Q distribution across models ---
    ax_b = axes[1]
    _apply_axis_style(ax_b)
    rng = np.random.default_rng(42)
    plot_models: list[tuple[str, np.ndarray, bool]] = []
    for cand in ["BB0"] + [c for c in units if c != "BB0"]:
        plot_models.append((cand, units[cand][Q_METRIC], False))
    if frozen_units:
        for cand in FROZEN_NAMES:
            plot_models.append((cand, frozen_units[cand][Q_METRIC], True))

    if frozen_units and "dit630" in frozen_units:
        dit_med = float(np.median(frozen_units["dit630"][Q_METRIC]))
        ax_b.axhline(dit_med, color=COLOR_MUTED, linestyle=":", linewidth=1.1, label=f"dit630 median ({dit_med:.3f})")

    for idx, (name, vals, is_frozen) in enumerate(plot_models):
        color = CANDIDATE_COLORS.get(name, COLOR_BLUE)
        jitter = rng.uniform(-0.18, 0.18, size=vals.size)
        ax_b.scatter(
            np.full(vals.size, idx) + jitter,
            vals,
            s=18,
            alpha=0.42 if is_frozen else 0.55,
            color=color,
            edgecolors="none",
            zorder=2,
        )
        q25, q50, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
        ax_b.plot([idx, idx], [q25, q75], color=COLOR_TEXT, linewidth=2.0, zorder=3)
        ax_b.plot([idx - 0.25, idx + 0.25], [q50, q50], color=COLOR_TEXT, linewidth=2.6, zorder=4)
        ax_b.text(idx, q75 * 1.15, f"{q50:.3f}", ha="center", va="bottom", fontsize=7.6, color=COLOR_TEXT)

    ax_b.set_yscale("log")
    all_b_vals = np.concatenate([vals for _, vals, _ in plot_models])
    ax_b.set_ylim(float(np.min(all_b_vals)) * 0.78, float(np.max(all_b_vals)) * 1.75)
    ax_b.set_xticks(range(len(plot_models)))
    ax_b.set_xticklabels(
        [f"{n}\n(frozen)" if f else n for n, _, f in plot_models],
        color=COLOR_TEXT,
        fontsize=8.2,
    )
    ax_b.set_ylabel("Q = E_arclen @200 (log scale)", color=COLOR_TEXT, fontsize=9.5)
    ax_b.set_title("B. Per-Shape Q Distribution (CONF25)", color=COLOR_TEXT, fontsize=10.5, fontweight="bold", pad=8)
    if frozen_units and "dit630" in frozen_units:
        ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=COLOR_SPINE, fontsize=8)

    # --- Panel C: Latency vs Quality Pareto (or vs dit630 ratios if no latency) ---
    ax_c = axes[2]
    _apply_axis_style(ax_c)
    pareto_pts = [
        r
        for r in summary_rows
        if r["q_median"] != "" and r["infer_ms_median"] != ""
    ]
    if len(pareto_pts) >= 2:
        pareto_pts_sorted = sorted(pareto_pts, key=lambda r: float(r["infer_ms_median"]))
        front_x, front_y = [], []
        best_q = float("inf")
        for r in pareto_pts_sorted:
            ms_v = float(r["infer_ms_median"])
            q_v = float(r["q_median"])
            if q_v < best_q:
                best_q = q_v
                front_x.append(ms_v)
                front_y.append(q_v)
        if len(front_x) >= 2:
            ax_c.plot(front_x, front_y, linestyle="--", color=COLOR_GREEN_DARK, linewidth=1.3, alpha=0.8, label="Pareto frontier")

        ms_all = [float(r["infer_ms_median"]) for r in pareto_pts]
        q_all = [float(r["q_median"]) for r in pareto_pts]
        ms_span = max(1.0, max(ms_all) - min(ms_all))
        q_span = max(1e-6, max(q_all) - min(q_all))
        ax_c.set_xlim(max(0.0, min(ms_all) - 0.12 * ms_span), max(ms_all) + 0.24 * ms_span)
        ax_c.set_ylim(max(0.0, min(q_all) - 0.14 * q_span), max(q_all) + 0.20 * q_span)

        # Deterministic non-overlapping label offsets in points
        placed: list[tuple[float, float]] = []
        for r in pareto_pts_sorted:
            name = r["candidate"]
            ms_v = float(r["infer_ms_median"])
            q_v = float(r["q_median"])
            is_f = r["group"] == "frozen_benchmark"
            color = CANDIDATE_COLORS.get(name, COLOR_BLUE)
            ax_c.scatter(
                ms_v,
                q_v,
                s=75 if not is_f else 65,
                marker="D" if is_f else "o",
                facecolor="white" if is_f else color,
                edgecolor=color,
                linewidth=1.8,
                zorder=4,
            )
            norm_x = (ms_v - min(ms_all)) / ms_span
            norm_y = (q_v - min(q_all)) / q_span
            dx, dy, ha = (7, 5, "left")
            if norm_x > 0.82:
                dx, dy, ha = (-7, 6, "right")
            if any(abs(norm_x - px) < 0.18 and abs(norm_y - py) < 0.16 for px, py in placed):
                dy = -18 if dy > 0 else 12
            placed.append((norm_x, norm_y))
            ax_c.annotate(
                f"{name}\n({ms_v:.0f} ms)",
                (ms_v, q_v),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=7.9,
                color=COLOR_TEXT,
                fontweight="normal" if is_f else "bold",
            )
        ax_c.set_xlabel("Median Inference Latency [ms], N = 16 (diamonds: timed during evaluation)", color=COLOR_TEXT, fontsize=9.5)
        ax_c.set_ylabel("Median Q = E_arclen @200 (lower is better)", color=COLOR_TEXT, fontsize=9.5)
        ax_c.set_title("C. Quality vs. Inference Latency", color=COLOR_TEXT, fontsize=10.5, fontweight="bold", pad=8)
        if len(front_x) >= 2:
            ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=COLOR_SPINE, fontsize=8)
    else:
        # Fallback: Q_it25 vs Q_it200 grouped bar chart across complete candidates
        names_c = [r["candidate"] for r in summary_rows if r["q_median"] != ""]
        x_c = np.arange(len(names_c))
        q25_vals = [float(r["q25_median"]) for r in summary_rows if r["q_median"] != ""]
        q200_vals = [float(r["q_median"]) for r in summary_rows if r["q_median"] != ""]
        w = 0.36
        ax_c.bar(x_c - w / 2, q25_vals, width=w, color=COLOR_SLATE, alpha=0.85, label="E_arclen @25")
        ax_c.bar(x_c + w / 2, q200_vals, width=w, color=COLOR_BLUE, alpha=0.90, label="E_arclen @200")
        ax_c.set_xticks(x_c)
        ax_c.set_xticklabels(names_c, color=COLOR_TEXT, fontsize=8.5)
        ax_c.set_ylabel("Median E_arclen (CONF25)", color=COLOR_TEXT, fontsize=9.5)
        ax_c.set_title("C. Early (@25) vs. Refined (@200)", color=COLOR_TEXT, fontsize=10.5, fontweight="bold", pad=8)
        ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=COLOR_SPINE, fontsize=8)

    n_inc = sum(1 for r in summary_rows if r["status"] == "incomplete_at_cutoff")
    subtitle = f"Holm family m = {len(comp_cands)} vs BB0 (incomplete at cutoff: {n_inc})"
    fig.suptitle(
        f"W8 Full-Budget Confirmation on CONF25 — {subtitle}",
        color=COLOR_TEXT,
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    return out_path


def _resolve_job_dir(runs_root: Path, candidate: str, seed: int) -> Path:
    """Resolve the read-only run directory for (candidate, seed)."""
    if seed == 42:
        full_dir = runs_root / f"{candidate}-s42-full"
        if full_dir.is_dir():
            return full_dir
    return runs_root / f"{candidate}-s{seed}"


def _read_train_log(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read and deduplicate train_log.jsonl by step -> (steps, loss, cfm)."""
    by_step: dict[int, tuple[float, float]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "step" not in rec or "loss" not in rec:
                continue
            step = int(rec["step"])
            loss = float(rec["loss"])
            cfm = float(rec.get("cfm", loss))
            if math.isfinite(loss):
                by_step[step] = (loss, cfm)
    if not by_step:
        return np.empty(0), np.empty(0), np.empty(0)
    steps = np.asarray(sorted(by_step), dtype=np.int64)
    losses = np.asarray([by_step[int(s)][0] for s in steps], dtype=np.float64)
    cfms = np.asarray([by_step[int(s)][1] for s in steps], dtype=np.float64)
    return steps, losses, cfms


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0:
        return values
    w = max(1, min(int(window), int(values.size)))
    csum = np.cumsum(np.insert(values, 0, 0.0))
    out = np.empty_like(values)
    for i in range(values.size):
        lo = max(0, i - w + 1)
        out[i] = (csum[i + 1] - csum[lo]) / float(i - lo + 1)
    return out


def _val_snapshot_medians(rows_csv: Path, metric_col: str) -> dict[int, float]:
    """Compute per-snapshot VAL median over base units (merging duplicate shapes geometrically)."""
    if not rows_csv.is_file():
        return {}
    rows = _read_csv(rows_csv)
    by_snap_unit: dict[int, dict[str, list[float]]] = {}
    for row in rows:
        val_s = row.get(metric_col, "")
        if val_s in ("", None):
            continue
        snap = int(row["snapshot"])
        unit = row.get("unit") or row["shape"]
        by_snap_unit.setdefault(snap, {}).setdefault(unit, []).append(float(val_s))

    medians: dict[int, float] = {}
    for snap, umap in sorted(by_snap_unit.items()):
        uvals = [_gmean(vs) for vs in umap.values()]
        if uvals:
            medians[snap] = float(np.median(uvals))
    return medians


def build_learning_curves(
    selection_path: Path,
    runs_root: Path,
    out_dir: Path,
    window: int = 500,
    max_points_per_run: int = 240,
) -> dict[str, Path]:
    """Extract multi-seed training progress and VAL learning curves, and render figure."""
    sel = json.loads(selection_path.read_text(encoding="utf-8"))
    candidates = [e["candidate"] for e in sel["candidates"]]
    seeds = [int(s) for s in sel.get("seeds", (42, 43, 44))]

    progress_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    series_by_cand: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {}
    val25_by_cand: dict[str, dict[int, list[float]]] = {}
    val200_by_cand: dict[str, dict[int, list[float]]] = {}

    for cand in candidates:
        for seed in seeds:
            rdir = _resolve_job_dir(runs_root, cand, seed)
            tlog = rdir / "train_log.jsonl"
            sfile = rdir / "summaries.jsonl"
            if not rdir.is_dir() or not tlog.is_file():
                progress_rows.append(
                    {
                        "candidate": cand,
                        "seed": seed,
                        "run_dir": rdir.name,
                        "status": "not_started",
                        "last_step": 0,
                        "pct_complete": 0.0,
                        "params": "",
                        "s_update_median": "",
                        "infer_ms_median": "",
                        "wall_hours_logged": 0.0,
                        "val_reduced_snapshots": 0,
                        "val_full_ema_done": False,
                    }
                )
                continue

            steps, losses, cfms = _read_train_log(tlog)
            last_step = int(steps[-1]) if steps.size else 0
            smooth_loss = _rolling_mean(losses, window=window)
            smooth_cfm = _rolling_mean(cfms, window=window)

            if steps.size:
                stride = max(1, int(math.ceil(steps.size / float(max_points_per_run))))
                idx = np.unique(np.append(np.arange(0, steps.size, stride), steps.size - 1))
                series_by_cand.setdefault(cand, []).append((seed, steps[idx], smooth_loss[idx]))
                for i in idx:
                    curve_rows.append(
                        {
                            "candidate": cand,
                            "seed": seed,
                            "step": int(steps[i]),
                            "loss_smooth": round(float(smooth_loss[i]), 6),
                            "cfm_smooth": round(float(smooth_cfm[i]), 6),
                        }
                    )

            params: Any = ""
            su_med: Any = ""
            infer_ms: Any = ""
            wall_s = 0.0
            status = "in_progress"
            if sfile.is_file():
                slines = [json.loads(ln) for ln in sfile.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if slines:
                    last_s = slines[-1]
                    params = last_s.get("params", "")
                    su_med = round(float(last_s["s_update_median"]), 4) if "s_update_median" in last_s else ""
                    infer_ms = round(float(last_s["infer_ms_median"]), 2) if "infer_ms_median" in last_s else ""
                    wall_s = sum(float(x.get("wall_seconds_invocation", 0.0)) for x in slines)
                    if last_s.get("reason") == "done":
                        # A finished screening run shares the folder name of the later full run.
                        done_full = int(last_s.get("step", 0)) >= FULL_UPDATES
                        status = "done" if done_full else "screening_only"
            elif last_step >= FULL_UPDATES:
                status = "done"

            val_red = _val_snapshot_medians(rdir / "eval" / "VAL_reduced_raw" / "rows.csv", Q25_METRIC)
            val_ema = _val_snapshot_medians(rdir / "eval" / "VAL_full_ema0.9999" / "rows.csv", Q_METRIC)
            for snap, val in val_red.items():
                val25_by_cand.setdefault(cand, {}).setdefault(snap, []).append(val)
            for snap, val in val_ema.items():
                val200_by_cand.setdefault(cand, {}).setdefault(snap, []).append(val)

            progress_rows.append(
                {
                    "candidate": cand,
                    "seed": seed,
                    "run_dir": rdir.name,
                    "status": status,
                    "last_step": last_step,
                    "pct_complete": round(100.0 * last_step / float(FULL_UPDATES), 2),
                    "params": params,
                    "s_update_median": su_med,
                    "infer_ms_median": infer_ms,
                    "wall_hours_logged": round(wall_s / 3600.0, 2),
                    "val_reduced_snapshots": len(val_red),
                    "val_full_ema_done": bool(FULL_UPDATES in val_ema),
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    prog_csv = out_dir / "full_progress_summary.csv"
    _write_csv(prog_csv, progress_rows)
    curves_csv = out_dir / "full_learning_curves.csv"
    _write_csv(
        curves_csv,
        curve_rows,
        fieldnames=["candidate", "seed", "step", "loss_smooth", "cfm_smooth"],
    )

    fig_path = out_dir / "fig_w8_full_learning_curves.png"
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=150, facecolor="white")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.14, wspace=0.26)

    # Panel A: Smoothed training loss vs updates
    _apply_axis_style(ax_l)
    ax_l.axvline(SCREEN_UPDATES, color=COLOR_MUTED, linestyle="--", linewidth=1.0, label="Screening (13,320)")
    ax_l.axvline(FULL_UPDATES, color=COLOR_RED, linestyle=":", linewidth=1.1, label="Full budget (119,880)")

    post_warmup_losses: list[float] = []
    for cand in candidates:
        runs = series_by_cand.get(cand, [])
        if not runs:
            continue
        color = CANDIDATE_COLORS.get(cand, COLOR_BLUE)
        for _, st, ls in runs:
            mask = st >= 1000
            sel_ls = ls[mask] if np.any(mask) else ls
            post_warmup_losses.extend(sel_ls.tolist())
        if len(runs) == 1:
            seed, st, ls = runs[0]
            ax_l.plot(st, ls, color=color, linewidth=2.0, label=f"{cand} (s{seed}, step {int(st[-1]):,})")
        else:
            max_common = min(int(st[-1]) for _, st, _ in runs)
            grid = np.linspace(max(int(st[0]) for _, st, _ in runs), max_common, 200)
            interp = np.vstack([np.interp(grid, st, ls) for _, st, ls in runs])
            ax_l.fill_between(grid, interp.min(axis=0), interp.max(axis=0), color=color, alpha=0.16)
            ax_l.plot(grid, interp.mean(axis=0), color=color, linewidth=2.1, label=f"{cand} (n={len(runs)} seeds)")
            for _, st, ls in runs:
                if int(st[-1]) > max_common:
                    mask = st >= max_common
                    ax_l.plot(st[mask], ls[mask], color=color, linewidth=1.2, linestyle="-.", alpha=0.8)

    if post_warmup_losses:
        lo_y = float(np.min(post_warmup_losses))
        hi_y = float(np.quantile(post_warmup_losses, 0.99))
        span_y = max(0.05, hi_y - lo_y)
        ax_l.set_ylim(max(0.0, lo_y - 0.12 * span_y), hi_y + 0.25 * span_y)

    ax_l.set_xlabel("Training Updates", color=COLOR_TEXT, fontsize=9.5)
    ax_l.set_ylabel(f"Smoothed Training Loss (window = {window})", color=COLOR_TEXT, fontsize=9.5)
    ax_l.set_title("A. Multi-Seed Training Loss Curves (post-warmup y-zoom)", color=COLOR_TEXT, fontsize=10.5, fontweight="bold", pad=8)
    ax_l.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=COLOR_SPINE, fontsize=8)

    # Panel B: VAL snapshot quality (Q@25 raw curve + Q@200 ema markers)
    _apply_axis_style(ax_r)
    ax_r.axvline(SCREEN_UPDATES, color=COLOR_MUTED, linestyle="--", linewidth=1.0)
    plotted_val = False
    for cand in candidates:
        color = CANDIDATE_COLORS.get(cand, COLOR_BLUE)
        smap25 = val25_by_cand.get(cand, {})
        if smap25:
            snaps = sorted(smap25)
            means = [float(np.mean(smap25[s])) for s in snaps]
            ax_r.plot(snaps, means, marker="o", markersize=4.5, linewidth=1.9, color=color, label=f"{cand} VAL Q@25 (raw)")
            if any(len(smap25[s]) > 1 for s in snaps):
                los = [min(smap25[s]) for s in snaps]
                his = [max(smap25[s]) for s in snaps]
                ax_r.fill_between(snaps, los, his, color=color, alpha=0.14)
            plotted_val = True
        smap200 = val200_by_cand.get(cand, {})
        if smap200:
            snaps2 = sorted(smap200)
            means2 = [float(np.mean(smap200[s])) for s in snaps2]
            ax_r.scatter(snaps2, means2, marker="*", s=110, color=color, edgecolor=COLOR_TEXT, linewidth=0.6,
                         label=f"{cand} VAL Q@200 (ema)", zorder=5)
            plotted_val = True

    if not plotted_val:
        # Show horizontal progress bars if no VAL snapshot CSVs are present yet
        labels_p = [f"{r['candidate']}-s{r['seed']}" for r in progress_rows]
        pcts = [float(r["pct_complete"]) for r in progress_rows]
        y_p = np.arange(len(labels_p))[::-1]
        colors_p = [CANDIDATE_COLORS.get(r["candidate"], COLOR_BLUE) for r in progress_rows]
        ax_r.barh(y_p, pcts, color=colors_p, alpha=0.85)
        ax_r.set_xlim(0, 110)
        ax_r.set_yticks(y_p)
        ax_r.set_yticklabels(labels_p, color=COLOR_TEXT, fontsize=8.5)
        ax_r.set_xlabel("Completion [% of 119,880 updates]", color=COLOR_TEXT, fontsize=9.5)
        ax_r.set_title("B. Full-Budget Progress by Job", color=COLOR_TEXT, fontsize=10.5, fontweight="bold", pad=8)
    else:
        ax_r.set_xlabel("Snapshot Update", color=COLOR_TEXT, fontsize=9.5)
        ax_r.set_ylabel("VAL Median E_arclen (24 units)", color=COLOR_TEXT, fontsize=9.5)
        ax_r.set_title("B. VAL Snapshot Learning Curves (Exploratory)", color=COLOR_TEXT, fontsize=10.5, fontweight="bold", pad=8)
        ax_r.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=COLOR_SPINE, fontsize=8)

    n_done = sum(1 for r in progress_rows if r["status"] == "done")
    tag = "COMPLETE" if n_done == len(progress_rows) else f"INTERIM ({n_done}/{len(progress_rows)} jobs done)"
    fig.suptitle(
        f"W8 Full-Budget Training & VAL Learning Curves — {tag}",
        color=COLOR_TEXT,
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(fig_path, dpi=150, facecolor="white")
    plt.close(fig)
    return {"progress_csv": prog_csv, "curves_csv": curves_csv, "figure": fig_path}


def run_confirm_cmd(args: argparse.Namespace) -> None:
    confirm_dir = Path(args.confirm_dir)
    out_dir = Path(args.out) if args.out else confirm_dir
    units_path = confirm_dir / "units.csv"
    contrasts_path = confirm_dir / "contrasts.csv"
    inputs_path = confirm_dir / "inputs.json"

    shapes, units = load_units_table(units_path)
    contrasts_rows = _read_csv(contrasts_path)
    if not inputs_path.is_file():
        raise FileNotFoundError(f"Missing {inputs_path}; rerun w8_confirm before plotting.")
    inputs_meta = json.loads(inputs_path.read_text(encoding="utf-8"))

    frozen_path: Path | None = Path(args.frozen) if args.frozen else None
    if frozen_path is None and inputs_meta.get("frozen"):
        frozen_path = Path(inputs_meta["frozen"])

    frozen_units = None
    frozen_extras = None
    if frozen_path is not None:
        if not frozen_path.is_file():
            raise FileNotFoundError(f"Frozen benchmark file not found: {frozen_path}")
        _, frozen_units, frozen_extras = load_frozen_table(frozen_path, expected_shapes=shapes)

    run_dirs = [Path(p) for p in inputs_meta.get("runs", [])]
    if args.runs_root:
        rroot = Path(args.runs_root)
        run_dirs = [rroot / p.name if not p.is_dir() else p for p in run_dirs]
    run_meta = collect_run_metadata(run_dirs)

    sens_rows = compute_log_ratio_sensitivity(
        contrasts_rows,
        units,
        frozen_units=frozen_units,
        n_boot=args.n_boot,
    )
    summary_rows = build_confirm_summary(
        units,
        contrasts_rows,
        sens_rows,
        frozen_units=frozen_units,
        frozen_extras=frozen_extras,
        run_meta=run_meta,
    )

    sens_csv = out_dir / "log_ratio_sensitivity.csv"
    sum_csv = out_dir / "confirm_summary.csv"
    fig_png = out_dir / "fig_w8_confirm.png"
    _write_csv(sens_csv, sens_rows)
    _write_csv(sum_csv, summary_rows)
    plot_w8_confirm(fig_png, units, contrasts_rows, sens_rows, summary_rows, frozen_units=frozen_units)

    n_disagree = sum(1 for r in sens_rows if r["baseline"] == "BB0" and r["metric"] == Q_METRIC and r["disagrees_at_005"])
    print(f"Wrote {sens_csv}, {sum_csv}, {fig_png} (primary C4 disagreements at 0.05: {n_disagree})")


def run_curves_cmd(args: argparse.Namespace) -> None:
    res = build_learning_curves(
        selection_path=Path(args.selection),
        runs_root=Path(args.runs_root),
        out_dir=Path(args.out),
        window=args.window,
    )
    print(f"Wrote {res['progress_csv']}, {res['curves_csv']}, {res['figure']}")


def run_frozen_summary_cmd(args: argparse.Namespace) -> None:
    shapes, units, extras = load_frozen_table(Path(args.frozen))
    out_dir = Path(args.out)
    sum_rows = []
    for cand in FROZEN_NAMES:
        ex = extras[cand]
        q_vals = units[cand][Q_METRIC]
        qp_vals = units[cand][QP_METRIC]
        sum_rows.append(
            {
                "candidate": cand,
                "n_shapes": len(shapes),
                "q_median": float(np.median(q_vals)),
                "q_iqr_lo": float(np.quantile(q_vals, 0.25)),
                "q_iqr_hi": float(np.quantile(q_vals, 0.75)),
                "qp_median": float(np.median(qp_vals)),
                "q25_median": float(np.median(units[cand][Q25_METRIC])),
                "qp25_median": float(np.median(units[cand][QP25_METRIC])),
                "raw_e_arc_median": ex["raw_e_arc_median"],
                "raw_e_par_median": ex["raw_e_par_median"],
                "sample_ms_median": ex["sample_ms_median"],
                "sample_ms_p90": ex["sample_ms_p90"],
                "start_err_untouched_median": ex["start_err_untouched_median"],
                "sampler_max_diff_max": ex["sampler_max_diff_max"],
            }
        )

    contrast_rows = []
    for other in ("old500", "selfsup"):
        for metric in METRICS:
            x = units[other][metric]
            y = units["dit630"][metric]
            ci = stats.cluster_bootstrap_ci(x / y, n_boot=args.n_boot, seed=0)
            w_diff = stats.wilcoxon_units(x - y)
            w_log = stats.wilcoxon_units(np.log(x / y))
            contrast_rows.append(
                {
                    "candidate": other,
                    "baseline": "dit630",
                    "metric": metric,
                    "n": len(shapes),
                    "ratio_median": ci["estimate"],
                    "ratio_lo": ci["lo"],
                    "ratio_hi": ci["hi"],
                    "wins_candidate": int((x < y).sum()),
                    "p_diff": w_diff["p"],
                    "p_log": w_log["p"],
                    "disagrees_at_005": (w_diff["p"] < 0.05) != (w_log["p"] < 0.05),
                }
            )

    s_csv = out_dir / "frozen_conf25_summary.csv"
    c_csv = out_dir / "frozen_conf25_contrasts.csv"
    _write_csv(s_csv, sum_rows)
    _write_csv(c_csv, contrast_rows)
    print(f"Wrote {s_csv}, {c_csv} ({len(shapes)} CONF25 shapes)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_conf = sub.add_parser("confirm", help="Compute C4 log-ratio sensitivity and CONF25 confirmation figure")
    p_conf.add_argument("--confirm_dir", type=Path, required=True, help="Directory with w8_confirm outputs")
    p_conf.add_argument("--out", type=Path, default=None, help="Output directory (default: confirm_dir)")
    p_conf.add_argument("--frozen", type=Path, default=None, help="Optional frozen CONF25 rows.csv")
    p_conf.add_argument("--runs_root", type=Path, default=None, help="Optional runs/w8 root for inference ms")
    p_conf.add_argument("--n_boot", type=int, default=10_000, help="Bootstrap replicates for geometric-mean CI")
    p_conf.set_defaults(func=run_confirm_cmd)

    p_curv = sub.add_parser("curves", help="Extract multi-seed training/VAL curves and render figure")
    p_curv.add_argument("--selection", type=Path, default=DEFAULT_SELECTION, help="Frozen selection JSON")
    p_curv.add_argument("--runs_root", type=Path, default=DEFAULT_RUNS_ROOT, help="W8 runs root directory")
    p_curv.add_argument("--out", type=Path, required=True, help="Output directory")
    p_curv.add_argument("--window", type=int, default=500, help="Rolling loss smoothing window (updates)")
    p_curv.set_defaults(func=run_curves_cmd)

    p_frz = sub.add_parser("frozen_summary", help="Summarize frozen CONF25 benchmark panel")
    p_frz.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN, help="Frozen CONF25 rows.csv")
    p_frz.add_argument("--out", type=Path, required=True, help="Output directory")
    p_frz.add_argument("--n_boot", type=int, default=10_000, help="Bootstrap replicates")
    p_frz.set_defaults(func=run_frozen_summary_cmd)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
