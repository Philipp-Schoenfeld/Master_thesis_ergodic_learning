"""WP1 reproducible paired-statistics & thesis figure builder over transfer/15_12_26 DBs
and existing 3D SE(3) evaluation results (3D_ergodic_learning/results/).

Design guarantees (per peer review):
  - Read-only WAL-safe SQLite access: opens DBs via SQLite URI `mode=ro` (keeping
    `-wal`/`-shm` sidecars intact), falling back to copying `.db` + sidecars together
    into a temporary scratch directory if WAL read-only requires `-shm` creation.
    Never opens with `immutable=1`, never modifies or checkpoints `transfer/`.
  - Logs exact row counts per DB.
  - Reports median, IQR, bootstrap 95% CIs, paired per-(shape, variant, seed) median
    differences with 95% CIs, and Wilcoxon signed-rank p-values with Holm-Bonferroni
    multiplicity correction within each benchmark family (plus `n_pairs` and counts of
    any dropped unmatched keys).
  - Deduplicates `complete_ak.db` (subset of `exploration_comparison_stress_active.db`),
    marks GT-mode `belief_rmse` as `N/A`, reports `n_iters` and `path_len` per row,
    explicitly flags `tsp_fill` L40=L60 identical rows, and reports `E_truth`,
    `belief_rmse`, and `swept06` jointly for active-sensing DBs (documenting `gpgoal`
    peak-camping).
  - Generates unified AGENTS.md-style publication figures (Figs. 2, 3, 4, 7).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sqlite3
import statistics
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

_THIS_DIR = Path(__file__).resolve().parent
_EVAL_DIR = _THIS_DIR.parent
_ARCH_DIR = _EVAL_DIR.parent
_REPO_ROOT = _ARCH_DIR.parent

TRANSFER_ROOT = _REPO_ROOT / "transfer" / "15_12_26" / "unpacked" / "2026-12-15_intermediate_dbs" / "evaluation_full_matrix"
RES_3D_ROOT = _REPO_ROOT / "3D_ergodic_learning" / "results"
OUT_DEFAULT = _THIS_DIR / "results" / "wp1_thesis_stats"

STYLE_COLORS: dict[str, str] = {
    "unet630": "#1565C0",
    "old500": "#00838F",
    "dit630": "#6A1B9A",
    "selfsup": "#00C853",
    "selfsup_adam": "#00C853",
    "selfsup_b10": "#2E7D32",
    "unet630_adam": "#1565C0",
    "dit630_adam": "#6A1B9A",
    "lintsvec": "#E65100",
    "lintsvec_full": "#BF360C",
    "linadam": "#F9A825",
    "linadam_full": "#F57F17",
    "smc": "#546E7A",
    "tsp_fill": "#8D6E63",
    "gpgoal": "#AD1457",
    "linray": "#9E9E9E",
    "lawn": "#BDBDBD",
    "rw": "#757575",
}


@contextmanager
def open_sqlite_ro_wal_safe(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Open a SQLite DB read-only while preserving uncheckpointed WAL rows without
    modifying the original file or sidecars."""
    db_path = Path(db_path).resolve()
    wal = db_path.with_name(db_path.name + "-wal")
    shm = db_path.with_name(db_path.name + "-shm")
    if not wal.exists() and not shm.exists():
        uri = db_path.as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            yield conn
        finally:
            conn.close()
        return

    # WAL/SHM sidecars present: probe URI mode=ro first (outside yield so caller
    # OperationalErrors are never swallowed or double-yielded).
    conn: sqlite3.Connection | None = None
    probe: sqlite3.Connection | None = None
    try:
        uri = db_path.as_uri() + "?mode=ro"
        probe = sqlite3.connect(uri, uri=True)
        probe.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
        conn = probe
    except sqlite3.OperationalError:
        if probe is not None:
            probe.close()  # release the file handle before copying the DB (Windows)
        conn = None

    if conn is not None:
        try:
            yield conn
        finally:
            conn.close()
        return

    tmp_dir = Path(tempfile.mkdtemp(prefix="wp1_wal_ro_"))
    try:
        dst_db = tmp_dir / db_path.name
        shutil.copy2(db_path, dst_db)
        if wal.exists():
            shutil.copy2(wal, tmp_dir / wal.name)
        if shm.exists():
            shutil.copy2(shm, tmp_dir / shm.name)
        conn = sqlite3.connect(str(dst_db))
        try:
            yield conn
        finally:
            conn.close()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda kv: (math.isnan(kv[1]), kv[1]))
    adj = [float("nan")] * m
    running_max = 0.0
    valid_m = sum(1 for v in pvals if not math.isnan(v))
    rank = 0
    for orig_idx, p in indexed:
        if math.isnan(p):
            adj[orig_idx] = float("nan")
            continue
        val = min(1.0, p * (valid_m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
        rank += 1
    return adj


def bootstrap_ci(vals: np.ndarray, stat: str = "median", n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size < 2:
        v = float(arr[0]) if arr.size == 1 else float("nan")
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    s = np.median(arr[idx], axis=1) if stat == "median" else np.mean(arr[idx], axis=1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def paired_wilcoxon_summary(
    map_a: dict[tuple, float],
    map_b: dict[tuple, float],
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired comparison of A - B over common (shape, variant, seed) keys."""
    keys_a, keys_b = set(map_a), set(map_b)
    common = sorted(keys_a & keys_b)
    dropped_a = len(keys_a - keys_b)
    dropped_b = len(keys_b - keys_a)
    if not common:
        return {
            "n_pairs": 0, "dropped_a": dropped_a, "dropped_b": dropped_b,
            "med_diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
            "p_raw": float("nan"),
        }
    diffs = np.array([map_a[k] - map_b[k] for k in common], dtype=np.float64)
    ci_lo, ci_hi = bootstrap_ci(diffs, stat="median", seed=seed)
    nonzero = diffs[np.abs(diffs) > 1e-12]
    if nonzero.size < 2:
        p_raw = 1.0
    else:
        p_raw = float(wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox").pvalue)
    return {
        "n_pairs": len(common),
        "dropped_a": dropped_a,
        "dropped_b": dropped_b,
        "med_diff": float(np.median(diffs)),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_raw": p_raw,
    }


def load_runs_db_final(db_path: Path) -> tuple[list[dict[str, Any]], dict[str, str], int]:
    """Load final-round rows from an exploration_comparison DB via read-only WAL-safe access."""
    with open_sqlite_ro_wal_safe(db_path) as conn:
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        total_runs = int(conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
        cols_r = {c[1] for c in conn.execute("PRAGMA table_info(runs)")}
        n_iters_expr = "r.n_iters" if "n_iters" in cols_r else "NULL"
        seed_expr = "r.seed" if "seed" in cols_r else "0"
        q = f"""
        WITH last_r AS (SELECT run_id, MAX(round) AS mr FROM rounds GROUP BY run_id)
        SELECT r.kernel, r.shape, r.variant, {seed_expr}, r.method, {n_iters_expr},
               rd.E_truth, rd.belief_rmse, rd.swept06, rd.path_len, r.seconds
        FROM runs r
        JOIN last_r lr ON r.id = lr.run_id
        JOIN rounds rd ON rd.run_id = r.id AND rd.round = lr.mr
        """
        rows = []
        for k, sh, var, sd, m, nit, et, br, sw, pl, sec in conn.execute(q).fetchall():
            rows.append({
                "kernel": str(k),
                "shape": str(sh),
                "variant": int(var),
                "seed": int(sd) if sd is not None else 0,
                "method": str(m),
                "n_iters": int(nit) if nit is not None else int(meta.get("n_iters", -1)),
                "E_truth": float(et),
                "belief_rmse": float(br) if br is not None else float("nan"),
                "swept06": float(sw) if sw is not None else float("nan"),
                "path_len": float(pl),
                "seconds": float(sec) if sec is not None else float("nan"),
            })
        return rows, meta, total_runs


def load_plans_db(db_path: Path) -> tuple[list[dict[str, Any]], dict[str, str], int]:
    """Load rows from a stress_test plans.db via read-only WAL-safe access."""
    with open_sqlite_ro_wal_safe(db_path) as conn:
        tables = {t[0] for t in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall()) if "meta" in tables else {}
        total_rows = int(conn.execute("SELECT COUNT(*) FROM plans").fetchone()[0])
        q = "SELECT shape, variant, seed, method, n_iters, walk_len, E_truth, path_len, seconds FROM plans"
        rows = []
        for sh, var, sd, m, nit, wl, et, pl, sec in conn.execute(q).fetchall():
            rows.append({
                "kernel": "gt",
                "shape": str(sh),
                "variant": int(var),
                "seed": int(sd),
                "method": str(m),
                "n_iters": int(nit),
                "walk_len": float(wl),
                "E_truth": float(et),
                "belief_rmse": float("nan"),
                "swept06": float("nan"),
                "path_len": float(pl),
                "seconds": float(sec),
            })
        return rows, meta, total_rows


def summarize_table(
    rows: list[dict[str, Any]],
    *,
    is_gt_mode: bool = False,
    kernel_filter: str | None = None,
) -> list[dict[str, Any]]:
    by_m: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if kernel_filter is not None and r["kernel"] != kernel_filter:
            continue
        by_m[r["method"]].append(r)

    out = []
    for m, rs in by_m.items():
        et = np.array([r["E_truth"] for r in rs], dtype=np.float64)
        pl = np.array([r["path_len"] for r in rs], dtype=np.float64)
        sec = np.array([r["seconds"] for r in rs], dtype=np.float64)
        br = np.array([r["belief_rmse"] for r in rs], dtype=np.float64)
        sw = np.array([r["swept06"] for r in rs], dtype=np.float64)
        nit_vals = sorted({r["n_iters"] for r in rs})
        ci_lo, ci_hi = bootstrap_ci(et, stat="median")
        out.append({
            "method": m,
            "n": len(rs),
            "n_iters": "/".join(str(x) for x in nit_vals),
            "E_med": float(np.median(et)),
            "E_iqr": float(np.percentile(et, 75) - np.percentile(et, 25)),
            "E_ci_lo": ci_lo,
            "E_ci_hi": ci_hi,
            "E_mean": float(np.mean(et)),
            "belief_rmse_med": float("nan") if is_gt_mode else float(np.nanmedian(br)),
            "swept06_med": float("nan") if np.all(np.isnan(sw)) else float(np.nanmedian(sw)),
            "path_len_med": float(np.median(pl)),
            "sec_med": float(np.nanmedian(sec)),
        })
    out.sort(key=lambda x: x["E_med"])
    return out


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(True, alpha=0.2, lw=0.5, color="gray")
    for sp in ax.spines.values():
        sp.set_color("#ccc")
    ax.tick_params(colors="#555", labelsize=8)


def _place_scatter_labels(
    ax: plt.Axes,
    items: list[tuple[float, float, str]],
    *,
    fontsize: float = 7.0,
    pad_right: float = 0.28,
    pad_left: float = 0.08,
    pad_y: float = 0.14,
) -> None:
    """Place scatter labels deterministically without overlapping boxes or clipped spines."""
    items = [(x, y, t) for (x, y, t) in items if math.isfinite(x) and math.isfinite(y)]
    if not items:
        return
    xs = [p[0] for p in items]
    ys = [p[1] for p in items]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_span = max(x_max - x_min, 1e-6)
    y_span = max(y_max - y_min, 1e-6)
    ax.set_xlim(x_min - pad_left * x_span, x_max + pad_right * x_span)
    ax.set_ylim(y_min - pad_y * y_span, y_max + pad_y * y_span)

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    ax_w = xlim[1] - xlim[0]
    ax_h = ylim[1] - ylim[0]

    # Normalized placement grid to greedily avoid overlaps in axes coordinates
    placed: list[tuple[float, float, float, float]] = []  # (x0, y0, x1, y1) in [0,1]
    # Sort dense lower-left clusters first by y ascending so labels fan cleanly upward/rightward
    for x_val, y_val, text in sorted(items, key=lambda t: (t[1], t[0])):
        nx = (x_val - xlim[0]) / ax_w
        ny = (y_val - ylim[0]) / ax_h
        n_lines = text.count("\n") + 1
        max_len = max(len(line) for line in text.split("\n"))
        box_w = min(0.32, 0.0155 * max_len + 0.025)
        box_h = 0.052 * n_lines + 0.015

        # Candidate offsets (dx, dy) in normalized axes coords, preferring near-right then fanned callouts
        candidates = [
            (0.025, 0.010),
            (0.025, -box_h - 0.010),
            (0.025, 0.055),
            (0.025, -box_h - 0.055),
            (0.085, 0.025),
            (0.085, -box_h - 0.025),
            (0.085, 0.095),
            (0.085, -box_h - 0.095),
            (0.150, 0.050),
            (0.150, -box_h - 0.050),
            (0.150, 0.130),
            (0.150, -box_h - 0.130),
            (-box_w - 0.025, 0.015),
            (-box_w - 0.025, -box_h - 0.015),
            (-box_w - 0.025, 0.080),
            (-box_w - 0.025, -box_h - 0.080),
            (0.210, 0.080),
            (0.210, -box_h - 0.080),
            (0.210, 0.165),
            (0.210, -box_h - 0.165),
        ]
        chosen = None
        best_score = float("inf")
        for dx, dy in candidates:
            x0 = nx + dx
            y0 = ny + dy
            x1 = x0 + box_w
            y1 = y0 + box_h
            # Penalty for going outside axes frame
            oob = 0.0
            if x0 < 0.01:
                oob += (0.01 - x0) * 10.0
            if x1 > 0.99:
                oob += (x1 - 0.99) * 10.0
            if y0 < 0.01:
                oob += (0.01 - y0) * 10.0
            if y1 > 0.99:
                oob += (y1 - 0.99) * 10.0
            # Overlap penalty against already placed boxes
            ov = 0.0
            for px0, py0, px1, py1 in placed:
                ix = max(0.0, min(x1, px1) - max(x0, px0))
                iy = max(0.0, min(y1, py1) - max(y0, py0))
                ov += ix * iy * 500.0
            dist = math.hypot(dx, dy)
            score = oob + ov + 0.25 * dist
            if score < best_score:
                best_score = score
                chosen = (x0, y0, x1, y1, dist)
            if oob == 0.0 and ov == 0.0:
                break
        assert chosen is not None
        x0, y0, x1, y1, dist = chosen
        placed.append((x0, y0, x1, y1))
        tx = xlim[0] + x0 * ax_w
        ty = ylim[0] + (y0 + 0.5 * box_h) * ax_h
        arrow = dict(arrowstyle="-", color="#999999", lw=0.65, shrinkA=1, shrinkB=4) if dist > 0.055 else None
        ax.annotate(
            text,
            xy=(x_val, y_val),
            xytext=(tx, ty),
            textcoords="data",
            fontsize=fontsize,
            color="#1A1A2E",
            va="center",
            ha="left",
            arrowprops=arrow,
            zorder=4,
        )


def _plot_fig2_known_stress(
    showcase_sum: list[dict[str, Any]],
    stress_sum: list[dict[str, Any]],
    solver_sum: list[dict[str, Any]],
    save_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), facecolor="white")
    panels = [
        ("Showcase 25 Shapes (L=4.0, GT Mode)", showcase_sum, ["unet630", "dit630", "lintsvec_full", "linadam_full", "smc", "lintsvec"]),
        ("Hard Stress 126 Shapes (L=4.0, GT Mode)", stress_sum, ["unet630", "smc", "linadam_full", "dit630", "lintsvec_full", "lintsvec"]),
        ("126 Stress Solver Coupling (L=4.0)", solver_sum, ["unet630_adam", "dit630_adam", "selfsup_adam", "unet630_b10", "selfsup_b10", "lintsvec_b10", "lintsvec_b100"]),
    ]
    for ax, (title, summary, order) in zip(axes, panels):
        _style_ax(ax)
        smap = {r["method"]: r for r in summary}
        present = [m for m in order if m in smap]
        y = np.arange(len(present))
        meds = [smap[m]["E_med"] for m in present]
        err_lo = [max(0.0, smap[m]["E_med"] - smap[m]["E_ci_lo"]) for m in present]
        err_hi = [max(0.0, smap[m]["E_ci_hi"] - smap[m]["E_med"]) for m in present]
        colors = [STYLE_COLORS.get(m, "#607D8B") for m in present]
        ax.barh(y, meds, xerr=[err_lo, err_hi], color=colors, alpha=0.88, capsize=3, height=0.62, edgecolor="#333", lw=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{m} (L={smap[m]['path_len_med']:.1f}, it={smap[m]['n_iters']})" for m in present], fontsize=7.5, color="#1A1A2E")
        ax.invert_yaxis()
        ax.set_xlabel("Median E_truth (95% bootstrap CI, lower is better)", fontsize=8, color="#1A1A2E")
        ax.set_title(title, fontsize=9.5, fontweight="bold", color="#1A1A2E")
    fig.suptitle("Fig. 2: Known-Target & 126-Shape Stress-Test Warm-Start Dominance (Median + 95% CI)", fontsize=11, fontweight="bold", color="#1A1A2E", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_fig3_active_sensing(
    s13_sum: list[dict[str, Any]],
    s14_sum: list[dict[str, Any]],
    s15_sum: list[dict[str, Any]],
    sa_ak_sum: list[dict[str, Any]],
    save_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), facecolor="white")
    # Panel 1: E_truth across L=4.0 (500 & 25 it) vs L=5.0 (500 it)
    ax = axes[0]
    _style_ax(ax)
    methods = ["unet630", "dit630", "lintsvec", "linadam", "smc", "tsp_fill"]
    x = np.arange(len(methods))
    w = 0.25
    for offset, label, sm, col in [
        (-w, "L=4.0 @500 (s13)", {r["method"]: r for r in s13_sum}, "#1565C0"),
        (0.0, "L=4.0 @25 (s15)", {r["method"]: r for r in s15_sum}, "#00C853"),
        (w, "L=5.0 @500 (s14)", {r["method"]: r for r in s14_sum}, "#E65100"),
    ]:
        vals = [sm[m]["E_med"] if m in sm else float("nan") for m in methods]
        ax.bar(x + offset, vals, width=w, label=label, color=col, alpha=0.85, edgecolor="#333", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=25, ha="right", fontsize=8, color="#1A1A2E")
    ax.set_ylabel("Median E_truth (lower is better)", fontsize=8, color="#1A1A2E")
    ax.set_title("Blind Active Sensing: Path-Length Sensitivity", fontsize=9.5, fontweight="bold", color="#1A1A2E")
    ax.legend(frameon=False, fontsize=7.5)

    # Panel 2: Co-primary trade-off E_truth vs belief_rmse on s13 (L=4.0)
    ax = axes[1]
    _style_ax(ax)
    p2_items = []
    for r in s13_sum:
        m = r["method"]
        ax.scatter(r["belief_rmse_med"], r["E_med"], s=75, color=STYLE_COLORS.get(m, "#607D8B"), edgecolors="#1A1A2E", lw=0.8, zorder=3)
        p2_items.append((r["belief_rmse_med"], r["E_med"], m))
    _place_scatter_labels(ax, p2_items, fontsize=7.5, pad_right=0.22, pad_left=0.08, pad_y=0.14)
    ax.set_xlabel("Median belief_rmse (lower is better)", fontsize=8, color="#1A1A2E")
    ax.set_ylabel("Median E_truth (lower is better)", fontsize=8, color="#1A1A2E")
    ax.set_title("Co-Primary Metrics at L=4.0 (s13, RBF)", fontsize=9.5, fontweight="bold", color="#1A1A2E")

    # Panel 3: 126-shape stress active (AK): gpgoal peak-camping vs balanced exploration
    ax = axes[2]
    _style_ax(ax)
    p3_items = []
    for r in sa_ak_sum:
        m = r["method"]
        if m in ("rw", "lawn", "linray"):
            continue
        ax.scatter(r["belief_rmse_med"], r["E_med"], s=75, color=STYLE_COLORS.get(m, "#607D8B"), edgecolors="#1A1A2E", lw=0.8, zorder=3)
        p3_items.append((r["belief_rmse_med"], r["E_med"], f"{m} (L={r['path_len_med']:.1f})"))
    _place_scatter_labels(ax, p3_items, fontsize=6.6, pad_right=0.34, pad_left=0.08, pad_y=0.16)
    ax.set_xlabel("Median belief_rmse (lower is better)", fontsize=8, color="#1A1A2E")
    ax.set_ylabel("Median E_truth (lower is better)", fontsize=8, color="#1A1A2E")
    ax.set_title("126-Shape Stress Active (AK): gpgoal Peak-Camping", fontsize=9.5, fontweight="bold", color="#1A1A2E")

    fig.suptitle("Fig. 3: Active Sensing Co-Primary Metrics & Path-Length Analysis (transfer/15_12_26)", fontsize=11, fontweight="bold", color="#1A1A2E", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_fig4_obstacles_3d(
    obs3d_ak: list[dict[str, Any]],
    obs3d_rbf: list[dict[str, Any]],
    n_runs: int,
    save_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), facecolor="white")
    for ax, title, sm in [
        (axes[0], "3D Flat + Obstacles (dice6 r=0.08, AK Kernel)", obs3d_ak),
        (axes[1], "3D Flat + Obstacles (dice6 r=0.08, RBF Kernel)", obs3d_rbf),
    ]:
        _style_ax(ax)
        pts = []
        for r in sm:
            m = r["method"]
            if m in ("rw", "lawn", "linray"):
                continue
            ax.scatter(r["belief_rmse_med"], r["E_med"], s=75, color=STYLE_COLORS.get(m, "#607D8B"), edgecolors="#1A1A2E", lw=0.8, zorder=3)
            pts.append((r["belief_rmse_med"], r["E_med"], f"{m} (L={r['path_len_med']:.1f})"))
        _place_scatter_labels(ax, pts, fontsize=7.0, pad_right=0.32, pad_left=0.08, pad_y=0.15)
        ax.set_xlabel("Median belief_rmse (lower is better)", fontsize=8, color="#1A1A2E")
        ax.set_ylabel("Median E_truth (lower is better)", fontsize=8, color="#1A1A2E")
        ax.set_title(title, fontsize=9.5, fontweight="bold", color="#1A1A2E")
    fig.suptitle(f"Fig. 4: 3D Obstacle Benchmark Co-Primary Trade-Off ({n_runs:,} Runs)", fontsize=11, fontweight="bold", color="#1A1A2E", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_fig7_3d_curved(lm3d_json: Path, as3d_dir: Path, save_path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {}
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), facecolor="white")

    # Left: lm3d_compare Sinkhorn footprint error by split
    ax = axes[0]
    _style_ax(ax)
    if lm3d_json.exists():
        data = json.loads(lm3d_json.read_text(encoding="utf-8"))
        info["lm3d"] = data
        splits = ["val_form", "val_flaeche", "val_beides"]
        models = ["DB teacher", "DiT-B (lambda 630)", "U-Net D512 (lambda 630)"]
        colors = ["#1565C0", "#6A1B9A", "#00C853"]
        x = np.arange(len(splits))
        w = 0.25
        summary_dict = data.get("summary", data) if isinstance(data, dict) else {}
        for idx, (m, col) in enumerate(zip(models, colors)):
            vals, sems = [], []
            for sp in splits:
                entry = summary_dict.get(sp, {}).get(m, {}).get("sinkhorn", {})
                vals.append(float(entry.get("mean", float("nan"))) if isinstance(entry, dict) else float("nan"))
                sems.append(float(entry.get("sem", 0.0)) if isinstance(entry, dict) else 0.0)
            ax.bar(x + (idx - 1) * w, vals, yerr=sems, width=w, label=m, color=col, alpha=0.88, capsize=3, edgecolor="#333", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(splits, fontsize=8.5, color="#1A1A2E")
        ax.set_ylabel("Sinkhorn Footprint Error (mean ± SEM, lower is better)", fontsize=8, color="#1A1A2E")
        ax.set_title("3D Curved Surfaces Holdout (SE(3), lm3d_compare)", fontsize=9.5, fontweight="bold", color="#1A1A2E")
        ax.legend(frameon=False, fontsize=7.5)

    # Right: active_sensing_3d final Sinkhorn error (n=27 missions, none_known & ten_samples)
    ax = axes[1]
    _style_ax(ax)
    as_files = [
        ("DiT-B 750ep", "DiT-B_750_ep_old_DB", "#6A1B9A"),
        ("U-Net D512 750ep", "U-Net_D512_750_ep_old_DB", "#1565C0"),
        ("DiT-S old DB", "DiT-S_old_DB", "#00C853"),
        ("Linear Rays", "linear", "#E65100"),
    ]
    conds = ["none_known", "ten_samples"]
    x = np.arange(len(conds))
    w = 0.19
    for idx, (lbl, stem, col) in enumerate(as_files):
        means, sems = [], []
        for cond in conds:
            p = as3d_dir / f"{stem}__{cond}.json"
            if p.exists():
                jd = json.loads(p.read_text(encoding="utf-8"))
                missions = jd if isinstance(jd, list) else jd.get("missions", [])
                finals = []
                for ms in missions:
                    rows = ms.get("rows", ms.get("rounds", []))
                    if rows:
                        finals.append(float(rows[-1].get("e_truth", rows[-1].get("E", float("nan")))))
                arr = np.array([v for v in finals if not math.isnan(v)], dtype=np.float64)
                means.append(float(arr.mean()) if arr.size else float("nan"))
                sems.append(float(arr.std(ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0)
            else:
                means.append(float("nan"))
                sems.append(0.0)
        ax.bar(x + (idx - 1.5) * w, means, yerr=sems, width=w, label=lbl, color=col, alpha=0.88, capsize=3, edgecolor="#333", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["No Prior Samples (n=27)", "10 Known Samples (n=27)"], fontsize=8.5, color="#1A1A2E")
    ax.set_ylabel("Final Sinkhorn Footprint Error (mean ± SEM)", fontsize=8, color="#1A1A2E")
    ax.set_title("3D Curved-Surface Active Sensing (SE(3))", fontsize=9.5, fontweight="bold", color="#1A1A2E")
    ax.legend(frameon=False, fontsize=7.5)

    fig.suptitle("Fig. 7: 3D Curved-Surface SE(3) Coverage & Online Active Sensing", fontsize=11, fontweight="bold", color="#1A1A2E", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="Build WP1 paired stats and thesis figures.")
    ap.add_argument("--out_dir", default=str(OUT_DEFAULT))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    db_inventory: list[tuple[str, str, int, str]] = []
    # 1. Load core transfer DBs first so all integrity counts in the header are computed (never hardcoded)
    showcase_p = TRANSFER_ROOT / "plots/exploration_comparison_showcase25_L40_with_isvgd/exploration_comparison_showcase25_L40_with_isvgd.db"
    stress_p = TRANSFER_ROOT / "plots/exploration_comparison_stress_L40_with_isvgd/exploration_comparison_stress_L40_with_isvgd.db"
    st_solver_p = TRANSFER_ROOT / "results/stress_test_L40_solver/plans.db"
    st_gn_p = TRANSFER_ROOT / "results/stress_test_L40_solver_gn/plans.db"
    st_ss_p = TRANSFER_ROOT / "results/stress_test_L40_selfsup_v2_fix/plans.db"
    st_l40_p = TRANSFER_ROOT / "results/stress_test_L40/plans.db"
    st_l60_p = TRANSFER_ROOT / "results/stress_test_L60/plans.db"
    s13_p = TRANSFER_ROOT / "plots/exploration_comparison_screen_s13_as_L40/exploration_comparison_screen_s13_as_L40.db"
    s14_p = TRANSFER_ROOT / "plots/exploration_comparison_screen_s14_as_L50/exploration_comparison_screen_s14_as_L50.db"
    s15_p = TRANSFER_ROOT / "plots/exploration_comparison_screen_s15_as_L40_it25/exploration_comparison_screen_s15_as_L40_it25.db"
    sa_p = TRANSFER_ROOT / "plots/exploration_comparison_stress_active/exploration_comparison_stress_active.db"
    cak_p = TRANSFER_ROOT / "plots/exploration_comparison_stress_active/complete_ak.db"
    obs3d_p = TRANSFER_ROOT / "plots/exploration_comparison_3d_flat_obstacles_dice6_r0.08/exploration_comparison.db"

    showcase_rows, _, n_sh = load_runs_db_final(showcase_p)
    db_inventory.append(("showcase25_L40_with_isvgd.db", "GT mode, 25 shapes, L=4.0", n_sh, "loaded"))
    stress_rows, _, n_st = load_runs_db_final(stress_p)
    db_inventory.append(("stress_L40_with_isvgd.db", "GT mode, 126 shapes, L=4.0", n_st, "loaded"))
    st_solver_rows, _, n_sv = load_plans_db(st_solver_p)
    db_inventory.append(("stress_test_L40_solver/plans.db", "GT mode, 126 shapes, solver coupling", n_sv, "loaded"))
    st_gn_rows, _, n_gn = load_plans_db(st_gn_p)
    db_inventory.append(("stress_test_L40_solver_gn/plans.db", "GT mode, 126 shapes, b10/gn", n_gn, "loaded"))
    st_ss_rows, _, n_ss = load_plans_db(st_ss_p)
    db_inventory.append(("stress_test_L40_selfsup_v2_fix/plans.db", "GT mode, 126 shapes, selfsup fix", n_ss, "loaded"))
    st_l40_rows, _, n_l40 = load_plans_db(st_l40_p)
    db_inventory.append(("stress_test_L40/plans.db", "GT mode, 126 shapes, L=4.0", n_l40, "loaded"))
    st_l60_rows, _, n_l60 = load_plans_db(st_l60_p)
    db_inventory.append(("stress_test_L60/plans.db", "GT mode, 126 shapes, L=6.0 (tsp_fill flagged)", n_l60, "loaded"))
    s13_rows, _, n_s13 = load_runs_db_final(s13_p)
    db_inventory.append(("screen_s13_as_L40.db", "Active mode, 25 shapes, L=4.0 @500", n_s13, "loaded"))
    s14_rows, _, n_s14 = load_runs_db_final(s14_p)
    db_inventory.append(("screen_s14_as_L50.db", "Active mode, 25 shapes, L=5.0 @500", n_s14, "loaded"))
    s15_rows, _, n_s15 = load_runs_db_final(s15_p)
    db_inventory.append(("screen_s15_as_L40_it25.db", "Active mode, 25 shapes, L=4.0 @25", n_s15, "loaded"))
    sa_rows, _, n_sa = load_runs_db_final(sa_p)
    db_inventory.append(("exploration_comparison_stress_active.db", "Active mode, 126 shapes, L=6.1", n_sa, "loaded"))
    obs3d_rows, _, n_3d = load_runs_db_final(obs3d_p)
    db_inventory.append(("3d_flat_obstacles_dice6_r0.08/exploration_comparison.db", "3D Active mode + obstacles, 25 shapes", n_3d, "loaded"))

    # Programmatic subset verification for complete_ak.db vs stress_active.db
    cak_status = "not present"
    if cak_p.exists():
        cak_rows, _, n_cak = load_runs_db_final(cak_p)
        sa_ak_map = {(r["kernel"], r["shape"], r["variant"], r["seed"], r["method"]): r["E_truth"] for r in sa_rows if r["kernel"] == "ak"}
        cak_match = sum(
            1 for r in cak_rows
            if (r["kernel"], r["shape"], r["variant"], r["seed"], r["method"]) in sa_ak_map
            and abs(sa_ak_map[(r["kernel"], r["shape"], r["variant"], r["seed"], r["method"])] - r["E_truth"]) < 1e-9
        )
        cak_status = f"deduplicated ({cak_match}/{len(cak_rows)} rows match `stress_active.db` AK rows within 1e-9)"
        db_inventory.append(("complete_ak.db", "Duplicate AK subset of stress_active.db", n_cak, cak_status))

    # Verify tsp_fill L40 vs L60 identical count
    t40 = {(r["shape"], r["variant"], r["seed"]): (r["E_truth"], r["path_len"]) for r in st_l40_rows if r["method"] == "tsp_fill"}
    t60 = {(r["shape"], r["variant"], r["seed"]): (r["E_truth"], r["path_len"]) for r in st_l60_rows if r["method"] == "tsp_fill"}
    n_tsp_same = sum(1 for k in set(t40) & set(t60) if abs(t40[k][0] - t60[k][0]) < 1e-12 and abs(t40[k][1] - t60[k][1]) < 1e-12)
    tsp_lens = [v[1] for v in t40.values()]

    md: list[str] = [
        "# WP1 Paired Statistical Analysis & Thesis Figures (`transfer/15_12_26` + 3D SE(3))",
        "",
        "**Methodology & Integrity Notes:**",
        "- All `transfer/15_12_26` SQLite databases are opened read-only via WAL-safe access (preserving `-wal`/`-shm` sidecars; zero mutations to `transfer/`).",
        f"- `complete_ak.db`: {cak_status}.",
        "- GT-mode tables report `belief_rmse = N/A` (belief is fixed ground truth).",
        "- Active-sensing tables report `E_truth`, `belief_rmse`, and `swept06` jointly as co-primary metrics, because `gpgoal` (`gp_goal_source='mean'`) camps on discovered peaks (`E_truth` low with poor `belief_rmse` & `swept06`).",
        f"- `tsp_fill` in `stress_test_L40` vs `stress_test_L60`: `{n_tsp_same}/{len(t40)}` rows bit-for-bit identical (`path_len` median `{statistics.median(tsp_lens):.2f}`, min `{min(tsp_lens):.2f}` despite `walk_len=4.0` vs `6.0`); flagged/excluded from L60 budget rankings.",
        "- ¹ `Run n_iters` is the run-level solver budget stored with each run; non-iterative baselines (`lawn`, `rw`, `linray`, `gpgoal`, `tsp`, `tsp_fill`, `cgreedy`, `igreedy`, ...) do not use it.",
        "- Paired comparisons use per-`(kernel, shape, variant, seed)` differences with median effect size, bootstrap 95% CI, and two-sided Wilcoxon signed-rank p-values adjusted via **Holm-Bonferroni** within each benchmark family.",
        "- **Pre-fix `start_inpaint` audit:** The overwrite bug in `flow_matching_cond_particles_start.py:469` affected direct `model_zoo.generate` / `visualise_set` callers (`evaluate_models.py`, `visualize_checkpoint.py`, `compare_unknown_structured_cluster.py`), NOT `CfmPlanner`-based benchmarks (`phase01_multisolver`, `exploration_comparison_*`, `stress_test_*`, `showcase25_*`). Any pre-fix artifact cited in the thesis must be regenerated or replaced by A1–A3 outputs.",
        "",
    ]

    md.extend(["## 1. Audited Database Inventory & Row Counts", "", "| Database | Regime / Scope | Rows | Status |", "|---|---|---:|---|"])
    for name, scope, cnt, st in db_inventory:
        md.append(f"| `{name}` | {scope} | {cnt} | {st} |")
    md.append("")

    def _append_summary_table(title: str, sm: list[dict[str, Any]], *, is_gt: bool) -> None:
        md.extend([f"### {title}", ""])
        if is_gt:
            md.extend([
                "| Method | N | Run n_iters¹ | E_truth Median [IQR] | 95% CI (Med) | E_truth Mean | belief_rmse | Path Len Med | Sec Med |",
                "|---|---:|---:|---|---|---:|---|---:|---:|",
            ])
            for r in sm:
                md.append(
                    f"| `{r['method']}` | {r['n']} | {r['n_iters']} | {r['E_med']:.3f} [{r['E_iqr']:.3f}] | "
                    f"[{r['E_ci_lo']:.3f}, {r['E_ci_hi']:.3f}] | {r['E_mean']:.3f} | N/A | {r['path_len_med']:.2f} | {r['sec_med']:.2f} |"
                )
        else:
            md.extend([
                "| Method | N | Run n_iters¹ | E_truth Med [IQR] | 95% CI (Med) | belief_rmse Med | swept06 Med | Path Len Med | Sec Med |",
                "|---|---:|---:|---|---|---:|---:|---:|---:|",
            ])
            for r in sm:
                md.append(
                    f"| `{r['method']}` | {r['n']} | {r['n_iters']} | {r['E_med']:.3f} [{r['E_iqr']:.3f}] | "
                    f"[{r['E_ci_lo']:.3f}, {r['E_ci_hi']:.3f}] | {r['belief_rmse_med']:.4f} | {r['swept06_med']:.3f} | "
                    f"{r['path_len_med']:.2f} | {r['sec_med']:.2f} |"
                )
        md.append("")

    showcase_sum = summarize_table(showcase_rows, is_gt_mode=True)
    stress_sum = summarize_table(stress_rows, is_gt_mode=True)
    # Combine solver coupling rows without duplicating methods
    solver_combined = list(st_solver_rows) + [r for r in st_gn_rows if r["method"] in ("unet630_b10", "dit630_b10", "selfsup_b10", "lintsvec_b10")] + [r for r in st_ss_rows if r["method"] == "selfsup_adam"]
    solver_sum = summarize_table(solver_combined, is_gt_mode=True)
    s13_sum = summarize_table(s13_rows, is_gt_mode=False)
    s14_sum = summarize_table(s14_rows, is_gt_mode=False)
    s15_sum = summarize_table(s15_rows, is_gt_mode=False)
    sa_ak_sum = summarize_table(sa_rows, is_gt_mode=False, kernel_filter="ak")
    obs3d_ak_sum = summarize_table(obs3d_rows, is_gt_mode=False, kernel_filter="ak")
    obs3d_rbf_sum = summarize_table(obs3d_rows, is_gt_mode=False, kernel_filter="rbf")

    md.extend(["## 2. Distribution-Free Summaries (Median, IQR, Bootstrap 95% CI)", ""])
    _append_summary_table("Showcase 25 Shapes (L=4.0, GT Mode)", showcase_sum, is_gt=True)
    _append_summary_table("Hard Stress 126 Shapes (L=4.0, GT Mode)", stress_sum, is_gt=True)
    _append_summary_table("126 Stress Solver Coupling (Adam / TSVEC beta=10 / beta=100)", solver_sum, is_gt=True)
    _append_summary_table("Active Sensing Screen s13 (L=4.0, 500 iters, RBF)", s13_sum, is_gt=False)
    _append_summary_table("Active Sensing Screen s15 (L=4.0, 25 iters, RBF)", s15_sum, is_gt=False)
    _append_summary_table("Active Sensing Screen s14 (L=5.0, 500 iters, RBF)", s14_sum, is_gt=False)
    _append_summary_table("126-Shape Stress Active (L=6.1, AK Kernel — note unequal lintsvec len & gpgoal peak-camping)", sa_ak_sum, is_gt=False)
    _append_summary_table("3D Flat + Obstacles (dice6 r=0.08, AK Kernel)", obs3d_ak_sum, is_gt=False)

    # 3. Paired Wilcoxon tests with Holm-Bonferroni correction per family
    def _family_tests(
        family_name: str,
        rows: list[dict[str, Any]],
        pairs: list[tuple[str, str, str]],
        *,
        kernel_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        results = []
        for idx, (m_a, m_b, metric) in enumerate(pairs):
            map_a = {
                (r["kernel"], r["shape"], r["variant"], r["seed"]): r[metric]
                for r in rows
                if r["method"] == m_a and (kernel_filter is None or r["kernel"] == kernel_filter)
            }
            map_b = {
                (r["kernel"], r["shape"], r["variant"], r["seed"]): r[metric]
                for r in rows
                if r["method"] == m_b and (kernel_filter is None or r["kernel"] == kernel_filter)
            }
            st = paired_wilcoxon_summary(map_a, map_b, seed=100 + idx)
            st.update({"family": family_name, "a": m_a, "b": m_b, "metric": metric})
            results.append(st)
        p_adj = holm_bonferroni([r["p_raw"] for r in results])
        for r, pa in zip(results, p_adj):
            r["p_holm"] = pa
        return results

    all_paired: list[dict[str, Any]] = []
    all_paired.extend(_family_tests("showcase25_L40", showcase_rows, [
        ("unet630", "lintsvec_full", "E_truth"),
        ("dit630", "lintsvec_full", "E_truth"),
        ("unet630", "smc", "E_truth"),
        ("unet630", "lintsvec", "E_truth"),
        ("unet630_isvgd", "unet630", "E_truth"),
        ("dit630_isvgd", "dit630", "E_truth"),
    ]))
    all_paired.extend(_family_tests("stress126_L40", stress_rows, [
        ("unet630", "lintsvec_full", "E_truth"),
        ("dit630", "lintsvec_full", "E_truth"),
        ("unet630", "smc", "E_truth"),
        ("unet630", "linadam_full", "E_truth"),
        ("unet630_isvgd", "unet630", "E_truth"),
    ]))
    all_paired.extend(_family_tests("screen_s13_L40", s13_rows, [
        ("unet630", "lintsvec", "E_truth"),
        ("dit630", "lintsvec", "E_truth"),
        ("unet630", "lintsvec", "belief_rmse"),
        ("dit630", "lintsvec", "belief_rmse"),
        ("unet630", "smc", "E_truth"),
        ("dit630", "linadam", "E_truth"),
    ]))
    all_paired.extend(_family_tests("screen_s15_L40_it25", s15_rows, [
        ("unet630", "lintsvec", "E_truth"),
        ("dit630", "lintsvec", "E_truth"),
        ("unet630", "lintsvec", "belief_rmse"),
        ("dit630", "lintsvec", "belief_rmse"),
        ("dit630", "linadam", "belief_rmse"),
    ]))
    all_paired.extend(_family_tests("3d_obstacles_ak", obs3d_rows, [
        ("dit630", "lintsvec", "belief_rmse"),
        ("unet630", "lintsvec", "belief_rmse"),
        ("dit630", "lintsvec", "E_truth"),
        ("unet630", "lintsvec", "E_truth"),
    ], kernel_filter="ak"))

    with (out_dir / "wp1_paired_wilcoxon.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_paired[0].keys()))
        w.writeheader()
        w.writerows(all_paired)

    md.extend([
        "## 3. Paired Effect Sizes & Holm-Bonferroni Corrected Wilcoxon Tests (`A - B`, negative favors `A`)",
        "",
        "| Family | Metric | A vs B | n_pairs (drop A/B) | Median Diff (A-B) | 95% CI | p_raw | p_holm |",
        "|---|---|---|---:|---:|---|---:|---:|",
    ])
    for r in all_paired:
        md.append(
            f"| `{r['family']}` | `{r['metric']}` | `{r['a']}` vs `{r['b']}` | {r['n_pairs']} ({r['dropped_a']}/{r['dropped_b']}) | "
            f"{r['med_diff']:+.4f} | [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {r['p_raw']:.3e} | {r['p_holm']:.3e} |"
        )
    md.append("")

    # 4. 3D Curved-Surface SE(3) Consolidation
    md.extend([
        "## 4. Existing 3D Curved-Surface SE(3) Results (`3D_ergodic_learning/results/`)",
        "",
        "Note: `selfsup_3d` checkpoint is not synced locally; results below cover the local 3D CFM models (`lm630dit` = DiT-B lambda 630, `lm630unet` = U-Net D512 lambda 630) against the DB teacher and 3D linear rays.",
        "",
    ])
    lm3d_md = RES_3D_ROOT / "lm3d_compare" / "summary.md"
    if lm3d_md.exists():
        md.extend(["### 4.1 3D Curved-Surface Holdout (`lm3d_compare/summary.md`)", "", lm3d_md.read_text(encoding="utf-8").strip(), ""])
    as3d_md = RES_3D_ROOT / "active_sensing_3d" / "report.md"
    if as3d_md.exists():
        md.extend(["### 4.2 3D Curved-Surface Online Active Sensing (`active_sensing_3d/report.md`)", "", as3d_md.read_text(encoding="utf-8").strip(), ""])

    # Generate publication figures
    _plot_fig2_known_stress(showcase_sum, stress_sum, solver_sum, out_dir / "fig2_known_stress.png")
    _plot_fig3_active_sensing(s13_sum, s14_sum, s15_sum, sa_ak_sum, out_dir / "fig3_active_sensing.png")
    _plot_fig4_obstacles_3d(obs3d_ak_sum, obs3d_rbf_sum, n_3d, out_dir / "fig4_obstacles_3d.png")
    _plot_fig7_3d_curved(RES_3D_ROOT / "lm3d_compare" / "summary.json", RES_3D_ROOT / "active_sensing_3d", out_dir / "fig7_3d_curved_se3.png")

    report_path = out_dir / "wp1_thesis_stats.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {report_path} and 4 figures in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
