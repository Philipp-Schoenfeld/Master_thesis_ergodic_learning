"""Publication-quality CLAUDE.md-style figures for clean E2.6 step timing and complete E2.8 particle sensitivity.

Read-only on run outputs; CPU-only; does not modify any locked or fingerprinted runner file.

Usage (CPU only, from repo root):
    CUDA_VISIBLE_DEVICES=-1 PYTORCH_NVML_BASED_CUDA_CHECK=1 \\
      .venv/Scripts/python.exe thesis_architecture/research_2026_12/plot_e26_e28_clean.py \\
      --e26_dir Kontext/2026-12-19_autonome_forschung/e2_main/steps_val_clean \\
      --e26_audit Kontext/2026-12-19_autonome_forschung/runs/e2_6_time_clean_val/vram_audit.json \\
      --e28_dir Kontext/2026-12-19_autonome_forschung/e2_8_particles \\
      --e28_audit Kontext/2026-12-19_autonome_forschung/runs/e2_8_timing_val/vram_audit.json
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL_COLORS = {
    "dit630": "#00C853",
    "unet630": "#1565C0",
    "old500": "#E65100",
    "selfsup": "#6A1B9A",
}
MODEL_MARKERS = {
    "dit630": "o",
    "unet630": "s",
    "old500": "^",
    "selfsup": "D",
}


def _read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(True, alpha=0.2, color="#888888", linewidth=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cccccc")
    ax.tick_params(colors="#555555", labelsize=8.5)


def plot_e26_clean(e26_dir: pathlib.Path, audit_path: pathlib.Path, out_png: pathlib.Path) -> pathlib.Path:
    timing = _read_csv(e26_dir / "timing.csv")
    arms = _read_csv(e26_dir / "arms.csv")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    n_flagged = len(audit.get("flagged_cells", []))
    n_cells = len(audit.get("cells", {}))

    t_idx = {
        (r["method"], int(r["pool"]), int(r["iterations"]), int(r["steps"])): float(r["median_s"])
        for r in timing if r["kind"] == "budget"
    }
    a_groups: dict[tuple[str, int, int, int], list[float]] = {}
    for r in arms:
        if r.get("stage") in ("S1", "S3") and r.get("group", "").startswith("seed"):
            key = (r["method"], int(r["pool"]), int(r["iterations"]), int(r["steps"]))
            a_groups.setdefault(key, []).append(float(r["E_arclen"]))
    a_idx = {k: float(np.median(vs)) for k, vs in a_groups.items()}

    steps_list = [4, 8, 16, 32, 100]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), facecolor="white")
    fig.subplots_adjust(wspace=0.26, top=0.84, bottom=0.14, left=0.07, right=0.97)

    # Panel A: Clean latency vs ODE steps (N=16 and N=1, K=0)
    _style_ax(ax1)
    for m in ("dit630", "unet630", "old500"):
        y16 = [t_idx[(m, 16, 0, s)] for s in steps_list]
        y1 = [t_idx[(m, 1, 0, s)] for s in steps_list]
        c, mk = MODEL_COLORS[m], MODEL_MARKERS[m]
        ax1.plot(steps_list, y16, color=c, marker=mk, lw=2.0, ms=6.0, label=f"{m} (N=16, K=0)")
        ax1.plot(steps_list, y1, color=c, marker=mk, lw=1.3, ms=4.5, ls="--", alpha=0.7, label=f"{m} (N=1, K=0)")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(steps_list)
    ax1.set_xticklabels([str(s) for s in steps_list])
    ax1.set_yscale("log")
    ax1.set_xlabel("ODE sampling steps", fontsize=9.5, color="#333333")
    ax1.set_ylabel("Measured median wall time (s, 10 VAL shapes)", fontsize=9.5, color="#333333")
    ax1.set_title(f"A. Clean Step Latency ({n_flagged}/{n_cells} Flagged Cells)", fontsize=10.5, fontweight="bold", color="#1A1A2E", pad=8)
    ax1.legend(fontsize=7.6, frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper left", ncol=1)

    # Panel B: Quality vs clean wall-clock Pareto curve (N=16, Adam K=25)
    _style_ax(ax2)
    for m in ("dit630", "unet630", "old500"):
        xs = [t_idx[(m, 16, 25, s)] for s in steps_list]
        ys = [a_idx[(m, 16, 25, s)] for s in steps_list]
        c, mk = MODEL_COLORS[m], MODEL_MARKERS[m]
        ax2.plot(xs, ys, color=c, marker=mk, lw=2.1, ms=6.5, label=f"{m} (N=16, Adam@25)")
        for s, x, y in zip(steps_list, xs, ys):
            if m == "old500" and s in (4, 8):
                dx, dy = 5, 5
            elif m == "unet630" and s in (16, 32, 100):
                dx, dy = 5, -11
            else:
                dx, dy = 5, 4
            ax2.annotate(f"{s}", (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, color=c, fontweight="bold")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    ax2.xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1.0, 2.0, 5.0]))
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.yaxis.set_major_locator(FixedLocator([0.25, 0.3, 0.4, 0.6, 1.0]))
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax2.yaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlim(0.14, 6.2)
    ax2.set_xlabel("Measured end-to-end wall time at N=16, Adam@25 (s)", fontsize=9.5, color="#333333")
    ax2.set_ylabel("Median E_arclen (24 VAL units, lower better)", fontsize=9.5, color="#333333")
    ax2.set_title("B. Quality-Latency Trade-off Across ODE Steps", fontsize=10.5, fontweight="bold", color="#1A1A2E", pad=8)
    ax2.legend(fontsize=8.2, frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper right")

    fig.suptitle("E2.6 Clean Single-Model-Resident Step Timing & Quality-Latency Pareto (VAL)", fontsize=12.0, fontweight="bold", color="#1A1A2E")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor="white")
    plt.close(fig)
    return out_png


def plot_e28_complete(e28_dir: pathlib.Path, audit_path: pathlib.Path, out_png: pathlib.Path) -> pathlib.Path:
    contrasts = _read_csv(e28_dir / "particle_contrasts_vs_256.csv")
    var_rows = _read_csv(e28_dir / "particle_variance_summary.csv")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    cells = audit["cells"]
    flagged_set = set(audit.get("flagged_cells", []))

    c_idx = {
        (r["method"], int(r["pool"]), r["stage"], int(r["iterations"]), r["metric"], int(r["n_particles"])): (
            float(r["factor"]), float(r["factor_lo"]), float(r["factor_hi"])
        )
        for r in contrasts
    }

    m_vals = [32, 64, 128, 256, 512, 1024]
    methods = ("dit630", "unet630", "old500", "selfsup")

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), facecolor="white")
    fig.subplots_adjust(hspace=0.34, wspace=0.25, top=0.90, bottom=0.08, left=0.07, right=0.97)

    # Panels A and B: Paired E_arclen ratio vs M=256 (S1 and Adam K=25, N=16)
    for ax, stage, iters, title in (
        (axes[0, 0], "S1", 0, "A. Raw S1 E_arclen Ratio vs M=256 (N=16)"),
        (axes[0, 1], "S3", 25, "B. Adam K=25 E_arclen Ratio vs M=256 (N=16)"),
    ):
        _style_ax(ax)
        ax.axhline(1.0, color="#1A1A2E", ls="--", lw=1.0, alpha=0.7)
        for m in methods:
            ys = [1.0 if p == 256 else c_idx[(m, 16, stage, iters, "E_arclen", p)][0] for p in m_vals]
            ax.plot(m_vals, ys, color=MODEL_COLORS[m], marker=MODEL_MARKERS[m], lw=2.0, ms=5.8, label=m)
        ax.set_xscale("log", base=2)
        ax.set_xticks(m_vals)
        ax.set_xticklabels([str(p) for p in m_vals])
        ax.set_xlabel("Conditioning particles M", fontsize=9.2, color="#333333")
        ax.set_ylabel("Paired E_arclen ratio vs M=256 (< 1 better)", fontsize=9.2, color="#333333")
        ax.set_title(title, fontsize=10.2, fontweight="bold", color="#1A1A2E", pad=8)
        ax.legend(fontsize=8.0, frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper right")

    # Panel C: Variance decomposition of pool diversity (M=256, N=16, S1)
    ax_c = axes[1, 0]
    _style_ax(ax_c)
    modes = ("fixed_particles_var_noise", "var_particles_fixed_noise", "var_both")
    mode_labels = ("Fixed M, var noise (prod)", "Var M, fixed noise", "Var both")
    mode_colors = ("#1565C0", "#E65100", "#00C853")
    v_idx = {(r["method"], r["variance_mode"], r["column"]): float(r["median"]) for r in var_rows}
    x = np.arange(len(methods))
    w = 0.25
    for i, (mode, lbl, col) in enumerate(zip(modes, mode_labels, mode_colors)):
        vals = [v_idx[(m, mode, "pool_diversity")] for m in methods]
        ax_c.bar(x + (i - 1) * w, vals, width=w, color=col, alpha=0.88, label=lbl, edgecolor="white", linewidth=0.5)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(methods, fontsize=8.8)
    ax_c.set_ylabel("Pool pairwise RMS diversity (S1, N=16)", fontsize=9.2, color="#333333")
    ax_c.set_title("C. Pool Diversity: Flow Noise vs Particle Resampling", fontsize=10.2, fontweight="bold", color="#1A1A2E", pad=8)
    ax_c.legend(fontsize=7.8, frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper right")

    # Panel D: Inference latency scaling vs M (from vram_audit.json, marking flagged cell explicitly)
    ax_d = axes[1, 1]
    _style_ax(ax_d)
    for m in methods:
        ys = [float(cells[f"{m}_M{p}"]["median_s"]) for p in m_vals]
        c, mk = MODEL_COLORS[m], MODEL_MARKERS[m]
        ax_d.plot(m_vals, ys, color=c, lw=2.0, label=m)
        for p, y in zip(m_vals, ys):
            key = f"{m}_M{p}"
            if key in flagged_set:
                ax_d.scatter([p], [y], facecolors="white", edgecolors=c, marker=mk, s=55, linewidths=1.8, zorder=5)
                ax_d.annotate("flagged\n(2.40x)", (p, y), xytext=(8, 12), textcoords="offset points",
                              fontsize=7.4, color=c, arrowprops=dict(arrowstyle="->", color=c, lw=0.8))
            else:
                ax_d.scatter([p], [y], color=c, marker=mk, s=36, zorder=4)
    ax_d.set_xscale("log", base=2)
    ax_d.set_xticks(m_vals)
    ax_d.set_xticklabels([str(p) for p in m_vals])
    ax_d.set_yscale("log")
    ax_d.set_xlabel("Conditioning particles M", fontsize=9.2, color="#333333")
    ax_d.set_ylabel("Measured median time (s, N=16, K=0, log)", fontsize=9.2, color="#333333")
    ax_d.set_title("D. Inference Latency Scaling (1/24 Cell Flagged: selfsup M=128)", fontsize=10.0, fontweight="bold", color="#1A1A2E", pad=8)
    ax_d.legend(fontsize=8.0, frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper left")

    fig.suptitle("E2.8 Conditioning Particle-Count Sensitivity & Sampling Variance Decomposition (VAL)", fontsize=12.2, fontweight="bold", color="#1A1A2E")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor="white")
    plt.close(fig)
    return out_png


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e26_dir", type=pathlib.Path, required=True)
    ap.add_argument("--e26_audit", type=pathlib.Path, required=True)
    ap.add_argument("--e28_dir", type=pathlib.Path, required=True)
    ap.add_argument("--e28_audit", type=pathlib.Path, required=True)
    ap.add_argument("--e26_out", type=pathlib.Path, default=None)
    ap.add_argument("--e28_out", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)
    p1 = plot_e26_clean(args.e26_dir, args.e26_audit, args.e26_out or (args.e26_dir / "fig_e2_6_steps_clean_timing.png"))
    p2 = plot_e28_complete(args.e28_dir, args.e28_audit, args.e28_out or (args.e28_dir / "fig_e2_8_complete.png"))
    print(json.dumps({"e26_figure": str(p1), "e28_figure": str(p2)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
