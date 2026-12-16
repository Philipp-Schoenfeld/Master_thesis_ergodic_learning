"""Phase 0.2: Few-step ODE inference sweep on the frozen 3-model lineup.

Evaluates ``dit630`` and ``old500`` across ``steps in {1, 2, 4, 8, 16, 100}`` plus
single-pass ``selfsup`` on held-out 2D shapes, measuring wall-clock latency,
Hellinger distance, ``E_param``, ``E_arclen``, smoothness, path length, and start error.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from model_registry import (
    METHOD_COLORS,
    METHOD_LABELS,
    default_holdout_starts,
    load_2d_planner,
    load_holdout_shapes,
    sample_particles_from_grid,
)
from solver_adapters import (
    compute_phi_k,
    ergodic_arclen_batch,
    ergodic_param_batch,
    hellinger_kde_batch,
    path_length_batch,
    smoothness_batch,
)


def run_sweep(
    *,
    n_shapes: int = 8,
    n_candidates: int = 10,
    steps_list: list[int] = (1, 2, 4, 8, 16, 100),
    models: list[str] = ("dit630", "old500", "selfsup"),
    device: str = "cpu",
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    shapes = load_holdout_shapes(n_shapes)
    starts = default_holdout_starts(shapes, seed=42)

    # Precompute Fourier targets and conditioning particle clouds per shape
    shape_cache = {}
    for idx, (name, phi) in enumerate(shapes):
        phi_k, k_idx, Lambda = compute_phi_k(phi, K=10)
        parts = sample_particles_from_grid(phi, n_particles=256, seed=100 + idx, device=device)
        shape_cache[name] = (phi, phi_k, k_idx, Lambda, parts, starts[name])

    rows: list[dict] = []
    for model_name in models:
        step_schedule = [1] if model_name == "selfsup" else list(steps_list)
        planner = load_2d_planner(model_name, steps=step_schedule[0], device=device)
        # One warm-up call so first-call overhead does not skew timing
        first_name = shapes[0][0]
        _, _, _, _, warm_parts, warm_start = shape_cache[first_name]
        with torch.no_grad():
            _ = planner.plan(
                warm_parts,
                n_candidates=2,
                start=torch.as_tensor(warm_start, dtype=torch.float32, device=device),
            )

        for st in step_schedule:
            if hasattr(planner, "steps"):
                planner.steps = int(st)
            for s_idx, (name, _) in enumerate(shapes):
                phi, phi_k, k_idx, Lambda, parts, start_np = shape_cache[name]
                start_t = torch.as_tensor(start_np, dtype=torch.float32, device=device)
                # Same initial noise for every step count of a shape (paired few-step comparison).
                torch.manual_seed(1000 + s_idx)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()  # the start copy must not leak into the timing
                t0 = time.perf_counter()
                with torch.no_grad():
                    cps = planner.plan(parts, n_candidates=n_candidates, start=start_t)
                    curves = planner.render(cps).detach().cpu().numpy()
                wall_ms = (time.perf_counter() - t0) * 1000.0

                e_param = ergodic_param_batch(curves, phi_k, k_idx, Lambda)
                e_arclen = ergodic_arclen_batch(curves, phi_k, k_idx, Lambda)
                hell = hellinger_kde_batch(curves, phi)
                sm = smoothness_batch(curves)
                plen = path_length_batch(curves)
                start_err = np.linalg.norm(curves[:, 0, :] - start_np[None, :], axis=-1)

                rows.append({
                    "model": model_name,
                    "steps": int(st),
                    "shape": name,
                    "n_cand": n_candidates,
                    "wall_ms": round(wall_ms, 2),
                    "hellinger_mean": round(float(hell.mean()), 5),
                    "hellinger_best": round(float(hell.min()), 5),
                    "e_param_mean": round(float(e_param.mean()), 5),
                    "e_param_best": round(float(e_param.min()), 5),
                    "e_arclen_mean": round(float(e_arclen.mean()), 5),
                    "e_arclen_best": round(float(e_arclen.min()), 5),
                    "smooth_mean": round(float(sm.mean()), 5),
                    "path_len_mean": round(float(plen.mean()), 4),
                    "start_err_mean": round(float(start_err.mean()), 6),
                })
            # Print compact progress line
            sub = [r for r in rows if r["model"] == model_name and r["steps"] == int(st)]
            print(
                f"[{model_name:8s} steps={st:3d}] "
                f"ms={statistics.mean(r['wall_ms'] for r in sub):7.1f}  "
                f"H={statistics.mean(r['hellinger_mean'] for r in sub):.4f}  "
                f"H_best={statistics.mean(r['hellinger_best'] for r in sub):.4f}  "
                f"E_arc={statistics.mean(r['e_arclen_mean'] for r in sub):.4f}  "
                f"E_par={statistics.mean(r['e_param_mean'] for r in sub):.4f}  "
                f"len={statistics.mean(r['path_len_mean'] for r in sub):.2f}  "
                f"start_err={statistics.mean(r['start_err_mean'] for r in sub):.4f}",
                flush=True,
            )

    csv_path = out_dir / "fewstep_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Aggregate summary table + Markdown report
    summary_rows = []
    keys = sorted({(r["model"], r["steps"]) for r in rows})
    for m, st in keys:
        sub = [r for r in rows if r["model"] == m and r["steps"] == st]
        summary_rows.append({
            "model": m,
            "steps": st,
            "n_shapes": len(sub),
            "wall_ms_mean": round(statistics.mean(r["wall_ms"] for r in sub), 1),
            "hellinger_mean": round(statistics.mean(r["hellinger_mean"] for r in sub), 4),
            "hellinger_best": round(statistics.mean(r["hellinger_best"] for r in sub), 4),
            "e_arclen_mean": round(statistics.mean(r["e_arclen_mean"] for r in sub), 4),
            "e_arclen_best": round(statistics.mean(r["e_arclen_best"] for r in sub), 4),
            "e_param_mean": round(statistics.mean(r["e_param_mean"] for r in sub), 4),
            "smooth_mean": round(statistics.mean(r["smooth_mean"] for r in sub), 4),
            "path_len_mean": round(statistics.mean(r["path_len_mean"] for r in sub), 2),
            "start_err_mean": round(statistics.mean(r["start_err_mean"] for r in sub), 4),
        })

    (out_dir / "fewstep_summary.json").write_text(json.dumps(summary_rows, indent=2) + "\n", encoding="utf-8")
    md_lines = [
        f"# Phase 0.2: Few-Step ODE Sweep ({n_shapes} shapes x {n_candidates} candidates, device={device})",
        "",
        "| Model | Steps | Wall (ms) | Hellinger | Best Hellinger | E_arclen | Best E_arclen | E_param | Smooth | Length | Start Err |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary_rows:
        md_lines.append(
            f"| `{s['model']}` | {s['steps']} | {s['wall_ms_mean']:.1f} | {s['hellinger_mean']:.4f} | "
            f"{s['hellinger_best']:.4f} | {s['e_arclen_mean']:.4f} | {s['e_arclen_best']:.4f} | "
            f"{s['e_param_mean']:.4f} | {s['smooth_mean']:.4f} | {s['path_len_mean']:.2f} | {s['start_err_mean']:.4f} |"
        )
    (out_dir / "fewstep_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Plot Speed vs Quality Pareto (AGENTS.md visual style)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor="white")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.2, color="#888888")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax.spines[sp].set_color("#CCCCCC")

    for m in models:
        sub = [s for s in summary_rows if s["model"] == m]
        xs = [s["wall_ms_mean"] for s in sub]
        col = METHOD_COLORS.get(m, "#333333")
        lbl = METHOD_LABELS.get(m, m)
        marker = "*" if m == "selfsup" else "o"
        ms = 11 if m == "selfsup" else 6
        axes[0].plot(xs, [s["hellinger_mean"] for s in sub], marker=marker, markersize=ms, lw=2.0, color=col, label=lbl)
        axes[1].plot(xs, [s["e_arclen_mean"] for s in sub], marker=marker, markersize=ms, lw=2.0, color=col, label=lbl)
        for s in sub:
            if m != "selfsup":
                axes[0].annotate(str(s["steps"]), (s["wall_ms_mean"], s["hellinger_mean"]), xytext=(4, 4), textcoords="offset points", fontsize=8, color="#555555")
                axes[1].annotate(str(s["steps"]), (s["wall_ms_mean"], s["e_arclen_mean"]), xytext=(4, 4), textcoords="offset points", fontsize=8, color="#555555")

    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    axes[0].set_xlabel(f"Inference Time per Round (ms, {device.upper()}, log scale)", color="#1A1A2E")
    axes[1].set_xlabel(f"Inference Time per Round (ms, {device.upper()}, log scale)", color="#1A1A2E")
    axes[0].set_ylabel("Mean Hellinger Distance (lower is better)", color="#1A1A2E")
    axes[1].set_ylabel("Mean Arc-Length Ergodic Error E_arclen (lower is better)", color="#1A1A2E")
    axes[0].set_title("Few-Step Trade-off: Hellinger vs. Latency", color="#1A1A2E", fontsize=11)
    axes[1].set_title("Few-Step Trade-off: E_arclen vs. Latency", color="#1A1A2E", fontsize=11)
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "fewstep_pareto.png", dpi=160, facecolor="white")
    plt.close(fig)
    return csv_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 0.2 few-step ODE inference sweep.")
    ap.add_argument("--n_shapes", type=int, default=10)
    ap.add_argument("--n_cand", type=int, default=10)
    ap.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8, 16, 100])
    ap.add_argument("--models", nargs="+", default=["dit630", "old500", "selfsup"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default=str(_THIS_DIR / "results" / "phase0_fewstep"))
    args = ap.parse_args()

    run_sweep(
        n_shapes=args.n_shapes,
        n_candidates=args.n_cand,
        steps_list=args.steps,
        models=args.models,
        device=args.device,
        out_dir=Path(args.out_dir),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
