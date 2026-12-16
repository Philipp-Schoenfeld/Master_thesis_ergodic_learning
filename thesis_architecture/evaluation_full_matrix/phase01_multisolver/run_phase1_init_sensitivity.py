"""Phase 1: Within-shape metric integrity, canonical 3-solver init-sensitivity,
strictly closed 2D obstacle topologies, and stratified OOD diagnostic.

Applies all methodological safeguards verified in Round 1 peer review:
  - Real billiard-reflected linear rays (``init_baselines.linear_ray_path`` /
    ``workspace_obstacles.ray_init_fn``) instead of short-ray stubs.
  - Canonical per-solver temperatures (``tsvec: beta=1.0``, ``adam: beta=100.0``).
  - Within-shape Spearman rank correlation (no cross-shape Simpson's paradox).
  - Strict physical-radius feasibility (``<= 1e-3``) + exact topological
    wall-segment crossing checks on tightly closed circle chains (seam depth >= 0.04).
  - Stratified ``n >= 20`` active-sensing OOD evaluation with per-target solver
    reference and bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sqlite3
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
import torch

_THIS_DIR = Path(__file__).resolve().parent
_EVAL_DIR = _THIS_DIR.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from model_registry import (
    DEFAULT_WALK_LEN,
    METHOD_COLORS,
    METHOD_LABELS,
    default_holdout_starts,
    load_2d_planner,
    load_holdout_shapes,
    make_linear_rays,
    make_random_walks,
    sample_particles_from_grid,
)
from solver_adapters import (
    CANONICAL_BETA,
    bspline_basis,
    compute_phi_k,
    ergodic_arclen_batch,
    ergodic_param_batch,
    hellinger_kde_batch,
    obstacle_violation_batch,
    out_of_domain_frac_batch,
    path_length_batch,
    run_unified_solver,
    smoothness_batch,
    wall_crossing_batch,
)

# Solver and temperature of the independent reference optimum (multi-start from rays + walks).
# TSVEC-SVGD is not a usable reference: at its canonical beta=1 it diffuses back up after
# ~50 iterations (exploration/common/tsvec_svgd.py, "Temperature"), and even at beta=100 it
# stalls at E_arclen ~0.5-0.9 from ray starts and is non-monotone between 250 and 600
# iterations (2026-12-16 check, 4 holdout shapes). Adam at beta=100 with 1000 iterations
# reaches 0.03-0.11 on the same shapes, the level of Adam refined from learned priors.
REF_SOLVER = "adam"
REF_BETA = 100.0


def _white_inferno_cmap() -> mcolors.LinearSegmentedColormap:
    """White-fading inferno colormap per AGENTS.md visualization guidelines."""
    base = plt.colormaps["inferno"]
    colors = base(np.linspace(1.0, 0.0, 256))
    blend = np.linspace(0.0, 1.0, 48)[:, None]
    colors[:48, :3] = (1.0 - blend) * np.array([[1.0, 1.0, 1.0]]) + blend * colors[:48, :3]
    return mcolors.LinearSegmentedColormap.from_list("WHITE_INFERNO", colors)


def _pctl(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    idx = (len(s) - 1) * q / 100.0
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _bootstrap_ci(vals: list[float], n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    clean = [v for v in vals if not math.isnan(v)]
    if len(clean) < 2:
        m = clean[0] if clean else float("nan")
        return m, m
    arr = np.asarray(clean, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _sync_cuda(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _curves_sha1(curves: np.ndarray) -> str:
    """Short deterministic hash of initial candidate curves for cross-run parity checks."""
    arr = np.round(np.asarray(curves, dtype=np.float32), 5)
    return hashlib.sha1(arr.tobytes()).hexdigest()[:12]


def _projected_path_length_mean(curves: np.ndarray, start: np.ndarray, B: np.ndarray) -> float:
    """Mean path length after LSQ projection onto B-spline control points (with start pinned),
    matching the exact projection applied by the B-spline solvers."""
    rhs = np.asarray(curves, dtype=np.float64).transpose(1, 0, 2).reshape(B.shape[0], -1)
    P0 = np.linalg.lstsq(np.asarray(B, dtype=np.float64), rhs, rcond=None)[0]
    P0 = P0.reshape(B.shape[1], curves.shape[0], 2).transpose(1, 0, 2)
    P0[:, 0, :] = np.asarray(start, dtype=np.float64).reshape(1, 2)
    proj = np.einsum("ti,nid->ntd", B, P0)
    return float(path_length_batch(proj).mean())


def _build_reference_inits(
    start_np: np.ndarray,
    n_candidates: int,
    *,
    shape_idx: int = 0,
    walk_len: float = DEFAULT_WALK_LEN,
) -> np.ndarray:
    """Build independent angle-offset billiard rays + random walks at canonical ``walk_len``."""
    from init_baselines import linear_ray_path

    n_ref_rays = max(12, n_candidates)
    angle_offset = 180.0 / n_ref_rays
    ref_ray_list = [
        linear_ray_path(start_np, angle_offset + 360.0 * i / n_ref_rays, float(walk_len), 128, margin=0.04)
        for i in range(n_ref_rays)
    ]
    ref_rays = torch.stack(ref_ray_list, dim=0).detach().cpu().numpy().astype(np.float32)
    ref_walks = make_random_walks(start_np, 4, 128, rng=np.random.default_rng(7000 + shape_idx), walk_len=3.5)
    return np.concatenate([ref_rays, ref_walks], axis=0)


def _generate_init_curves(
    method: str,
    *,
    particles: torch.Tensor,
    start: np.ndarray,
    n_candidates: int,
    rng: np.random.Generator,
    planners: dict[str, Any],
    device: str,
    walk_len: float = DEFAULT_WALK_LEN,
    obstacle: Any = None,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Return ``(curves (N, 128, 2), init_wall_ms)`` for any initializer."""
    _sync_cuda(device)
    t0 = time.perf_counter()
    if method == "linear":
        curves = make_linear_rays(start, n_candidates, 128, walk_len=walk_len, obstacle=obstacle)
    elif method == "linear_L35":
        # Matched-length linear control (~learned trajectory scale), isolated from DEFAULT_WALK_LEN.
        curves = make_linear_rays(start, n_candidates, 128, walk_len=3.5, obstacle=obstacle)
    elif method == "random_walk":
        curves = make_random_walks(start, n_candidates, 128, rng=rng, walk_len=min(walk_len, 4.0))
    else:
        torch.manual_seed(int(seed))
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        pl = planners[method]
        start_t = torch.as_tensor(start, dtype=torch.float32, device=device)
        with torch.no_grad():
            if obstacle is not None:
                cps = pl.plan(particles, n_candidates=n_candidates, start=start_t, obstacle=obstacle)
            else:
                cps = pl.plan(particles, n_candidates=n_candidates, start=start_t)
            curves = pl.render(cps).detach().cpu().numpy().astype(np.float32)
    _sync_cuda(device)
    return curves, (time.perf_counter() - t0) * 1000.0


# =============================================================================
# Section 1.1 & 1.2: Within-Shape Metric Integrity & 3-Solver Init-Sensitivity
# =============================================================================

def run_static_and_metric_study(
    *,
    n_shapes: int,
    n_candidates: int,
    cfm_steps: int,
    unet_model: str,
    walk_len: float,
    solvers: list[str],
    iters_by_solver: dict[str, int],
    ref_iters: int,
    device: str,
    out_dir: Path,
    arclen_weights: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    shapes = load_holdout_shapes(n_shapes)
    starts = default_holdout_starts(shapes, seed=42)
    B = bspline_basis(25, 128, 5)

    methods = ["random_walk", "linear", "linear_L35", "dit630", unet_model, "selfsup"]
    planners = {
        "dit630": load_2d_planner("dit630", steps=cfm_steps, device=device),
        unet_model: load_2d_planner(unet_model, steps=cfm_steps, device=device),
        "selfsup": load_2d_planner("selfsup", device=device),
    }

    # Warm up planners and Sun JIT once before timed runs
    first_name, first_phi = shapes[0]
    warm_parts = sample_particles_from_grid(first_phi, 256, seed=0, device=device)
    warm_start = starts[first_name]
    for m in ("dit630", unet_model, "selfsup"):
        _ = _generate_init_curves(
            m, particles=warm_parts, start=warm_start, n_candidates=2,
            rng=np.random.default_rng(0), planners=planners, device=device, walk_len=walk_len,
        )
    if "sun" in solvers:
        warm_phik, _, _ = compute_phi_k(first_phi, K=10)
        warm_rays = make_linear_rays(warm_start, n_candidates, 128, walk_len=walk_len)
        _ = run_unified_solver(
            "sun", warm_rays, phi=first_phi, phi_k=warm_phik, start=warm_start,
            B=B, n_iters=min(3, iters_by_solver["sun"]), device=device,
        )

    final_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    # Independent converged per-shape reference E_arclen (multi-start rays + walks, REF_SOLVER)
    ref_opt_per_shape: dict[str, float] = {}
    # Within-shape Spearman records: (source, shape, rho, med_rel_gap, med_ratio, e_par_mean, e_arc_mean)
    within_metric_rows: list[dict[str, Any]] = []

    def _record_within(src: str, shape_name: str, ep: np.ndarray, ea: np.ndarray) -> None:
        rho = float(spearmanr(ep, ea).statistic) if len(ep) >= 3 else float("nan")
        rel_gap = float(np.median(np.abs(ep - ea) / np.maximum(ea, 1e-6)))
        ratio = float(np.median(ea / np.maximum(ep, 1e-6)))
        idx_param = int(np.argmin(ep))
        idx_arclen = int(np.argmin(ea))
        regret = float(ea[idx_param] - ea[idx_arclen])
        within_metric_rows.append({
            "source": src,
            "shape": shape_name,
            "n_cand": int(len(ep)),
            "spearman_rho": rho,
            "selection_regret": regret,
            "median_rel_gap": rel_gap,
            "median_arclen_over_param": ratio,
            "e_param_mean": float(ep.mean()),
            "e_arclen_mean": float(ea.mean()),
        })

    for s_idx, (name, phi) in enumerate(shapes):
        phi_k, k_idx, Lambda = compute_phi_k(phi, K=10)
        parts = sample_particles_from_grid(phi, n_particles=256, seed=100 + s_idx, device=device)
        start_np = starts[name]

        # Independent multi-start reference optimum per shape at canonical DEFAULT_WALK_LEN
        # (never shrunk by linear_L35 or caller overrides).
        ref_inits = _build_reference_inits(start_np, n_candidates, shape_idx=s_idx, walk_len=DEFAULT_WALK_LEN)
        ref_tr = run_unified_solver(
            REF_SOLVER, ref_inits, phi=phi, phi_k=phi_k, start=start_np, B=B,
            n_iters=ref_iters, device=device, arclen_weights=True, beta=REF_BETA,
        )
        ref_opt_per_shape[name] = float(ergodic_arclen_batch(ref_tr.final_curves, phi_k, k_idx, Lambda).min())

        # Generate initial curves once per method for fair paired comparison across solvers
        inits: dict[str, tuple[np.ndarray, float]] = {}
        init_lens: dict[str, float] = {}
        init_lens_proj: dict[str, float] = {}
        init_hashes: dict[str, str] = {}
        for m_idx, m in enumerate(methods):
            rng = np.random.default_rng(1000 + s_idx * 17 + m_idx)
            curves0, init_ms = _generate_init_curves(
                m, particles=parts, start=start_np, n_candidates=n_candidates,
                rng=rng, planners=planners, device=device, walk_len=walk_len,
                seed=2000 + s_idx * 17 + m_idx,
            )
            inits[m] = (curves0, init_ms)
            init_lens[m] = float(path_length_batch(curves0).mean())
            init_lens_proj[m] = _projected_path_length_mean(curves0, start_np, B)
            init_hashes[m] = _curves_sha1(curves0)
            ep0 = ergodic_param_batch(curves0, phi_k, k_idx, Lambda)
            ea0 = ergodic_arclen_batch(curves0, phi_k, k_idx, Lambda)
            _record_within(f"raw:{m}", name, ep0, ea0)

        for solver_name in solvers:
            n_iters = iters_by_solver[solver_name]
            for m in methods:
                curves0, init_ms = inits[m]
                tr = run_unified_solver(
                    solver_name, curves0, phi=phi, phi_k=phi_k, start=start_np,
                    B=B, n_iters=n_iters, device=device, arclen_weights=arclen_weights,
                )
                for k_step, it in enumerate(tr.iters):
                    c_k = tr.curves[k_step]
                    ea = ergodic_arclen_batch(c_k, phi_k, k_idx, Lambda)
                    ep = ergodic_param_batch(c_k, phi_k, k_idx, Lambda)
                    trace_rows.append({
                        "shape": name,
                        "solver": solver_name,
                        "method": m,
                        "iter": int(it),
                        "solver_ms_interp": round(float(tr.times_ms[k_step]), 2),
                        "total_ms_interp": round(float(init_ms + tr.times_ms[k_step]), 2),
                        "e_arclen_mean": round(float(ea.mean()), 5),
                        "e_arclen_best": round(float(ea.min()), 5),
                        "e_param_mean": round(float(ep.mean()), 5),
                    })

                ea_f = ergodic_arclen_batch(tr.final_curves, phi_k, k_idx, Lambda)
                ep_f = ergodic_param_batch(tr.final_curves, phi_k, k_idx, Lambda)
                h_f = hellinger_kde_batch(tr.final_curves, phi)
                sm_f = smoothness_batch(tr.final_curves)
                pl_f = path_length_batch(tr.final_curves)
                ood_f = out_of_domain_frac_batch(tr.final_curves)
                st_err = np.linalg.norm(tr.final_curves[:, 0, :] - start_np[None, :], axis=-1)
                _record_within(f"solver:{solver_name}:{m}", name, ep_f, ea_f)

                final_rows.append({
                    "shape": name,
                    "solver": solver_name,
                    "beta": tr.beta,
                    "solver_arclen": int(tr.arclen_weights),
                    "method": m,
                    "n_iters": n_iters,
                    "init_ms": round(init_ms, 2),
                    "solver_ms": round(tr.total_ms, 2),
                    "total_ms": round(init_ms + tr.total_ms, 2),
                    "e_arclen_mean": round(float(ea_f.mean()), 5),
                    "e_arclen_std": round(float(ea_f.std()), 5),
                    "e_arclen_best": round(float(ea_f.min()), 5),
                    "e_arclen_p90": round(float(np.percentile(ea_f, 90)), 5),
                    "e_arclen_max": round(float(ea_f.max()), 5),
                    "e_param_mean": round(float(ep_f.mean()), 5),
                    "hellinger_mean": round(float(h_f.mean()), 5),
                    "smooth_mean": round(float(sm_f.mean()), 5),
                    "init_len_mean": round(init_lens[m], 4),
                    "init_len_proj_mean": round(init_lens_proj[m], 4),
                    "init_hash": init_hashes[m],
                    "path_len_mean": round(float(pl_f.mean()), 4),
                    "ref_opt_e_arclen": round(ref_opt_per_shape[name], 5),
                    "out_of_domain_frac": round(float(ood_f.mean()), 5),
                    "start_err_mean": round(float(st_err.mean()), 5),
                })
        print(f"[static] finished shape {s_idx + 1}/{len(shapes)}: {name}", flush=True)

    with (out_dir / "static_final.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(final_rows[0].keys()))
        w.writeheader()
        w.writerows(final_rows)
    with (out_dir / "static_traces.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(trace_rows[0].keys()))
        w.writeheader()
        w.writerows(trace_rows)
    with (out_dir / "metric_integrity_within_shape.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(within_metric_rows[0].keys()))
        w.writeheader()
        w.writerows(within_metric_rows)

    # Aggregate within-shape Spearman across shapes (bootstrap 95% CI, no Simpson's paradox)
    metric_report: list[dict[str, Any]] = []
    for src in sorted({r["source"] for r in within_metric_rows}):
        sub = [r for r in within_metric_rows if r["source"] == src]
        rhos = [r["spearman_rho"] for r in sub if not math.isnan(r["spearman_rho"])]
        regrets = [r["selection_regret"] for r in sub if not math.isnan(r["selection_regret"])]
        lo, hi = _bootstrap_ci(rhos)
        r_lo, r_hi = _bootstrap_ci(regrets)
        metric_report.append({
            "source": src,
            "n_shapes": len(sub),
            "n_cand": sub[0]["n_cand"],
            "rho_mean": round(statistics.mean(rhos), 4) if rhos else float("nan"),
            "rho_ci_lo": round(lo, 4),
            "rho_ci_hi": round(hi, 4),
            "regret_mean": round(statistics.mean(regrets), 4) if regrets else float("nan"),
            "regret_ci_lo": round(r_lo, 4),
            "regret_ci_hi": round(r_hi, 4),
            "median_rel_gap": round(statistics.median(r["median_rel_gap"] for r in sub), 4),
            "median_ratio": round(statistics.median(r["median_arclen_over_param"] for r in sub), 3),
            "e_param_mean": round(statistics.mean(r["e_param_mean"] for r in sub), 4),
            "e_arclen_mean": round(statistics.mean(r["e_arclen_mean"] for r in sub), 4),
        })

    # Per-shape best across all methods & solvers as an internal reference (clearly labelled relative)
    best_per_shape: dict[str, float] = {}
    for r in final_rows:
        best_per_shape[r["shape"]] = min(best_per_shape.get(r["shape"], float("inf")), r["e_arclen_best"])

    summary_by_sm: list[dict[str, Any]] = []
    for solver_name in solvers:
        for m in methods:
            sub = [r for r in final_rows if r["solver"] == solver_name and r["method"] == m]
            eas = [r["e_arclen_mean"] for r in sub]
            eps = [r["e_param_mean"] for r in sub]
            stds = [r["e_arclen_std"] for r in sub]
            gt_2x_ref_mean = [
                1.0 if r["e_arclen_mean"] > 2.0 * max(ref_opt_per_shape[r["shape"]], 1e-6) else 0.0
                for r in sub
            ]
            gt_2x_ref_best = [
                1.0 if r["e_arclen_best"] > 2.0 * max(ref_opt_per_shape[r["shape"]], 1e-6) else 0.0
                for r in sub
            ]
            gt_2x_rel = [
                1.0 if r["e_arclen_mean"] > 2.0 * max(best_per_shape[r["shape"]], 1e-6) else 0.0
                for r in sub
            ]
            summary_by_sm.append({
                "solver": solver_name,
                "beta": sub[0]["beta"],
                "solver_arclen": bool(sub[0]["solver_arclen"]),
                "method": m,
                "n_shapes": len(sub),
                "e_arclen_mean": round(statistics.mean(eas), 4),
                "e_arclen_med": round(statistics.median(eas), 4),
                "e_arclen_p90": round(_pctl(eas, 90), 4),
                "e_arclen_max": round(max(eas), 4),
                "e_param_mean": round(statistics.mean(eps), 4),
                "within_std": round(statistics.mean(stds), 4),
                "fail_mean_gt_2x_ref": round(statistics.mean(gt_2x_ref_mean), 3),
                "fail_best_gt_2x_ref": round(statistics.mean(gt_2x_ref_best), 3),
                "gt_2x_shape_best": round(statistics.mean(gt_2x_rel), 3),
                "hellinger_mean": round(statistics.mean(r["hellinger_mean"] for r in sub), 4),
                "init_len_mean": round(statistics.mean(r["init_len_mean"] for r in sub), 2),
                "init_len_proj_mean": round(statistics.mean(r["init_len_proj_mean"] for r in sub), 2),
                "path_len_mean": round(statistics.mean(r["path_len_mean"] for r in sub), 2),
                "out_of_domain_frac": round(statistics.mean(r["out_of_domain_frac"] for r in sub), 4),
                "init_ms": round(statistics.mean(r["init_ms"] for r in sub), 1),
                "solver_ms": round(statistics.mean(r["solver_ms"] for r in sub), 1),
                "total_ms": round(statistics.mean(r["total_ms"] for r in sub), 1),
            })

    # Plot convergence curves (iterations and linearly interpolated total wall-clock)
    n_sol = len(solvers)
    fig, axes = plt.subplots(2, n_sol, figsize=(5.2 * n_sol, 7.6), facecolor="white")
    if n_sol == 1:
        axes = np.array([[axes[0]], [axes[1]]])
    for j, solver_name in enumerate(solvers):
        for row_i, x_key in enumerate(("iter", "total_ms_interp")):
            ax = axes[row_i, j]
            ax.set_facecolor("white")
            ax.grid(True, alpha=0.2, color="#888888")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("bottom", "left"):
                ax.spines[sp].set_color("#CCCCCC")
            for m in methods:
                sub = [r for r in trace_rows if r["solver"] == solver_name and r["method"] == m]
                by_it: dict[int, list[dict]] = {}
                for r in sub:
                    by_it.setdefault(r["iter"], []).append(r)
                its = sorted(by_it)
                xs = [statistics.mean(r[x_key] for r in by_it[it]) for it in its]
                ys = [statistics.mean(r["e_arclen_mean"] for r in by_it[it]) for it in its]
                ax.plot(xs, ys, lw=2.1, color=METHOD_COLORS.get(m, "#333333"), label=METHOD_LABELS.get(m, m))
            ax.set_yscale("log")
            b_lbl = CANONICAL_BETA[solver_name]
            if row_i == 0:
                ax.set_title(f"{solver_name.upper()} (beta={b_lbl:g}) — E_arclen vs. Iterations", color="#1A1A2E", fontsize=10.5)
                ax.set_xlabel("Solver Iterations", color="#1A1A2E")
            else:
                ax.set_title(f"{solver_name.upper()} — E_arclen vs. Total Time ({device.upper()}, lin. interp.)", color="#1A1A2E", fontsize=9.8)
                ax.set_xlabel("Init + Solver Time (ms, linearly interpolated)", color="#1A1A2E")
            if j == 0:
                ax.set_ylabel("Mean E_arclen (log, lower is better)", color="#1A1A2E")
            if row_i == 0 and j == n_sol - 1:
                ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "phase1_multisolver_convergence.png", dpi=160, facecolor="white")
    plt.close(fig)

    cfg_str = (
        f"n_shapes={n_shapes}, n_cand={n_candidates}, cfm_steps={cfm_steps}, unet={unet_model}, "
        f"walk_len={walk_len}, arclen_weights(tsvec/adam)={arclen_weights} (sun=native LQR), "
        f"beta=(tsvec:{CANONICAL_BETA['tsvec']}, adam:{CANONICAL_BETA['adam']}), "
        f"iters={iters_by_solver}, ref_iters={ref_iters}, device={device}"
    )
    md = [
        f"# Phase 1.1 & 1.2: Within-Shape Metric Integrity & 3-Solver Init-Sensitivity",
        "",
        f"**Configuration:** `{cfg_str}`  ",
        "**Note:** Raw `selfsup` curves ignore `start` (`start_cond=False`); solver-refined curves enforce `start`.",
        "",
        "## 1.1 Within-Shape Metric Ranking & Selection Regret (`E_param` vs. `E_arclen`)",
        "",
        "| Source | N Shapes | N Cand | Mean Within-Shape rho | 95% CI (rho) | Selection Regret (E_arc) | 95% CI (Regret) | Median Rel Gap | Median E_arc/E_par | Mean E_param | Mean E_arclen |",
        "|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|",
    ]
    for mr in metric_report:
        md.append(
            f"| `{mr['source']}` | {mr['n_shapes']} | {mr['n_cand']} | {mr['rho_mean']:.4f} | "
            f"[{mr['rho_ci_lo']:.3f}, {mr['rho_ci_hi']:.3f}] | {mr['regret_mean']:.4f} | "
            f"[{mr['regret_ci_lo']:.3f}, {mr['regret_ci_hi']:.3f}] | {mr['median_rel_gap']:.4f} | "
            f"{mr['median_ratio']:.3f} | {mr['e_param_mean']:.4f} | {mr['e_arclen_mean']:.4f} |"
        )
    md.extend([
        "",
        f"## 1.2 Static Init-Sensitivity Across Solvers (Final `E_arclen` & `E_param`, Independent Ref `{REF_SOLVER}@{ref_iters}, beta={REF_BETA:g}` at `walk_len={DEFAULT_WALK_LEN}`)",
        "",
        "| Solver | arclen | Method | E_arc Mean | Med | p90 | Max | E_par Mean | Mean>2xRefBest | Best>2xRefBest | Hellinger | Init Len (raw/proj) | Final Len | OOD Frac | Init ms | Solver ms | Total ms |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ])
    for s in summary_by_sm:
        md.append(
            f"| `{s['solver']}` | `{s['solver_arclen']}` | `{s['method']}` | {s['e_arclen_mean']:.4f} | "
            f"{s['e_arclen_med']:.4f} | {s['e_arclen_p90']:.4f} | {s['e_arclen_max']:.4f} | "
            f"{s['e_param_mean']:.4f} | {100.0 * s['fail_mean_gt_2x_ref']:.1f}% | {100.0 * s['fail_best_gt_2x_ref']:.1f}% | "
            f"{s['hellinger_mean']:.4f} | {s['init_len_mean']:.2f} / {s['init_len_proj_mean']:.2f} | {s['path_len_mean']:.2f} | {s['out_of_domain_frac']:.4f} | "
            f"{s['init_ms']:.1f} | {s['solver_ms']:.1f} | {s['total_ms']:.1f} |"
        )
    (out_dir / "phase1_static_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"metric_report": metric_report, "static_summary": summary_by_sm}


# =============================================================================
# Section 1.3: Strictly Closed 2D Obstacle Topologies (Physical Radius + Wall Crossing)
# =============================================================================

def _make_gaussian_grid(centers: list[tuple[float, float, float, float]], res: int = 64) -> np.ndarray:
    g1 = np.linspace(0.0, 1.0, res, dtype=np.float64)
    gy, gx = np.meshgrid(g1, g1, indexing="ij")
    d = np.zeros((res, res), dtype=np.float64)
    for cx, cy, sig, w in centers:
        d += w * np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2.0 * sig * sig))
    return (d / max(d.max(), 1e-12)).astype(np.float32)


def _circle_wall(p0: tuple[float, float], p1: tuple[float, float], *, spacing: float = 0.05, radius: float = 0.065, margin: float = 0.01):
    """Build a tightly overlapping chain of circles with seam physical depth >= 0.04."""
    from obstacles import CircleObstacle

    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    dist = float(np.linalg.norm(b - a))
    n = max(2, int(math.ceil(dist / spacing)) + 1)
    pts = [a + (b - a) * t for t in np.linspace(0.0, 1.0, n)]
    return [CircleObstacle((float(p[0]), float(p[1])), radius=radius, margin=margin) for p in pts]


def build_hard_obstacle_scenarios() -> list[dict[str, Any]]:
    """Three strictly closed 2D obstacle barriers with explicit topological wall segments.

    Circle spacing is 0.05 with physical radius 0.065 (seam penetration = 0.040 >> 1e-3),
    and every wall has explicit polyline segments checked by ``wall_crossing_batch``.
    Note: Sun FM-Stein is omitted here because ``BatchedSunTorch`` does not yet forward obstacles.
    """
    from obstacles import CompositeObstacle

    scenarios = []
    # 1. narrow_gate: closed wall from y=0.00 to y=0.72 at x=0.50; single opening at y in [0.79, 0.96]
    gate_circles = _circle_wall((0.50, 0.00), (0.50, 0.72), spacing=0.05, radius=0.065, margin=0.01)
    phi_gate = _make_gaussian_grid([
        (0.22, 0.35, 0.08, 0.7),
        (0.78, 0.30, 0.09, 1.0),
        (0.78, 0.72, 0.08, 0.8),
    ])
    scenarios.append({
        "name": "narrow_gate",
        "description": "Closed vertical wall x=0.50, y in [0, 0.72]; single top passage y > 0.79",
        "obstacle": CompositeObstacle(gate_circles),
        "wall_segments": [((0.50, 0.00), (0.50, 0.72))],
        "phi": phi_gate,
        "start": np.array([0.18, 0.28], dtype=np.float32),
    })

    # 2. u_trap: closed concave pocket (x in [0.30, 0.46], y in [0.32, 0.72], open left)
    #    placed directly in front of start (0.22, 0.52) to catch straight rays toward the target mass
    utrap_circles = (
        _circle_wall((0.46, 0.32), (0.46, 0.72), spacing=0.05, radius=0.06, margin=0.01)
        + _circle_wall((0.30, 0.72), (0.46, 0.72), spacing=0.05, radius=0.06, margin=0.01)
        + _circle_wall((0.30, 0.32), (0.46, 0.32), spacing=0.05, radius=0.06, margin=0.01)
    )
    phi_utrap = _make_gaussian_grid([
        (0.76, 0.52, 0.10, 1.0),
        (0.70, 0.22, 0.08, 0.8),
        (0.70, 0.82, 0.08, 0.8),
    ])
    scenarios.append({
        "name": "u_trap",
        "description": "Closed U-shaped pocket (x in [0.30, 0.46], open left) facing start (0.22, 0.52) to block direct rays",
        "obstacle": CompositeObstacle(utrap_circles),
        "wall_segments": [
            ((0.46, 0.32), (0.46, 0.72)),
            ((0.30, 0.72), (0.46, 0.72)),
            ((0.30, 0.32), (0.46, 0.32)),
        ],
        "phi": phi_utrap,
        "start": np.array([0.22, 0.52], dtype=np.float32),
    })

    # 3. diagonal_barrier: closed diagonal barrier segment (both ends open to route around)
    diag_circles = _circle_wall((0.32, 0.68), (0.68, 0.32), spacing=0.05, radius=0.065, margin=0.01)
    phi_dual = _make_gaussian_grid([
        (0.22, 0.22, 0.09, 0.9),
        (0.78, 0.78, 0.09, 1.0),
        (0.25, 0.78, 0.07, 0.6),
    ])
    scenarios.append({
        "name": "diagonal_barrier",
        "description": "Closed diagonal wall (0.32,0.68)-(0.68,0.32) with open bypasses at both ends",
        "obstacle": CompositeObstacle(diag_circles),
        "wall_segments": [((0.32, 0.68), (0.68, 0.32))],
        "phi": phi_dual,
        "start": np.array([0.20, 0.20], dtype=np.float32),
    })
    return scenarios


def run_hard_obstacle_study(
    *,
    n_candidates: int,
    cfm_steps: int,
    unet_model: str,
    walk_len: float,
    solvers: list[str],
    n_iters: int,
    device: str,
    out_dir: Path,
    arclen_weights: bool = False,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = build_hard_obstacle_scenarios()
    B = bspline_basis(25, 128, 5)
    methods = ["random_walk", "linear", "linear_L35", "dit630", unet_model, "selfsup"]
    planners = {
        "dit630": load_2d_planner("dit630", steps=cfm_steps, device=device),
        unet_model: load_2d_planner(unet_model, steps=cfm_steps, device=device),
        "selfsup": load_2d_planner("selfsup", device=device),
    }

    rows: list[dict[str, Any]] = []
    plot_cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    for sc_idx, sc in enumerate(scenarios):
        sc_name = sc["name"]
        obs = sc["obstacle"]
        wall_segs = sc["wall_segments"]
        phi = sc["phi"]
        start_np = sc["start"]
        phi_k, k_idx, Lambda = compute_phi_k(phi, K=10)
        parts = sample_particles_from_grid(phi, 256, seed=500 + sc_idx, device=device)

        # Generate inits ONCE per scenario so tsvec and adam are strictly paired
        inits: dict[str, tuple[np.ndarray, float]] = {}
        for m_idx, m in enumerate(methods):
            rng = np.random.default_rng(700 + sc_idx * 13 + m_idx)
            inits[m] = _generate_init_curves(
                m, particles=parts, start=start_np, n_candidates=n_candidates,
                rng=rng, planners=planners, device=device, walk_len=walk_len,
                obstacle=obs, seed=800 + sc_idx * 13 + m_idx,
            )

        for solver_name in solvers:
            plot_cache[(sc_name, solver_name)] = {}
            for m in methods:
                curves0, init_ms = inits[m]
                tr = run_unified_solver(
                    solver_name, curves0, phi=phi, phi_k=phi_k, start=start_np,
                    B=B, n_iters=n_iters, device=device, obstacles=obs, w_obstacle=50000.0,
                    arclen_weights=arclen_weights,
                )
                ea = ergodic_arclen_batch(tr.final_curves, phi_k, k_idx, Lambda)
                max_pen_phys, viol_frac = obstacle_violation_batch(
                    tr.final_curves, obs, n_dense=512, use_physical_radius=True
                )
                crossed = wall_crossing_batch(tr.final_curves, wall_segs)
                ood_frac = out_of_domain_frac_batch(tr.final_curves)
                # Strict feasibility: physical radius pen <= 1e-3 AND zero wall-segment crossings
                feas_mask = (max_pen_phys <= 1e-3) & (~crossed)
                feas_ea = ea[feas_mask]
                plot_cache[(sc_name, solver_name)][m] = tr.final_curves

                rows.append({
                    "scenario": sc_name,
                    "solver": solver_name,
                    "beta": tr.beta,
                    "method": m,
                    "n_iters": n_iters,
                    "init_ms": round(init_ms, 1),
                    "solver_ms": round(tr.total_ms, 1),
                    "feasible_rate": round(float(feas_mask.mean()), 3),
                    "wall_cross_rate": round(float(crossed.mean()), 3),
                    "e_arclen_feas_mean": round(float(feas_ea.mean()), 4) if len(feas_ea) else float("nan"),
                    "e_arclen_feas_best": round(float(feas_ea.min()), 4) if len(feas_ea) else float("nan"),
                    "e_arclen_all_mean": round(float(ea.mean()), 4),
                    "max_pen_phys_mean": round(float(max_pen_phys.mean()), 5),
                    "viol_frac_mean": round(float(viol_frac.mean()), 4),
                    "out_of_domain_frac": round(float(ood_frac.mean()), 4),
                })
        print(f"[obstacles] finished scenario {sc_name}", flush=True)

    with (out_dir / "hard_obstacles.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Qualitative visualization showing both physical radius and inflated r_eff margin
    cmap = _white_inferno_cmap()
    plot_solver = "tsvec" if "tsvec" in solvers else solvers[0]
    show_methods = ["linear", "dit630", unet_model, "selfsup"]
    fig, axes = plt.subplots(len(scenarios), len(show_methods), figsize=(3.7 * len(show_methods), 3.6 * len(scenarios)), facecolor="white")
    for r_i, sc in enumerate(scenarios):
        sc_name = sc["name"]
        for c_i, m in enumerate(show_methods):
            ax = axes[r_i, c_i]
            ax.set_facecolor("white")
            ax.imshow(sc["phi"], origin="lower", extent=[0, 1, 0, 1], cmap=cmap, alpha=0.55)
            sc["obstacle"].draw(ax, zorder=2.0, show_margin=True)
            curves = plot_cache[(sc_name, plot_solver)][m]
            for k_c in range(curves.shape[0]):
                lw = 2.2 if k_c == 0 else 1.2
                al = 0.95 if k_c == 0 else 0.30
                ax.plot(curves[k_c, :, 0], curves[k_c, :, 1], color="#00C853", lw=lw, alpha=al, zorder=3.0)
            ax.scatter([sc["start"][0]], [sc["start"][1]], color="#1565C0", s=45, zorder=4.0, edgecolors="white", lw=0.8)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#CCCCCC")
            rec = next(r for r in rows if r["scenario"] == sc_name and r["solver"] == plot_solver and r["method"] == m)
            ef_str = "nan" if math.isnan(rec["e_arclen_feas_mean"]) else f"{rec['e_arclen_feas_mean']:.2f}"
            title = f"{METHOD_LABELS.get(m, m)}\nfeas={100*rec['feasible_rate']:.0f}% | E_feas={ef_str}"
            if c_i == 0:
                ax.set_ylabel(sc_name, color="#1A1A2E", fontsize=10, fontweight="bold")
            ax.set_title(title, color="#1A1A2E", fontsize=9)
    fig.suptitle(f"Closed 2D Obstacle Barriers ({plot_solver.upper()}, beta={CANONICAL_BETA[plot_solver]:g}, {n_iters} iters, arclen={arclen_weights})", color="#1A1A2E", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "phase1_hard_obstacles.png", dpi=160, facecolor="white")
    plt.close(fig)

    md = [
        f"# Phase 1.3: Closed 2D Obstacle Barriers (n_iters={n_iters}, cfm_steps={cfm_steps}, arclen_weights={arclen_weights}, device={device})",
        "",
        "**Strict feasibility criterion:** physical radius penetration `<= 1e-3` on 512 dense arc-length samples AND zero topological wall-segment crossings.  ",
        "**Initializer obstacle handling:** `linear` uses obstacle-reflecting `wo.ray_init_fn`; `dit630`/`unet` use guided ODE + polish; `selfsup` uses 250-step obstacle polish; `random_walk` has no obstacle preprocessing.  ",
        "**Note:** Sun FM-Stein is omitted here (`BatchedSunTorch` does not yet expose obstacle terms).",
        "",
        "| Scenario | Solver | Method | Feasible Rate | Wall Cross Rate | E_arc (Feasible Mean) | E_arc (Feasible Best) | E_arc (All Mean) | Max Phys Pen | OOD Frac |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        fm = "N/A" if math.isnan(r["e_arclen_feas_mean"]) else f"{r['e_arclen_feas_mean']:.4f}"
        fb = "N/A" if math.isnan(r["e_arclen_feas_best"]) else f"{r['e_arclen_feas_best']:.4f}"
        md.append(
            f"| `{r['scenario']}` | `{r['solver']}` | `{r['method']}` | {100.0 * r['feasible_rate']:.1f}% | "
            f"{100.0 * r['wall_cross_rate']:.1f}% | {fm} | {fb} | {r['e_arclen_all_mean']:.4f} | "
            f"{r['max_pen_phys_mean']:.4f} | {r['out_of_domain_frac']:.4f} |"
        )
    (out_dir / "phase1_obstacles_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return rows


# =============================================================================
# Section 1.4: Stratified Active-Sensing debt_density OOD Check with Reference
# =============================================================================

def run_debt_density_ood_study(
    *,
    db_path: Path,
    n_cases_per_round: int,
    n_candidates: int,
    cfm_steps: int,
    unet_model: str,
    ref_iters: int,
    device: str,
    out_dir: Path,
    walk_len: float = DEFAULT_WALK_LEN,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not db_path.exists():
        print(f"[ood] DB not found: {db_path}", flush=True)
        return []

    conn = sqlite3.connect(str(db_path))
    samples_by_round: dict[int, list[tuple[str, str, np.ndarray, np.ndarray]]] = {}
    sample_rng = np.random.default_rng(42)
    for rnd in range(5):
        # Fixed-seed random stratified sampling across distinct shapes (avoiding alphabetical bias)
        q = (
            "SELECT r.shape, r.kernel, rd.start_x, rd.start_y, rd.phi "
            "FROM runs r JOIN rounds rd ON r.id = rd.run_id "
            "WHERE rd.round = ? AND rd.phi IS NOT NULL AND r.method = 'lintsvec' "
            "ORDER BY r.variant ASC, r.shape ASC, r.kernel ASC"
        )
        recs = conn.execute(q, (rnd,)).fetchall()
        perm = sample_rng.permutation(len(recs)) if recs else []
        shuffled = [recs[int(i)] for i in perm]
        picked, seen_shapes = [], set()
        for row in shuffled:
            if row[0] not in seen_shapes:
                seen_shapes.add(row[0])
                picked.append(row)
                if len(picked) >= n_cases_per_round:
                    break
        if len(picked) < n_cases_per_round:
            for row in shuffled:
                if row not in picked:
                    picked.append(row)
                    if len(picked) >= n_cases_per_round:
                        break
        lst = []
        for shape, kernel, sx, sy, blob in picked:
            arr = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
            R = int(round(math.sqrt(arr.size)))
            phi = arr.reshape(R, R)
            mx = float(phi.max())
            if mx > 0:
                phi = phi / mx
            lst.append((str(shape), str(kernel), np.array([float(sx), float(sy)], dtype=np.float32), phi))
        samples_by_round[rnd] = lst
    conn.close()

    # Check round-0 pairwise phi diversity (guards against GP-prior pseudo-replication)
    r0_phis = [p for _, _, _, p in samples_by_round.get(0, [])]
    r0_pairwise_rms = 0.0
    if len(r0_phis) >= 2:
        dists = [
            float(np.sqrt(np.mean((r0_phis[i] - r0_phis[j]) ** 2)))
            for i in range(len(r0_phis))
            for j in range(i + 1, len(r0_phis))
        ]
        r0_pairwise_rms = float(statistics.mean(dists))

    static_shapes = load_holdout_shapes(n_cases_per_round)
    static_starts = default_holdout_starts(static_shapes, seed=42)
    B = bspline_basis(25, 128, 5)

    planners = {
        "dit630": load_2d_planner("dit630", steps=cfm_steps, device=device),
        unet_model: load_2d_planner(unet_model, steps=cfm_steps, device=device),
        "selfsup": load_2d_planner("selfsup", device=device),
    }

    all_groups: list[tuple[int, str, list[tuple[str, np.ndarray, np.ndarray]]]] = [
        (-1, "static_holdout", [(n, static_starts[n], p) for n, p in static_shapes])
    ]
    for rnd in range(5):
        all_groups.append((rnd, f"as_round_{rnd}", [(f"{sh}_{kn}", st, p) for sh, kn, st, p in samples_by_round[rnd]]))

    # Compute per-target solver reference (multi-start REF_SOLVER at canonical walk_len) to control for
    # target difficulty; record both best-of-k and mean so comparisons are strictly like-with-like.
    ref_h_best: dict[tuple[int, int], float] = {}
    ref_h_mean: dict[tuple[int, int], float] = {}
    ref_ea_best: dict[tuple[int, int], float] = {}
    ref_ea_mean: dict[tuple[int, int], float] = {}
    n_ref_cands = max(8, n_candidates)
    for rnd, label, cases in all_groups:
        for idx, (cid, st, phi) in enumerate(cases):
            phi_k, k_idx, Lambda = compute_phi_k(phi, K=10)
            rays = make_linear_rays(st, n_ref_cands, 128, walk_len=walk_len)
            tr = run_unified_solver(
                REF_SOLVER, rays, phi=phi, phi_k=phi_k, start=st, B=B,
                n_iters=ref_iters, device=device, arclen_weights=True, beta=REF_BETA,
            )
            rh = hellinger_kde_batch(tr.final_curves, phi)
            rea = ergodic_arclen_batch(tr.final_curves, phi_k, k_idx, Lambda)
            ref_h_best[(rnd, idx)] = float(rh.min())
            ref_h_mean[(rnd, idx)] = float(rh.mean())
            ref_ea_best[(rnd, idx)] = float(rea.min())
            ref_ea_mean[(rnd, idx)] = float(rea.mean())
        print(f"[ood] reference computed for {label} ({len(cases)} cases)", flush=True)

    rows: list[dict[str, Any]] = []
    for m in ("dit630", unet_model, "selfsup"):
        for rnd, label, cases in all_groups:
            if not cases:
                continue
            hs_mean, hs_best, h_gaps_best, h_gaps_mean = [], [], [], []
            eas_mean, eas_best, ea_gaps_best, ea_gaps_mean, st_errs = [], [], [], [], []
            for idx, (cid, st, phi) in enumerate(cases):
                phi_k, k_idx, Lambda = compute_phi_k(phi, K=10)
                parts = sample_particles_from_grid(phi, 256, seed=900 + idx, device=device)
                curves, _ = _generate_init_curves(
                    m, particles=parts, start=st, n_candidates=n_candidates,
                    rng=np.random.default_rng(idx), planners=planners, device=device, seed=900 + idx,
                )
                hv_arr = hellinger_kde_batch(curves, phi)
                eav_arr = ergodic_arclen_batch(curves, phi_k, k_idx, Lambda)
                hv_m, hv_b = float(hv_arr.mean()), float(hv_arr.min())
                eav_m, eav_b = float(eav_arr.mean()), float(eav_arr.min())
                hs_mean.append(hv_m)
                hs_best.append(hv_b)
                h_gaps_best.append(hv_b - ref_h_best[(rnd, idx)])
                h_gaps_mean.append(hv_m - ref_h_mean[(rnd, idx)])
                eas_mean.append(eav_m)
                eas_best.append(eav_b)
                ea_gaps_best.append(eav_b - ref_ea_best[(rnd, idx)])
                ea_gaps_mean.append(eav_m - ref_ea_mean[(rnd, idx)])
                st_errs.append(float(np.linalg.norm(curves[:, 0, :] - st[None, :], axis=-1).mean()))
            hb_lo, hb_hi = _bootstrap_ci(h_gaps_best)
            eab_lo, eab_hi = _bootstrap_ci(ea_gaps_best)
            rows.append({
                "model": m,
                "round": rnd,
                "split_label": label,
                "n_cases": len(cases),
                "hellinger_mean": round(statistics.mean(hs_mean), 4),
                "hellinger_best": round(statistics.mean(hs_best), 4),
                "ref_hellinger_best": round(statistics.mean(ref_h_best[(rnd, i)] for i in range(len(cases))), 4),
                "hellinger_best_gap_vs_ref": round(statistics.mean(h_gaps_best), 4),
                "h_gap_ci_lo": round(hb_lo, 4),
                "h_gap_ci_hi": round(hb_hi, 4),
                "hellinger_mean_gap_vs_ref": round(statistics.mean(h_gaps_mean), 4),
                "e_arclen_mean": round(statistics.mean(eas_mean), 4),
                "e_arclen_best": round(statistics.mean(eas_best), 4),
                "ref_e_arclen_best": round(statistics.mean(ref_ea_best[(rnd, i)] for i in range(len(cases))), 4),
                "e_arclen_best_gap_vs_ref": round(statistics.mean(ea_gaps_best), 4),
                "ea_gap_ci_lo": round(eab_lo, 4),
                "ea_gap_ci_hi": round(eab_hi, 4),
                "e_arclen_mean_gap_vs_ref": round(statistics.mean(ea_gaps_mean), 4),
                "start_err_mean": round(statistics.mean(st_errs), 4),
            })
        print(f"[ood] finished model {m}", flush=True)

    with (out_dir / "debt_density_ood.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = [
        f"# Phase 1.4: Stratified Active-Sensing `debt_density` OOD Check (n={n_cases_per_round}/round, cfm_steps={cfm_steps}, ref={REF_SOLVER}@{ref_iters}, ref_beta={REF_BETA:g}, walk_len={walk_len}, device={device})",
        "",
        f"Each round's targets are randomly stratified across distinct shapes (`seed=42`) and scored against a per-target multi-start `{REF_SOLVER}(arclen, beta={REF_BETA:g})` reference on the same `(phi, start)`. Round-0 mean pairwise `phi` RMS difference: `{r0_pairwise_rms:.4f}` (near zero indicates GP-prior pseudo-replication). Gaps compare **like with like** (`best-of-k` vs `ref best-of-k`, with `mean` vs `ref mean` also logged in CSV) for both Hellinger and `E_arclen`. Note `selfsup` ignores `start` (`start_err > 0`).",
        "",
        "| Model | Split | N | H_best | Ref H_best | H_best Gap (95% CI) | Ea_best | Ref Ea_best | Ea_best Gap (95% CI) | Start Err |",
        "|---|---|---:|---:|---:|---|---:|---:|---|---:|",
    ]
    for r in rows:
        md.append(
            f"| `{r['model']}` | `{r['split_label']}` | {r['n_cases']} | {r['hellinger_best']:.4f} | "
            f"{r['ref_hellinger_best']:.4f} | {r['hellinger_best_gap_vs_ref']:+.4f} [{r['h_gap_ci_lo']:+.3f}, {r['h_gap_ci_hi']:+.3f}] | "
            f"{r['e_arclen_best']:.4f} | {r['ref_e_arclen_best']:.4f} | "
            f"{r['e_arclen_best_gap_vs_ref']:+.4f} [{r['ea_gap_ci_lo']:+.2f}, {r['ea_gap_ci_hi']:+.2f}] | {r['start_err_mean']:.4f} |"
        )
    (out_dir / "phase1_ood_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 1 metric, init-sensitivity, obstacle, and OOD suite.")
    ap.add_argument("--sections", nargs="+", default=["static", "obstacles", "ood"], choices=["static", "obstacles", "ood"])
    ap.add_argument("--n_shapes", type=int, default=10)
    ap.add_argument("--n_cand", type=int, default=16)
    ap.add_argument("--cfm_steps", type=int, default=16)
    ap.add_argument("--unet_model", default="old500", choices=["old500", "unet630", "lm1300"])
    ap.add_argument("--walk_len", type=float, default=DEFAULT_WALK_LEN)
    ap.add_argument("--solvers", nargs="+", default=["tsvec", "adam", "sun"])
    ap.add_argument("--iters_tsvec", type=int, default=100)
    ap.add_argument("--iters_adam", type=int, default=200)
    ap.add_argument("--iters_sun", type=int, default=150)
    ap.add_argument("--ref_iters", type=int, default=1000,
                    help="Iterations for the independent per-shape multi-start reference (REF_SOLVER, arclen).")
    ap.add_argument("--iters_obs", type=int, default=150)
    ap.add_argument("--ood_cases", type=int, default=20)
    ap.add_argument("--ood_ref_iters", type=int, default=1000)
    ap.add_argument("--arclen_weights", action="store_true", help="Use arc-length-weighted c_k inside TSVEC/Adam solvers.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default=str(_THIS_DIR / "results" / "phase1_init_sensitivity"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if "static" in args.sections:
        run_static_and_metric_study(
            n_shapes=args.n_shapes,
            n_candidates=args.n_cand,
            cfm_steps=args.cfm_steps,
            unet_model=args.unet_model,
            walk_len=args.walk_len,
            solvers=args.solvers,
            iters_by_solver={"tsvec": args.iters_tsvec, "adam": args.iters_adam, "sun": args.iters_sun},
            ref_iters=args.ref_iters,
            device=args.device,
            out_dir=out_dir,
            arclen_weights=args.arclen_weights,
        )
    if "obstacles" in args.sections:
        obs_solvers = [s for s in args.solvers if s in ("tsvec", "adam")] or ["tsvec", "adam"]
        run_hard_obstacle_study(
            n_candidates=args.n_cand,
            cfm_steps=args.cfm_steps,
            unet_model=args.unet_model,
            walk_len=args.walk_len,
            solvers=obs_solvers,
            n_iters=args.iters_obs,
            device=args.device,
            out_dir=out_dir,
            arclen_weights=args.arclen_weights,
        )
    if "ood" in args.sections:
        db = _EVAL_DIR / "plots" / "exploration_comparison_budget5" / "exploration_comparison_budget5.db"
        run_debt_density_ood_study(
            db_path=db,
            n_cases_per_round=args.ood_cases,
            n_candidates=args.n_cand,
            cfm_steps=args.cfm_steps,
            unet_model=args.unet_model,
            ref_iters=args.ood_ref_iters,
            device=args.device,
            out_dir=out_dir,
            walk_len=DEFAULT_WALK_LEN,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
