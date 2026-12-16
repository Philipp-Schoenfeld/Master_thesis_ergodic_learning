"""Phase 2: Fair Multi-Solver Active-Sensing Pilot (Canonical Baselines + Equal-Distance Check).

Compares strictly the 3 frozen learned models (``dit630``, selected U-Net, ``selfsup``)
against canonical billiard-reflected ``linear`` rays (``linear_ray_path``, ``walk_len >= seg_budget``)
and the canonical ``lawn`` sweep (``workspace_obstacles.lawnmower_round_fn``) across
``tsvec`` (beta=1), ``adam`` (beta=100), and ``sun`` (native LQR objective).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_EVAL_DIR = _THIS_DIR.parent
_ARCH_DIR = _EVAL_DIR.parent
for _p in (
    str(_THIS_DIR),
    str(_EVAL_DIR),
    str(_ARCH_DIR / "exploration"),
    str(_ARCH_DIR),
    str(_ARCH_DIR / "ergodic_dataset_generator"),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from model_registry import (
    DEFAULT_WALK_LEN,
    METHOD_COLORS,
    METHOD_LABELS,
    default_holdout_starts,
    load_2d_planner,
    load_holdout_shapes,
    make_linear_rays,
)
from solver_adapters import bspline_basis


class _AdamBatchWrapper:
    """``bs.run`` adapter for ``AdamSvgd`` (beta=100, opt-in ``arclen_weights``)."""

    def __init__(self, B: np.ndarray, device: str, arclen_weights: bool = True):
        from common.adam_svgd import AdamSvgd
        from ergodic_energy_torch import W_SMOOTH

        self.B = np.asarray(B, dtype=np.float32)
        self.T, self.nxi = self.B.shape
        self.solver = AdamSvgd(
            B=self.B, K=10, device=device, w_smooth=W_SMOOTH, beta=100.0, lr=2e-3,
            arclen_weights=arclen_weights,
        )

    def run(self, init_curves, phi_k, start, seeds, n_iters, record=False):
        curves = np.asarray(init_curves, dtype=np.float64)
        C = curves.shape[0]
        rhs = curves.transpose(1, 0, 2).reshape(self.T, C * 2)
        P0 = np.linalg.lstsq(self.B.astype(np.float64), rhs, rcond=None)[0].reshape(
            self.nxi, C, 2
        ).transpose(1, 0, 2).astype(np.float32)
        phi_k = np.asarray(phi_k, dtype=np.float64)
        phi_k = phi_k[0] if phi_k.ndim == 2 else phi_k
        st = None if start is None else np.asarray(start, dtype=np.float64).reshape(-1, 2)[0]
        out = self.solver.run(P0, phi_k, n_iters=n_iters, record=record, start=st)
        log = out["log"].permute(1, 0, 2, 3) if record and out.get("log") is not None else None
        return dict(cps=log, final_cps=out["final"].detach().cpu().numpy().astype(np.float32), final_energy=None)


class _SunBatchWrapper:
    """``bs.run`` adapter for ``BatchedSunTorch`` (native PointMassLQR objective; no ``arclen_weights``)."""

    def __init__(self, B: np.ndarray, device: str):
        from svgd_batched import BatchedSunTorch

        self.sun = BatchedSunTorch(B, device=device)

    def run(self, init_curves, phi_grid, start, seeds, n_iters, record=False):
        C = np.asarray(init_curves).shape[0]
        phis = np.broadcast_to(np.asarray(phi_grid, dtype=np.float32)[None, :, :], (C,) + phi_grid.shape).copy()
        return self.sun.run(init_curves, phis, start, seeds, n_iters=n_iters, record=record)


def _mission_args(kernel: str, device: str) -> SimpleNamespace:
    import sample_annealed_mission as sam
    import variant_runner as vr

    base_args, _, _ = vr.build_strategy_args(sam.STRATEGY_NAME, device)
    args = SimpleNamespace(**vars(base_args))
    args.belief_kernel = kernel
    args.ak_fit_iters = 200
    args.np_ckpt = None
    return args


def _white_inferno():
    inf = plt.get_cmap("inferno")(np.linspace(0.0, 1.0, 256))
    n = 40
    ramp = np.linspace(0.0, 1.0, n)[:, None]
    inf[:n, :3] = (1.0 - ramp) * np.ones((n, 3)) + ramp * inf[:n, :3]
    return mcolors.LinearSegmentedColormap.from_list("white_inferno", inf)


def _save_phase2_panels(
    shapes: list[tuple[str, np.ndarray]],
    panel_paths: dict[tuple[str, str], np.ndarray],
    methods_order: list[str],
    title: str,
    save_path: Path,
) -> Path:
    """Save a holdout panel grid (driven paths per method over truth heatmap) in project style."""
    n = len(shapes)
    if n == 0:
        return save_path
    n_cols = min(5, n)
    n_rows = int(math.ceil(n / n_cols))
    cmap = _white_inferno()
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.3 * n_rows), facecolor="white", squeeze=False)
    for idx, (sh_name, truth_np) in enumerate(shapes):
        ax = axes[idx // n_cols][idx % n_cols]
        ax.set_facecolor("white")
        d = truth_np.astype(np.float32)
        if d.max() > 0:
            d = d / d.max()
        ax.imshow(d, extent=[0, 1, 0, 1], origin="lower", cmap=cmap, vmin=0, vmax=1, alpha=0.55, zorder=0)
        for m in methods_order:
            pts = panel_paths.get((sh_name, m))
            if pts is None or len(pts) < 2:
                continue
            color = METHOD_COLORS.get(m, "#444444")
            lw = 1.6 if m in ("dit630", "old500", "unet630", "selfsup") else 1.2
            ls = "--" if m == "linear" else "-"
            ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, ls=ls, alpha=0.85,
                    label=METHOD_LABELS.get(m, m) if idx == 0 else None, zorder=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_title(sh_name, fontsize=8, color="#1A1A2E", pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#ccc")
        ax.grid(True, alpha=0.2, lw=0.4, color="gray")
    for idx in range(n, n_rows * n_cols):
        axes[idx // n_cols][idx % n_cols].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(handles), 5), frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(title, fontsize=11, fontweight="bold", color="#1A1A2E", y=1.015)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return save_path


def _pilot_config_fingerprint(
    *,
    n_rounds: int,
    n_init: int,
    cfm_steps: int,
    unet_model: str,
    seg_budget: float,
    walk_len: float,
    solvers: list[str],
    iters_map: dict[str, int],
    arclen_weights: bool,
    device: str,
) -> str:
    payload = {
        "n_rounds": int(n_rounds),
        "n_init": int(n_init),
        "cfm_steps": int(cfm_steps),
        "unet_model": str(unet_model),
        "seg_budget": round(float(seg_budget), 6),
        "walk_len": round(float(walk_len), 6),
        "solvers": list(solvers),
        "iters_map": {s: int(iters_map[s]) for s in solvers},
        "arclen_weights": bool(arclen_weights),
        "device": str(device),
        # Schema 2: rows carry `select_prefix` (selection on the driven prefix). Checkpoints from
        # older code have a different row layout and must not be mixed into a resumed run.
        "checkpoint_schema": 2,
        "select_prefix": True,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def _progress_path(progress_dir: Path, kernel: str, sh_name: str, var: int) -> Path:
    safe_sh = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(sh_name))
    return progress_dir / f"{kernel}__{safe_sh}__v{var}.json"


def _load_progress_checkpoint(
    ckpt_path: Path,
    *,
    cfg_hash: str,
    kernel: str,
    sh_name: str,
    seed: int,
    default_start: np.ndarray,
    solvers: list[str],
    unet_model: str,
    n_rounds: int,
    var: int,
) -> dict[str, Any] | None:
    if not ckpt_path.exists():
        return None
    try:
        data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    expected_rows = 1 + len(solvers) * 4
    expected_rounds = expected_rows * n_rounds
    expected_start = [round(float(default_start[0]), 6), round(float(default_start[1]), 6)]
    if (
        data.get("config_hash") != cfg_hash
        or data.get("kernel") != kernel
        or data.get("shape") != sh_name
        or data.get("variant") != int(var)
        or data.get("seed") != int(seed)
        or data.get("default_start") != expected_start
        or len(data.get("rows", [])) != expected_rows
        or len(data.get("per_round_rows", [])) != expected_rounds
    ):
        return None
    if var == 0:
        expected_panels = {
            f"{s}||{m}" for s in solvers for m in ("linear", "dit630", unet_model, "selfsup")
        }
        panel_paths = data.get("panel_paths")
        if not isinstance(panel_paths, dict) or set(panel_paths.keys()) != expected_panels:
            return None
    return data


def _save_progress_checkpoint(ckpt_path: Path, payload: dict[str, Any]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(f".json.{os.getpid()}.tmp")  # unique per writer process
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, ckpt_path)


def run_pilot(
    *,
    n_shapes: int,
    n_variants: int,
    n_rounds: int,
    n_init: int,
    cfm_steps: int,
    unet_model: str,
    seg_budget: float,
    solvers: list[str],
    iters_map: dict[str, int],
    kernels: list[str],
    arclen_weights: bool,
    device: str,
    out_dir: Path,
    walk_len_override: float | None = None,
    resume: bool = False,
) -> Path:
    import sample_annealed_mission as sam
    import workspace_obstacles as wo
    from common.acquisition import kappa_schedule
    from metrics_explore_exploit import ExploreExploitErgodic
    from run_exploration_comparison import Evaluator
    from svgd_batched import BatchedTsvecSvgdTorch

    out_dir.mkdir(parents=True, exist_ok=True)
    progress_dir = out_dir / "_progress"
    shapes = load_holdout_shapes(n_shapes, resolution=96)
    starts = default_holdout_starts(shapes, seed=42)
    B_np = bspline_basis(25, 128, 5)
    B32 = torch.from_numpy(B_np).to(device=device, dtype=torch.float32)
    ee = ExploreExploitErgodic(K=10, device=device)
    kappas = [float(kappa_schedule(r, n_rounds, 1.0, 0.05)) for r in range(n_rounds)]
    walk_len = float(walk_len_override) if walk_len_override is not None else max(DEFAULT_WALK_LEN, float(seg_budget) * 1.2)
    cfg_hash = _pilot_config_fingerprint(
        n_rounds=n_rounds,
        n_init=n_init,
        cfm_steps=cfm_steps,
        unet_model=unet_model,
        seg_budget=seg_budget,
        walk_len=walk_len,
        solvers=solvers,
        iters_map=iters_map,
        arclen_weights=arclen_weights,
        device=device,
    )

    planners: dict[str, Any] | None = None
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()

    rows: list[dict[str, Any]] = []
    per_round_rows: list[dict[str, Any]] = []
    panel_store: dict[tuple[str, str], dict[tuple[str, str], np.ndarray]] = {}

    for kernel in kernels:
        for s_idx, (sh_name, truth_np) in enumerate(shapes):
            truth_t = torch.from_numpy(truth_np).float()
            ev = None
            for var in range(n_variants):
                seed = 2000 + s_idx * 31 + var
                default_start = starts[sh_name] if var == 0 else np.array([0.5, 0.5], dtype=np.float32)
                ckpt_path = _progress_path(progress_dir, kernel, sh_name, var)

                if resume:
                    cached = _load_progress_checkpoint(
                        ckpt_path,
                        cfg_hash=cfg_hash,
                        kernel=kernel,
                        sh_name=sh_name,
                        seed=seed,
                        default_start=default_start,
                        solvers=solvers,
                        unet_model=unet_model,
                        n_rounds=n_rounds,
                        var=var,
                    )
                    if cached is not None:
                        rows.extend(cached["rows"])
                        per_round_rows.extend(cached["per_round_rows"])
                        if var == 0:
                            for key_str, pts in cached.get("panel_paths", {}).items():
                                s_name, m_name = key_str.split("||", 1)
                                panel_store.setdefault((kernel, s_name), {})[(sh_name, m_name)] = np.asarray(
                                    pts, dtype=np.float32
                                )
                        print(f"[pilot] {kernel} {sh_name} var={var} resumed", flush=True)
                        continue

                if planners is None:
                    planners = {
                        "dit630": load_2d_planner("dit630", steps=cfm_steps, device=device),
                        unet_model: load_2d_planner(unet_model, steps=cfm_steps, device=device),
                        "selfsup": load_2d_planner("selfsup", device=device),
                    }
                if ev is None:
                    ev = Evaluator(truth_t, ee, device)

                cell_rows: list[dict[str, Any]] = []
                cell_round_rows: list[dict[str, Any]] = []
                cell_panels: dict[str, list[list[float]]] = {}

                def _run_cell(solver_name: str, method: str, n_iters: int):
                    args = _mission_args(kernel, device)
                    bs = None
                    target_fn = None
                    planner = None
                    init_fn = None
                    path_fn = None
                    start_pos = (0.06, 0.06) if method == "lawn" else default_start

                    if method == "lawn":
                        # No obstacles in this pilot: the workspace_obstacles wrapper would call
                        # detour_polyline(verts, None) and crash, so use the plain lane plan.
                        from sample_annealed_mission_overview import lawnmower_round_fn as plain_lawn
                        path_fn = plain_lawn(float(seg_budget), n_rounds)
                    else:
                        if solver_name == "tsvec":
                            bs = BatchedTsvecSvgdTorch(B_np, device=device, K=10, arclen_weights=arclen_weights)
                        elif solver_name == "adam":
                            bs = _AdamBatchWrapper(B_np, device=device, arclen_weights=arclen_weights)
                        elif solver_name == "sun":
                            bs = _SunBatchWrapper(B_np, device=device)
                            target_fn = lambda ph: ph.detach().cpu().numpy().astype(np.float32)
                        else:
                            raise ValueError(solver_name)

                        if method == "linear":
                            init_fn = lambda r, st, ph, wl=walk_len: torch.from_numpy(
                                make_linear_rays(st.detach().cpu().numpy(), n_init, 128, walk_len=wl)
                            )
                        else:
                            planner = planners[method]

                    round_records = []
                    def _on_round(r, belief, segments, diag):
                        driven = torch.cat(segments, dim=0)
                        earlier = torch.cat(segments[:-1], dim=0) if len(segments) > 1 else None
                        row, _, _ = ev.round_metrics(driven, segments[-1], earlier, belief, diag)
                        round_records.append(row)

                    t0 = time.perf_counter()
                    segs, _, _ = sam.run_mission(
                        sh_name, truth_t.to(device), planner, bs, ee, B32, args, device,
                        n_rounds=n_rounds, n_init=n_init, n_iters=n_iters, kappas=kappas,
                        start_pos=start_pos, seed=seed, cutoff=0.2, on_round=_on_round,
                        path_fn=path_fn, init_fn=init_fn, target_fn=target_fn,
                        seg_budget=seg_budget, select_arclen=arclen_weights,
                        select_prefix=True,
                    )
                    if use_cuda:
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                    total_s = time.perf_counter() - t0
                    if var == 0 and segs and solver_name != "baseline":
                        full_path = torch.cat(segs, dim=0).detach().cpu().numpy().astype(np.float32)
                        panel_store.setdefault((kernel, solver_name), {})[(sh_name, method)] = full_path
                        cell_panels[f"{solver_name}||{method}"] = np.round(full_path, 5).tolist()
                    for r_idx, rr in enumerate(round_records):
                        cell_round_rows.append({
                            "kernel": kernel,
                            "shape": sh_name,
                            "variant": var,
                            "solver": solver_name,
                            "solver_arclen": int(arclen_weights and solver_name in ("tsvec", "adam")),
                            "select_arclen": int(arclen_weights),
                            "select_prefix": 1,
                            "method": method,
                            "round": r_idx,
                            "path_len": round(float(rr["path_len"]), 4),
                            "seg_len": round(float(rr["seg_len"]), 4),
                            "E_truth": round(float(rr["E_truth"]), 4),
                            "belief_rmse": round(float(rr["belief_rmse"]), 4),
                            "swept06": round(float(rr["swept06"]), 4),
                            "t_init": round(float(rr.get("t_init", 0.0) or 0.0), 4),
                            "t_refine": round(float(rr.get("t_refine", 0.0) or 0.0), 4),
                            "t_round": round(float(rr.get("t_round", 0.0) or 0.0), 4),
                        })
                    final = round_records[-1]
                    cell_rows.append({
                        "kernel": kernel,
                        "shape": sh_name,
                        "variant": var,
                        "solver": solver_name,
                        "solver_arclen": int(arclen_weights and solver_name in ("tsvec", "adam")),
                        "select_arclen": int(arclen_weights),
                        "select_prefix": 1,
                        "method": method,
                        "n_iters": n_iters,
                        "E_truth": round(float(final["E_truth"]), 4),
                        "belief_rmse": round(float(final["belief_rmse"]), 4),
                        "swept06": round(float(final["swept06"]), 4),
                        "path_len": round(float(final["path_len"]), 3),
                        "target_total_len": round(float(seg_budget * n_rounds), 3),
                        "t_init_sum": round(sum(float(x.get("t_init", 0.0) or 0.0) for x in round_records), 3),
                        "t_refine_sum": round(sum(float(x.get("t_refine", 0.0) or 0.0) for x in round_records), 3),
                        "t_mission": round(total_s, 3),
                    })

                _run_cell("baseline", "lawn", 0)
                for solver_name in solvers:
                    for method in ("linear", "dit630", unet_model, "selfsup"):
                        _run_cell(solver_name, method, iters_map[solver_name])
                rows.extend(cell_rows)
                per_round_rows.extend(cell_round_rows)
                _save_progress_checkpoint(
                    ckpt_path,
                    {
                        "config_hash": cfg_hash,
                        "seed": int(seed),
                        "default_start": [round(float(default_start[0]), 6), round(float(default_start[1]), 6)],
                        "kernel": kernel,
                        "shape": sh_name,
                        "variant": int(var),
                        "rows": cell_rows,
                        "per_round_rows": cell_round_rows,
                        "panel_paths": cell_panels,
                    },
                )
                print(f"[pilot] {kernel} {sh_name} var={var} done", flush=True)

    csv_path = out_dir / "phase2_pilot.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    rounds_csv = out_dir / "phase2_pilot_rounds.csv"
    with rounds_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_round_rows[0].keys()))
        w.writeheader()
        w.writerows(per_round_rows)

    keys = sorted({(r["kernel"], r["solver"], r["method"]) for r in rows})
    expected_len = seg_budget * n_rounds
    warnings = []
    md = [
        f"# Phase 2 Active-Sensing Pilot ({n_shapes} shapes x {n_variants} vars, seg_budget_cap={seg_budget}, walk_len={walk_len:.1f}, cfm_steps={cfm_steps}, unet={unet_model}, arclen_tsvec_adam={arclen_weights}, select_arclen_all={arclen_weights}, select_prefix=True, sun=native_LQR)",
        "",
        "Note: `seg_budget` caps per-round driven length; methods shorter than `seg_budget * n_rounds` are flagged below so unequal-distance rows are never misread as equal-distance wins.",
        "",
        "| Kernel | Solver | Method | E_truth | belief_rmse | swept06 | Path Len | % of Cap | t_init (s) | t_refine (s) | t_mission (s) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, s, m in keys:
        sub = [r for r in rows if r["kernel"] == k and r["solver"] == s and r["method"] == m]
        plen = statistics.mean(r["path_len"] for r in sub)
        pct = 100.0 * plen / max(expected_len, 1e-6)
        if pct < 85.0:
            warnings.append(f"`{k}/{s}/{m}` drove only {plen:.2f} / {expected_len:.2f} ({pct:.1f}%)")
        md.append(
            f"| `{k}` | `{s}` | `{m}` | "
            f"{statistics.mean(r['E_truth'] for r in sub):.3f} | "
            f"{statistics.mean(r['belief_rmse'] for r in sub):.4f} | "
            f"{statistics.mean(r['swept06'] for r in sub):.3f} | "
            f"{plen:.2f} | {pct:.1f}% | "
            f"{statistics.mean(r['t_init_sum'] for r in sub):.2f} | "
            f"{statistics.mean(r['t_refine_sum'] for r in sub):.2f} | "
            f"{statistics.mean(r['t_mission'] for r in sub):.2f} |"
        )
    if warnings:
        md.extend(["", "**Equal-distance warnings (<85% of budget cap):**"] + [f"- {w}" for w in warnings])
    (out_dir / "phase2_pilot_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    panel_methods = ["linear", "dit630", unet_model, "selfsup"]
    for (k, s), pmap in sorted(panel_store.items()):
        _save_phase2_panels(
            shapes, pmap, panel_methods,
            title=f"Phase 2 Active Sensing Holdout ({k.upper()} / {s}, seg_budget={seg_budget}, walk_len={walk_len:.1f})",
            save_path=out_dir / f"phase2_holdout_panels_{k}_{s}.png",
        )
    return csv_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 2 fair multi-solver active-sensing pilot.")
    ap.add_argument("--n_shapes", type=int, default=5)
    ap.add_argument("--n_variants", type=int, default=2)
    ap.add_argument("--n_rounds", type=int, default=5)
    ap.add_argument("--n_init", type=int, default=10)
    ap.add_argument("--cfm_steps", type=int, default=16)
    ap.add_argument("--unet_model", default="old500", choices=["old500", "unet630", "lm1300"])
    ap.add_argument("--seg_budget", type=float, default=5.0)
    ap.add_argument("--walk_len", type=float, default=None,
                    help="Opt-in linear ray walk length override (default None = max(6.1, 1.2*seg_budget)).")
    ap.add_argument("--solvers", nargs="+", default=["tsvec", "adam", "sun"])
    ap.add_argument("--iters_tsvec", type=int, default=40)
    ap.add_argument("--iters_adam", type=int, default=100)
    ap.add_argument("--iters_sun", type=int, default=60)
    ap.add_argument("--kernels", nargs="+", default=["rbf", "ak"])
    ap.add_argument("--no_arclen", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="Resume from verified per-(kernel, shape, var) checkpoints in <out_dir>/_progress.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default=str(_THIS_DIR / "results" / "phase2_pilot"))
    args = ap.parse_args()

    run_pilot(
        n_shapes=args.n_shapes,
        n_variants=args.n_variants,
        n_rounds=args.n_rounds,
        n_init=args.n_init,
        cfm_steps=args.cfm_steps,
        unet_model=args.unet_model,
        seg_budget=args.seg_budget,
        solvers=args.solvers,
        iters_map={"tsvec": args.iters_tsvec, "adam": args.iters_adam, "sun": args.iters_sun},
        kernels=args.kernels,
        arclen_weights=not args.no_arclen,
        device=args.device,
        out_dir=Path(args.out_dir),
        walk_len_override=args.walk_len,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
