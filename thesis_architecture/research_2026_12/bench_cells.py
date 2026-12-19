"""W0b: time one representative cell of every planned experiment type (measured, not distributed).

Cells (each runs in its own subprocess with a hard wall-clock limit, so a hanging cell cannot
block the benchmark; rows are appended to the cell CSV as soon as they are measured):

  infer        network inference latency (old500, dit630, unet630, selfsup) after warm-up,
               CUDA-synchronised, for 1 and 16 candidates; checkpoint load time; peak GPU MB.
  solver       one target, 16 billiard-ray inits: Adam-SVGD (beta=100) at 25/100/300/1000 it,
               TSVEC (beta=1) and Sun FM-Stein at short budgets. Every budget is a separate,
               synchronised call (``run_unified_solver(...).total_ms``), never a share of a total.
  mission_rbf  one active-sensing mission (1 shape, few rounds) per method through
  mission_ak   ``sample_annealed_mission.run_mission`` with the RBF / Attentive-Kernel belief,
               reusing the Phase-2 pilot adapters; per-round stage times from the mission ``diag``.

Only reads checkpoints and the validation shapes; writes exclusively into a fresh
``<out_root>/run_<timestamp>/`` folder plus the summary copy ``<out_root>/bench_cells.csv``.

Example:
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/bench_cells.py
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/bench_cells.py --cells infer --quick
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

_THIS = Path(__file__).resolve()
REPO_ROOT = _THIS.parents[2]
ARCH_DIR = REPO_ROOT / "thesis_architecture"
EVAL_DIR = ARCH_DIR / "evaluation_full_matrix"
PHASE01_DIR = EVAL_DIR / "phase01_multisolver"
DEFAULT_OUT = REPO_ROOT / "Kontext" / "2026-12-19_autonome_forschung" / "bench"

#: Hard wall-clock limit per cell subprocess (seconds).
CELL_LIMITS: dict[str, int] = {
    "infer": 300,
    "solver": 420,
    "mission_rbf": 360,
    "mission_ak": 540,
}

FIELDS = [
    "cell", "variant", "seconds", "seconds_min", "seconds_max", "n_repeats",
    "gpu_peak_mb", "device", "status", "notes",
]


# ---------------------------------------------------------------------------
# helpers shared by the cells
# ---------------------------------------------------------------------------

def _setup_paths() -> None:
    for p in (PHASE01_DIR, EVAL_DIR, ARCH_DIR / "exploration", ARCH_DIR,
              ARCH_DIR / "ergodic_dataset_generator", REPO_ROOT / "bsplinax-main"):
        sp = str(p)
        if p.is_dir() and sp not in sys.path:
            sys.path.insert(0, sp)


def _sync(device: str) -> None:
    import torch
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_peak(device: str) -> None:
    import torch
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def _peak_mb(device: str) -> float:
    import torch
    if device.startswith("cuda") and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return float("nan")


class _RowWriter:
    """Append-only CSV writer that flushes every row (partial results survive a timeout)."""

    def __init__(self, path: Path, device: str):
        self.path = path
        self.device = device
        new = not path.exists()
        self.fh = path.open("a", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.fh, fieldnames=FIELDS)
        if new:
            self.w.writeheader()

    def add(self, cell: str, variant: str, times_s: list[float], gpu_mb: float,
            notes: dict | str = "", status: str = "ok") -> None:
        row = {
            "cell": cell,
            "variant": variant,
            "seconds": round(statistics.median(times_s), 5) if times_s else "",
            "seconds_min": round(min(times_s), 5) if times_s else "",
            "seconds_max": round(max(times_s), 5) if times_s else "",
            "n_repeats": len(times_s),
            "gpu_peak_mb": gpu_mb,
            "device": self.device,
            "status": status,
            "notes": json.dumps(notes, separators=(",", ":")) if isinstance(notes, dict) else notes,
        }
        self.w.writerow(row)
        self.fh.flush()
        print(f"[bench] {cell:12s} {variant:40s} median={row['seconds']} s  n={len(times_s)}  "
              f"gpu={gpu_mb} MB", flush=True)

    def close(self) -> None:
        self.fh.close()


def _timed(fn, device: str) -> float:
    _sync(device)
    t0 = time.perf_counter()
    fn()
    _sync(device)
    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# cells
# ---------------------------------------------------------------------------

def cell_infer(rw: _RowWriter, device: str, quick: bool, models: list[str]) -> None:
    import torch
    from model_registry import load_2d_planner, load_holdout_shapes, sample_particles_from_grid

    _, phi = load_holdout_shapes(1, resolution=64)[0]
    start = torch.tensor([0.5, 0.5], dtype=torch.float32, device=device)
    n_rep = 2 if quick else 5
    for name in models:
        _reset_peak(device)
        t0 = time.perf_counter()
        planner = load_2d_planner(name, steps=16, device=device)
        _sync(device)
        t_load = time.perf_counter() - t0
        rw.add("infer", f"{name}/load_checkpoint", [t_load], _peak_mb(device))
        parts = sample_particles_from_grid(phi, 256, seed=0, device=device)
        for n_cand in (1, 16):
            call = lambda: planner.plan(parts, n_candidates=n_cand, start=start)
            with torch.no_grad():
                for _ in range(2):  # warm-up (cuDNN autotune, allocator)
                    call()
                _reset_peak(device)
                ts = [_timed(call, device) for _ in range(n_rep)]
            steps = "1 (single forward)" if name == "selfsup" else 16
            rw.add("infer", f"{name}/plan_ncand{n_cand}", ts, _peak_mb(device),
                   {"ode_steps": steps, "cfg_weight": None if name == "selfsup" else 2.0, "n_particles": 256})
        del call, planner
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


def cell_solver(rw: _RowWriter, device: str, quick: bool) -> None:
    import numpy as np
    from model_registry import load_holdout_shapes, make_linear_rays
    from solver_adapters import bspline_basis, compute_phi_k, run_unified_solver

    name, phi = load_holdout_shapes(1, resolution=64)[0]
    phi_k, _, _ = compute_phi_k(phi, K=10)
    start = np.array([0.5, 0.5], dtype=np.float32)
    B = bspline_basis(25, 128, 5)
    n_cand = 16
    init = make_linear_rays(start, n_cand, 128)
    if quick:
        plan = [("adam", 25, False, 1), ("tsvec", 25, False, 1), ("sun", 25, False, 1)]
    else:
        plan = [
            ("adam", 25, False, 3), ("adam", 100, False, 3), ("adam", 300, False, 2),
            ("adam", 1000, False, 1), ("adam", 100, True, 2),
            ("tsvec", 25, False, 3), ("tsvec", 100, False, 2), ("tsvec", 300, False, 1),
            ("sun", 25, False, 3), ("sun", 60, False, 2), ("sun", 150, False, 1),
        ]
    warmed: set[str] = set()
    for solver, iters, arclen, reps in plan:
        common = dict(phi=phi, phi_k=phi_k, start=start, B=B, device=device, arclen_weights=arclen)
        if solver not in warmed:
            run_unified_solver(solver, init, n_iters=5, **common)
            warmed.add(solver)
        _reset_peak(device)
        ts = []
        for _ in range(reps):
            tr = run_unified_solver(solver, init, n_iters=iters, **common)
            ts.append(tr.total_ms / 1000.0)
            if not np.isfinite(tr.final_curves).all():
                raise ValueError("Non-finite solver output")
        tag = f"{solver}/it{iters}" + ("/arclen" if arclen else "")
        rw.add("solver", tag, ts, _peak_mb(device),
               {"n_candidates": n_cand, "beta": tr.beta, "shape": name, "record": True})

    import torch
    from model_registry import load_2d_planner, sample_particles_from_grid

    planner = load_2d_planner("dit630", steps=16, device=device)
    start_t = torch.as_tensor(start, device=device)

    def pipeline(solver, iters):
        with torch.no_grad():
            parts = sample_particles_from_grid(phi, 256, seed=0, device=device)
            cps = planner.plan(parts, n_candidates=1, start=start_t)
            curves = planner.render(cps).detach().cpu().numpy()
        basis = bspline_basis(25, curves.shape[1], 5)
        trace = run_unified_solver(solver, curves, n_iters=iters, phi=phi, phi_k=phi_k,
                                   start=start, B=basis, device=device, arclen_weights=False)
        if not np.isfinite(trace.final_curves).all():
            raise ValueError("Non-finite pipeline output")

    for solver, iters, arc, reps in plan:
        if arc or (iters != 25 and (solver != "adam" or iters == 300)):
            continue
        if iters == 25:
            pipeline(solver, 5)
        _reset_peak(device)
        ts = [_timed(lambda: pipeline(solver, iters), device) for _ in range(reps)]
        rw.add("pipeline", f"dit630+{solver}@{iters}", ts, _peak_mb(device),
               {"shape": name, "n_candidates": 1, "ode_steps": 16})


def cell_mission(rw: _RowWriter, device: str, quick: bool, kernel: str, n_rounds: int) -> None:
    import numpy as np
    import torch
    import sample_annealed_mission as sam
    from common.acquisition import kappa_schedule
    from metrics_explore_exploit import ExploreExploitErgodic
    from model_registry import load_2d_planner, load_holdout_shapes, make_linear_rays
    from run_exploration_comparison import Evaluator
    from run_phase2_pilot import _AdamBatchWrapper, _mission_args, _SunBatchWrapper
    from sample_annealed_mission_overview import lawnmower_round_fn
    from solver_adapters import bspline_basis
    from svgd_batched import BatchedTsvecSvgdTorch

    seg_budget, n_init, cfm_steps, seed = 5.0, 10, 16, 2000
    walk_len = max(6.1, 1.2 * seg_budget)
    sh_name, truth_np = load_holdout_shapes(1, resolution=96)[0]
    truth_t = torch.from_numpy(truth_np).float()
    B_np = bspline_basis(25, 128, 5)
    B32 = torch.from_numpy(B_np).to(device=device, dtype=torch.float32)
    ee = ExploreExploitErgodic(K=10, device=device)
    ev = Evaluator(truth_t, ee, device)
    kappas = [float(kappa_schedule(r, n_rounds, 1.0, 0.05)) for r in range(n_rounds)]

    _reset_peak(device)
    t0 = time.perf_counter()
    planners = {m: load_2d_planner(m, steps=cfm_steps, device=device) for m in ("dit630", "old500")}
    _sync(device)
    rw.add(f"mission_{kernel}", "load_planners(dit630,old500)", [time.perf_counter() - t0], _peak_mb(device))

    if quick:
        methods = [("lawn", "baseline", 0), ("dit630", "adam", 100)]
    else:
        methods = [
            ("lawn", "baseline", 0),
            ("linear", "adam", 100),
            ("dit630", "adam", 100),
            ("old500", "adam", 100),
            ("dit630", "tsvec", 40),
            ("linear", "sun", 60),
        ]

    def _one(method: str, solver: str, n_iters: int, rounds: int):
        args = _mission_args(kernel, device)
        bs = planner = init_fn = path_fn = target_fn = None
        start_pos = (0.06, 0.06) if method == "lawn" else (0.5, 0.5)
        if method == "lawn":
            path_fn = lawnmower_round_fn(float(seg_budget), rounds)
        else:
            if solver == "tsvec":
                bs = BatchedTsvecSvgdTorch(B_np, device=device, K=10, arclen_weights=True)
            elif solver == "adam":
                bs = _AdamBatchWrapper(B_np, device=device, arclen_weights=True)
            elif solver == "sun":
                bs = _SunBatchWrapper(B_np, device=device)
                target_fn = lambda ph: ph.detach().cpu().numpy().astype(np.float32)
            if method == "linear":
                init_fn = lambda r, st, ph: torch.from_numpy(
                    make_linear_rays(st.detach().cpu().numpy(), n_init, 128, walk_len=walk_len))
            else:
                planner = planners[method]
        diags: list[dict] = []
        lens: list[float] = []

        def _on_round(r, belief, segments, diag):
            driven = torch.cat(segments, dim=0)
            earlier = torch.cat(segments[:-1], dim=0) if len(segments) > 1 else None
            row, _, _ = ev.round_metrics(driven, segments[-1], earlier, belief, diag)
            diags.append({k: float(diag.get(k, 0.0) or 0.0)
                          for k in ("t_target", "t_init", "t_refine", "t_belief", "t_round")})
            lens.append(float(row["path_len"]))

        _sync(device)
        t_start = time.perf_counter()
        sam.run_mission(
            sh_name, truth_t.to(device), planner, bs, ee, B32, args, device,
            n_rounds=rounds, n_init=n_init, n_iters=n_iters, kappas=kappas[:rounds],
            start_pos=start_pos, seed=seed, cutoff=0.2, on_round=_on_round,
            path_fn=path_fn, init_fn=init_fn, target_fn=target_fn,
            seg_budget=seg_budget, select_arclen=True, select_prefix=True,
        )
        _sync(device)
        return time.perf_counter() - t_start, diags, lens

    # Warm-up: one single-round learned mission (CUDA kernels, GP code paths), not recorded.
    _one("dit630", "adam", 10, 1)

    for method, solver, n_iters in methods:
        _reset_peak(device)
        total, diags, lens = _one(method, solver, n_iters, n_rounds)
        if len(lens) != n_rounds or not np.isfinite(lens).all():
            raise ValueError("Incomplete mission")
        notes = {
            "shape": sh_name, "n_rounds": n_rounds, "seg_budget": seg_budget, "n_init": n_init,
            "n_iters": n_iters, "ak_fit_iters": 200 if kernel == "ak" else None,
            "t_round_per_round": [round(d["t_round"], 3) for d in diags],
            "t_belief_per_round": [round(d["t_belief"], 3) for d in diags],
            "t_init_sum": round(sum(d["t_init"] for d in diags), 3),
            "t_refine_sum": round(sum(d["t_refine"] for d in diags), 3),
            "path_len_final": round(lens[-1], 3) if lens else None,
        }
        rw.add(f"mission_{kernel}", f"{method}+{solver}@{n_iters}", [total], _peak_mb(device), notes)


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------

def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "unknown"


def _environment(device: str) -> dict:
    import torch
    env = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "disk_free_gb": {},
    }
    for drive in ("C:\\", "G:\\"):
        if os.path.exists(drive):
            env["disk_free_gb"][drive] = round(shutil.disk_usage(drive).free / 2**30, 1)
    return env


def run_child(args: argparse.Namespace) -> int:
    _setup_paths()
    import numpy as np
    import torch
    torch.manual_seed(2000)
    np.random.seed(2000)
    run_dir = Path(args.run_dir)
    rw = _RowWriter(run_dir / f"cell_{args.cell}.csv", args.device)
    try:
        if args.cell == "infer":
            cell_infer(rw, args.device, args.quick, args.models)
        elif args.cell == "solver":
            cell_solver(rw, args.device, args.quick)
        elif args.cell in ("mission_rbf", "mission_ak"):
            cell_mission(rw, args.device, args.quick, args.cell.split("_", 1)[1],
                         n_rounds=2 if args.quick else args.n_rounds)
        else:
            raise ValueError(args.cell)
    finally:
        rw.close()
    return 0


def run_parent(args: argparse.Namespace) -> int:
    deadline = time.monotonic() + 1140
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = out_root / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=False, exist_ok=False)  # never reuse an existing folder
    env = _environment(args.device)
    env["cells"] = args.cells
    env["quick"] = bool(args.quick)
    (run_dir / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    print(f"[bench] run dir {run_dir}  disk free {env['disk_free_gb']}", flush=True)

    status: dict[str, str] = {}
    for cell in args.cells:
        limit = min(CELL_LIMITS[cell], max(0, deadline - time.monotonic()))
        cmd = [sys.executable, str(_THIS), "--cell", cell, "--run_dir", str(run_dir),
               "--device", args.device, "--n_rounds", str(args.n_rounds), "--models", *args.models]
        if args.quick:
            cmd.append("--quick")
        t0 = time.perf_counter()
        try:
            rc = subprocess.run(cmd, timeout=limit).returncode
            status[cell] = "ok" if rc == 0 else f"exit_{rc}"
        except subprocess.TimeoutExpired:
            status[cell] = f"timeout_{limit}s"
        print(f"[bench] cell {cell}: {status[cell]} after {time.perf_counter() - t0:.1f} s", flush=True)

    rows: list[dict] = []
    for cell in args.cells:
        p = run_dir / f"cell_{cell}.csv"
        if p.exists():
            with p.open(encoding="utf-8") as fh:
                rows.extend(csv.DictReader(fh))
        if status[cell] != "ok":
            rows.append({"cell": cell, "variant": "CELL_STATUS", "status": status[cell],
                         "device": args.device, "n_repeats": 0})
    merged = run_dir / "bench_cells.csv"
    with merged.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    (run_dir / "cell_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    if (not args.quick and args.cells == list(CELL_LIMITS)
            and all(v == "ok" for v in status.values())
            and not any((out_root / f).exists() for f in ("bench_cells.csv", "bench_environment.json"))):
        shutil.copyfile(merged, out_root / "bench_cells.csv")
        shutil.copyfile(run_dir / "environment.json", out_root / "bench_environment.json")
    print(f"[bench] wrote {merged}", flush=True)
    return 0 if all(v == "ok" for v in status.values()) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Time representative compute cells (W0b).")
    ap.add_argument("--cells", nargs="+", default=list(CELL_LIMITS), choices=list(CELL_LIMITS))
    ap.add_argument("--models", nargs="+", default=["old500", "dit630", "unet630", "selfsup"])
    ap.add_argument("--n_rounds", type=int, default=4, help="Rounds per benchmark mission.")
    ap.add_argument("--quick", action="store_true",
                    help="Smoke test: fewest repeats/budgets; does not overwrite <out_root>/bench_cells.csv.")
    ap.add_argument("--device", default=None, help="Default: cuda if available, else cpu.")
    ap.add_argument("--out_root", default=str(DEFAULT_OUT))
    ap.add_argument("--cell", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--run_dir", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.device is None:
        import torch
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.cell:
        return run_child(args)
    return run_parent(args)


if __name__ == "__main__":
    sys.exit(main())
