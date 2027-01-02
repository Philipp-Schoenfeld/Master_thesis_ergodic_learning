"""Part B confirmation runner (#175): T1 (HOLD60 stratified Adam + mix1), T2 (Sun on HOLD60),
T3 (multi-target batch throughput), and direct wall-clock calibration (`clock`).

Reuses `run_prior_quality`, `run_w6`, `tour_pool`, `hold60_shapes`, `rng_streams`, and `fingerprint`
without modifying any locked runner or W8 module.

Subcommands:
    clock   Direct warm startup and per-step wall-clock timing on the 12-shape stratified subset of
            HOLD60; writes `clock.csv` and `clock_summary.json` (equal-time step budgets fixed before
            seeing any T1/T2 errors).
    t1      HOLD60 (60 shapes x 2 starts) x 5 arms (dit630_c1, tours16, tsp_2opt, ray, mix1),
            N = 16, Adam up to 220 steps saving every 5 steps (0, 5, ..., 220).
    t2      HOLD60 (60 shapes x 1 start) x 5 arms, N = 16, Sun FM-Stein at 0, 25, 100 and the
            equal-time budgets derived from `clock_summary.json`.
    t3      Multi-target batch throughput benchmark for B in {1, 4, 16, 64}: batched GPU dit630_c1
            (N = 16 and N = 1) vs. 1-core and multi-core CPU tsp_2opt and tours16.

Run from the repository root:
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/run_part_b.py clock --exp_id partb_clock
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/run_part_b.py t1 --exp_id partb_t1_adam
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/run_part_b.py t2 --exp_id partb_t2_sun --clock_summary <path>
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/run_part_b.py t3 --exp_id partb_t3_batch
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import bench_cells, fingerprint, hold60_shapes, rng_streams  # noqa: E402
from research_2026_12 import run_prior_quality as rq  # noqa: E402
from research_2026_12 import run_w6, tour_pool  # noqa: E402
import solver_adapters as sa  # noqa: E402

ARMS = ("dit630_c1", "tours16", "tsp_2opt", "ray", "mix1")
T1_MAX_STEPS = 220
T1_STEP_GRID = tuple(range(5, T1_MAX_STEPS + 1, 5))
T2_REF_BUDGETS = (25, 100)
T3_BATCH_SIZES = (1, 4, 16, 64)
CLOCK_ADAM_BUDGETS = (25, 100, 200)
CLOCK_SUN_BUDGETS = (25, 100)
POOL_SIZE = 16
ODE_STEPS = 16
GLENS_GOOD_RATIO = 1.25
GLENS_DIST_THRESH = 0.15
GLENS_RESAMPLE_M = 64


def code_files() -> list[Path]:
    return [
        _HERE / "run_part_b.py",
        _HERE / "hold60_shapes.py",
        _HERE / "tour_pool.py",
        _HERE / "run_w6.py",
        _HERE / "run_prior_quality.py",
    ]


def dit630_checkpoint() -> dict[str, Path]:
    ck = rq.blind.checkpoint_files()
    return {"dit630": ck["dit630"]} if "dit630" in ck else {}


def pool_diversity(
    x: np.ndarray,
    coeffs,
    good_ratio: float = GLENS_GOOD_RATIO,
    dist_thresh: float = GLENS_DIST_THRESH,
) -> dict:
    """GLENS-style count of distinct good solutions in a candidate pool plus pool spread.

    A candidate is 'good' if its E_arclen is within `good_ratio * min(E_arclen)`.
    Candidates are accepted greedily in ascending E_arclen order if their constant-speed
    trajectory RMS distance to every already-accepted candidate is at least `dist_thresh`.
    """
    e = np.asarray(sa.ergodic_arclen_batch(x, *coeffs), dtype=np.float64)
    n = len(e)
    y = np.asarray(sa.resample_constant_speed(x, n_points=GLENS_RESAMPLE_M), dtype=np.float64)
    diff = y[:, None, :, :] - y[None, :, :, :]
    dist = np.sqrt(np.mean(np.sum(diff * diff, axis=-1), axis=-1))
    if n >= 2:
        iu = np.triu_indices(n, k=1)
        spread = float(np.mean(dist[iu]))
    else:
        spread = 0.0
    order = np.argsort(e, kind="mergesort")
    e_min = float(e[order[0]])
    good = [int(i) for i in order if e[i] <= good_ratio * e_min + 1e-12]
    accepted: list[int] = []
    for i in good:
        if all(dist[i, j] >= dist_thresh for j in accepted):
            accepted.append(i)
    return dict(
        distinct_good_count=int(len(accepted)),
        good_count=int(len(good)),
        pool_spread_rms=spread,
        pool_E_arclen_median=float(np.median(e)),
        pool_E_arclen_min=e_min,
    )


def describe_pool(x: np.ndarray, coeffs, start: np.ndarray) -> dict:
    """Standard RQ2 metrics on the E_arclen winner plus GLENS pool-diversity metrics."""
    d = rq.describe(x, coeffs, start, None, [], metric="E_arclen")
    d.update(pool_diversity(x, coeffs))
    return d


def _build_arm_cp(arm: str, phi: np.ndarray, start: np.ndarray, streams, device: str, n: int = POOL_SIZE):
    """Build projected S1 control points (n, 25, 2) for one arm with identical paired RNG streams."""
    pseed = streams.seed_of("planner") % (2**31 - 1)
    if arm == "dit630_c1":
        raw = run_w6.generate("dit630_c1", n, ODE_STEPS, phi, start, streams, device)
        return rq.project(raw, start)
    if arm == "tours16":
        curves = tour_pool.tour_pool(phi, start, n, pseed, rq.LENGTH, exact_max=0, diverse=True)
        return rq.project(curves, start)
    if arm == "tsp_2opt":
        curves = tour_pool.tour_pool(phi, start, n, pseed, rq.LENGTH, exact_max=0, diverse=False)
        jitter = np.random.default_rng(streams.seed_of("solver")) if n > 1 else None
        # Match the additional resampling in rq.generate("tsp_fill") before projection.
        return rq.project(rq.sa.resample_constant_speed(curves), start, jitter=jitter)
    if arm == "ray":
        raw = rq.generate("ray", n, ODE_STEPS, phi, start, streams, device)
        return rq.project(raw, start)
    if arm == "mix1":
        # Standalone generation for timing: 1 canonical 2-opt tour + (n - 1) dit630_c1 candidates.
        t_curve = tour_pool.tour_pool(phi, start, 1, pseed, rq.LENGTH, exact_max=0, diverse=False)
        t_cp = rq.project(t_curve, start)
        if n == 1:
            return t_cp
        net_raw = run_w6.generate("dit630_c1", n, ODE_STEPS, phi, start, streams, device)
        net_cp = rq.project(net_raw, start)
        return tour_pool.mix(t_cp, net_cp, 1, n)
    raise ValueError(f"Unknown arm: {arm}")


def build_paired_arms(
    arms: tuple[str, ...],
    phi: np.ndarray,
    start: np.ndarray,
    streams,
    device: str,
    n: int = POOL_SIZE,
) -> dict[str, np.ndarray]:
    """Generate all requested arms with strict pairing: mix1 reuses tours16[0] and dit630_c1[:n-1]."""
    out: dict[str, np.ndarray] = {}
    for arm in arms:
        if arm == "mix1":
            continue
        out[arm] = _build_arm_cp(arm, phi, start, streams, device, n=n)
    if "mix1" in arms:
        if "tours16" in out and "dit630_c1" in out:
            out["mix1"] = tour_pool.mix(out["tours16"], out["dit630_c1"], 1, n)
        else:
            out["mix1"] = _build_arm_cp("mix1", phi, start, streams, device, n=n)
    return out


def compute_equal_time_budgets(clock_rows: list[dict], max_adam: int = T1_MAX_STEPS) -> dict:
    """Derive deterministic equal-time Adam and Sun step budgets from warm clock rows (repeat > 0)."""
    warm = [r for r in clock_rows if int(r["repeat"]) > 0]
    if not warm:
        raise ValueError("No warm repeats (repeat > 0) in clock rows")

    def med(stage: str, arm: str | None = None, budget: int | None = None) -> float:
        vals = [
            float(r["seconds"])
            for r in warm
            if r["stage"] == stage
            and (arm is None or r["arm"] == arm)
            and (budget is None or int(r["budget"]) == budget)
        ]
        if not vals:
            raise ValueError(f"Missing clock rows for stage={stage}, arm={arm}, budget={budget}")
        return float(np.median(vals))

    startup = {a: med("startup", arm=a) for a in ARMS}
    # Measure per-step Adam slope from solver-only timings at 25 and 200 (fallback 25 and 100).
    adam_25 = med("adam_solver", budget=25)
    adam_100 = med("adam_solver", budget=100)
    try:
        adam_200 = med("adam_solver", budget=200)
        dt_adam = (adam_200 - adam_25) / 175.0
    except ValueError:
        adam_200 = None
        dt_adam = (adam_100 - adam_25) / 75.0
    if dt_adam <= 0:
        raise ValueError(f"Non-positive dt_adam: {dt_adam}")

    sun_25 = med("sun_solver", budget=25)
    sun_100 = med("sun_solver", budget=100)
    dt_sun = (sun_100 - sun_25) / 75.0
    if dt_sun <= 0:
        raise ValueError(f"Non-positive dt_sun: {dt_sun}")

    # Primary equal-time horizon T_eq_adam = dit630_c1 startup + 100 Adam steps.
    t_eq_adam = startup["dit630_c1"] + 100.0 * dt_adam
    step_grid = [0] + list(range(5, max_adam + 1, 5))
    k_eq_adam = {}
    for a in ARMS:
        if a == "dit630_c1":
            k_eq_adam[a] = 100
        else:
            fits = [k for k in step_grid if startup[a] + k * dt_adam <= t_eq_adam + 1e-9]
            if not fits:
                raise ValueError(f"{a} startup exceeds the Adam time budget")
            k_eq_adam[a] = max(fits)

    # Equal-time Sun budgets matched to dit630_c1 @ 25 and dit630_c1 @ 100.
    k_eq_sun: dict[str, dict[str, int]] = {}
    t_eq_sun: dict[str, float] = {}
    for k_ref in T2_REF_BUDGETS:
        t_ref = startup["dit630_c1"] + k_ref * dt_sun
        t_eq_sun[str(k_ref)] = t_ref
        row: dict[str, int] = {}
        for a in ARMS:
            if a == "dit630_c1":
                row[a] = k_ref
            else:
                if startup[a] > t_ref:
                    raise ValueError(f"{a} startup exceeds the Sun time budget at {k_ref}")
                k_est = int(round((t_ref - startup[a]) / dt_sun))
                row[a] = max(0, min(k_ref + 25, k_est))
        k_eq_sun[str(k_ref)] = row

    return dict(
        startup_median_s=startup,
        adam_solver_median_s={"25": adam_25, "100": adam_100, **({"200": adam_200} if adam_200 is not None else {})},
        dt_adam_s=dt_adam,
        sun_solver_median_s={"25": sun_25, "100": sun_100},
        dt_sun_s=dt_sun,
        T_eq_adam_s=t_eq_adam,
        K_eq_adam=k_eq_adam,
        T_eq_sun_s=t_eq_sun,
        K_eq_sun=k_eq_sun,
    )


def _init_manifest(out_dir: Path, config: dict, resume: bool):
    return fingerprint.prepare_run_dir(
        out_dir,
        config,
        checkpoints=dit630_checkpoint(),
        code_files=code_files(),
        resume=resume,
    )


def _write_status(out_dir: Path, total: int, complete: int, extra: dict | None = None):
    payload = dict(total_cells=int(total), complete_cells=int(complete), complete=bool(total == complete))
    if extra:
        payload.update(extra)
    tmp = out_dir / "status.json.partial"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(out_dir / "status.json")


def _load_targets(limit: int | None = None, names: list[str] | None = None):
    all_shapes = hold60_shapes.load_hold60(64)
    if names is not None:
        by_name = dict(all_shapes)
        all_shapes = [(n, by_name[n]) for n in names]
    if limit is not None:
        all_shapes = all_shapes[:limit]
    return all_shapes


def validate_wall_times(shapes, summary, device, repeats, deadline):
    """Measure fixed budgets end to end without saving scores or retuning step counts."""
    timings, ratios = [], []
    for solver, ref, steps in [
        ("adam", 100, summary["K_eq_adam"]),
        *(("sun", int(k), v) for k, v in summary["K_eq_sun"].items()),
    ]:
        paired = []
        for i, (shape, phi) in enumerate(shapes):
            streams = rng_streams.RngStreams("PARTB", shape, 0)
            start = rq.blind.common_start(streams, None).astype(np.float32)
            medians = {}
            for arm in ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)]:
                k = steps[arm]
                times = []
                for rep in range(repeats):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Wall-time validation exceeded the clock budget")
                    bench_cells._sync(device)
                    t0 = time.perf_counter()
                    coeffs = rq.sa.compute_phi_k(phi)
                    cp = _build_arm_cp(arm, phi, start, streams, device)
                    if k:
                        (_, x), = rq.solve(solver, cp, phi, coeffs[0], start, [k], device, record=False)
                    else:
                        x = rq.sa.render_control_points(cp, rq.B)
                    rq.choose(x, coeffs, None, [])
                    bench_cells._sync(device)
                    times.append(time.perf_counter() - t0)
                    timings.append(dict(solver=solver, ref_steps=ref, shape=shape, arm=arm,
                                        steps=k, repeat=rep, seconds=times[-1]))
                medians[arm] = float(np.median(times[1:]))
            paired.append({a: medians[a] / medians["dit630_c1"] for a in ARMS})
        for arm in ARMS:
            ratio = float(np.median([r[arm] for r in paired]))
            ratios.append(dict(solver=solver, ref_steps=ref, arm=arm, steps=steps[arm],
                               n_shapes=len(paired), time_ratio=ratio, within_5pct=0.95 <= ratio <= 1.05))
    return timings, ratios


def cmd_clock(a) -> int:
    out_dir = a.out or (rq.blind.DEFAULT_OUT_ROOT / a.exp_id)
    subset = hold60_shapes.clock_subset_names()
    if a.shape_limit is not None:
        subset = subset[: a.shape_limit]
    shapes = _load_targets(names=subset)
    config = dict(
        command="clock",
        device=a.device,
        pool=POOL_SIZE,
        repeats=a.repeats,
        shapes=[n for n, _ in shapes],
        adam_budgets=list(CLOCK_ADAM_BUDGETS),
        sun_budgets=list(CLOCK_SUN_BUDGETS),
    )
    _init_manifest(out_dir, config, a.resume)

    # Warm up planner once before the timed loop.
    _ = rq.planner("dit630", ODE_STEPS, a.device)
    bench_cells._sync(a.device)

    rows = []
    started = time.monotonic()
    for idx, (shape, phi) in enumerate(shapes):
        if time.monotonic() - started > a.max_minutes * 60:
            print("Time budget reached during clock.", flush=True)
            return 75
        streams = rng_streams.RngStreams("PARTB", shape, 0)
        start = rq.blind.common_start(streams, None).astype(np.float32)
        coeffs = rq.sa.compute_phi_k(phi)

        # Startup timing for all 5 arms
        sample_cp = None
        for arm in ARMS:
            for rep in range(a.repeats):
                s_rep = rng_streams.RngStreams("PARTB", shape, 0)
                bench_cells._sync(a.device)
                t0 = time.perf_counter()
                cp = _build_arm_cp(arm, phi, start, s_rep, a.device, n=POOL_SIZE)
                bench_cells._sync(a.device)
                dt = time.perf_counter() - t0
                rows.append(dict(shape=shape, stage="startup", arm=arm, budget=0, repeat=rep, seconds=dt))
                if arm == "dit630_c1" and rep == 0:
                    sample_cp = cp

        # Solver-only Adam timings
        for k in CLOCK_ADAM_BUDGETS:
            for rep in range(a.repeats):
                bench_cells._sync(a.device)
                t0 = time.perf_counter()
                list(rq.solve("adam", sample_cp, phi, coeffs[0], start, [k], a.device, record=False))
                bench_cells._sync(a.device)
                dt = time.perf_counter() - t0
                rows.append(dict(shape=shape, stage="adam_solver", arm="dit630_c1", budget=k, repeat=rep, seconds=dt))

        # Solver-only Sun timings (JAX JIT warms up on idx=0, rep=0)
        for k in CLOCK_SUN_BUDGETS:
            for rep in range(a.repeats):
                bench_cells._sync(a.device)
                t0 = time.perf_counter()
                list(rq.solve("sun", sample_cp, phi, coeffs[0], start, [k], a.device, record=False))
                bench_cells._sync(a.device)
                dt = time.perf_counter() - t0
                rows.append(dict(shape=shape, stage="sun_solver", arm="dit630_c1", budget=k, repeat=rep, seconds=dt))
        print(f"[clock] {idx + 1}/{len(shapes)} {shape}", flush=True)

    rq.write_csv(out_dir / "clock.csv", rows)
    summary = compute_equal_time_budgets(rows, max_adam=T1_MAX_STEPS)
    try:
        times, checks = validate_wall_times(shapes, summary, a.device, a.repeats, started + 60 * a.max_minutes)
    except TimeoutError as exc:
        print(exc, flush=True)
        return 75
    rq.write_csv(out_dir / "end_to_end.csv", times)
    summary["end_to_end"] = checks
    rq.write_csv(out_dir / "end_to_end_ratios.csv", checks)
    (out_dir / "clock_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_status(out_dir, len(shapes), len(shapes), extra={"T_eq_adam_s": summary["T_eq_adam_s"]})
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def cmd_t1(a) -> int:
    out_dir = a.out or (rq.blind.DEFAULT_OUT_ROOT / a.exp_id)
    shapes = _load_targets(limit=a.shape_limit)
    meta = hold60_shapes.metadata()
    seeds = [int(x) for x in a.seeds.split(",") if x.strip() != ""]
    budgets = [int(x) for x in a.budgets.split(",")] if a.budgets else list(T1_STEP_GRID)
    config = dict(
        command="t1",
        device=a.device,
        pool=POOL_SIZE,
        arms=list(ARMS),
        seeds=seeds,
        budgets=budgets,
        shapes=[n for n, _ in shapes],
        glens_good_ratio=GLENS_GOOD_RATIO,
        glens_dist_thresh=GLENS_DIST_THRESH,
    )
    _init_manifest(out_dir, config, a.resume)
    cells_dir = out_dir / "cells"
    cells_dir.mkdir(exist_ok=True)
    total = len(shapes) * len(seeds)
    started = time.monotonic()
    timed_out = False

    for seed in seeds:
        for shape, phi in shapes:
            cell_file = cells_dir / f"{shape}_s{seed}.json"
            if cell_file.exists():
                continue
            if time.monotonic() - started > a.max_minutes * 60:
                timed_out = True
                break
            streams = rng_streams.RngStreams("PARTB", shape, seed)
            start = rq.blind.common_start(streams, None).astype(np.float32)
            coeffs = rq.sa.compute_phi_k(phi)
            arm_cps = build_paired_arms(ARMS, phi, start, streams, a.device, n=POOL_SIZE)
            m = meta[shape]
            rows = []
            for arm in ARMS:
                cp = arm_cps[arm]
                x0 = rq.sa.render_control_points(cp, rq.B)
                rows.append(
                    dict(
                        shape=shape,
                        stratum=m["stratum"],
                        subtype=m["subtype"],
                        seed=seed,
                        arm=arm,
                        solver="none",
                        iterations=0,
                        start_x=float(start[0]),
                        start_y=float(start[1]),
                        **describe_pool(x0, coeffs, start),
                    )
                )
                for k, xk in rq.solve("adam", cp, phi, coeffs[0], start, budgets, a.device, record=True):
                    rows.append(
                        dict(
                            shape=shape,
                            stratum=m["stratum"],
                            subtype=m["subtype"],
                            seed=seed,
                            arm=arm,
                            solver="adam",
                            iterations=int(k),
                            start_x=float(start[0]),
                            start_y=float(start[1]),
                            **describe_pool(xk, coeffs, start),
                        )
                    )
            tmp = cell_file.with_suffix(".partial")
            tmp.write_text(json.dumps(rows), encoding="utf-8")
            tmp.replace(cell_file)
            done = len(list(cells_dir.glob("*.json")))
            print(f"[t1] {done}/{total} {shape} s{seed}", flush=True)
        if timed_out:
            break

    done_files = sorted(cells_dir.glob("*.json"))
    all_rows = [r for f in done_files for r in json.loads(f.read_text(encoding="utf-8"))]
    if all_rows:
        rq.write_csv(out_dir / "curves.csv", all_rows)
    _write_status(out_dir, total, len(done_files))
    return 75 if timed_out and len(done_files) < total else 0


def cmd_t2(a) -> int:
    out_dir = a.out or (rq.blind.DEFAULT_OUT_ROOT / a.exp_id)
    shapes = _load_targets(limit=a.shape_limit)
    meta = hold60_shapes.metadata()
    seeds = [int(x) for x in a.seeds.split(",") if x.strip() != ""]
    if a.clock_summary is not None:
        clock_summary = json.loads(a.clock_summary.read_text(encoding="utf-8"))
        k_eq_sun = clock_summary["K_eq_sun"]
        clock_sha = hashlib.sha256(a.clock_summary.read_bytes()).hexdigest()
    else:
        k_eq_sun = {str(k): {arm: k for arm in ARMS} for k in T2_REF_BUDGETS}
        clock_sha = "default_equal_steps"

    arm_budgets = {}
    for arm in ARMS:
        bs = set(T2_REF_BUDGETS)
        for k_ref in T2_REF_BUDGETS:
            v = int(k_eq_sun[str(k_ref)][arm])
            if v > 0:
                bs.add(v)
        arm_budgets[arm] = sorted(bs)

    config = dict(
        command="t2",
        device=a.device,
        pool=POOL_SIZE,
        arms=list(ARMS),
        seeds=seeds,
        arm_budgets=arm_budgets,
        clock_summary_sha256=clock_sha,
        shapes=[n for n, _ in shapes],
    )
    _init_manifest(out_dir, config, a.resume)
    cells_dir = out_dir / "cells"
    cells_dir.mkdir(exist_ok=True)
    total = len(shapes) * len(seeds)
    started = time.monotonic()
    timed_out = False

    for seed in seeds:
        for shape, phi in shapes:
            cell_file = cells_dir / f"{shape}_s{seed}.json"
            if cell_file.exists():
                continue
            if time.monotonic() - started > a.max_minutes * 60:
                timed_out = True
                break
            streams = rng_streams.RngStreams("PARTB", shape, seed)
            start = rq.blind.common_start(streams, None).astype(np.float32)
            coeffs = rq.sa.compute_phi_k(phi)
            arm_cps = build_paired_arms(ARMS, phi, start, streams, a.device, n=POOL_SIZE)
            m = meta[shape]
            rows = []
            for arm in ARMS:
                cp = arm_cps[arm]
                x0 = rq.sa.render_control_points(cp, rq.B)
                rows.append(
                    dict(
                        shape=shape,
                        stratum=m["stratum"],
                        subtype=m["subtype"],
                        seed=seed,
                        arm=arm,
                        solver="none",
                        iterations=0,
                        start_x=float(start[0]),
                        start_y=float(start[1]),
                        **describe_pool(x0, coeffs, start),
                    )
                )
                for k, xk in rq.solve("sun", cp, phi, coeffs[0], start, arm_budgets[arm], a.device, record=True):
                    rows.append(
                        dict(
                            shape=shape,
                            stratum=m["stratum"],
                            subtype=m["subtype"],
                            seed=seed,
                            arm=arm,
                            solver="sun",
                            iterations=int(k),
                            start_x=float(start[0]),
                            start_y=float(start[1]),
                            **describe_pool(xk, coeffs, start),
                        )
                    )
            tmp = cell_file.with_suffix(".partial")
            tmp.write_text(json.dumps(rows), encoding="utf-8")
            tmp.replace(cell_file)
            done = len(list(cells_dir.glob("*.json")))
            print(f"[t2] {done}/{total} {shape} s{seed}", flush=True)
        if timed_out:
            break

    done_files = sorted(cells_dir.glob("*.json"))
    all_rows = [r for f in done_files for r in json.loads(f.read_text(encoding="utf-8"))]
    if all_rows:
        rq.write_csv(out_dir / "curves.csv", all_rows)
    _write_status(out_dir, total, len(done_files))
    return 75 if timed_out and len(done_files) < total else 0


# ------------------------------------------------------------------ T3: batched multi-target throughput

@torch.no_grad()
def dit630_c1_batched(model, particles_b: torch.Tensor, starts_b: torch.Tensor, x0_bn: torch.Tensor, steps: int = ODE_STEPS):
    """True batched CFG=1 cached Euler sampling for B distinct densities x N candidates per density.

    particles_b: (B, P, 3) on model device
    starts_b:    (B, 2) on model device
    x0_bn:       (B, N, nxi, 2) on model device
    Returns control points of shape (B, N, nxi, 2).
    """
    sv = run_w6._sampler_variants()
    B, N, nxi, nd = x0_bn.shape
    M = B * N
    tokens = model.particle_tokenizer(particles_b)  # (B, P, D)
    kv = []
    for blk in model.blocks:
        ca = blk.cross_attn
        h, D = ca.n_heads, tokens.shape[-1]
        k, v = ca.kv(tokens).view(B, tokens.shape[1], 2, h, D // h).permute(2, 0, 3, 1, 4)
        kv.append((k.repeat_interleave(N, dim=0), v.repeat_interleave(N, dim=0)))
    cache = sv.CondCache(kv=kv)
    start_m = starts_b.repeat_interleave(N, dim=0)
    inpaint = bool(getattr(model, "start_inpaint", False))
    x = x0_bn.reshape(M, nxi, nd).clone()
    if inpaint:
        x[:, 0] = start_m
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((M,), i * dt, device=x.device)
        v = sv.cached_velocity(model, x, t, start_m, cache)
        x = x + v * dt
        if inpaint:
            x[:, 0] = start_m
    return x.reshape(B, N, nxi, nd)


def _t3_tour_worker(args):
    """Top-level picklable worker for multi-core CPU tour benchmarking on Windows."""
    shape, phi, start, label = args
    torch.set_num_threads(1)
    return _build_arm_cp(label, phi, start, rng_streams.RngStreams("PARTB", shape, 0), "cpu")


def _project_batch(planner, cps, items):
    """Include the same rendering, resampling, fitting and start projection as in T1."""
    rendered = planner.render(cps.flatten(0, 1)).cpu().numpy()
    batches = rendered.reshape(len(items), cps.shape[1], *rendered.shape[1:])
    return np.stack([rq.project(curves, item[2]) for curves, item in zip(batches, items)])


def cmd_t3(a) -> int:
    deadline = time.monotonic() + 60 * a.max_minutes
    out_dir = a.out or (rq.blind.DEFAULT_OUT_ROOT / a.exp_id)
    shapes = _load_targets(limit=a.shape_limit)
    batch_sizes = [int(x) for x in a.batch_sizes.split(",")]
    workers = a.workers or min(2, os.cpu_count() or 1)
    config = dict(
        command="t3",
        device=a.device,
        batch_sizes=batch_sizes,
        repeats=a.repeats,
        workers=workers,
        n_shapes_available=len(shapes),
    )
    _init_manifest(out_dir, config, a.resume)

    # Pre-build starts and particle clouds per shape so we measure inference + projection cleanly,
    # and also measure particle sampling + inference + projection end-to-end.
    items = []
    for i, (shape, phi) in enumerate(shapes):
        streams = rng_streams.RngStreams("PARTB", shape, 0)
        start = rq.blind.common_start(streams, None).astype(np.float32)
        pseed = streams.seed_of("planner") % (2**31 - 1)
        items.append((shape, phi, start, pseed))

    planner = rq.planner("dit630", ODE_STEPS, a.device)
    planner.model.eval()
    rows = []

    def batch_items(b: int):
        return [items[i % len(items)] for i in range(b)]

    # 1. Batched dit630_c1 (N = 16 and N = 1)
    for n_cand in (POOL_SIZE, 1):
        method = f"dit630_c1_{a.device}_n{n_cand}"
        for b in batch_sizes:
            cur = batch_items(b)
            for rep in range(a.repeats):
                if time.monotonic() >= deadline:
                    return 75
                oom = False
                chunk_used = b
                bench_cells._sync(a.device)
                t0 = time.perf_counter()
                try:
                    parts = torch.stack(
                        [rq.registry.sample_particles_from_grid(phi, 256, seed=ps, device=a.device) for _, phi, _, ps in cur],
                        dim=0,
                    )
                    starts_t = torch.tensor(np.stack([st for _, _, st, _ in cur]), dtype=torch.float32, device=a.device)
                    torch.manual_seed(cur[0][3])
                    x0 = torch.randn(b, n_cand, planner.nxi, 2, device=a.device)
                    cps = dit630_c1_batched(planner.model, parts, starts_t, x0, steps=ODE_STEPS)
                    _ = _project_batch(planner, cps, cur)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    oom = True
                    # Fallback chunked run so we still report achieved throughput at largest fitting sub-batch.
                    chunk_used = max(1, b // 4)
                    parts = torch.stack(
                        [rq.registry.sample_particles_from_grid(phi, 256, seed=ps, device=a.device) for _, phi, _, ps in cur],
                        dim=0,
                    )
                    starts_t = torch.tensor(np.stack([st for _, _, st, _ in cur]), dtype=torch.float32, device=a.device)
                    torch.manual_seed(cur[0][3])
                    x0 = torch.randn(b, n_cand, planner.nxi, 2, device=a.device)
                    outs = []
                    for s0 in range(0, b, chunk_used):
                        s1 = min(b, s0 + chunk_used)
                        sub = dit630_c1_batched(planner.model, parts[s0:s1], starts_t[s0:s1], x0[s0:s1], steps=ODE_STEPS)
                        outs.append(_project_batch(planner, sub, cur[s0:s1]))
                    _ = np.concatenate(outs, axis=0)
                bench_cells._sync(a.device)
                dt = time.perf_counter() - t0
                rows.append(
                    dict(
                        method=method,
                        batch_size=b,
                        pool=n_cand,
                        workers=1,
                        repeat=rep,
                        seconds=dt,
                        densities_per_s=b / max(dt, 1e-12),
                        ms_per_density=1000.0 * dt / b,
                        oom_chunked=int(oom),
                        chunk_size=chunk_used,
                    )
                )
            print(f"[t3] {method} B={b} done", flush=True)

    # 2. CPU 1-core and multi-core tours (tsp_2opt and tours16)
    for label in ("tsp_2opt", "tours16"):
        # 1-core
        for b in batch_sizes:
            cur = batch_items(b)
            for rep in range(a.repeats):
                if time.monotonic() >= deadline:
                    return 75
                t0 = time.perf_counter()
                for shape, phi, st, _ in cur:
                    _t3_tour_worker((shape, phi, st, label))
                dt = time.perf_counter() - t0
                rows.append(
                    dict(
                        method=f"{label}_cpu_1core",
                        batch_size=b,
                        pool=POOL_SIZE,
                        workers=1,
                        repeat=rep,
                        seconds=dt,
                        densities_per_s=b / max(dt, 1e-12),
                        ms_per_density=1000.0 * dt / b,
                        oom_chunked=0,
                        chunk_size=b,
                    )
                )
            print(f"[t3] {label}_cpu_1core B={b} done", flush=True)

        # Multi-core (warm pool created outside the timed loop)
        if workers > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                # Warm up worker processes once
                list(ex.map(_t3_tour_worker, [(*items[0][:3], label)] * workers))
                for b in batch_sizes:
                    cur = batch_items(b)
                    tasks = [(name, phi, st, label) for name, phi, st, _ in cur]
                    for rep in range(a.repeats):
                        if time.monotonic() >= deadline:
                            return 75
                        t0 = time.perf_counter()
                        list(ex.map(_t3_tour_worker, tasks))
                        dt = time.perf_counter() - t0
                        rows.append(
                            dict(
                                method=f"{label}_cpu_{workers}core",
                                batch_size=b,
                                pool=POOL_SIZE,
                                workers=workers,
                                repeat=rep,
                                seconds=dt,
                                densities_per_s=b / max(dt, 1e-12),
                                ms_per_density=1000.0 * dt / b,
                                oom_chunked=0,
                                chunk_size=b,
                            )
                        )
                    print(f"[t3] {label}_cpu_{workers}core B={b} done", flush=True)

    rq.write_csv(out_dir / "throughput.csv", rows)
    _write_status(out_dir, len(rows), len(rows))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--exp_id", required=True)
        sp.add_argument("--out", type=Path, default=None)
        sp.add_argument("--device", default="cuda")
        sp.add_argument("--max_minutes", type=float, default=120.0)
        sp.add_argument("--resume", action="store_true")
        sp.add_argument("--shape_limit", type=int, default=None, help="Limit shapes for smoke tests only.")

    sc = sub.add_parser("clock", help="Direct warm startup and solver wall-clock timing on 12 HOLD60 shapes.")
    common(sc)
    sc.add_argument("--repeats", type=int, default=3)

    s1 = sub.add_parser("t1", help="HOLD60 stratified Adam run (60 shapes x 2 starts x 5 arms).")
    common(s1)
    s1.add_argument("--seeds", default="0,1")
    s1.add_argument("--budgets", default=None, help="Comma-separated Adam step grid (default 5..220 step 5).")

    s2 = sub.add_parser("t2", help="HOLD60 Sun FM-Stein run (60 shapes x 1 start x 5 arms).")
    common(s2)
    s2.add_argument("--seeds", default="0")
    s2.add_argument("--clock_summary", type=Path, default=None, help="clock_summary.json from `clock` subcommand.")

    s3 = sub.add_parser("t3", help="Multi-target batch throughput benchmark.")
    common(s3)
    s3.add_argument("--batch_sizes", default="1,4,16,64")
    s3.add_argument("--repeats", type=int, default=3)
    s3.add_argument("--workers", type=int, default=None)
    return p


def main() -> int:
    a = build_parser().parse_args()
    handlers = dict(clock=cmd_clock, t1=cmd_t1, t2=cmd_t2, t3=cmd_t3)
    return handlers[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
