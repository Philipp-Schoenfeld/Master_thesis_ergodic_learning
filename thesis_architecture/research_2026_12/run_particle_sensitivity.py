"""Conditioning particle-count sensitivity (E2.8a/c) and particle-vs-noise variance decomposition (E2.8b).

Closes the remaining Section 7a parameter ("number of conditioning particles") without modifying any
locked or fingerprinted runner file. Uses strict single-model-resident VRAM discipline (method-outer
order + ``gc.collect()`` + ``torch.cuda.empty_cache()``) to reduce memory pressure.

Subcommands:
    sweep     Evaluate M in {32, 64, 128, 256, 512, 1024} conditioning particles across VAL shapes
              at S0/S1 (K=0, N=1 and N=16) and S3 (Adam K=25, N=16), paired with ``e2_0_ref3000_val``.
    variance  Decompose N=16 S1 pool diversity & Best-of-16 quality into three controlled modes:
              (1) ``fixed_particles_var_noise`` (production standard: 1 particle cloud, 16 flow noises),
              (2) ``var_particles_fixed_noise`` (16 independent particle clouds, 1 shared flow noise),
              (3) ``var_both`` (16 independent (particle cloud, flow noise) pairs).
    timing    Clean single-model-resident warm wall-clock latency vs. M on the 10 E2.2T shapes,
              with an automatic ``max/min <= max_ratio`` timing check (exit 5 if violated).
    analyze   CPU-only paired analysis (24 VAL densities with A/greek_upper_0 merged, cluster bootstrap
              95% CIs, Wilcoxon + Holm over the 5 non-256 particle levels per model) and 2x2 figure.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import itertools
import json
import math
import pathlib
import re
import statistics
import sys
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import bench_cells  # noqa: E402
import run_prior_quality as rq  # noqa: E402
from research_2026_12 import analyze_e2 as ae2  # noqa: E402
from research_2026_12 import fingerprint, rng_streams  # noqa: E402
from research_2026_12 import run_blind_missions as blind  # noqa: E402
from research_2026_12.analyze_e27 import density  # noqa: E402
from research_2026_12.stats import holm, paired_unit_differences, wilcoxon_units  # noqa: E402
from research_2026_12.time_e26_steps_clean import SingleResidentPlannerCache, _code_files_like_rq  # noqa: E402

DEFAULT_PARTICLES = (32, 64, 128, 256, 512, 1024)
DEFAULT_METHODS = ("dit630", "unet630", "old500", "selfsup")
VARIANCE_MODES = ("fixed_particles_var_noise", "var_particles_fixed_noise", "var_both")
PARTICLE_SEED_STRIDE = 100_003
NOISE_SEED_STRIDE = 1_000_003


def _write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    names = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=names, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _read_csv(path: pathlib.Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _select_timing_shapes(all_shapes: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Use the frozen E2.2T panel, which differs from the E2.6 default."""
    manifest = blind.DEFAULT_OUT_ROOT / "e2_2t_time_val" / "manifest.json"
    cfg = json.loads(manifest.read_bytes())["identity"]["config"]
    names = cfg["shapes"].split(",")
    if (len(set(names)) != 10 or len(names) != 10 or set(cfg["targets"]) != set(names)
            or any(name not in all_shapes or hashlib.sha256(all_shapes[name].tobytes()).hexdigest()
                   != cfg["targets"][name] for name in names)):
        raise ValueError("E2.2T timing targets do not match. Use --shapes for a custom panel.")
    return {name: all_shapes[name] for name in names}


def _pairwise_rms_diversity(curves: np.ndarray) -> float:
    """Mean pairwise RMS distance across N rendered curves of shape (N, P, 2)."""
    n = int(curves.shape[0])
    if n < 2:
        return 0.0
    diff = curves[:, None, :, :] - curves[None, :, :, :]
    rms = np.sqrt(np.mean(np.sum(diff * diff, axis=-1), axis=-1))
    iu = np.triu_indices(n, k=1)
    return float(np.mean(rms[iu]))


@torch.no_grad()
def sample_single_cloud(model, parts: torch.Tensor, n: int, steps: int, start: np.ndarray,
                        seed: int, device: str) -> np.ndarray:
    """Sample ``n`` raw curves from ``model`` given ``parts``; matches ``run_prior_quality.generate``."""
    st = torch.tensor(start, dtype=torch.float32, device=device)
    torch.manual_seed(int(seed))
    if getattr(model, "start_cond", False) and not getattr(model, "start_inpaint", False):
        last = []

        def capture(module, inputs, output):
            last[:] = [inputs[0], output[0]]

        with model.model.register_forward_hook(capture):
            cps = model.plan(parts, n_candidates=n, start=st)
        state, velocity = last
        cond, null = velocity.chunk(2)
        raw = state[:n] + (null + model.cfg_weight * (cond - null)) * (1.0 / steps)
        torch.testing.assert_close(raw[:, 1:], cps[:, 1:], atol=1e-6, rtol=0.0)
        cps = raw
    else:
        cps = model.plan(parts, n_candidates=n, start=st)
    return model.render(cps).cpu().numpy()


@torch.no_grad()
def sample_with_mode(model, phi: np.ndarray, n_particles: int, n: int, steps: int,
                     start: np.ndarray, seed: int, mode: str, device: str) -> np.ndarray:
    """Generate ``n`` raw curves under one of the three controlled sampling modes."""
    if mode == "fixed_particles_var_noise":
        parts = rq.registry.sample_particles_from_grid(phi, int(n_particles), seed=int(seed), device=device)
        return sample_single_cloud(model, parts, n, steps, start, seed, device)
    if mode not in ("var_particles_fixed_noise", "var_both"):
        raise ValueError(f"Unknown variance mode: {mode!r}")

    curves = []
    for i in range(n):
        p_seed = (int(seed) + i * PARTICLE_SEED_STRIDE) % (2**31 - 1)
        n_seed = int(seed) if mode == "var_particles_fixed_noise" else (int(seed) + i * NOISE_SEED_STRIDE) % (2**31 - 1)
        parts = rq.registry.sample_particles_from_grid(phi, int(n_particles), seed=p_seed, device=device)
        curves.append(sample_single_cloud(model, parts, 1, steps, start, n_seed, device)[0])
    return np.stack(curves, axis=0)


def _load_refs(args, config):
    """Use the same density, start, reference and file-hash checks as E2.1."""
    config.update(smoke=False, beta={"adam": 100}, obstacles="none", grid=64)
    if not args.reference_id:
        return {}
    reference_args = argparse.Namespace(reference_id=args.reference_id, obstacles="none", seeds=args.seeds)
    return rq.read_reference(reference_args, config)


def _code_files(methods: list[str]) -> tuple[dict, dict]:
    files, ck = _code_files_like_rq(methods)
    files["run_particle_sensitivity.py"] = pathlib.Path(__file__).resolve()
    files["time_e26_steps_clean.py"] = _HERE / "time_e26_steps_clean.py"
    files["flow_matching_particles_selfsupervised.py"] = _HERE.parent / "flow_matching_particles_selfsupervised.py"
    return files, ck


def _save_cell(path, rows):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
    partial.replace(path)


def _describe_row(curves: np.ndarray, fk, start: np.ndarray, ref_pair: dict,
                  meta: dict, raw_start_err: float) -> dict:
    d = rq.describe(curves, fk, start, None, [])
    row = dict(meta, raw_start_error=raw_start_err, **d)
    for m in ("E_param", "E_arclen"):
        rv = ref_pair.get(m)
        row[f"R_{m}"] = rv if rv is not None else ""
        row[f"log_ratio_{m}"] = math.log(d[m] / rv) if (rv is not None and rv > 0) else ""
    return row


def run_sweep(args, *, loader=None) -> tuple[pathlib.Path, list[dict], int]:
    t0 = time.monotonic()
    shapes = dict(rq.targets(args.shape_set))
    if args.shapes:
        names = args.shapes.split(",")
        shapes = {n: shapes[n] for n in names}

    jobs = list(itertools.product(args.methods, shapes.keys(), args.seeds, args.particles))
    out = args.out_root / args.exp_id
    if args.dry_run:
        print(f"DRY RUN sweep: {len(jobs)} cells ({len(args.methods)} methods x {len(shapes)} shapes x "
              f"{len(args.seeds)} seeds x {len(args.particles)} particle counts), pool={args.pool}, "
              f"budgets={args.budgets}, device={args.device}, out={out}")
        return out, [], 0

    code, ck = _code_files(args.methods)
    config = dict(
        mode="particle_sweep", shape_set=args.shape_set,
        targets={s: hashlib.sha256(x.tobytes()).hexdigest() for s, x in sorted(shapes.items())},
        methods=args.methods, seeds=args.seeds, particles=args.particles,
        pool=args.pool, steps=args.steps, budgets=args.budgets,
        reference_id=args.reference_id, device=args.device,
    )
    refs = _load_refs(args, config)
    fingerprint.prepare_run_dir(out, config, checkpoints=ck, code_files=code, resume=args.resume)

    cells_dir = out / "cells"
    cells_dir.mkdir(exist_ok=True)
    cache = SingleResidentPlannerCache(loader=loader)
    fk_cache = {s: rq.sa.compute_phi_k(phi) for s, phi in shapes.items()}

    done_count = 0
    try:
        for method, shape, seed, n_p in jobs:
            key = {"method": method, "shape": shape, "seed": seed, "n_particles": n_p}
            cell_file = cells_dir / (hashlib.sha256(fingerprint.canonical_json(key).encode()).hexdigest()[:16] + ".json")
            if cell_file.exists():
                done_count += 1
                continue
            if (time.monotonic() - t0) / 60.0 >= args.max_minutes:
                break

            phi = shapes[shape]
            fk = fk_cache[shape]
            streams = rng_streams.RngStreams("RQ2", shape, seed)
            start = blind.common_start(streams, None).astype(np.float32)
            p_seed = streams.seed_of("planner") % (2**31 - 1)
            ref_pair = refs.get((shape, seed), {})

            model = cache.get(method, args.steps, args.device)
            raw = sample_with_mode(model, phi, n_p, args.pool, args.steps, start, p_seed,
                                   "fixed_particles_var_noise", args.device)
            cp_s1 = rq.project(raw, start)
            s1_curves = rq.sa.render_control_points(cp_s1, rq.B)
            div_s1 = _pairwise_rms_diversity(s1_curves)
            raw_err_n16 = rq.describe(raw, fk, start, None, [])["start_error"]
            raw_err_n1 = rq.describe(raw[:1], fk, start, None, [])["start_error"]

            base = dict(shape=shape, seed=seed, start_x=float(start[0]), start_y=float(start[1]),
                        method=method, n_particles=n_p, steps=args.steps)
            rows = [
                _describe_row(raw[:1], fk, start, ref_pair, dict(base, pool=1, stage="S0", solver="none",
                                                                 iterations=0, pool_diversity=0.0), raw_err_n1),
                _describe_row(s1_curves[:1], fk, start, ref_pair, dict(base, pool=1, stage="S1", solver="none",
                                                                       iterations=0, pool_diversity=0.0), raw_err_n1),
                _describe_row(raw, fk, start, ref_pair, dict(base, pool=args.pool, stage="S0", solver="none",
                                                             iterations=0, pool_diversity=_pairwise_rms_diversity(raw)), raw_err_n16),
                _describe_row(s1_curves, fk, start, ref_pair, dict(base, pool=args.pool, stage="S1", solver="none",
                                                                   iterations=0, pool_diversity=div_s1), raw_err_n16),
            ]
            pos_budgets = sorted(b for b in args.budgets if b > 0)
            if pos_budgets:
                torch.manual_seed(streams.seed_of("solver") % (2**31 - 1))
                for it, refined in rq.solve("adam", cp_s1, phi, fk[0], start, pos_budgets, args.device, arc=True):
                    rows.append(_describe_row(
                        refined, fk, start, ref_pair,
                        dict(base, pool=args.pool, stage="S3", solver="adam",
                             iterations=it, pool_diversity=_pairwise_rms_diversity(refined)),
                        raw_err_n16,
                    ))
            del model
            _save_cell(cell_file, rows)
            done_count += 1
    finally:
        cache.clear()

    all_rows = []
    for cf in sorted(cells_dir.glob("*.json")):
        all_rows.extend(json.loads(cf.read_text(encoding="utf-8")))
    all_rows.sort(key=lambda r: (r["method"], r["shape"], r["seed"], r["n_particles"], r["pool"], r["stage"], r["iterations"]))
    if all_rows:
        _write_csv(out / "particle_sweep.csv", all_rows)
    status = {"total_cells": len(jobs), "complete_cells": done_count, "model_loads": cache.load_count}
    (out / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return out, all_rows, (0 if done_count == len(jobs) else 2)


def run_variance(args, *, loader=None) -> tuple[pathlib.Path, list[dict], int]:
    t0 = time.monotonic()
    shapes = dict(rq.targets(args.shape_set))
    if args.shapes:
        names = args.shapes.split(",")
        shapes = {n: shapes[n] for n in names}

    jobs = list(itertools.product(args.methods, shapes.keys(), args.seeds, args.particles, VARIANCE_MODES))
    out = args.out_root / args.exp_id
    if args.dry_run:
        print(f"DRY RUN variance: {len(jobs)} cells ({len(args.methods)} methods x {len(shapes)} shapes x "
              f"{len(args.seeds)} seeds x {len(args.particles)} particle counts x {len(VARIANCE_MODES)} modes), "
              f"pool={args.pool}, device={args.device}, out={out}")
        return out, [], 0

    code, ck = _code_files(args.methods)
    config = dict(
        mode="particle_variance", shape_set=args.shape_set,
        targets={s: hashlib.sha256(x.tobytes()).hexdigest() for s, x in sorted(shapes.items())},
        methods=args.methods, seeds=args.seeds, particles=args.particles,
        variance_modes=list(VARIANCE_MODES), pool=args.pool, steps=args.steps,
        reference_id=args.reference_id, device=args.device,
    )
    refs = _load_refs(args, config)
    fingerprint.prepare_run_dir(out, config, checkpoints=ck, code_files=code, resume=args.resume)

    cells_dir = out / "cells"
    cells_dir.mkdir(exist_ok=True)
    cache = SingleResidentPlannerCache(loader=loader)
    fk_cache = {s: rq.sa.compute_phi_k(phi) for s, phi in shapes.items()}

    done_count = 0
    try:
        for method, shape, seed, n_p, vmode in jobs:
            key = {"method": method, "shape": shape, "seed": seed, "n_particles": n_p, "variance_mode": vmode}
            cell_file = cells_dir / (hashlib.sha256(fingerprint.canonical_json(key).encode()).hexdigest()[:16] + ".json")
            if cell_file.exists():
                done_count += 1
                continue
            if (time.monotonic() - t0) / 60.0 >= args.max_minutes:
                break

            phi = shapes[shape]
            fk = fk_cache[shape]
            streams = rng_streams.RngStreams("RQ2", shape, seed)
            start = blind.common_start(streams, None).astype(np.float32)
            p_seed = streams.seed_of("planner") % (2**31 - 1)
            ref_pair = refs.get((shape, seed), {})

            model = cache.get(method, args.steps, args.device)
            raw = sample_with_mode(model, phi, n_p, args.pool, args.steps, start, p_seed, vmode, args.device)
            cp_s1 = rq.project(raw, start)
            s1_curves = rq.sa.render_control_points(cp_s1, rq.B)

            # Per-candidate E_arclen and E_param inside the pool
            cand_ea = [rq.describe(s1_curves[i:i + 1], fk, start, None, [])["E_arclen"] for i in range(args.pool)]
            cand_ep = [rq.describe(s1_curves[i:i + 1], fk, start, None, [])["E_param"] for i in range(args.pool)]
            div_s1 = _pairwise_rms_diversity(s1_curves)
            raw_err = rq.describe(raw, fk, start, None, [])["start_error"]
            row = _describe_row(
                s1_curves, fk, start, ref_pair,
                dict(
                    shape=shape, seed=seed, start_x=float(start[0]), start_y=float(start[1]),
                    method=method, n_particles=n_p, variance_mode=vmode, pool=args.pool,
                    steps=args.steps, stage="S1", solver="none", iterations=0,
                    pool_diversity=div_s1,
                    pool_median_E_arclen=float(np.median(cand_ea)),
                    pool_std_E_arclen=float(np.std(cand_ea)),
                    pool_selection_ratio_arclen=float(min(cand_ea) / np.median(cand_ea)),
                    pool_median_E_param=float(np.median(cand_ep)),
                    pool_std_E_param=float(np.std(cand_ep)),
                ),
                raw_err,
            )
            del model
            _save_cell(cell_file, [row])
            done_count += 1
    finally:
        cache.clear()

    all_rows = []
    for cf in sorted(cells_dir.glob("*.json")):
        all_rows.extend(json.loads(cf.read_text(encoding="utf-8")))
    all_rows.sort(key=lambda r: (r["method"], r["n_particles"], r["variance_mode"], r["shape"], r["seed"]))
    if all_rows:
        _write_csv(out / "particle_variance.csv", all_rows)
    status = {"total_cells": len(jobs), "complete_cells": done_count, "model_loads": cache.load_count}
    (out / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return out, all_rows, (0 if done_count == len(jobs) else 2)


def run_timing(args, *, loader=None) -> tuple[pathlib.Path, list[dict], int]:
    t0 = time.monotonic()
    all_shapes = dict(rq.targets(args.shape_set))
    if args.shapes:
        names = args.shapes.split(",")
        shapes = {n: all_shapes[n] for n in names}
    else:
        shapes = _select_timing_shapes(all_shapes)

    jobs = list(itertools.product(args.methods, shapes.keys(), args.seeds, args.particles))
    out = args.out_root / args.exp_id
    if args.dry_run:
        print(f"DRY RUN timing: {len(jobs)} cells ({len(args.methods)} methods x {len(shapes)} shapes x "
              f"{len(args.seeds)} seeds x {len(args.particles)} particle counts), pool={args.pool}, "
              f"repeats={args.repeats}, device={args.device}, out={out}")
        return out, [], 0

    code, ck = _code_files(args.methods)
    config = dict(
        mode="particle_timing", shape_set=args.shape_set,
        targets={s: hashlib.sha256(x.tobytes()).hexdigest() for s, x in sorted(shapes.items())},
        methods=args.methods, seeds=args.seeds, particles=args.particles,
        pool=args.pool, steps=args.steps, repeats=args.repeats, device=args.device, max_ratio=args.max_ratio,
    )
    fingerprint.prepare_run_dir(out, config, checkpoints=ck, code_files=code, resume=args.resume)

    cells_dir = out / "cells"
    cells_dir.mkdir(exist_ok=True)
    cache = SingleResidentPlannerCache(loader=loader)
    done_count = 0
    try:
        for method, shape, seed, n_p in jobs:
            key = {"method": method, "shape": shape, "seed": seed, "n_particles": n_p}
            cell_file = cells_dir / (hashlib.sha256(fingerprint.canonical_json(key).encode()).hexdigest()[:16] + ".json")
            if cell_file.exists():
                done_count += 1
                continue
            if (time.monotonic() - t0) / 60.0 >= args.max_minutes:
                break

            phi = shapes[shape]
            streams = rng_streams.RngStreams("RQ2", shape, seed)
            start = blind.common_start(streams, None).astype(np.float32)
            p_seed = streams.seed_of("planner") % (2**31 - 1)
            model = cache.get(method, args.steps, args.device)

            rows = []
            # Match E2.2T by warming the full pipeline once per cell.
            for rep in range(-1, args.repeats):
                bench_cells._sync(args.device)
                ts = time.perf_counter()
                fk = rq.sa.compute_phi_k(phi)
                raw = sample_with_mode(model, phi, n_p, args.pool, args.steps, start, p_seed,
                                       "fixed_particles_var_noise", args.device)
                cp_s1 = rq.project(raw, start)
                s1_curves = rq.sa.render_control_points(cp_s1, rq.B)
                rq.choose(s1_curves, fk, None, [])
                bench_cells._sync(args.device)
                dt = time.perf_counter() - ts
                if rep < 0:
                    continue
                rows.append({
                    "method": method, "shape": shape, "seed": seed, "n_particles": n_p,
                    "pool": args.pool, "steps": args.steps, "repeat": rep, "measured_seconds": dt,
                })
            del model
            _save_cell(cell_file, rows)
            done_count += 1
    finally:
        cache.clear()

    all_rows = []
    for cf in sorted(cells_dir.glob("*.json")):
        all_rows.extend(json.loads(cf.read_text(encoding="utf-8")))
    all_rows.sort(key=lambda r: (r["method"], r["n_particles"], r["shape"], r["seed"], r["repeat"]))
    if all_rows:
        _write_csv(out / "particle_timing.csv", all_rows)

    # Flag excessive timing dispersion without attributing it to a specific cause.
    by_cell = defaultdict(list)
    for r in all_rows:
        by_cell[(r["method"], int(r["n_particles"]))].append(float(r["measured_seconds"]))
    flagged = []
    cells_audit = {}
    for (m, n_p), vals in sorted(by_cell.items()):
        mn, med, mx = min(vals), statistics.median(vals), max(vals)
        ratio = mx / mn if mn > 0 else float("inf")
        bad = bool(ratio > args.max_ratio)
        cells_audit[f"{m}_M{n_p}"] = {"min_s": mn, "median_s": med, "max_s": mx, "max_over_min": ratio, "flagged": bad}
        if bad:
            flagged.append(f"{m}_M{n_p}")
    audit = {"max_ratio_limit": args.max_ratio, "flagged_cells": flagged, "cells": cells_audit}
    (out / "vram_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    status = {"total_cells": len(jobs), "complete_cells": done_count, "model_loads": cache.load_count, "paging_ok": not flagged}
    (out / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    if done_count < len(jobs):
        return out, all_rows, 2
    return out, all_rows, (0 if not flagged else 5)


def _load_panel(folder: pathlib.Path, mode: str) -> tuple[dict, list[dict]]:
    """Fail closed on partial, duplicate or unpaired cell grids before writing statistics."""
    spec = json.loads((folder / "manifest.json").read_bytes())["identity"]
    cfg = spec["config"]
    status = json.loads((folder / "status.json").read_bytes())
    if cfg["mode"] != f"particle_{mode}" or status["total_cells"] != status["complete_cells"]:
        raise ValueError(f"Incomplete or wrong run: {folder}")
    grid = list(itertools.product(cfg["methods"], cfg["targets"], cfg["seeds"], cfg["particles"]))
    if mode == "variance":
        tags = [(m,) for m in VARIANCE_MODES]
        fields = ("variance_mode",)
    elif mode == "timing":
        if not status["paging_ok"] or json.loads((folder / "vram_audit.json").read_bytes())["flagged_cells"]:
            raise ValueError("Flagged timing run")
        tags = [(str(i),) for i in range(cfg["repeats"])]
        fields = ("repeat",)
    else:
        tags = [(str(n), stage, "0") for n in (1, cfg["pool"]) for stage in ("S0", "S1")]
        tags += [(str(cfg["pool"]), "S3", str(k)) for k in cfg["budgets"] if k > 0]
        fields = ("pool", "stage", "iterations")
    expected = {(m, s, str(i), str(p), *tag) for m, s, i, p in grid for tag in tags}
    rows = _read_csv(folder / f"particle_{mode}.csv")
    for row in rows:
        key = tuple(row[k] for k in ("method", "shape", "seed", "n_particles", *fields))
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate row: {key}")
        expected.remove(key)
    if expected:
        raise ValueError(f"Missing {len(expected)} rows from {folder}")
    return spec, rows


def analyze_results(args) -> int:
    out = args.out
    spec, sweep_rows = _load_panel(args.sweep_run, "sweep")
    cfg = spec["config"]

    def optional(folder, mode):
        if folder is None:
            return []
        other, rows = _load_panel(folder, mode)
        oc = other["config"]
        if (other["code"] != spec["code"]
                or any(oc[k] != cfg[k] for k in ("shape_set", "steps", "pool", "device", "seeds"))
                or any(cfg["targets"].get(k) != v for k, v in oc["targets"].items())
                or any(spec["checkpoints"].get(m) != other["checkpoints"][m] for m in oc["methods"])):
            raise ValueError(f"Incompatible particle {mode} run")
        return rows

    var_rows = optional(args.variance_run, "variance")
    time_rows = optional(args.timing_run, "timing")
    out.mkdir(parents=True, exist_ok=False)

    # Group sweep rows by (method, pool, stage, iterations, n_particles)
    grouped: dict[tuple, dict[tuple, dict]] = defaultdict(dict)
    for r in sweep_rows:
        uk = (density(r["shape"]), r["shape"], int(r["seed"]))
        k = (r["method"], int(r["pool"]), r["stage"], int(r["iterations"]), int(r["n_particles"]))
        grouped[k][uk] = r

    methods = sorted({k[0] for k in grouped})
    particles = sorted({k[4] for k in grouped})
    if 256 not in particles:
        raise ValueError("Reference particle count M=256 is required in sweep_run")

    # 1. Paired ratios vs M=256 (Holm over non-256 levels per method x stage x pool x metric)
    contrasts = []
    arm_medians = []
    for method in methods:
        for (pool, stage, it) in sorted({(k[1], k[2], k[3]) for k in grouped if k[0] == method}):
            for n_p in particles:
                cell = grouped.get((method, pool, stage, it, n_p))
                if not cell:
                    continue
                row = {"method": method, "pool": pool, "stage": stage, "iterations": it, "n_particles": n_p}
                for col in ("E_arclen", "E_param", "length", "start_error", "pool_diversity", "jerk_constant"):
                    vals = {uk: float(r[col]) for uk, r in cell.items()}
                    _, u = paired_unit_differences(vals, dict.fromkeys(vals, 0.0))
                    ci = ae2.median_ci(u)
                    row[f"{col}_med"] = ci["estimate"]
                    row[f"{col}_lo"] = ci["lo"]
                    row[f"{col}_hi"] = ci["hi"]
                feas = {uk: float(r["feasible"] == "True") for uk, r in cell.items()}
                _, uf = paired_unit_differences(feas, dict.fromkeys(feas, 0.0))
                row["feasible_rate"] = float(np.mean(uf))
                row["n_units"] = len(uf)
                arm_medians.append(row)

            ref_cell = grouped.get((method, pool, stage, it, 256))
            if not ref_cell:
                continue
            for metric in ("E_arclen", "E_param"):
                fam = []
                for n_p in particles:
                    if n_p == 256:
                        continue
                    cell = grouped.get((method, pool, stage, it, n_p))
                    if not cell:
                        continue
                    x = {uk: math.log(float(r[metric])) for uk, r in cell.items()}
                    y = {uk: math.log(float(r[metric])) for uk, r in ref_cell.items()}
                    c = ae2.add_factor(ae2.contrast(
                        x, y, method=method, pool=pool, stage=stage, iterations=it,
                        metric=metric, n_particles=n_p, ref_particles=256,
                    ))
                    fam.append(c)
                if fam:
                    hl = holm([r["p"] for r in fam])
                    for r, pa, rj in zip(fam, hl["p_adj"], hl["reject"]):
                        r["p_holm"] = float(pa)
                        r["reject_holm"] = bool(rj)
                    contrasts.extend(fam)

    _write_csv(out / "particle_arm_medians.csv", arm_medians)
    _write_csv(out / "particle_contrasts_vs_256.csv", contrasts)

    # 2. Variance decomposition contrasts vs fixed_particles_var_noise
    var_summary = []
    if var_rows:
        vgrp: dict[tuple, dict[tuple, dict]] = defaultdict(dict)
        for r in var_rows:
            uk = (density(r["shape"]), r["shape"], int(r["seed"]))
            vgrp[(r["method"], int(r["n_particles"]), r["variance_mode"])][uk] = r
        for (method, n_p) in sorted({(k[0], k[1]) for k in vgrp}):
            base_cell = vgrp.get((method, n_p, "fixed_particles_var_noise"))
            if not base_cell:
                continue
            for vmode in VARIANCE_MODES:
                cell = vgrp.get((method, n_p, vmode))
                if not cell:
                    continue
                for col, is_log in (("E_arclen", True), ("E_param", True), ("pool_diversity", False), ("pool_selection_ratio_arclen", False)):
                    vals = {uk: (math.log(float(r[col])) if is_log else float(r[col])) for uk, r in cell.items()}
                    _, u = paired_unit_differences(vals, dict.fromkeys(vals, 0.0))
                    ci = ae2.median_ci(u)
                    entry = {
                        "method": method, "n_particles": n_p, "variance_mode": vmode, "column": col,
                        "n_units": len(u),
                        "median": math.exp(ci["estimate"]) if is_log else ci["estimate"],
                        "ci_lo": math.exp(ci["lo"]) if is_log else ci["lo"],
                        "ci_hi": math.exp(ci["hi"]) if is_log else ci["hi"],
                    }
                    if vmode != "fixed_particles_var_noise":
                        bvals = {uk: (math.log(float(r[col])) if is_log else float(r[col])) for uk, r in base_cell.items()}
                        c = ae2.contrast(vals, bvals)
                        entry["ratio_or_diff_vs_std"] = math.exp(c["median_diff"]) if is_log else c["median_diff"]
                        entry["diff_lo"] = math.exp(c["ci_lo"]) if is_log else c["ci_lo"]
                        entry["diff_hi"] = math.exp(c["ci_hi"]) if is_log else c["ci_hi"]
                        entry["p_raw"] = c["p"]
                    else:
                        entry["ratio_or_diff_vs_std"] = 1.0 if is_log else 0.0
                        entry["diff_lo"] = ""
                        entry["diff_hi"] = ""
                        entry["p_raw"] = ""
                    var_summary.append(entry)
        _write_csv(out / "particle_variance_summary.csv", var_summary)

    # 3. Timing summary
    time_summary = []
    if time_rows:
        per_shape = defaultdict(list)
        for r in time_rows:
            per_shape[(r["method"], int(r["n_particles"]), r["shape"])].append(float(r["measured_seconds"]))
        by_mn = defaultdict(list)
        for (m, n_p, _s), vals in per_shape.items():
            by_mn[(m, n_p)].append(statistics.median(vals))
        for (m, n_p), vals in sorted(by_mn.items()):
            time_summary.append({
                "method": m, "n_particles": n_p, "n_shapes": len(vals),
                "median_s": float(np.median(vals)), "min_s": float(min(vals)), "max_s": float(max(vals)),
            })
        _write_csv(out / "particle_timing_summary.csv", time_summary)

    _plot_particle_summary(out, contrasts, var_summary, time_summary)
    return 0


def _plot_particle_summary(out: pathlib.Path, contrasts: list[dict], var_summary: list[dict],
                           time_summary: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), facecolor="white")
    colors = {"dit630": "#00C853", "unet630": "#1565C0", "old500": "#FF6F00", "selfsup": "#7B1FA2"}

    def style(ax):
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.2, color="#888888", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#cccccc")
        ax.tick_params(colors="#555555", labelsize=8.5)

    max_pool = max((int(r["pool"]) for r in contrasts), default=16)
    pos_its = sorted({int(r["iterations"]) for r in contrasts if r["stage"] == "S3"})
    s3_it = pos_its[0] if pos_its else 25
    for ax, (stage, it, title) in zip(
        (axes[0, 0], axes[0, 1]),
        (("S1", 0, f"A. Raw S1 E_arclen Ratio vs. M=256 (N={max_pool})"),
         ("S3", s3_it, f"B. Adam K={s3_it} E_arclen Ratio vs. M=256 (N={max_pool})")),
    ):
        style(ax)
        ax.axhline(1.0, color="#444444", ls="--", lw=1.0)
        for m in sorted({r["method"] for r in contrasts}):
            sub = [r for r in contrasts if r["method"] == m and int(r["pool"]) == max_pool and r["stage"] == stage
                   and int(r["iterations"]) == it and r["metric"] == "E_arclen"]
            if not sub:
                continue
            pts = sorted([(r["n_particles"], r["factor"], r["factor_lo"], r["factor_hi"]) for r in sub] + [(256, 1.0, 1.0, 1.0)])
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, marker="o", lw=1.8, color=colors.get(m, "#333333"), label=m)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Conditioning Particles M")
        ax.set_ylabel("Paired E_arclen Ratio vs. M=256")
        ax.set_title(title, fontsize=10, fontweight="bold", color="#1A1A2E")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 0]
    style(ax)
    if var_summary:
        sub = [r for r in var_summary if r["column"] == "pool_diversity"]
        ms = sorted({r["method"] for r in sub})
        x = np.arange(len(ms))
        w = 0.25
        for idx, (vm, lab, col) in enumerate((
            ("fixed_particles_var_noise", "Fixed M, var noise", "#1565C0"),
            ("var_particles_fixed_noise", "Var M, fixed noise", "#FF6F00"),
            ("var_both", "Var both", "#00C853"),
        )):
            ys = []
            for m in ms:
                hit = [r["median"] for r in sub if r["method"] == m and r["variance_mode"] == vm]
                ys.append(hit[0] if hit else np.nan)
            ax.bar(x + (idx - 1) * w, ys, width=w, color=col, alpha=0.85, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels(ms)
        ax.legend(frameon=False, fontsize=8)
    ax.set_ylabel("Pool Pairwise RMS Diversity")
    ax.set_title("C. Pool Diversity: Flow Noise vs. Particle Sampling", fontsize=10, fontweight="bold", color="#1A1A2E")

    ax = axes[1, 1]
    style(ax)
    if time_summary:
        for m in sorted({r["method"] for r in time_summary}):
            sub = sorted([r for r in time_summary if r["method"] == m], key=lambda r: r["n_particles"])
            ax.plot([r["n_particles"] for r in sub], [r["median_s"] for r in sub],
                    marker="o", lw=1.8, color=colors.get(m, "#333333"), label=m)
        ax.set_xscale("log", base=2)
        ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel("Conditioning Particles M")
    ax.set_ylabel("Measured End-to-End Time (s, N=16, K=0)")
    ax.set_title("D. Inference Latency Scaling vs. Particle Count", fontsize=10, fontweight="bold", color="#1A1A2E")

    fig.suptitle("Conditioning Particle Sensitivity & Sampling Variance Decomposition (E2.8)",
                 fontsize=11.5, fontweight="bold", color="#1A1A2E", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out / "fig_particle_sensitivity.png", dpi=180, facecolor="white")
    plt.close(fig)


def parse_args(argv: list[str] | None = None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp, default_particles="32,64,128,256,512,1024"):
        sp.add_argument("--exp_id", required=True)
        sp.add_argument("--shape_set", default="VAL", choices=("VAL", "CONF25"))
        sp.add_argument("--shapes", default=None)
        sp.add_argument("--methods", default=",".join(DEFAULT_METHODS))
        sp.add_argument("--particles", default=default_particles)
        sp.add_argument("--seeds", default="0")
        sp.add_argument("--pool", type=int, default=16)
        sp.add_argument("--steps", type=int, default=16)
        sp.add_argument("--reference_id", default="e2_0_ref3000_val")
        sp.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        sp.add_argument("--max_minutes", type=float, default=60.0)
        sp.add_argument("--resume", action="store_true")
        sp.add_argument("--dry_run", action="store_true")
        sp.add_argument("--out_root", type=pathlib.Path, default=blind.DEFAULT_OUT_ROOT)

    sp_sw = sub.add_parser("sweep", help="Particle-count quality sweep (S0, S1, Adam K=25).")
    add_common(sp_sw)
    sp_sw.add_argument("--budgets", default="0,25")

    sp_va = sub.add_parser("variance", help="Particle-draw vs flow-noise variance decomposition.")
    add_common(sp_va, default_particles="256")

    sp_ti = sub.add_parser("timing", help="Clean single-model-resident warm timing vs particle count.")
    add_common(sp_ti)
    sp_ti.add_argument("--repeats", type=int, default=3)
    sp_ti.add_argument("--max_ratio", type=float, default=2.0)

    sp_an = sub.add_parser("analyze", help="Paired statistical analysis and figure generation (CPU).")
    sp_an.add_argument("--sweep_run", type=pathlib.Path, required=True)
    sp_an.add_argument("--variance_run", type=pathlib.Path, default=None)
    sp_an.add_argument("--timing_run", type=pathlib.Path, default=None)
    sp_an.add_argument("--out", type=pathlib.Path, required=True)

    a = p.parse_args(argv)
    if a.cmd in ("sweep", "variance", "timing"):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", a.exp_id):
            p.error("Invalid experiment ID")
        a.methods = a.methods.split(",")
        a.particles = [int(x) for x in a.particles.split(",")]
        a.seeds = [int(x) for x in a.seeds.split(",")]
        if hasattr(a, "budgets"):
            a.budgets = [int(x) for x in a.budgets.split(",")]
        axes = [a.methods, a.seeds, a.particles, getattr(a, "budgets", [])]
        if a.shapes:
            axes.append(a.shapes.split(","))
        if any(len(x) != len(set(x)) for x in axes) or not set(a.methods) <= set(DEFAULT_METHODS):
            p.error("Duplicate parameters or unsupported models")
        if (min(a.particles) <= 0 or a.pool < 2 or a.steps <= 0 or getattr(a, "repeats", 1) <= 0
                or min(getattr(a, "budgets", [0])) < 0 or not math.isfinite(a.max_minutes)
                or a.max_minutes <= 0 or not math.isfinite(getattr(a, "max_ratio", 2))
                or getattr(a, "max_ratio", 2) < 1):
            p.error("Invalid particle protocol or limits")
    return a


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    if a.cmd == "sweep":
        _, _, rc = run_sweep(a)
        return rc
    if a.cmd == "variance":
        _, _, rc = run_variance(a)
        return rc
    if a.cmd == "timing":
        _, _, rc = run_timing(a)
        return rc
    if a.cmd == "analyze":
        return analyze_results(a)
    raise ValueError(f"Unknown command: {a.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
