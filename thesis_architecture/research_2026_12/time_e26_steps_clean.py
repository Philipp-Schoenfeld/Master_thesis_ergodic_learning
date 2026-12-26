"""Single-model-resident step-timing runner for E2.6.

Why this wrapper exists:
    ``run_prior_quality.planner(method, steps, device)`` caches by ``(method, steps, device)``
    with ``maxsize=4``. Five step counts cycle through all four slots in the original run.
    WDDM paging is a possible explanation for the timing dispersion, not directly measured.

How this runner avoids paging without modifying locked ``run_prior_quality.py``:
    1. Iterates in method-outer order ``(method, shape, seed, pool, steps)``, loading each
       checkpoint once across the entire run.
    2. Patches ``run_prior_quality.planner`` in-process with a single-resident loader that
       mutates ``model.steps = int(steps)`` in place instead of reloading identical weights.
    3. Explicitly frees the previous model (``del``, ``gc.collect()``, ``torch.cuda.empty_cache()``)
       whenever ``method`` switches.
    4. Records the wrapper hash in the config, preserving the shared code map checked
       by ``analyze_e2_ext.py steps --time_run <exp_id>``. Writes ``timing.csv``,
       ``thresholds.csv``, and ``status.json``, plus ``vram_audit.json`` with a post-run
       ``max/min`` dispersion check (exit code 5 if the threshold is exceeded).
"""
from __future__ import annotations

import argparse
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
from unittest.mock import patch

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import run_prior_quality as rq  # noqa: E402
import time_end_to_end as te  # noqa: E402
from research_2026_12 import fingerprint, rng_streams  # noqa: E402
from research_2026_12 import run_blind_missions as blind  # noqa: E402


class SingleResidentPlannerCache:
    """Keep at most one loaded planner in memory and update ``.steps`` in place."""

    def __init__(self, loader=None):
        self._loader = loader or rq.registry.load_2d_planner
        self._key: tuple[str, str] | None = None
        self._model = None
        self.load_count = 0

    def get(self, method: str, steps: int, device: str):
        key = (method, str(device))
        if self._key != key:
            self.clear()
            self._model = self._loader(method, steps=int(steps), device=device)
            self._key = key
            self.load_count += 1
        elif method != "selfsup":  # E2.8 also uses the single-pass generator, which has no ODE steps.
            if not hasattr(self._model, "steps"):
                raise AttributeError(f"Planner for {method!r} has no mutable 'steps' attribute")
            self._model.steps = int(steps)
        return self._model

    def clear(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            self._key = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _code_files_like_rq(methods: list[str]) -> tuple[dict, dict]:
    files = blind.code_files()
    for name in (
        "run_prior_quality", "peak_shapes", "build_reference", "time_end_to_end", "bench_cells",
        "solver_adapters", "sun_refine", "tsvec_svgd", "obstacles", "tsp_tour",
        "apply_cfm_belief", "ergodic_solver", "run_phase1_init_sensitivity",
        "flow_matching_cond_particles_start", "flow_matching_cond_particles_dit",
    ):
        for folder in (
            _HERE, blind._ARCH, blind._EVAL, blind._EVAL / "phase01_multisolver",
            blind._ARCH / "exploration", blind._ARCH / "exploration/common",
            blind._ARCH / "ergodic_dataset_generator",
        ):
            path = folder / (name + ".py")
            if path.exists():
                files[path.name] = path
    ck = {k: v for k, v in blind.checkpoint_files().items() if k in methods}
    return files, ck


def parse_args(argv: list[str] | None = None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp_id", required=True, help="Output folder name under runs/.")
    p.add_argument("--shape_set", default="VAL", choices=("VAL", "CONF25", "stress", "PEAK36"))
    p.add_argument("--shapes", default=None, help="Optional comma-separated subset of shape names.")
    p.add_argument("--methods", default="dit630,unet630,old500", help="Comma-separated model names.")
    p.add_argument("--solvers", default="adam", help="Comma-separated solver names.")
    p.add_argument("--pools", default="1,16", help="Comma-separated pool sizes.")
    p.add_argument("--steps", default="4,8,16,32,100", help="Comma-separated ODE step counts.")
    p.add_argument("--budgets", default="25", help="Comma-separated positive solver budgets.")
    p.add_argument("--seeds", default="0", help="Comma-separated seeds.")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--obstacles", default="none", choices=("none", "narrow_gate", "diagonal_barrier", "u_trap", "dice6"))
    p.add_argument("--reference_id", default="e2_0_ref3000_val")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max_minutes", type=float, default=60.0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--dry_run", action="store_true", help="Print planned cells and exit without writing.")
    p.add_argument("--max_ratio", type=float, default=2.0,
                   help="Fail with exit code 5 if any N>=16 net cell has max/min timing > max_ratio.")
    p.add_argument("--out_root", type=pathlib.Path, default=blind.DEFAULT_OUT_ROOT,
                   help="Parent directory for exp_id (default: standard runs/ folder).")
    a = p.parse_args(argv)
    a.methods = a.methods.split(",")
    a.solvers = a.solvers.split(",")
    a.pools = [int(x) for x in a.pools.split(",")]
    a.steps = [int(x) for x in a.steps.split(",")]
    a.budgets = [int(x) for x in a.budgets.split(",")]
    a.seeds = [int(x) for x in a.seeds.split(",")]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", a.exp_id):
        p.error("Invalid experiment ID")
    if not set(a.methods) <= {"old500", "unet630", "dit630"} or a.solvers != ["adam"]:
        p.error("E2.6 supports only the three CFM models and Adam")
    if any(len(set(xs)) != len(xs) for xs in (a.methods, a.steps, a.seeds, a.pools, a.budgets)):
        p.error("Duplicate cell parameters")
    if (min(a.steps + a.pools + [a.repeats]) <= 0 or min(a.budgets) < 0
            or not math.isfinite(a.max_ratio) or a.max_ratio < 1
            or not math.isfinite(a.max_minutes) or a.max_minutes <= 0):
        p.error("Invalid steps, pools, repeats, budgets or limits")
    a.independent = False
    a.tsvec_beta = 1.0
    a.tsvec_coupling = "fixed"
    a.fixed_start_seed = None
    if a.smoke:
        a.seeds = a.seeds[:1]
        a.budgets = [min(a.budgets)]
    return a


def _audit_paging(rows: list[dict], max_ratio: float) -> tuple[dict, bool]:
    by_cell: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        key = (r["method"], int(r["pool"]), int(r["steps"]), int(r["iterations"]))
        seconds = float(r["measured_seconds"])
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid measured time for {key}")
        by_cell[key].append(seconds)
    cells = {}
    flagged = []
    for k, vals in sorted(by_cell.items()):
        mn, med, mx = min(vals), statistics.median(vals), max(vals)
        ratio = mx / mn if mn > 0 else float("inf")
        bad = bool(k[1] >= 16 and k[0] in blind.NETS and ratio > max_ratio)
        entry = {"min_s": mn, "median_s": med, "max_s": mx, "max_over_min": ratio, "flagged": bad}
        cells[f"{k[0]}_N{k[1]}_st{k[2]}_it{k[3]}"] = entry
        if bad:
            flagged.append(f"{k[0]}_N{k[1]}_st{k[2]}_it{k[3]}")
    return {"max_ratio_limit": max_ratio, "flagged_cells": flagged, "cells": cells}, len(flagged) == 0


def run_clean_timing(argv: list[str] | None = None, *, loader=None) -> tuple[pathlib.Path, list[dict], int]:
    a = parse_args(argv)
    started = time.monotonic()
    shapes = dict(rq.targets(a.shape_set))
    if a.shapes:
        names = a.shapes.split(",")
        if len(set(names)) != len(names):
            raise ValueError("Repeated target name")
        shapes = {name: shapes[name] for name in names}
    else:
        names = sorted(shapes.keys() - {"greek_upper_0"})
        shapes = {names[i]: shapes[names[i]] for i in np.linspace(0, len(names) - 1, 10, dtype=int)}

    # Method-outer order guarantees each checkpoint is loaded at most once across all shapes/steps.
    jobs = list(itertools.product(a.methods, shapes.keys(), a.seeds, a.pools, a.steps))
    if a.dry_run:
        print(f"DRY RUN: {len(jobs)} cells ({len(a.methods)} methods x {len(shapes)} shapes x "
              f"{len(a.seeds)} seeds x {len(a.pools)} pools x {len(a.steps)} steps), "
              f"device={a.device}, out={a.out_root / a.exp_id}")
        return a.out_root / a.exp_id, [], 0

    obstacle, walls = rq.layout(a.obstacles)
    out = a.out_root / a.exp_id
    # Match run_prior_quality.run("timing") config keys exactly so analyze_e2_ext accepts the manifest.
    rq_keys = {
        "exp_id", "shape_set", "shapes", "methods", "solvers", "pools", "steps", "budgets",
        "seeds", "repeats", "obstacles", "reference_id", "device", "smoke", "independent",
        "fixed_start_seed",
    }
    config = {k: getattr(a, k) for k in rq_keys}
    config.update(
        mode="timing",
        targets={s: hashlib.sha256(x.tobytes()).hexdigest() for s, x in shapes.items()},
        observation="known density",
        start_family="RQ2",
        obstacle_weight=1000.0,
        jitter_sigma=0.01,
        solver_weighting="arc except Sun and param reference",
        beta=dict(adam=100, tsvec=1),
        grid=64,
        particles=256,
        cfg=2.0,
        length=rq.LENGTH,
        torch_version=str(torch.__version__),
        numpy_version=np.__version__,
        gpu=torch.cuda.get_device_name() if a.device == "cuda" else None,
    )
    refs = rq.read_reference(a, config) if a.reference_id else {}
    files, ck = _code_files_like_rq(a.methods)
    extra = {
        "wrapper": "time_e26_steps_clean.py",
        "wrapper_sha256": fingerprint.file_sha256(__file__),
        "single_model_resident": True,
        "job_order": "method_outer",
    }
    # extra alone is informational and ignored by the resume check.
    config.update(timing_wrapper_sha256=extra["wrapper_sha256"], max_ratio=a.max_ratio)
    fingerprint.prepare_run_dir(out, config, checkpoints=ck, code_files=files, resume=a.resume, extra=extra)
    cells_dir = out / "cells"
    cells_dir.mkdir(exist_ok=True)
    ignore = out / ".gitignore"
    if not ignore.exists():
        ignore.write_text("cells/\n*.partial\n", encoding="ascii")

    cache = SingleResidentPlannerCache(loader=loader)
    rows: list[dict] = []
    hits: list[dict] = []
    peak_vram_by_method: dict[str, float] = {}

    try:
        with patch.object(rq, "planner", cache.get):
            prev_method = None
            for idx, (method, shape, seed, n, steps) in enumerate(jobs):
                if method != prev_method:
                    cache.clear()
                    if a.device == "cuda" and torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    prev_method = method
                streams = rng_streams.RngStreams("RQ2", shape, seed)
                start = rq.target_start(a, shape, seed, obstacle)
                meta = dict(
                    shape=shape, seed=seed, start_x=float(start[0]), start_y=float(start[1]),
                    layout=a.obstacles, method=method, pool=n, steps=steps,
                )
                cell_file = cells_dir / (
                    hashlib.sha256(fingerprint.canonical_json(meta).encode()).hexdigest()[:24] + ".json"
                )
                if not cell_file.exists():
                    if time.monotonic() - started >= a.max_minutes * 60.0:
                        print("Time budget reached. Continue with --resume.", flush=True)
                        break
                    print(f"[{idx + 1}/{len(jobs)}] {method} {shape} s={seed} N={n} steps={steps}", flush=True)
                    data = [
                        dict(meta, **item)
                        for item in te.timing(a, method, n, steps, shapes[shape], start, streams, obstacle, walls)
                    ]
                    temp = cell_file.with_suffix(".partial")
                    temp.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
                    temp.replace(cell_file)
                    if a.device == "cuda" and torch.cuda.is_available():
                        peak = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
                        peak_vram_by_method[method] = max(peak_vram_by_method.get(method, 0.0), peak)
                data = json.loads(cell_file.read_text(encoding="utf-8"))
                expected = set(itertools.product([0] + rq.checkpoints("adam", a.budgets), range(a.repeats)))
                if (len(data) != len(expected)
                        or {(item["iterations"], item["repeat"]) for item in data} != expected
                        or any(item["solver"] != "adam" or any(item[k] != v for k, v in meta.items())
                               for item in data)):
                    raise ValueError(f"Incomplete or mismatched timing cell: {cell_file}")
                for row in data:
                    row.pop("winner_xy", None)
                    row.pop("candidates_cp", None)
                    if refs:
                        for metric, ref in refs[shape, seed].items():
                            row["R_" + metric] = ref
                            row["log_ratio_" + metric] = float(np.log(row[metric] / ref)) if ref else None
                            row["beats_" + metric] = (
                                row[metric] < ref and (obstacle is None or row["feasible"])
                            ) if ref else None
                if refs:
                    hits.extend(dict(meta, **h) for h in rq.timed_endpoints(data, refs[shape, seed]))
                rows.extend(data)
    finally:
        cache.clear()

    rq.write_csv(out / "timing.csv", rows)
    rq.write_csv(out / "thresholds.csv", hits)
    complete = len({(r["shape"], r["seed"], r["method"], r["pool"], r["steps"]) for r in rows})
    status = dict(total_cells=len(jobs), complete_cells=complete)
    (out / "status.json").write_text(json.dumps(status), encoding="utf-8")

    audit, clean = _audit_paging(rows, a.max_ratio)
    audit["model_loads"] = cache.load_count
    audit["peak_vram_mib"] = peak_vram_by_method
    (out / "vram_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    exit_code = 0 if (complete == len(jobs) and clean) else (5 if not clean else 2)
    return out, rows, exit_code


def main(argv: list[str] | None = None) -> int:
    _, _, code = run_clean_timing(argv)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
