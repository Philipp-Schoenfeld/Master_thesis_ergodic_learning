"""Diverse, fast tour pools: a fairer simple competitor for N > 1 than the jittered `tsp_fill` copies.

`run_prior_quality.generate('tsp_fill', n)` repeats ONE tour n times and adds 0.01 control-point
jitter, and it spends most of its time in an exact 12-point dynamic programme in pure Python. Both
favour a generative prior in pool and wall-clock comparisons. This module keeps the tour rule of
`mission_baselines.tsp_path_fn(source='phi', fill=True)` and changes only two things:

  * every candidate gets its own tour (candidate 0 is the canonical one): the density is multiplied
    by log-normal cell noise and the suppression radius is drawn from MIN_DIST_RANGE;
  * tours use nearest neighbour + 2-opt instead of the exact programme (`exact_max=0`).

The `probe` command is an EXPLORATORY comparison on VAL (CPU only, stored network candidates, no
network inference, no GPU): raw and Adam-refined energies of the diverse tour pool and of pools that
mix tours with stored network candidates, paired by shape and start with the stored runs.

    python research_2026_12/tour_pool.py probe --out <new dir> --max_minutes 18
    python research_2026_12/tour_pool.py clock --out <new dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

# Fixed before the first evaluation; not tuned.
MIN_DIST = 0.10
MIN_DIST_RANGE = (0.07, 0.15)
FIELD_NOISE = 0.5
BUDGETS = (25, 50, 100, 150, 200)


def tour_pool(phi, start, n, seed, length, exact_max=0, diverse=True):
    """(n, 512, 2) tours through density maxima; candidate 0 is the unperturbed rule."""
    import torch
    import tsp_tour
    from mission_baselines import tsp_path_fn
    rng = np.random.default_rng(seed)
    st = torch.tensor(np.asarray(start), dtype=torch.float32)
    field = np.asarray(phi, dtype=np.float64)
    out = []
    solver = partial(tsp_tour.tsp_open_path, exact_max=exact_max)
    with patch.object(tsp_tour, "tsp_open_path", solver):
        for i in range(n if diverse else 1):
            if i == 0:
                f, dist = field, MIN_DIST
            else:
                f = field * np.exp(FIELD_NOISE * rng.standard_normal(field.shape))
                dist = float(rng.uniform(*MIN_DIST_RANGE))
            fn = tsp_path_fn(length, int(seed) % (2**31 - 1), min_dist=dist, source="phi", fill=True)
            out.append(fn(0, st, torch.tensor(f)).numpy())
    return np.stack(out) if diverse else np.repeat(np.stack(out), n, axis=0)


def mix(tours_cp, net_cp, n_tours, n):
    """First n_tours tour candidates followed by the first n - n_tours network candidates."""
    if not 0 <= n_tours <= n or len(tours_cp) < n_tours or len(net_cp) < n - n_tours:
        raise ValueError("Not enough candidates")
    return np.concatenate([tours_cp[:n_tours], net_cp[:n - n_tours]]).astype(np.float32)


def stored_candidates(run, method, pool):
    """(shape, seed) -> stored S1 control points of one arm."""
    out = {}
    for file in sorted((run / "cells").glob("*.json")):
        rows = json.loads(file.read_text(encoding="utf-8"))
        r = rows[0]
        if r["method"] == method and r["pool"] == pool:
            s1 = next(x for x in rows if x["stage"] == "S1")
            out[r["shape"], r["seed"]] = (np.asarray(s1["candidates_cp"], np.float32),
                                          np.asarray([r["start_x"], r["start_y"]], np.float32))
    return out


def _runtime():
    import torch
    from research_2026_12 import run_prior_quality as rq
    torch.set_num_threads(2)
    return torch, rq


def _tours(rq, phi, start, shape, seed, **kw):
    from research_2026_12 import rng_streams
    streams = rng_streams.RngStreams("RQ2", shape, seed)
    curves = tour_pool(phi, start, 16, streams.seed_of("planner") % (2**31 - 1), rq.LENGTH, **kw)
    return rq.project(curves, start)


def probe(a):
    _, rq = _runtime()
    started = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    net = stored_candidates(rq.blind.DEFAULT_OUT_ROOT / a.net_run, a.net, 16)
    shapes = dict(rq.targets("VAL"))
    cells = a.out / "cells"
    cells.mkdir(exist_ok=True)
    for shape, seed in sorted(net, key=lambda k: (k[1], k[0])):     # complete seeds first
        file = cells / f"{shape}_{seed}.json"
        if file.exists():
            continue
        if time.monotonic() - started > a.max_minutes * 60:
            print("Time budget reached; rerun to continue.")
            break
        phi, (net_cp, start) = shapes[shape], net[shape, seed]
        coeffs = rq.sa.compute_phi_k(phi)
        tours = _tours(rq, phi, start, shape, seed)
        arms = {"tours16": tours, "mix8": mix(tours, net_cp, 8, 16), "mix1": mix(tours, net_cp, 1, 16)}
        if seed == 0:
            arms["net_cpu_check"] = net_cp              # must reproduce the stored CUDA energies
        rows = []
        for arm, cp in arms.items():
            stages = [(0, rq.sa.render_control_points(cp, rq.B))]
            stages += list(rq.solve("adam", cp, phi, coeffs[0], start, list(BUDGETS), "cpu"))
            for k, x in stages:
                rows.append(dict(shape=shape, seed=seed, arm=arm, iterations=k,
                                 **rq.describe(x, coeffs, start, None, [])))
        file.write_text(json.dumps(rows), encoding="utf-8")
        print(shape, seed, flush=True)
    rows = [r for f in sorted(cells.glob("*.json")) for r in json.loads(f.read_text(encoding="utf-8"))]
    rq.write_csv(a.out / "probe.csv", rows)


def clock(a):
    """Warm CPU seconds of pool generation + projection for the old and the fast tour code."""
    _, rq = _runtime()
    a.out.mkdir(parents=True, exist_ok=True)
    shapes = dict(rq.targets("VAL"))
    net = stored_candidates(rq.blind.DEFAULT_OUT_ROOT / a.net_run, a.net, 16)
    rows = []
    variants = {"one_exact": dict(exact_max=12, diverse=False), "one_2opt": dict(diverse=False),
                "diverse16_2opt": dict()}
    for shape in sorted(shapes):
        start = net[shape, 0][1]
        for name, kw in variants.items():
            for rep in range(3):
                t = time.perf_counter()
                _tours(rq, shapes[shape], start, shape, 0, **kw)
                rows.append(dict(shape=shape, variant=name, repeat=rep, seconds=time.perf_counter() - t))
    with (a.out / "clock.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for name in variants:
        v = [r["seconds"] for r in rows if r["variant"] == name and r["repeat"]]
        print(name, f"median {np.median(v):.4f} s, max {np.max(v):.4f} s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["probe", "clock"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--net_run", default="e6_2_cfg_val")
    p.add_argument("--net", default="dit630_c1")
    p.add_argument("--max_minutes", type=float, default=18)
    a = p.parse_args()
    dict(probe=probe, clock=clock)[a.command](a)


if __name__ == "__main__":
    main()
