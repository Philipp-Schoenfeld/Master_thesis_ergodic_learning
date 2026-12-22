"""RQ2 paired candidate pools and convergence checkpoints. Run from the repository root."""
import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import re
import sys
import time
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from research_2026_12 import run_blind_missions as blind
from research_2026_12 import bench_cells, confirm_shapes, fingerprint, rng_streams
import model_registry as registry
import solver_adapters as sa

METHODS = (*blind.NETS, "ray", "rw", "tsp_fill", "lawn")
SOLVERS = ("adam", "tsvec", "sun")
B = sa.bspline_basis().copy()
LENGTH = 6.1
PILOT_ROOT = blind._REPO.parent / "unet2-worktree/thesis_architecture"
PILOTS = ("unet2_s42_u13320", "dit6_s42_u9990")
PILOT_MANIFEST = PILOT_ROOT / "evaluation_snapshots/e3b/manifest.json"


def targets(split):
    if split == "PEAK36":
        from research_2026_12 import peak_shapes
        return peak_shapes.load_peak36(64)
    if split == "CONF25":
        return confirm_shapes.load_conf25(64)
    if split == "stress":
        import stress_shapes
        result = []
        for s in stress_shapes.build(6):
            grid = stress_shapes.island_grids(s["shape_def"], s["islands"], 64).sum(0)
            result.append((s["name"], (grid / grid.max()).astype(np.float32)))
        return result
    with confirm_shapes.ro_db.ro_connect(confirm_shapes.DB) as db:
        return [(name, confirm_shapes.grid(json.loads(params), 64)) for name, params in
                db.execute("SELECT DISTINCT shape_name,density_params FROM ergodic_pairs "
                           "WHERE split='val' ORDER BY shape_name")]


def layout(name):
    if name == "none":
        return None, []
    if name == "dice6":
        import workspace_obstacles
        return workspace_obstacles.make_obstacles(name), []
    from run_phase1_init_sensitivity import build_hard_obstacle_scenarios
    case = next(c for c in build_hard_obstacle_scenarios() if c["name"] == name)
    return case["obstacle"], case["wall_segments"]


@lru_cache(maxsize=4)
def planner(method, steps, device):
    if method in PILOTS:
        # Use the worktree's Stage A registry and snapshot identity validation.
        spec = importlib.util.spec_from_file_location("pilot_registry", PILOT_ROOT /
            "evaluation_full_matrix/phase01_multisolver/model_registry.py")
        module = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(PILOT_ROOT/"exploration"), str(PILOT_ROOT), *sys.path]):
            spec.loader.exec_module(module)
            module.register_manifest(PILOT_MANIFEST)
            return module.load_2d_planner(method, steps=steps, device=device)
    return registry.load_2d_planner(method, steps=steps, device=device)


@torch.no_grad()
def generate(method, n, steps, phi, start, streams, device):
    seed = streams.seed_of("planner") % (2**31 - 1)
    rng = np.random.default_rng(seed)
    st = torch.tensor(start, dtype=torch.float32)
    if method in (*blind.NETS, *PILOTS):
        model = planner(method, steps, device)
        parts = registry.sample_particles_from_grid(phi, 256, seed=seed, device=device)
        torch.manual_seed(seed)
        if getattr(model, "start_cond", False) and not getattr(model, "start_inpaint", False):
            # The legacy sampler unconditionally overwrites CP0 after Euler integration.
            # Recover its pre-overwrite value from the final CFG velocity.
            last = []

            def capture(module, inputs, output):
                last[:] = [inputs[0], output[0]]

            with model.model.register_forward_hook(capture):
                cps = model.plan(parts, n_candidates=n, start=st.to(device))
            state, velocity = last
            cond, null = velocity.chunk(2)
            raw = state[:n] + (null + model.cfg_weight * (cond-null)) * (1./steps)
            torch.testing.assert_close(raw[:, 1:], cps[:, 1:], atol=1e-6, rtol=0.)
            cps = raw
        else:
            cps = model.plan(parts, n_candidates=n, start=st.to(device))
        return model.render(cps).cpu().numpy()
    if method == "rw":
        return registry.make_random_walks(start, n, rng=rng, walk_len=LENGTH)
    if method == "ray":
        from init_baselines import linear_ray_path
        angles = rng.uniform(0, 360) + np.arange(n) * 360 / n
        return torch.stack([linear_ray_path(start, a % 360, LENGTH) for a in angles]).numpy()
    from mission_baselines import tsp_path_fn
    fn = (blind.lawn_fn(LENGTH, 1) if method == "lawn" else
          tsp_path_fn(LENGTH, seed, source="phi", fill=True))
    curve = fn(0, st, torch.tensor(phi)).numpy()
    return np.repeat(sa.resample_constant_speed(curve[None]), n, axis=0)


def project(raw, start, jitter=None):
    cp = sa.fit_control_points(sa.resample_constant_speed(raw), B)
    if jitter is not None:
        cp[:, 1:] += jitter.normal(0, .01, cp[:, 1:].shape)
    cp[:, 0] = start
    return cp


def repair(cp, obstacle, device):
    import obstacles
    # Count actual gradient evaluations, including the final tolerance check per circle.
    bench_cells._sync(device)
    t = time.perf_counter()
    calls = 0
    original = obstacles.curve_repulsion_grad

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    with patch.object(obstacles, "curve_repulsion_grad", counted):
        fixed = obstacles.polish_out_of_obstacle(torch.tensor(cp, device=device), obstacle,
                                                 torch.tensor(B, device=device), max_iters=250)
    fixed = fixed.cpu().numpy()
    fixed[:, 0] = cp[:, 0]
    return fixed, calls, time.perf_counter() - t


def solve(name, cp, phi, fk, start, budgets, device, arc=True, obstacle=None,
          record=True, independent=False, tsvec_beta=1., tsvec_coupling="fixed"):
    """Yield rendered positive budgets. No time interpolation, no cross-init batching.

    ``independent`` uncouples every SVGD solver; ``tsvec_coupling='none'`` uncouples only TSVEC
    (E2.1-T, decisions.md 22.12. 01:00). The defaults reproduce the E2.1/E2.5/E2.7 runs.
    """
    if tsvec_coupling not in ("fixed", "none") or not (np.isfinite(tsvec_beta) and tsvec_beta > 0):
        raise ValueError("Invalid TSVEC options")
    if not budgets:
        return
    k = budgets[-1]
    if name == "sun":
        from common.sun_refine import run_batch
        if obstacle is not None:
            raise ValueError("Sun is excluded from obstacle experiments")
        out = run_batch(sa.render_control_points(cp, B), np.repeat(phi[None], len(cp), 0),
                        np.tile(start, (len(cp), 1)), k, B.shape[1], record=record)
        for i in budgets if record else [k]:
            fitted = np.array(out["log"][:, i-1] if record else out["final_cps"], copy=True)
            if not np.allclose(fitted[:, 0], start, atol=1e-6, rtol=0):
                raise ValueError("Sun fit lost the start pin")
            yield i, sa.render_control_points(fitted, B)
        return
    from common.adam_svgd import AdamSvgd
    from common.tsvec_svgd import TsvecSvgd
    coupled = len(cp) > 1 and not independent
    kw = dict(B=B, K=10, device=device, obstacles=obstacle,
              w_obstacle=1000. if obstacle is not None else 0., arclen_weights=arc)
    solver = (AdamSvgd(**kw, beta=100., use_kernel=coupled) if name == "adam" else
              TsvecSvgd(**kw, beta=tsvec_beta,
                        kernel="fixed" if coupled and tsvec_coupling == "fixed" else "none"))
    out = solver.run(cp.copy(), fk.copy(), k, record=record, start=start.copy())
    for i in budgets if record else [k]:
        state = out["log"][i] if record else out["final"]
        yield i, sa.render_control_points(state.cpu().numpy(), B)


def smoothness(x):
    result = {}
    for kind, y in (("param", x), ("constant", sa.resample_constant_speed(x[None])[0])):
        y = y.astype(float)
        for order, label in ((2, "acc"), (3, "jerk")):
            v = np.diff(y, n=order, axis=0) * (len(y)-1)**order
            result[f"{label}_{kind}"] = float(np.sqrt(np.mean(np.sum(v*v, axis=1))))
    a = np.diff(x.astype(float), axis=0)
    u, v = a[:-1], a[1:]
    denom = np.prod([np.linalg.norm(w, axis=1) for w in (u, v, u+v)], axis=0)
    cross = np.abs(u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0])
    result["curvature_p95"] = float(np.percentile(np.divide(
        2*cross, denom, out=np.zeros_like(cross), where=denom > 1e-14), 95))
    return result


def violations(x, obstacle, walls):
    if obstacle is None:
        return np.zeros(len(x), bool)
    import workspace_obstacles as wo
    centers, radii, _ = wo.arrays(obstacle)
    # Exact segment-circle intersections on the rendered polyline.
    a = x[:, :-1, None, :].astype(float)
    v = np.diff(x.astype(float), axis=1)[:, :, None, :]
    w = centers - a
    t = ((v*w).sum(-1) / np.maximum((v*v).sum(-1), 1e-20)).clip(0, 1)
    hit = (np.linalg.norm(w - t[..., None]*v, axis=-1) < radii).any(axis=(1, 2))
    return hit | sa.wall_crossing_batch(x, walls)


def choose(x, coeffs, obstacle, walls, metric="E_arclen"):
    if not np.isfinite(x).all():
        raise ValueError("Non-finite curve")
    score = (sa.ergodic_arclen_batch if metric == "E_arclen" else sa.ergodic_param_batch)(x, *coeffs)
    hits = violations(x, obstacle, walls)
    valid = ~hits & (sa.out_of_domain_frac_batch(x) == 0)
    eligible = valid if obstacle is not None and valid.any() else np.ones(len(x), bool)
    idx = int(np.argmin(np.where(eligible, score, np.inf)))
    return idx, valid, hits


def describe(x, coeffs, start, obstacle, walls, previous=None, metric="E_arclen"):
    j, valid, hits = choose(x, coeffs, obstacle, walls, metric)
    y = x[j]
    return dict(winner=j, E_param=float(sa.ergodic_param_batch(x[j:j+1], *coeffs)[0]),
                E_arclen=float(sa.ergodic_arclen_batch(x[j:j+1], *coeffs)[0]),
                length=float(sa.path_length_batch(x[j:j+1])[0]),
                start_error=float(np.linalg.norm(y[0]-start)),
                feasible=bool(valid[j] and np.linalg.norm(y[0]-start) <= 1e-6),
                spatially_valid_count=int(valid.sum()), collision=bool(hits[j]),
                outside=float(sa.out_of_domain_frac_batch(x[j:j+1])[0]),
                boundary=int((np.minimum(y, 1-y).min(axis=1) < .01).sum()),
                correction=float(np.linalg.norm(y-previous[j], axis=1).mean()) if previous is not None else 0.,
                **smoothness(y))


def initial(a, method, n, steps, phi, start, streams, obstacle):
    raw = generate(method, n, steps, phi, start, streams, a.device)
    noise = (np.random.default_rng(streams.seed_of("solver"))
             if n > 1 and method in ("lawn", "tsp_fill") else None)
    cp = project(raw, start, noise)
    projected = sa.render_control_points(cp, B)
    calls, seconds = 0, 0.
    if obstacle is not None:
        cp, calls, seconds = repair(cp, obstacle, a.device)
    return raw, projected, cp, calls, seconds


def curves(a, method, n, steps, phi, start, streams, obstacle, walls):
    coeffs = sa.compute_phi_k(phi)
    raw, projected, cp, calls, seconds = initial(a, method, n, steps, phi, start, streams, obstacle)
    base = sa.render_control_points(cp, B)

    def row(stage, solver, k, x, prev, pool_cp=None):
        metrics = describe(x, coeffs, start, obstacle, walls, prev)
        j = metrics["winner"]
        extra = {} if pool_cp is None else dict(candidates_cp=np.asarray(pool_cp, np.float32).tolist())
        return dict(stage=stage, solver=solver, iterations=k, winner_xy=x[j].tolist(),
                    raw_start_error=float(np.linalg.norm(raw[j, 0]-start)),
                    polish_grad_calls=calls if stage == "S2" else 0,
                    polish_seconds=seconds if stage == "S2" else 0., **extra, **metrics)

    # E2.7 needs S1 of the *final* winner index (jerk, component transitions), which can differ
    # from the S1 winner, so the cell JSON keeps every candidate's control points (not the CSV).
    yield row("S0", "none", 0, raw, None)
    yield row("S1", "none", 0, projected, raw,
              cp if obstacle is None else sa.fit_control_points(projected, B))
    if obstacle is not None:
        yield row("S2", "none", 0, base, projected, cp)
    for name in a.solvers:
        budgets = checkpoints(name, a.budgets)
        for k, x in solve(name, cp, phi, coeffs[0], start, budgets, a.device, obstacle=obstacle,
                          **tsvec_kwargs(a)):
            yield row("S3", name, k, x, base)


def tsvec_kwargs(a):
    return dict(tsvec_beta=getattr(a, "tsvec_beta", 1.), tsvec_coupling=getattr(a, "tsvec_coupling", "fixed"))


def tsvec_overrides(a):
    """Non-default TSVEC options for config and cell meta; empty for the defaults, so the
    fingerprints and cell file names of all earlier runs stay unchanged."""
    kw = tsvec_kwargs(a)
    if kw == dict(tsvec_beta=1., tsvec_coupling="fixed"):
        return {}
    return kw


def checkpoints(name, budgets):
    return sorted({min(k, 600) if name == "sun" else k for k in budgets if k})


def first_hit(rows, metric, reference, factor, horizon):
    """First observed crossing at a checkpoint, with administrative censoring."""
    if not reference > 0 or not rows or max(r["iterations"] for r in rows) != horizon:
        raise ValueError("Invalid reference or incomplete trace")
    events = [r["iterations"] for r in rows if r[metric] <= reference * factor
              and (r.get("layout", "none") == "none" or r["feasible"])]
    return (min(events), True) if events else (horizon, False)


def endpoints(rows, references):
    """Keep the original denominator even when an endpoint beats the reference."""
    for metric in ("E_param", "E_arclen"):
        ref = references[metric]
        if ref is None:
            continue
        base = next(r for r in rows if r["stage"] == ("S1" if r["layout"] == "none" else "S2"))
        for solver in sorted({r["solver"] for r in rows if r["stage"] == "S3"}):
            trace = [base] + [r for r in rows if r["solver"] == solver]
            horizon = max(r["iterations"] for r in trace)
            for factor in (2., 1.5, 1.1):
                k, event = first_hit(trace, metric, ref, factor, horizon)
                yield dict(solver=solver, metric=metric, factor=factor, horizon=horizon,
                           iterations=k, event=event, R_frozen=ref)


def timed_endpoints(rows, references):
    """Observed time at first successful budget, or at the last budget if censored."""
    for solver in sorted({r["solver"] for r in rows}):
        for repeat in sorted({r["repeat"] for r in rows}):
            trace = [r for r in rows if r["solver"] == solver and r["repeat"] == repeat]
            horizon = max(r["iterations"] for r in trace)
            for metric, ref in references.items():
                if ref is None:
                    continue
                for factor in (2., 1.5, 1.1):
                    k, event = first_hit(trace, metric, ref, factor, horizon)
                    t = next(r["measured_seconds"] for r in trace if r["iterations"] == k)
                    yield dict(solver=solver, metric=metric, factor=factor, horizon=horizon,
                               iterations=k, event=event, R_frozen=ref, repeat=repeat,
                               measured_seconds=t)


def extended_reference(rows):
    """Secondary envelope from comparable final endpoints, never used to set thresholds."""
    groups = {}
    for r in rows:
        if r["stage"] != "S3":
            continue
        key = tuple(r[k] for k in ("shape", "seed", "layout", "method", "pool", "steps", "solver"))
        if key not in groups or groups[key]["iterations"] < r["iterations"]:
            groups[key] = r
    by_target = {}
    for key, row in groups.items():
        by_target.setdefault(key[:3], []).append(row)
    for (shape, seed, layout_name), finals in by_target.items():
        valid = [r for r in finals if layout_name == "none" or r["feasible"]]
        for metric in ("E_param", "E_arclen"):
            frozen = finals[0]["R_"+metric]
            energies = [r[metric] for r in valid]
            values = energies + ([frozen] if frozen is not None else [])
            yield dict(shape=shape, seed=seed, layout=layout_name, metric=metric,
                       R_frozen=frozen, R_extended=min(values, default=None), eligible=len(valid),
                       better=sum(e < frozen for e in energies) if frozen is not None else None)


def start_seed(a, seed):
    """Seed of the start stream; differs from ``seed`` only with --fixed_start_seed."""
    fixed = getattr(a, "fixed_start_seed", None)
    return seed if fixed is None else fixed


def target_start(a, shape, seed, obstacle):
    """Common truth-independent RQ2 start, except E2.7-P, which starts on the main mode."""
    if a.shape_set == "PEAK36":
        from research_2026_12 import peak_shapes
        return peak_shapes.start_of(shape)
    return blind.common_start(rng_streams.RngStreams("RQ2", shape, start_seed(a, seed)),
                              obstacle).astype(np.float32)


def read_reference(a, config):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", a.reference_id):
        raise ValueError("Invalid reference ID")
    folder = blind.DEFAULT_OUT_ROOT / a.reference_id
    src = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    cfg = src["identity"]["config"]
    if config["mode"] == "reference" and (not a.stability or cfg["stability"]):
        raise ValueError("Compare the stability run to the original eight restarts")
    # R* is an Adam-only reference, so only the Adam beta has to match (TSVEC beta may differ).
    if cfg["mode"] != "reference" or cfg["beta"]["adam"] != config["beta"]["adam"] or any(
            cfg[k] != config[k] for k in ("smoke", "shape_set", "obstacles", "grid")):
        raise ValueError("Incompatible reference protocol")
    config["reference_fingerprint"] = src["fingerprint"]
    config["reference_csv"] = fingerprint.file_sha256(folder/"best_known.csv")
    with (folder/"best_known.csv").open(encoding="utf-8") as f:
        table = {(r["shape"], int(r["seed"]), r["objective"]): r for r in csv.DictReader(f)}
    refs = {}
    obstacle, _ = layout(a.obstacles)
    for shape, seed in itertools.product(config["targets"], a.seeds):
        ref_seed = start_seed(a, seed)
        start = blind.common_start(rng_streams.RngStreams("RQ2", shape, ref_seed), obstacle).astype(np.float32)
        refs[shape, seed] = {}
        for metric in ("E_param", "E_arclen"):
            r = table[shape, ref_seed, metric]
            if (cfg["targets"][shape] != config["targets"][shape]
                    or int(r["restarts"]) != (16 if cfg["stability"] else 8)
                    or int(r["iterations"]) != cfg["budgets"][-1]
                    or not np.array_equal(start, [float(r["start_x"]), float(r["start_y"])])):
                raise ValueError("Unpaired reference")
            refs[shape, seed][metric] = float(r["R_frozen"]) if r["R_frozen"] else None
    return refs


def teacher_matches(shapes, seeds):
    """Only score an accepted VAL teacher when density and start match."""
    with confirm_shapes.ro_db.ro_connect(confirm_shapes.DB) as db:
        for shape, phi in shapes.items():
            teachers = db.execute("SELECT x0,trajectory FROM ergodic_pairs WHERE split='val' "
                                  "AND shape_name=? AND status='accepted'", (shape,)).fetchall()
            for seed in seeds:
                start = rng_streams.RngStreams("RQ2", shape, seed).start().astype(np.float32)
                matches = [blob for x0, blob in teachers
                           if np.linalg.norm(np.asarray(json.loads(x0))-start) <= 1e-6]
                metrics = {}
                if matches:
                    x = np.frombuffer(matches[0], dtype=np.float32).reshape(1, -1, 2)
                    metrics = describe(x, sa.compute_phi_k(phi), start, None, [])
                yield dict(shape=shape, seed=seed, available=len(teachers), matched=len(matches),
                           E_param=metrics.get("E_param"), E_arclen=metrics.get("E_arclen"),
                           length=metrics.get("length"))


def parse(mode):
    p = argparse.ArgumentParser(description=f"Paired RQ2 {mode} experiment")
    p.add_argument("--exp_id", required=True)
    p.add_argument("--shape_set", choices=["VAL", "CONF25", "stress", "PEAK36"], default="VAL")
    p.add_argument("--shapes", help="Comma-separated target names")
    p.add_argument("--seeds", default="0" if mode == "timing" else "0,1,2")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--max_minutes", type=float, default=60)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--obstacles", default="none", choices=["none", "dice6", "narrow_gate",
                                                          "diagonal_barrier", "u_trap"])
    p.add_argument("--smoke", action="store_true", help="Reduced iterations for validation only")
    p.add_argument("--reference_id", help="Paired E2.0 run for ratios and checkpoint crossings")
    if mode == "reference":
        p.add_argument("--stability", action="store_true", help="16 restarts at 3000 iterations")
    else:
        p.add_argument("--methods", default=",".join(METHODS))
        p.add_argument("--pools", default="1,16")
        p.add_argument("--steps", default="16")
        p.add_argument("--solvers", default=None)
        p.add_argument("--budgets", default=None, help="Comma-separated iteration checkpoints including 0")
        p.add_argument("--fixed_start_seed", type=int, default=None,
                       help="E2.7 isolated init sensitivity: take the start and its reference from "
                            "this seed; --seeds then only vary the planner and solver streams")
        p.add_argument("--tsvec_beta", type=float, default=1.,
                       help="TSVEC energy weight beta (default 1 = E2.1/E2.5/E2.7 setting)")
        p.add_argument("--tsvec_coupling", choices=["fixed", "none"], default="fixed",
                       help="TSVEC pool kernel: 'fixed' couples the pool (default), 'none' runs "
                            "every candidate independently (Adam stays coupled)")
        if mode == "timing":
            p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", a.exp_id) or not 0 < a.max_minutes <= 1440:
        p.error("Invalid experiment name or time budget")
    a.seeds = list(map(int, a.seeds.split(",")))
    if a.shape_set == "PEAK36" and (mode != "curves" or a.obstacles != "none" or a.reference_id
                                    or a.fixed_start_seed is not None):
        p.error("PEAK36 (E2.7-P) is a curves-only test without obstacles, R* or a start seed")
    if mode == "reference":
        a.methods, a.pools, a.steps = ["reference"], [16], [16]
        a.solvers = ["adam"]
        a.budgets = [2 if a.smoke else 3000 if a.stability else 1000]
    else:
        a.methods = a.methods.split(",")
        default = "adam,tsvec" if a.obstacles != "none" or a.shape_set == "stress" else "adam,tsvec,sun"
        a.solvers = (a.solvers or default).split(",")
        if set(a.methods)-set(METHODS+PILOTS) or set(a.solvers)-set(SOLVERS):
            p.error("Unknown method or solver")
        if set(PILOTS).intersection(a.methods) and set(a.methods)-set(PILOTS):
            p.error("Run pilots separately to isolate the worktree imports")
        if "sun" in a.solvers and a.obstacles != "none":
            p.error("Sun is excluded with obstacles")
        a.pools = list(map(int, a.pools.split(",")))
        a.steps = list(map(int, a.steps.split(",")))
        default = "0,25,100,500" if mode == "timing" else "0,5,10,25,50,100,200,500,1000"
        a.budgets = sorted(set(map(int, (a.budgets or ("0,2" if a.smoke else default)).split(","))))
        if a.budgets[0] != 0 or min(a.steps+a.pools) < 1 or getattr(a, "repeats", 1) < 1:
            p.error("Include zero and use positive pool sizes, steps and repeats")
        if not (np.isfinite(a.tsvec_beta) and a.tsvec_beta > 0):
            p.error("--tsvec_beta must be positive and finite")
        if tsvec_overrides(a) and "tsvec" not in a.solvers:
            p.error("TSVEC options need --solvers to include tsvec")
    if any(len(set(values)) != len(values) for values in
           (a.seeds, a.methods, a.solvers, a.pools, a.steps)):
        p.error("Duplicate cell parameters")
    return a


def write_csv(path, rows):
    if not rows:
        return
    temp = path.with_suffix(".partial")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def run(mode="curves", evaluate=curves):
    a = parse(mode)
    started = time.monotonic()
    shapes = dict(targets(a.shape_set))
    if a.shapes:
        if len(set(a.shapes.split(","))) != len(a.shapes.split(",")):
            raise ValueError("Repeated target name")
        shapes = {name: shapes[name] for name in a.shapes.split(",")}
    elif mode == "timing" or getattr(a, "stability", False):
        count = 10 if mode == "timing" else 5
        names = sorted(shapes.keys()-{"greek_upper_0"})
        shapes = {names[i]: shapes[names[i]] for i in np.linspace(0, len(names)-1, count, dtype=int)}
    obstacle, walls = layout(a.obstacles)
    out = blind.DEFAULT_OUT_ROOT / a.exp_id
    overrides = tsvec_overrides(a)
    config = {k: v for k, v in vars(a).items()
              if k not in ("resume", "max_minutes", "tsvec_beta", "tsvec_coupling")}
    config.update(mode=mode, targets={s: hashlib.sha256(x.tobytes()).hexdigest() for s, x in shapes.items()},
                  observation="known density", start_family="RQ2", obstacle_weight=1000.,
                  jitter_sigma=.01, solver_weighting="arc except Sun and param reference",
                  beta=dict(adam=100, tsvec=1), grid=64, particles=256, cfg=2., length=LENGTH,
                  torch_version=str(torch.__version__), numpy_version=np.__version__,
                  gpu=torch.cuda.get_device_name() if a.device == "cuda" else None)
    if a.shape_set == "PEAK36":
        config["start_family"] = "PEAK36 main centre"
    if overrides:
        config["beta"] = dict(adam=100, tsvec=overrides["tsvec_beta"])
        config["tsvec_coupling"] = overrides["tsvec_coupling"]
    refs = read_reference(a, config) if a.reference_id else {}
    files = blind.code_files()
    for name in ("run_prior_quality", "peak_shapes", "build_reference", "time_end_to_end", "bench_cells",
                 "solver_adapters", "sun_refine", "tsvec_svgd", "obstacles", "tsp_tour",
                 "apply_cfm_belief", "ergodic_solver", "run_phase1_init_sensitivity",
                 "flow_matching_cond_particles_start", "flow_matching_cond_particles_dit"):
        for folder in (HERE, blind._ARCH, blind._EVAL, blind._EVAL/"phase01_multisolver",
                       blind._ARCH/"exploration", blind._ARCH/"exploration/common",
                       blind._ARCH/"ergodic_dataset_generator"):
            path = folder / (name+".py")
            if path.exists():
                files[path.name] = path
    ck = {k: v for k, v in blind.checkpoint_files().items()
          if k in a.methods or (mode == "reference" and k == "dit630")}
    if set(a.methods).intersection(PILOTS):
        entries = json.loads(PILOT_MANIFEST.read_text(encoding="utf-8"))["models"]
        for name in a.methods:
            entry = next(m for m in entries if m["name"] == name and m["weights"] == "raw")
            ck[name] = PILOT_MANIFEST.parent / entry["path"]
        for rel in ("exploration/apply_cfm_belief.py", "particle_model_factory.py",
                    "evaluation_full_matrix/phase01_multisolver/model_registry.py",
                    "flow_matching_cond_particles_start.py", "flow_matching_cond_particles_dit.py",
                    "flow_matching_cond_particles_unet2.py"):
            files["pilot/"+rel] = PILOT_ROOT / rel
    fingerprint.prepare_run_dir(out, config, checkpoints=ck, code_files=files, resume=a.resume)
    cells = out/"cells"
    cells.mkdir(exist_ok=True)
    ignore = out/".gitignore"
    if not ignore.exists():
        ignore.write_text("cells/\n*.partial\n", encoding="ascii")
    rows, hits = [], []
    jobs = list(itertools.product(shapes, a.seeds, a.methods, a.pools, a.steps))
    for index, (shape, seed, method, n, steps) in enumerate(jobs):
        streams = rng_streams.RngStreams("RQ2", shape, seed)
        start = target_start(a, shape, seed, obstacle)
        meta = dict(shape=shape, seed=seed, start_x=float(start[0]), start_y=float(start[1]),
                    layout=a.obstacles, method=method, pool=n, steps=steps)
        if getattr(a, "fixed_start_seed", None) is not None:
            # Only added when set, so regular cell file names stay unchanged.
            meta["start_seed"] = a.fixed_start_seed
        meta.update(overrides)  # empty for the default TSVEC settings
        file = cells/(hashlib.sha256(fingerprint.canonical_json(meta).encode()).hexdigest()[:24]+".json")
        if not file.exists():
            if time.monotonic() - started >= a.max_minutes*60:
                print("Time budget reached. Continue with --resume.")
                break
            print(f"[{index+1}/{len(jobs)}] {shape} {seed} {method} N={n} steps={steps}", flush=True)
            data = [dict(meta, **item) for item in evaluate(
                a, method, n, steps, shapes[shape], start, streams, obstacle, walls)]
            temp = file.with_suffix(".partial")
            temp.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
            temp.replace(file)
        data = json.loads(file.read_text(encoding="utf-8"))
        for row in data:
            row.pop("winner_xy", None)
            row.pop("candidates_cp", None)
            if refs:
                for metric, ref in refs[shape, seed].items():
                    row["R_"+metric] = ref
                    row["log_ratio_"+metric] = float(np.log(row[metric]/ref)) if ref else None
                    row["beats_"+metric] = (row[metric] < ref and
                                           (obstacle is None or row["feasible"])) if ref else None
        if mode in ("curves", "timing") and refs:
            fn = endpoints if mode == "curves" else timed_endpoints
            hits.extend(dict(meta, **h) for h in fn(data, refs[shape, seed]))
        rows.extend(data)
    write_csv(out/(mode+".csv"), rows)
    write_csv(out/"thresholds.csv", hits)
    if mode == "curves" and refs:
        write_csv(out/"extended_reference.csv", list(extended_reference(rows)))
    status = dict(total_cells=len(jobs), complete_cells=len({(r["shape"], r["seed"], r["method"],
                  r["pool"], r["steps"]) for r in rows}))
    (out/"status.json").write_text(json.dumps(status), encoding="utf-8")
    if mode == "curves" and a.shape_set == "VAL" and obstacle is None:
        write_csv(out/"teacher_matches.csv", list(teacher_matches(shapes, a.seeds)))
    return out, rows


if __name__ == "__main__":
    run()

