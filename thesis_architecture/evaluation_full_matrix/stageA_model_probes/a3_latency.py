"""A3: inference latency of the production sampler vs the cached sampler, plus a per-module cost profile.

Measured on frozen checkpoints, fp32 (as deployed), one shape at a time, CUDA-synchronised wall clock:
  prod_ms        `generate_particle_trajectories` (Euler, 16 steps, CFG 2, start inpainting)
  cached_ms      `sampler_variants.sample` with the same settings (particle K/V computed once)
  cached_cfg1_ms same without CFG (one branch)
  fwd_native_ms  one native forward on the CFG batch (2N, particles re-encoded)
  fwd_cached_ms  the two cached forwards that replace it (cond + null, batch N each)
  cache_ms       building both caches (once per plan)
The module profile records CUDA events around every direct child of the model during the native
forward at batch 2N, which shows where the time goes (hypothesis A2: U-Net bottleneck and K/V cost).

Run only when the GPU is otherwise idle; concurrent jobs distort the timings.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import _paths  # noqa: F401
import numpy as np
import torch

from model_registry import default_holdout_starts, load_2d_planner, load_holdout_shapes, sample_particles_from_grid
from sampler_variants import build_cache, cached_velocity, sample


def timed(fn, dev, repeats):
    out = []
    for _ in range(repeats):
        if dev.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if dev.startswith("cuda"):
            torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(out))


def module_profile(model, x, t, parts, mask, start, dev, repeats=10):
    """Median CUDA time per direct child module during one native forward."""
    if not dev.startswith("cuda"):
        return {}
    records = {}
    handles = []
    for name, mod in model.named_children():
        def pre(_m, _inp, name=name):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            records.setdefault(name, []).append([ev, None])

        def post(_m, _inp, _out, name=name):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            records[name][-1][1] = ev
        handles.append(mod.register_forward_pre_hook(pre))
        handles.append(mod.register_forward_hook(post))
    totals = []
    per_mod = {}
    try:
        for _ in range(repeats):
            records.clear()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            with torch.no_grad():
                model(x, t, parts, cond_drop_mask=mask, start=start)
            e.record()
            torch.cuda.synchronize()
            totals.append(s.elapsed_time(e))
            for name, evs in records.items():
                per_mod.setdefault(name, []).append(sum(a.elapsed_time(b) for a, b in evs if b is not None))
    finally:
        for h in handles:
            h.remove()
    return {"total_ms": float(np.median(totals)),
            "modules_ms": {k: float(np.median(v)) for k, v in sorted(per_mod.items(), key=lambda kv: -np.median(kv[1]))}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["dit630", "unet630"])
    ap.add_argument("--n_shapes", type=int, default=5)
    ap.add_argument("--n_samples", nargs="+", type=int, default=[1, 16])
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=_paths.THIS_DIR / "results" / "a3_latency.json")
    args = ap.parse_args()
    dev = args.device

    from flow_matching_cond_particles_start import generate_particle_trajectories

    shapes = load_holdout_shapes(args.n_shapes)
    starts = default_holdout_starts(shapes, seed=42)
    result = {"device": torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu", "models": {}}
    for mname in args.models:
        model = load_2d_planner(mname, steps=16, device=dev).model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        res = {"params": n_params, "by_n": {}}
        for n in args.n_samples:
            agg = {k: [] for k in ("prod_ms", "cached_ms", "cached_cfg1_ms", "fwd_native_ms", "fwd_cached_ms", "cache_ms")}
            prof = None
            for i, (name, phi) in enumerate(shapes):
                parts = sample_particles_from_grid(phi, 256, seed=100 + i, device=dev)
                parts1 = parts if parts.ndim == 3 else parts.unsqueeze(0)
                start = torch.as_tensor(starts[name], dtype=torch.float32, device=dev)
                with torch.no_grad():
                    def prod():
                        generate_particle_trajectories(model, parts1, num_samples=n, nxi=25, nd=2, steps=16,
                                                       device=dev, cfg_weight=2.0, start=start,
                                                       inpaint_start=bool(getattr(model, "start_inpaint", False)))
                    prod()  # warm-up
                    agg["prod_ms"].append(timed(prod, dev, args.repeats))
                    agg["cached_ms"].append(timed(lambda: sample(model, parts1, start, n_samples=n, nfe=16,
                                                                 integrator="euler", cfg_weight=2.0), dev, args.repeats))
                    agg["cached_cfg1_ms"].append(timed(lambda: sample(model, parts1, start, n_samples=n, nfe=16,
                                                                      integrator="euler", cfg_weight=1.0), dev, args.repeats))
                    x = torch.randn(2 * n, 25, 2, device=dev)
                    t = torch.full((2 * n,), 0.5, device=dev)
                    st2 = start.reshape(1, 2).expand(2 * n, 2).contiguous()
                    pb = parts1.expand(2 * n, -1, -1).contiguous()
                    mask = torch.cat([torch.zeros(n, dtype=torch.bool, device=dev), torch.ones(n, dtype=torch.bool, device=dev)])
                    agg["fwd_native_ms"].append(timed(lambda: model(x, t, pb, cond_drop_mask=mask, start=st2), dev, args.repeats))
                    c_cond, c_null = build_cache(model, parts1), build_cache(model, None)
                    agg["fwd_cached_ms"].append(timed(lambda: (cached_velocity(model, x[:n], t[:n], st2[:n], c_cond),
                                                               cached_velocity(model, x[n:], t[n:], st2[n:], c_null)),
                                                      dev, args.repeats))
                    agg["cache_ms"].append(timed(lambda: (build_cache(model, parts1), build_cache(model, None)), dev, args.repeats))
                    if prof is None:
                        prof = module_profile(model, x, t, pb, mask, st2, dev, args.repeats)
            res["by_n"][str(n)] = {k: float(np.median(v)) for k, v in agg.items()}
            res["by_n"][str(n)]["module_profile_native_fwd"] = prof
            print(mname, n, json.dumps({k: round(v, 2) for k, v in res["by_n"][str(n)].items() if isinstance(v, float)}), flush=True)
        result["models"][mname] = res
        del model
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
