"""Equivalence of the cached Stage-A sampler with the native forward / production sampler."""
import json
import sys

import _paths  # noqa: F401
import torch

from model_registry import load_2d_planner, load_holdout_shapes, sample_particles_from_grid, default_holdout_starts
from sampler_variants import check_equivalence


def main() -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    shapes = load_holdout_shapes(3)
    starts = default_holdout_starts(shapes, seed=42)
    out, ok = {}, True
    for name in ("dit630", "unet630"):
        planner = load_2d_planner(name, steps=16, device=dev)
        for i, (sname, phi) in enumerate(shapes):
            parts = sample_particles_from_grid(phi, 256, seed=100 + i, device=dev)
            st = torch.as_tensor(starts[sname], dtype=torch.float32)
            r = check_equivalence(planner.model, parts, st, n_samples=4, steps=8, seed=i)
            out[f"{name}/{sname}"] = r
            rel = max(r["vel_cond_maxabs"], r["vel_null_maxabs"]) / max(r["vel_scale_meanabs"], 1e-12)
            good = rel < 1e-3 and r["traj_maxabs"] < 1e-3
            ok &= good
            print(f"{name:8s} {sname:22s} vel_rel={rel:.2e} traj={r['traj_maxabs']:.2e} {'OK' if good else 'MISMATCH'}")
    print(json.dumps({"all_ok": ok}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
