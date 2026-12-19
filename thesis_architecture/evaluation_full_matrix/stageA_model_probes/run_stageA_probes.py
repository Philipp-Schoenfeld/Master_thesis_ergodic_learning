"""Stage A probes on frozen checkpoints (no training).

Implements the pre-registered protocol of
`Kontext/2026-12-16_unet_dit_research/01_synthese.md`, section 5 ("Stufe-A-Protokoll"):

* A2  integrators x NFE budget x CFG variants (cached sampler, `sampler_variants.py`)
* A1  density-value (mu) interventions: original / constant mean mu / permuted mu / mu = 1
* P1  select-then-refine: argmin E_param over 16 raw candidates -> Adam(beta=100, arc length, 200 it)
* P2  best-of-M after joint refinement of the nested first M in {1, 4, 16} candidates
       (AdamSvgd couples the candidates through its kernel, so each M is its own run)

One CSV row per (set, model, config, shape); reruns skip rows that already exist.
All candidates of one shape start from the same 16 noise tensors in every config and model.
"""

from __future__ import annotations

import argparse
import csv
import re
import sqlite3
import time
from pathlib import Path

import _paths  # noqa: F401
import numpy as np
import torch

from model_registry import default_holdout_starts, load_2d_planner, load_holdout_shapes, sample_particles_from_grid
from sampler_variants import sample
from solver_adapters import (bspline_basis, compute_phi_k, ergodic_arclen_batch, ergodic_param_batch,
                             hellinger_kde_batch, path_length_batch, run_unified_solver)

REPO = _paths.THIS_DIR.parents[2]
LM_DB = REPO / "transfer" / "ergodic_dataset_lm_nxi25.db"
N_CAND = 16
REFINE_ITERS = 200
ICFG = (0.15, 0.75)

# name -> (integrator, nfe, cfg_weight, cfg_interval)
PRIMARY = {
    "euler16_cfg2": ("euler", 16, 2.0, None),        # baseline = current deployment
    "midpoint16_cfg2": ("midpoint", 16, 2.0, None),  # C1
    "heun16_cfg2": ("heun", 16, 2.0, None),          # C2
    "euler16_icfg2": ("euler", 16, 2.0, ICFG),       # C3
    "euler16_cfg1": ("euler", 16, 1.0, None),        # C4
}
# Exploratory screening = full Cartesian product integrator x NFE x CFG setting (48 per model).
CFG_SETTINGS = {"cfg1": (1.0, None), "cfg1.5": (1.5, None), "cfg2": (2.0, None), "icfg2": (2.0, ICFG)}
SCREEN = {f"{integ}{nfe}_{tag}": (integ, nfe, w, iv)
          for integ in ("euler", "midpoint", "heun") for nfe in (4, 8, 16, 32)
          for tag, (w, iv) in CFG_SETTINGS.items()}
assert all(SCREEN[k] == v for k, v in PRIMARY.items()), "primary configs must be part of the screen"

MU_VARIANTS = ("mu_const", "mu_perm", "mu_one")
P2_SIZES = (1, 4, 16)   # nested: the first M of the same 16 candidates
CHECKPOINT_ITERS = (20, 50)

RAW_FIELDS = ["set", "model", "config", "shape", "integrator", "nfe", "cfg", "cfg_interval", "mu",
              "branch_evals", "sample_ms", "render_ms", "select_ms",
              "raw_e_arc_mean", "raw_e_arc_best", "raw_e_par_mean", "raw_e_arc_sel", "raw_hel_mean",
              "raw_hel_sel", "raw_len_mean", "diversity", "ode_err_rms", "ode_ref_e_arc_mean", "start_err_max"]
REFINE_TAGS = ["p1"] + [f"p2m{m}" for m in P2_SIZES]
REFINE_FIELDS = [f"{tag}_{suffix}" for tag in REFINE_TAGS
                 for suffix in [f"e_arc_it{it}" for it in (*CHECKPOINT_ITERS, REFINE_ITERS)] + ["refine_ms", "total_ms"]]
FIELDS = RAW_FIELDS + REFINE_FIELDS
COMPLETE_MARKER = "p1_e_arc_it200"   # a row counts as done for a refining run only if this is filled


def load_done(out: Path, refine: bool) -> set:
    """Keys of finished rows; refuses files with another schema (e.g. written by an older version)."""
    if not out.exists():
        return set()
    with out.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != FIELDS:
            raise SystemExit(f"{out} has a different column layout; write to a new --out file")
        return {(r["set"], r["model"], r["config"], r["shape"]) for r in reader
                if not refine or r.get(COMPLETE_MARKER, "") != ""}


def ref_key(model_name: str, w: float, interval, name: str, mu_kind: str | None) -> tuple:
    """Cache key of the Heun-256 reference: stable names only (no object ids)."""
    return (model_name, w, interval, name, mu_kind or "orig")


def load_shapes(which: str, n: int) -> list[tuple[str, np.ndarray]]:
    if which == "dev":
        return load_holdout_shapes(n)
    if which == "confirm":
        from common.data import load_truth
        con = sqlite3.connect(LM_DB)
        names = [r[0] for r in con.execute("SELECT shape_name FROM ergodic_pairs WHERE split='val_flat' ORDER BY id")]
        bases = sorted({re.split("@", x)[0] for x in names})[:n]
        nm, grids = load_truth(labels=bases, split="val_flat", resolution=64, db_path=str(LM_DB))
        arr = grids.detach().cpu().numpy().astype(np.float32)
        return [(str(nm[i]), arr[i]) for i in range(len(nm))]
    raise ValueError(which)


def mu_intervention(parts: torch.Tensor, kind: str, seed: int) -> torch.Tensor:
    p = parts.clone()
    mu = p[..., 2]
    if kind == "mu_const":
        p[..., 2] = mu.mean()
    elif kind == "mu_perm":
        g = torch.Generator(device="cpu").manual_seed(seed)
        idx = torch.randperm(mu.shape[-1], generator=g).to(p.device)
        p[..., 2] = mu[..., idx]
    elif kind == "mu_one":
        p[..., 2] = 1.0
    else:
        raise ValueError(kind)
    return p


def diversity(curves: np.ndarray) -> float:
    """Mean pairwise RMS distance between rendered curves (N, T, 2)."""
    X = curves.reshape(curves.shape[0], -1)
    d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).mean(-1) )
    iu = np.triu_indices(len(X), 1)
    return float(d[iu].mean())


def sync(dev: str) -> None:
    if dev.startswith("cuda"):
        torch.cuda.synchronize()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "confirm"], default="dev")
    ap.add_argument("--n_shapes", type=int, default=25)
    ap.add_argument("--models", nargs="+", default=["dit630", "unet630"])
    ap.add_argument("--configs", choices=["primary", "screen"], default="screen")
    ap.add_argument("--extra_configs", nargs="*", default=[],
                    help="additional SCREEN config names (e.g. a confirmed screening winner)")
    ap.add_argument("--mu", action="store_true", help="also run A1 mu interventions (euler16_cfg2)")
    ap.add_argument("--no_refine", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev = args.device
    suffix = "_raw" if args.no_refine else ""
    out = Path(args.out or _paths.THIS_DIR / "results" / f"stageA_{args.set}{suffix}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out, refine=not args.no_refine)

    configs = dict(PRIMARY if args.configs == "primary" else SCREEN)
    for c in args.extra_configs:
        configs[c] = SCREEN[c]
    shapes = load_shapes(args.set, args.n_shapes)
    starts = default_holdout_starts(shapes, seed=42)
    B = bspline_basis(25, 128, 5)
    Bt = torch.as_tensor(B, device=dev)
    cache = {}
    for i, (name, phi) in enumerate(shapes):
        phi_k, k_idx, Lam = compute_phi_k(phi, K=10)
        parts = sample_particles_from_grid(phi, 256, seed=100 + i, device=dev)
        g = torch.Generator(device="cpu").manual_seed(1000 + i)
        x0 = torch.randn(N_CAND, 25, 2, generator=g).to(dev)
        cache[name] = (i, phi, phi_k, k_idx, Lam, parts, starts[name], x0)

    # Accurate ODE solution (Heun, 256 NFE) from the same noise, per (model, CFG setting, shape):
    # separates integration error from the quality of the exact flow solution.
    ode_ref = {}

    def reference(model_name, model, name, w, interval, p_in, start_t, x0, mu_kind):
        key = ref_key(model_name, w, interval, name, mu_kind)
        if key not in ode_ref:
            ode_ref[key] = sample(model, p_in, start_t, n_samples=N_CAND, nfe=256, integrator="heun",
                                  cfg_weight=w, cfg_interval=interval, x0=x0)
        return ode_ref[key]

    jobs = [(m, c, configs[c], None) for m in args.models for c in configs]
    if args.mu:
        jobs += [(m, f"euler16_cfg2__{k}", PRIMARY["euler16_cfg2"], k) for m in args.models for k in MU_VARIANTS]

    new_file = not out.exists()
    fh = out.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=FIELDS, restval="")
    if new_file:
        writer.writeheader()
    planners = {}
    t_all = time.perf_counter()
    for model_name, cname, (integ, nfe, w, interval), mu_kind in jobs:
        if model_name not in planners:
            planners = {model_name: load_2d_planner(model_name, steps=16, device=dev)}
            # warm-up so first-call overhead does not enter the timings
            _, phi0, *_r = cache[shapes[0][0]]
            sample(planners[model_name].model, cache[shapes[0][0]][5], torch.as_tensor(cache[shapes[0][0]][6]),
                   n_samples=2, nfe=4)
        model = planners[model_name].model
        for name, _ in shapes:
            key = (args.set, model_name, cname, name)
            if key in done:
                continue
            i, phi, phi_k, k_idx, Lam, parts, start_np, x0 = cache[name]
            start_t = torch.as_tensor(start_np, dtype=torch.float32, device=dev)
            p_in = parts if mu_kind is None else mu_intervention(parts, mu_kind, seed=7 + i)

            # Deployment path (timed): sample -> render -> E_param selection -> refine.
            sync(dev)
            t0 = time.perf_counter()
            cps, st = sample(model, p_in, start_t, n_samples=N_CAND, nfe=nfe, integrator=integ,
                             cfg_weight=w, cfg_interval=interval, x0=x0, return_stats=True)
            sync(dev)
            t1 = time.perf_counter()
            curves = torch.einsum("ti,kid->ktd", Bt, cps.float()).cpu().numpy()
            t2 = time.perf_counter()
            e_par = ergodic_param_batch(curves, phi_k, k_idx, Lam)
            sel = int(np.argmin(e_par))
            t3 = time.perf_counter()
            sample_ms, render_ms, select_ms = (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3

            # Diagnostics (not timed): exact-ODE reference and raw metrics.
            ref_cps = reference(model_name, model, name, w, interval, p_in, start_t, x0, mu_kind)
            ref_curves = torch.einsum("ti,kid->ktd", Bt, ref_cps.float()).cpu().numpy()
            ode_err = float(((cps - ref_cps) ** 2).sum(-1).mean(-1).sqrt().mean())
            e_arc_ref = ergodic_arclen_batch(ref_curves, phi_k, k_idx, Lam)
            e_arc = ergodic_arclen_batch(curves, phi_k, k_idx, Lam)
            hel = hellinger_kde_batch(curves, phi)
            row = {
                "set": args.set, "model": model_name, "config": cname, "shape": name,
                "integrator": integ, "nfe": nfe, "cfg": w,
                "cfg_interval": "" if interval is None else f"{interval[0]}-{interval[1]}",
                "mu": mu_kind or "orig", "branch_evals": st.branch_evals,
                "sample_ms": round(sample_ms, 2), "render_ms": round(render_ms, 2),
                "select_ms": round(select_ms, 2),
                "raw_e_arc_mean": float(e_arc.mean()), "raw_e_arc_best": float(e_arc.min()),
                "raw_e_par_mean": float(e_par.mean()), "raw_e_arc_sel": float(e_arc[sel]),
                "raw_hel_mean": float(hel.mean()), "raw_hel_sel": float(hel[sel]),
                "raw_len_mean": float(path_length_batch(curves).mean()),
                "diversity": diversity(curves),
                "ode_err_rms": ode_err, "ode_ref_e_arc_mean": float(e_arc_ref.mean()),
                "start_err_max": float(np.abs(curves[:, 0, :] - start_np[None]).max()),
            }
            if not args.no_refine:
                inits = [("p1", curves[sel:sel + 1])] + [(f"p2m{m}", curves[:m]) for m in P2_SIZES]
                for tag, init in inits:
                    tr = run_unified_solver("adam", init, phi=phi, phi_k=phi_k, start=start_np, B=B,
                                            n_iters=REFINE_ITERS, checkpoints=list(CHECKPOINT_ITERS), device=dev,
                                            arclen_weights=True)
                    post_ms = 0.0
                    for it, cv in zip(tr.iters, tr.curves):
                        if int(it) in (*CHECKPOINT_ITERS, REFINE_ITERS):
                            tq = time.perf_counter()
                            # P1 deploys its single refined curve; P2 deploys the best of its M refined
                            # curves by E_arclen against the known target (only the final pick is timed).
                            row[f"{tag}_e_arc_it{int(it)}"] = float(ergodic_arclen_batch(cv, phi_k, k_idx, Lam).min())
                            if int(it) == REFINE_ITERS and tag != "p1":
                                post_ms = (time.perf_counter() - tq) * 1e3
                    row[f"{tag}_refine_ms"] = round(tr.total_ms, 1)
                    pre_ms = sample_ms + render_ms + (select_ms if tag == "p1" else 0.0)
                    row[f"{tag}_total_ms"] = round(pre_ms + tr.total_ms + post_ms, 1)
            writer.writerow(row)
            fh.flush()
        print(f"[{time.perf_counter() - t_all:7.0f}s] {model_name:8s} {cname:28s} done", flush=True)
    fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
