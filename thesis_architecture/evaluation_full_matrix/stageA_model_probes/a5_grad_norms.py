"""A5: gradient-norm diagnosis of the two training terms (CFM vs weighted ErgLoss) per t bin.

Question (synthesis, T-series): does lambda_erg = 630 with the t^2 ramp dominate the CFM gradient, and where in t?
For a frozen final checkpoint, training-like batches (LM train split, uniform particle sampling, production
augmentation, start inpainting, no condition dropout) are evaluated at fixed t bins. For each batch the parameter
gradients of
    L_cfm               (velocity MSE on control points 1..24)
    lambda * L_erg      (Sinkhorn ErgLoss on the endpoint estimate x1_hat, t^2 ramp included, as in training)
are computed separately; reported are their norms, the norm ratio, the cosine between them and the share of the
clipped total gradient (training clips the total norm at 1.0).
Computed in fp32; training ran under bf16 autocast (measured earlier: gradient cosine bf16 vs fp32 >= 0.96).

Caveat: a final checkpoint shows the balance at the end of training, not during it.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _paths  # noqa: F401
import numpy as np
import torch

from model_registry import CHECKPOINTS_2D, load_2d_planner

REPO = _paths.THIS_DIR.parents[2]
LM_DB = REPO / "transfer" / "ergodic_dataset_lm_nxi25.db"


def load_train_rows(n_rows: int, seed: int, grid_res: int = 128):
    from shape_library import pdf_on_grid

    con = sqlite3.connect(LM_DB)
    rows = con.execute("SELECT control_points, density_params FROM ergodic_pairs WHERE split='train' ORDER BY id").fetchall()
    con.close()
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(rows), size=min(n_rows, len(rows)), replace=False)
    cps, grids, idx, cache = [], [], [], {}
    for k in pick:
        blob, params = rows[int(k)]
        cps.append(np.frombuffer(blob, dtype=np.float32).reshape(-1, 2))
        if params not in cache:
            d, _, _ = pdf_on_grid(json.loads(params), resolution=grid_res)
            if d.max() > 0:
                d = d / d.max()
            cache[params] = len(grids)
            grids.append(d.astype(np.float32))
        idx.append(cache[params])
    return np.stack(cps), np.stack(grids), np.asarray(idx)


def flat_grad(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(gi if gi is not None else torch.zeros_like(p)).reshape(-1) for gi, p in zip(g, params)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["dit630", "unet630"])
    ap.add_argument("--n_bins", type=int, default=10)
    ap.add_argument("--batches_per_bin", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n_rows", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=_paths.THIS_DIR / "results" / "a5_grad_norms.json")
    args = ap.parse_args()
    dev = args.device

    from ergodic_metric import ErgodicLoss
    from flow_matching_runner_start import augment_batch_torch, sample_particles

    cps_np, grids_np, idx_np = load_train_rows(args.n_rows, args.seed)
    cps_all = torch.as_tensor(cps_np, device=dev)
    grids = torch.as_tensor(grids_np, device=dev)
    idx_all = torch.as_tensor(idx_np, device=dev, dtype=torch.long)
    edges = np.linspace(0.0, 1.0, args.n_bins + 1)
    result = {"n_rows": int(len(cps_np)), "n_densities": int(len(grids_np)), "bins": edges.tolist(), "models": {}}

    for mname in args.models:
        ck = torch.load(CHECKPOINTS_2D[mname], map_location="cpu", weights_only=False)
        lam = float(ck["lambda_erg"])
        model = load_2d_planner(mname, steps=16, device=dev).model
        model.eval()  # no dropout layers are relied upon; eval keeps the diagnosis deterministic
        params = [p for p in model.parameters() if p.requires_grad]
        erg = ErgodicLoss(nxi=25, K=int(ck["erg_K"]), pts=int(ck["erg_pts"]), deg=5, weight=lam,
                          t_power=float(ck["erg_t_power"]), weighted_target=(ck["sample_mode"] == "uniform"),
                          metric="sinkhorn", sinkhorn_blur=0.05, sinkhorn_scaling=0.5, sinkhorn_ratio=1.0).to(dev)
        g = torch.Generator(device="cpu").manual_seed(args.seed + 1)
        per_bin = []
        for b in range(args.n_bins):
            rec = {k: [] for k in ("cfm", "erg_w", "g_cfm", "g_erg_w", "ratio", "cos", "share_erg_clipped")}
            for _ in range(args.batches_per_bin):
                sel = torch.randint(0, len(cps_all), (args.batch,), generator=g).to(dev)
                x1 = cps_all[sel]
                parts = sample_particles(grids, idx_all[sel], 256, dev, mode=ck["sample_mode"])
                x1, parts = augment_batch_torch(x1, parts, noise_std=0.015, p_flip=0.0, rot_range=20.0,
                                                scale_range=(0.75, 1.25), trans_range=0.08)
                x0 = torch.randn(x1.shape, generator=g).to(dev)
                t = (edges[b] + (edges[b + 1] - edges[b]) * torch.rand(args.batch, generator=g)).to(dev)
                te = t.view(-1, 1, 1)
                xt = (1 - te) * x0 + te * x1
                ut = x1 - x0
                start = x1[:, 0, :].detach()
                xt = xt.clone()
                xt[:, 0, :] = start
                v, _ = model(xt, t, parts, cond_drop_mask=torch.zeros(args.batch, dtype=torch.bool, device=dev),
                             start=start)
                l_cfm = torch.mean((v[:, 1:] - ut[:, 1:]) ** 2)
                x1_hat = xt + (1.0 - te) * v
                x1_hat = torch.cat([start[:, None, :], x1_hat[:, 1:]], dim=1)
                l_erg_w = lam * erg(x1_hat, parts, t)
                gc = flat_grad(l_cfm, params)
                ge = flat_grad(l_erg_w, params)
                nc, ne = float(gc.norm()), float(ge.norm())
                tot = gc + ge
                nt = float(tot.norm())
                clip = min(1.0, 1.0 / max(nt, 1e-12))
                rec["cfm"].append(float(l_cfm))
                rec["erg_w"].append(float(l_erg_w))
                rec["g_cfm"].append(nc)
                rec["g_erg_w"].append(ne)
                rec["ratio"].append(ne / max(nc, 1e-12))
                rec["cos"].append(float(torch.nn.functional.cosine_similarity(gc, ge, dim=0)))
                # projection share of the erg part along the clipped total update direction
                rec["share_erg_clipped"].append(float((ge @ tot) / max(nt ** 2, 1e-24)) if nt > 0 else 0.0)
                rec.setdefault("clip_factor", []).append(clip)
                del gc, ge, tot, v, x1_hat
            per_bin.append({k: float(np.median(v)) for k, v in rec.items()})
            print(mname, f"t in [{edges[b]:.1f},{edges[b + 1]:.1f})",
                  json.dumps({k: round(v, 4) for k, v in per_bin[-1].items()}), flush=True)
        result["models"][mname] = {"lambda_erg": lam, "per_bin": per_bin}
        del model
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
