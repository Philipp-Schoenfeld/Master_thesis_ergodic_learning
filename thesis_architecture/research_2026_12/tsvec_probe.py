"""E2.7-T causal probe: is the late TSVEC error rise caused by the coupled swarm at beta=1?

Reloads the stored S1 candidate pool (16 control-point sets) of selected E2.1 cells and
re-runs TSVEC on it with three configurations, logging per checkpoint the energy terms
(in beta=1 units), the pool-winner E_arclen/E_param (winner chosen by E_arclen, as in
run_prior_quality), mean path length, swarm spread and kernel mean:

  e27      kernel='fixed', beta=1   (exactly the E2.1/E2.5 configuration)
  b100     kernel='fixed', beta=100 (cold posterior, as the Adam reference uses)
  uncoupled kernel='none'           (16 independent one-particle runs; beta-invariant)

The e27 row at each stored checkpoint is compared with curves.csv as a reproduction check.
CPU by default. Read-only on the run directory; writes only to --out.

  .venv/Scripts/python.exe thesis_architecture/research_2026_12/tsvec_probe.py \
      --run Kontext/2026-12-19_autonome_forschung/runs/e2_1_curves_val \
      --cells A:0:dit630 A:0:ray rand_gmm_complex_30:0:dit630 rand_gmm_complex_30:0:ray \
      --out Kontext/2026-12-19_autonome_forschung/e2_7/tsvec_diag
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from research_2026_12 import run_prior_quality as rpq  # noqa: E402

sa = rpq.sa
CHECKPOINTS = (0, 5, 10, 25, 50, 100, 200, 500, 1000)
CONFIGS = {"e27": dict(kernel="fixed", beta=1.), "b100": dict(kernel="fixed", beta=100.),
           "uncoupled": dict(kernel="none", beta=1.)}


def find_cell(run, shape, seed, method, pool=16, steps=16):
    for f in sorted((Path(run) / "cells").glob("*.json")):
        head = json.loads(f.read_text(encoding="utf-8"))
        m = head[0]
        if (m["shape"], int(m["seed"]), m["method"], int(m["pool"]), int(m["steps"])) == \
                (shape, seed, method, pool, steps) and "start_seed" not in m:
            return head
    raise FileNotFoundError(f"no cell {shape}:{seed}:{method} pool={pool}")


def energy_parts(solver, P, fk):
    """0.5*||r||^2 per term in beta=1 units, averaged over the swarm."""
    X = solver.render(P)
    r, _ = solver._residual_and_dX(X, fk)
    T = X.shape[1]
    n_s = (T - solver.smooth_order) * 2
    n_e = solver.k_idx.shape[0]
    half = lambda z: float((0.5 * (z ** 2).sum(-1)).mean()) / solver.beta  # noqa: E731
    return half(r[:, :n_s]), half(r[:, n_s:n_s + n_e]), half(r[:, n_s + n_e:])


def probe(run, shape, seed, method, iters, device):
    rows = find_cell(run, shape, seed, method)
    s1 = next(r for r in rows if r["stage"] == "S1")
    stored = {int(r["iterations"]): r for r in rows if r["stage"] == "S3" and r["solver"] == "tsvec"}
    cp = np.asarray(s1["candidates_cp"], np.float32)
    start = np.array([s1["start_x"], s1["start_y"]], np.float32)
    phi = dict(rpq.targets("VAL" if "val" in Path(run).name else "CONF25"))[shape]
    coeffs = sa.compute_phi_k(phi)
    from common.tsvec_svgd import TAU, TsvecSvgd, _kernel_and_grad
    out = []
    for name, cfg in CONFIGS.items():
        solver = TsvecSvgd(B=rpq.B, K=10, device=device, arclen_weights=True, **cfg)
        P = solver._to_tensor(cp).clone()
        P[:, 0, :] = solver._to_tensor(start)
        fk = solver._to_tensor(coeffs[0].copy())
        st = solver._to_tensor(start)
        t0 = time.perf_counter()
        for it in range(iters + 1):
            if it in CHECKPOINTS:
                x = sa.render_control_points(P.cpu().numpy(), rpq.B)
                m = rpq.describe(x, coeffs, start, None, [])
                smooth, erg, bnd = energy_parts(solver, P, fk)
                X = solver.render(P)
                k, _ = _kernel_and_grad(X)
                off = k[~torch.eye(len(k), dtype=bool, device=k.device)]
                spread = float(torch.cdist(P.reshape(len(P), -1), P.reshape(len(P), -1)).mean())
                ref = stored.get(it)
                out.append(dict(shape=shape, seed=seed, method=method, config=name, iterations=it,
                                E_arclen=m["E_arclen"], E_param=m["E_param"], length=m["length"],
                                jerk_constant=m["jerk_constant"],
                                pool_mean_length=float(np.mean(np.linalg.norm(np.diff(x, axis=1), axis=-1).sum(1))),
                                pool_median_E_arclen=float(np.median(sa.ergodic_arclen_batch(x, *coeffs))),
                                V_smooth=smooth, V_ergodic=erg, V_boundary=bnd, kernel_offdiag_mean=float(off.mean()),
                                cp_spread=spread,
                                stored_E_arclen=float(ref["E_arclen"]) if ref and name == "e27" else "",
                                seconds=time.perf_counter() - t0))
            if it < iters:
                P, _ = solver.step(P, fk, TAU, start=st)  # TsvecSvgd.run's default step
        print(f"{shape}:{seed}:{method} {name}: {time.perf_counter() - t0:.1f}s", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="run_prior_quality curves run dir (read-only)")
    ap.add_argument("--cells", nargs="+", required=True, help="shape:seed:method, pool 16, 16 steps")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    rows = []
    for spec in a.cells:
        shape, seed, method = spec.split(":")
        rows += probe(a.run, shape, int(seed), method, a.iters, a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"probe_{Path(a.run).name}.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(path)
    return rows


if __name__ == "__main__":
    main()
