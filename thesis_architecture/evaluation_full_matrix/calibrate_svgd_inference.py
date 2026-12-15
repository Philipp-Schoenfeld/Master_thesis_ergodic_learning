#!/usr/bin/env python3
r"""
calibrate_svgd_inference.py
===========================
Small calibration of the inference-time SVGD (`svgd_inference.py`) on heldout shapes that are in
NONE of the known-target benchmarks (showcase25 / stress use the stress shapes): the `--shapes`
of the 'val' split (default: two glyphs, a GMM, an analytic polygon), known target (phi = truth / max), start (0.5, 0.5),
`--n_init` candidates, `--seeds` seeds. Per configuration: ergodic error vs. the target of the raw
samples and after `--post` TSVEC-SVGD iterations (the refinement the missions run afterwards),
best candidate and median, plus the sampling wall time.

    python calibrate_svgd_inference.py                       # default grid, CPU ok (~20-30 min)
    python calibrate_svgd_inference.py --net dit630 --device cuda

Output: results/svgd_inference_calibration/<net>.csv (+ printed table).
"""
import argparse
import csv
import itertools
import os
import time

import numpy as np
import torch

import run_exploration_comparison as rec                     # noqa: E402  (sets sys.path)
import run_svgd_convergence as rsc
import sample_annealed_mission as sam
import sample_annealed_mission_overview as ov
import svgd_inference as svi
from common.data import load_truth
from common.tsvec_svgd import TAU, TsvecSvgd
from ergodic_energy_torch import W_SMOOTH, coeffs_from_points
from run_ideal_matrix import PLANNER_BUILDERS

_here = os.path.dirname(os.path.abspath(__file__))

#: (mode, t_start, weight, n_svgd); ('plain', ...) = no SVGD during inference
DEFAULT_GRID = ([('plain', None, 0.0, 0)] +
                [('velocity', ts, w, 1) for ts, w in itertools.product((0.3, 0.6), (1.0, 3.0, 10.0))] +
                [('anchor', 0.9, 1.0, 1)])

#: holdout shapes of different kinds (glyph x2, GMM, analytic polygon); not 'greek_upper_0', whose
#: density is identical to 'A' (capital alpha), and not part of any ground-truth benchmark
DEFAULT_SHAPES = 'A,korean_5,rand_gmm_10,rand_ana_poly_10'
# weight 30 was dropped from the grid after a first pass (2026-12-08): it made the raw samples worse
# (median error x2-4 on 'A') for both t_start values


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--net', default='unet630', choices=sorted(set(svi.ISVGD_METHODS.values())))
    p.add_argument('--shapes', type=str, default=DEFAULT_SHAPES, help='Comma-separated val shapes.')
    p.add_argument('--seeds', type=int, default=2)
    p.add_argument('--n_init', type=int, default=4)
    p.add_argument('--post', type=int, default=25)
    p.add_argument('--grid', type=str, default=None,
                   help="Python list of (mode, t_start, weight, n_svgd) tuples (default: DEFAULT_GRID).")
    p.add_argument('--out_dir', default=os.path.join(_here, 'results', 'svgd_inference_calibration'))
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    grid = eval(a.grid) if a.grid else DEFAULT_GRID
    dev = a.device
    labels = a.shapes.split(',')
    names, truths = load_truth(labels=labels, n=len(labels), split='val', resolution=rsc.TRUTH_RES, device=dev)
    ctx = rec.make_context(dev)
    ee, B_np = ctx.ee, rsc.basis_matrix(rsc.NXI, rsc.N_POINTS, rsc.DEGREE)
    base = PLANNER_BUILDERS['particles'](ov.find_checkpoint(a.net), dev)
    solver = TsvecSvgd(B=B_np, K=10, device=dev, w_smooth=W_SMOOTH)
    start = torch.tensor([0.5, 0.5], device=dev)

    def E(cps, phi_k):
        c = coeffs_from_points(base.render(cps), ee.k_idx)
        return (ee.w * 0.5 * ee.Lambda * (c - phi_k.unsqueeze(0)) ** 2).sum(-1)

    rows = []
    for name, truth in zip(names, truths):
        phi = (truth / truth.max()).float()
        phi_k = ee.target_coeffs(phi)
        for seed in range(a.seeds):
            torch.manual_seed(seed)
            parts = sam.acb.phi_particles(phi, ctx.base_args.n_particles, mode=ctx.base_args.phi_mode,
                                          quantile=ctx.base_args.phi_quantile, device=dev)
            for mode, ts, w, m in grid:
                pl = (base if mode == 'plain' else
                      svi.SvgdInferencePlanner(base, B_np, t_start=ts, n_svgd=m, weight=w, mode=mode))
                torch.manual_seed(1000 + seed)
                t0 = time.perf_counter()
                with torch.no_grad():
                    kw = {} if mode == 'plain' else dict(target_k=phi_k)
                    cps = pl.plan(parts, n_candidates=a.n_init, start=start, **kw)
                if dev.startswith('cuda'):
                    torch.cuda.synchronize()
                t_s = time.perf_counter() - t0
                e0 = E(cps, phi_k)
                P = cps.clone()
                for _ in range(a.post):
                    P, _ = solver.step(P, phi_k, TAU, start=start)
                e1 = E(P, phi_k)
                rows.append(dict(net=a.net, shape=name, seed=seed, mode=mode, t_start=ts, weight=w, n_svgd=m,
                                 E_raw_best=float(e0.min()), E_raw_med=float(e0.median()),
                                 E_post_best=float(e1.min()), E_post_med=float(e1.median()),
                                 seconds=t_s))
                print(f'{name} s{seed} {mode:8s} ts={ts} w={w} m={m}: raw {e0.min():.3f}/{e0.median():.3f}  '
                      f'+{a.post} {e1.min():.3f}/{e1.median():.3f}  {t_s:.1f}s', flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f'{a.net}.csv')
    with open(out, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    # summary: geometric mean over (shape, seed) of the ratio to 'plain' (paired)
    print(f'\n{"config":32s} raw best  raw med  post best  post med   (ratio to plain, geometric mean; < 1 = better)')
    key = lambda r: (r['mode'], r['t_start'], r['weight'], r['n_svgd'])   # noqa: E731
    plain = {(r['shape'], r['seed']): r for r in rows if r['mode'] == 'plain'}
    for cfg in dict.fromkeys(key(r) for r in rows):
        sel = [r for r in rows if key(r) == cfg]
        rat = {c: np.exp(np.mean([np.log(r[c] / plain[(r['shape'], r['seed'])][c]) for r in sel]))
               for c in ('E_raw_best', 'E_raw_med', 'E_post_best', 'E_post_med')}
        print(f'{str(cfg):32s} {rat["E_raw_best"]:8.3f} {rat["E_raw_med"]:8.3f} {rat["E_post_best"]:10.3f} '
              f'{rat["E_post_med"]:9.3f}   {np.mean([r["seconds"] for r in sel]):.1f}s')
    print('->', out)


if __name__ == '__main__':
    main()
