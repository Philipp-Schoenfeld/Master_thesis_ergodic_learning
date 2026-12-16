#!/usr/bin/env python3
r"""
time_svgd_inference.py
======================
Wall-clock timing of the initialisation methods of the known-target convergence comparison ON ONE
GPU, so that the convergence curves of `plot_svgd_inference.py` can be put on a common time axis:

  t_init   producing the candidates: network flow integration (unet630 / dit630), the same with
           TSVEC-SVGD during the integration (*_isvgd, `svgd_inference.py`), or the straight rays
           (lintsvec / linadam)
  t_iter   one refinement iteration afterwards (TSVEC-SVGD, Adam-SVGD for linadam), from a run of
           `--n_iters` iterations without state recording

Each measurement is one plan = round 0 of the known-target mission (start (0.5, 0.5), target = the
known density, `rec.run_one` with one round), GPU-synchronised stage times of `run_mission`. The
results (ergodic errors) of these runs are NOT used anywhere -- they are already in the plan / mission
DBs; this script only measures time. First plan of every (method, n_init) is a discarded warm-up.

    python time_svgd_inference.py --n_shapes 2 --n_iters 20        # local mechanics check
    python time_svgd_inference.py                                   # cluster (pin the GPU type)

Output: results/svgd_inference_timing/{timing_raw.csv, timing_summary.csv, hardware.json}
"""
import argparse
import csv
import json
import os
import platform
import time
import types

import numpy as np
import torch

import run_exploration_comparison as rec                     # noqa: E402  (sets sys.path)
import run_svgd_convergence as rsc
import svgd_inference as svi
from common.acquisition import kappa_schedule
from common.data import load_truth

_here = os.path.dirname(os.path.abspath(__file__))
METHODS = ('lintsvec', 'linadam', 'unet630', 'dit630', 'unet630_isvgd', 'dit630_isvgd')


def cfg_for(a, n_init):
    """`rec.run_one` arguments of one known-target plan (as `run_stress_test.plan_cfg`, no trace)."""
    return types.SimpleNamespace(
        n_rounds=1, n_init=n_init, n_iters=a.n_iters, conv_iters=None, walk_len=a.walk_len,
        seg_budget=a.walk_len, condition='ground_truth', ak_fit_iters=200, tsp_points=12,
        tsp_min_dist=0.10, tsp_source='phi', gp_goal_source='phi', obst=None, selfsup_ckpt=None,
        isvgd_t_start=a.isvgd_t_start, isvgd_steps=a.isvgd_steps, isvgd_tau=a.isvgd_tau,
        isvgd_weight=a.isvgd_weight, isvgd_mode=a.isvgd_mode)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--methods', default=','.join(METHODS))
    p.add_argument('--n_inits', default='2,8', help='Candidate counts to time (mission: 2, plans: 8).')
    p.add_argument('--truth_db', default=os.path.join(_here, 'stress_shapes', 'showcase_25.db'))
    p.add_argument('--split', default='stress')
    p.add_argument('--n_shapes', type=int, default=None)
    p.add_argument('--n_iters', type=int, default=200, help='Refinement iterations timed per plan.')
    p.add_argument('--walk_len', type=float, default=4.0)
    p.add_argument('--out_dir', default=os.path.join(_here, 'results', 'svgd_inference_timing'))
    svi.add_isvgd_args(p)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    dev = a.device
    names, truths = load_truth(n=a.n_shapes or 10_000, split=a.split, resolution=rsc.TRUTH_RES,
                               device=dev, db_path=a.truth_db)
    names = list(names)
    ctx = rec.make_context(dev)
    kappas = [kappa_schedule(0, 1, 1.0, 0.05)]
    os.makedirs(a.out_dir, exist_ok=True)
    raw = []
    for method in a.methods.split(','):
        for n_init in [int(x) for x in a.n_inits.split(',')]:
            cfg = cfg_for(a, n_init)
            planner = rec.build_planner(method, cfg, dev)
            bs = ctx.refiner_for(method)
            for j, (i, n) in enumerate([(0, names[0])] + list(enumerate(names))):
                res = rec.run_one(method, 'rbf', n, truths[i].detach().cpu(), planner, bs, ctx.B32, ctx.ee,
                                  ctx.base_args, cfg, kappas, dev, i * 100)
                row = res['rows'][0]
                if j == 0:
                    continue                                   # warm-up
                raw.append(dict(method=method, n_init=n_init, shape=n, t_init=row['t_init'],
                                t_refine=row['t_refine'], n_iters=a.n_iters,
                                t_iter=row['t_refine'] / max(a.n_iters, 1),
                                n_isvgd_steps=getattr(planner, 'last_n_svgd', 0) or 0))
                print(f'  [{method} n={n_init}] {n}: t_init {row["t_init"]:.3f}s  '
                      f't_iter {1e3 * row["t_refine"] / max(a.n_iters, 1):.2f}ms', flush=True)
            del planner
            if dev.startswith('cuda'):
                torch.cuda.empty_cache()
    with open(os.path.join(a.out_dir, 'timing_raw.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0]))
        w.writeheader()
        w.writerows(raw)
    summ = []
    for (m, n) in dict.fromkeys((r['method'], r['n_init']) for r in raw):
        sel = [r for r in raw if r['method'] == m and r['n_init'] == n]
        ti = np.array([r['t_init'] for r in sel])
        tt = np.array([r['t_iter'] for r in sel])
        summ.append(dict(method=m, n_init=n, n_plans=len(sel), t_init_median=float(np.median(ti)),
                         t_init_q25=float(np.quantile(ti, 0.25)), t_init_q75=float(np.quantile(ti, 0.75)),
                         t_iter_median=float(np.median(tt)), t_iter_q25=float(np.quantile(tt, 0.25)),
                         t_iter_q75=float(np.quantile(tt, 0.75)),
                         n_isvgd_steps=int(max(r['n_isvgd_steps'] for r in sel))))
    with open(os.path.join(a.out_dir, 'timing_summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    hw = dict(device=dev, host=platform.node(), torch=torch.__version__,
              gpu=torch.cuda.get_device_name(0) if dev.startswith('cuda') else None,
              isvgd=svi.isvgd_params(a), n_iters=a.n_iters, truth_db=a.truth_db,
              created=time.strftime('%Y-%m-%d %H:%M:%S'))
    with open(os.path.join(a.out_dir, 'hardware.json'), 'w') as f:
        json.dump(hw, f, indent=1)
    for s in summ:
        print(f'{s["method"]:15s} n_init={s["n_init"]}: t_init {s["t_init_median"]:.3f}s  '
              f't_iter {1e3 * s["t_iter_median"]:.2f}ms  ({s["n_isvgd_steps"]} SVGD steps during inference)')
    print('->', a.out_dir)


if __name__ == '__main__':
    main()
