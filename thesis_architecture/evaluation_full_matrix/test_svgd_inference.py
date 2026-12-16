#!/usr/bin/env python3
"""Tests of `svgd_inference.py` (CPU, real unet630 checkpoint, ~1-2 min).

    python test_svgd_inference.py
"""
import sys

import numpy as np
import torch

import run_exploration_comparison as rec          # noqa: E402  (sets sys.path)
import run_svgd_convergence as rsc
import sample_annealed_mission as sam
import sample_annealed_mission_overview as ov
import svgd_inference as svi
from common.data import load_truth
from ergodic_energy_torch import coeffs_from_points
from run_ideal_matrix import PLANNER_BUILDERS

DEV = 'cpu'


def _setup(n_particles=128):
    base = PLANNER_BUILDERS['particles'](ov.find_checkpoint('unet630'), DEV)
    base.steps = 20                       # shorter integration, same code path
    names, truths = load_truth(n=1, split='val', resolution=rsc.TRUTH_RES, device=DEV)
    truth = truths[0].float()
    ctx = rec.make_context(DEV)
    phi_k = ctx.ee.target_coeffs(truth)
    torch.manual_seed(0)
    a = ctx.base_args
    parts = sam.acb.phi_particles(truth / truth.max(), n_particles, mode=a.phi_mode,
                                  quantile=a.phi_quantile, device=DEV)      # (N, 3), as in the mission
    return base, ctx, phi_k, parts


def _E(ctx, base, cps, phi_k):
    c = coeffs_from_points(base.render(cps), ctx.ee.k_idx)
    return (ctx.ee.w * 0.5 * ctx.ee.Lambda * (c - phi_k.unsqueeze(0)) ** 2).sum(-1)


def test_off_reproduces_plain(base, ctx, phi_k, parts):
    """No SVGD step inside the integration (t_start beyond 1) -> bit-identical to CfmPlanner.plan."""
    start = torch.tensor([0.5, 0.5])
    torch.manual_seed(123)
    ref = base.plan(parts, n_candidates=3, start=start)
    pl = svi.SvgdInferencePlanner(base, rsc.basis_matrix(), t_start=2.0)
    torch.manual_seed(123)
    out = pl._sample(parts, 3, start, phi_k)
    assert torch.equal(ref, out), float((ref - out).abs().max())
    # n_svgd = 0 takes the plain path itself
    pl0 = svi.SvgdInferencePlanner(base, rsc.basis_matrix(), n_svgd=0)
    torch.manual_seed(123)
    assert torch.equal(ref, pl0.plan(parts, n_candidates=3, start=start, target_k=phi_k))
    print('ok  off == plain CfmPlanner.plan (bit-identical)')


def test_on_pins_start_and_lowers_E(base, ctx, phi_k, parts):
    start = torch.tensor([0.3, 0.7])
    E_plain, E_svgd = [], []
    for seed in range(4):
        torch.manual_seed(seed)
        E_plain.append(_E(ctx, base, base.plan(parts, n_candidates=4, start=start), phi_k))
        # weight 1: this test samples with 20 flow steps (dt 0.05); the force step w*dt/tau*delta would
        # exceed delta for the calibrated default w=3 (calibrated with the real 100 steps, dt 0.01)
        pl = svi.SvgdInferencePlanner(base, rsc.basis_matrix(), weight=1.0)
        torch.manual_seed(seed)
        cps = pl.plan(parts, n_candidates=4, start=start, target_k=phi_k)
        assert torch.allclose(cps[:, 0], start.expand(4, 2)), cps[:, 0]
        assert pl.last_n_svgd == svi.n_inference_svgd_steps(base.steps, svi.T_START, svi.N_SVGD)
        E_svgd.append(_E(ctx, base, cps, phi_k))
    p, s = torch.cat(E_plain), torch.cat(E_svgd)
    print(f'ok  start pinned; median E vs. target: plain {p.median():.3f} -> SVGD during inference '
          f'{s.median():.3f} ({base.steps} flow steps, {pl.last_n_svgd} SVGD steps)')
    assert s.median() < p.median()


def test_counts():
    assert svi.n_inference_svgd_steps(100, 0.3, 1) == 70
    assert svi.n_inference_svgd_steps(100, 0.0, 2) == 200
    assert svi.n_inference_svgd_steps(100, 2.0, 1) == 0
    print('ok  step counts')


if __name__ == '__main__':
    test_counts()
    args = _setup()
    test_off_reproduces_plain(*args)
    test_on_pins_start_and_lowers_E(*args)
    print('all tests passed')
    sys.exit(0)
