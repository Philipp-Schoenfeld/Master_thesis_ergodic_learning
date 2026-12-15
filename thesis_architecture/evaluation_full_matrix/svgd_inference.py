#!/usr/bin/env python3
r"""
svgd_inference.py
=================
TSVEC-SVGD forces INSIDE the CFM flow integration ("SVGD during inference"), an opt-in planner for
the known-target evaluation (Philipp, 2026-12-08: do the ergodic optimisation already at inference
time, and compare the compute speed).

The plain pipeline integrates the flow ODE of the network to the end and only then refines the
candidates with TSVEC-SVGD. Here the same TSVEC-SVGD acts during the integration. At every Euler
step from flow time `t_start` on:

  1. predicted clean sample      x1_hat = x_t + (1 - t) v            (v: CFG velocity of the net;
                                                                       exact for the linear CFM path
                                                                       x_t = (1 - t) x0 + t x1)
  2. SVGD on the prediction      x1_svgd = S^m(x1_hat)              (m preconditioned TSVEC-SVGD
                                  steps of size tau: one joint swarm of the shape's candidates,
                                  the same energy, kernel, target and start pin as the downstream
                                  refinement `svgd_batched.BatchedTsvecSvgdTorch`)
  3. SVGD force in the velocity  (mode 'velocity', the default)
                                  x_{t+dt} = x_t + dt [v + w s(t)^2 alpha],
                                  alpha = (x1_svgd - x1_hat) / tau  (the solver's own update
                                  direction), s(t) = (t - t_start) / (1 - t_start): the same
                                  quadratic ramp as the obstacle guidance of the generator
     or re-anchoring             (mode 'anchor')
                                  x_{t+dt} = (1 - t - dt) x0_hat + (t + dt) (x1_hat + w (x1_svgd - x1_hat)),
                                  x0_hat = x_t - t v, i.e. the predicted endpoint itself is moved.

Why 'velocity' is the default (local trace 2026-12-08, unet630, 100 flow steps, t_start 0.3):
re-anchoring moves the state far off the paths the network was trained on; its next endpoint
prediction then gets WORSE (ergodic error of x1_hat 4.5 at t = 0.3 -> 27 at t = 0.7, up to 17 % of
the control points outside the workspace) although every single SVGD step lowered it, and the final
error was 2-5x that of the plain sample. As an additive velocity term the SVGD force acts like the
obstacle repulsion that already works in this generator: the network keeps steering, the force
bends the flow.

With `n_svgd=0` or `weight=0` the sampler reproduces `CfmPlanner.plan` bit for bit (same random
numbers; `test_svgd_inference.py`).

Only for the start-conditioned particle checkpoints without obstacles (unet630, dit630).

Methods (`ISVGD_METHODS`, method name -> network):
  unet630_isvgd   U-Net lambda=630 with TSVEC-SVGD during the flow integration
  dit630_isvgd    DiT lambda=630, the same
Both are then refined exactly like their plain counterparts (same post-hoc TSVEC budget).
"""
import time

import numpy as np
import torch

from common.tsvec_svgd import TAU, TsvecSvgd
from ergodic_energy_torch import W_SMOOTH

#: method name -> network it samples from
ISVGD_METHODS = {'unet630_isvgd': 'unet630', 'dit630_isvgd': 'dit630'}
#: defaults of the inference-time SVGD (CLI `--isvgd_*` of the runners)
T_START = 0.3        # flow time from which the SVGD acts (as the obstacle / belief guidance hooks)
N_SVGD = 1           # TSVEC-SVGD steps per flow step from T_START on
TAU_ISVGD = TAU      # step size of those steps (the refinement's own 0.1)
WEIGHT = 3.0         # strength w of the SVGD force (calibrated 2026-12-08, calibrate_svgd_inference.py: never worse after 25 TSVEC steps)
MODE = 'velocity'    # 'velocity' (additive force) or 'anchor' (move the predicted endpoint)
MODES = ('velocity', 'anchor')


def isvgd_params(a):
    """dict(t_start, n_svgd, tau, weight) from an argument namespace (defaults where missing)."""
    def get(name, default):
        v = getattr(a, name, None)
        return default if v is None else v
    return dict(t_start=float(get('isvgd_t_start', T_START)), n_svgd=int(get('isvgd_steps', N_SVGD)),
                tau=float(get('isvgd_tau', TAU_ISVGD)), weight=float(get('isvgd_weight', WEIGHT)),
                mode=str(get('isvgd_mode', MODE)))


def add_isvgd_args(p):
    """The `--isvgd_*` flags (shared by the comparison runner, the stress plans and the timing)."""
    p.add_argument('--isvgd_t_start', type=float, default=T_START,
                   help='*_isvgd only: flow time from which TSVEC-SVGD acts during the integration.')
    p.add_argument('--isvgd_steps', type=int, default=N_SVGD,
                   help='*_isvgd only: TSVEC-SVGD steps per flow step.')
    p.add_argument('--isvgd_tau', type=float, default=TAU_ISVGD,
                   help='*_isvgd only: step size of those SVGD steps.')
    p.add_argument('--isvgd_weight', type=float, default=WEIGHT,
                   help='*_isvgd only: strength of the SVGD force in the flow.')
    p.add_argument('--isvgd_mode', type=str, default=MODE, choices=MODES,
                   help="*_isvgd only: 'velocity' = SVGD direction as an additive velocity term (ramped), "
                        "'anchor' = move the predicted endpoint and re-anchor the state on it.")


def n_inference_svgd_steps(steps, t_start, n_svgd):
    """Number of TSVEC-SVGD steps one sampling call performs."""
    return n_svgd * sum(1 for k in range(steps) if k / steps >= t_start - 1e-12)


def _sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


class SvgdInferencePlanner:
    """`apply_cfm_belief.CfmPlanner` with TSVEC-SVGD steps inside the flow integration.

    Same call contract as `CfmPlanner.plan` / `.render`; `run_mission` passes the round's K=10
    target coefficients as `target_k` because the attribute `wants_target` is set. Without
    `target_k` it falls back to the plain sampler."""

    wants_target = True

    def __init__(self, base, B_np, t_start=T_START, n_svgd=N_SVGD, tau=TAU_ISVGD, weight=WEIGHT,
                 mode=MODE, K=10, w_smooth=W_SMOOTH):
        if mode not in MODES:
            raise ValueError(f'mode {mode!r}, expected one of {MODES}')
        self.mode = mode
        if getattr(base.model, 'diffusion_pred', None) is not None:
            raise ValueError('SVGD during inference is implemented for CFM checkpoints only')
        self.base = base
        self.t_start, self.n_svgd, self.tau, self.weight = float(t_start), int(n_svgd), float(tau), float(weight)
        # the downstream refiner's solver (BatchedTsvecSvgdTorch builds the same, without obstacles)
        self.solver = TsvecSvgd(B=np.asarray(B_np, dtype=np.float32), K=K, device=base.device,
                                w_smooth=w_smooth)
        self.last_wallclock = 0.0
        self.last_n_svgd = 0

    # -- the attributes callers read / set on a CfmPlanner -------------------------------------
    @property
    def cfg_weight(self):
        return self.base.cfg_weight

    @cfg_weight.setter
    def cfg_weight(self, v):
        self.base.cfg_weight = v

    def __getattr__(self, name):          # device, nxi, start_cond, model, steps, ...
        return getattr(self.base, name)

    def render(self, cps):
        return self.base.render(cps)

    # -- sampling ---------------------------------------------------------------------------------
    def plan(self, particles, n_candidates=1, start=None, target_k=None, obstacle=None, **kw):
        if obstacle is not None:
            raise NotImplementedError('SVGD during inference has no obstacle handling')
        if target_k is None or self.n_svgd <= 0 or self.weight == 0.0:
            cps = self.base.plan(particles, n_candidates=n_candidates, start=start, **kw)
            self.last_wallclock, self.last_n_svgd = self.base.last_wallclock, 0
            return cps
        t0 = time.perf_counter()
        cps = self._sample(particles, n_candidates, start, target_k)
        _sync(self.base.device)
        self.last_wallclock = time.perf_counter() - t0
        return cps.detach()

    def _sample(self, particles, n, start, target_k):
        """`flow_matching_cond_particles_start.generate_particle_trajectories` for the start-
        conditioned checkpoints (no obstacle, no guide), plus the SVGD correction (module
        docstring). The random numbers are drawn exactly as there."""
        b = self.base
        model, dev, nxi, steps = b.model, b.device, b.nxi, b.steps
        model.eval()
        if particles.ndim == 2:
            particles = particles.unsqueeze(0)
        if particles.shape[0] == 1 and n > 1:
            particles = particles.expand(n, -1, -1).contiguous()
        particles = particles.to(dev)
        x = torch.randn(n, nxi, 2, device=dev)
        dt = 1.0 / steps

        start_b = start_vec = None
        if start is not None and b.start_cond:
            start_b = start.to(dev).reshape(-1, 2)
            if start_b.shape[0] == 1 and n > 1:
                start_b = start_b.expand(n, -1).contiguous()
            start_vec = start_b[0].to(torch.float32)
        inpaint = start_b is not None and b.start_inpaint
        if inpaint:
            x[:, 0, :] = start_b
        mask = torch.cat([torch.zeros(n, dtype=torch.bool, device=dev),
                          torch.ones(n, dtype=torch.bool, device=dev)], dim=0)
        particle_batch = torch.cat([particles, particles], dim=0)
        start_batch = None if start_b is None else torch.cat([start_b, start_b], dim=0)
        phi_k = torch.as_tensor(target_k, dtype=torch.float32, device=dev).reshape(-1)
        n_done = 0

        for step in range(steps):
            if inpaint:
                x[:, 0, :] = start_b.to(x.dtype)
            t_now = step * dt
            t = torch.full((n,), t_now, device=dev)
            with torch.no_grad():
                v_batch, _ = model(torch.cat([x, x], dim=0), torch.cat([t, t], dim=0), particle_batch,
                                   cond_drop_mask=mask, start=start_batch)
            v_cond, v_null = v_batch.chunk(2, dim=0)
            v = v_null + b.cfg_weight * (v_cond - v_null)
            if t_now >= self.t_start - 1e-12:
                x1_hat = (x + (1.0 - t_now) * v).to(torch.float32)
                if start_vec is not None:
                    x1_hat[:, 0, :] = start_vec
                P = x1_hat
                with torch.no_grad():
                    for _ in range(self.n_svgd):
                        P, _ = self.solver.step(P, phi_k, self.tau, start=start_vec)
                n_done += self.n_svgd
                delta = (P - x1_hat).to(x.dtype)
                if self.mode == 'anchor':
                    x = x + v * dt + (self.weight * (t_now + dt)) * delta
                else:
                    s = (t_now - self.t_start) / max(1.0 - self.t_start, 1e-8)
                    x = x + dt * (v + (self.weight * s ** 2 / self.tau) * delta)
            else:
                x = x + v * dt
            if inpaint:
                x[:, 0, :] = start_b
        if start_b is not None:
            x = x.clone()
            x[:, 0, :] = start_b
        self.last_n_svgd = n_done
        return x
