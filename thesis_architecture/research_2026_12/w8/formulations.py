"""Common loss/sample interface for the W8 generative formulations.

Model contract (shared by all existing particle models): ``model(x_t, t, particles,
cond_drop_mask=..., start=...) -> (velocity_or_prediction, lambda0)`` and an optional boolean
attribute ``start_inpaint``.

GF0 ``cfm``: port of ``compute_particle_cfm_loss`` from the unet2 worktree
(``flow_matching_cond_particles_start.py``, generator-aware version) and of the Euler/CFG loop of
``generate_particle_trajectories`` on this branch (obstacles and guidance are not part of the
architecture study). The production sampler is not touched (decisions.md, W8 point 10).
Further formulations (GF1-GF5) register themselves in ``FORMULATIONS`` in W8.2.
"""
from __future__ import annotations

import torch

__all__ = ['cfm_draws', 'cfm_loss', 'cfm_sample', 'draws', 'loss', 'sample', 'FORMULATIONS']


def cfm_draws(x1, streams=None, p_drop=0.0) -> dict:
    """All random draws of one *logical* batch (source noise, time, condition dropout).

    Drawn once for the whole batch and sliced per micro-batch, so gradient accumulation is
    exactly equivalent to one large batch (the worktree drew per micro-batch)."""
    streams = streams or {}
    b, device = x1.shape[0], x1.device
    source = streams.get('source')
    x0 = (torch.randn_like(x1) if source is None else
          torch.randn(x1.shape, dtype=x1.dtype, device=device, generator=source))
    t = torch.rand(b, device=device, generator=streams.get('time'))
    drop = torch.rand(b, device=device, generator=streams.get('dropout')) < p_drop
    return dict(x0=x0, t=t, drop=drop)


def cfm_loss(model, x1, particles, *, p_drop=0.0, ergodic=None, streams=None, fp32_aux=False,
             draws=None):
    """Conditional flow-matching loss (+ optional ergodic term on the endpoint estimate).

    ``draws``: slice of ``cfm_draws`` for these rows (drawn here if None).
    Returns (total, parts) with detached scalar parts {'cfm', 'erg'?}."""
    draws = draws if draws is not None else cfm_draws(x1, streams, p_drop)
    b, device = x1.shape[0], x1.device
    x0, t, drop = draws['x0'], draws['t'], draws['drop']
    te = t.view(b, 1, 1)
    xt = (1 - te) * x0 + te * x1
    ut = x1 - x0
    start = x1[:, 0, :].detach()   # first point of the *augmented* target
    inpaint = getattr(model, 'start_inpaint', False)
    if inpaint:
        xt = xt.clone()
        xt[:, 0, :] = start
    v, _ = model(xt, t, particles, cond_drop_mask=drop, start=start)
    loss_cfm = (torch.mean((v[:, 1:] - ut[:, 1:]) ** 2) if inpaint
                else torch.mean((v - ut) ** 2))
    total, parts = loss_cfm, {'cfm': loss_cfm.detach()}
    if ergodic is not None and ergodic.weight > 0.0:
        x1_hat = xt + (1.0 - te) * v
        if inpaint:
            x1_hat = torch.cat([start[:, None, :].to(x1_hat.dtype), x1_hat[:, 1:]], dim=1)
        if fp32_aux:
            with torch.autocast(device.type, enabled=False):
                loss_erg = ergodic(x1_hat.float(), particles.float(), t.float())
        else:
            loss_erg = ergodic(x1_hat, particles, t)
        total = total + ergodic.weight * loss_erg
        parts['erg'] = loss_erg.detach()
    return total, parts


@torch.no_grad()
def cfm_sample(model, particles, *, n=1, nxi=25, nd=2, steps=16, cfg=2.0, start=None,
               generator=None, x0=None):
    """Euler integration with classifier-free guidance v = v_null + w (v_cond - v_null).

    ``particles``: (N, 3) or (1|n, N, 3); ``start``: (2,) or (1|n, 2); ``x0``: optional fixed
    source noise (n, nxi, nd) for paired evaluation (stage A pairing). Returns (n, nxi, nd)."""
    device = next(model.parameters()).device
    if particles.ndim == 2:
        particles = particles[None]
    if particles.shape[0] == 1 and n > 1:
        particles = particles.expand(n, -1, -1)
    particles = particles.to(device).contiguous()
    start_b = None
    if start is not None:
        start_b = start.to(device).reshape(-1, nd)
        if start_b.shape[0] == 1 and n > 1:
            start_b = start_b.expand(n, -1)
        start_b = start_b.contiguous()
    if x0 is not None:
        if tuple(x0.shape) != (n, nxi, nd):
            raise ValueError(f'x0 has shape {tuple(x0.shape)}, expected {(n, nxi, nd)}')
        x = x0.to(device=device, dtype=torch.float32).clone()
    else:
        x = torch.randn(n, nxi, nd, device=device, generator=generator)
    mask = torch.cat([torch.zeros(n, dtype=torch.bool, device=device),
                      torch.ones(n, dtype=torch.bool, device=device)])
    pb = torch.cat([particles, particles])
    sb = None if start_b is None else torch.cat([start_b, start_b])
    inpaint = start_b is not None and getattr(model, 'start_inpaint', False)
    dt = 1.0 / steps
    for k in range(steps):
        if inpaint:
            x[:, 0, :] = start_b.to(x.dtype)
        t = torch.full((2 * n,), k * dt, device=device)
        vb, _ = model(torch.cat([x, x]), t, pb, cond_drop_mask=mask, start=sb)
        v_cond, v_null = vb.chunk(2, dim=0)
        x = x + (v_null + cfg * (v_cond - v_null)) * dt
        if inpaint:
            x[:, 0, :] = start_b
    return x


FORMULATIONS = {'cfm': (cfm_loss, cfm_sample, cfm_draws)}


def draws(name, x1, streams=None, p_drop=0.0) -> dict:
    return FORMULATIONS[name][2](x1, streams, p_drop)


def loss(name, model, x1, particles, **kw):
    return FORMULATIONS[name][0](model, x1, particles, **kw)


def sample(name, model, particles, **kw):
    return FORMULATIONS[name][1](model, particles, **kw)
