"""Common loss/sample interface for the W8 generative formulations.

Model contract (shared by all existing particle models): ``model(x_t, t, particles,
cond_drop_mask=..., start=...) -> (velocity_or_prediction, lambda0)`` and an optional boolean
attribute ``start_inpaint``.

GF0 ``cfm``: port of ``compute_particle_cfm_loss`` from the unet2 worktree
(``flow_matching_cond_particles_start.py``, generator-aware version) and of the Euler/CFG loop of
``generate_particle_trajectories`` on this branch (obstacles and guidance are not part of the
architecture study). The production sampler is not touched (decisions.md, W8 point 10).
GF1-GF5 share the start pinning and paired input contract with GF0.
"""
from __future__ import annotations

import math
import torch
from .variants import DENSE, unpack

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
        if getattr(model, 'w8_encoder', None) in DENSE:
            particles = unpack(particles)[0]
        if 'keep_weight' in draws:
            # Standard t^2 ramp with dropped rows zeroed, normalized over the logical batch.
            t = t * draws['keep_weight'].sqrt()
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
    if x0 is None and getattr(model, 'formulation', None) == 'wta':
        x = torch.zeros(n, nxi, nd, device=device)
    elif x0 is not None:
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
    form = getattr(model, 'formulation', 'cfm')
    if steps < 1:
        raise ValueError('Expected positive steps')
    if form in ('regression', 'wta', 'selfsup'):
        if form != 'selfsup':
            x.zero_()
        if inpaint:
            x[:, 0] = start_b
        if form == 'wta':
            if n > 16:
                raise ValueError('WTA has only 16 hypotheses')
            same = particles.stride(0) == 0 or torch.equal(particles, particles[:1].expand_as(particles))
            if start_b is None:
                raise ValueError('WTA requires a shared start')
            if not same or not torch.equal(start_b, start_b[:1].expand_as(start_b)):
                raise ValueError('WTA expects one shared condition')
            z, _ = model(x[:1], x.new_zeros(1), particles[:1], start=start_b[:1])
            # Evaluation scores the first member as N=1 even when it requests all 16.
            if generator is None and x0 is not None and nxi * nd >= 16:
                # Rank 16 iid Gaussian coordinates from the paired Stage A source.
                order = x0[0].flatten()[:16].argsort()
            else:
                rng_device = generator.device if generator is not None else device
                order = torch.randperm(16, generator=generator, device=rng_device)
            x = model.heads(z.flatten(1)).reshape(16, nxi, nd)[order[:n].to(device)]
        elif (form == 'regression' and start_b is not None
              and torch.equal(particles, particles[:1].expand_as(particles))
              and torch.equal(start_b, start_b[:1].expand_as(start_b))):
            single, _ = model(x[:1], x.new_zeros(1), particles[:1], start=start_b[:1])
            x = single.expand(n, -1, -1).clone()
        else:
            x, _ = model(x, x.new_zeros(n), particles, start=start_b)
        if inpaint:
            x[:, 0] = start_b
        return x
    dt = 1.0 / steps
    for k in range(steps):
        if inpaint:
            x[:, 0, :] = start_b.to(x.dtype)
        t = torch.full((2 * n,), k * dt, device=device)
        kwargs = dict(step=torch.full_like(t, dt)) if form == 'shortcut' else {}
        vb, _ = model(torch.cat([x, x]), t, pb, cond_drop_mask=mask, start=sb, **kwargs)
        v_cond, v_null = vb.chunk(2, dim=0)
        v = v_null + cfg * (v_cond - v_null)
        if form == 'diffusion':
            # Deterministic DDIM as a rotation from noise to data (reverse time convention).
            angle = math.pi * dt / 2
            x = math.cos(angle) * x + math.sin(angle) * v
        else:
            x = x + v * dt
        if inpaint:
            x[:, 0, :] = start_b
    return x


def shortcut_draws(x1, streams=None, p_drop=0.0):
    d = cfm_draws(x1, streams, p_drop)
    # One row in four bootstraps two half steps. The other rows learn the 1/16 base step.
    level = torch.randint(0, 4, (len(x1),), device=x1.device,
                          generator=(streams or {}).get('time'))
    boot = torch.arange(len(x1), device=x1.device) % 4 == 3
    d['step'] = torch.where(boot, 0.5 ** level.float(), 1/16)
    d['t'] = torch.floor(d['t'] / d['step']) * d['step']
    return d


def variant_loss(model, x1, particles, *, draws=None, ergodic=None, streams=None, p_drop=0., **kw):
    if draws is not None and 'keep_weight' in draws:
        raise ValueError('TR2 requires the CFM loss')
    form = model.formulation
    if draws is None:
        draws = FORMULATIONS[form][2](x1, streams, p_drop)
    x0, t, drop = draws['x0'], draws['t'], draws['drop']
    start = x1[:, 0]
    te = t[:, None, None]

    def predict(x, time, step=None):
        x = torch.cat((start[:, None], x[:, 1:]), 1)
        extra = {} if step is None else dict(step=step)
        return model(x, time, particles, cond_drop_mask=drop, start=start, **extra)[0]

    if form == 'diffusion':
        a, b = torch.cos(te * math.pi/2), torch.sin(te * math.pi/2)
        xt = a*x0 + b*x1
        target = a*x1 - b*x0
        pred = predict(xt, t)
        endpoint = b*xt + a*pred
    elif form == 'shortcut':
        dt = draws['step']
        xt = (1-te)*x0 + te*x1
        target = x1-x0
        mask = dt > 1/16
        with torch.no_grad():
            if mask.any():
                half = dt[mask]/2

                def teacher(z, time):
                    z = torch.cat((start[mask, None], z[:, 1:]), 1)
                    return model(z, time, particles[mask], cond_drop_mask=drop[mask],
                                 start=start[mask], step=half)[0]

                v = teacher(xt[mask], t[mask])
                mid = xt[mask] + half[:, None, None]*v
                target[mask] = (v + teacher(mid, t[mask]+half))/2
        pred = predict(xt, t, dt)
        endpoint = xt + (1-te)*pred
    else:
        pred = predict(x0 if form == 'selfsup' else torch.zeros_like(x0), torch.zeros_like(t))
        target = x1
        endpoint = pred
        t = torch.ones_like(t)
    if form == 'wta':
        heads = model.heads(pred.flatten(1)).view(len(x1), 16, *x1.shape[1:])
        errors = (heads[:, :, 1:] - x1[:, None, 1:]).square().mean((-1, -2))
        best, index = errors.min(-1)
        endpoint = heads[torch.arange(len(x1), device=x1.device), index]
        primary = .95*best.mean() + .05*errors.mean()
    elif form == 'selfsup':
        if ergodic is None or ergodic.weight <= 0:
            raise ValueError('Self-supervision needs a positive ergodic loss')
        primary = pred.new_zeros(())
    else:
        primary = (pred[:, 1:] - target[:, 1:]).square().mean()
    parts = {form: primary.detach()}
    if ergodic is not None and ergodic.weight > 0:
        endpoint = torch.cat((start[:, None], endpoint[:, 1:]), 1)
        aux = ergodic(endpoint, particles, t)
        parts['erg'] = aux.detach()
        primary = primary + ergodic.weight * aux
    return primary, parts


FORMULATIONS = {'cfm': (cfm_loss, cfm_sample, cfm_draws)}


for _form in ('diffusion', 'shortcut', 'regression', 'wta', 'selfsup'):
    FORMULATIONS[_form] = (variant_loss, cfm_sample,
                           shortcut_draws if _form == 'shortcut' else cfm_draws)


def draws(name, x1, streams=None, p_drop=0.0) -> dict:
    return FORMULATIONS[name][2](x1, streams, p_drop)


def loss(name, model, x1, particles, **kw):
    return FORMULATIONS[name][0](model, x1, particles, **kw)


def sample(name, model, particles, **kw):
    return FORMULATIONS[name][1](model, particles, **kw)
