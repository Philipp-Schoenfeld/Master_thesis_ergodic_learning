r"""
sampler_variants.py
===================
Experimental, training-free sampler for the frozen start-conditioned particle CFM
checkpoints (U-Net `ParticleCrossAttnFlowNetwork` and DiT `ParticleDiTFlowNetwork`).

Research use only (Stage A of `Kontext/2026-12-16_unet_dit_research/01_synthese.md`).
The production sampler `flow_matching_cond_particles_start.generate_particle_trajectories`
is NOT modified; this module re-implements the forward passes so that

* the conditioning (particle tokens and every cross-attention key/value) is computed
  once per planning call instead of once per ODE step, candidate and CFG branch;
* the CFG null branch uses a single null token (attention over N identical keys
  returns that key's value exactly, so this is the same function);
* the ODE can be integrated with Euler, midpoint or Heun at a fixed budget of
  network evaluations (NFE), with CFG applied on all steps or only inside a time
  interval (Kynkaanniemi et al., NeurIPS 2024).

`check_equivalence` compares the cached forward with the model's own forward and
the full Euler/CFG trajectory with the production sampler; run it before trusting
any number produced with this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Model type helpers
# ---------------------------------------------------------------------------

def is_dit(model) -> bool:
    return hasattr(model, 'blocks') and hasattr(model, 'final_layer')


def is_unet(model) -> bool:
    return hasattr(model, 'backbone') and hasattr(model, 'flow_head')


# ---------------------------------------------------------------------------
# Conditioning cache
# ---------------------------------------------------------------------------

@dataclass
class CondCache:
    """Per-layer keys/values, each of shape (1, heads, N, head_dim).

    Batch size 1 is broadcast over all candidates: every candidate of one
    planning call shares the same particle cloud.
    """
    kv: list  # list of (k, v) tuples, one per cross-attention layer


def _mha_kv(mha: torch.nn.MultiheadAttention, kv_in: torch.Tensor):
    """Key/value projections of an `nn.MultiheadAttention` (packed in_proj)."""
    E = mha.embed_dim
    h = mha.num_heads
    W, b = mha.in_proj_weight, mha.in_proj_bias
    k = F.linear(kv_in, W[E:2 * E], b[E:2 * E])
    v = F.linear(kv_in, W[2 * E:], b[2 * E:])
    B, N, _ = kv_in.shape
    k = k.view(B, N, h, E // h).transpose(1, 2)
    v = v.view(B, N, h, E // h).transpose(1, 2)
    return k, v


def _mha_query_attend(mha: torch.nn.MultiheadAttention, q_in: torch.Tensor, k, v):
    """Attention of `q_in` (B, L, E) against cached k/v (1 or B, h, N, d)."""
    E = mha.embed_dim
    h = mha.num_heads
    W, b = mha.in_proj_weight, mha.in_proj_bias
    q = F.linear(q_in, W[:E], b[:E])
    B, L, _ = q_in.shape
    q = q.view(B, L, h, E // h).transpose(1, 2)
    if k.shape[0] != B:
        k = k.expand(B, -1, -1, -1)
        v = v.expand(B, -1, -1, -1)
    out = F.scaled_dot_product_attention(q, k, v)
    out = out.transpose(1, 2).reshape(B, L, E)
    return mha.out_proj(out)


@torch.no_grad()
def build_cache(model, particles: torch.Tensor | None) -> CondCache:
    """Cache for one particle cloud (1, N, 3); `particles=None` = CFG null branch."""
    if particles is None:
        tokens = model.null_particle_token  # (1, 1, D): the masked cloud, exactly
    else:
        if particles.ndim == 2:
            particles = particles.unsqueeze(0)
        assert particles.shape[0] == 1, "cache expects one shared particle cloud"
        tokens = model.particle_tokenizer(particles)
    kv = []
    if is_dit(model):
        for blk in model.blocks:
            ca = blk.cross_attn
            h, D = ca.n_heads, tokens.shape[-1]
            k, v = ca.kv(tokens).view(1, tokens.shape[1], 2, h, D // h).permute(2, 0, 3, 1, 4)
            kv.append((k, v))
    elif is_unet(model):
        bb = model.backbone
        for blk in (bb.bot_cross_attn, bb.dec1_cross_attn, bb.dec2_cross_attn):
            kv.append(_mha_kv(blk.cross_attn, blk.kv_proj(tokens)))
    else:
        raise TypeError(f"unsupported model type {type(model).__name__}")
    return CondCache(kv=kv)


# ---------------------------------------------------------------------------
# Cached forward passes (mirror the models' own forward exactly)
# ---------------------------------------------------------------------------

def _dit_forward(model, x, t, start, cache: CondCache):
    h = model.x_embedder(x.permute(0, 2, 1)).permute(0, 2, 1) + model.pos_embed
    c = model.t_embedder(1000.0 * t.view(-1))
    if start is not None:
        c = c + model.start_emb(start)
    for blk, (k, v) in zip(model.blocks, cache.kv):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            blk.adaLN_modulation(c).chunk(6, dim=1)
        mod = blk.norm1(h) * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        h = h + gate_msa.unsqueeze(1) * blk.attn(mod)
        ca = blk.cross_attn
        B, L, D = h.shape
        q = ca.q(blk.norm_cross(h)).view(B, L, ca.n_heads, D // ca.n_heads).transpose(1, 2)
        kk, vv = (k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1)) if k.shape[0] != B else (k, v)
        out = F.scaled_dot_product_attention(q, kk, vv)
        h = h + ca.proj(out.transpose(1, 2).reshape(B, L, D))
        mod = blk.norm2(h) * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        h = h + gate_mlp.unsqueeze(1) * blk.mlp(mod)
    return model.final_layer(h, c)


def _unet_cross(blk, x, k, v):
    """`CrossAttentionBlock.forward` with cached k/v; x is (B, C, L)."""
    q = x.permute(0, 2, 1)
    ca_out = _mha_query_attend(blk.cross_attn, blk.cross_attn_norm(q), k, v)
    return (q + ca_out).permute(0, 2, 1)


def _unet_forward(model, x, t, start, cache: CondCache):
    tokens = model.mpd_layer(x) + model.pos_emb
    time_cond = model.time_emb(t)
    if start is not None:
        time_cond = time_cond + model.start_emb(start)
    bb = model.backbone
    (k_b, v_b), (k_1, v_1), (k_2, v_2) = cache.kv
    e1 = bb.enc1(tokens, time_cond)
    e2 = bb.enc2(e1, time_cond)
    e3 = bb.enc3(e2, time_cond)
    b = bb.bot1(e3, time_cond)
    b_seq = b.permute(0, 2, 1)
    b_norm = bb.self_attn_norm(b_seq)
    sa_out, _ = bb.self_attn(b_norm, b_norm, b_norm, need_weights=False)
    b = (b_seq + sa_out).permute(0, 2, 1)
    b = _unet_cross(bb.bot_cross_attn, b, k_b, v_b)
    b = bb.bot2(b, time_cond)
    b_up = F.interpolate(b, size=e2.shape[-1], mode='linear', align_corners=False)
    d1 = bb.dec1(torch.cat([b_up, e2], dim=1), time_cond)
    d1 = _unet_cross(bb.dec1_cross_attn, d1, k_1, v_1)
    d1_up = F.interpolate(d1, size=e1.shape[-1], mode='linear', align_corners=False)
    d2 = bb.dec2(torch.cat([d1_up, e1], dim=1), time_cond)
    d2 = _unet_cross(bb.dec2_cross_attn, d2, k_2, v_2)
    return model.flow_head(d2)


def cached_velocity(model, x, t, start, cache: CondCache):
    """Velocity field v(x, t | start, cloud) using a precomputed conditioning cache."""
    if is_dit(model):
        return _dit_forward(model, x, t, start, cache)
    return _unet_forward(model, x, t, start, cache)


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------

@dataclass
class SampleStats:
    nfe: int = 0            # sequential velocity evaluations (ODE stages)
    branch_evals: int = 0   # forward passes per candidate incl. CFG null branches


@torch.no_grad()
def sample(model, particles: torch.Tensor, start: torch.Tensor, *, n_samples: int,
           nfe: int = 16, integrator: str = 'euler', cfg_weight: float = 2.0,
           cfg_interval: tuple[float, float] | None = None, x0: torch.Tensor | None = None,
           generator: torch.Generator | None = None, nxi: int = 25, nd: int = 2,
           return_stats: bool = False):
    """Integrate the flow ODE from t=0 to t=1 with a fixed NFE budget.

    integrator: 'euler' (nfe steps), 'midpoint' or 'heun' (nfe/2 steps, 2 stages each).
    cfg_interval: (lo, hi) -> CFG only for lo <= t <= hi, conditional-only elsewhere;
    None = CFG at every evaluation (production behaviour).
    Control point 0 is held at `start` at every stage (start-inpainting checkpoints).
    """
    model.eval()
    dev = next(model.parameters()).device
    if particles.ndim == 2:
        particles = particles.unsqueeze(0)
    if particles.shape[0] > 1 and not torch.equal(particles, particles[:1].expand_as(particles)):
        raise ValueError("sample() conditions all candidates on one particle cloud; "
                         f"got {particles.shape[0]} distinct clouds")
    particles = particles[:1].to(dev)
    start_b = start.to(dev).reshape(1, nd).expand(n_samples, nd).contiguous()
    inpaint = bool(getattr(model, 'start_inpaint', False))

    cache_c = build_cache(model, particles)
    use_cfg = cfg_weight != 1.0
    cache_n = build_cache(model, None) if use_cfg else None
    stats = SampleStats()

    def pin(z):
        if inpaint:
            z = z.clone()
            z[:, 0, :] = start_b
        return z

    def vel(z, t_scalar):
        stats.nfe += 1
        t = torch.full((n_samples,), float(t_scalar), device=dev)
        vc = cached_velocity(model, z, t, start_b, cache_c)
        stats.branch_evals += 1
        guided = use_cfg and (cfg_interval is None
                              or cfg_interval[0] <= t_scalar <= cfg_interval[1])
        if not guided:
            return vc
        vn = cached_velocity(model, z, t, start_b, cache_n)
        stats.branch_evals += 1
        return vn + cfg_weight * (vc - vn)

    if x0 is None:
        x = torch.randn(n_samples, nxi, nd, device=dev, generator=generator)
    else:
        x = x0.to(dev).clone()
    x = pin(x)

    if integrator == 'euler':
        n_steps = nfe
    elif integrator in ('midpoint', 'heun'):
        if nfe % 2:
            raise ValueError("midpoint/heun need an even NFE budget")
        n_steps = nfe // 2
    else:
        raise ValueError(f"unknown integrator {integrator!r}")
    dt = 1.0 / n_steps

    for i in range(n_steps):
        t0 = i * dt
        if integrator == 'euler':
            x = pin(x + dt * vel(x, t0))
        elif integrator == 'midpoint':
            x_mid = pin(x + 0.5 * dt * vel(x, t0))
            x = pin(x + dt * vel(x_mid, t0 + 0.5 * dt))
        else:  # heun
            v1 = vel(x, t0)
            x_e = pin(x + dt * v1)
            v2 = vel(x_e, t0 + dt)
            x = pin(x + 0.5 * dt * (v1 + v2))

    x = x.clone()
    x[:, 0, :] = start_b
    return (x, stats) if return_stats else x


# ---------------------------------------------------------------------------
# Equivalence check against the model's own forward and the production sampler
# ---------------------------------------------------------------------------

@torch.no_grad()
def check_equivalence(model, particles: torch.Tensor, start: torch.Tensor,
                      n_samples: int = 4, steps: int = 8, seed: int = 0) -> dict:
    """Max abs differences: cached vs. native forward (cond + null), and the full
    Euler/CFG=2 trajectory vs. `generate_particle_trajectories` from the same noise."""
    from flow_matching_cond_particles_start import generate_particle_trajectories

    model.eval()
    dev = next(model.parameters()).device
    if particles.ndim == 2:
        particles = particles.unsqueeze(0)
    particles = particles[:1].to(dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(n_samples, 25, 2, device=dev, generator=g)
    t = torch.rand(n_samples, device=dev, generator=g)
    st = start.to(dev).reshape(1, 2).expand(n_samples, 2).contiguous()
    parts_b = particles.expand(n_samples, -1, -1)

    v_ref, _ = model(x, t, parts_b, cond_drop_mask=torch.zeros(n_samples, dtype=torch.bool, device=dev), start=st)
    v_new = cached_velocity(model, x, t, st, build_cache(model, particles))
    vn_ref, _ = model(x, t, parts_b, cond_drop_mask=torch.ones(n_samples, dtype=torch.bool, device=dev), start=st)
    vn_new = cached_velocity(model, x, t, st, build_cache(model, None))

    x0 = torch.randn(n_samples, 25, 2, device=dev, generator=g)
    torch.manual_seed(seed + 1)
    # Production sampler draws its own noise; pass the same tensor through a patched randn.
    orig_randn = torch.randn
    try:
        torch.randn = lambda *a, **k: x0.clone()
        traj_ref, _ = generate_particle_trajectories(
            model, particles, num_samples=n_samples, nxi=25, nd=2, steps=steps,
            device=str(dev), cfg_weight=2.0, start=start.to(dev),
            inpaint_start=bool(getattr(model, 'start_inpaint', False)))
    finally:
        torch.randn = orig_randn
    traj_new = sample(model, particles, start, n_samples=n_samples, nfe=steps,
                      integrator='euler', cfg_weight=2.0, x0=x0)
    scale = float(v_ref.abs().mean())
    return {
        'vel_cond_maxabs': float((v_ref - v_new).abs().max()),
        'vel_null_maxabs': float((vn_ref - vn_new).abs().max()),
        'vel_scale_meanabs': scale,
        'traj_maxabs': float((traj_ref - traj_new).abs().max()),
    }
