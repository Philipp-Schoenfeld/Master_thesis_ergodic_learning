"""W8 backbones BB4-BB8 (06_w8_plan.md section 1a).

Every class keeps the model contract and the conditioning of the DiT baseline
(``flow_matching_cond_particles_dit.ParticleDiTFlowNetwork``) and changes only the backbone axis:

* the same Conv1d(k=3) control-point embedding + fixed 1D sin-cos table,
* the same time embedding (``TimestepEmbedder`` on 1000 t) plus ``StartEmbedding`` as the global
  conditioning vector c,
* the same ``ParticleTokenizer`` (RFF sigma = 1, redrawn from RFF_SEED by ``candidates.build_model``)
  and the same learned null token for classifier-free guidance,
* the same adaLN-modulated, zero-initialized ``FinalLayer`` (fresh networks predict v = 0) and
  ``start_inpaint`` handling.

Backbones:

* BB4 ``UViTNetwork``: DiT cross blocks with U-ViT long skips (Bao et al., CVPR 2023): the output of
  shallow block i is concatenated to the input of deep block (depth-1-i) and mapped back with
  LayerNorm + Linear(2D -> D).
* BB5 ``MMDiTNetwork``: MM-DiT joint attention (Esser et al., ICML 2024): trajectory tokens and
  particle tokens form one sequence for attention, each modality has its own qkv/proj/MLP/adaLN
  weights. No separate cross-attention.
* BB6 ``PerceiverNetwork``: Perceiver-IO style (Jaegle et al., ICLR 2022): M learned latents read the
  particle tokens once by cross-attention and are refined by latent self-attention (independent of
  the flow time); the trajectory tokens query the latents through DiT cross blocks. The decoder cost is independent of particle count.
  The uncached sampler recomputes the encoder at every step.
* BB7 ``ResMLPNetwork``: residual MLP on the flattened 25 x 2 control points; the particle condition
  enters as a vector from attention pooling with learned seed queries (Set Transformer PMA,
  Lee et al., ICML 2019), never global average pooling.
* BB8 ``SSMNetwork``: Mamba-style bidirectional selective state-space mixer (Gu & Dao 2023;
  bidirectional as in Vision Mamba, Zhu et al. 2024) in pure PyTorch (sequential scan over the 25
  tokens, no CUDA kernel) + particle cross-attention + MLP, adaLN-Zero.

All new residual branches are gated by adaLN-Zero gates or zero-initialized output projections, so a
fresh network is the identity on its token stream and predicts a zero velocity (CLAUDE.md rule).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as _data  # noqa: F401  (puts thesis_architecture on sys.path)
from flow_matching_cond_particles_dit import (  # noqa: E402
    Attention, CrossAttention, DiTCrossBlock, FinalLayer, ParticleTokenizer, StartEmbedding,
    TimestepEmbedder, get_1d_sincos_pos_embed, modulate,
)

__all__ = ['UViTNetwork', 'MMDiTNetwork', 'PerceiverNetwork', 'ResMLPNetwork', 'SSMNetwork',
           'BACKBONES', 'backbone_kwargs']


def _xavier_linears(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def _zero(linear: nn.Linear) -> None:
    nn.init.zeros_(linear.weight)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


class _ParticleFlowBase(nn.Module):
    """Shared embedding, conditioning, null token, final layer and inpainting flag."""

    def __init__(self, nxi: int, nd: int, D: int, start_inpaint: bool, kernel_size: int = 3):
        super().__init__()
        self.nxi, self.nd, self.D = nxi, nd, D
        if start_inpaint:
            self.register_buffer('start_inpaint_flag', torch.ones(()))
        self._register_load_state_dict_pre_hook(self._adopt_inpaint_flag)
        self.x_embedder = nn.Conv1d(nd, D, kernel_size, padding=kernel_size // 2)
        self.register_buffer(
            'pos_embed', torch.from_numpy(get_1d_sincos_pos_embed(D, nxi)).unsqueeze(0),
            persistent=False)
        self.t_embedder = TimestepEmbedder(D)
        self.start_emb = StartEmbedding(D=D, nd=nd)
        self.particle_tokenizer = ParticleTokenizer(D=D)
        self.null_particle_token = nn.Parameter(torch.zeros(1, 1, D))
        self.final_layer = FinalLayer(D, nd)

    def _base_init(self) -> None:
        """DiT ``initialize_weights`` for the shared parts (call after building the backbone)."""
        _xavier_linears(self)
        w = self.x_embedder.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.x_embedder.bias)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        _zero(self.final_layer.adaLN_modulation[-1])
        _zero(self.final_layer.linear)

    @property
    def start_inpaint(self) -> bool:
        return 'start_inpaint_flag' in self._buffers

    def _adopt_inpaint_flag(self, state_dict, prefix, *args):
        if prefix + 'start_inpaint_flag' in state_dict and not self.start_inpaint:
            self.register_buffer('start_inpaint_flag', torch.ones((), device=self.pos_embed.device))

    def _embed(self, x, t, particles, cond_drop_mask, start):
        h = self.x_embedder(x.permute(0, 2, 1)).permute(0, 2, 1) + self.pos_embed
        c = self.t_embedder(1000.0 * t.view(-1))
        if start is not None:
            c = c + self.start_emb(start)
        tokens = self.particle_tokenizer(particles)
        if cond_drop_mask is not None:
            mask = cond_drop_mask.view(-1, 1, 1).to(tokens.dtype)
            tokens = tokens * (1.0 - mask) + self.null_particle_token * mask
        return h, c, tokens


# --------------------------------------------------------------------------------------------
# BB4 U-ViT
# --------------------------------------------------------------------------------------------
class UViTNetwork(_ParticleFlowBase):
    """DiT cross blocks with long skips: ``n_in`` shallow, ``n_mid`` middle, ``n_in`` deep blocks."""

    def __init__(self, nxi=25, nd=2, D=384, n_in=3, n_mid=0, n_heads=6, mlp_ratio=4.0,
                 start_inpaint=False):
        super().__init__(nxi, nd, D, start_inpaint)
        self.in_blocks = nn.ModuleList([DiTCrossBlock(D, n_heads, mlp_ratio) for _ in range(n_in)])
        self.mid_blocks = nn.ModuleList([DiTCrossBlock(D, n_heads, mlp_ratio)
                                         for _ in range(n_mid)])
        self.out_blocks = nn.ModuleList([DiTCrossBlock(D, n_heads, mlp_ratio)
                                         for _ in range(n_in)])
        # U-ViT skip: Linear(concat(h, skip)) after a LayerNorm of the concatenation.
        self.skip_norms = nn.ModuleList([nn.LayerNorm(2 * D) for _ in range(n_in)])
        self.skip_linears = nn.ModuleList([nn.Linear(2 * D, D) for _ in range(n_in)])
        self._base_init()
        for blk in [*self.in_blocks, *self.mid_blocks, *self.out_blocks]:
            _zero(blk.adaLN_modulation[-1])
            _zero(blk.cross_attn.proj)
        # Skip maps keep U-ViT's LayerNorm + Linear with xavier init; the zero final layer still
        # makes the fresh network predict v = 0.


    def forward(self, x, t, particles, cond_drop_mask=None, start=None):
        h, c, tokens = self._embed(x, t, particles, cond_drop_mask, start)
        skips = []
        for blk in self.in_blocks:
            h = blk(h, c, tokens)
            skips.append(h)
        for blk in self.mid_blocks:
            h = blk(h, c, tokens)
        for blk, norm, lin in zip(self.out_blocks, self.skip_norms, self.skip_linears):
            h = lin(norm(torch.cat([h, skips.pop()], dim=-1)))
            h = blk(h, c, tokens)
        return self.final_layer(h, c), None


# --------------------------------------------------------------------------------------------
# BB5 MM-DiT
# --------------------------------------------------------------------------------------------
class _ModalityStream(nn.Module):
    """Per-modality weights of one MM-DiT block (adaLN, qkv, proj, MLP)."""

    def __init__(self, D, mlp_ratio, last: bool):
        super().__init__()
        self.last = last
        self.norm1 = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(D, 3 * D)
        n_mod = 2 if last else 6     # the last context stream only feeds keys/values
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(D, n_mod * D))
        if not last:
            self.proj = nn.Linear(D, D)
            self.norm2 = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
            hidden = int(D * mlp_ratio)
            self.mlp = nn.Sequential(nn.Linear(D, hidden), nn.GELU(approximate='tanh'),
                                     nn.Linear(hidden, D))

    def pre(self, x, c):
        mod = self.adaLN_modulation(c).chunk(2 if self.last else 6, dim=1)
        return self.qkv(modulate(self.norm1(x), mod[0], mod[1])), mod

    def post(self, x, attn_out, mod):
        _, _, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod
        x = x + gate_msa.unsqueeze(1) * self.proj(attn_out)
        return x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))


class MMDiTBlock(nn.Module):
    def __init__(self, D, n_heads, mlp_ratio, last_context: bool):
        super().__init__()
        self.n_heads = n_heads
        self.x_stream = _ModalityStream(D, mlp_ratio, last=False)
        self.c_stream = _ModalityStream(D, mlp_ratio, last=last_context)

    def forward(self, h, ctx, c):
        B, L, D = h.shape
        S = ctx.shape[1]
        nh = self.n_heads
        qkv_x, mod_x = self.x_stream.pre(h, c)
        qkv_c, mod_c = self.c_stream.pre(ctx, c)
        qkv = torch.cat([qkv_x, qkv_c], dim=1).view(B, L + S, 3, nh, D // nh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.c_stream.last:
            q = q[:, :, :L]          # context outputs of the last block are discarded
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, -1, D)
        h = self.x_stream.post(h, out[:, :L], mod_x)
        if not self.c_stream.last:
            ctx = self.c_stream.post(ctx, out[:, L:], mod_c)
        return h, ctx


class MMDiTNetwork(_ParticleFlowBase):
    def __init__(self, nxi=25, nd=2, D=384, depth=4, n_heads=6, mlp_ratio=4.0,
                 start_inpaint=False):
        super().__init__(nxi, nd, D, start_inpaint)
        self.blocks = nn.ModuleList([MMDiTBlock(D, n_heads, mlp_ratio, last_context=(i == depth - 1))
                                     for i in range(depth)])
        self._base_init()
        for blk in self.blocks:
            for s in (blk.x_stream, blk.c_stream):
                _zero(s.adaLN_modulation[-1])

    def forward(self, x, t, particles, cond_drop_mask=None, start=None):
        h, c, ctx = self._embed(x, t, particles, cond_drop_mask, start)
        for blk in self.blocks:
            h, ctx = blk(h, ctx, c)
        return self.final_layer(h, c), None


# --------------------------------------------------------------------------------------------
# BB6 Perceiver-IO style
# --------------------------------------------------------------------------------------------
class _PreNormBlock(nn.Module):
    """Pre-LN transformer block without time conditioning (latent processing)."""

    def __init__(self, D, n_heads, mlp_ratio, cross: bool):
        super().__init__()
        self.cross = cross
        self.norm_q = nn.LayerNorm(D)
        if cross:
            self.norm_kv = nn.LayerNorm(D)
            self.attn = CrossAttention(D, n_heads)
        else:
            self.attn = Attention(D, n_heads)
        self.norm2 = nn.LayerNorm(D)
        hidden = int(D * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(D, hidden), nn.GELU(approximate='tanh'),
                                 nn.Linear(hidden, D))

    def forward(self, z, kv=None):
        if self.cross:
            z = z + self.attn(self.norm_q(z), self.norm_kv(kv))
        else:
            z = z + self.attn(self.norm_q(z))
        return z + self.mlp(self.norm2(z))


class PerceiverNetwork(_ParticleFlowBase):
    def __init__(self, nxi=25, nd=2, D=384, n_latents=32, n_latent_self=2, depth=4, n_heads=6,
                 mlp_ratio=4.0, start_inpaint=False):
        super().__init__(nxi, nd, D, start_inpaint)
        self.latents = nn.Parameter(torch.randn(1, n_latents, D) * 0.02)
        self.encoder = nn.ModuleList(
            [_PreNormBlock(D, n_heads, mlp_ratio, cross=True)]
            + [_PreNormBlock(D, n_heads, mlp_ratio, cross=False) for _ in range(n_latent_self)])
        # Final latent norm: the decoder's keys/values get the same scale as the LayerNorm'ed
        # particle tokens of the DiT baseline.
        self.latent_norm = nn.LayerNorm(D)
        self.blocks = nn.ModuleList([DiTCrossBlock(D, n_heads, mlp_ratio) for _ in range(depth)])
        self._base_init()
        for blk in self.encoder:
            _zero(blk.attn.proj)
        for blk in self.blocks:
            _zero(blk.adaLN_modulation[-1])
            _zero(blk.cross_attn.proj)

    def encode(self, tokens):
        z = self.latents.expand(tokens.shape[0], -1, -1)
        z = self.encoder[0](z, tokens)
        for blk in self.encoder[1:]:
            z = blk(z)
        return self.latent_norm(z)

    def forward(self, x, t, particles, cond_drop_mask=None, start=None):
        h, c, tokens = self._embed(x, t, particles, cond_drop_mask, start)
        z = self.encode(tokens)
        for blk in self.blocks:
            h = blk(h, c, z)
        return self.final_layer(h, c), None


# --------------------------------------------------------------------------------------------
# BB7 residual MLP on flattened control points
# --------------------------------------------------------------------------------------------
class AttentionPool(nn.Module):
    """Set Transformer PMA: k learned seed queries attend to the tokens; the k outputs are
    concatenated (no averaging over tokens)."""

    def __init__(self, D, n_heads, k_seeds):
        super().__init__()
        self.seeds = nn.Parameter(torch.randn(1, k_seeds, D) * 0.02)
        self.norm = nn.LayerNorm(D)
        self.attn = CrossAttention(D, n_heads)

    def forward(self, tokens):
        q = self.seeds.expand(tokens.shape[0], -1, -1)
        return (q + self.attn(q, self.norm(tokens))).flatten(1)


class _ResMLPBlock(nn.Module):
    def __init__(self, H, D, mlp_ratio):
        super().__init__()
        self.norm = nn.LayerNorm(H, elementwise_affine=False, eps=1e-6)
        hidden = int(H * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(H, hidden), nn.GELU(approximate='tanh'),
                                 nn.Linear(hidden, H))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(D, 3 * H))

    def forward(self, z, c):
        shift, scale, gate = self.adaLN_modulation(c).chunk(3, dim=1)
        return z + gate * self.mlp(self.norm(z) * (1 + scale) + shift)


class ResMLPNetwork(_ParticleFlowBase):
    """The control points are flattened (nxi * nd values); the token-level parts of the base class
    (Conv1d embedding, sin-cos table, token final layer) are not used, only the conditioning."""

    def __init__(self, nxi=25, nd=2, D=384, H=768, depth=3, mlp_ratio=2.0, k_seeds=4, n_heads=6,
                 start_inpaint=False):
        super().__init__(nxi, nd, D, start_inpaint)
        del self.x_embedder, self.final_layer
        self.in_proj = nn.Linear(nxi * nd, H)
        self.pool = AttentionPool(D, n_heads, k_seeds)
        self.cond_proj = nn.Sequential(nn.Linear(k_seeds * D, D), nn.SiLU(), nn.Linear(D, D))
        self.blocks = nn.ModuleList([_ResMLPBlock(H, D, mlp_ratio) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(H, elementwise_affine=False, eps=1e-6)
        self.out_mod = nn.Sequential(nn.SiLU(), nn.Linear(D, 2 * H))
        self.out_proj = nn.Linear(H, nxi * nd)
        _xavier_linears(self)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        for blk in self.blocks:
            _zero(blk.adaLN_modulation[-1])
        _zero(self.pool.attn.proj)
        _zero(self.out_mod[-1])
        _zero(self.out_proj)

    def forward(self, x, t, particles, cond_drop_mask=None, start=None):
        B = x.shape[0]
        c = self.t_embedder(1000.0 * t.view(-1))
        if start is not None:
            c = c + self.start_emb(start)
        tokens = self.particle_tokenizer(particles)
        if cond_drop_mask is not None:
            mask = cond_drop_mask.view(-1, 1, 1).to(tokens.dtype)
            tokens = tokens * (1.0 - mask) + self.null_particle_token * mask
        c = c + self.cond_proj(self.pool(tokens))
        z = self.in_proj(x.reshape(B, -1))
        for blk in self.blocks:
            z = blk(z, c)
        shift, scale = self.out_mod(c).chunk(2, dim=1)
        out = self.out_proj(self.out_norm(z) * (1 + scale) + shift)
        return out.view(B, self.nxi, self.nd), None


# --------------------------------------------------------------------------------------------
# BB8 Mamba-style bidirectional selective SSM
# --------------------------------------------------------------------------------------------
class SelectiveScan(nn.Module):
    """One direction of a Mamba (S6) mixer core: causal depthwise conv, input-dependent
    Delta, B, C, diagonal A = -exp(A_log), sequential scan h_t = exp(Delta_t A) h_{t-1}
    + Delta_t B_t x_t, y_t = C_t h_t + D x_t. Pure PyTorch (L = 25 steps)."""

    def __init__(self, d_inner, d_state=16, d_conv=4, dt_rank=None, dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        self.d_inner, self.d_state = d_inner, d_state
        self.dt_rank = dt_rank or math.ceil(d_inner / 16)
        self.conv = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner)
        a = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(d_inner))
        self._dt_range = (dt_min, dt_max)

    def reset_dt(self):
        """Mamba's dt initialization: softplus^-1 of log-uniform dt in [dt_min, dt_max]."""
        dt_min, dt_max = self._dt_range
        std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -std, std)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
                       + math.log(dt_min)).clamp(min=1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, u):                          # u: (B, L, d_inner)
        B, L, _ = u.shape
        u = F.silu(self.conv(u.transpose(1, 2))[..., :L].transpose(1, 2))
        dt, Bm, Cm = self.x_proj(u).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))                       # (B, L, d_inner)
        A = -torch.exp(self.A_log.float())                      # (d_inner, N)
        dA = torch.exp(dt.unsqueeze(-1) * A)                    # (B, L, d_inner, N)
        dBu = (dt * u).unsqueeze(-1) * Bm.unsqueeze(2)          # (B, L, d_inner, N)
        h = u.new_zeros(B, self.d_inner, self.d_state)
        ys = []
        for i in range(L):
            h = dA[:, i] * h + dBu[:, i]
            ys.append(torch.einsum('bdn,bn->bd', h, Cm[:, i]))
        return torch.stack(ys, dim=1) + u * self.D


class BiMambaMixer(nn.Module):
    """Shared in/out projections, separate forward and backward selective scans (Vim-style)."""

    def __init__(self, D, expand=2, d_state=16):
        super().__init__()
        d_inner = expand * D
        self.in_proj = nn.Linear(D, 2 * d_inner)
        self.fwd = SelectiveScan(d_inner, d_state)
        self.bwd = SelectiveScan(d_inner, d_state)
        self.out_proj = nn.Linear(d_inner, D)

    def forward(self, x):
        u, z = self.in_proj(x).chunk(2, dim=-1)
        y = self.fwd(u) + self.bwd(u.flip(1)).flip(1)
        return self.out_proj(y * F.silu(z))


class SSMBlock(nn.Module):
    """adaLN-Zero block: bidirectional SSM mixer, particle cross-attention, MLP."""

    def __init__(self, D, n_heads, mlp_ratio, d_state):
        super().__init__()
        self.norm1 = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.mixer = BiMambaMixer(D, d_state=d_state)
        self.norm_cross = nn.LayerNorm(D, eps=1e-6)
        self.cross_attn = CrossAttention(D, n_heads)
        self.norm2 = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        hidden = int(D * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(D, hidden), nn.GELU(approximate='tanh'),
                                 nn.Linear(hidden, D))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(D, 6 * D))

    def forward(self, x, c, cond):
        shift_m, scale_m, gate_m, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_m.unsqueeze(1) * self.mixer(modulate(self.norm1(x), shift_m, scale_m))
        x = x + self.cross_attn(self.norm_cross(x), cond)
        return x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))


class SSMNetwork(_ParticleFlowBase):
    def __init__(self, nxi=25, nd=2, D=384, depth=5, n_heads=6, mlp_ratio=4.0, d_state=16,
                 start_inpaint=False):
        super().__init__(nxi, nd, D, start_inpaint)
        self.blocks = nn.ModuleList([SSMBlock(D, n_heads, mlp_ratio, d_state)
                                     for _ in range(depth)])
        self._base_init()
        for blk in self.blocks:
            blk.mixer.fwd.reset_dt()
            blk.mixer.bwd.reset_dt()
            _zero(blk.adaLN_modulation[-1])
            _zero(blk.cross_attn.proj)

    def forward(self, x, t, particles, cond_drop_mask=None, start=None):
        h, c, tokens = self._embed(x, t, particles, cond_drop_mask, start)
        for blk in self.blocks:
            h = blk(h, c, tokens)
        return self.final_layer(h, c), None


BACKBONES = {'uvit': UViTNetwork, 'mmdit': MMDiTNetwork, 'perceiver': PerceiverNetwork,
             'resmlp': ResMLPNetwork, 'ssm': SSMNetwork}

_PREFIX = {'uvit': 'uvit_', 'mmdit': 'mmdit_', 'perceiver': 'perc_', 'resmlp': 'mlp_',
           'ssm': 'ssm_'}


def backbone_kwargs(spec: dict) -> dict:
    """Constructor arguments from a candidate spec: keys ``<prefix><arg>`` -> ``<arg>``."""
    p = _PREFIX[spec['backbone']]
    return {k[len(p):]: v for k, v in spec.items() if k.startswith(p)}
