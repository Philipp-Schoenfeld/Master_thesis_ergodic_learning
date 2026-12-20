# Origin: unet2-worktree thesis_architecture/flow_matching_cond_particles_unet2.py (uncommitted, base 38fa187a),
# copied verbatim on 2026-12-20 for W8 (additive; the shared start/registry files are not patched).
# The unused import of generate_particle_trajectories is kept to stay byte-identical below this header.
"""Two-resolution particle-conditioned CFM with plan-local attention caches."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from flow_matching_cond_particles_dit import (
    Attention, TimestepEmbedder, get_1d_sincos_pos_embed, modulate,
)
from flow_matching_cond_particles_start import (
    ParticleTokenizer, StartEmbedding, generate_particle_trajectories,
)


def unet2_kwargs(ckpt_or_args):
    """Resolve the five architecture options from checkpoint keys or runner arguments."""
    cfg = ckpt_or_args if isinstance(ckpt_or_args, dict) else vars(ckpt_or_args)
    if cfg.get("unet2_version", 1) != 1:
        raise ValueError("Unsupported unet2_version (expected 1)")
    if cfg.get("objective", "cfm") != "cfm":
        raise ValueError("unet2 supports only the cfm objective")
    kind = cfg.get("unet2_mid_type", "transformer")
    depth = cfg.get("unet2_depth")
    return dict(mid_type=kind, depth=_depth(kind, depth),
                mid_dim=cfg.get("unet2_mid_dim", 512),
                time_scale=cfg.get("unet2_time_scale", 1000.0),
                early_cross=cfg.get("unet2_early_cross", True))


def _depth(kind, depth):
    if kind not in ("transformer", "conv"):
        raise ValueError("mid_type must be transformer or conv")
    if depth is None:
        return 4 if kind == "conv" else 3
    if type(depth) is not int or depth <= 0 or (kind == "conv" and depth % 2):
        raise ValueError("depth must be positive and even for conv")
    return depth


def _norm(width):
    return nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)


class ShiftConv(nn.Module):
    """Zero-padded K3 convolution on a sequence-major stream."""
    def __init__(self, src, dst, stride=1):
        super().__init__()
        self.stride = stride
        self.linear = nn.Linear(3 * src, dst)

    def forward(self, x):
        n = x.size(1)
        p = F.pad(x, (0, 0, 1, 1))
        return self.linear(torch.cat([p[:, i:i+n:self.stride] for i in range(3)], -1))


def aligned_up(x, length):
    middle = (x[:, :-1] + x[:, 1:]) * 0.5
    pairs = torch.stack((x[:, :-1], middle), 2).flatten(1, 2)
    return torch.cat((pairs, x[:, -1:]), 1)[:, :length]


def _position(width, length):
    return torch.from_numpy(get_1d_sincos_pos_embed(width, length)).unsqueeze(0)


def add_position(x, table):
    if x.size(1) > table.size(1):
        table = _position(x.size(2), x.size(1)).to(x)
    return x + table[:, :x.size(1)].to(x.dtype)


class ResidualConv(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.mod = nn.Linear(384, 2 * width)
        self.norm1, self.norm2 = _norm(width), _norm(hidden)
        self.conv1, self.conv2 = ShiftConv(width, hidden), ShiftConv(hidden, width)

    def forward(self, x, a):
        z = modulate(self.norm1(x), *self.mod(a).chunk(2, -1))
        u = self.conv1(F.silu(z))
        return x + self.conv2(F.silu(self.norm2(u)))


@dataclass(frozen=True)
class UNet2Condition:
    kv: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    is_null: bool
    owner: tuple[object, int]
    null_out: tuple[torch.Tensor, ...] | None = None
    masked: bool = False


def cached_cross(x, norm, ca, kv, null_kv=None, constant=None):
    """Shared residual cross-attention for UNet2 and the Stage A DiT adapter."""
    queries = x if constant is None else x.chunk(2)[0]
    b, length = queries.shape[:2]
    q = ca.q(norm(queries)).view(b, length, ca.n_heads, -1).transpose(1, 2)

    def attend(query, pair):
        k, v = pair
        if k.size(0) != query.size(0):
            k = k.expand(query.size(0), -1, -1, -1)
            v = v.expand_as(k)
        return F.scaled_dot_product_attention(query, k, v)

    if null_kv is not None and constant is None:
        qc, qn = q.chunk(2)
        out = torch.cat((attend(qc, kv), attend(qn, null_kv)))
    else:
        out = attend(q, kv)
    result = queries + ca.proj(out.transpose(1, 2).reshape(b, length, -1))
    if constant is not None:
        result = torch.cat((result, x[b:] + constant))
    return result


class ParticleCross(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = _norm(width)
        self.n_heads = 6
        self.q = nn.Linear(width, 384)
        self.kv = nn.Linear(384, 768, bias=False)
        self.proj = nn.Linear(384, width)

    def project(self, tokens):
        b, n = tokens.shape[:2]
        return tuple(self.kv(tokens).view(b, n, 2, 6, 64).permute(2, 0, 3, 1, 4))

    def forward(self, x, kv, null_kv=None, constant=None):
        return cached_cross(x, self.norm, self, kv, null_kv, constant)


class Transformer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mod = nn.Linear(384, 6 * width)
        self.norm1, self.norm2 = _norm(width), _norm(width)
        self.attn = Attention(width, width // 64)
        self.cross = ParticleCross(width)
        self.mlp = nn.Sequential(nn.Linear(width, 3 * width), nn.GELU(approximate="tanh"),
                                 nn.Linear(3 * width, width))

    def forward(self, x, a, *cache):
        bs, ss, gs, bm, sm, gm = self.mod(a).chunk(6, -1)
        x = x + (1 + gs[:, None]) * self.attn(modulate(self.norm1(x), bs, ss))
        x = self.cross(x, *cache)
        return x + (1 + gm[:, None]) * self.mlp(modulate(self.norm2(x), bm, sm))


class ConvPair(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = ResidualConv(width, width)
        self.cross = ParticleCross(width)
        self.last = ResidualConv(width, width)

    def forward(self, x, a, *cache):
        return self.last(self.cross(self.first(x, a), *cache), a)


class ParticleUNet2FlowNetwork(nn.Module):
    def __init__(self, nxi=25, nd=2, D=384, *, mid_dim=512, depth=None,
                 mid_type="transformer", time_scale=1000.0, early_cross=True,
                 start_inpaint=False, objective="cfm"):
        super().__init__()
        if objective != "cfm":
            raise ValueError("unet2 supports only the cfm objective")
        if D != 384 or type(D) is not int:
            raise ValueError("unet2 version 1 requires D=384")
        if type(mid_dim) is not int or mid_dim <= 0 or mid_dim % 64:
            raise ValueError("mid_dim must be a positive multiple of 64")
        if any(type(n) is not int or n <= 0 for n in (nxi, nd)):
            raise ValueError("nxi and nd must be positive integers")
        if not math.isfinite(time_scale) or time_scale <= 0:
            raise ValueError("time_scale must be finite and positive")
        if type(early_cross) is not bool:
            raise ValueError("early_cross must be a bool")
        self.nxi, self.nd, self.D = nxi, nd, D
        self.mid_type, self.mid_dim, self.depth = mid_type, mid_dim, _depth(mid_type, depth)
        self.time_scale, self.early_cross = time_scale, early_cross
        self._identity, self._generation = object(), 0
        if start_inpaint:
            self.register_buffer("start_inpaint_flag", torch.ones(()))
        self._register_load_state_dict_pre_hook(self._adopt_inpaint_flag)
        self.register_load_state_dict_post_hook(self._after_load)
        self.register_buffer("fine_pos", _position(D, nxi), persistent=False)
        self.register_buffer("mid_pos", _position(mid_dim, nxi // 2 + 1), persistent=False)
        self.t_embedder = TimestepEmbedder(D)
        self.start_emb = StartEmbedding(D=D, nd=nd)
        self.particle_tokenizer = ParticleTokenizer(D=D)
        self.null_particle_token = nn.Parameter(torch.zeros(1, 1, D))
        self.stem = ShiftConv(nd, D)
        self.encoder = ResidualConv(D, 576)
        self.early = ParticleCross(D) if early_cross else None
        self.down = ShiftConv(D, mid_dim, stride=2)
        block, count = (ConvPair, self.depth // 2) if mid_type == "conv" else (Transformer, self.depth)
        self.mid = nn.ModuleList(block(mid_dim) for _ in range(count))
        self.fuse = nn.Linear(mid_dim + D, D)
        self.late = ParticleCross(D)
        self.decoder = ResidualConv(D, 576)
        self.final_norm = _norm(D)
        self.final_mod = nn.Linear(D, 2 * D)
        self.head = nn.Linear(D, nd)
        self._initialize()

    @property
    def crosses(self):
        return ((self.early,) if self.early is not None else ()) + tuple(
            block.cross for block in self.mid) + (self.late,)

    def _initialize(self):
        zeros = [self.final_mod, self.head]
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, ResidualConv):
                zeros.extend((module.mod, module.conv2.linear))
            elif isinstance(module, Transformer):
                zeros.extend((module.mod, module.attn.proj, module.mlp[-1]))
            elif isinstance(module, ParticleCross):
                zeros.append(module.proj)
        for layer in zeros:
            nn.init.zeros_(layer.weight)
        for layer in (self.t_embedder.mlp[0], self.t_embedder.mlp[2]):
            nn.init.normal_(layer.weight, std=0.02)

    @property
    def start_inpaint(self):
        return "start_inpaint_flag" in self._buffers

    def _adopt_inpaint_flag(self, state_dict, prefix, *args):
        if prefix + "start_inpaint_flag" in state_dict and not self.start_inpaint:
            self.register_buffer("start_inpaint_flag", torch.ones((), device=next(self.parameters()).device))

    def invalidate_cache(self):
        """Call after optimizer steps or other in-place parameter edits."""
        self._generation += 1

    def _after_load(self, module, incompatible_keys):
        self.invalidate_cache()

    def _apply(self, fn, recurse=True):
        self.invalidate_cache()
        return super()._apply(fn, recurse)

    def encode_condition(self, particles, cond_drop_mask=None, *,
                         precompute_null_output=False) -> UNet2Condition:
        """None denotes the compressed null. A mask always retains the full sequence."""
        is_null = particles is None
        tokens = self.null_particle_token
        if is_null:
            if cond_drop_mask is not None:
                raise ValueError("Cannot mask a compressed null")
        else:
            if precompute_null_output:
                raise ValueError("Only a compressed null has constant outputs")
            if particles.ndim != 3 or particles.size(-1) != 3 or not particles.numel():
                raise ValueError("Expected nonempty particles (B, N, 3)")
            if particles.device != tokens.device or particles.dtype != tokens.dtype:
                raise ValueError("Particle device or dtype differs from model")
            tokens = self.particle_tokenizer(particles)
            if cond_drop_mask is not None:
                if (cond_drop_mask.shape != (particles.size(0),) or cond_drop_mask.dtype != torch.bool
                        or cond_drop_mask.device != tokens.device):
                    raise ValueError("Expected a boolean mask (B,) on the particle device")
                tokens = torch.where(cond_drop_mask[:, None, None], self.null_particle_token.to(tokens), tokens)
        layers = self.crosses
        kv = tuple(layer.project(tokens) for layer in layers)
        outputs = None
        if precompute_null_output:
            outputs = tuple(layer.proj(v.reshape(1, 1, 384)) for layer, (_, v) in zip(layers, kv))
        return UNet2Condition(kv, is_null, (self._identity, self._generation),
                              outputs, cond_drop_mask is not None)

    def _validate(self, x, t, start, cache):
        if not isinstance(cache, UNet2Condition) or cache.owner != (self._identity, self._generation):
            raise ValueError("Foreign or stale unet2 condition")
        if x.ndim != 3 or x.size(-1) != self.nd or not x.numel():
            raise ValueError("Expected a nonempty trajectory (B, L, nd)")
        b = x.size(0)
        if t.shape != (b,) or (start is not None and start.shape != (b, self.nd)):
            raise ValueError("Time or start batch mismatch")
        ref = self.null_particle_token
        if any(z.device != ref.device or z.dtype != ref.dtype for z in (x, t, start) if z is not None):
            raise ValueError("Input device or dtype differs from model")
        dtype = (torch.get_autocast_dtype(x.device.type)
                 if torch.is_autocast_enabled(x.device.type) else ref.dtype)
        layers = self.crosses
        if len(cache.kv) != len(layers):
            raise ValueError("Wrong number of K/V layers")
        if cache.null_out is not None and (not cache.is_null or len(cache.null_out) != len(layers)):
            raise ValueError("Invalid constant-null outputs")
        if any(not isinstance(pair, tuple) or len(pair) != 2 or
               not all(torch.is_tensor(z) for z in pair) for pair in cache.kv):
            raise ValueError("Expected tensor pairs for cached K/V")
        shape = cache.kv[0][0].shape
        if (len(shape) != 4 or shape[0] not in (1, b) or shape[1] != 6 or shape[3] != 64
                or not shape[2] or (cache.is_null and (shape[2] != 1 or cache.masked))):
            raise ValueError("Invalid K/V batch, heads or length")
        for i, pair in enumerate(cache.kv):
            if any(z.shape != shape or z.device != x.device or z.dtype != dtype for z in pair):
                raise ValueError("Incompatible K/V shape, device or dtype")
            if cache.null_out is not None:
                u = cache.null_out[i]
                if not torch.is_tensor(u) or u.shape != (1, 1, layers[i].proj.out_features) or u.device != x.device or u.dtype != dtype:
                    raise ValueError("Incompatible null output")

    def _trunk(self, x, t, start, cond, null=None):
        def cache(i):
            return (cond.kv[i], None if null is None else null.kv[i],
                    None if null is None or null.null_out is None else null.null_out[i])

        length = x.size(1)
        # DiT's frequency features are always computed in float32.
        emb = self.t_embedder
        c = emb.mlp(emb.timestep_embedding(t * self.time_scale, emb.frequency_embedding_size).to(x.dtype))
        if start is not None:
            c = c + self.start_emb(start)
        a = F.silu(c)
        skip = self.encoder(add_position(self.stem(x), self.fine_pos), a)
        if self.early is not None:
            skip = self.early(skip, *cache(0))
        padded = skip if length % 2 else torch.cat((skip, skip[:, -1:]), 1)
        h = add_position(self.down(padded), self.mid_pos)
        for i, block in enumerate(self.mid, int(self.early_cross)):
            h = block(h, a, *cache(i))
        h = self.fuse(torch.cat((aligned_up(h, length), skip), -1))
        h = self.decoder(self.late(h, *cache(-1)), a)
        return self.head(modulate(self.final_norm(h), *self.final_mod(a).chunk(2, -1)))

    def forward_cached(self, x, t, start, condition):
        self._validate(x, t, start, condition)
        return self._trunk(x, t, start, condition), None

    def forward_cfg_cached(self, x, t, start, cond, null, *, mode="constant"):
        if mode not in ("separate", "split", "constant"):
            raise ValueError("Unknown CFG mode")
        if not (isinstance(cond, UNet2Condition) and isinstance(null, UNet2Condition)):
            raise ValueError("Expected unet2 conditions from encode_condition()")
        if not null.is_null or cond.is_null or (mode == "constant" and cond.masked):
            raise ValueError("Expected a conditional cache and a compressed null")
        if mode == "separate":
            return (self.forward_cached(x, t, start, cond)[0],
                    self.forward_cached(x, t, start, null)[0])
        self._validate(x, t, start, cond)
        self._validate(x, t, start, null)
        if mode == "constant" and null.null_out is None:
            raise ValueError("Use precompute_null_output=True for constant CFG")
        if mode == "split" and null.null_out is not None:
            from dataclasses import replace
            null = replace(null, null_out=None)
        st = None if start is None else torch.cat((start, start))
        return self._trunk(torch.cat((x, x)), torch.cat((t, t)), st, cond, null).chunk(2)

    def forward(self, x, t, particles, cond_drop_mask=None, start=None):
        return self.forward_cached(x, t, start, self.encode_condition(particles, cond_drop_mask))
