"""Single-axis W8 variants on a user-specified screening backbone."""
import torch
from torch import nn

DENSE = ('spectral', 'hybrid', 'patch')


def pack(parts, grid):
    """Keep the original particle sample for the auxiliary loss alongside a dense condition."""
    grid = torch.as_tensor(grid, device=parts.device, dtype=parts.dtype).reshape(-1, 4096)
    grid = grid / grid.amax(-1, keepdim=True).clamp_min(1e-12)
    return torch.cat((parts.reshape(len(grid), -1, 3), grid.unsqueeze(-1).expand(-1, -1, 3)), 1)


def unpack(p):
    return p[:, :-4096], p[:, -4096:, 0].reshape(-1, 64, 64)


class Cosines(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.register_buffer('basis', torch.cos(torch.arange(k)[:, None] * torch.pi *
                                                torch.linspace(0, 1, 64)))

    def forward(self, image):
        pdf = image / image.sum((-1, -2), keepdim=True).clamp_min(1e-12)
        return (self.basis @ pdf.transpose(1, 2) @ self.basis.T).flatten(1)


class Spectral(nn.Module):
    def __init__(self, d):
        super().__init__()
        from flow_matching_cond_spectral_crossattn import SpectralTokenizer
        self.cos = Cosines(16)
        self.tokens = SpectralTokenizer(256, d)
        k = torch.arange(16)
        self.register_buffer('indices', torch.cartesian_prod(k, k))
        # The legacy additive encoding alone cannot distinguish (x,y) from (y,x).
        self.axis = nn.Linear(2, d, bias=False)

    def forward(self, p):
        c = self.cos(unpack(p)[1])
        k = self.indices.expand(len(c), -1, -1)
        lam = (1 + k.square().sum(-1).float()).pow(-1.5)
        return self.tokens(torch.stack((c, lam), -1), k) + self.axis(k.float() / 15)


class Patches(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.embed = nn.Conv2d(1, d, 8, stride=8)
        self.pos = nn.Parameter(torch.randn(1, 64, d) * 0.02)

    def forward(self, p):
        return self.embed(unpack(p)[1][:, None]).flatten(2).transpose(1, 2) + self.pos


class SetEncoder(nn.Module):
    def __init__(self, tokenizer, d):
        super().__init__()
        from .backbones_extra import _PreNormBlock, AttentionPool
        self.tokenizer = tokenizer
        self.queries = nn.Parameter(torch.randn(2, 16, d) * 0.02)
        self.blocks = nn.ModuleList(_PreNormBlock(d, 6, 2, True) for _ in range(4))
        self.pool = AttentionPool(d, 6, 1)
        self.mix = nn.Linear(2*d, d)
        for block in [*self.blocks, self.pool]:
            nn.init.zeros_(block.attn.proj.weight)
            nn.init.zeros_(block.attn.proj.bias)

    def forward(self, p):
        z = self.tokenizer(p)
        for i, q in enumerate(self.queries):
            h = self.blocks[2*i](q.expand(len(p), -1, -1), z)
            z = self.blocks[2*i+1](z, h)
        return self.mix(torch.cat((z, self.pool(z)[:, None].expand_as(z)), -1))


class Conditional(nn.Module):
    """Inject global features into the common time + start conditioning vector."""
    def __init__(self, base, d, hybrid):
        super().__init__()
        self.base = base
        self.hybrid = hybrid
        self.start_inpaint = base.start_inpaint
        self.features = nn.Sequential(Cosines(4), nn.Linear(16, d)) if hybrid else nn.Sequential(
            nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))

    def invalidate_cache(self):
        if hasattr(self.base, 'invalidate_cache'):
            self.base.invalidate_cache()

    def forward(self, x, t, particles, cond_drop_mask=None, start=None, step=None):
        if start is None:
            raise ValueError('W8 conditional variants require a start')
        if self.hybrid:
            particles, image = unpack(particles)
            delta = self.features(image)
            if cond_drop_mask is not None:
                delta = delta.masked_fill(cond_drop_mask[:, None], 0)
        else:
            delta = self.features(step.reshape(-1, 1))
        # Single-threaded harness. Remove the hook even if input validation fails.
        with self.base.start_emb.register_forward_hook(lambda m, args, out: out + delta):
            return self.base(x, t, particles, cond_drop_mask=cond_drop_mask, start=start)


def adapt(model, spec, d, nxi, nd):
    encoder = spec['encoder']
    form = spec['formulation']
    if form == 'shortcut' and encoder != 'particle_tokens':
        raise ValueError('Shortcut requires the default particle encoder')
    if form != 'cfm' and encoder in DENSE:
        raise ValueError('Dense encoders require the CFM loss')
    if form != 'cfm' and spec.get('training') == 'conditional':
        raise ValueError('TR2 requires the CFM loss')
    if encoder == 'isab':
        model.particle_tokenizer = SetEncoder(model.particle_tokenizer, d)
    elif encoder == 'spectral':
        model.particle_tokenizer = Spectral(d)
    elif encoder == 'patch':
        model.particle_tokenizer = Patches(d)
    elif encoder == 'multiscale':
        with torch.no_grad():
            for scale, block in zip((1, 4, 16), model.particle_tokenizer.pos_enc.W.chunk(3, -1)):
                block.mul_(scale)
    elif encoder == 'hybrid' or form == 'shortcut':
        model = Conditional(model, d, encoder == 'hybrid')
    if form == 'wta':
        model.heads = nn.Linear(nxi*nd, 16*nxi*nd)
        nn.init.zeros_(model.heads.bias)
    model.formulation = form
    model.w8_encoder = encoder
    return model
