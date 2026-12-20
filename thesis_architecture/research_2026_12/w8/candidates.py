"""W8 candidate registry: name -> (backbone spec, condition encoder, formulation).

The base backbones (BB0-BB3) reuse the existing model classes: DiT from
``flow_matching_cond_particles_dit.py`` (unchanged on this branch), the old 1D U-Net from
``flow_matching_cond_particles_start.py`` and unet2 from ``w8/unet2_model.py`` (additive copy of the
worktree file). Model construction follows ``particle_model_factory.build_particle_model`` of the
unet2 worktree: the global generator is seeded with the run seed, the model is built on the CPU and
moved to the device, and a fresh model gets its random-Fourier-feature matrix redrawn from seed 1729
(``rff_seed`` of P1/P2), so a W8 run starts from exactly the weights a P1/P2 run with the same seed
starts from. Further candidates (BB4-BB8, CE1-CE5, GF1-GF5, TR1-TR3) are added in W8.2.
"""
from __future__ import annotations

import copy

import torch

from . import data as _data  # noqa: F401  (puts thesis_architecture on sys.path)

__all__ = ['CANDIDATES', 'RFF_SEED', 'candidate_spec', 'build_model', 'count_params']

RFF_SEED = 1729
D_MODEL = 384

# 'params_plan' = parameter count from 06_w8_plan.md section 1a (checked in the tests, +-3 %).
CANDIDATES = {
    'BB0': dict(backbone='dit', dit_depth=12, dit_heads=6, dit_mlp_ratio=4.0, formulation='cfm',
                encoder='particle_tokens', label='DiT-12 (dit630 recipe), current baseline',
                params_plan=40.0e6),
    'BB1': dict(backbone='unet', formulation='cfm', encoder='particle_tokens',
                label='old 1D U-Net (old500/unet630 configuration)', params_plan=87.5e6),
    'BB2': dict(backbone='unet2', unet2_mid_dim=512, unet2_depth=3, unet2_mid_type='transformer',
                unet2_time_scale=1000.0, unet2_early_cross=True, formulation='cfm',
                encoder='particle_tokens', label='unet2 (25->13->25, transformer bottleneck)',
                params_plan=19.8e6),
    'BB3': dict(backbone='dit', dit_depth=6, dit_heads=6, dit_mlp_ratio=4.0, formulation='cfm',
                encoder='particle_tokens', label='DiT-6', params_plan=20.4e6),
}


def candidate_spec(name: str) -> dict:
    if name not in CANDIDATES:
        raise KeyError(f'unknown W8 candidate {name!r}; known: {sorted(CANDIDATES)}')
    return copy.deepcopy(CANDIDATES[name])


def _construct(spec: dict, nxi: int, nd: int, start_inpaint: bool):
    common = dict(nxi=nxi, nd=nd, D=D_MODEL, start_inpaint=start_inpaint)
    kind = spec['backbone']
    if kind == 'dit':
        from flow_matching_cond_particles_dit import ParticleDiTFlowNetwork, dit_kwargs
        return ParticleDiTFlowNetwork(**common, **dit_kwargs(spec))
    if kind == 'unet':
        from flow_matching_cond_particles_start import ParticleCrossAttnFlowNetwork
        return ParticleCrossAttnFlowNetwork(**common)
    if kind == 'unet2':
        from .unet2_model import ParticleUNet2FlowNetwork, unet2_kwargs
        return ParticleUNet2FlowNetwork(**common, **unet2_kwargs(spec))
    raise ValueError(f'unknown backbone {kind!r}')


def build_model(name: str, device, *, seed: int, nxi: int = 25, nd: int = 2,
                start_inpaint: bool = True):
    """Fresh model of candidate ``name`` with the P1/P2 initialization for ``seed``."""
    spec = candidate_spec(name)
    torch.random.default_generator.manual_seed(seed)
    model = _construct(spec, nxi, nd, start_inpaint)
    w = model.particle_tokenizer.pos_enc.W
    with torch.no_grad():
        w.copy_(torch.randn(w.shape, generator=torch.Generator().manual_seed(RFF_SEED)).to(w))
    return model.to(device)


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
