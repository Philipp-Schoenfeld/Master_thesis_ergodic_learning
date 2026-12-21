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
    # BB4-BB8 (w8/backbones_extra.py): the plan gave estimates (~20 M, BB7 ~10 M); 'params_plan'
    # holds the count measured in W8.2 for the chosen sizes (decisions.md, W8.2 entry).
    'BB4': dict(backbone='uvit', uvit_n_in=3, uvit_n_mid=0, uvit_n_heads=6, formulation='cfm',
                encoder='particle_tokens', label='U-ViT (3+3 DiT cross blocks, long skips)',
                params_plan=21.33e6),
    'BB5': dict(backbone='mmdit', mmdit_depth=4, mmdit_n_heads=6, formulation='cfm',
                encoder='particle_tokens', label='MM-DiT (joint attention, 4 blocks)',
                params_plan=20.29e6),
    'BB6': dict(backbone='perceiver', perc_n_latents=32, perc_n_latent_self=2, perc_depth=4,
                perc_n_heads=6, formulation='cfm', encoder='particle_tokens',
                label='Perceiver-IO style (32 latents, 1 read + 2 self, 4 DiT cross blocks)',
                params_plan=19.27e6),
    'BB7': dict(backbone='resmlp', mlp_H=768, mlp_depth=3, mlp_mlp_ratio=2.0, mlp_k_seeds=4,
                formulation='cfm', encoder='particle_tokens',
                label='residual MLP on flattened control points (PMA-pooled condition)',
                params_plan=12.38e6),
    'BB8': dict(backbone='ssm', ssm_depth=5, ssm_d_state=16, ssm_n_heads=6, formulation='cfm',
                encoder='particle_tokens',
                label='Mamba-style bidirectional selective SSM (pure PyTorch) + cross-attention',
                params_plan=19.83e6),
}


# CE0/GF0 are R itself. GF1 uses a noise-to-data cosine rotation, GF2 conditions on dt.
# GF3-GF5 predict endpoints in one pass without CFG or time weighting. GF4 uses the
# teacher-selected head for the auxiliary loss. GF5 uses only the starting point and density.
VARIANTS = {
    'CE1': 'isab', 'CE2': 'spectral', 'CE3': 'hybrid', 'CE4': 'patch', 'CE5': 'multiscale',
    'GF1': 'diffusion', 'GF2': 'shortcut', 'GF3': 'regression', 'GF4': 'wta', 'GF5': 'selfsup',
    'TR1': 'reject', 'TR2': 'conditional', 'TR3a': 'fp32', 'TR3b': 'arclength',
}


def resolve(name, reference=None):
    if name in CANDIDATES:
        if reference is not None:
            raise ValueError('Backbone runs do not take a reference')
        return candidate_spec(name)
    if reference not in CANDIDATES:
        raise ValueError('Specify the frozen backbone with --reference BBx')
    spec = candidate_spec(reference)
    axis = {'CE': 'encoder', 'GF': 'formulation', 'TR': 'training'}[name[:2]]
    spec.update(reference=reference, label=name, **{axis: VARIANTS[name]})
    spec.pop('params_plan')
    return spec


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
    from .backbones_extra import BACKBONES, backbone_kwargs
    if kind in BACKBONES:
        return BACKBONES[kind](**common, **backbone_kwargs(spec))
    raise ValueError(f'unknown backbone {kind!r}')


def build_model(name: str, device, *, seed: int, nxi: int = 25, nd: int = 2,
                start_inpaint: bool = True, reference=None):
    """Fresh model of candidate ``name`` with the P1/P2 initialization for ``seed``."""
    spec = resolve(name, reference)
    torch.random.default_generator.manual_seed(seed)
    model = _construct(spec, nxi, nd, start_inpaint)
    w = model.particle_tokenizer.pos_enc.W
    with torch.no_grad():
        w.copy_(torch.randn(w.shape, generator=torch.Generator().manual_seed(RFF_SEED)).to(w))
    from .variants import adapt
    return adapt(model, spec, D_MODEL, nxi, nd).to(device)


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
