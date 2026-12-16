r"""
flow_matching_particles_selfsupervised.py
=========================================
Single-pass trajectory generator for self-supervised training against the
solver energy (`ergodic_energy_torch.py`).

Unlike the flow-matching networks, this one is not a velocity field: there is no
flow time t, no Euler loop and no CFG. One forward pass maps
(noise, conditioning) directly to a trajectory, so it amortises the solver's 600
iterations into a single evaluation.

Reused unchanged from `flow_matching_cond_particles_crossattn.py`:
    MPDLayer, ParticleTokenizer, UNetBackboneParticles, FlowHead
Dropped: SinusoidalTimeEmbedding (no flow time), null_particle_token and the
conditioning-dropout mask (CFG only makes sense with a CFM objective).

The comparison baseline (`flow_matching_cond_particles_crossattn.py`,
`flow_matching_runner_particles.py`) is imported from, never modified.
"""

import torch
import torch.nn as nn

from flow_matching_cond_particles_crossattn import (
    MPDLayer, ParticleTokenizer, UNetBackboneParticles, FlowHead,
)


class SelfSupervisedParticleGenerator(nn.Module):
    """(noise, particles) -> trajectory control points, in one pass.

    Args:
        nxi: number of B-spline control points emitted.
        nd:  coordinate dimension (2).
        D:   model width.
    """

    def __init__(self, nxi: int = 25, nd: int = 2, D: int = 384,
                 n_heads: int = 8, kernel_size: int = 3, start_cond: bool = False):
        """`start_cond` (opt-in, 2026-12-10; default False = the previous architecture, same
        state dict): the start point enters through the FiLM path of the U-Net (the
        `StartEmbedding` of the start-conditioned CFM net, `flow_matching_cond_particles_start`),
        and control point 0 of the output is hard-set to it -- the same pin the TSVEC refiner
        applies, so the generator plans *from* the start instead of leaving a gap to it."""
        super().__init__()
        self.nxi, self.nd, self.D = nxi, nd, D
        self.start_cond = bool(start_cond)
        if self.start_cond:
            from flow_matching_cond_particles_start import StartEmbedding
            self.start_emb = StartEmbedding(D=D, nd=nd)

        self.mpd_layer = MPDLayer(nd=nd, D=D, kernel_size=kernel_size)
        self.pos_emb = nn.Parameter(torch.randn(1, D, nxi) * 0.02)
        self.particle_tokenizer = ParticleTokenizer(D=D)
        self.backbone = UNetBackboneParticles(D=D, n_heads=n_heads,
                                              kernel_size=kernel_size)
        self.head = FlowHead(D=D, nd=nd)

    def forward(self, z: torch.Tensor, particles: torch.Tensor,
                start: torch.Tensor = None) -> torch.Tensor:
        """z: (B, nxi, nd) noise, particles: (B, N, 3) -> (B, nxi, nd).
        `start` (B, nd): required with `start_cond`, ignored without it.

        The noise enters as the *sequence input*, exactly where x0 entered the
        flow-matching net. A global z routed through the FiLM path instead would
        be inert at initialisation, because `ConvResBlock.film_proj` is
        zero-initialised — there would be no gradient separating the K
        candidates, which is precisely where the diversity term has to bite.

        `time_cond=None` is safe: ConvResBlock guards with `if cond is not None`,
        so no dead FiLM path is left behind.
        """
        tokens = self.mpd_layer(z) + self.pos_emb
        particle_tokens = self.particle_tokenizer(particles)
        if not self.start_cond:
            out = self.backbone(tokens, None, particle_tokens)
            # Constant offset, not a sigmoid: squashing would flatten the gradient
            # exactly at the domain edge, which is where the boundary term works.
            return 0.5 + self.head(out)
        if start is None:
            raise ValueError('this generator is start-conditioned: pass `start` (B, nd)')
        out = self.backbone(tokens, self.start_emb(start), particle_tokens)
        xi = 0.5 + self.head(out)
        return torch.cat([start[:, None, :].to(xi.dtype), xi[:, 1:]], dim=1)

    @torch.no_grad()
    def generate(self, particles: torch.Tensor, num_samples: int = 1,
                 device: str = 'cpu', generator: torch.Generator = None,
                 start: torch.Tensor = None):
        """Convenience sampler for visualisation. particles: (N, 3) or (B, N, 3).
        `start` ((nd,) or (B, nd)) is used by a start-conditioned generator only; without one it
        plans from the centre (0.5, 0.5)."""
        self.eval()
        if particles.dim() == 2:
            particles = particles.unsqueeze(0)
        if particles.shape[0] == 1 and num_samples > 1:
            particles = particles.expand(num_samples, -1, -1).contiguous()
        particles = particles.to(device)
        z = torch.randn(particles.shape[0], self.nxi, self.nd,
                        device=device, generator=generator)
        if not self.start_cond:
            return self(z, particles)
        if start is None:
            start = torch.full((self.nd,), 0.5)
        start = torch.as_tensor(start, dtype=torch.float32, device=device)
        if start.dim() == 1:
            start = start.unsqueeze(0)
        start = start.expand(particles.shape[0], -1).contiguous()
        return self(z, particles, start)


def compute_selfsupervised_loss(model, particles, phi_k, energy, n_candidates=1,
                                diversity_weight=0.0, generator=None,
                                diversity_mode='cp_median', kernel_k_max=0.5, start=None,
                                unroll=None, unroll_steps=0, unroll_weight=0.0):
    """Energy of K candidates per target, minus their diversity.

    Args:
        particles: (B, N, 3) conditioning for B targets.
        phi_k:     (B, M) target coefficients for the same B targets.
        energy:    an `ErgodicEnergy` module.
        n_candidates: K trajectories generated per target from different noise.

    Opt-in (2026-12-10; the defaults reproduce the previous loss exactly):
        diversity_mode: 'cp_median' (previous) or 'curve_kernel' -- the candidates' similarity
            in TSVEC's own fixed-bandwidth kernel on the rendered curves, as a hinge above
            `kernel_k_max` (`ergodic_energy_torch.curve_kernel_diversity`), added with
            `diversity_weight`.
        start: (B, nd) start points for a start-conditioned generator (shared by the K
            candidates of a target, like the agent position in a planning round).
        unroll, unroll_steps, unroll_weight: a `solver_unroll.SolverUnroll`; adds
            unroll_weight * mean spectral error over `unroll_steps` differentiable refiner steps
            (kernel-free TSVEC, start pinned when `start` is given). Its K must match phi_k.

    Returns:
        (loss, parts) where parts holds the unweighted pieces for logging.
    """
    from ergodic_energy_torch import diversity_reward_batched, curve_kernel_diversity

    B, K = particles.shape[0], n_candidates
    nxi, nd = model.nxi, model.nd

    z = torch.randn(B * K, nxi, nd, device=particles.device, generator=generator)
    cond = particles.repeat_interleave(K, dim=0) if K > 1 else particles
    if start is not None:
        st = start.repeat_interleave(K, dim=0) if K > 1 else start
        xi = model(z, cond, st)                              # (B*K, nxi, nd)
    else:
        xi = model(z, cond)                                  # (B*K, nxi, nd)

    # float32 on purpose: under autocast(bfloat16) the ergodic term is a
    # difference of coefficients of order 0.1-1 whose gap can be ~1e-3, and
    # bfloat16's ~3 decimal digits would erase it before it is ever squared.
    with torch.autocast(device_type=particles.device.type, enabled=False):
        phi = phi_k.repeat_interleave(K, dim=0) if K > 1 else phi_k
        E = energy(xi.float(), phi.float())                  # (B*K,)
        loss = E.mean()
        parts = {'energy': E.mean().detach()}

        if K > 1 and diversity_weight > 0.0 and diversity_mode == 'cp_median':
            div = diversity_reward_batched(xi.float().view(B, K, nxi, nd))
            loss = loss - diversity_weight * div
            parts['diversity'] = div.detach()
        elif K > 1 and diversity_weight > 0.0 and diversity_mode == 'curve_kernel':
            curves = energy.render(xi.float())
            pen, k_mean = curve_kernel_diversity(curves.view(B, K, *curves.shape[1:]), kernel_k_max)
            loss = loss + diversity_weight * pen.mean()
            parts['kernel_pen'] = pen.mean().detach()
            parts['kernel_sim'] = k_mean.mean().detach()
        elif diversity_mode not in ('cp_median', 'curve_kernel'):
            raise ValueError(f'unknown diversity_mode {diversity_mode!r}')

        if unroll is not None and unroll_steps > 0 and unroll_weight > 0.0:
            if phi.shape[-1] != unroll.k_idx.shape[0]:
                raise ValueError(f'unroll K^2={unroll.k_idx.shape[0]} != phi M={phi.shape[-1]}')
            u = unroll.unroll_loss(xi.float(), phi.float(), unroll_steps, pin_first=start is not None)
            loss = loss + unroll_weight * u.mean()
            parts['unroll'] = u.mean().detach()

    return loss, parts
