r"""
solver_unroll.py
================
Differentiable TSVEC Gauss-Newton steps, for solver-aware training losses.

Motivation (Kontext/2026-12-10_selfsup_unet_analyse_und_adam_svgd_plan.md, Sec. 5, and
`results/svgd_variants/summary.md`): from the same network initialisation, TSVEC's own
preconditioned step WITHOUT the swarm kernel reaches the level of the TSVEC benchmark
(beta 1) after a median of 14 iterations, the kernel-coupled TSVEC after 335. The kernel-free
step also contracts small perturbations of the start (distance after 500 iterations / initial
distance = 0.94, against 87 for TSVEC beta 1), so gradients through a few of its iterations
are well behaved. A black-box estimate of the same gradient is not: even the deterministic
initial energy reaches only a cosine of 0.055 between two independent 64-sample estimates in
the 400-dimensional output space. A pathwise gradient through the solver step avoids that.

One step
--------
`TsvecSvgd.step` (exploration/common/tsvec_svgd.py) for a single particle, i.e. with the
self-kernel k = 1 and no kernel gradient:

    H     = H_s + J_e^T J_e + B_K^T diag(w_b * active) B_K          (Gauss-Newton, CP space)
    score = -(H_s p + J_e^T r_e + B_K^T (w_b * (hi - lo)))
    alpha = (H + (damping * mean(diag H) + 1e-8) I)^{-1} score
    p'    = clip(p + tau * alpha)

with the project's TSVEC energy (ergodic 600, smoothness 15, boundary 30, K = 10, 128 curve
points, B-spline degree 5). The temperature beta of `TsvecSvgd` scales H and the score alike
and the damping is relative, so the step does not depend on it. `TsvecSvgd(kernel='none')`
runs exactly this step for every particle of a swarm (see `test_solver_unroll.py`).

Differences to the solver's forward pass, all of them for the backward pass only:
* the parameter clip (0.02, 0.98) is a straight-through estimator (forward: clip;
  backward: identity), so points at the clip still receive a gradient;
* `pin_first=True` keeps control point 0 where it is, which is what the solver's hard start
  pin does to a network output whose control point 0 already is the start.
Everything runs in float32 with autocast disabled: the coefficient differences c_k - phi_k are
of order 1e-3, which bfloat16 would erase.

The error reported per state is the spectral error sum_k Lambda_k (c_k - phi_k)^2 at K = 10,
i.e. the benchmark metric without its constant factor 0.5 * 600, so it is on the scale of the
Fourier ErgLoss (`ergodic_metric.ErgodicLoss`).
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as _checkpoint

_here = os.path.dirname(os.path.abspath(__file__))
for _p in (_here, os.path.join(_here, 'exploration')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.tsvec_svgd import BOUNDARY_MARGIN, LM_DAMPING, PARAM_CLIP, TAU, _accel_matrix  # noqa: E402
from ergodic_energy_torch import W_BOUNDARY, W_ERGODIC, W_SMOOTH, make_k_grid  # noqa: E402
from obstacles import bspline_basis_matrix  # noqa: E402

#: default number of unrolled steps and Fourier grid of the solver
UNROLL_K = 10


class SolverUnroll(nn.Module):
    """Batched, differentiable kernel-free TSVEC step on B-spline control points.

    Args:
        nxi, pts, deg: B-spline geometry (control points, curve points, degree); the defaults
            are the benchmark's (`svgd_iters_reward.benchmark_basis`).
        K: frequency grid K x K of the solver's ergodic term.
        checkpoint: recompute each step in the backward pass instead of storing its
            intermediates (the (B, K^2, T) cosine tables dominate the memory).
        dtype: of the buffers and the computation; every constant is built in float64 and
            cast once (float64 is for the tests against the solver).
    """

    def __init__(self, nxi=25, pts=128, deg=5, K=UNROLL_K, w_ergodic=W_ERGODIC, w_smooth=W_SMOOTH,
                 w_boundary=W_BOUNDARY, margin=BOUNDARY_MARGIN, damping=LM_DAMPING, tau=TAU,
                 clip=PARAM_CLIP, checkpoint=True, dtype=torch.float32):
        super().__init__()
        f64 = torch.float64
        B = torch.from_numpy(np.asarray(bspline_basis_matrix(nxi, pts, deg), dtype=np.float64))
        self.T, self.nxi = B.shape
        self.D = 2 * self.nxi
        k_idx, Lambda = make_k_grid(K)
        k_idx, Lambda = torch.as_tensor(k_idx, dtype=f64), torch.as_tensor(Lambda, dtype=f64)
        AB = _accel_matrix(self.T, dtype=f64) @ B
        M_s = (float(w_smooth) ** 0.5) * torch.kron(AB, torch.eye(2, dtype=f64))
        self.register_buffer('B', B.to(dtype).contiguous())                         # (T, nxi)
        self.register_buffer('k_idx', k_idx.to(dtype))
        self.register_buffer('Lambda', Lambda.to(dtype))
        self.register_buffer('sqrt_we', torch.sqrt(float(w_ergodic) * Lambda).to(dtype))
        self.register_buffer('H_s', (M_s.T @ M_s).to(dtype).contiguous())          # (D, D)
        self.register_buffer('eye_D', torch.eye(self.D, dtype=dtype))
        self.K = K
        self.w_boundary, self.margin = float(w_boundary), float(margin)
        self.damping, self.tau = float(damping), float(tau)
        self.clip = tuple(float(c) for c in clip)
        self.use_checkpoint = bool(checkpoint)

    def extra_repr(self):
        return (f"nxi={self.nxi}, T={self.T}, K={self.K}, damping={self.damping}, tau={self.tau}, "
                f"clip={self.clip}, checkpoint={self.use_checkpoint}")

    # -- metric ---------------------------------------------------------------------------
    def render(self, P):
        """(B, nxi, 2) -> (B, T, 2)."""
        return torch.einsum('ti,bid->btd', self.B, P)

    def coeffs(self, X):
        """(B, T, 2) curve points -> (B, K^2), same op order as `TsvecSvgd`."""
        argx = math.pi * self.k_idx[:, 0].unsqueeze(-1) * X[..., 0].unsqueeze(-2)
        argy = math.pi * self.k_idx[:, 1].unsqueeze(-1) * X[..., 1].unsqueeze(-2)
        return (torch.cos(argx) * torch.cos(argy)).mean(dim=-1)

    def spectral_error(self, P, phi):
        """(B, nxi, 2), (B, K^2) -> (B,) sum_k Lambda_k (c_k - phi_k)^2."""
        return (self.Lambda * (self.coeffs(self.render(P)) - phi) ** 2).sum(-1)

    def target_from_particles(self, particles, weighted=True):
        """phi from a (B, N, 3) particle cloud (x, y, mu), as `ergodic_metric` does it."""
        from ergodic_metric import target_coeffs_from_particles
        return target_coeffs_from_particles(particles.float(), self.k_idx, weighted)

    # -- one step -------------------------------------------------------------------------
    def _step(self, P, phi, pin_first):
        Bsz, nxi, _ = P.shape
        D, T, Bm = self.D, self.T, self.B
        X = torch.einsum('ti,bid->btd', Bm, P)                                     # (B, T, 2)
        p = P.reshape(Bsz, D)

        k0 = self.k_idx[:, 0].view(1, -1, 1)
        k1 = self.k_idx[:, 1].view(1, -1, 1)
        argx = math.pi * k0 * X[..., 0].unsqueeze(1)                               # (B, M, T)
        argy = math.pi * k1 * X[..., 1].unsqueeze(1)
        cx, sx = torch.cos(argx), torch.sin(argx)
        cy, sy = torch.cos(argy), torch.sin(argy)
        c = (cx * cy).mean(dim=-1)                                                 # (B, M)
        r_e = self.sqrt_we * (c - phi)                                             # (B, M)
        dcx = (-math.pi / T) * k0 * sx * cy
        dcy = (-math.pi / T) * k1 * cx * sy
        J_e = torch.stack([dcx @ Bm, dcy @ Bm], dim=-1)                            # (B, M, nxi, 2)
        J_e = (self.sqrt_we.view(1, -1, 1, 1) * J_e).reshape(Bsz, -1, D)          # (B, M, D)

        m, wb = self.margin, self.w_boundary
        lo = torch.clamp(m - X, min=0.0)
        hi = torch.clamp(X - (1.0 - m), min=0.0)
        active = (((m - X) > 0) | ((X - (1.0 - m)) > 0)).to(X.dtype)
        g_b = torch.einsum('ti,btd->bid', Bm, wb * (hi - lo)).reshape(Bsz, D)
        G_b = torch.einsum('btd,ti,tj->bdij', wb * active, Bm, Bm)                 # (B, 2, nxi, nxi)
        H_b = torch.zeros(Bsz, nxi, 2, nxi, 2, device=X.device, dtype=X.dtype)
        H_b[:, :, 0, :, 0] = G_b[:, 0]
        H_b[:, :, 1, :, 1] = G_b[:, 1]

        H = self.H_s + J_e.transpose(-1, -2) @ J_e + H_b.reshape(Bsz, D, D)       # (B, D, D)
        score = -(p @ self.H_s + torch.einsum('bmd,bm->bd', J_e, r_e) + g_b)       # (B, D)
        diag_mean = H.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
        lhs = H + (self.damping * diag_mean + 1e-8) * self.eye_D
        alpha = torch.linalg.solve(lhs, score.unsqueeze(-1)).squeeze(-1)
        p_new = p + self.tau * alpha
        p_new = p_new + (p_new.clamp(*self.clip) - p_new).detach()                 # straight-through clip
        P_new = p_new.reshape(Bsz, nxi, 2)
        if pin_first:
            P_new = torch.cat([P[:, :1], P_new[:, 1:]], dim=1)
        return P_new

    def step(self, P, phi, pin_first=False):
        """One step. P: (B, nxi, 2), phi: (B, K^2) -> (B, nxi, 2), in the module's dtype (float32
        unless `.double()` was called, as the tests do) without autocast."""
        with torch.autocast(device_type=P.device.type, enabled=False):
            P, phi = P.to(self.B.dtype), phi.to(self.B.dtype)
            if self.use_checkpoint and torch.is_grad_enabled() and P.requires_grad:
                return _checkpoint(self._step, P, phi, pin_first, use_reentrant=False)
            return self._step(P, phi, pin_first)

    def forward(self, P, phi, n_steps, pin_first=False):
        """Spectral error of the states 0 .. n_steps of the unrolled solver: (B, n_steps + 1).
        Column 0 is the input itself; every column is differentiable w.r.t. P."""
        with torch.autocast(device_type=P.device.type, enabled=False):
            P, phi = P.to(self.B.dtype), phi.to(self.B.dtype)
            errs = [self.spectral_error(P, phi)]
            for _ in range(int(n_steps)):
                P = self.step(P, phi, pin_first)
                errs.append(self.spectral_error(P, phi))
            return torch.stack(errs, dim=1)

    def unroll_loss(self, P, phi, n_steps, pin_first=False):
        """(B,) mean spectral error over the unrolled states 1 .. n_steps (an area under the
        solver's error curve, the reward that stayed stable in the variant study: ICC of the
        error after 20 / 50 iterations 0.86-0.94, against 0.29-0.69 for the hitting time)."""
        if n_steps < 1:
            raise ValueError('n_steps must be >= 1')
        return self.forward(P, phi, n_steps, pin_first)[:, 1:].mean(dim=1)
