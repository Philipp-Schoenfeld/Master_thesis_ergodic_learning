r"""
common.py -- shared constants and helpers of the solver initialisation study
=============================================================================
The study (Philipp, 2026-12-01) asks one question of the classical ergodic solvers, WITHOUT any
learned network: how much does the result depend on the initial trajectory, and are bad results
caused by bad initialisations? See README.md for the experiment catalogue (W1..W8).

Conventions (identical to the teacher study / smoothness comparison, so numbers are comparable):
  * domain [0, 1]^2, density grids (R, R) indexed [iy, ix], max-normalised
  * trajectories are time-uniform samples (T, 2); total time = 1
  * B-spline solvers optimise NXI = 25 clamped control points of degree 5, rendered at T = 128
  * the shared energy V = 0.5 |r|^2 of `exploration/common/tsvec_svgd.TsvecSvgd` (beta = 1):
        V = 0.5 w_s |D X|^2 + 0.5 w_e sum_k Lambda_k (c_k - phi_k)^2 + boundary
    with the project weights w_e = 600, w_s = 15, w_b = 30 (`ergodic_energy_torch`), K = 10.
    The ergodic part with these weights IS the reported `erg_k10` metric.

Reuses (does not copy) `teacher_study.pipeline` (B-spline basis / projection / rendering,
derivative statistics) and `exploration/common/tsvec_svgd` (finite-difference operators).
"""
import os
import sys

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
_arch = os.path.dirname(_here)
_root = os.path.dirname(_arch)
for _p in (_arch, os.path.join(_arch, 'exploration'), os.path.join(_arch, 'evaluation_full_matrix'),
           os.path.join(_arch, 'ergodic_dataset_generator'), os.path.join(_root, 'SE3_SVGD'),
           os.path.join(_root, 'src'), os.path.join(_root, 'bsplinax-main')):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from ergodic_energy_torch import (W_BOUNDARY, W_ERGODIC, W_SMOOTH,  # noqa: E402
                                  coeffs_from_points, make_k_grid, target_coeffs_from_grid)
from teacher_study import pipeline as tp                              # noqa: E402

ARCH_DIR = _arch
STUDY_DIR = _here
RESULTS_DIR = os.path.join(_here, 'results')

N_POINTS = tp.N_POINTS          # 128 render points
NXI = tp.NXI                    # 25 control points
DEGREE = tp.DEGREE              # 5
TRUTH_RES = tp.TRUTH_RES        # 96
K_MODES = 10
BOUNDARY_MARGIN = 0.03
SUN_X0 = (0.1, 0.2)             # start point of Sun et al.'s official tutorial

#: log-spaced iteration checkpoints of every convergence trace (W3)
CHECKPOINTS = (0, 1, 2, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 500, 650, 800, 1000)

basis = tp.basis
project_bspline = tp.project_bspline
render = tp.render
resample_time = tp.resample_time
derivative_stats = tp.derivative_stats


def checkpoints_for(n_iters):
    """CHECKPOINTS clipped to n_iters, always ending exactly at n_iters."""
    ck = [c for c in CHECKPOINTS if c < n_iters] + [int(n_iters)]
    return tuple(sorted(set(ck)))


def default_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


def k_grid_torch(K=K_MODES, device='cpu', dtype=torch.float32):
    k_idx, Lambda = make_k_grid(K)
    return (torch.as_tensor(k_idx, dtype=dtype, device=device),
            torch.as_tensor(Lambda, dtype=dtype, device=device))


def phi_k_of(density, K=K_MODES, device='cpu', dtype=torch.float32):
    k_idx, _ = k_grid_torch(K, device, dtype)
    return target_coeffs_from_grid(torch.as_tensor(density, dtype=dtype, device=device), k_idx)


_DIFF_CACHE = {}


def diff_matrix(T, order, device, dtype):
    from common.tsvec_svgd import _diff_matrix
    key = (T, order, str(device), dtype)
    if key not in _DIFF_CACHE:
        _DIFF_CACHE[key] = _diff_matrix(T, order, device=device, dtype=dtype)
    return _DIFF_CACHE[key]


def tsvec_energy(X, phi_k, k_idx, Lambda, w_smooth=W_SMOOTH, smooth_order=2, w_ergodic=W_ERGODIC,
                 w_boundary=W_BOUNDARY, margin=BOUNDARY_MARGIN):
    """Batched V = 0.5 |r|^2 of `TsvecSvgd` with beta = 1 (same residuals, same weights).
    X: (N, T, 2) torch -> (V (N,), ergodic part (N,)); the ergodic part is `erg_k10` for K = 10."""
    A = diff_matrix(X.shape[1], smooth_order, X.device, X.dtype)
    d = torch.einsum('ts,nsd->ntd', A, X)
    e_s = 0.5 * w_smooth * (d ** 2).sum(dim=(1, 2))
    c = coeffs_from_points(X, k_idx)
    e_e = 0.5 * w_ergodic * (Lambda * (c - phi_k) ** 2).sum(-1)
    lo = torch.clamp(margin - X, min=0.0)
    hi = torch.clamp(X - (1.0 - margin), min=0.0)
    e_b = 0.5 * w_boundary * ((lo ** 2).sum(dim=(1, 2)) + (hi ** 2).sum(dim=(1, 2)))
    return e_s + e_e + e_b, e_e


def smooth_boundary_energy(X, w_smooth=W_SMOOTH, smooth_order=2, w_boundary=W_BOUNDARY,
                           margin=BOUNDARY_MARGIN):
    """The non-ergodic part of `tsvec_energy` (for solvers with a different coverage metric)."""
    A = diff_matrix(X.shape[1], smooth_order, X.device, X.dtype)
    d = torch.einsum('ts,nsd->ntd', A, X)
    lo = torch.clamp(margin - X, min=0.0)
    hi = torch.clamp(X - (1.0 - margin), min=0.0)
    return (0.5 * w_smooth * (d ** 2).sum(dim=(1, 2))
            + 0.5 * w_boundary * ((lo ** 2).sum(dim=(1, 2)) + (hi ** 2).sum(dim=(1, 2))))


def erg_k10_np(X, density):
    """Reported ergodic error (K = 10, w = 600) of (N, T, 2) numpy curves -> (N,)."""
    k_idx, Lambda = make_k_grid(K_MODES)
    d = np.asarray(density, dtype=np.float64)
    R = d.shape[0]
    xs = np.linspace(0.0, 1.0, R)
    gx, gy = np.meshgrid(xs, xs)
    Fg = np.cos(np.pi * gx.reshape(-1, 1) * k_idx[None, :, 0]) * np.cos(np.pi * gy.reshape(-1, 1) * k_idx[None, :, 1])
    w = d.reshape(-1) / max(d.sum(), 1e-12)
    phi = w @ Fg
    X = np.asarray(X, dtype=np.float64)
    F = np.cos(np.pi * X[..., None, 0] * k_idx[None, None, :, 0]) * np.cos(np.pi * X[..., None, 1] * k_idx[None, None, :, 1])
    c = F.mean(axis=-2)
    return 0.5 * W_ERGODIC * (Lambda * (c - phi) ** 2).sum(-1)


def arclength_resample(poly, n):
    """Polyline (m, 2) -> n points equally spaced in arclength (constant speed = time-uniform)."""
    poly = np.asarray(poly, dtype=np.float64)
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-12:
        return np.repeat(poly[:1], n, axis=0)
    u = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(u, s, poly[:, 0]), np.interp(u, s, poly[:, 1])], axis=1)


def path_length(X):
    X = np.asarray(X)
    return np.linalg.norm(np.diff(X, axis=-2), axis=-1).sum(-1)
