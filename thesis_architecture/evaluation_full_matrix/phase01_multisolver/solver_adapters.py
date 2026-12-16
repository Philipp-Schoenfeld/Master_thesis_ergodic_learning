"""Unified multi-solver adapters and arc-length-consistent ergodic metrics.

Wraps the three core optimization classes behind one interface with exact
canonical hyperparameter parity to the main thesis benchmarks:
  1. ``tsvec`` — ``TsvecSvgd`` (K=10, default ``beta=1.0`` matching ``BatchedTsvecSvgdTorch``/``lintsvec``)
  2. ``adam``  — ``AdamSvgd``  (K=10, default ``beta=100.0`` matching ``linadam``)
  3. ``sun``   — ``BatchedSunTorch`` (PointMassLQR FM-Stein; optimizes its native
                 LQR objective — does NOT accept ``arclen_weights``)

Also provides paired ``ergodic_param_batch`` / ``ergodic_arclen_batch``,
out-of-domain excursion fraction, strict physical-radius obstacle violation,
and exact topological wall-segment intersection checks.
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_EVAL_DIR = _THIS_DIR.parent
_ARCH_DIR = _EVAL_DIR.parent
_REPO_ROOT = _ARCH_DIR.parent
for _p in (
    str(_EVAL_DIR),
    str(_ARCH_DIR / "exploration"),
    str(_ARCH_DIR),
    str(_ARCH_DIR / "ergodic_dataset_generator"),
    str(_REPO_ROOT / "bsplinax-main"),
    str(_REPO_ROOT / "SE3_SVGD"),
    str(_REPO_ROOT / "src"),
    str(_REPO_ROOT),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

#: Canonical per-solver temperatures matching the thesis benchmarks.
CANONICAL_BETA: dict[str, float] = {
    "tsvec": 1.0,
    "adam": 100.0,
    "sun": 1.0,
}


def _sync_cuda(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def bspline_basis(nxi: int = 25, pts: int = 128, deg: int = 5) -> np.ndarray:
    from obstacles import bspline_basis_matrix

    return np.asarray(bspline_basis_matrix(nxi, pts, deg), dtype=np.float32)


def fit_control_points(curves: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Least-squares fit of dense curves (N, T, 2) onto B-spline control points (N, nxi, 2)."""
    X = np.asarray(curves, dtype=np.float64)
    B64 = np.asarray(B, dtype=np.float64)
    N, T, D = X.shape
    rhs = X.transpose(1, 0, 2).reshape(T, N * D)
    P = np.linalg.lstsq(B64, rhs, rcond=None)[0]
    return P.reshape(B64.shape[1], N, D).transpose(1, 0, 2).astype(np.float32)


def render_control_points(cps: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Render control points (..., nxi, 2) -> (..., T, 2)."""
    return np.einsum("ti,...id->...td", np.asarray(B, dtype=np.float32), np.asarray(cps, dtype=np.float32))


def compute_phi_k(phi: np.ndarray, K: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Fourier target coefficients ``phi_k`` (K*K,) and ``(k_idx, Lambda)`` verbatim from ``ergodic_energy_torch``."""
    from ergodic_energy_torch import make_k_grid, target_coeffs_from_grid

    k_idx_np, Lambda_np = make_k_grid(K)
    phi_t = torch.as_tensor(np.asarray(phi, dtype=np.float64))
    k_idx_t = torch.as_tensor(k_idx_np, dtype=torch.float64)
    phi_k = target_coeffs_from_grid(phi_t, k_idx_t)
    return (
        phi_k.detach().cpu().numpy().astype(np.float64),
        k_idx_np.astype(np.float64),
        Lambda_np.astype(np.float64),
    )


def _fourier_basis_eval(curves: np.ndarray, k_idx: np.ndarray) -> np.ndarray:
    """Evaluate unnormalized cosine basis F_k(x) = cos(pi*k1*x)*cos(pi*k2*y) matching ``ergodic_energy_torch``.

    Does NOT silently clip out-of-domain coordinates; callers should pair with
    ``out_of_domain_frac_batch`` to report excursions transparently.
    """
    X = np.asarray(curves, dtype=np.float64)
    kx = k_idx[:, 0]  # (M,)
    ky = k_idx[:, 1]
    cx = np.cos(math.pi * X[..., 0:1] * kx)  # (..., T, M)
    cy = np.cos(math.pi * X[..., 1:2] * ky)
    return cx * cy


def out_of_domain_frac_batch(curves: np.ndarray) -> np.ndarray:
    """Fraction of trajectory points outside [0, 1]^2 for each curve (N, T, 2)."""
    X = np.asarray(curves, dtype=np.float64)
    outside = (X[..., 0] < 0.0) | (X[..., 0] > 1.0) | (X[..., 1] < 0.0) | (X[..., 1] > 1.0)
    return outside.mean(axis=-1)


def ergodic_param_batch(
    curves: np.ndarray,
    phi_k: np.ndarray,
    k_idx: np.ndarray,
    Lambda: np.ndarray,
    scale: float = 300.0,
) -> np.ndarray:
    """Uniform parameter-time ergodic energy (scaled by W_ERGODIC/2 = 300 to match TSVEC solver scale)."""
    F = _fourier_basis_eval(curves, k_idx)  # (..., T, M)
    c_k = F.mean(axis=-2)
    return scale * np.sum(Lambda * (c_k - phi_k) ** 2, axis=-1)


def ergodic_arclen_batch(
    curves: np.ndarray,
    phi_k: np.ndarray,
    k_idx: np.ndarray,
    Lambda: np.ndarray,
    scale: float = 300.0,
) -> np.ndarray:
    """Arc-length-weighted ergodic energy using segment-length midpoint quadrature (TSVEC scale)."""
    X = np.asarray(curves, dtype=np.float64)
    mids = 0.5 * (X[..., 1:, :] + X[..., :-1, :])  # (..., T-1, 2)
    ds = np.linalg.norm(X[..., 1:, :] - X[..., :-1, :], axis=-1)  # (..., T-1)
    total_len = np.sum(ds, axis=-1, keepdims=True)
    uniform = np.full_like(ds, 1.0 / max(ds.shape[-1], 1))
    w = np.where(total_len > 1e-9, ds / np.maximum(total_len, 1e-9), uniform)
    F = _fourier_basis_eval(mids, k_idx)  # (..., T-1, M)
    c_k = np.sum(F * w[..., None], axis=-2)
    return scale * np.sum(Lambda * (c_k - phi_k) ** 2, axis=-1)


def resample_constant_speed(curves: np.ndarray, n_points: int = 128) -> np.ndarray:
    """Resample curves (N, T, 2) to uniform arc-length spacing."""
    X = np.asarray(curves, dtype=np.float64)
    N = X.shape[0]
    out = np.empty((N, n_points, 2), dtype=np.float32)
    for i in range(N):
        pts = X[i]
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if s[-1] < 1e-9:
            out[i] = np.repeat(pts[:1], n_points, axis=0)
            continue
        target_s = np.linspace(0.0, s[-1], n_points)
        out[i, :, 0] = np.interp(target_s, s, pts[:, 0])
        out[i, :, 1] = np.interp(target_s, s, pts[:, 1])
    return out


def path_length_batch(curves: np.ndarray) -> np.ndarray:
    X = np.asarray(curves, dtype=np.float64)
    return np.sum(np.linalg.norm(X[..., 1:, :] - X[..., :-1, :], axis=-1), axis=-1)


def smoothness_batch(curves: np.ndarray) -> np.ndarray:
    """Sum of squared 2nd finite differences matching solver smoothness term."""
    X = np.asarray(curves, dtype=np.float64)
    acc = X[..., 2:, :] - 2.0 * X[..., 1:-1, :] + X[..., :-2, :]
    return np.sum(acc ** 2, axis=(-2, -1))


def hellinger_kde_batch(curves: np.ndarray, phi: np.ndarray, sigma: float = 0.045) -> np.ndarray:
    """Gaussian-KDE Hellinger distance between constant-speed curves and density grid ``phi``."""
    X = resample_constant_speed(curves, n_points=128).astype(np.float64)
    R = phi.shape[-1]
    p_true = np.clip(np.asarray(phi, dtype=np.float64), 0.0, None)
    p_true = p_true / max(p_true.sum(), 1e-12)
    sqrt_p = np.sqrt(p_true)

    grid_1d = (np.arange(R, dtype=np.float64) + 0.5) / R
    gy, gx = np.meshgrid(grid_1d, grid_1d, indexing="ij")  # (R, R)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)

    out = np.empty(X.shape[0], dtype=np.float64)
    for i in range(X.shape[0]):
        dx = gx[None, :, :] - X[i, :, 0][:, None, None]
        dy = gy[None, :, :] - X[i, :, 1][:, None, None]
        q = np.exp(-(dx * dx + dy * dy) * inv_2s2).mean(axis=0)
        q = q / max(q.sum(), 1e-12)
        bc = np.clip(np.sum(sqrt_p * np.sqrt(q)), 0.0, 1.0)
        out[i] = math.sqrt(max(0.0, 1.0 - bc))
    return out


def obstacle_violation_batch(
    curves: np.ndarray,
    obstacle: Any,
    *,
    n_dense: int = 512,
    use_physical_radius: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(max_penetration, violated_length_fraction)`` for each curve (N, T, 2).

    By default checks against the **physical** obstacle ``radius`` (not inflated
    ``effective_radius``) on densely arc-length-resampled segments (``n_dense`` points)
    so crossing at seams or grazing margins is measured honestly.
    """
    if obstacle is None:
        N = curves.shape[0]
        return np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64)
    circles = list(getattr(obstacle, "obstacles", [obstacle]))
    X = resample_constant_speed(np.asarray(curves, dtype=np.float64), n_points=n_dense).astype(np.float64)
    N, T, _ = X.shape
    max_pen = np.zeros((N, T), dtype=np.float64)
    for c in circles:
        ctr = np.asarray(c.center, dtype=np.float64).reshape(1, 1, 2)
        rad = float(c.radius) if use_physical_radius else float(getattr(c, "effective_radius", c.radius))
        d = np.linalg.norm(X - ctr, axis=-1)
        pen = np.maximum(rad - d, 0.0)
        max_pen = np.maximum(max_pen, pen)
    return max_pen.max(axis=-1), (max_pen > 1e-4).mean(axis=-1)


def _segments_intersect(a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> bool:
    """Exact 2D closed segment intersection check between segment (a1, a2) and (b1, b2)."""
    def _orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def _on_seg(p, q, r):
        return (
            min(p[0], r[0]) - 1e-12 <= q[0] <= max(p[0], r[0]) + 1e-12
            and min(p[1], r[1]) - 1e-12 <= q[1] <= max(p[1], r[1]) + 1e-12
        )

    o1 = _orient(a1, a2, b1)
    o2 = _orient(a1, a2, b2)
    o3 = _orient(b1, b2, a1)
    o4 = _orient(b1, b2, a2)
    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    if abs(o1) <= 1e-12 and _on_seg(a1, b1, a2):
        return True
    if abs(o2) <= 1e-12 and _on_seg(a1, b2, a2):
        return True
    if abs(o3) <= 1e-12 and _on_seg(b1, a1, b2):
        return True
    if abs(o4) <= 1e-12 and _on_seg(b1, a2, b2):
        return True
    return False


def wall_crossing_batch(
    curves: np.ndarray,
    wall_segments: list[tuple[tuple[float, float], tuple[float, float]]],
) -> np.ndarray:
    """Return boolean array (N,) indicating whether each curve topologically crosses any wall polyline segment."""
    X = np.asarray(curves, dtype=np.float64)
    N, T, _ = X.shape
    crossed = np.zeros(N, dtype=bool)
    if not wall_segments:
        return crossed
    segs = [(np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)) for p, q in wall_segments]
    for i in range(N):
        pts = X[i]
        hit = False
        for t in range(T - 1):
            a1, a2 = pts[t], pts[t + 1]
            for b1, b2 in segs:
                if _segments_intersect(a1, a2, b1, b2):
                    hit = True
                    break
            if hit:
                break
        crossed[i] = hit
    return crossed


@dataclass
class SolverTrace:
    solver: str
    beta: float
    arclen_weights: bool
    iters: np.ndarray          # (M,) recorded iteration indices
    times_ms: np.ndarray       # (M,) linearly interpolated cumulative solver wall-clock ms
    curves: np.ndarray         # (M, N, T, 2) rendered dense trajectories at each recorded iter
    final_curves: np.ndarray   # (N, T, 2)
    total_ms: float


def run_unified_solver(
    solver_name: str,
    init_curves: np.ndarray,
    *,
    phi: np.ndarray,
    phi_k: np.ndarray,
    start: np.ndarray,
    B: np.ndarray,
    n_iters: int,
    checkpoints: list[int] | None = None,
    device: str = "cpu",
    beta: float | None = None,
    obstacles: Any = None,
    w_obstacle: float = 0.0,
    arclen_weights: bool = False,
) -> SolverTrace:
    """Run ``adam``, ``tsvec``, or ``sun`` with unified trace & synchronized wall-clock recording.

    When ``beta`` is None, uses ``CANONICAL_BETA[solver_name]`` (``1.0`` for ``tsvec``,
    ``100.0`` for ``adam``) to match the main benchmark configurations exactly.
    Note: ``sun`` optimizes its native PointMassLQR FM-Stein objective and ignores
    ``arclen_weights`` (stored as ``False`` on the returned ``SolverTrace``).
    """
    init_curves = np.asarray(init_curves, dtype=np.float32)
    N, T, _ = init_curves.shape
    eff_beta = CANONICAL_BETA[solver_name] if beta is None else float(beta)
    if checkpoints is None:
        raw = sorted({0, 1, 2, 5, 10, 20, 40, 60, 100, 150, 200, 300, n_iters})
        checkpoints = [c for c in raw if c <= n_iters]
    else:
        checkpoints = sorted({0, n_iters} | {int(c) for c in checkpoints if 0 <= int(c) <= n_iters})

    if solver_name in ("tsvec", "adam"):
        P0 = fit_control_points(init_curves, B)
        if solver_name == "tsvec":
            from common.tsvec_svgd import TsvecSvgd

            solver = TsvecSvgd(
                B=B, K=10, device=device, beta=eff_beta,
                obstacles=obstacles, w_obstacle=w_obstacle,
                arclen_weights=arclen_weights,
            )
        else:
            from common.adam_svgd import AdamSvgd

            solver = AdamSvgd(
                B=B, K=10, device=device, beta=eff_beta,
                obstacles=obstacles, w_obstacle=w_obstacle,
                arclen_weights=arclen_weights,
            )

        _sync_cuda(device)
        t0 = time.perf_counter()
        out = solver.run(P0, phi_k, n_iters=n_iters, record=True, start=start)
        _sync_cuda(device)
        total_ms = (time.perf_counter() - t0) * 1000.0

        log_cps = out["log"].detach().cpu().numpy()  # (n_iters+1, N, nxi, 2)
        sel_cps = log_cps[checkpoints]
        sel_curves = render_control_points(sel_cps, B)
        per_iter_ms = total_ms / max(n_iters, 1)
        times_ms = np.array([c * per_iter_ms for c in checkpoints], dtype=np.float64)
        return SolverTrace(
            solver=solver_name,
            beta=eff_beta,
            arclen_weights=bool(arclen_weights),
            iters=np.asarray(checkpoints, dtype=np.int32),
            times_ms=times_ms,
            curves=sel_curves,
            final_curves=sel_curves[-1],
            total_ms=total_ms,
        )

    if solver_name == "sun":
        from svgd_batched import BatchedSunTorch

        sun = BatchedSunTorch(B, device=device)
        phis = np.broadcast_to(np.asarray(phi, dtype=np.float32)[None, :, :], (N, phi.shape[0], phi.shape[1])).copy()
        starts = np.broadcast_to(np.asarray(start, dtype=np.float32)[None, :], (N, 2)).copy()
        seeds = np.arange(N, dtype=np.int64)

        _sync_cuda(device)
        t0 = time.perf_counter()
        out = sun.run(init_curves, phis, starts, seeds, n_iters=n_iters, record=True)
        _sync_cuda(device)
        total_ms = (time.perf_counter() - t0) * 1000.0

        log_cps = out["cps"].detach().cpu().numpy()  # (N, n_iters+1, nxi, 2)
        log_cps = np.transpose(log_cps, (1, 0, 2, 3))
        sel_cps = log_cps[checkpoints]
        sel_curves = render_control_points(sel_cps, B)
        per_iter_ms = total_ms / max(n_iters, 1)
        times_ms = np.array([c * per_iter_ms for c in checkpoints], dtype=np.float64)
        return SolverTrace(
            solver="sun",
            beta=eff_beta,
            arclen_weights=False,
            iters=np.asarray(checkpoints, dtype=np.int32),
            times_ms=times_ms,
            curves=sel_curves,
            final_curves=sel_curves[-1],
            total_ms=total_ms,
        )

    raise ValueError(f"Unknown solver {solver_name!r}; expected 'adam', 'sun', or 'tsvec'")
