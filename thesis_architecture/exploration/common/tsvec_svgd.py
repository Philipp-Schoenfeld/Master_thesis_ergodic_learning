r"""
tsvec_svgd.py -- preconditioned SVGD on trajectory points, no dynamics model
==============================================================================
Direct reimplementation of the core algorithm of Li, Jin, Teng, Gong,
Chalvatzaki, "Stein Variational Ergodic Surface Coverage with SE(3)
Constraints" (TSVEC), arXiv:2603.09458 -- the SAME paper CLAUDE.md already
cites as this thesis's theoretical downstream-solver reference -- reduced
from their SE(3) via-point formulation to flat 2D positions (Philipp's
request, 2026-10-09: "bspline_svgd"/"waypoint_svgd", "basiere das auf dieser
svgd solver variante").

What carries over from the paper, read directly from arXiv:2603.09458v3
(the HTML/abstract rendering garbles several equations -- this module was
written against the downloaded PDF, not a lossy summary):

* Energy (their Eq. 20a/20d, `_residual` below): smoothness V_s (3-point
  acceleration penalty) + ergodic metric V_e (Fourier-coefficient matching),
  both already in sum-of-squares form V = 0.5*||r||^2 in the paper. Their
  V_a (surface-normal alignment) and V_f (SDF attachment) are SE(3)/3D-surface
  specific and have no counterpart on a flat 2D density target -- dropped.
  The paper itself has NO boundary term ("left for future work" per their own
  text); `w_boundary` below is this project's addition, needed because our
  domain is a fixed bounded square rather than a mesh surface. Weights: NOT
  the paper's 5.0/3.0 -- see "Energy scale" below.
* Kernel (their Eq. 22): per-timestep RBF kernels, fixed bandwidth l = 0.05
  (their value; they found an adaptive/median heuristic "less effective than
  expected" and removed it) -- NOT a single kernel over the flattened
  trajectory (that would be the older `svgd_batched.BatchedSvgdTorch`
  kernel). Averaged over t rather than summed -- see "Update-rule fixes".
* Update (their Eq. 3/18/19 restricted to a flat manifold -- SE(3)'s right
  perturbation P (+) tau*phi(P), parallel transport Ad, and the tangent-space
  gradient projection (Eq. 9/10/17) all reduce to the identity when there is
  no orientation component, i.e. plain P += tau*phi(P), phi the standard SVGD
  field): phi*(X_j) = (1/N) sum_i [k(X_i,X_j)*score(X_i) + grad_1 k(X_i,X_j)],
  score = -grad V = -J_r^T r.
* Preconditioner (their Eq. 21, "we adopt the block-diagonal preconditioning
  method proposed in [Detommaso et al. 2018]"): instead of applying phi*
  directly, solve
      (sum_i H_i * k(X_i,X')^2 + grad_1 k(X_i,X')^(x2)) alpha = phi*(X')
  for the update direction alpha, where H_i = J_r(X_i)^T J_r(X_i) is
  particle i's own Gauss-Newton Hessian and grad_1 k(X_i,X')^(x2) is the
  outer product of the (here: untransported) kernel gradient.
* 100 particles, N_t = 200 steps, step size tau = 0.1, 1000 iterations in
  their benchmark. This module's particle count and N_t are caller-supplied
  (`run_smoothness_comparison_v2.py` uses 30 particles -- Philipp's explicit
  choice: one JOINT, mutually-interacting SVGD swarm of 30, not 30 independent
  runs, so the "30-trajectory distribution" IS the particle swarm); step size
  and iteration count are also caller-supplied (2000 iterations requested).

Energy scale and update-rule fixes (2026-10-10)
-----------------------------------------------
The first version (paper weights 3.0/5.0, summed kernel, absolute damping
1e-3, no 1/N on the system) did not optimise coverage: on the round-2 run
(job 164986) the linear-init variants stayed at ergodic error ~20-26 after
2000 iterations, and the trajectories visibly were not ergodic (Philipp).
Traced on shape A (30 linear chords, raw waypoints):

  * Energy scale -- the dominant cause. p ~ exp(-V), and with w_e = 3.0 our
    Fourier ergodic energy is V ~ 0.1, so the target density is nearly flat
    and the kernel repulsion outweighs the score: SVGD diffuses the particles
    instead of concentrating them (ergodic error 23 -> 35 with only the
    update-rule fixes below). The paper's absolute weights belong to its own
    point-cloud/LBO energy and do not transfer. Using the project's own 2D
    TSVEC weights (`tsvec_2d.py`: ergodic 600, smoothness 15, boundary 30,
    i.e. the paper's ergodic weight x200) gives 23 -> 0.24 (raw, w_s=15) /
    0.44 (B-spline, w_s=15) within ~100 iterations, vs. ~3.6 for the sun
    solver after 2000 and ~3.1 for CFM alone.
  * Missing 1/N on Eq. 21's system. Detommaso et al.'s SVN, which the paper
    says it adopts, averages the preconditioner over N; phi* already has the
    1/N, so without it every step was N x too small.
  * Summed kernel. Eq. 21 weights Hessians by k^2 but the score by k, so with
    k_jj = T the step shrinks by another 1/T. Averaging over t keeps k in
    [0, 1] (`_kernel_and_grad`).
  * Absolute damping. For raw waypoints H = J^T J has rank <= #modes + active
    smoothness/boundary residuals < 2T; in the rest of the space only the
    damping regularised the system, so the repulsion term took huge,
    jagged steps there (path length 1 -> 40 with no coverage gain). Damping
    is now relative to the system's mean diagonal (`LM_DAMPING`).

With these, the smoothness "freeze" that the first version hit at w_s = 5.0
does not occur at the project's w_s = 15 either: it was a symptom of the
energy-scale imbalance, not of the smoothness term itself.

Temperature (2026-10-11): why the error rose again late in the run
------------------------------------------------------------------
Even with the fixes above, the round-3 run (v3, 25 shapes x 2000 iterations) showed that
16-32 % of the shapes ended at > 1.5x their best error (up to 3.6x; e.g. organic_30
0.28 -> 1.01, cjk_10 1.2 -> 3.6): the error fell, then crept back up. Cause: SVGD samples
p ~ exp(-V). At a good solution the energy is only V ~ 0.4 .. 1 (it IS the reported
ergodic error), so exp(-V) is almost flat there and the kernel repulsion wins over the
score: the swarm slowly diffuses back to the level where V ~ O(1). Scaling all energy
weights by a common factor beta (p ~ exp(-beta V), a "cold" posterior) removes this:
on 5 shapes x {B-spline, waypoints + smoothness}, beta = 1 gives non-monotone traces
with final errors 0.2 .. 3.6, beta = 10 is monotone, beta = 100 reaches 0.05 .. 0.2, and
beta = 1000 is identical to 100 (saturated). `beta` is a constructor argument
(default 1.0 = the previous behaviour); the smoothness-comparison runner uses 100.
The Levenberg-Marquardt damping is relative to the system's mean diagonal, so it is
invariant to beta.

Deliberately NOT shared code with `sun_refine.py`: that module simulates a
dynamics model (PointMassLQR / JerkPenalizedLQR via a PID-tracked control
sequence) and applies the Stein gradient through an LQR solve; this module
has no dynamics at all -- particles ARE the trajectory points (or B-spline
control points of them), moved directly by the preconditioned SVGD update.

Both parameterizations share one residual/kernel/preconditioner
implementation; only how particle parameters P map to dense points X differs
(`render`): X = B @ P for B-spline control points, X = P for raw waypoints.

Jacobian: ANALYTIC, not autodiff
---------------------------------
An earlier version of this module computed J_r = d(residual)/d(P) via
`torch.func.vmap(jacrev(...))`. Correct (checked against finite differences),
but catastrophically slow: ~8.7 s/iteration at the real scale (N=30, T=128)
on CPU, i.e. ~4.9 h for one (shape, variant) cell at 2000 iterations -- not
tractable for 25 shapes. Every residual term here is in fact either LINEAR in
X (smoothness) or has a closed-form elementwise derivative (ergodic: a cosine
basis, derivative is the sine basis; boundary: a clamp, derivative is an
indicator) and X itself is linear in P (X = B@P or X = P). So the full
Jacobian is assembled analytically: d(r)/d(X) in closed form per term, then
chain-ruled through the constant d(X)/d(P) (`BK` below, `kron(B, I_2)` or the
identity) with a single batched matmul -- no autodiff graph at all. Checked
against the same finite-difference test the autodiff version used
(`test_tsvec_svgd.py::test_residual_jacobian`), bit-for-bit equivalent result,
and ~2 orders of magnitude faster (see that file's timing test).
"""
import os
import sys

import numpy as np
import torch

_arch = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _arch not in sys.path:
    sys.path.insert(0, _arch)

from ergodic_energy_torch import W_BOUNDARY, W_ERGODIC, W_SMOOTH  # noqa: E402

#: fixed kernel bandwidth, the paper's own value (not swept/adaptive, see
#: module docstring -- "except for the torus (0.1)", not applicable here).
KERNEL_LENGTH = 0.05
#: the paper's own weights for V_s / V_e (their Sec. V-A), kept for
#: reference only -- NOT the defaults. Their absolute scale is calibrated to
#: their point-cloud/LBO energy; on our Fourier ergodic metric they leave
#: V ~ 0.1, so p ~ exp(-V) is nearly flat and the kernel repulsion swamps the
#: score (see "Energy scale" in the module docstring). The defaults are the
#: project's own 2D TSVEC weights instead (`SE3_SVGD/tsvec_2d.py` ==
#: `ergodic_energy_torch.W_*`: ergodic 600, smoothness 15, boundary 30).
W_SMOOTH_PAPER = 5.0
W_ERGODIC_PAPER = 3.0
BOUNDARY_MARGIN = 0.03
#: Levenberg-Marquardt damping, RELATIVE to the mean diagonal of each
#: particle's (N-averaged) Eq. 21 system. Not in the paper. Needed because
#: H = J^T J is rank-deficient for raw waypoints (rank <= #Fourier modes +
#: #active smoothness/boundary residuals < 2T), and an absolute damping
#: constant lets the kernel-repulsion term blow up in that null space.
LM_DAMPING = 0.1
#: step size on the preconditioned direction -- the paper's own TSVEC value;
#: with the N-averaged system alpha is a proper Newton step, so this is a
#: 10%-damped Newton step.
TAU = 0.1
#: particle-parameter clip after each update, same convention as
#: `svgd_batched.py`'s CP_CLIP.
PARAM_CLIP = (0.02, 0.98)


def make_k_grid_torch(K, device='cpu', dtype=torch.float32):
    from ergodic_energy_torch import make_k_grid
    k_idx, Lambda = make_k_grid(K)
    return (torch.as_tensor(k_idx, dtype=dtype, device=device),
           torch.as_tensor(Lambda, dtype=dtype, device=device))


def _accel_matrix(T, device='cpu', dtype=torch.float32):
    """(T-2, T): accel = A @ X, the 3-point finite-difference stencil
    [1, -2, 1] along the time axis."""
    A = torch.zeros(T - 2, T, device=device, dtype=dtype)
    idx = torch.arange(T - 2)
    A[idx, idx] = 1.0
    A[idx, idx + 1] = -2.0
    A[idx, idx + 2] = 1.0
    return A


def _diff_matrix(T, order=2, device='cpu', dtype=torch.float32):
    """(T-order, T) finite-difference operator of the given order along the time axis.

    order 2 is `_accel_matrix` exactly (the default smoothness force). Orders 1 (velocity)
    and 3 (jerk) are scaled by (T-1)^(order-2), so every order measures h^2 x^(order) with
    h = 1/(T-1) and one weight means a comparable force strength across orders and T."""
    if order == 2:
        return _accel_matrix(T, device=device, dtype=dtype)
    if order not in (1, 3):
        raise ValueError(f"smooth_order must be 1, 2 or 3, got {order!r}")
    stencil = torch.tensor([-1.0, 1.0] if order == 1 else [-1.0, 3.0, -3.0, 1.0],
                           device=device, dtype=dtype)
    D = torch.zeros(T - order, T, device=device, dtype=dtype)
    idx = torch.arange(T - order)
    for j, s in enumerate(stencil):
        D[idx, idx + j] = s
    return D * float(T - 1) ** (order - 2)


def _residual(X, k_idx, Lambda, phi_k, w_smooth, w_ergodic, w_boundary,
             margin=BOUNDARY_MARGIN, A=None, arclen_weights=False):
    """Single particle, dense points: X: (T,2) -> r: (R,). Forward-only
    (used by tests/energy reporting); `TsvecSvgd.step` computes (r, J)
    together via the analytic path, not by calling this + autodiff."""
    from ergodic_energy_torch import coeffs_from_points
    T = X.shape[0]
    if A is None:
        A = _accel_matrix(T, device=X.device, dtype=X.dtype)
    accel = A @ X
    r_s = (w_smooth ** 0.5) * accel.reshape(-1)
    if arclen_weights:
        eps = 1e-6
        mids = 0.5 * (X[:-1, :] + X[1:, :])
        seg = X[1:, :] - X[:-1, :]
        ds = torch.sqrt((seg ** 2).sum(dim=-1) + eps * eps)
        w = ds / ds.sum().clamp(min=eps)
        argx = np.pi * torch.einsum('s,t->st', k_idx[:, 0], mids[:, 0])
        argy = np.pi * torch.einsum('s,t->st', k_idx[:, 1], mids[:, 1])
        c = ((torch.cos(argx) * torch.cos(argy)) * w.unsqueeze(0)).sum(dim=-1)
    else:
        c = coeffs_from_points(X.unsqueeze(0), k_idx).squeeze(0)
    r_e = torch.sqrt(w_ergodic * Lambda) * (c - phi_k)
    lo = torch.clamp(margin - X, min=0.0)
    hi = torch.clamp(X - (1.0 - margin), min=0.0)
    r_b = (w_boundary ** 0.5) * torch.cat([lo.reshape(-1), hi.reshape(-1)])
    return torch.cat([r_s, r_e, r_b])


def _kernel_and_grad(Xs):
    """Xs: (N, T, 2) -> (k (N, N), dk/dX_i (N_i, N_j, T, 2)).

    Eq. 22's per-timestep RBF, AVERAGED over t instead of summed, so k is in
    [0, 1] for any trajectory length. Eq. 21 weights the Hessians by k^2 but
    the score by k, so with the paper's sum a self-similarity k_jj = T scales
    the step by 1/T (1/128 here) on top of everything else."""
    T = Xs.shape[1]
    diff = Xs.unsqueeze(1) - Xs.unsqueeze(0)                  # (N, N, T, 2)
    w = torch.exp(-(diff ** 2).sum(-1) / KERNEL_LENGTH)       # (N, N, T)
    k = w.mean(-1)
    dk = (-2.0 / (KERNEL_LENGTH * T)) * w.unsqueeze(-1) * diff
    return k, dk


class TsvecSvgd:
    """Preconditioned SVGD on trajectory points (B-spline control points or
    raw waypoints), see module docstring. One instance per (nxi, T,
    B-spline-or-not) configuration; `run` drives `n_iters` steps on a batch
    of `N` mutually-interacting particles (one JOINT swarm)."""

    def __init__(self, B, K=10, device='cpu', dtype=torch.float32,
                w_smooth=W_SMOOTH, w_ergodic=W_ERGODIC,
                w_boundary=W_BOUNDARY, damping=LM_DAMPING, margin=BOUNDARY_MARGIN, beta=1.0,
                smooth_order=2, obstacles=None, w_obstacle=0.0, kernel='fixed', time_param='uniform',
                arclen_weights=False):
        """`B`: (T, nxi) numpy/torch render matrix for B-spline control
        points, or None for raw waypoints (particles ARE the T dense points).
        `w_smooth=0.0` reproduces the "no smoothness force" variant.
        `smooth_order`: finite-difference order of the smoothness residual
        (1 velocity, 2 acceleration = the paper's term and the default, 3 jerk);
        see `_diff_matrix` for the scaling.
        `beta`: temperature -- all three energy weights are multiplied by it (target
        p ~ exp(-beta V), see "Temperature" in the module docstring).
        `obstacles` / `w_obstacle` (opt-in, default off = the previous behaviour bit for bit):
        circular no-go zones as an `obstacles.CircleObstacle` / `CompositeObstacle` (or any
        object with `.center`, `.effective_radius`, or `.obstacles` of such). Adds the
        hinge residual sqrt(w_obstacle) * max(R_eff - |X_t - c|, 0) per curve point and
        obstacle, i.e. the same hinge-squared penalty as `obstacles.CircleObstacle.penalty`,
        to the Gauss-Newton system (also scaled by `beta`).
        `kernel` (opt-in, 2026-12-10; default 'fixed' = the previous behaviour bit for bit):
        'none' switches the swarm coupling off -- k = identity, no kernel gradient -- so every
        particle takes the damped Gauss-Newton step of a one-particle swarm. With a collapsed
        initial swarm the coupled update first pushes the particles apart (error rises again)
        and needs ~335 iterations to the beta-1 benchmark level, the uncoupled one 14
        (results/svgd_variants, `solver_unroll.py`). The step is then invariant to `beta`.
        `time_param` (opt-in, 2026-12-14; default 'uniform' = the previous behaviour bit for bit):
        'arclength' evaluates the ergodic, boundary and obstacle residuals on the curve resampled to
        constant speed (T points equally spaced in arc length along the rendered polyline -- exactly
        what the mission executes, `resample_arclength`), instead of at the B-spline's uniform
        parameter values, where a slow stretch of the spline counts as dwell time that the robot does
        not spend. Lagged: the resampling weights are recomputed from the current particles at every
        step and held fixed (detached) for that step's Jacobian, so the step stays a Gauss-Newton step
        on a linear-in-P rendering. The smoothness residual and the kernel stay on the uniform
        rendering (they keep the control points regular). Needs a B-spline basis (`B` not None)."""
        if kernel not in ('fixed', 'none'):
            raise ValueError(f"kernel must be 'fixed' or 'none', got {kernel!r}")
        if time_param not in ('uniform', 'arclength'):
            raise ValueError(f"time_param must be 'uniform' or 'arclength', got {time_param!r}")
        if time_param == 'arclength' and B is None:
            raise ValueError("time_param='arclength' needs a B-spline basis B")
        self.kernel = kernel
        self.time_param = time_param
        self.device = torch.device(device)
        self.dtype = dtype
        self.B = None if B is None else (
            B.to(dtype=dtype, device=self.device).contiguous() if torch.is_tensor(B)
            else torch.as_tensor(np.ascontiguousarray(B), dtype=dtype, device=self.device))
        self.T = self.B.shape[0] if self.B is not None else None
        self.nxi = self.B.shape[1] if self.B is not None else None
        self.k_idx, self.Lambda = make_k_grid_torch(K, device=self.device, dtype=dtype)
        self.beta = float(beta)
        self.w_smooth = w_smooth * self.beta
        self.w_ergodic = w_ergodic * self.beta
        self.w_boundary = w_boundary * self.beta
        self.damping = damping
        self.margin = margin
        self.smooth_order = smooth_order
        self.arclen_weights = bool(arclen_weights)
        self.obs_c = self.obs_r = None
        self.w_obstacle = 0.0
        if obstacles is not None and w_obstacle > 0.0:
            parts = getattr(obstacles, 'obstacles', None)
            parts = list(parts) if parts is not None else [obstacles]
            if parts:
                self.obs_c = torch.as_tensor([o.center for o in parts], dtype=dtype, device=self.device)
                self.obs_r = torch.as_tensor([o.effective_radius for o in parts], dtype=dtype,
                                             device=self.device)
                self.w_obstacle = float(w_obstacle) * self.beta

    def render(self, P):
        """(N, nxi_or_T, 2) -> (N, T, 2) dense points."""
        return torch.einsum('ti,nid->ntd', self.B, P) if self.B is not None else P

    def _dX_dP(self, T, D_in):
        """(T*2, D_in*2): d(X.reshape(-1))/d(P.reshape(-1)) -- constant,
        `kron(B, I_2)` (or the identity for raw waypoints). Point-major
        flattening (x0,y0,x1,y1,...) on both sides, so interleaving a 2x2
        identity block per (t,p) pair via `torch.kron` is exactly right."""
        if self.B is None:
            return torch.eye(T * 2, device=self.device, dtype=self.dtype)
        return torch.kron(self.B, torch.eye(2, device=self.device, dtype=self.dtype))

    def _residual_and_dX(self, X, phi_k):
        """X: (N, T, 2) -> (r (N,R), dr_dX (N,R,T*2)) in closed form.
        R = (T-2)*2 [smoothness] + S [ergodic] + 4*T [boundary lo+hi]."""
        N, T, _ = X.shape
        A = _diff_matrix(T, self.smooth_order, device=X.device, dtype=X.dtype)   # (T-order, T)

        # -- smoothness: r_s = sqrt(w_s) * (A @ X), LINEAR in X --
        accel = torch.einsum('ts,nsd->ntd', A, X)                     # (N, T-2, 2)
        r_s = (self.w_smooth ** 0.5) * accel.reshape(N, -1)
        dr_s_dX = (self.w_smooth ** 0.5) * torch.kron(
            A, torch.eye(2, device=X.device, dtype=X.dtype))          # ((T-2)*2, T*2)
        dr_s_dX = dr_s_dX.unsqueeze(0).expand(N, -1, -1)

        # -- ergodic: c_s either uniform parameter-time average (legacy default)
        # or arc-length-weighted midpoint quadrature (`arclen_weights=True`, invariant
        # to monotonic reparameterizations / point bunching).
        k_idx, Lambda = self.k_idx, self.Lambda
        w_e_sqrt = torch.sqrt(self.w_ergodic * Lambda)                  # (S,)
        if self.arclen_weights:
            eps = 1e-6
            mids = 0.5 * (X[:, :-1, :] + X[:, 1:, :])                   # (N, T-1, 2)
            seg = X[:, 1:, :] - X[:, :-1, :]                            # (N, T-1, 2)
            ds = torch.sqrt((seg ** 2).sum(dim=-1) + eps * eps)         # (N, T-1)
            L = ds.sum(dim=-1, keepdim=True).clamp(min=eps)             # (N, 1)
            w = ds / L                                                  # (N, T-1)
            unit = seg / ds.unsqueeze(-1)                               # (N, T-1, 2)

            argx = np.pi * torch.einsum('s,nt->nst', k_idx[:, 0], mids[..., 0])  # (N, S, T-1)
            argy = np.pi * torch.einsum('s,nt->nst', k_idx[:, 1], mids[..., 1])
            cx, sx = torch.cos(argx), torch.sin(argx)
            cy, sy = torch.cos(argy), torch.sin(argy)
            F = cx * cy                                                 # (N, S, T-1)
            c = (F * w.unsqueeze(1)).sum(dim=-1)                        # (N, S)
            r_e = w_e_sqrt.unsqueeze(0) * (c - phi_k.unsqueeze(0))      # (N, S)

            # Midpoint derivative: 0.5 * w_j * dF_{s,j}/dm_j
            half_w = 0.5 * w.unsqueeze(1)                               # (N, 1, T-1)
            gm_x = half_w * (-np.pi) * k_idx[:, 0].view(1, -1, 1) * sx * cy
            gm_y = half_w * (-np.pi) * k_idx[:, 1].view(1, -1, 1) * cx * sy
            g_mid = torch.stack([gm_x, gm_y], dim=-1)                   # (N, S, T-1, 2)
            # Quotient-rule segment-length derivative: ((F_{s,j} - c_s) / L) * unit_j
            dc_dds = (F - c.unsqueeze(-1)) / L.unsqueeze(1)             # (N, S, T-1)
            g_len = dc_dds.unsqueeze(-1) * unit.unsqueeze(1)            # (N, S, T-1, 2)

            dc_dX = torch.zeros((N, k_idx.shape[0], T, 2), device=X.device, dtype=X.dtype)
            dc_dX[:, :, :-1, :] = dc_dX[:, :, :-1, :] + (g_mid - g_len)
            dc_dX[:, :, 1:, :] = dc_dX[:, :, 1:, :] + (g_mid + g_len)
        else:
            argx = np.pi * torch.einsum('s,nt->nst', k_idx[:, 0], X[..., 0])  # (N, S, T)
            argy = np.pi * torch.einsum('s,nt->nst', k_idx[:, 1], X[..., 1])
            cx, sx = torch.cos(argx), torch.sin(argx)
            cy, sy = torch.cos(argy), torch.sin(argy)
            c = (cx * cy).mean(dim=-1)                                  # (N, S)
            r_e = w_e_sqrt.unsqueeze(0) * (c - phi_k.unsqueeze(0))      # (N, S)
            dc_dx = (-np.pi / T) * k_idx[:, 0].view(1, -1, 1) * sx * cy # (N, S, T)
            dc_dy = (-np.pi / T) * k_idx[:, 1].view(1, -1, 1) * cx * sy
            dc_dX = torch.stack([dc_dx, dc_dy], dim=-1)                 # (N, S, T, 2)
        dr_e_dX = w_e_sqrt.view(1, -1, 1, 1) * dc_dX
        dr_e_dX = dr_e_dX.reshape(N, k_idx.shape[0], T * 2)             # (N, S, T*2)

        # -- boundary: piecewise-linear clamp, diagonal Jacobian per term --
        lo_active = (self.margin - X) > 0                               # (N,T,2)
        hi_active = (X - (1.0 - self.margin)) > 0
        r_lo = (self.w_boundary ** 0.5) * torch.clamp(self.margin - X, min=0.0).reshape(N, -1)
        r_hi = (self.w_boundary ** 0.5) * torch.clamp(X - (1.0 - self.margin), min=0.0).reshape(N, -1)
        d_lo = (-(self.w_boundary ** 0.5)) * lo_active.to(X.dtype).reshape(N, -1)   # (N, T*2)
        d_hi = (self.w_boundary ** 0.5) * hi_active.to(X.dtype).reshape(N, -1)
        dr_lo_dX = torch.diag_embed(d_lo)                                # (N, T*2, T*2)
        dr_hi_dX = torch.diag_embed(d_hi)

        r = torch.cat([r_s, r_e, r_lo, r_hi], dim=1)
        dr_dX = torch.cat([dr_s_dX, dr_e_dX, dr_lo_dX, dr_hi_dX], dim=1)
        if self.obs_c is not None:
            r_o, dr_o_dX = self._obstacle_residual(X)
            r = torch.cat([r, r_o], dim=1)
            dr_dX = torch.cat([dr_dX, dr_o_dX], dim=1)
        return r, dr_dX

    def _obstacle_residual(self, X):
        """Hinge residual of the circular obstacles (opt-in, see `__init__`).
        X: (N, T, 2) -> r (N, T*M), dr/dX (N, T*M, T*2); row t*M + m = point t vs. obstacle m.
        d r / d X_t = -sqrt(w) * (X_t - c) / |X_t - c| where the point is inside R_eff, else 0."""
        N, T, _ = X.shape
        M = self.obs_c.shape[0]
        sw = self.w_obstacle ** 0.5
        delta = X.unsqueeze(2) - self.obs_c.view(1, 1, M, 2)                 # (N, T, M, 2)
        dist = delta.norm(dim=-1).clamp(min=1e-12)                           # (N, T, M)
        pen = torch.clamp(self.obs_r.view(1, 1, M) - dist, min=0.0)
        active = (pen > 0).to(X.dtype)
        r_o = sw * pen.reshape(N, T * M)
        g = (-sw) * (active / dist).unsqueeze(-1) * delta                    # (N, T, M, 2)
        eye_t = torch.eye(T, device=X.device, dtype=X.dtype)
        dr = g.unsqueeze(3) * eye_t.view(1, T, 1, T, 1)                      # (N, T, M, T, 2)
        return r_o, dr.reshape(N, T * M, T * 2)

    def _arclength_basis(self, X):
        """(N, T, 2) uniform rendering -> (N, T, nxi) rows of the rendering at T points equally spaced in
        arc length along the polyline X (linear interpolation between neighbouring rendered points, as
        `resample_arclength`), detached: X_arc = einsum('nti,nid->ntd', Ba, P)."""
        with torch.no_grad():
            N, T, _ = X.shape
            seg = (X[:, 1:] - X[:, :-1]).norm(dim=-1)                           # (N, T-1)
            cum = torch.cat([X.new_zeros(N, 1), seg.cumsum(-1)], dim=1)          # (N, T)
            total = cum[:, -1:].clamp(min=1e-9)
            want = torch.linspace(0.0, 1.0, T, device=X.device, dtype=X.dtype).unsqueeze(0) * total
            idx = torch.searchsorted(cum.contiguous(), want.contiguous()).clamp(1, T - 1)
            lo, hi = cum.gather(1, idx - 1), cum.gather(1, idx)
            a = ((want - lo) / (hi - lo).clamp(min=1e-12)).clamp(0.0, 1.0).unsqueeze(-1)  # (N, T, 1)
            return (1.0 - a) * self.B[idx - 1] + a * self.B[idx]                 # (N, T, nxi)

    def step(self, P, phi_k, tau, start=None):
        """One preconditioned SVGD update. P: (N, nxi_or_T, 2) -> P' (same
        shape). Analytic Jacobian throughout -- see module docstring.

        `start`: (2,) or None. When given, particle-parameter index 0 is
        HARD-pinned to `start` after the update (not merely penalised in the
        energy) -- for a clamped B-spline basis (`self.B[0] == [1,0,...,0]`)
        or raw waypoints (`self.B is None`), parameter index 0 IS the
        rendered first point, so this pins `X[:, 0, :] == start` exactly,
        every iteration. Without this, nothing in the energy/kernel couples
        point 0 to `start` at all (no term above references it), so it drifts
        freely under the ergodic/smoothness/boundary/repulsion forces and a
        caller that only hard-snaps the FINAL point afterwards (as
        `sample_annealed_mission.py`/`run_mission_eval.py` do) reintroduces a
        one-point discontinuity relative to point 1's already-adapted
        direction -- the start-conditioning kink this was added to fix."""
        N = P.shape[0]
        D_in = P.shape[1]
        D = D_in * 2
        X = self.render(P)                                      # (N, T, 2)
        T = X.shape[1]

        r, dr_dX = self._residual_and_dX(X, phi_k)               # (N,R), (N,R,T*2)
        BK = self._dX_dP(T, D_in)                                 # (T*2, D)
        J = torch.matmul(dr_dX, BK.unsqueeze(0))                  # (N, R, D)
        if self.time_param == 'arclength':                         # opt-in, see __init__
            Ba = self._arclength_basis(X)                          # (N, T, nxi), detached
            r_a, dr_a = self._residual_and_dX(torch.einsum('nti,nid->ntd', Ba, P), phi_k)
            n_s = (T - self.smooth_order) * 2                      # smoothness rows come first
            eye2 = torch.eye(2, device=X.device, dtype=X.dtype)
            BKa = (Ba[:, :, None, :, None] * eye2[None, None, :, None, :]).reshape(N, T * 2, D)
            r = torch.cat([r[:, :n_s], r_a[:, n_s:]], dim=1)
            J = torch.cat([J[:, :n_s], torch.bmm(dr_a[:, n_s:], BKa)], dim=1)
        H = torch.bmm(J.transpose(1, 2), J)                       # (N, D, D) Gauss-Newton
        score = -torch.bmm(J.transpose(1, 2), r.unsqueeze(-1)).squeeze(-1)  # (N, D)

        if self.kernel == 'none':                                  # opt-in: no swarm coupling
            k = torch.eye(N, device=X.device, dtype=X.dtype)
            dk_dXi = X.new_zeros(N, N, T, 2)
        else:
            k, dk_dXi = _kernel_and_grad(X)                        # (N,N), (N_i,N_j,T,2)
        g = torch.matmul(dk_dXi.reshape(N, N, T * 2), BK.unsqueeze(0))   # (N_i, N_j, D)
        # The 1/N of the swarm average cancels between phi* and the preconditioner except
        # against the absolute 1e-8 floor below; without coupling, use the one-particle
        # normalisation so kernel='none' IS N independent one-particle swarms.
        n_avg = 1 if self.kernel == 'none' else N

        phi_star = (torch.einsum('ij,id->jd', k, score) + g.sum(dim=0)) / n_avg   # (N, D)

        # Eq. 21 with Detommaso et al.'s 1/N (the paper's cited method; its
        # Eq. 21 omits it, which divides every step by N relative to phi*)
        term1 = torch.einsum('ij,iab->jab', k ** 2, H)             # (N, D, D)
        term2 = torch.bmm(g.permute(1, 2, 0), g.permute(1, 0, 2))  # (N_j, D, D)
        lhs = (term1 + term2) / n_avg
        diag_mean = lhs.diagonal(dim1=1, dim2=2).mean(-1).view(N, 1, 1)
        eye = torch.eye(D, device=self.device, dtype=self.dtype)
        lhs = lhs + (self.damping * diag_mean + 1e-8) * eye

        alpha = torch.linalg.solve(lhs, phi_star.unsqueeze(-1)).squeeze(-1)  # (N, D)
        P_new = (P.reshape(N, D) + tau * alpha).clamp(*PARAM_CLIP).reshape(P.shape)
        if start is not None:
            P_new[:, 0, :] = start
        return P_new, X

    def _to_tensor(self, a):
        """numpy array OR torch tensor (any device) -> tensor on self.device.
        `np.asarray` chokes on a CUDA tensor (callers may legitimately pass
        one, e.g. `target_coeffs_from_grid` run on `device='cuda'` already
        returns one), so torch tensors are moved directly instead."""
        if torch.is_tensor(a):
            return a.to(dtype=self.dtype, device=self.device)
        return torch.as_tensor(np.asarray(a), dtype=self.dtype, device=self.device)

    def run(self, init_P, phi_k, n_iters, tau=TAU, record=True, start=None):
        """init_P: (N, nxi_or_T, 2) numpy/torch. -> dict(final=P (N,.,2),
        log=(n_iters+1, N, nxi_or_T, 2) or None -- entry 0 = init, entry i =
        particle state AFTER iteration i, same convention as `sun_refine.py`.

        `start`: (2,) numpy/torch or None -- hard-pinned onto parameter index
        0 of every particle, from the logged init state onwards (see
        `step`'s docstring for why this must be a hard pin, not a penalty)."""
        P = self._to_tensor(init_P)
        phi_k = self._to_tensor(phi_k)
        if start is not None:
            start = self._to_tensor(start)
            P = P.clone()
            P[:, 0, :] = start
        log = None
        if record:
            log = torch.empty((n_iters + 1,) + P.shape, dtype=self.dtype, device=self.device)
            log[0] = P
        for it in range(n_iters):
            P, _X = self.step(P, phi_k, tau, start=start)
            if record:
                log[it + 1] = P
        return dict(final=P, log=log)

    def _residual_fn(self, phi_k):
        """Single-particle forward-only residual (no Jacobian), for energy
        reporting/tests -- `step`/`run` do not use this."""
        k_idx, Lambda = self.k_idx, self.Lambda
        w_s, w_e, w_b, margin = self.w_smooth, self.w_ergodic, self.w_boundary, self.margin
        B = self.B

        def f(P_flat):
            P = P_flat.reshape(-1, 2)
            X = (B @ P) if B is not None else P
            A = _diff_matrix(X.shape[0], self.smooth_order, device=X.device, dtype=X.dtype)
            r = _residual(X, k_idx, Lambda, phi_k, w_s, w_e, w_b, margin, A=A,
                          arclen_weights=self.arclen_weights)
            if self.obs_c is not None:
                dist = (X.unsqueeze(1) - self.obs_c.unsqueeze(0)).norm(dim=-1)      # (T, M)
                r_o = (self.w_obstacle ** 0.5) * torch.clamp(self.obs_r.unsqueeze(0) - dist, min=0.0)
                r = torch.cat([r, r_o.reshape(-1)])
            return r
        return f
