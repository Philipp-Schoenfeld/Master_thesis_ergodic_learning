r"""
svgd_iters_reward.py
====================
"How many SVGD iterations does the solver still need from this warm start?"
as a training signal. This is the solver side of the self-supervised
iterations-to-convergence objective; the runner is
`flow_matching_runner_particles_svgditers.py`.

Contents
--------
1. `SwarmTsvec`: S independent TSVEC-SVGD swarms of N particles each, advanced
   in lock-step. One step equals `exploration/common/tsvec_svgd.TsvecSvgd.step`
   applied to every swarm separately (checked to float64 round-off in
   `test_svgd_iters_reward.py`). This is the solver of the active-sensing
   benchmarks (`--refiner tsvec_svgd`, `svgd_batched.BatchedTsvecSvgdTorch`):
   K=10, weights 600/15/30 (ergodic/smoothness/boundary), beta=1, tau=0.1,
   relative LM damping 0.1, kernel length 0.05, 25 control points rendered to
   128 points. `TsvecSvgd` handles one swarm per call, but a training step
   needs dozens of swarms (several targets x several independent swarms per
   target), so this class adds a leading swarm axis. It also assembles the
   Gauss-Newton blocks directly in control-point space instead of building the
   dense (R x 2T) Jacobian: the smoothness block is constant and the boundary
   block is diagonal per point. The numbers are the same and the memory is a
   fraction.
2. `hitting_cost`: the stopping-time functional below, evaluated on recorded
   solver traces.

The mathematics
---------------
Notation. A target c has Fourier coefficients phi_c in R^M (M = K^2 = 100). A
swarm is Xi = (xi^1, ..., xi^N) with B-spline control points xi^i in
R^{nxi x 2}. The solver iterates are Xi_t = Psi^t(Xi_0; phi_c) for t = 0..T,
where T is the iteration budget (500 in the benchmarks). Psi is deterministic
given Xi_0. The ergodic error of one trajectory is the benchmark metric
(`metrics_explore_exploit.ExploreExploitErgodic`, `replay_round_convergence`):

    eps(xi; phi) = (w_e / 2) * sum_k Lambda_k (c_k(B xi) - phi_k)^2

The swarm error is e_t = min_i eps(xi^i_t; phi_c): the solver is anytime, and
stopping at t means driving the swarm's best member. Its best-so-far value is
    ehat_t = min_{s <= t} e_s, which is non-increasing.

Convergence level. "Converged for the target" means the solver has reached the
level it settles at on that target:

    l_c = (1 + delta) * e*_c

where e*_c is the plateau of a reference run on target c: the median of e_t
over the last 10 % of the budget. That is the definition of E_plat in
`evaluation_full_matrix/round_convergence_stats.py`, so the hitting time of the
reference initialisation is the (one-sided) it_rel10 of the round-convergence
evaluation. The reference run starts from the initial (pretrained) generator
and is computed once, so the level stays fixed during training and the reward
does not change under the learner's feet.

Why a fixed per-target level and not each run's own plateau (which is still
available as `level_mode='plateau'`): with its own plateau, a run that settles
quickly in a worse basin counts as "converged fast". The generator would then
be rewarded for steering the solver into poor local minima, which is exactly
what a warm start must not do. With a fixed level, a run only counts as
converged once it reaches the quality the solver actually attains on that
target.

Hitting time (the quantity asked for):

    tau_c(Xi_0) = min{ t in 0..T : e_t <= l_c },   = T if never (censored)

Since ehat is non-increasing, this is a sum of indicators:

    tau = sum_{t=0}^{T-1} 1[ ehat_t > l ]                                    (*)

Smoothing 1: random level, i.e. the soft hitting time. tau is integer-valued
and piecewise constant in Xi_0. Replace l by a random level
l' = l * exp(kappa U), where U ~ Logistic(0, 1) is truncated to [-m, m].
Taking the expectation of (*) term by term gives a closed form:

    tau_kappa = E_U[ tau(l') ] = sum_{t<T} Fbar( (log ehat_t - log l) / kappa )
    Fbar(z)   = clip( (sigmoid(z) - sigmoid(-m)) / (sigmoid(m) - sigmoid(-m)), 0, 1 )

  * tau_kappa -> tau as kappa -> 0 (kappa = 0 is the hard count).
  * Exact early stopping: once ehat_t <= l * exp(-m kappa), every level in the
    support has been hit, so all remaining terms are exactly 0 and the solver
    can stop.
  * Inside the band l * exp(+-m kappa), runs get partial credit, so near-misses
    are ranked instead of tied.

Censoring. Every run that ends above the band gets tau_kappa = T, and these
runs are indistinguishable. The penalised hitting time

    C = tau_kappa / T + lambda_c * log_+( ehat_T / l )

grades them by the log gap left at the end of the budget. A censored run counts
as T * (1 + lambda_c * log gap) iterations, a graded form of the PAR-k score
used for censored runtimes in algorithm configuration (Hutter et al., ParamILS
/ SMAC). The term is 0 whenever the level is reached. Because ehat is
non-increasing, it is exact under early stopping as well.

Smoothing 2: Gaussian policy and score-function gradient. C depends on the
network only through the solver. Two problems make the pathwise gradient
unusable: C is piecewise constant in the hard case, and it sits at the end of
up to 500 chaotic Gauss-Newton steps. Backpropagating through such long unrolled
iterations gives exploding, uninformative gradients (Metz et al. 2021,
"Gradients are not all you need"). The solver is therefore treated as a black
box. The generator's output becomes the mean of a Gaussian policy:

    xi^i = G_theta(z^i, p_c) + sigma * epsilon^i,     epsilon^i ~ N(0, I)

The objective J_sigma(theta) = E_c E_z E_epsilon [ C ] is a Gaussian smoothing
of C (Nesterov & Spokoiny 2017). It is differentiable in theta although C is
not, and its gradient is the likelihood-ratio form (Williams 1992):

    grad J_sigma = E[ (C - b) * sum_i (epsilon^i / sigma)^T dG_theta(z^i, p_c)/dtheta ]

The baseline b is the leave-one-out mean over G independent swarms of the same
target (RLOO, Kool et al. 2019, "Buy 4 REINFORCE samples, get a baseline for
free"). It does not depend on the swarm's own sample, so the estimator stays
unbiased:

    A_g = C_g - 1/(G-1) * sum_{g' != g} C_g'

The runner minimises the surrogate (epsilon held fixed):

    L_PG = mean_{c,g} A_{c,g} * sum_i < sigma * epsilon^i, G_theta(z^i, p_c) >

Its gradient is sigma^2 times the estimator above. A constant factor leaves the
optimum unchanged, and this one puts L_PG on the same scale as the optional
squared-distance trust region
    L_KL = 1/2 ||G_theta - G_ref||^2 = sigma^2 * KL(pi_theta || pi_ref).

At deployment the network outputs its mean G_theta(z, p_c), with sigma = 0.
"""
import math
import os
import sys

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
for _p in (_here, os.path.join(_here, 'exploration')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# Appended, not prepended: the evaluation folder holds many modules and must not shadow anything.
_eval_dir = os.path.join(_here, 'evaluation_full_matrix')
if _eval_dir not in sys.path:
    sys.path.append(_eval_dir)

from common.tsvec_svgd import (  # noqa: E402
    BOUNDARY_MARGIN, KERNEL_LENGTH, LM_DAMPING, PARAM_CLIP, TAU, _accel_matrix, make_k_grid_torch)
from ergodic_energy_torch import K_DEFAULT, W_BOUNDARY, W_ERGODIC, W_SMOOTH  # noqa: E402
from round_convergence_stats import PLATEAU_FRAC  # noqa: E402

#: Benchmark geometry (`run_svgd_convergence.NXI / N_POINTS / DEGREE`).
NXI = 25
N_POINTS = 128
DEGREE = 5


def benchmark_basis(nxi=NXI, n_points=N_POINTS, degree=DEGREE):
    """(T, nxi) clamped B-spline render matrix, the one `run_exploration_comparison.make_context` uses."""
    from obstacles import bspline_basis_matrix
    return bspline_basis_matrix(nxi, n_points, degree).astype(np.float32)


class SwarmTsvec:
    """S independent preconditioned-SVGD swarms (Li et al., TSVEC, arXiv:2603.09458, flat 2D form).

    `step(P, phi)` with P of shape (S, N, nxi, 2) and phi of shape (S, M) equals
    `TsvecSvgd.step(P[s], phi[s], tau)` for every s. Particles of different swarms never
    interact: the kernel, the preconditioner and the 1/N averaging are all per swarm.
    No obstacle term: training targets are obstacle-free, like the existing self-supervised run.
    """

    def __init__(self, B, K=K_DEFAULT, device='cpu', dtype=torch.float32, w_smooth=W_SMOOTH,
                 w_ergodic=W_ERGODIC, w_boundary=W_BOUNDARY, damping=LM_DAMPING,
                 margin=BOUNDARY_MARGIN, beta=1.0, tau=TAU):
        self.device = torch.device(device)
        self.dtype = dtype
        self.B = (B.to(device=self.device, dtype=dtype) if torch.is_tensor(B)
                  else torch.as_tensor(np.asarray(B), dtype=dtype, device=self.device)).contiguous()
        self.T, self.nxi = self.B.shape
        self.D = 2 * self.nxi
        self.k_idx, self.Lambda = make_k_grid_torch(K, device=self.device, dtype=dtype)
        self.beta = float(beta)
        self.w_ergodic_metric = float(w_ergodic)          # the reported error is never beta-scaled
        self.w_smooth = w_smooth * self.beta
        self.w_ergodic = w_ergodic * self.beta
        self.w_boundary = w_boundary * self.beta
        self.damping, self.margin, self.tau = float(damping), float(margin), float(tau)

        eye2 = torch.eye(2, device=self.device, dtype=dtype)
        # Smoothness is linear in the control points: r_s = M_s p with
        # M_s = sqrt(w_s) * kron(A B, I_2) (point-major flattening, as in TsvecSvgd._dX_dP),
        # so its Gauss-Newton block H_s = M_s^T M_s is a constant and J_s^T r_s = H_s p.
        AB = _accel_matrix(self.T, device=self.device, dtype=dtype) @ self.B
        M_s = (self.w_smooth ** 0.5) * torch.kron(AB, eye2)
        self.H_s = (M_s.T @ M_s).contiguous()                                     # (D, D)
        self.sqrt_we = torch.sqrt(self.w_ergodic * self.Lambda)                   # (M,)
        self.eye_D = torch.eye(self.D, device=self.device, dtype=dtype)

    # -- helpers --------------------------------------------------------------
    def render(self, P):
        """(..., nxi, 2) -> (..., T, 2)."""
        return torch.einsum('ti,...id->...td', self.B, P)

    def _coeffs(self, X):
        """(..., T, 2) -> (..., M); `ergodic_energy_torch.coeffs_from_points`, same op order as TsvecSvgd."""
        argx = math.pi * self.k_idx[:, 0].unsqueeze(-1) * X[..., 0].unsqueeze(-2)
        argy = math.pi * self.k_idx[:, 1].unsqueeze(-1) * X[..., 1].unsqueeze(-2)
        return (torch.cos(argx) * torch.cos(argy)).mean(dim=-1)

    def error_from_coeffs(self, c, phi):
        """c: (S, N, M), phi: (S, M) -> (S, N) ergodic error, the benchmark metric."""
        return 0.5 * self.w_ergodic_metric * (self.Lambda * (c - phi.unsqueeze(1)) ** 2).sum(-1)

    def ergodic_error(self, P, phi):
        """P: (S, N, nxi, 2), phi: (S, M) -> (S, N)."""
        return self.error_from_coeffs(self._coeffs(self.render(P)), phi)

    def _to(self, a):
        return (a.to(device=self.device, dtype=self.dtype) if torch.is_tensor(a)
                else torch.as_tensor(np.asarray(a), dtype=self.dtype, device=self.device))

    # -- one preconditioned SVGD update ------------------------------------------
    def step(self, P, phi, start=None):
        """P: (S, N, nxi, 2), phi: (S, M), start: (S, 2) or None.
        -> (P_new, c) with c (S, N, M) the coefficients of the *input* state (its error comes for free).

        Same algebra as `TsvecSvgd.step` (see there and the tsvec_svgd module docstring), with the
        Gauss-Newton system assembled per term in control-point space:
            H     = H_s + J_e^T J_e + B_K^T diag(w_b * active) B_K
            score = -(H_s p + J_e^T r_e + B_K^T (w_b * (hi - lo)))
        where B_K = kron(B, I_2) and lo / hi are the boundary violations of the dense points."""
        S, N, nxi, _ = P.shape
        D, T, B = self.D, self.T, self.B
        X = torch.einsum('ti,snid->sntd', B, P)                                    # (S, N, T, 2)
        p = P.reshape(S, N, D)

        # ergodic: c_k = mean_t cos(pi k0 x_t) cos(pi k1 y_t), closed-form derivative
        k0 = self.k_idx[:, 0].view(1, 1, -1, 1)
        k1 = self.k_idx[:, 1].view(1, 1, -1, 1)
        argx = math.pi * k0 * X[..., 0].unsqueeze(2)                              # (S, N, M, T)
        argy = math.pi * k1 * X[..., 1].unsqueeze(2)
        cx, sx = torch.cos(argx), torch.sin(argx)
        cy, sy = torch.cos(argy), torch.sin(argy)
        c = (cx * cy).mean(dim=-1)                                                 # (S, N, M)
        r_e = self.sqrt_we * (c - phi.unsqueeze(1))                                # (S, N, M)
        dcx = (-math.pi / T) * k0 * sx * cy                                        # (S, N, M, T)
        dcy = (-math.pi / T) * k1 * cx * sy
        J_e = torch.stack([dcx @ B, dcy @ B], dim=-1)                              # (S, N, M, nxi, 2)
        J_e = (self.sqrt_we.view(1, 1, -1, 1, 1) * J_e).reshape(S, N, -1, D)       # (S, N, M, D)

        # boundary: piecewise-linear clamp, diagonal in the dense points
        lo = torch.clamp(self.margin - X, min=0.0)
        hi = torch.clamp(X - (1.0 - self.margin), min=0.0)
        active = ((self.margin - X) > 0) | ((X - (1.0 - self.margin)) > 0)
        g_b = torch.einsum('ti,sntd->snid', B, self.w_boundary * (hi - lo)).reshape(S, N, D)
        G_b = torch.einsum('sntd,ti,tj->sndij', self.w_boundary * active.to(X.dtype), B, B)
        H_b = torch.zeros(S, N, nxi, 2, nxi, 2, device=X.device, dtype=X.dtype)
        H_b[:, :, :, 0, :, 0] = G_b[:, :, 0]
        H_b[:, :, :, 1, :, 1] = G_b[:, :, 1]

        H = self.H_s + J_e.transpose(-1, -2) @ J_e + H_b.reshape(S, N, D, D)       # (S, N, D, D)
        score = -(p @ self.H_s + torch.einsum('snmd,snm->snd', J_e, r_e) + g_b)    # (S, N, D)

        # per-timestep RBF kernel averaged over t (TsvecSvgd._kernel_and_grad), per swarm
        diff = X.unsqueeze(2) - X.unsqueeze(1)                                     # [s,i,j] = X_i - X_j
        w = torch.exp(-(diff ** 2).sum(-1) / KERNEL_LENGTH)                        # (S, N, N, T)
        k = w.mean(-1)                                                             # (S, N, N)
        dk = (-2.0 / (KERNEL_LENGTH * T)) * w.unsqueeze(-1) * diff                 # d k(X_i, X_j) / d X_i
        g = torch.einsum('sijtd,tp->sijpd', dk, B).reshape(S, N, N, D)             # (S, N_i, N_j, D)

        phi_star = (torch.einsum('sij,sid->sjd', k, score) + g.sum(dim=1)) / N    # (S, N, D)
        lhs = (torch.einsum('sij,siab->sjab', k ** 2, H)
               + torch.einsum('sija,sijb->sjab', g, g)) / N                        # Eq. 21 with 1/N
        diag_mean = lhs.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
        lhs = lhs + (self.damping * diag_mean + 1e-8) * self.eye_D
        alpha = torch.linalg.solve(lhs, phi_star.unsqueeze(-1)).squeeze(-1)
        P_new = (p + self.tau * alpha).clamp(*PARAM_CLIP).reshape(S, N, nxi, 2)
        if start is not None:
            P_new[:, :, 0, :] = start.unsqueeze(1)
        return P_new, c

    # -- a whole run, recording the swarm-min error --------------------------------
    @torch.no_grad()
    def run(self, P0, phi, n_iters, stop_below=None, start=None, check_every=1):
        """P0: (S, N, nxi, 2), phi: (S, M). Runs up to `n_iters` iterations.

        Returns dict(trace (S, L) swarm-min error e_0 .. e_{L-1}, n_done, final (S, N, nxi, 2)).
        L = n_iters + 1 for a full run. With `stop_below` (S,), the loop ends as soon as every swarm
        has been at or below its value once (checked every `check_every` iterations); L - 1 is then
        the iteration at which that was detected. `hitting_cost` treats the missing tail as
        converged, which is exact for stop_below = level * exp(-m * kappa) (see module docstring)."""
        P = self._to(P0).clone()
        phi = self._to(phi)
        if start is not None:
            start = self._to(start)
            P[:, :, 0, :] = start.unsqueeze(1)
        thr = None if stop_below is None else self._to(stop_below)
        reached = torch.zeros(P.shape[0], dtype=torch.bool, device=self.device)
        trace = []
        n_done = 0
        stopped = False
        for it in range(n_iters):
            P_new, c = self.step(P, phi, start)
            e_min = self.error_from_coeffs(c, phi).min(dim=1).values              # error of state `it`
            trace.append(e_min)
            if thr is not None:
                reached |= e_min <= thr
                if (it + 1) % check_every == 0 and bool(reached.all()):
                    stopped = True
                    break
            P = P_new
            n_done = it + 1
        if not stopped:
            trace.append(self.ergodic_error(P, phi).min(dim=1).values)            # state n_iters
        return dict(trace=torch.stack(trace, dim=1), n_done=n_done, final=P)


# =====================================================================================
# The stopping-time functional
# =====================================================================================

def plateau_level(trace, frac=PLATEAU_FRAC):
    """Plateau e* of full traces (S, T+1): median over the last `frac` of the budget.
    Same as `round_convergence_stats.convergence_stats(...)['E_plat']`."""
    # numpy's median (mean of the two middle values), not torch's (lower middle value), so the
    # level is bit-identical to the evaluation's E_plat.
    is_t = torch.is_tensor(trace)
    e = trace.detach().cpu().double().numpy() if is_t else np.asarray(trace, dtype=np.float64)
    T = e.shape[1] - 1
    plat = np.median(e[:, max(1, int(round((1.0 - frac) * T))):], axis=1)
    return torch.as_tensor(plat, dtype=trace.dtype, device=trace.device) if is_t else plat


def survival(z, m):
    """Fbar(z) = P(U < z) for U ~ Logistic(0, 1) truncated to [-m, m], i.e. the probability that a
    run whose log-gap is kappa*z has not yet hit the random level."""
    lo, hi = 1.0 / (1.0 + math.exp(m)), 1.0 / (1.0 + math.exp(-m))
    return ((torch.sigmoid(z) - lo) / (hi - lo)).clamp(0.0, 1.0)


def stop_threshold(level, kappa, m):
    """Error below which every level in the random-level support has been hit."""
    return level * math.exp(-m * kappa) if kappa > 0 else level


def hitting_cost(trace, level, n_iters, kappa=0.05, m=3.0, censor_weight=1.0):
    """Penalised (soft) hitting time of solver traces, see the module docstring.

    trace: (S, L) swarm-min errors e_0 .. e_{L-1} (full run: L = n_iters + 1; early-stopped runs
           end after their error has fallen to `stop_threshold(level, kappa, m)`);
    level: (S,) or scalar convergence level l.
    Returns dict of (S,) tensors:
      tau      hard hitting time, the integer number of iterations until e_t <= l (n_iters if never)
      tau_soft tau_kappa (= tau for kappa = 0)
      censored 1.0 where the level was not reached within the budget
      gap      log_+(ehat_last / l)
      cost     tau_soft / n_iters + censor_weight * gap
    """
    trace = torch.as_tensor(trace)
    level = torch.as_tensor(level, dtype=trace.dtype, device=trace.device)
    if level.dim() == 0:
        level = level.expand(trace.shape[0])
    best = torch.cummin(trace, dim=1).values                                 # ehat_t
    terms = best[:, :n_iters]                                                # t = 0 .. T-1 (or less)
    log_ratio = torch.log(terms.clamp(min=1e-30)) - torch.log(level.clamp(min=1e-30)).unsqueeze(1)
    tau = (log_ratio > 0).to(trace.dtype).sum(dim=1)
    tau_soft = survival(log_ratio / kappa, m).sum(dim=1) if kappa > 0 else tau
    gap = (torch.log(best[:, -1].clamp(min=1e-30)) - torch.log(level.clamp(min=1e-30))).clamp(min=0.0)
    censored = (best[:, -1] > level).to(trace.dtype)
    cost = tau_soft / float(n_iters) + censor_weight * gap
    return dict(tau=tau, tau_soft=tau_soft, censored=censored, gap=gap, cost=cost)


def rloo_advantage(cost):
    """cost: (B, G) with G >= 2 independent swarms per target -> leave-one-out advantages (B, G)."""
    G = cost.shape[1]
    if G < 2:
        raise ValueError('RLOO needs at least two swarms per target (--n_swarms >= 2)')
    return cost - (cost.sum(dim=1, keepdim=True) - cost) / (G - 1)
