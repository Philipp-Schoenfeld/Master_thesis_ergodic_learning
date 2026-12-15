r"""
solvers.py -- one interface for every ergodic solver of the initialisation study
==================================================================================
Trajectory optimisers (need an initial trajectory; `solve`):

  name          family                        literature                    implementation
  fourier_gd    gradient TO, 1st order        Miller & Murphey 2013 family  Adam on the shared energy V
                                                                            (direct transcription on
                                                                            B-spline CPs, no dynamics;
                                                                            NOT their projection-based
                                                                            TO with a dynamics model)
  fourier_gn    gradient TO, Gauss-Newton     = Li et al.'s "GN"/"Batch GN" `teacher_study.pipeline.
                                              baselines                     _levenberg_marquardt`
  kernel_erg    kernel ergodic metric         Sun et al. 2025 (T-RO)        metric of the paper,
                                                                            optimised by Adam (direct
                                                                            transcription; the paper
                                                                            uses iLQR on dynamics)
  mmd           MMD ergodic metric            Hughes et al. 2025 (ICRA)     MMD^2 to i.i.d. target
                                                                            samples, Adam
  ce            sampling-based, no gradient   Ayvali et al. 2017 (stoch.    cross-entropy method on the
                                              TO) family                    CPs, energy V
  svgd          particle (joint swarm)        Lee et al. 2024 (SVES)        `exploration/common/
                                                                            adam_svgd` math
  tsvec         particle, GN-preconditioned   Li et al. 2026 (TSVEC)        `exploration/common/
                                                                            tsvec_svgd.TsvecSvgd`
  sun_stein     flow-based (Stein + LQR)      Sun et al. 2025 (RSS)         `common.sun_refine`
  sun_sinkhorn  flow-based (Sinkhorn + LQR)   Sun et al. 2025 (RSS)         `common.sun_sinkhorn`

Feedback controllers (only a start point, no trajectory initialisation; `run_feedback`):

  smc     Spectral Multiscale Coverage, Mathew & Mezic 2011: first-order kinematics, constant
          speed, u = -u_max B / |B|, B = sum_k Lambda_k S_k grad F_k(x), S_k = sum_tau F_k(x_tau) -
          n phi_k (same basis, K and Lambda as the reported metric). |B| = 0 -> the agent stops.
  hedac   Heat Equation Driven Area Coverage, Ivic et al. 2017: coverage c = time average of a
          Gaussian sensor footprint, source s = max(m - c, 0)^2, potential u from
          alpha Laplace(u) - beta u = -s (Neumann, DCT solve on a 64 x 64 cell grid), constant
          speed along grad u / |grad u|. |grad u| = 0 -> the agent stops.

All B-spline optimisers work on (C, NXI, 2) control points with CP 0 hard-pinned to x0 and the
same energy weights (w_e 600, w_s 15 on acceleration, w_b 30); SVGD / TSVEC use the temperature
beta = 100 of the project. Every optimiser records the curves at `checkpoints` and the wall time
spent up to each checkpoint (GPU-synchronised, the recording itself is not timed).
"""
import contextlib
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .common import (DEGREE, N_POINTS, basis, phi_k_of, k_grid_torch, render, resample_time,
                     smooth_boundary_energy, sync, tsvec_energy)

OPTIMISERS = ('fourier_gd', 'fourier_gn', 'kernel_erg', 'mmd', 'ce', 'svgd', 'tsvec',
              'sun_stein', 'sun_sinkhorn')
SWARM = ('svgd', 'tsvec')
FEEDBACK = ('smc', 'hedac')
LABELS = {'fourier_gd': 'Fourier TO (Adam)', 'fourier_gn': 'Fourier TO (Gauss-Newton)',
          'kernel_erg': 'Kernel ergodic (Sun 2025)', 'mmd': 'MMD ergodic (Hughes 2025)',
          'ce': 'Cross-entropy (Ayvali 2017)', 'svgd': 'SVGD / SVES (Lee 2024)',
          'tsvec': 'TSVEC (Li 2026)', 'sun_stein': 'Sun FM Stein (2025)',
          'sun_sinkhorn': 'Sun FM Sinkhorn (2025)', 'smc': 'SMC (Mathew & Mezic 2011)',
          'hedac': 'HEDAC (Ivic 2017)'}

#: kernel / MMD metric weights (and bandwidths) relative to the shared smoothness and boundary
#: terms, calibrated ONCE on sun_gmm3 + A from the tsp and line_sun inits, 1000 Adam iterations
#: (2026-12-01, see README.md "Calibration"): the converged trajectories then have an
#: acceleration RMS comparable to the Fourier solvers (~80-150). The kernel metric compares the
#: kernel-smoothed time average with the UNsmoothed density, so its bandwidth must stay below the
#: mode width (0.05 gave paths of length ~2 that pile up on the peaks; 0.02 does not). Not tuned
#: per target; W6 sweeps both bandwidths.
W_KERNEL = 0.2
W_MMD = 0.2

DEFAULTS = {
    'fourier_gd': dict(lr=2e-3, w_smooth=15.0, smooth_order=2, K=10),
    'fourier_gn': dict(w_smooth=15.0, smooth_order=2, K=10),
    'kernel_erg': dict(lr=2e-3, w_smooth=15.0, smooth_order=2, w_metric=W_KERNEL, bandwidth=0.02),
    'mmd': dict(lr=2e-3, w_smooth=15.0, smooth_order=2, w_metric=W_MMD, bandwidth=0.05, n_samples=1024),
    'ce': dict(pop=64, elite=8, sigma0=0.05, alpha=0.7, sigma_min=1e-3, w_smooth=15.0, smooth_order=2, K=10),
    'svgd': dict(lr=2e-3, beta=100.0, particles=16, w_smooth=15.0, smooth_order=2, K=10),
    'tsvec': dict(tau=0.1, beta=100.0, particles=16, kernel_len=0.05, damping=0.1, w_smooth=15.0,
                  smooth_order=2, K=10),
    'sun_stein': dict(step=0.01, w_smooth=0.0),
    'sun_sinkhorn': dict(step=0.005, w_smooth=0.0),
    'smc': dict(K=10, step=0.01),
    'hedac': dict(alpha=0.01, beta=1.0, sensor_sigma=0.05, step=0.01, res=64),
}
ADAM_B1, ADAM_B2, ADAM_EPS = 0.9, 0.999, 1e-8


def hp_of(solver, overrides=None):
    hp = dict(DEFAULTS[solver])
    hp.update(overrides or {})
    return hp


@dataclass
class SolveResult:
    final: np.ndarray                  # (C, T, 2) float64 time-uniform curves
    trace_its: tuple                   # checkpoint iterations
    trace: np.ndarray                  # (n_ck, C, T, 2) float32
    trace_time: np.ndarray             # (n_ck,) seconds spent up to each checkpoint
    total_time: float
    extra: dict = field(default_factory=dict)


class _Clock:
    """Wall clock that only runs while the solver runs (recording is excluded)."""

    def __init__(self, device):
        self.device, self.t, self.t0 = device, 0.0, None

    def start(self):
        sync(self.device)
        self.t0 = time.perf_counter()

    def stop(self):
        sync(self.device)
        self.t += time.perf_counter() - self.t0
        self.t0 = None
        return self.t


class _Recorder:
    def __init__(self, checkpoints, clock, to_curves):
        self.cks = tuple(checkpoints)
        self.clock, self.to_curves = clock, to_curves
        self.curves, self.times = [], []

    def __call__(self, it, P):
        if it in self.cks:
            t = self.clock.stop()
            self.curves.append(np.asarray(self.to_curves(P), dtype=np.float32))
            self.times.append(t)
            self.clock.start()

    def result(self, final, extra=None):
        tt = self.clock.stop() if self.clock.t0 is not None else self.clock.t
        return SolveResult(final=np.asarray(final, dtype=np.float64), trace_its=self.cks,
                           trace=np.stack(self.curves), trace_time=np.asarray(self.times), total_time=tt,
                           extra=extra or {})


@contextlib.contextmanager
def _tsvec_kernel_length(value):
    from common import tsvec_svgd
    old = tsvec_svgd.KERNEL_LENGTH
    tsvec_svgd.KERNEL_LENGTH = float(value)
    try:
        yield
    finally:
        tsvec_svgd.KERNEL_LENGTH = old


# ---------------------------------------------------------------------------------------------
# coverage metrics of the kernel / MMD solvers (torch, differentiable)
# ---------------------------------------------------------------------------------------------

def _gauss_kernel(D2, sigma):
    return torch.exp(-D2 / (2.0 * sigma ** 2)) / (2.0 * np.pi * sigma ** 2)


class KernelMetric:
    """E(x) = 1/T^2 sum_{t,s} phi(x_t - x_s) - 2/T sum_t q(x_t)   (+ const)

    kernel_erg (Sun et al. 2025): q = the target pdf p (normalised to integrate to 1 on [0,1]^2),
    sampled by bilinear interpolation of the grid; phi = normalised Gaussian of bandwidth sigma.
    mmd (Hughes et al. 2025): q(x) = 1/M sum_m phi(x - y_m), y_m i.i.d. target samples, i.e.
    E = MMD^2(time average, target) - const."""

    def __init__(self, density, sigma, device, mode='density', n_samples=1024, seed=0):
        self.sigma, self.mode = float(sigma), mode
        d = np.asarray(density, dtype=np.float64)
        p = d / max(d.mean(), 1e-12)                       # integral over [0,1]^2 ~ mean of the grid
        self.grid = torch.as_tensor(p, dtype=torch.float32, device=device)[None, None]
        if mode == 'samples':
            from ergodic_validation.ergodicity_metrics import oracle_samples
            Y = oracle_samples(d, 1, n_samples, seed=seed)[0]
            self.Y = torch.as_tensor(Y, dtype=torch.float32, device=device)

    def q(self, X):
        if self.mode == 'density':
            g = (2.0 * X - 1.0).unsqueeze(1)                 # (N, 1, T, 2) in grid_sample coords
            v = torch.nn.functional.grid_sample(self.grid.expand(X.shape[0], -1, -1, -1), g,
                                                mode='bilinear', align_corners=True)
            return v[:, 0, 0]                                 # (N, T)
        D2 = torch.cdist(X, self.Y.unsqueeze(0).expand(X.shape[0], -1, -1)) ** 2
        return _gauss_kernel(D2, self.sigma).mean(-1)

    def __call__(self, X):
        T = X.shape[1]
        D2 = torch.cdist(X, X) ** 2
        self_term = _gauss_kernel(D2, self.sigma).sum(dim=(1, 2)) / T ** 2
        return self_term - 2.0 * self.q(X).mean(-1)


# ---------------------------------------------------------------------------------------------
# trajectory optimisers
# ---------------------------------------------------------------------------------------------

def _adam_loop(P, grad_fn, n_iters, lr, x0, rec, swarm_kernel=False):
    """Adam on control points P (C, nxi, 2); grad_fn(P) -> grad V (C, nxi*2). The direction is
    -grad V (independent candidates) or Liu & Wang's SVGD phi* of the score (joint swarm),
    exactly as `exploration/common/adam_svgd.AdamSvgd.run`. CP 0 is hard-pinned to x0."""
    from common.adam_svgd import AdamSvgd
    from common.tsvec_svgd import PARAM_CLIP
    shape = P.shape
    Pf = P.reshape(shape[0], -1).clone()
    m, v = torch.zeros_like(Pf), torch.zeros_like(Pf)
    rec(0, Pf.view(shape))
    for it in range(n_iters):
        g = grad_fn(Pf.view(shape))
        d = AdamSvgd.svgd_direction(Pf, -g, True) if swarm_kernel else -g
        t = it + 1
        m = ADAM_B1 * m + (1 - ADAM_B1) * d
        v = ADAM_B2 * v + (1 - ADAM_B2) * d * d
        Pf = (Pf + lr * (m / (1 - ADAM_B1 ** t)) / (torch.sqrt(v / (1 - ADAM_B2 ** t)) + ADAM_EPS)).clamp(*PARAM_CLIP)
        Pf.view(shape)[:, 0, :] = x0
        rec(t, Pf.view(shape))
    return Pf.view(shape)


def solve(solver, P0, target, n_iters, device, hp=None, checkpoints=None):
    """Run one optimiser on C initial control-point sets P0 (C, NXI, 2) (independent candidates,
    or the particles of ONE swarm for svgd / tsvec) -> SolveResult with curves (C, 128, 2)."""
    if solver not in OPTIMISERS:
        raise ValueError(f'unknown optimiser {solver!r}')
    hp = hp_of(solver, hp)
    checkpoints = tuple(checkpoints) if checkpoints is not None else (0, n_iters)
    if solver.startswith('sun_'):
        return _solve_sun(solver, P0, target, n_iters, device, hp, checkpoints)

    dt = torch.float32
    P0 = np.asarray(P0, dtype=np.float64)
    nxi = P0.shape[1]
    B_np = basis(nxi, N_POINTS, DEGREE).astype(np.float32)
    B = torch.as_tensor(B_np, device=device)
    x0 = torch.as_tensor(np.asarray(target.x0), dtype=dt, device=device)
    P = torch.as_tensor(P0, dtype=dt, device=device)
    P[:, 0] = x0
    K = hp.get('K', 10)
    k_idx, Lam = k_grid_torch(K, device, dt)
    phi_k = phi_k_of(target.density, K, device, dt)
    clock = _Clock(device)
    to_curves = lambda Q: torch.einsum('ti,nid->ntd', B, Q).detach().cpu().numpy()
    rec = _Recorder(checkpoints, clock, to_curves)
    clock.start()

    if solver in ('fourier_gd', 'svgd'):
        from common.adam_svgd import AdamSvgd
        beta = hp.get('beta', 1.0)
        a = AdamSvgd(B=B_np, K=K, device=device, w_smooth=hp['w_smooth'], beta=beta,
                     smooth_order=hp['smooth_order'])
        grad_fn = lambda Q: a.grad_energy(Q, phi_k)[1]
        P = _adam_loop(P, grad_fn, n_iters, hp['lr'], x0, rec, swarm_kernel=(solver == 'svgd'))

    elif solver == 'fourier_gn':
        from common.tsvec_svgd import TsvecSvgd
        energy = TsvecSvgd(B=B_np, K=K, device=device, w_smooth=hp['w_smooth'], beta=1.0,
                           smooth_order=hp['smooth_order'])
        from .common import tp
        rec(0, P)
        P = tp._levenberg_marquardt(energy, P, phi_k, n_iters, start=x0, callback=rec)

    elif solver == 'tsvec':
        from common.tsvec_svgd import TsvecSvgd
        s = TsvecSvgd(B=B_np, K=K, device=device, w_smooth=hp['w_smooth'], beta=hp['beta'],
                      damping=hp['damping'], smooth_order=hp['smooth_order'])
        with _tsvec_kernel_length(hp['kernel_len']):
            rec(0, P)
            for it in range(n_iters):
                P, _ = s.step(P, phi_k, hp['tau'], start=x0)
                rec(it + 1, P)

    elif solver in ('kernel_erg', 'mmd'):
        metric = KernelMetric(target.density, hp['bandwidth'], device,
                              mode='density' if solver == 'kernel_erg' else 'samples',
                              n_samples=hp.get('n_samples', 1024))
        w, ws, so = hp['w_metric'], hp['w_smooth'], hp['smooth_order']

        def grad_fn(Q):
            Q = Q.detach().requires_grad_(True)
            X = torch.einsum('ti,nid->ntd', B, Q)
            V = w * metric(X) + smooth_boundary_energy(X, w_smooth=ws, smooth_order=so)
            g, = torch.autograd.grad(V.sum(), Q)
            return g.reshape(Q.shape[0], -1)
        P = _adam_loop(P, grad_fn, n_iters, hp['lr'], x0, rec)

    elif solver == 'ce':
        P = _cross_entropy(P, B, x0, phi_k, k_idx, Lam, n_iters, hp, rec)

    final = to_curves(P)
    return rec.result(final)


def _cross_entropy(P, B, x0, phi_k, k_idx, Lam, n_iters, hp, rec):
    """Cross-entropy method, one independent Gaussian (diagonal) per candidate over CPs 1..;
    returns / records the best sample found so far (elitist)."""
    from common.tsvec_svgd import PARAM_CLIP
    C, nxi, _ = P.shape
    gen = torch.Generator(device=P.device).manual_seed(0)
    mu = P.clone()
    sig = torch.full_like(P, hp['sigma0'])
    sig[:, 0] = 0.0
    energy = lambda Q: tsvec_energy(torch.einsum('ti,nid->ntd', B, Q.reshape(-1, nxi, 2)), phi_k, k_idx,
                                    Lam, w_smooth=hp['w_smooth'], smooth_order=hp['smooth_order'])[0]
    best = P.clone()
    best_E = energy(best)
    rec(0, best)
    pop, ne, a = hp['pop'], hp['elite'], hp['alpha']
    for it in range(n_iters):
        eps = torch.randn((C, pop, nxi, 2), generator=gen, device=P.device, dtype=P.dtype)
        S = (mu.unsqueeze(1) + sig.unsqueeze(1) * eps).clamp(*PARAM_CLIP)
        S[:, :, 0] = x0
        E = energy(S).view(C, pop)
        idx = torch.argsort(E, dim=1)[:, :ne]
        El = torch.gather(S, 1, idx.view(C, ne, 1, 1).expand(-1, -1, nxi, 2))
        mu = a * El.mean(1) + (1 - a) * mu
        sig = (a * El.std(1) + (1 - a) * sig).clamp(min=hp['sigma_min'])
        sig[:, 0] = 0.0
        Eb = E.gather(1, idx[:, :1]).squeeze(1)
        better = Eb < best_E
        best = torch.where(better.view(C, 1, 1), El[:, 0], best)
        best_E = torch.where(better, Eb, best_E)
        rec(it + 1, best)
    return best


def _solve_sun(solver, P0, target, n_iters, device, hp, checkpoints):
    """Sun et al.'s FM solvers simulate a point-mass trajectory (201 steps, PID-tracked from the
    init curve) and update its controls through an LQR solve. Time: a warm-up call (JIT) is
    excluded; the timed run is unrecorded; the trace comes from a separate recorded run (the
    solvers are deterministic). Per-checkpoint times are total * it / n_iters (every iteration
    costs the same)."""
    init = render(np.asarray(P0, dtype=np.float64), N_POINTS)
    init[:, 0] = target.x0
    dens = np.asarray(target.density, dtype=np.float64)
    if solver == 'sun_stein':
        from common import sun_refine as mod
        if hp['step'] != mod.STEP_SIZE:
            raise ValueError(f'sun_stein: the step size is fixed inside the jitted kernel ({mod.STEP_SIZE})')
        call = lambda n, rec: mod.run_batch(init, dens, target.x0, n, N_POINTS, record=rec, log_space='raw',
                                            smoothness_weight=hp['w_smooth'])
    else:
        from common import sun_sinkhorn as mod
        dev = device if str(device).startswith('cuda') else 'cpu'
        call = lambda n, rec: mod.run_batch(init, dens, n, N_POINTS, record=rec, log_space='raw',
                                            step=hp['step'], device=dev, smoothness_weight=hp['w_smooth'])
    call(1, False)                                         # JIT warm-up, untimed
    t0 = time.perf_counter()
    out = call(n_iters, False)
    sync(device)
    total = time.perf_counter() - t0
    final = resample_time(out['final_pos'], N_POINTS)
    cks = tuple(c for c in checkpoints if c <= n_iters)
    if cks != (0, n_iters):
        logged = call(n_iters, True)['log']                # (C, n_iters, 128, 2), entry i = after it i+1
        trace = [init if c == 0 else logged[:, c - 1] for c in cks]
    else:
        trace = [init, final]
    tt = np.array([total * c / max(n_iters, 1) for c in cks])
    return SolveResult(final=final, trace_its=cks, trace=np.stack(trace).astype(np.float32), trace_time=tt,
                       total_time=total, extra=dict(n_steps=out['final_pos'].shape[1]))


# ---------------------------------------------------------------------------------------------
# feedback controllers
# ---------------------------------------------------------------------------------------------

def _smc(target, x0, n_steps, hp):
    from ergodic_energy_torch import make_k_grid
    k_idx, Lam = make_k_grid(hp['K'])
    phi = phi_k_of(target.density, hp['K'], 'cpu', torch.float64).numpy()
    step = hp['step']
    kx, ky = np.pi * k_idx[:, 0], np.pi * k_idx[:, 1]
    x = np.asarray(x0, dtype=np.float64).copy()
    S = np.cos(kx * x[0]) * np.cos(ky * x[1])
    pts, n = [x.copy()], 1
    for _ in range(n_steps):
        sk = S - n * phi
        gx = -kx * np.sin(kx * x[0]) * np.cos(ky * x[1])
        gy = -ky * np.cos(kx * x[0]) * np.sin(ky * x[1])
        Bv = np.array([(Lam * sk * gx).sum(), (Lam * sk * gy).sum()])
        nb = np.linalg.norm(Bv)
        if nb > 1e-12 * n:
            x = np.clip(x - step * Bv / nb, 0.0, 1.0)
        S = S + np.cos(kx * x[0]) * np.cos(ky * x[1])
        n += 1
        pts.append(x.copy())
    return np.asarray(pts)


class _NeumannHelmholtz:
    """alpha Laplace(u) - beta u = -s on an R x R cell grid of [0,1]^2 with zero-flux boundary,
    solved exactly in the DCT-II basis."""

    def __init__(self, R, alpha, beta):
        h = 1.0 / R
        k = np.arange(R)
        lam = (2.0 - 2.0 * np.cos(np.pi * k / R)) / h ** 2
        self.den = alpha * (lam[:, None] + lam[None, :]) + beta
        self.zero_dc = beta == 0.0
        if self.zero_dc:
            self.den[0, 0] = 1.0

    def __call__(self, s):
        from scipy.fft import dctn, idctn
        sh = dctn(s, type=2, norm='ortho')
        uh = sh / self.den
        if self.zero_dc:
            uh[0, 0] = 0.0
        return idctn(uh, type=2, norm='ortho')


def _hedac(target, x0, n_steps, hp):
    from scipy import ndimage
    R = hp['res']
    h = 1.0 / R
    c = (np.arange(R) + 0.5) / R
    yy, xx = np.meshgrid(c, c, indexing='ij')
    d = np.asarray(target.density, dtype=np.float64)
    m = ndimage.map_coordinates(d, [yy * (d.shape[0] - 1), xx * (d.shape[1] - 1)], order=1, mode='nearest')
    m = np.clip(m, 0, None)
    m = m / (m.sum() * h * h)                                 # pdf on the cells
    solver = _NeumannHelmholtz(R, hp['alpha'], hp['beta'])
    sig = hp['sensor_sigma']
    step = hp['step']

    def footprint(p):
        gxv = np.exp(-0.5 * ((c - p[0]) / sig) ** 2)
        gyv = np.exp(-0.5 * ((c - p[1]) / sig) ** 2)
        f = np.outer(gyv, gxv)
        return f / (f.sum() * h * h)

    x = np.asarray(x0, dtype=np.float64).copy()
    cov = footprint(x)
    pts, n = [x.copy()], 1
    for _ in range(n_steps):
        e = m - cov / n
        u = solver(np.maximum(e, 0.0) ** 2)
        gy_, gx_ = np.gradient(u, h)
        q = [np.array([(x[1] - 0.5 * h) / h]), np.array([(x[0] - 0.5 * h) / h])]
        g = np.array([ndimage.map_coordinates(gx_, q, order=1, mode='nearest')[0],
                      ndimage.map_coordinates(gy_, q, order=1, mode='nearest')[0]])
        ng = np.linalg.norm(g)
        scale = np.abs(u).max() + 1e-300
        if ng > 1e-10 * scale:
            x = np.clip(x + step * g / ng, 0.0, 1.0)
        cov += footprint(x)
        n += 1
        pts.append(x.copy())
    return np.asarray(pts)


def run_feedback(name, target, x0, path_budget, hp=None):
    """Drive a feedback controller from x0 for path_budget / step time steps at constant speed
    (a stalled step still takes one time step) -> dict(poly (n+1, 2), step, time)."""
    hp = hp_of(name, hp)
    n_steps = int(round(path_budget / hp['step']))
    t0 = time.perf_counter()
    poly = _smc(target, x0, n_steps, hp) if name == 'smc' else _hedac(target, x0, n_steps, hp)
    return dict(poly=poly, step=hp['step'], time=time.perf_counter() - t0)


def feedback_prefix(poly, step, budget, n_points=N_POINTS):
    """Time-uniform (n_points, 2) curve of the first `budget / step` steps (horizon = budget)."""
    n = max(2, int(round(budget / step)) + 1)
    return resample_time(poly[:n][None], n_points)[0]
