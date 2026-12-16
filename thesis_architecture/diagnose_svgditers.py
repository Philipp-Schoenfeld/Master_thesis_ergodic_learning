#!/usr/bin/env python3
r"""
diagnose_svgditers.py
=====================
Why does training the self-supervised generator on "SVGD iterations until convergence"
(`flow_matching_runner_particles_svgditers.py`) not lower the iteration count?

Seven experiments, one per hypothesis. All of them use the setting of the training runs:
TSVEC-SVGD of the benchmarks (`svgd_iters_reward.SwarmTsvec`), swarms of 8 candidates, budget 500,
convergence level l_c = 1.1 x plateau of a deterministic reference swarm of the initial generator.
The analysis (tables and figures) is `analyze_svgditers_diagnosis.py`.

  snr       H1 noise / H2 level. 16 repeats per target under five noise conditions:
              det        fixed z, fixed cloud, sigma 0      -> solver (non)determinism
              eps        fixed z, fixed cloud, sigma 0.02   -> exploration noise only (what the
                                                               score function can attribute)
              z          random z, fixed cloud, sigma 0     -> generator input noise
              train      random z, fixed cloud, sigma 0.02  -> exactly the spread the RLOO baseline
                                                               sees inside one training step
              particles  fixed z, resampled cloud, sigma 0  -> conditioning noise between steps
            Full traces are stored, so every convergence measure can be recomputed offline, as can
            each swarm's own plateau (does it even get below the level?).
  sigma     H3 smoothing. Iterations vs exploration noise sigma in {0 .. 0.1} around the reference swarm.
  chaos     H3 chaos. Perturbations of 1e-6 .. 1e-2 on the initial control points; distance between
            the perturbed and unperturbed solver states over the iterations, and the spread of tau.
  path      H4 headroom. Inits on the straight line between the network's swarm (alpha = 0) and the
            swarm the solver converges to (alpha = 1): how close to the solution must an init be
            before the iteration count drops?
  families  H4 / H5. Different init families on the same targets: network, billiard rays (the
            benchmarks' lintsvec init), chords through the centre, random control points, and the
            network's best candidate alone (N = 1, no swarm interaction).
  grad      H6 estimator. (a) Output space: two independent Gaussian-smoothing gradient estimates per
            target (64 samples each) for several candidate rewards -> do they agree? (b) Parameter
            space: 8 independent training gradients (exactly `train_step`) vs 8 gradients of the
            original selfsup energy -> share of the gradient that is signal.
  ckpts     H7 outcome. Initial model and the trained checkpoints on the same swarms (8 seeds per
            target): iterations, initial error, how far the output moved.

Outputs `<out>/<part>.npz` and `<out>/meta.json`. Parts that already exist are skipped (--overwrite).

    python diagnose_svgditers.py                                 # all parts (cluster, ~20 min GPU)
    python diagnose_svgditers.py --parts snr,grad
    python diagnose_svgditers.py --shapes A,B,C --n_iters 30 --repeats 2 \
        --init_ckpt <small.pt> --ckpts <x.pt> --out /tmp/diag      # local smoke test
"""
import argparse
import json
import math
import os
import sys
import time
import types

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

import svgd_iters_reward as sir  # noqa: E402  (also puts exploration/ and evaluation_full_matrix/ on the path)
from flow_matching_runner_particles_selfsupervised import (  # noqa: E402
    SOLVER_T, load_shape_defs_from_db, prepare_targets)
from flow_matching_runner_particles import sample_particles  # noqa: E402
from flow_matching_particles_selfsupervised import (  # noqa: E402
    SelfSupervisedParticleGenerator, compute_selfsupervised_loss)
from flow_matching_runner_particles_svgditers import DEFAULT_INIT, train_step  # noqa: E402
from ergodic_energy_torch import ErgodicEnergy, K_DEFAULT, W_SMOOTH  # noqa: E402

PARTS = ('snr', 'sigma', 'chaos', 'path', 'families', 'grad', 'ckpts')
SNR_CONDS = ('det', 'eps', 'z', 'train', 'particles')
SIGMAS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
DELTAS = (0.0, 1e-6, 1e-4, 1e-2)
CHAOS_TS = (0, 5, 10, 20, 50, 100, 200, 300, 400, 500)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
FAMILIES = ('net', 'rays', 'chords', 'random', 'net_N1')
_CKPT_STEM = 'selfsup_svgditers_v1_D384_N8x4_T500_sig0.02_d0.1_k0.05'
DEFAULT_CKPTS = ','.join(os.path.join(_here, 'checkpoints', f'{_CKPT_STEM}{s}_final.pt')
                         for s in ('', '_kl1', '_kl1_lr3e-06_B16'))


# =====================================================================================
# Setup
# =====================================================================================

def load_generator(path, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    m = SelfSupervisedParticleGenerator(nxi=ck.get('nxi', 25), nd=2, D=ck.get('D', 384)).to(device)
    m.load_state_dict(ck['model_state_dict'])
    m.eval()
    return m, ck


@torch.no_grad()
def generate(model, particles, z, chunk=512):
    """particles (n, Np, 3), z (n, nxi, 2), one row per candidate -> (n, nxi, 2)."""
    return torch.cat([model(z[i:i + chunk], particles[i:i + chunk]) for i in range(0, z.shape[0], chunk)])


@torch.no_grad()
def solve(ctx, x0, tgt, n_iters=None, snap_ts=(), chunk=128):
    """Run SVGD on swarms x0 (n, N, nxi, 2) against targets tgt (n,).
    -> dict of numpy: trace_min / trace_mean (n, T+1) swarm min / mean error per iteration,
       e0 (n, N) per-candidate initial error, final (n, N, nxi, 2), snaps {t: (n, N, nxi, 2)}."""
    n_iters = ctx.a.n_iters if n_iters is None else n_iters
    sv, dev = ctx.solver, ctx.device
    out = dict(trace_min=[], trace_mean=[], e0=[], final=[])
    snaps = {t: [] for t in snap_ts}
    for i in range(0, x0.shape[0], chunk):
        P = x0[i:i + chunk].to(dev, torch.float32)
        phi = ctx.phi[torch.as_tensor(tgt[i:i + chunk], device=dev)]
        tmin, tmean = [], []
        for it in range(n_iters):
            if it in snaps:
                snaps[it].append(P.cpu())
            P_new, c = sv.step(P, phi)
            e = sv.error_from_coeffs(c, phi)
            if it == 0:
                out['e0'].append(e.cpu())
            tmin.append(e.min(1).values)
            tmean.append(e.mean(1))
            P = P_new
        e = sv.ergodic_error(P, phi)
        if n_iters == 0:
            out['e0'].append(e.cpu())
        tmin.append(e.min(1).values)
        tmean.append(e.mean(1))
        if n_iters in snaps:
            snaps[n_iters].append(P.cpu())
        out['trace_min'].append(torch.stack(tmin, 1).cpu())
        out['trace_mean'].append(torch.stack(tmean, 1).cpu())
        out['final'].append(P.cpu())
    res = {k: torch.cat(v).numpy().astype(np.float32) for k, v in out.items()}
    res['snaps'] = {t: torch.cat(v).numpy().astype(np.float32) for t, v in snaps.items()}
    return res


@torch.no_grad()
def init_features(ctx, x0):
    """Descriptors of the initial swarms (n, N, nxi, 2): diversity, smoothness, length, boundary."""
    feats = {k: [] for k in ('diversity', 'smooth', 'length', 'boundary')}
    for i in range(0, x0.shape[0], 256):
        X = ctx.solver.render(x0[i:i + 256].to(ctx.device, torch.float32))     # (n, N, T, 2)
        N = X.shape[1]
        d = (X.unsqueeze(1) - X.unsqueeze(2)).pow(2).sum(-1).mean(-1).sqrt()   # (n, N, N) RMS distance
        feats['diversity'].append(d.sum((1, 2)) / max(N * (N - 1), 1))
        acc = X[:, :, 2:] - 2 * X[:, :, 1:-1] + X[:, :, :-2]
        feats['smooth'].append((W_SMOOTH * acc.pow(2).sum((-1, -2))).mean(1))
        feats['length'].append((X[:, :, 1:] - X[:, :, :-1]).norm(dim=-1).sum(-1).mean(1))
        m = sir.BOUNDARY_MARGIN
        feats['boundary'].append(((X < m) | (X > 1 - m)).any(-1).float().mean((1, 2)))
    return {k: torch.cat(v).cpu().numpy() for k, v in feats.items()}


def build_context(a):
    dev = torch.device(a.device if a.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    torch.manual_seed(a.seed)
    model, ck = load_generator(a.init_ckpt, dev)
    a.n_particles = ck.get('n_particles', 256)
    shape_defs, splits = load_shape_defs_from_db()
    if a.shapes:
        names = [s.strip() for s in a.shapes.split(',') if s.strip()]
        names, dens, phi = prepare_targets(names, a.grid_res, K_DEFAULT, shape_defs=shape_defs)
        split = ['given'] * len(names)
    else:
        # the exact lists of the training runs, so the target caches of the runner are hit
        vn, vd, vp = prepare_targets(list(splits['val']), a.grid_res, K_DEFAULT, shape_defs=shape_defs)
        tn, td, tp = prepare_targets(splits['train'][:750], a.grid_res, K_DEFAULT, shape_defs=shape_defs)
        k = max(0, a.n_targets - len(vn))
        names = list(vn) + list(tn[:k])
        dens, phi = np.concatenate([vd, td[:k]]), np.concatenate([vp, tp[:k]])
        split = ['val'] * len(vn) + ['train'] * k
    ctx = types.SimpleNamespace(a=a, device=dev, model=model, names=names, split=split)
    ctx.dens = torch.tensor(dens, dtype=torch.float32, device=dev)
    ctx.phi = torch.tensor(phi, dtype=torch.float32, device=dev)
    ctx.S = len(names)
    ctx.N, ctx.nxi = a.swarm, model.nxi
    ctx.solver = sir.SwarmTsvec(sir.benchmark_basis(model.nxi), device=dev)
    ctx.gen = torch.Generator(device=dev).manual_seed(a.seed)
    ctx.particles = sample_particles(ctx.dens, torch.arange(ctx.S, device=dev), a.n_particles, dev)
    ctx.z_fixed = torch.randn(ctx.S * ctx.N, ctx.nxi, 2, device=dev, generator=ctx.gen)
    ctx.x_ref = generate(model, ctx.particles.repeat_interleave(ctx.N, 0), ctx.z_fixed).view(
        ctx.S, ctx.N, ctx.nxi, 2)

    print(f"  reference runs: {ctx.S} targets x {a.n_iters} iterations")
    ref = solve(ctx, ctx.x_ref, np.arange(ctx.S))
    ctx.ref = ref
    ctx.plateau = sir.plateau_level(ref['trace_min'])
    ctx.level = (1.0 + a.delta) * ctx.plateau
    ctx.final_ref = torch.as_tensor(ref['final'])
    tau = sir.hitting_cost(torch.as_tensor(ref['trace_min']), torch.as_tensor(ctx.level), a.n_iters,
                           kappa=0.0)['tau'].numpy()
    print(f"    tau mean {tau.mean():.1f} / median {np.median(tau):.0f}, median plateau {np.median(ctx.plateau):.3f}")
    return ctx


def randn(ctx, *shape):
    return torch.randn(*shape, device=ctx.device, generator=ctx.gen)


def net_swarms(ctx, model, z=None, particles=None, targets=None):
    """Swarms (len(targets), N, nxi, 2) from `model`; fresh z unless given (n*N, nxi, 2)."""
    targets = np.arange(ctx.S) if targets is None else np.asarray(targets)
    n = len(targets)
    z = randn(ctx, n * ctx.N, ctx.nxi, 2) if z is None else z
    p = ctx.particles[torch.as_tensor(targets, device=ctx.device)] if particles is None else particles
    return generate(model, p.repeat_interleave(ctx.N, 0), z).view(n, ctx.N, ctx.nxi, 2)


def fixed_z(ctx, targets):
    idx = torch.as_tensor(np.asarray(targets), device=ctx.device)
    return ctx.z_fixed.view(ctx.S, ctx.N, ctx.nxi, 2)[idx].reshape(-1, ctx.nxi, 2)


def save(a, part, **arrays):
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, f'{part}.npz'), **arrays)


def trace_arrays(res):
    return dict(trace_min=res['trace_min'], trace_mean=res['trace_mean'], e0=res['e0'])


# =====================================================================================
# Parts
# =====================================================================================

def part_snr(ctx):
    a, S, R = ctx.a, ctx.S, ctx.a.repeats
    x0, tgt, cond, rep = [], [], [], []
    for ci, c in enumerate(SNR_CONDS):
        for r in range(R):
            z = fixed_z(ctx, range(S)) if c in ('det', 'eps', 'particles') else None
            parts = (sample_particles(ctx.dens, torch.arange(S, device=ctx.device), a.n_particles, ctx.device)
                     if c == 'particles' else None)
            x = net_swarms(ctx, ctx.model, z=z, particles=parts)
            if c in ('eps', 'train'):
                x = x + a.sigma * randn(ctx, *x.shape)
            x0.append(x.cpu())
            tgt.append(np.arange(S))
            cond.append(np.full(S, ci))
            rep.append(np.full(S, r))
    x0 = torch.cat(x0)
    res = solve(ctx, x0, np.concatenate(tgt))
    save(a, 'snr', target=np.concatenate(tgt), cond=np.concatenate(cond), rep=np.concatenate(rep),
         cond_names=np.array(SNR_CONDS), **trace_arrays(res), **init_features(ctx, x0))


def _subset(ctx):
    return np.arange(min(ctx.a.n_sub, ctx.S))


def part_sigma(ctx):
    a, sub, R = ctx.a, _subset(ctx), ctx.a.repeats
    base = ctx.x_ref[torch.as_tensor(sub, device=ctx.device)]
    x0, tgt, sig, rep = [], [], [], []
    for s in SIGMAS:
        for r in range(R):
            x0.append((base + s * randn(ctx, *base.shape)).cpu())
            tgt.append(sub)
            sig.append(np.full(len(sub), s))
            rep.append(np.full(len(sub), r))
    x0 = torch.cat(x0)
    res = solve(ctx, x0, np.concatenate(tgt))
    save(a, 'sigma', target=np.concatenate(tgt), sigma=np.concatenate(sig), rep=np.concatenate(rep),
         **trace_arrays(res), **init_features(ctx, x0))


def part_chaos(ctx):
    a, sub, R = ctx.a, _subset(ctx), max(2, ctx.a.repeats // 2)
    base = ctx.x_ref[torch.as_tensor(sub, device=ctx.device)]
    x0, tgt, dl, rep = [], [], [], []
    for d in DELTAS:
        for r in range(R):
            x0.append((base + d * randn(ctx, *base.shape)).cpu())
            tgt.append(sub)
            dl.append(np.full(len(sub), d))
            rep.append(np.full(len(sub), r))
    x0 = torch.cat(x0)
    ts = tuple(t for t in CHAOS_TS if t <= a.n_iters)
    res = solve(ctx, x0, np.concatenate(tgt), snap_ts=ts)
    tgt, dl, rep = np.concatenate(tgt), np.concatenate(dl), np.concatenate(rep)
    # distance of every run's state to the unperturbed run (delta 0, repeat 0) of the same target
    ref_row = {t: np.flatnonzero((tgt == t) & (dl == 0.0) & (rep == 0))[0] for t in sub}
    dist = np.stack([np.sqrt(((res['snaps'][t] - res['snaps'][t][[ref_row[g] for g in tgt]]) ** 2)
                             .mean(axis=(1, 2, 3))) for t in ts], axis=1)        # (n, len(ts))
    save(a, 'chaos', target=tgt, delta=dl, rep=rep, ts=np.array(ts), dist=dist, **trace_arrays(res))


def part_path(ctx):
    a, sub, R = ctx.a, _subset(ctx), 5
    idx = torch.as_tensor(sub)
    x_start = ctx.x_ref[idx.to(ctx.device)].cpu()
    x_end = ctx.final_ref[idx]
    x0, tgt, al, rep = [], [], [], []
    for alpha in ALPHAS:
        for r in range(R):
            x = (1 - alpha) * x_start + alpha * x_end
            if r > 0:                                   # repeats 1.. : small jitter to see the spread
                x = x + 0.005 * randn(ctx, *x.shape).cpu()
            x0.append(x)
            tgt.append(sub)
            al.append(np.full(len(sub), alpha))
            rep.append(np.full(len(sub), r))
    x0 = torch.cat(x0)
    res = solve(ctx, x0, np.concatenate(tgt))
    save(a, 'path', target=np.concatenate(tgt), alpha=np.concatenate(al), rep=np.concatenate(rep),
         **trace_arrays(res), **init_features(ctx, x0))


def _fit_cps(ctx, curves):
    """Dense curves (..., T, 2) -> least-squares control points (..., nxi, 2), as BatchedTsvecSvgdTorch."""
    B = ctx.solver.B.double().cpu()
    pinv = torch.linalg.pinv(B)                         # (nxi, T)
    return torch.einsum('it,...td->...id', pinv, curves.double()).float()


def part_families(ctx):
    from init_baselines import linear_angle_path, linear_ray_path
    a, sub, R, N = ctx.a, _subset(ctx), max(2, ctx.a.repeats // 2), ctx.N
    T = ctx.solver.T
    rng = np.random.default_rng(a.seed + 7)
    x0, tgt, fam, rep = [], [], [], []
    x1, tgt1, rep1 = [], [], []
    for r in range(R):
        net = net_swarms(ctx, ctx.model, targets=sub).cpu()
        for fi, f in enumerate(FAMILIES[:-1]):
            if f == 'net':
                x = net
            elif f == 'rays':
                x = torch.stack([_fit_cps(ctx, torch.stack([
                    linear_ray_path(rng.uniform(0.1, 0.9, 2), 360.0 * i / N + rng.uniform(0, 360.0 / N),
                                    a.walk_len, T) for i in range(N)])) for _ in sub])
            elif f == 'chords':
                x = torch.stack([_fit_cps(ctx, torch.stack([
                    linear_angle_path(180.0 * i / N + rng.uniform(0, 180.0 / N), T) for i in range(N)]))
                    for _ in sub])
            else:                                       # random control points
                x = torch.as_tensor(rng.uniform(0.15, 0.85, (len(sub), N, ctx.nxi, 2)), dtype=torch.float32)
            x0.append(x)
            tgt.append(sub)
            fam.append(np.full(len(sub), fi))
            rep.append(np.full(len(sub), r))
        # the network's best candidate (lowest initial error) on its own: no swarm interaction
        e = ctx.solver.ergodic_error(net.to(ctx.device), ctx.phi[torch.as_tensor(sub, device=ctx.device)])
        best = e.argmin(1).cpu()
        x1.append(net[torch.arange(len(sub)), best].unsqueeze(1))
        tgt1.append(sub)
        rep1.append(np.full(len(sub), r))
    x0 = torch.cat(x0)
    res = solve(ctx, x0, np.concatenate(tgt))
    x1 = torch.cat(x1)
    res1 = solve(ctx, x1, np.concatenate(tgt1))
    save(a, 'families', target=np.concatenate(tgt), family=np.concatenate(fam), rep=np.concatenate(rep),
         family_names=np.array(FAMILIES), **trace_arrays(res), **init_features(ctx, x0),
         n1_target=np.concatenate(tgt1), n1_rep=np.concatenate(rep1),
         n1_trace_min=res1['trace_min'], n1_e0=res1['e0'])


def part_grad(ctx):
    a = ctx.a
    # (a) output space: Gaussian-smoothing gradient estimates around the reference swarm
    sub = np.arange(min(a.n_grad_targets, ctx.S))
    n = 2 * a.n_es
    base = ctx.x_ref[torch.as_tensor(sub, device=ctx.device)]
    eps = randn(ctx, len(sub), n, *base.shape[1:])                       # (S, n, N, nxi, 2)
    x0 = (base.unsqueeze(1) + a.sigma * eps).reshape(-1, *base.shape[1:]).cpu()
    tgt = np.repeat(sub, n)
    res = solve(ctx, x0, tgt)
    # reference directions at the reference swarm: steepest descent of the summed initial error,
    # and the direction to the swarm the solver converges to
    xb = base.clone().requires_grad_(True)
    e = ctx.solver.ergodic_error(xb, ctx.phi[torch.as_tensor(sub, device=ctx.device)]).sum()
    d_energy = -torch.autograd.grad(e, xb)[0]
    d_conv = ctx.final_ref[torch.as_tensor(sub)] - base.cpu()

    # (b) parameter space: training gradients vs selfsup-energy gradients on one fixed batch
    model, _ = load_generator(a.init_ckpt, ctx.device)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    targs = types.SimpleNamespace(n_swarms=4, swarm=ctx.N, n_particles=a.n_particles, sample_mode='uniform',
                                  sigma=a.sigma, level_mode='reference', n_iters=a.n_iters, kappa=0.05,
                                  band=3.0, delta=a.delta, censor_weight=1.0)
    idx = torch.arange(min(8, ctx.S), device=ctx.device)
    levels_t = torch.as_tensor(ctx.level, dtype=torch.float32, device=ctx.device)
    from bsplinax.bspline import BsplineBasisClamped
    Bt = np.array(BsplineBasisClamped(degree=5, num_control_points=ctx.nxi, num_phase_points=SOLVER_T,
                                      compute_derivatives=False).B)
    energy = ErgodicEnergy(K=K_DEFAULT, basis=torch.from_numpy(Bt).float()).to(ctx.device)

    def flat_grad():
        # parameters outside the forward path (FiLM projections, no time input) have no grad -> zeros
        return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                          for p in params]).to(torch.bfloat16).cpu()   # bf16: fp32 exponent range; CPU: frees the GPU

    grads = {'pg': [], 'energy': []}
    costs = []
    for m in range(a.n_grad_estimates):
        model.zero_grad(set_to_none=True)
        loss, log = train_step(model, None, None, ctx.solver, ctx.dens, ctx.phi, levels_t, idx, targs, ctx.device)
        loss.backward()
        grads['pg'].append(flat_grad())
        costs.append(log['train/cost'])
        model.zero_grad(set_to_none=True)
        parts = sample_particles(ctx.dens, idx, a.n_particles, ctx.device)
        loss_e, _ = compute_selfsupervised_loss(model, parts, ctx.phi[idx], energy, n_candidates=8)
        loss_e.backward()
        grads['energy'].append(flat_grad())
    gram = {}
    for k, gl in grads.items():
        M = len(gl)
        G = torch.zeros(M, M, dtype=torch.float64)
        for i in range(M):
            for j in range(i, M):
                G[i, j] = G[j, i] = torch.dot(gl[i].float(), gl[j].float()).double().cpu()
        gram[k] = G.numpy()
    mean_pg = sum(g.float() for g in grads['pg']) / len(grads['pg'])
    mean_en = sum(g.float() for g in grads['energy']) / len(grads['energy'])
    cos_means = float(torch.dot(mean_pg, mean_en) / (mean_pg.norm() * mean_en.norm() + 1e-30))
    save(a, 'grad', target=tgt, eps=eps.reshape(len(sub), n, -1).cpu().numpy().astype(np.float32),
         d_energy=d_energy.reshape(len(sub), -1).cpu().numpy(), d_conv=d_conv.reshape(len(sub), -1).numpy(),
         sub=sub, **trace_arrays(res), gram_pg=gram['pg'], gram_energy=gram['energy'],
         cos_mean_pg_energy=np.array(cos_means), pg_costs=np.array(costs))


def part_ckpts(ctx):
    a, R = ctx.a, max(2, ctx.a.repeats // 2)
    paths = [a.init_ckpt] + [p for p in a.ckpts.split(',') if p and os.path.isfile(p)]
    missing = [p for p in a.ckpts.split(',') if p and not os.path.isfile(p)]
    if missing:
        print(f"  [!] skipping missing checkpoints: {missing}")
    models = [ctx.model] + [load_generator(p, ctx.device)[0] for p in paths[1:]]
    x0, tgt, mid, rep, disp = [], [], [], [], []
    for r in range(R):
        z = randn(ctx, ctx.S * ctx.N, ctx.nxi, 2)
        x_init = net_swarms(ctx, ctx.model, z=z)
        for mi, m in enumerate(models):
            x = x_init if mi == 0 else net_swarms(ctx, m, z=z)
            x0.append(x.cpu())
            disp.append((x - x_init).pow(2).sum(-1).mean((1, 2)).sqrt().cpu().numpy())
            tgt.append(np.arange(ctx.S))
            mid.append(np.full(ctx.S, mi))
            rep.append(np.full(ctx.S, r))
    x0 = torch.cat(x0)
    res = solve(ctx, x0, np.concatenate(tgt))
    save(a, 'ckpts', target=np.concatenate(tgt), model=np.concatenate(mid), rep=np.concatenate(rep),
         model_names=np.array([os.path.basename(p) for p in paths]), disp=np.concatenate(disp),
         **trace_arrays(res), **init_features(ctx, x0))


# =====================================================================================

def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                description=__doc__.split('\n\n')[0])
    p.add_argument('--parts', type=str, default=','.join(PARTS))
    p.add_argument('--out', type=str, default=os.path.join(_here, 'results', 'svgditers_diagnosis'))
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--init_ckpt', type=str, default=DEFAULT_INIT)
    p.add_argument('--ckpts', type=str, default=DEFAULT_CKPTS, help='Trained checkpoints (comma-separated).')
    p.add_argument('--shapes', type=str, default=None, help='Explicit shapes instead of val + train split.')
    p.add_argument('--n_targets', type=int, default=64, help='25 val shapes + the first train shapes.')
    p.add_argument('--n_sub', type=int, default=32, help='Targets of sigma / chaos / path / families.')
    p.add_argument('--n_grad_targets', type=int, default=16)
    p.add_argument('--n_es', type=int, default=64, help='Samples per half of the output-space gradient.')
    p.add_argument('--n_grad_estimates', type=int, default=8)
    p.add_argument('--repeats', type=int, default=16)
    p.add_argument('--n_iters', type=int, default=500)
    p.add_argument('--swarm', type=int, default=8)
    p.add_argument('--sigma', type=float, default=0.02)
    p.add_argument('--delta', type=float, default=0.1)
    p.add_argument('--walk_len', type=float, default=6.1, help='Ray length (benchmark value).')
    p.add_argument('--grid_res', type=int, default=128)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', type=str, default=None)
    a = p.parse_args()
    parts = [s for s in a.parts.split(',') if s]
    bad = set(parts) - set(PARTS)
    if bad:
        raise SystemExit(f'unknown parts {bad}; known: {PARTS}')
    todo = [s for s in parts if a.overwrite or not os.path.isfile(os.path.join(a.out, f'{s}.npz'))]
    if not todo:
        print('  all requested parts exist (use --overwrite)')
        return 0

    t0 = time.perf_counter()
    ctx = build_context(a)
    os.makedirs(a.out, exist_ok=True)
    meta = dict(names=ctx.names, split=ctx.split, plateau=ctx.plateau.tolist(), level=ctx.level.tolist(),
                n_iters=a.n_iters, swarm=a.swarm, sigma=a.sigma, delta=a.delta, init_ckpt=os.path.basename(a.init_ckpt),
                ckpts=a.ckpts, device=str(ctx.device),
                gpu=torch.cuda.get_device_name(0) if ctx.device.type == 'cuda' else 'cpu')
    with open(os.path.join(a.out, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    save(a, 'reference', trace_min=ctx.ref['trace_min'], trace_mean=ctx.ref['trace_mean'], e0=ctx.ref['e0'],
         plateau=ctx.plateau, level=ctx.level)
    for part in todo:
        t1 = time.perf_counter()
        print(f"  part {part} ...", flush=True)
        globals()[f'part_{part}'](ctx)
        print(f"    done in {time.perf_counter() - t1:.0f}s", flush=True)
    print(f"  all done in {(time.perf_counter() - t0) / 60:.1f} min -> {a.out}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
