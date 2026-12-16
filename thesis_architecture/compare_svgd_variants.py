#!/usr/bin/env python3
r"""
compare_svgd_variants.py
========================
Is another SVGD variant better suited than the benchmark TSVEC as the solver whose iteration count
trains the generator (`flow_matching_runner_particles_svgditers.py`)?

`diagnose_svgditers.py` found five reasons why "iterations until TSVEC converges" is not a usable
reward (see Kontext/2026-12-08_selfsup_svgd_iters_objective.md): the swarm-min error falls, RISES
again while the kernel repulsion unfolds the nearly collapsed swarm, and only then creeps down; the
level sits on that flat tail; the reward noise is as large as the differences between targets; small
init differences are amplified ~100x; and no gradient estimate agrees with an independent one.
`tsvec_svgd.py` documents the same rise for temperature beta = 1 (the benchmark setting): near a good
solution p ~ exp(-V) is nearly flat and the repulsion wins. This script repeats the decisive
experiments for several update rules on the SAME energy, the SAME error metric and the SAME inits.

Variants (all on B-spline control points, energy V = TsvecSvgd's ergodic 600 / smoothness 15 /
boundary 30, times beta; reported error = the unscaled benchmark metric; no start pin, as in training):

  tsvec       TSVEC, beta 1, fixed per-timestep kernel 0.05, tau 0.1   (the benchmark = training reward)
  tsvec_b10   same, beta 10                                             (colder posterior)
  tsvec_b100  same, beta 100                                            (the project's cold setting)
  tsvec_med   TSVEC, beta 1, median-heuristic bandwidth instead of 0.05 (kernel scale follows the swarm)
  gn          the same damped Gauss-Newton step per particle, no kernel (N independent candidates;
              beta cancels)
  sves        Adam-SVGD (Liu & Wang direction, median heuristic; Lee 2024 SVES), beta 100, lr 2e-3
  adam        Adam on each particle, no kernel (independent first-order candidates), lr 2e-3
  sun         Sun et al.'s FM-Stein (`common.sun_refine.run_batch`, the data generator's kernel;
              independent candidates, point-mass dynamics, JAX)

Experiments (priority order; each variant gets a wall-clock budget, experiments that would exceed
it are skipped and listed in the output):

  ref       network swarms (fixed z), all targets, 2 x budget iterations -> own plateau and level
            (1.1 x plateau over the first `n_iters`), trace shape, and whether a real plateau exists
            (drop between n_iters and 2 n_iters)
  grad      two independent Gaussian-smoothing gradient estimates (2 x n_es perturbations, sigma) per
            target around the reference swarm -> do they agree? (decisive for any learned objective)
  noise     repeats under eps (fixed z + sigma), z (fresh z), train (fresh z + sigma) -> reward noise
  families  network (fresh z), billiard rays, random control points -> does a better init pay off?
  path      inits on the line from the network swarm to the variant's OWN converged swarm
  chaos     perturbations 1e-4 / 1e-2 of the reference swarm -> spread of tau, amplification

    python compare_svgd_variants.py                                 # cluster, all variants
    python compare_svgd_variants.py --variants tsvec,tsvec_b100,gn
    python compare_svgd_variants.py --shapes A,B,C --n_iters 20 --repeats 2 --n_es 4 \
        --init_ckpt <small.pt> --out /tmp/cmp                       # local smoke test

Outputs `<out>/<variant>.npz` (skipped if present, --overwrite), `<out>/common.npz`, `<out>/meta.json`.
Analysis: `analyze_svgd_variants.py`.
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

import svgd_iters_reward as sir  # noqa: E402
import diagnose_svgditers as dg  # noqa: E402

VARIANTS = {
    'tsvec': dict(kind='tsvec', beta=1.0, kernel='fixed', label='TSVEC beta 1 (benchmark)'),
    'tsvec_b10': dict(kind='tsvec', beta=10.0, kernel='fixed', label='TSVEC beta 10'),
    'tsvec_b100': dict(kind='tsvec', beta=100.0, kernel='fixed', label='TSVEC beta 100'),
    'tsvec_med': dict(kind='tsvec', beta=1.0, kernel='median', label='TSVEC median bandwidth'),
    'gn': dict(kind='tsvec', beta=1.0, kernel='none', label='Gauss-Newton, no swarm'),
    'sves': dict(kind='adam', beta=100.0, kernel='median', lr=2e-3, label='Adam-SVGD (SVES) beta 100'),
    'adam': dict(kind='adam', beta=100.0, kernel='none', lr=2e-3, label='Adam, no swarm'),
    'sun': dict(kind='sun', label='Sun FM-Stein'),
}
EXPERIMENTS = ('ref', 'grad', 'noise', 'families', 'path', 'chaos')
NOISE_CONDS = ('eps', 'z', 'train')
CHAOS_DELTAS = (1e-4, 1e-2)
PATH_ALPHAS = (0.0, 0.5, 0.9)
FAMILIES = ('net', 'rays', 'random')
CHUNK = {'tsvec': 256, 'adam': 512, 'sun': 64}


# =====================================================================================
# Update rules (batched over S independent swarms of N particles)
# =====================================================================================

def energy_terms(sv, P, phi, need_H=True):
    """`SwarmTsvec.step` up to the Gauss-Newton system: -> X, c (S,N,M), score (S,N,D), H (S,N,D,D)."""
    S, N, nxi, _ = P.shape
    D, T, B = sv.D, sv.T, sv.B
    X = torch.einsum('ti,snid->sntd', B, P)
    p = P.reshape(S, N, D)
    k0 = sv.k_idx[:, 0].view(1, 1, -1, 1)
    k1 = sv.k_idx[:, 1].view(1, 1, -1, 1)
    argx = math.pi * k0 * X[..., 0].unsqueeze(2)
    argy = math.pi * k1 * X[..., 1].unsqueeze(2)
    cx, sx = torch.cos(argx), torch.sin(argx)
    cy, sy = torch.cos(argy), torch.sin(argy)
    c = (cx * cy).mean(dim=-1)
    r_e = sv.sqrt_we * (c - phi.unsqueeze(1))
    dcx = (-math.pi / T) * k0 * sx * cy
    dcy = (-math.pi / T) * k1 * cx * sy
    J_e = torch.stack([dcx @ B, dcy @ B], dim=-1)
    J_e = (sv.sqrt_we.view(1, 1, -1, 1, 1) * J_e).reshape(S, N, -1, D)
    lo = torch.clamp(sv.margin - X, min=0.0)
    hi = torch.clamp(X - (1.0 - sv.margin), min=0.0)
    g_b = torch.einsum('ti,sntd->snid', B, sv.w_boundary * (hi - lo)).reshape(S, N, D)
    score = -(p @ sv.H_s + torch.einsum('snmd,snm->snd', J_e, r_e) + g_b)
    if not need_H:
        return X, c, score, None
    active = ((sv.margin - X) > 0) | ((X - (1.0 - sv.margin)) > 0)
    G_b = torch.einsum('sntd,ti,tj->sndij', sv.w_boundary * active.to(X.dtype), B, B)
    H_b = torch.zeros(S, N, nxi, 2, nxi, 2, device=X.device, dtype=X.dtype)
    H_b[:, :, :, 0, :, 0] = G_b[:, :, 0]
    H_b[:, :, :, 1, :, 1] = G_b[:, :, 1]
    H = sv.H_s + J_e.transpose(-1, -2) @ J_e + H_b.reshape(S, N, D, D)
    return X, c, score, H


def _lower_median(m):
    """torch.median semantics (lower middle value) along the last dim."""
    return m.sort(-1).values[..., (m.shape[-1] - 1) // 2]


def tsvec_kernel(X, B, mode, length=None):
    """Per-timestep RBF kernel averaged over t (TsvecSvgd._kernel_and_grad), per swarm.
    mode 'fixed': bandwidth `length`; 'median': median over pairs of the time-mean squared distance
    / log(N + 1) (Liu & Wang's heuristic on this kernel). -> k (S,N,N), g (S,N_i,N_j,D)."""
    S, N, T, _ = X.shape
    diff = X.unsqueeze(2) - X.unsqueeze(1)                                  # [s,i,j] = X_i - X_j
    d2 = (diff ** 2).sum(-1)                                                # (S,N,N,T)
    if mode == 'fixed':
        h = torch.full((S, 1, 1, 1), float(length), device=X.device, dtype=X.dtype)
    else:
        iu = torch.triu_indices(N, N, 1, device=X.device)
        med = _lower_median(d2.mean(-1)[:, iu[0], iu[1]])
        h = (med / math.log(N + 1.0)).clamp(min=1e-8).view(S, 1, 1, 1)
    w = torch.exp(-d2 / h)
    k = w.mean(-1)
    dk = (-2.0 / (h.unsqueeze(-1) * T)) * w.unsqueeze(-1) * diff
    g = torch.einsum('sijtd,tp->sijpd', dk, B).reshape(S, N, N, -1)
    return k, g


def tsvec_step(sv, P, phi, kernel, length=None):
    """Preconditioned SVGD (TSVEC Eq. 21 with 1/N and relative LM damping); kernel 'none' = the same
    damped Gauss-Newton step for every particle on its own."""
    S, N, nxi, _ = P.shape
    X, c, score, H = energy_terms(sv, P, phi, need_H=True)
    if kernel == 'none':
        rhs, lhs = score, H
    else:
        k, g = tsvec_kernel(X, sv.B, kernel, length)
        rhs = (torch.einsum('sij,sid->sjd', k, score) + g.sum(dim=1)) / N
        lhs = (torch.einsum('sij,siab->sjab', k ** 2, H) + torch.einsum('sija,sijb->sjab', g, g)) / N
    diag_mean = lhs.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
    lhs = lhs + (sv.damping * diag_mean + 1e-8) * sv.eye_D
    alpha = torch.linalg.solve(lhs, rhs.unsqueeze(-1)).squeeze(-1)
    P_new = (P.reshape(S, N, -1) + sv.tau * alpha).clamp(*sir.PARAM_CLIP).reshape(S, N, nxi, 2)
    return P_new, c


ADAM_B1, ADAM_B2, ADAM_EPS = 0.9, 0.999, 1e-8


def adam_step(sv, P, phi, state, kernel, lr):
    """Adam on the SVGD direction (`AdamSvgd.svgd_direction`, median heuristic on the flattened
    control points) or on the plain score (kernel 'none'); `state` holds t, m, v."""
    S, N, nxi, _ = P.shape
    _, c, score, _ = energy_terms(sv, P, phi, need_H=False)
    pf = P.reshape(S, N, -1)
    if kernel == 'median' and N > 1:
        sq = torch.cdist(pf, pf) ** 2
        iu = torch.triu_indices(N, N, 1, device=P.device)
        h = (_lower_median(sq[:, iu[0], iu[1]]) / math.log(N + 1.0)).clamp(min=1e-8).view(S, 1, 1)
        Kx = torch.exp(-sq / h)
        rep = (2.0 / h) * (Kx.sum(-1, keepdim=True) * pf - Kx @ pf)
        d = (Kx @ score + rep) / N
    else:
        d = score
    if not state:
        state.update(t=0, m=torch.zeros_like(pf), v=torch.zeros_like(pf))
    state['t'] += 1
    t = state['t']
    state['m'] = ADAM_B1 * state['m'] + (1 - ADAM_B1) * d
    state['v'] = ADAM_B2 * state['v'] + (1 - ADAM_B2) * d * d
    upd = (state['m'] / (1 - ADAM_B1 ** t)) / (torch.sqrt(state['v'] / (1 - ADAM_B2 ** t)) + ADAM_EPS)
    return (pf + lr * upd).clamp(*sir.PARAM_CLIP).reshape(S, N, nxi, 2), c


def coeffs_separable(sv, X):
    """(..., T, 2) -> (..., M), same values as sv._coeffs without the (M, T) intermediate."""
    K = int(sv.k_idx.max().item()) + 1
    k = torch.arange(K, device=X.device, dtype=X.dtype).view(K, 1)
    cx = torch.cos(math.pi * k * X[..., 0].unsqueeze(-2))                   # (..., K, T)
    cy = torch.cos(math.pi * k * X[..., 1].unsqueeze(-2))
    C2 = torch.einsum('...at,...bt->...ab', cx, cy) / X.shape[-2]
    return C2[..., sv.k_idx[:, 0].long(), sv.k_idx[:, 1].long()]


# =====================================================================================
# Runner: one variant on a set of swarms
# =====================================================================================

class Variant:
    def __init__(self, name, ctx):
        self.name, self.cfg, self.ctx = name, VARIANTS[name], ctx
        beta = self.cfg.get('beta', 1.0)
        # reported error: w_ergodic_metric is never beta-scaled, so every variant reports the same metric
        self.sv = sir.SwarmTsvec(sir.benchmark_basis(ctx.nxi), device=ctx.device, beta=beta)

    @torch.no_grad()
    def run(self, x0, tgt, n_iters, snap=None):
        """x0 (n, N, nxi, 2) CPU, tgt (n,) -> dict(trace_min (n, n_iters+1), e0 (n, N), final (n, N, nxi, 2),
        and snap (n, N, nxi, 2) = the state after `snap` iterations if requested)."""
        if self.cfg['kind'] == 'sun':
            return self._run_sun(x0, tgt, n_iters, snap)
        sv, dev, kind = self.sv, self.ctx.device, self.cfg['kind']
        out = dict(trace_min=[], e0=[], final=[], snap=[])
        ch = CHUNK[kind]
        for i in range(0, x0.shape[0], ch):
            P = x0[i:i + ch].to(dev, torch.float32)
            phi = self.ctx.phi[torch.as_tensor(np.asarray(tgt[i:i + ch]), device=dev)]
            state, tmin = {}, []
            for it in range(n_iters):
                if it == snap:
                    out['snap'].append(P.cpu())
                if kind == 'tsvec':
                    P_new, c = tsvec_step(sv, P, phi, self.cfg['kernel'], sir.KERNEL_LENGTH)
                else:
                    P_new, c = adam_step(sv, P, phi, state, self.cfg['kernel'], self.cfg['lr'])
                e = sv.error_from_coeffs(c, phi)
                if it == 0:
                    out['e0'].append(e.cpu())
                tmin.append(e.min(1).values)
                P = P_new
            e = sv.ergodic_error(P, phi)
            if n_iters == 0:
                out['e0'].append(e.cpu())
            if snap == n_iters:
                out['snap'].append(P.cpu())
            tmin.append(e.min(1).values)
            out['trace_min'].append(torch.stack(tmin, 1).cpu())
            out['final'].append(P.cpu())
        return {k: torch.cat(v).numpy().astype(np.float32) for k, v in out.items() if v}

    def _run_sun(self, x0, tgt, n_iters, snap=None):
        """Sun FM-Stein per candidate; the trajectory after every iteration is logged as 128 raw
        positions (linear resampling of the 201 simulated states) and scored with the same metric.
        `final` = least-squares control points of the final positions (for the path experiment)."""
        from common.sun_refine import run_batch
        sv, dev, ctx = self.sv, self.ctx.device, self.ctx
        n, N = x0.shape[:2]
        T = sv.T
        dens = ctx.dens.cpu().numpy()
        pinv = torch.linalg.pinv(sv.B.double().cpu()).float()                   # (nxi, T)
        out = dict(trace_min=[], e0=[], final=[], snap=[])
        ch = CHUNK['sun']
        for i in range(0, n, ch):
            xs = x0[i:i + ch]
            m = xs.shape[0]
            pad = ch - m                                                       # fixed shape -> one jit
            if pad:
                xs = torch.cat([xs, xs[-1:].expand(pad, -1, -1, -1)])
            tg = np.asarray(tgt[i:i + ch])
            tg = np.concatenate([tg, np.full(pad, tg[-1])])
            curves = sv.render(xs.to(dev, torch.float32)).cpu().numpy().reshape(ch * N, T, 2)
            o = run_batch(curves, dens[np.repeat(tg, N)], None, int(n_iters), T, record=True, log_space='raw')
            pos = np.concatenate([np.asarray(o['init_cps'])[:, None], np.asarray(o['log'])], axis=1)
            phi = ctx.phi[torch.as_tensor(np.repeat(tg, N), device=dev)]
            err = []
            for j in range(0, pos.shape[1], 25):                               # iteration slices
                X = torch.as_tensor(pos[:, j:j + 25], device=dev, dtype=torch.float32)  # (C, L, T, 2)
                c = coeffs_separable(sv, X)
                err.append(0.5 * sv.w_ergodic_metric * (sv.Lambda * (c - phi.unsqueeze(1)) ** 2).sum(-1))
            err = torch.cat(err, 1).view(ch, N, -1)[:m]                         # (m, N, L)
            out['trace_min'].append(err.min(1).values.cpu())
            out['e0'].append(err[:, :, 0].cpu())
            for key, j in (('final', -1), ('snap', snap)):
                if j is None:
                    continue
                fin = torch.as_tensor(pos[:, j], dtype=torch.float32)            # (C, T, 2)
                out[key].append(torch.einsum('it,ctd->cid', pinv, fin).view(ch, N, -1, 2)[:m])
        return {k: torch.cat(v).numpy().astype(np.float32) for k, v in out.items() if v}


# =====================================================================================
# Inits (built once, identical for every variant)
# =====================================================================================

def build_inits(ctx, a):
    S, N, R = ctx.S, ctx.N, a.repeats
    sub = np.arange(min(a.n_sub, S))
    gsub = np.arange(min(a.n_grad_targets, S))
    ini = {}
    # noise: same construction as diagnose_svgditers.part_snr
    x, tgt, cond = [], [], []
    for ci, c in enumerate(NOISE_CONDS):
        for _ in range(R):
            z = dg.fixed_z(ctx, range(S)) if c == 'eps' else None
            xx = dg.net_swarms(ctx, ctx.model, z=z)
            if c in ('eps', 'train'):
                xx = xx + a.sigma * dg.randn(ctx, *xx.shape)
            x.append(xx.cpu())
            tgt.append(np.arange(S))
            cond.append(np.full(S, ci))
    ini['noise'] = dict(x0=torch.cat(x), target=np.concatenate(tgt), cond=np.concatenate(cond))
    # grad: 2 x n_es Gaussian perturbations around the reference swarm
    n = 2 * a.n_es
    base = ctx.x_ref[torch.as_tensor(gsub, device=ctx.device)]
    eps = dg.randn(ctx, len(gsub), n, *base.shape[1:])
    ini['grad'] = dict(x0=(base.unsqueeze(1) + a.sigma * eps).reshape(-1, *base.shape[1:]).cpu(),
                       target=np.repeat(gsub, n), eps=eps.reshape(len(gsub), n, -1).cpu().numpy())
    # families: network with fresh z, billiard rays (benchmark lintsvec init), random control points
    from init_baselines import linear_ray_path
    rng = np.random.default_rng(a.seed + 7)
    T = ctx.solver.T
    x, tgt, fam = [], [], []
    for _ in range(max(2, R // 2)):
        for fi, f in enumerate(FAMILIES):
            if f == 'net':
                xx = dg.net_swarms(ctx, ctx.model, targets=sub).cpu()
            elif f == 'rays':
                xx = torch.stack([dg._fit_cps(ctx, torch.stack([
                    linear_ray_path(rng.uniform(0.1, 0.9, 2), 360.0 * i / N + rng.uniform(0, 360.0 / N),
                                    a.walk_len, T) for i in range(N)])) for _ in sub])
            else:
                xx = torch.as_tensor(rng.uniform(0.15, 0.85, (len(sub), N, ctx.nxi, 2)), dtype=torch.float32)
            x.append(xx)
            tgt.append(sub)
            fam.append(np.full(len(sub), fi))
    ini['families'] = dict(x0=torch.cat(x), target=np.concatenate(tgt), family=np.concatenate(fam))
    # chaos: tiny perturbations of the reference swarm
    base = ctx.x_ref[torch.as_tensor(sub, device=ctx.device)]
    x, tgt, dl = [], [], []
    for d in CHAOS_DELTAS:
        for _ in range(max(2, R // 2)):
            x.append((base + d * dg.randn(ctx, *base.shape)).cpu())
            tgt.append(sub)
            dl.append(np.full(len(sub), d))
    ini['chaos'] = dict(x0=torch.cat(x), target=np.concatenate(tgt), delta=np.concatenate(dl))
    # path: jitter for repeats 1, 2 (the line itself depends on each variant's converged swarm)
    ini['path_jitter'] = 0.005 * dg.randn(ctx, 2, len(sub), N, ctx.nxi, 2).cpu()
    return ini, sub, gsub


def path_inits(ctx, ini, sub, final_ref):
    start = ctx.x_ref[torch.as_tensor(sub, device=ctx.x_ref.device)].cpu()
    end = torch.as_tensor(final_ref[sub])
    x, tgt, al, rep = [], [], [], []
    for alpha in PATH_ALPHAS:
        for r in range(3):
            xx = (1 - alpha) * start + alpha * end
            if r > 0:
                xx = xx + ini['path_jitter'][r - 1]
            x.append(xx)
            tgt.append(sub)
            al.append(np.full(len(sub), alpha))
            rep.append(np.full(len(sub), r))
    return dict(x0=torch.cat(x), target=np.concatenate(tgt), alpha=np.concatenate(al), rep=np.concatenate(rep))


INIT_KEYS = ('shapes', 'n_targets', 'n_sub', 'n_grad_targets', 'n_es', 'repeats', 'swarm', 'sigma',
             'walk_len', 'grid_res', 'seed', 'init_ckpt')


def load_or_build_inits(a):
    """The inits are built once (generator on the first job's device) and saved to <out>/inits.pt, so
    that a later job on another device (Sun FM-Stein runs on the CPU) solves exactly the same swarms."""
    path = os.path.join(a.out, 'inits.pt')
    dev = torch.device(a.device if a.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    want = {k: getattr(a, k) for k in INIT_KEYS}
    want['init_ckpt'] = os.path.basename(want['init_ckpt'])
    if os.path.isfile(path):
        blob = torch.load(path, map_location='cpu', weights_only=False)
        if blob['args'] != want:
            raise SystemExit(f'{path} was built with {blob["args"]}, requested {want}: use another --out')
        ctx = types.SimpleNamespace(a=a, device=dev, names=blob['names'], split=blob['split'],
                                    dens=blob['dens'].to(dev), phi=blob['phi'].to(dev), x_ref=blob['x_ref'].to(dev))
        ctx.S, ctx.N, ctx.nxi = len(ctx.names), a.swarm, blob['x_ref'].shape[2]
        print(f'  inits loaded from {path}')
        return ctx, blob['ini'], blob['sub'], blob['gsub']
    ctx = dg.build_context(a)              # generator, targets, fixed z, reference swarm x_ref
    ini, sub, gsub = build_inits(ctx, a)
    torch.save(dict(args=want, names=ctx.names, split=ctx.split, dens=ctx.dens.cpu(), phi=ctx.phi.cpu(),
                    x_ref=ctx.x_ref.cpu(), ini=ini, sub=sub, gsub=gsub), path)
    np.savez_compressed(os.path.join(a.out, 'common.npz'), grad_eps=ini['grad']['eps'], sub=sub, gsub=gsub)
    print(f'  inits saved to {path}')
    return ctx, ini, sub, gsub


# =====================================================================================

def run_variant(name, ctx, ini, sub, a):
    var = Variant(name, ctx)
    T = a.n_iters
    res, skipped, timing = {}, [], {}
    t_start = time.perf_counter()
    budget = 60.0 * a.minutes_per_variant

    def timed(x0, tgt, n_iters, snap=None):
        if ctx.device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = var.run(x0, tgt, n_iters, snap)
        if ctx.device.type == 'cuda':
            torch.cuda.synchronize()
        return r, time.perf_counter() - t0

    # ref first: it sets the level, the converged swarm and the cost rate
    r, dt = timed(ctx.x_ref.cpu(), np.arange(ctx.S), 2 * T, snap=T)
    rate = dt / (ctx.S * 2 * T)                                       # seconds per swarm-iteration
    timing['ref'] = dt
    plateau = sir.plateau_level(r['trace_min'][:, :T + 1])
    res.update(ref_trace=r['trace_min'], ref_e0=r['e0'], plateau=plateau, level=(1 + a.delta) * plateau)
    final_ref = r['snap']                                             # converged swarm after n_iters
    print(f"  [{name}] ref: {timing['ref']:.0f}s  rate {rate * 1e3:.3f} ms/swarm-it  "
          f"median plateau {np.median(plateau):.3f}", flush=True)

    for ex in EXPERIMENTS[1:]:
        spec = path_inits(ctx, ini, sub, final_ref) if ex == 'path' else ini[ex]
        est = rate * spec['x0'].shape[0] * T
        used = time.perf_counter() - t_start
        if used + est > budget:
            skipped.append(ex)
            print(f"  [{name}] skip {ex}: estimated {est / 60:.1f} min, {used / 60:.1f} of "
                  f"{budget / 60:.0f} min used", flush=True)
            continue
        r, dt = timed(spec['x0'], spec['target'], T)
        timing[ex] = dt
        res[f'{ex}_trace'] = r['trace_min']
        res[f'{ex}_e0'] = r['e0']
        for k, v in spec.items():
            if k not in ('x0', 'eps'):
                res[f'{ex}_{k}'] = v
        if ex == 'chaos':
            ref_fin = final_ref[spec['target']]
            res['chaos_dist'] = np.sqrt(((r['final'] - ref_fin) ** 2).mean(axis=(1, 2, 3)))
        if ex == 'families':
            X = var.sv.render(spec['x0'].to(ctx.device, torch.float32))
            d = (X.unsqueeze(1) - X.unsqueeze(2)).pow(2).sum(-1).mean(-1).sqrt()
            Nn = X.shape[1]
            res['families_diversity'] = (d.sum((1, 2)) / max(Nn * (Nn - 1), 1)).cpu().numpy()
        print(f"  [{name}] {ex}: {spec['x0'].shape[0]} swarms in {dt:.0f}s", flush=True)
    res['rate'] = np.array(rate)
    res['skipped'] = np.array(skipped, dtype='U16')
    res['timing'] = np.array(json.dumps(timing))
    np.savez_compressed(os.path.join(a.out, f'{name}.npz'), **res)
    print(f"  [{name}] done in {(time.perf_counter() - t_start) / 60:.1f} min", flush=True)


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                description=__doc__.split('\n\n')[0])
    p.add_argument('--variants', type=str, default=','.join(VARIANTS))
    p.add_argument('--out', type=str, default=os.path.join(_here, 'results', 'svgd_variants'))
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--init_ckpt', type=str, default=dg.DEFAULT_INIT)
    p.add_argument('--shapes', type=str, default=None)
    p.add_argument('--n_targets', type=int, default=64)
    p.add_argument('--n_sub', type=int, default=32)
    p.add_argument('--n_grad_targets', type=int, default=16)
    p.add_argument('--n_es', type=int, default=64)
    p.add_argument('--repeats', type=int, default=8)
    p.add_argument('--n_iters', type=int, default=500)
    p.add_argument('--swarm', type=int, default=8)
    p.add_argument('--sigma', type=float, default=0.02)
    p.add_argument('--delta', type=float, default=0.1)
    p.add_argument('--walk_len', type=float, default=6.1)
    p.add_argument('--grid_res', type=int, default=128)
    p.add_argument('--minutes_per_variant', type=float, default=12.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', type=str, default=None)
    a = p.parse_args()
    if os.environ.get('SLURM_CPUS_PER_TASK'):
        torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    names = [v for v in a.variants.split(',') if v]
    bad = set(names) - set(VARIANTS)
    if bad:
        raise SystemExit(f'unknown variants {bad}; known: {list(VARIANTS)}')
    os.makedirs(a.out, exist_ok=True)
    todo = [v for v in names if a.overwrite or not os.path.isfile(os.path.join(a.out, f'{v}.npz'))]
    if not todo:
        print('  all requested variants exist (use --overwrite)')
        return 0
    t0 = time.perf_counter()
    ctx, ini, sub, gsub = load_or_build_inits(a)
    meta = dict(names=ctx.names, split=ctx.split, n_iters=a.n_iters, swarm=a.swarm, sigma=a.sigma,
                delta=a.delta, init_ckpt=os.path.basename(a.init_ckpt), repeats=a.repeats, n_es=a.n_es,
                noise_conds=NOISE_CONDS, chaos_deltas=CHAOS_DELTAS, path_alphas=PATH_ALPHAS,
                families=FAMILIES, variants=VARIANTS)
    meta_path = os.path.join(a.out, 'meta.json')
    if not os.path.isfile(meta_path):
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=1)
    dev_name = torch.cuda.get_device_name(0) if ctx.device.type == 'cuda' else f'cpu x {torch.get_num_threads()}'
    for v in todo:
        with open(os.path.join(a.out, f'{v}.device.txt'), 'w') as f:
            f.write(dev_name + '\n')
    for v in todo:
        run_variant(v, ctx, ini, sub, a)
    print(f"  all done in {(time.perf_counter() - t0) / 60:.1f} min -> {a.out}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
