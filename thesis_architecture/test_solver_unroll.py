#!/usr/bin/env python3
"""Tests for the opt-in changes of 2026-12-10 (solver-aware training, see
Kontext/2026-12-10_selfsup_unet_analyse_und_adam_svgd_plan.md, Sec. 5.4):

* `solver_unroll.SolverUnroll` is exactly `TsvecSvgd(kernel='none')`, is differentiable (finite
  differences), pins control point 0 and gives the same gradient with and without checkpointing;
* `TsvecSvgd(kernel='none')` equals one-particle swarms; the default `kernel='fixed'` is the
  committed solver bit for bit;
* `ErgodicLoss`, the self-supervised generator and its loss are bit-identical to the committed
  versions with default arguments, and the new options do what they claim;
* `curve_kernel_diversity` is TSVEC's kernel and is not scale-invariant;
* `residual_targets.residual_batch` returns valid densities and start points;
* `SelfsupPlanner` keeps loading the existing checkpoint.

The committed versions are read with `git show HEAD:<path>`. Run: python test_solver_unroll.py
"""
import importlib.util
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
for _p in (_here, os.path.join(_here, 'exploration'), os.path.join(_here, 'evaluation_full_matrix')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from solver_unroll import SolverUnroll                                     # noqa: E402
from common.tsvec_svgd import TAU, TsvecSvgd, _kernel_and_grad             # noqa: E402
from obstacles import bspline_basis_matrix                                 # noqa: E402

_TMP = tempfile.mkdtemp(prefix='test_solver_unroll_')


def head_module(relpath, name):
    """The committed (HEAD) version of a repo file, imported under another module name."""
    repo = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], cwd=_here, text=True).strip()
    # git revision paths always use '/', also on Windows
    rel = os.path.relpath(os.path.join(_here, relpath), repo).replace(os.sep, '/')
    src = subprocess.check_output(['git', 'show', f'HEAD:{rel}'], cwd=repo, text=True, encoding='utf-8')
    path = os.path.join(_TMP, f'{name}.py')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.join(_here, relpath)))
    spec.loader.exec_module(mod)
    return mod


def _basis():
    return bspline_basis_matrix(25, 128, 5).astype(np.float64)


def _swarm(n, lo=0.15, hi=0.85, seed=0):
    g = torch.Generator().manual_seed(seed)
    return lo + (hi - lo) * torch.rand(n, 25, 2, generator=g, dtype=torch.float64)


def _phi(seed=1):
    """Target coefficients of a random 3-blob density (any smooth target will do)."""
    g = torch.Generator().manual_seed(seed)
    k_idx = SolverUnroll(dtype=torch.float64).k_idx
    pts = 0.2 + 0.6 * torch.rand(3, 1, 2, generator=g, dtype=torch.float64)
    cloud = (pts + 0.08 * torch.randn(3, 400, 2, generator=g, dtype=torch.float64)).reshape(-1, 2).clamp(0, 1)
    argx = math.pi * k_idx[:, 0].unsqueeze(-1) * cloud[:, 0]
    argy = math.pi * k_idx[:, 1].unsqueeze(-1) * cloud[:, 1]
    return (torch.cos(argx) * torch.cos(argy)).mean(-1)


# ---------------------------------------------------------------------------------------------
def test_unroll_step_equals_tsvec_kernel_none():
    P, phi = _swarm(5), _phi()
    ref = TsvecSvgd(_basis(), K=10, dtype=torch.float64, kernel='none').step(P.clone(), phi, TAU)[0]
    mod = SolverUnroll(checkpoint=False, dtype=torch.float64)
    out = mod.step(P, phi.expand(5, -1))
    assert torch.allclose(out, ref, atol=1e-12, rtol=0), (out - ref).abs().max()


def test_kernel_none_equals_one_particle_swarms():
    P, phi = _swarm(4, seed=3), _phi()
    joint = TsvecSvgd(_basis(), K=10, dtype=torch.float64, kernel='none').step(P.clone(), phi, TAU)[0]
    single = TsvecSvgd(_basis(), K=10, dtype=torch.float64)
    alone = torch.cat([single.step(P[i:i + 1].clone(), phi, TAU)[0] for i in range(4)])
    assert torch.allclose(joint, alone, atol=1e-12, rtol=0), (joint - alone).abs().max()


def test_tsvec_default_kernel_is_committed_solver():
    head = head_module('exploration/common/tsvec_svgd.py', 'tsvec_svgd_head')
    P, phi = _swarm(6, seed=5), _phi(2)
    for beta in (1.0, 100.0):
        old = head.TsvecSvgd(_basis(), K=10, dtype=torch.float64, beta=beta).step(P.clone(), phi, TAU)[0]
        new = TsvecSvgd(_basis(), K=10, dtype=torch.float64, beta=beta).step(P.clone(), phi, TAU)[0]
        assert torch.equal(old, new)
    try:
        TsvecSvgd(_basis(), kernel='median')
    except ValueError:
        pass
    else:
        raise AssertionError('unknown kernel must raise')


def test_unroll_gradient_matches_finite_differences():
    mod = SolverUnroll(checkpoint=False, dtype=torch.float64)
    P = _swarm(2, lo=0.25, hi=0.75, seed=7).requires_grad_(True)
    phi = _phi(4).expand(2, -1)
    f = lambda X: mod.unroll_loss(X, phi, 3, pin_first=True).sum()     # noqa: E731
    g, = torch.autograd.grad(f(P), P)
    rng = np.random.default_rng(0)
    eps = 1e-6
    for _ in range(8):
        b, i, d = int(rng.integers(2)), int(rng.integers(1, 25)), int(rng.integers(2))
        Pp, Pm = P.detach().clone(), P.detach().clone()
        Pp[b, i, d] += eps
        Pm[b, i, d] -= eps
        fd = (f(Pp) - f(Pm)).item() / (2 * eps)
        assert abs(fd - g[b, i, d].item()) <= 1e-6 * max(1.0, abs(fd)), (b, i, d, fd, g[b, i, d].item())
    assert torch.all(g[:, 0] != 0), 'control point 0 still enters the error of the first state'


def test_pin_first_and_checkpoint():
    phi = _phi(5).expand(3, -1)
    P0 = _swarm(3, seed=9)
    m1 = SolverUnroll(checkpoint=True, dtype=torch.float64)
    m0 = SolverUnroll(checkpoint=False, dtype=torch.float64)
    P = P0.clone()
    for _ in range(4):
        P = m0.step(P, phi, pin_first=True)
    assert torch.equal(P[:, 0], P0[:, 0])
    grads = []
    for m in (m0, m1):
        X = P0.clone().requires_grad_(True)
        m.unroll_loss(X, phi, 4, pin_first=True).sum().backward()
        grads.append(X.grad)
    assert torch.allclose(grads[0], grads[1], atol=1e-12, rtol=0)


def test_unroll_reduces_error_and_is_float32_safe_under_autocast():
    mod = SolverUnroll()
    phi = _phi(6).float().expand(4, -1)
    P = _swarm(4, seed=11).float()
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        errs = mod(P, phi, 6)
    assert errs.dtype == torch.float32
    assert bool((errs[:, -1] < errs[:, 0]).all()), errs


def test_ergodic_loss_defaults_bit_identical_and_unroll_term():
    head = head_module('ergodic_metric.py', 'ergodic_metric_head')
    import ergodic_metric as em
    g = torch.Generator().manual_seed(0)
    x1 = 0.2 + 0.6 * torch.rand(6, 25, 2, generator=g)
    parts = torch.cat([torch.rand(6, 200, 2, generator=g), torch.rand(6, 200, 1, generator=g)], -1)
    t = torch.rand(6, generator=g)
    a = head.ErgodicLoss(weight=630.0)(x1, parts, t)
    b = em.ErgodicLoss(weight=630.0)(x1, parts, t)
    assert torch.equal(a, b)
    lu = em.ErgodicLoss(weight=630.0, unroll_steps=3, unroll_weight=315.0)
    total = lu(x1, parts, t)
    u = lu.unrolled_error(x1, parts) * t ** 2
    assert torch.allclose(total, b + 0.5 * u.mean(), atol=1e-7, rtol=1e-6)
    assert torch.allclose(lu.last_unroll, u.mean(), atol=1e-8, rtol=1e-6)
    assert 'unroll_steps=3' in lu.extra_repr()


def test_curve_kernel_diversity_is_tsvec_kernel_and_not_scale_invariant():
    from ergodic_energy_torch import curve_kernel_diversity
    mod = SolverUnroll(dtype=torch.float64)
    P = _swarm(5, seed=13)
    X = mod.render(P)
    k_ref, _ = _kernel_and_grad(X)
    _, k_mean = curve_kernel_diversity(X.unsqueeze(0), k_max=0.0)
    off = ~torch.eye(5, dtype=torch.bool)
    assert torch.allclose(k_mean[0], k_ref[off].mean(), atol=1e-12)
    c = X.mean(0, keepdim=True)
    sims = [curve_kernel_diversity((c + s * (X - c)).unsqueeze(0), k_max=0.0)[1].item()
            for s in (0.05, 0.1, 0.2, 0.5)]
    assert all(a > b for a, b in zip(sims, sims[1:])), sims
    pen, _ = curve_kernel_diversity(X.unsqueeze(0), k_max=1.0)
    assert pen.item() == 0.0


def test_selfsup_generator_and_loss_defaults_bit_identical():
    head = head_module('flow_matching_particles_selfsupervised.py', 'selfsup_head')
    import flow_matching_particles_selfsupervised as ss
    from ergodic_energy_torch import ErgodicEnergy
    torch.manual_seed(0)
    old = head.SelfSupervisedParticleGenerator(nxi=25, D=64)
    new = ss.SelfSupervisedParticleGenerator(nxi=25, D=64)
    assert set(old.state_dict()) == set(new.state_dict())
    new.load_state_dict(old.state_dict())
    energy = ErgodicEnergy(K=10, basis=torch.from_numpy(bspline_basis_matrix(25, 100, 5)).float())
    g = torch.Generator().manual_seed(1)
    parts = torch.cat([torch.rand(2, 64, 2, generator=g), torch.rand(2, 64, 1, generator=g)], -1)
    phi = _phi(7).float().expand(2, -1).contiguous()
    res = []
    for mod, model in ((head, old), (ss, new)):
        torch.manual_seed(5)
        res.append(mod.compute_selfsupervised_loss(model, parts, phi, energy, n_candidates=3,
                                                   diversity_weight=10.0))
    assert torch.equal(res[0][0], res[1][0])
    assert res[0][1].keys() == res[1][1].keys()


def test_selfsup_start_cond_and_new_terms():
    import flow_matching_particles_selfsupervised as ss
    from ergodic_energy_torch import ErgodicEnergy
    torch.manual_seed(0)
    model = ss.SelfSupervisedParticleGenerator(nxi=25, D=64, start_cond=True)
    assert any(k.startswith('start_emb.') for k in model.state_dict())
    g = torch.Generator().manual_seed(2)
    parts = torch.cat([torch.rand(2, 64, 2, generator=g), torch.rand(2, 64, 1, generator=g)], -1)
    start = torch.tensor([[0.1, 0.2], [0.8, 0.7]])
    out = model(torch.randn(2, 25, 2), parts, start)
    assert torch.equal(out[:, 0], start)
    gen = model.generate(parts[0], num_samples=3, start=torch.tensor([0.3, 0.4]))
    assert torch.allclose(gen[:, 0], torch.tensor([0.3, 0.4]).expand(3, -1))
    energy = ErgodicEnergy(K=10, basis=torch.from_numpy(bspline_basis_matrix(25, 128, 5)).float())
    phi = _phi(8).float().expand(2, -1).contiguous()
    unroll = SolverUnroll()
    loss, p = ss.compute_selfsupervised_loss(
        model, parts, phi, energy, n_candidates=3, diversity_weight=1.0,
        diversity_mode='curve_kernel', kernel_k_max=0.5, start=start,
        unroll=unroll, unroll_steps=2, unroll_weight=300.0)
    assert {'energy', 'kernel_pen', 'kernel_sim', 'unroll'} <= set(p)
    loss.backward()
    assert model.start_emb.net[0].weight.grad is not None


def test_residual_batch():
    from residual_targets import residual_batch
    g = torch.Generator().manual_seed(0)
    ax = torch.linspace(0, 1, 64)
    gy, gx = torch.meshgrid(ax, ax, indexing='ij')
    d = torch.exp(-((gx - 0.5) ** 2 + (gy - 0.5) ** 2) / 0.05).expand(6, -1, -1).contiguous()
    out, mask, ends = residual_batch(d, frac=1.0, strength=0.9, generator=g)
    assert out.shape == d.shape and bool(mask.any())
    assert float(out.min()) >= 0.0 and torch.allclose(out[mask].amax(dim=(1, 2)), torch.ones(int(mask.sum())))
    assert bool(torch.isfinite(ends[mask]).all()) and float(ends[mask].min()) >= 0.0 and float(ends[mask].max()) <= 1.0
    assert bool(torch.isnan(ends[~mask]).all())
    assert bool((out[mask].sum((1, 2)) < d[mask].sum((1, 2))).all())
    same, m0, _ = residual_batch(d, frac=0.0)
    assert same is d and not bool(m0.any())


def test_selfsup_planner_loads_existing_checkpoint():
    from selfsup_planner import DEFAULT_SELFSUP_CKPT, SelfsupPlanner
    if not os.path.isfile(DEFAULT_SELFSUP_CKPT):
        print('    (skipped: default selfsup checkpoint not present)')
        return
    pl = SelfsupPlanner(device='cpu')
    assert pl.start_cond is False
    g = torch.Generator().manual_seed(0)
    parts = torch.cat([torch.rand(256, 2, generator=g), torch.rand(256, 1, generator=g)], -1)
    cps = pl.plan(parts, n_candidates=2, start=torch.tensor([0.5, 0.5]))
    assert cps.shape == (2, 25, 2)


if __name__ == '__main__':
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f'PASS {name}')
        except Exception as e:                          # noqa: BLE001
            failed += 1
            print(f'FAIL {name}: {type(e).__name__}: {e}')
    print(f'{len(tests) - failed}/{len(tests)} passed')
    sys.exit(1 if failed else 0)
