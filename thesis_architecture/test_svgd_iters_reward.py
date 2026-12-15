#!/usr/bin/env python3
"""Tests for `svgd_iters_reward.py` (CPU, about a minute).

    python test_svgd_iters_reward.py

1. `SwarmTsvec.step` equals `TsvecSvgd.step` per swarm (float64), with and without start pin, with
   active boundary terms.
2. A 30-iteration run equals 30 `TsvecSvgd.step` calls, and the recorded error equals the
   benchmark metric (`ergodic_energy_torch.ergodic_term` on the 128-point render).
3. `hitting_cost`: hard count, kappa -> 0 limit, exactness of early stopping, censoring.
4. The RLOO score-function update lowers the expected hitting time on a toy problem whose
   hitting time is a black box.
"""
import math
import os
import sys

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)

import svgd_iters_reward as sir                                         # noqa: E402
from common.tsvec_svgd import TAU, TsvecSvgd                            # noqa: E402
from ergodic_energy_torch import ergodic_term, target_coeffs_from_grid  # noqa: E402


def _targets(S, K=10, res=48, seed=0, dtype=torch.float64):
    """S random two-blob densities -> phi (S, K*K)."""
    g = np.random.default_rng(seed)
    ys, xs = np.meshgrid(np.linspace(0, 1, res), np.linspace(0, 1, res), indexing='ij')
    k_idx, _ = sir.make_k_grid_torch(K, dtype=dtype)
    phis = []
    for _ in range(S):
        d = np.zeros((res, res))
        for _b in range(2):
            mx, my = g.uniform(0.2, 0.8, 2)
            d += np.exp(-((xs - mx) ** 2 + (ys - my) ** 2) / (2 * 0.08 ** 2))
        phis.append(target_coeffs_from_grid(torch.tensor(d / d.max(), dtype=dtype), k_idx))
    return torch.stack(phis)


def _swarms(S, N, nxi=25, seed=1, dtype=torch.float64):
    """Random smooth-ish swarms, some control points outside the boundary margin."""
    g = torch.Generator().manual_seed(seed)
    base = 0.5 + 0.3 * torch.randn(S, 1, nxi, 2, generator=g, dtype=dtype).cumsum(2) / math.sqrt(nxi)
    P = base + 0.03 * torch.randn(S, N, nxi, 2, generator=g, dtype=dtype)
    P[:, 0, :3, 0] = 0.005               # activates the lower boundary term
    P[:, -1, -3:, 1] = 0.995             # and the upper one
    return P.clamp(0.0, 1.0)


def test_step_matches_tsvec():
    B = sir.benchmark_basis()
    S, N = 3, 5
    phi, P = _targets(S), _swarms(S, N)
    sw = sir.SwarmTsvec(B, dtype=torch.float64)
    ref = TsvecSvgd(B, K=10, dtype=torch.float64)
    for start in (None, torch.tensor([[0.2, 0.3], [0.7, 0.1], [0.5, 0.5]], dtype=torch.float64)):
        P_new, c = sw.step(P, phi, start)
        for s in range(S):
            P_ref, X_ref = ref.step(P[s], phi[s], TAU, start=None if start is None else start[s])
            err = (P_new[s] - P_ref).abs().max().item()
            assert err < 1e-10, f'swarm {s}, start={start is not None}: max diff {err:.3e}'
            c_ref = sir.SwarmTsvec._coeffs(sw, X_ref)
            assert (c[s] - c_ref).abs().max().item() < 1e-12
    print('step matches TsvecSvgd.step: ok')


def test_run_matches_and_metric():
    B = sir.benchmark_basis()
    S, N, n_it = 2, 4, 30
    phi, P = _targets(S, seed=3), _swarms(S, N, seed=4)
    sw = sir.SwarmTsvec(B, dtype=torch.float64)
    out = sw.run(P, phi, n_it)
    assert out['trace'].shape == (S, n_it + 1) and out['n_done'] == n_it
    ref = TsvecSvgd(B, K=10, dtype=torch.float64)
    k_idx, Lambda = sir.make_k_grid_torch(10, dtype=torch.float64)
    for s in range(S):
        r = ref.run(P[s], phi[s], n_it, record=True)
        assert (out['final'][s] - r['final']).abs().max().item() < 1e-8
        X = torch.einsum('ti,lnid->lntd', torch.as_tensor(B, dtype=torch.float64), r['log'])
        e = torch.stack([ergodic_term(X[t], k_idx, Lambda, phi[s]) for t in range(n_it + 1)])
        assert (out['trace'][s] - e.min(dim=1).values).abs().max().item() < 1e-9
    print('run + recorded error match TsvecSvgd and the benchmark metric: ok')


def test_hitting_cost():
    T = 500
    t = torch.arange(T + 1, dtype=torch.float64)
    e = (1.0 + 9.0 * torch.exp(-t / 20.0)).unsqueeze(0)        # plateau 1, reaches 1.1 at t = 20 ln 90
    level = torch.tensor([1.1], dtype=torch.float64)
    first = int(torch.nonzero(e[0] <= 1.1)[0])
    hard = sir.hitting_cost(e, level, T, kappa=0.0)
    assert int(hard['tau']) == first and float(hard['censored']) == 0.0 and float(hard['gap']) == 0.0
    assert abs(float(sir.plateau_level(e)[0]) - 1.0) < 1e-6
    # kappa -> 0 recovers the hard count
    soft = [float(sir.hitting_cost(e, level, T, kappa=k)['tau_soft']) for k in (0.1, 0.03, 0.003)]
    assert abs(soft[-1] - first) < 1.0 and abs(soft[0] - first) > abs(soft[-1] - first), soft
    # early stopping at the threshold is exact (level 1.3: its threshold 1.3 e^-0.15 lies above the plateau)
    kappa, m = 0.05, 3.0
    level13 = torch.tensor([1.3], dtype=torch.float64)
    thr = sir.stop_threshold(1.3, kappa, m)
    stop = int(torch.nonzero(e[0] <= thr)[0])
    full = sir.hitting_cost(e, level13, T, kappa=kappa, m=m)
    cut = sir.hitting_cost(e[:, :stop + 1], level13, T, kappa=kappa, m=m)
    for key in ('tau', 'tau_soft', 'gap', 'cost'):
        assert abs(float(full[key]) - float(cut[key])) < 1e-9, key
    # censored: never reaches a level of 0.5 -> tau = T, positive gap, graded by the end value
    c1 = sir.hitting_cost(e, torch.tensor([0.5]), T)
    c2 = sir.hitting_cost(e * 1.5, torch.tensor([0.5]), T)
    assert int(c1['tau']) == T and float(c1['censored']) == 1.0
    assert abs(float(c1['gap']) - math.log(2.0)) < 1e-3 and float(c2['cost']) > float(c1['cost'])
    # the soft time is monotone in the level
    assert float(sir.hitting_cost(e, level13, T)['tau_soft']) < float(sir.hitting_cost(e, level, T)['tau_soft'])
    print('hitting_cost (hard count, kappa limit, exact early stop, censoring): ok')


def test_rloo_lowers_black_box_hitting_time():
    """Toy: the 'solver' is gradient descent x <- x - 0.1 * (x - x*) in 50 dims, stopped when
    |x - x*| <= 0.05; the generator is a learnable mean mu. Only the black-box hitting time is
    used, through exactly the runner's surrogate loss."""
    torch.manual_seed(0)
    dim, G, B, sigma, T = 50, 4, 8, 0.05, 200
    x_star = torch.full((dim,), 0.7)
    mu = torch.nn.Parameter(torch.zeros(dim))
    opt = torch.optim.Adam([mu], lr=0.02)

    def hitting(x0):                                           # (n, dim) -> (n,) traces
        x, tr = x0.clone(), []
        for _ in range(T + 1):
            tr.append((x - x_star).norm(dim=-1))
            x = x - 0.1 * (x - x_star)
        return torch.stack(tr, dim=1)

    def expected_tau():
        with torch.no_grad():
            return float(sir.hitting_cost(hitting(mu.detach().expand(64, -1) + sigma * torch.randn(64, dim)),
                                          torch.tensor(0.05), T, kappa=0.05)['tau'].mean())

    before = expected_tau()
    for _ in range(150):
        eps = torch.randn(B * G, dim)
        out = mu.unsqueeze(0).expand(B * G, -1)
        x0 = out.detach() + sigma * eps
        cost = sir.hitting_cost(hitting(x0), torch.tensor(0.05), T, kappa=0.05)['cost'].view(B, G)
        A = sir.rloo_advantage(cost).view(-1)
        loss = (A.detach() * (sigma * eps * out).sum(-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    after = expected_tau()
    assert after < 0.8 * before, (before, after)
    print(f'RLOO score-function update lowers the hitting time: {before:.1f} -> {after:.1f} its: ok')


if __name__ == '__main__':
    test_step_matches_tsvec()
    test_run_matches_and_metric()
    test_hitting_cost()
    test_rloo_lowers_black_box_hitting_time()
    print('all tests passed')
