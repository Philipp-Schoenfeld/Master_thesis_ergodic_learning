"""Equivalence tests for the update rules of compare_svgd_variants.py (CPU, a few seconds)."""
import math
import os
import sys

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)

import svgd_iters_reward as sir  # noqa: E402
import compare_svgd_variants as cv  # noqa: E402


def _setup(S=3, N=5, beta=1.0, seed=0):
    torch.manual_seed(seed)
    sv = sir.SwarmTsvec(sir.benchmark_basis(), dtype=torch.float64, beta=beta)
    P = (0.5 + 0.15 * torch.randn(S, N, sv.nxi, 2, dtype=torch.float64)).clamp(0.05, 0.95)
    phi = sv._coeffs(sv.render(0.5 + 0.2 * torch.randn(S, 1, sv.nxi, 2, dtype=torch.float64).clamp(-2, 2)))[:, 0]
    return sv, P, phi


def test_tsvec_fixed_equals_swarmtsvec():
    for beta in (1.0, 100.0):
        sv, P, phi = _setup(beta=beta)
        a, ca = sv.step(P, phi)
        b, cb = cv.tsvec_step(sv, P, phi, 'fixed', sir.KERNEL_LENGTH)
        assert torch.allclose(a, b, atol=1e-12, rtol=0) and torch.allclose(ca, cb), (a - b).abs().max()


def test_gn_is_tsvec_with_identity_kernel():
    """kernel 'none' = TSVEC with k = I and no repulsion: the per-particle damped GN step."""
    sv, P, phi = _setup(S=2, N=3)
    S, N, nxi, _ = P.shape
    out, _ = cv.tsvec_step(sv, P, phi, 'none')
    for s in range(S):
        for i in range(N):
            one, _ = cv.tsvec_step(sv, P[s:s + 1, i:i + 1], phi[s:s + 1], 'fixed', sir.KERNEL_LENGTH)
            assert torch.allclose(out[s, i], one[0, 0], atol=1e-9), (out[s, i] - one[0, 0]).abs().max()


def test_median_kernel_is_liu_wang_heuristic():
    sv, P, phi = _setup(S=2, N=6)
    X = sv.render(P)
    k, g = cv.tsvec_kernel(X, sv.B, 'median')
    for s in range(2):
        d2 = ((X[s].unsqueeze(1) - X[s].unsqueeze(0)) ** 2).sum(-1)          # [i, j, t]
        iu = torch.triu_indices(6, 6, 1)
        h = torch.median(d2.mean(-1)[iu[0], iu[1]]) / math.log(7.0)
        assert torch.allclose(k[s], torch.exp(-d2 / h).mean(-1), atol=1e-12)
        # g = d k(X_i, X_j) / d P_i by finite differences on one coordinate
        i, j, cp, dim = 1, 4, 7, 0
        eps = 1e-6
        Pp = P[s].clone()
        Pp[i, cp, dim] += eps
        Xp = sv.render(Pp)
        kp = torch.exp(-((Xp[i] - Xp[j]) ** 2).sum(-1) / h).mean()       # h held fixed (as in SVGD)
        fd = (kp - k[s, i, j]) / eps
        assert abs(fd - g[s, i, j].view(sv.nxi, 2)[cp, dim]) < 1e-5, (fd, g[s, i, j].view(sv.nxi, 2)[cp, dim])


def test_sves_direction_equals_adam_svgd():
    from common.adam_svgd import AdamSvgd
    sv, P, phi = _setup(S=2, N=6, beta=100.0)
    _, _, score, _ = cv.energy_terms(sv, P, phi, need_H=False)
    state = {}
    new, _ = cv.adam_step(sv, P, phi, state, 'median', 2e-3)
    for s in range(2):
        d = AdamSvgd.svgd_direction(P[s].reshape(6, -1), score[s], True)
        assert torch.allclose(state['m'][s], 0.1 * d, atol=1e-10)
        # first Adam step = lr * sign(d) (up to eps), before the clip
        ref = (P[s].reshape(6, -1) + 2e-3 * d / (d.abs() + 1e-8)).clamp(*sir.PARAM_CLIP)
        assert torch.allclose(new[s].reshape(6, -1), ref, atol=1e-9)


def test_score_is_minus_energy_gradient():
    sv, P, phi = _setup(S=1, N=2, beta=10.0)
    _, _, score, _ = cv.energy_terms(sv, P, phi, need_H=False)
    Pq = P.clone().requires_grad_(True)
    X = sv.render(Pq)
    c = sv._coeffs(X)
    r_e = sv.sqrt_we * (c - phi.unsqueeze(1))
    V = 0.5 * (r_e ** 2).sum()
    V = V + 0.5 * torch.einsum('snd,de,sne->', Pq.reshape(1, 2, -1), sv.H_s, Pq.reshape(1, 2, -1))
    lo = torch.clamp(sv.margin - X, min=0.0)
    hi = torch.clamp(X - (1.0 - sv.margin), min=0.0)
    V = V + 0.5 * sv.w_boundary * ((lo ** 2).sum() + (hi ** 2).sum())
    g, = torch.autograd.grad(V, Pq)
    assert torch.allclose(score.reshape_as(g), -g, atol=1e-8, rtol=1e-6), (score.reshape_as(g) + g).abs().max()


def test_separable_coeffs():
    sv, P, phi = _setup()
    X = sv.render(P)
    assert torch.allclose(cv.coeffs_separable(sv, X), sv._coeffs(X), atol=1e-12)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f'  ok  {name}')
