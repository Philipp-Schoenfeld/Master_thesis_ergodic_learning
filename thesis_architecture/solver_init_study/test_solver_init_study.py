#!/usr/bin/env python3
r"""
test_solver_init_study.py -- unit tests of the solver initialisation study (~1 min, CPU)

    cd thesis_architecture && python -m solver_init_study.test_solver_init_study
"""
import os
import sys

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
_arch = os.path.dirname(_here)
if _arch not in sys.path:
    sys.path.insert(0, _arch)

from solver_init_study import inits as I        # noqa: E402
from solver_init_study import metrics as M      # noqa: E402
from solver_init_study import solvers as S      # noqa: E402
from solver_init_study import targets as T      # noqa: E402
from solver_init_study.common import (K_MODES, NXI, k_grid_torch, phi_k_of, render,  # noqa: E402
                                      tsvec_energy)


def test_inits_start_inside_deterministic():
    t = T.get('quad4')
    for name in I.INITS + ('near_line',):
        X, P = I.make_init(name, t, 3)
        X2, _ = I.make_init(name, t, 3)
        assert np.allclose(X[0], t.x0) and np.allclose(P[0], t.x0), name
        assert X.shape == (128, 2) and P.shape == (NXI, 2), name
        assert (X >= -1e-9).all() and (X <= 1 + 1e-9).all(), name
        assert np.array_equal(X, X2), f'{name} not deterministic'
    a, _ = I.make_init('random_smooth', t, 0)
    b, _ = I.make_init('random_smooth', t, 1)
    assert not np.allclose(a, b)


def test_extreme_inits_are_bad():
    t = T.get('quad4')
    ctx = M.TargetCtx(t)
    hel = {n: ctx.hellinger(I.make_init(n, t, 0)[0][None])[0] for n in ('point', 'far_line', 'tsp')}
    assert hel['point'] > 0.9 and hel['far_line'] > 0.9 and hel['tsp'] < 0.7, hel


def test_regions_and_mode_ratios():
    t = T.get('quad4')
    ctx = M.TargetCtx(t)
    assert abs(ctx.region_mass.sum() - 1) < 0.03 and len(ctx.region_mass) == 4
    from ergodic_validation.ergodicity_metrics import oracle_samples
    S_ = oracle_samples(t.density, 4, 2000, seed=0)
    rr = ctx.region_ratios(S_)
    assert np.all(np.abs(rr - 1) < 0.15), rr
    one = np.tile(np.array([[0.3, 0.3]]), (128, 1))[None] + 0.01 * np.random.default_rng(0).standard_normal((1, 128, 2))
    f = ctx.full(one, t.x0)
    assert f['mode_missed'][0] == 3
    fm = T.get('farmode_0.6')
    assert fm.far_region == 2 and abs(M.TargetCtx(fm).region_mass[2] - 1 / 3) < 0.03
    nm = T.get('sun_gmm3+newmode')
    assert abs(M.TargetCtx(nm).region_mass[nm.new_region] - 0.3) < 0.05


def test_stress_families_match_spec():
    assert len(T.STRESS_TARGETS) == 21
    c = np.asarray(T._islands_centres())
    D = np.linalg.norm(c[:, None] - c[None], axis=-1) + np.eye(len(c))
    assert D.min() >= 0.20 and np.linalg.norm(c - T.STRESS_X0, axis=1).min() >= 0.15
    for k in (2, 4, 8):
        t = T.get(f'S_islands_{k}')
        assert t.n_regions() == k and np.allclose(M.TargetCtx(t).region_mass, 1 / k, atol=0.01)
    for d in (0.15, 0.3, 0.45):
        t = T.get(f'S_far_{d:g}')
        assert abs(np.linalg.norm(np.asarray(t.meta['centre']) - t.x0) - d) < 1e-9
    for rho in (0.3, 0.1, 0.03):
        m = M.TargetCtx(T.get(f'S_imbalance_{rho:g}')).region_mass
        assert np.allclose(m[1:] / m[0], rho, rtol=0.05)            # satellite mass = rho x main mass
    L = T.get('S_bands_0.04').meta['length']
    P = np.asarray(T.get('S_bands_0.04').meta['polyline'])
    assert 1.4 <= L <= 2.2 and len(P) == 7                            # 6 segments = 5 kinks
    assert np.array_equal(P, np.asarray(T.get('S_bands_0.012').meta['polyline']))   # same line, 3 widths
    assert T.get('S_strokes_10').n_regions() == 10
    t = T.get('S_rings_0.28')
    assert np.allclose(t.x0, 0.5) and t.density[t.R // 2, t.R // 2] < 1e-3   # start in the empty hole
    for f in (0.5, 0.25, 0.1):
        assert abs(M.TargetCtx(T.get(f'S_multiscale_{f:g}')).region_mass[1] - f) < 0.02


def test_energy_matches_tsvec_residual():
    from common.tsvec_svgd import TsvecSvgd
    from solver_init_study.common import basis
    t = T.get('sun_gmm3')
    B = basis(NXI).astype(np.float32)
    P = torch.as_tensor(np.random.default_rng(0).uniform(0.1, 0.9, (3, NXI, 2)), dtype=torch.float32)
    s = TsvecSvgd(B=B, K=K_MODES, beta=1.0)
    phi = phi_k_of(t.density)
    X = s.render(P)
    r, _ = s._residual_and_dX(X, phi)
    k_idx, Lam = k_grid_torch()
    V, e = tsvec_energy(X, phi, k_idx, Lam)
    assert torch.allclose(V, 0.5 * (r ** 2).sum(-1), rtol=1e-4), (V, 0.5 * (r ** 2).sum(-1))
    erg = M.TargetCtx(t).erg(X.numpy())
    assert np.allclose(e.numpy(), erg, rtol=1e-3)


def test_kernel_metric_prefers_target_samples():
    t = T.get('sun_gmm3')
    from ergodic_validation.ergodicity_metrics import oracle_samples
    good = torch.as_tensor(oracle_samples(t.density, 1, 128, seed=1), dtype=torch.float32)
    bad = torch.as_tensor(I.make_init('far_line', t, 0)[0][None], dtype=torch.float32)
    for mode in ('density', 'samples'):
        km = S.KernelMetric(t.density, 0.03, 'cpu', mode=mode)
        assert km(good) < km(bad), mode


def test_lm_callback_is_opt_in():
    from common.tsvec_svgd import TsvecSvgd
    from solver_init_study.common import basis, tp
    t = T.get('A')
    B = basis(NXI).astype(np.float32)
    P0 = torch.as_tensor(np.stack([I.make_init('line_sun', t, s)[1] for s in (0, 1)]), dtype=torch.float32)
    e = TsvecSvgd(B=B, K=10, w_smooth=15.0, beta=1.0)
    phi = phi_k_of(t.density)
    x0 = torch.as_tensor(t.x0, dtype=torch.float32)
    a = tp._levenberg_marquardt(e, P0.clone(), phi, 15, start=x0)
    seen = []
    b = tp._levenberg_marquardt(e, P0.clone(), phi, 15, start=x0, callback=lambda it, P: seen.append(it))
    assert torch.equal(a, b) and seen == list(range(1, 16))


def test_every_optimiser_improves_and_pins_start():
    t = T.get('sun_gmm3')
    ctx = M.TargetCtx(t)
    Ps = np.stack([I.make_init('line_sun', t, s)[1] for s in (0, 1)])
    h0 = ctx.hellinger(render(Ps))
    for sol in S.OPTIMISERS:
        P0 = I.particle_jitter(Ps[0], 4, 0) if sol in S.SWARM else Ps
        n = 15 if sol.startswith('sun_') else 60
        r = S.solve(sol, P0, t, n, 'cpu', checkpoints=(0, 5, n))
        assert r.trace.shape[0] == 3 and r.trace_its == (0, 5, n), sol
        assert np.all(np.diff(r.trace_time) >= 0), sol
        assert np.abs(r.final[:, 0] - t.x0).max() < 1e-5, sol
        assert np.isfinite(r.final).all(), sol
        assert ctx.hellinger(r.final).min() < h0.max(), sol


def test_smc_and_hedac_stall_at_symmetry_centre():
    for name in ('smc', 'hedac'):
        for tn in ('center_gauss', 'quad4'):
            t = T.get(tn, x0=(0.5, 0.5))
            out = S.run_feedback(name, t, (0.5, 0.5), 1.0)
            moved = np.linalg.norm(out['poly'] - out['poly'][:1], axis=1).max()
            assert moved < 1e-6, (name, tn, moved)
            out = S.run_feedback(name, T.get(tn, x0=(0.51, 0.5)), (0.51, 0.5), 1.0)
            assert np.linalg.norm(out['poly'] - out['poly'][:1], axis=1).max() > 0.1, (name, tn)


def test_smc_on_mirror_axis_stays_on_axis():
    t = T.get('quad4', x0=(0.5, 0.15))
    out = S.run_feedback('smc', t, (0.5, 0.15), 1.0)
    assert np.abs(out['poly'][:, 0] - 0.5).max() < 1e-6


def test_helmholtz_solver():
    R, alpha, beta = 32, 0.01, 1.0
    rng = np.random.default_rng(0)
    s = rng.uniform(0, 1, (R, R))
    u = S._NeumannHelmholtz(R, alpha, beta)(s)
    h = 1.0 / R
    up = np.pad(u, 1, mode='edge')                     # zero-flux ghost cells
    lap = (up[2:, 1:-1] + up[:-2, 1:-1] + up[1:-1, 2:] + up[1:-1, :-2] - 4 * u) / h ** 2
    assert np.abs(alpha * lap - beta * u + s).max() < 1e-8


def test_feedback_beats_nothing_and_loses_to_optimiser():
    t = T.get('sun_gmm3')
    ctx = M.TargetCtx(t)
    out = S.run_feedback('smc', t, t.x0, 4.0)
    X = S.feedback_prefix(out['poly'], out['step'], 4.0)
    assert ctx.erg(X[None])[0] < ctx.erg(I.make_init('line_sun', t, 0)[0][None])[0]
    r = S.solve('fourier_gn', I.make_init('tsp', t, 0)[1][None], t, 100, 'cpu')
    assert ctx.erg(r.final)[0] < ctx.erg(X[None])[0]


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f'PASS {fn.__name__}')
        except Exception as e:                                       # noqa: BLE001
            failed += 1
            print(f'FAIL {fn.__name__}: {type(e).__name__}: {e}')
    print(f'{len(tests) - failed}/{len(tests)} passed')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
