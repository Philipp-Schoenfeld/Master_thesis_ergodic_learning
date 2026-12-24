"""Unit tests for research_2026_12.analyze_plan_gaps (CPU-only)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_THIS_DIR = Path(__file__).resolve().parent
_RES_DIR = _THIS_DIR.parent
_THESIS_DIR = _RES_DIR.parent
for _p in (
    _RES_DIR,
    _THESIS_DIR,
    _THESIS_DIR / 'evaluation_full_matrix',
    _THESIS_DIR / 'exploration',
    _THESIS_DIR / 'exploration' / 'common',
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_plan_gaps as apg  # noqa: E402


def test_p10_interpolation_exact_and_overhead():
    # Exact affine model t(K) = 0.4 + 0.002 * K: linear_0_500 has 0 error,
    # while proportional_500 fails badly at K=25 because it ignores 0.4 s inference overhead.
    t0 = np.full(10, 0.4)
    t25 = 0.4 + 0.002 * 25.0 + np.zeros(10)
    t100 = 0.4 + 0.002 * 100.0 + np.zeros(10)
    t500 = 0.4 + 0.002 * 500.0 + np.zeros(10)

    res = apg.evaluate_p10_interpolation(t0, t25, t100, t500)
    assert res[('linear_0_500', 25)]['abs_rel_err_max'] < 1e-12
    assert res[('linear_0_500', 25)]['pass_max_15pct'] is True
    assert res[('linear_0_500', 100)]['abs_rel_err_max'] < 1e-12
    # Proportional predicts 25/500 * 1.4 = 0.07 vs true 0.45 -> ~84% error -> fails P10
    assert res[('proportional_500', 25)]['abs_rel_err_median'] > 0.80
    assert res[('proportional_500', 25)]['pass_median_15pct'] is False


def test_classify_equivalence_boundaries():
    m = math.log(1.1)
    # 2 learned better, 2 strictly within +/- log(1.1), 1 naive better
    vals = np.array([-0.5, -m - 1e-6, -0.05, 0.0, m + 1e-6])
    res = apg.classify_equivalence(vals)
    assert res['n_units'] == 5
    assert res['n_learned_better'] == 2
    assert res['n_equiv_10pct'] == 2
    assert res['n_naive_better'] == 1
    assert math.isclose(res['frac_equiv_10pct'], 0.4)
    assert math.isclose(res['frac_naive_equiv_or_better'], 0.6)


def test_physical_smoothness_circle_invariance():
    # On a circle of radius R traversed at constant speed for arc length L:
    # |d^2 y / ds^2| = 1 / R and |d^3 y / ds^3| = 1 / R^2 regardless of arc length L.
    R = 0.25
    for theta_max in (math.pi, 2.0 * math.pi):
        L = R * theta_max
        t = np.linspace(0.0, theta_max, 400)
        y = np.stack([0.5 + R * np.cos(t), 0.5 + R * np.sin(t)], axis=1)
        d2 = np.diff(y, n=2, axis=0) * (len(y) - 1) ** 2
        d3 = np.diff(y, n=3, axis=0) * (len(y) - 1) ** 3
        acc_c = float(np.sqrt(np.mean(np.sum(d2 ** 2, axis=1))))
        jerk_c = float(np.sqrt(np.mean(np.sum(d3 ** 2, axis=1))))
        acc_ph, jerk_ph = apg.compute_physical_smoothness(acc_c, jerk_c, L)
        assert abs(acc_ph - 1.0 / R) / (1.0 / R) < 1e-3
        assert abs(jerk_ph - 1.0 / (R ** 2)) / (1.0 / (R ** 2)) < 1e-3


def test_visit_fast_all_matches_variant_runner():
    import torch
    import variant_runner as vr
    from exploration_optimierung.mission import LENGTH_UNIT as _LU

    args, _, _ = vr.build_strategy_args('ucb_tuned_svgd0', 'cpu')
    bw = float(args.visit_bandwidth)
    hl = float(args.visit_halflife * _LU)

    rng = np.random.default_rng(7)
    n_rounds = 4
    pts_per_round = 30
    steps = rng.normal(0.0, 0.03, size=(n_rounds * pts_per_round, 2))
    pxy = np.clip(0.5 + np.cumsum(steps, axis=0), 0.05, 0.95).astype(np.float32)
    prnd = np.repeat(np.arange(n_rounds, dtype=np.int32), pts_per_round)

    fast = apg.visit_fast_all(pxy, prnd, n_rounds, bw, hl, res=64)
    assert fast[0] is None
    for r in range(1, n_rounds):
        ref = vr._visit_field(torch.from_numpy(pxy[prnd < r]).float(), args, torch.device('cpu')).numpy()
        max_rel = float(np.max(np.abs(ref - fast[r])) / max(float(np.max(ref)), 1e-8))
        assert max_rel < 1e-5


def test_round_target_phi_matches_acb():
    import torch
    import variant_runner as vr
    import apply_cfm_belief as acb

    args, _, _ = vr.build_strategy_args('ucb_tuned_svgd0', 'cpu')
    rng = np.random.default_rng(19)
    mu = rng.normal(0.1, 0.4, size=(64, 64)).astype(np.float32)
    sd = np.abs(rng.normal(0.4, 0.15, size=(64, 64))).astype(np.float32) + 0.05
    visit = np.abs(rng.normal(2.0, 0.8, size=(64, 64))).astype(np.float32)
    for kap in (3.0, 1.0, 0.3):
        args.kappa = kap
        ref, _ = acb.debt_density(torch.from_numpy(mu), torch.from_numpy(sd), torch.from_numpy(visit), kap, args)
        got = apg.round_target_phi(mu, sd, visit, kap, args)
        assert float(np.max(np.abs(ref.numpy() - got))) < 1e-6

    # Round-0 (visit=None) uniform prior check -> G0 area == 1.0 and entropy == 1.0
    zero_mu = np.zeros((64, 64), dtype=np.float32)
    const_sd = np.ones((64, 64), dtype=np.float32)
    phi0 = apg.round_target_phi(zero_mu, const_sd, None, 3.0, args)
    assert math.isclose(apg.support_area_fraction(phi0), 1.0)
    assert math.isclose(apg.normalized_entropy(phi0), 1.0, rel_tol=1e-9)


def test_val_duplicate_density_merge():
    assert apg.density_unit('A', True) == apg.density_unit('greek_upper_0', True)
    assert apg.density_unit('A', False) != apg.density_unit('greek_upper_0', False)
    assert apg.density_unit('digit_5', True) == 'digit_5'


def test_vectorized_boot_ci_matches_stats():
    import stats as st
    rng = np.random.default_rng(123)
    vals = rng.normal(0.5, 1.0, size=25)
    est, lo, hi = apg._boot_ci_median(vals, seed=7, n_boot=5000)
    ref = st.cluster_bootstrap_ci(vals, stat=np.median, n_boot=5000, seed=7)
    assert math.isclose(est, ref['estimate'], rel_tol=1e-12)
    assert abs(lo - ref['lo']) < 0.05
    assert abs(hi - ref['hi']) < 0.05
