"""Unit tests for Section 7a alternative-explanations audit (CPU only, no run writes)."""
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pytest

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(_HERE.parents[1]))

from research_2026_12 import analyze_alternative_explanations as aae  # noqa: E402
import solver_adapters as sa                                          # noqa: E402


def test_start_support_distance_on_and_off_peak():
    """Grid distance is ~0 at the peak center and matches Euclidean distance off-support."""
    res = 64
    lin = np.linspace(0.0, 1.0, res)
    gx, gy = np.meshgrid(lin, lin, indexing='xy')
    # Sharp Gaussian centered at (0.8, 0.2)
    truth = np.exp(-((gx - 0.8) ** 2 + (gy - 0.2) ** 2) / (2.0 * 0.02 ** 2))
    on = aae.start_support_distance(np.array([0.8, 0.2]), truth)
    off = aae.start_support_distance(np.array([0.1, 0.2]), truth)
    assert on['dist_to_support'] < 0.02
    assert on['p_pct_at_start'] > 0.99
    assert 0.60 < off['dist_to_support'] < 0.72
    assert off['mass_weighted_dist'] > on['mass_weighted_dist'] + 0.5


def test_evaluate_pool_candidates_matches_single_eval():
    """Batch pool evaluator matches single-trajectory solver_adapters evaluation."""
    rng = np.random.default_rng(7)
    cp = rng.uniform(0.1, 0.9, size=(6, 25, 2))
    phi = np.ones((64, 64), dtype=np.float32)
    coeffs = sa.compute_phi_k(phi)
    ev = aae.evaluate_pool_candidates(cp, coeffs)
    assert ev['E_arclen'].shape == (6,)
    assert ev['E_param'].shape == (6,)
    assert ev['length'].shape == (6,)
    xy0 = sa.render_control_points(cp[:1], aae._basis())
    assert math.isclose(ev['E_arclen'][0], float(sa.ergodic_arclen_batch(xy0, *coeffs)[0]), rel_tol=1e-10)
    assert math.isclose(ev['length'][0], float(sa.path_length_batch(xy0)[0]), rel_tol=1e-10)


def test_mission_revisit_metrics_exact_revisit_and_novelty():
    """Exact revisit fraction and nearest-neighbor novelty on synthetic two-round observations."""
    # Round 0: 10 points along y = 0.2; Round 1: 5 points repeating y = 0.2, 5 points at y = 0.8
    x0 = np.linspace(0.1, 0.9, 10)
    r0_pts = np.stack([x0, np.full_like(x0, 0.2)], axis=-1)
    r1_rep = np.stack([x0[:5], np.full(5, 0.2)], axis=-1)
    r1_new = np.stack([x0[5:], np.full(5, 0.8)], axis=-1)
    obs_xy = np.vstack([r0_pts, r1_rep, r1_new])
    obs_round = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    obs_cd = np.linspace(0.5, 10.0, 20)
    rlen = np.array([5.0, 5.0], dtype=np.float64)

    res = aae.mission_revisit_metrics(obs_xy, obs_round, obs_cd, rlen, horizon=60.0)
    assert res['n_obs_by_60'] == 20
    assert math.isclose(res['obs_per_meter'], 2.0, rel_tol=1e-9)
    assert res['n_replans_by_60'] == 2
    assert math.isclose(res['mean_round_len'], 5.0, rel_tol=1e-9)
    assert math.isclose(res['revisit_frac_r04'], 0.5, rel_tol=1e-9)
    assert math.isclose(res['revisit_frac_r08'], 0.5, rel_tol=1e-9)
    assert math.isclose(res['novelty_nn'], 0.3, rel_tol=1e-9)


def test_mission_revisit_metrics_truncates_at_horizon():
    """Observations beyond D = 60 are excluded from revisit and observation-rate metrics."""
    obs_xy = np.array([[0.1, 0.1], [0.2, 0.2], [0.9, 0.9], [0.9, 0.9]], dtype=np.float64)
    obs_round = np.array([0, 1, 2, 2], dtype=np.int64)
    obs_cd = np.array([10.0, 40.0, 65.0, 70.0], dtype=np.float64)
    rlen = np.array([30.0, 30.0, 20.0], dtype=np.float64)
    res = aae.mission_revisit_metrics(obs_xy, obs_round, obs_cd, rlen, horizon=60.0)
    assert res['n_obs_by_60'] == 2
    assert res['n_replans_by_60'] == 2
    assert math.isclose(res['mean_round_len'], 30.0, rel_tol=1e-9)
    assert math.isclose(res['revisit_frac_r04'], 0.0, rel_tol=1e-9)
    assert math.isclose(res['novelty_nn'], math.hypot(0.1, 0.1), rel_tol=1e-9)


def test_unit_mean_map_merges_duplicate_density_equally():
    """Duplicate VAL shapes A and greek_upper_0 merge with equal weight into one unit."""
    pairs = [('A', 1.0), ('A', 3.0), ('greek_upper_0', 5.0), ('greek_upper_0', 7.0), ('digit_5', 10.0)]
    u = aae._unit_mean_map(pairs, {'greek_upper_0': 'A'})
    assert sorted(u.keys()) == ['A', 'digit_5']
    assert math.isclose(u['A'], 4.0, rel_tol=1e-12)
    assert math.isclose(u['digit_5'], 10.0, rel_tol=1e-12)


def test_ols_simple_exact_linear_relation():
    """OLS helper recovers exact intercept, slope, and R^2=1 on noiseless linear data."""
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    y = -5.5 + 2.25 * x
    ic, sl, r2 = aae._ols_simple(x, y)
    assert math.isclose(ic, -5.5, abs_tol=1e-12)
    assert math.isclose(sl, 2.25, abs_tol=1e-12)
    assert math.isclose(r2, 1.0, abs_tol=1e-12)


def test_paired_summary_returns_finite_p_and_factor():
    """_paired_summary extracts Wilcoxon p-value and exponentiated factor cleanly."""
    diffs = {f'u{i}': -math.log(2.0) for i in range(6)}
    res = aae._paired_summary(diffs, n_boot=500, exp_factor=True)
    assert res['n_units'] == 6
    assert res['n_a_better'] == 6
    assert math.isclose(res['factor'], 0.5, rel_tol=1e-9)
    assert 0.0 < res['p_raw'] < 0.05
