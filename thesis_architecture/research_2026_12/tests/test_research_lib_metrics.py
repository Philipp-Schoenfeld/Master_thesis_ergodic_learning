"""Tests for horizons, belief_metrics, recovery and stats (W3-0)."""
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from research_2026_12 import belief_metrics as bm  # noqa: E402
from research_2026_12 import horizons as hz  # noqa: E402
from research_2026_12 import recovery as rc  # noqa: E402
from research_2026_12 import stats as st  # noqa: E402

_ARCH = pathlib.Path(__file__).resolve().parents[2]


class HorizonTests(unittest.TestCase):
    def test_interpolation_on_synthetic_case(self):
        # Rounds of length 4, 2 (short winner), 5 -> round ends at 0, 4, 6, 11.
        cum = hz.cumulative_from_rounds([4.0, 2.0, 5.0])
        np.testing.assert_allclose(cum, [0, 4, 6, 11])
        vals = np.array([1.0, 0.6, 0.5, 0.0])
        h = np.array([0, 2, 4, 5, 6, 8.5, 11, 12])
        lin = hz.interp_to_horizons(cum, vals, h)
        np.testing.assert_allclose(lin[:7], [1.0, 0.8, 0.6, 0.55, 0.5, 0.25, 0.0])
        self.assertTrue(np.isnan(lin[7]), 'beyond realized distance must be censored, not extrapolated')
        step = hz.interp_to_horizons(cum, vals, h, mode='step')
        np.testing.assert_allclose(step[:7], [1.0, 1.0, 0.6, 0.6, 0.5, 0.5, 0.0])

    def test_zero_length_round_keeps_latest_value(self):
        cum = hz.cumulative_from_rounds([3.0, 0.0, 3.0])
        vals = np.array([1.0, 0.5, 0.4, 0.1])
        self.assertAlmostEqual(float(hz.interp_to_horizons(cum, vals, [3.0])[0]), 0.4)

    def test_budget_conformity(self):
        r = hz.budget_conformity([5.0, 4.8, 4.7, 3.0], 5.0)
        np.testing.assert_array_equal(r['conforming'], [True, True, False, False])
        self.assertEqual(r['fraction'], 0.5)
        r2 = hz.budget_conformity([6.0, 5.0], [6.2, 5.0])  # per-round budget (lawn approach)
        np.testing.assert_array_equal(r2['conforming'], [True, True])

    def test_grid_and_mask(self):
        g = hz.horizon_grid(60, 1.0)
        self.assertEqual(g.size, 61)
        self.assertEqual(g[-1], 60.0)
        m = hz.observation_mask([0.5, 1.0, 1.5], 1.0)
        np.testing.assert_array_equal(m, [True, True, False])

    def test_spaced_points_continue_across_rounds(self):
        ds = 0.25
        r1 = np.array([[0, 0], [1.0, 0]])            # length 1.0
        r2 = np.array([[1.0, 0], [1.0, 0.6]])        # length 0.6
        p1, d1, nxt = hz.spaced_points(r1, ds, 0.0, ds)
        np.testing.assert_allclose(d1, [0.25, 0.5, 0.75, 1.0])
        np.testing.assert_allclose(p1[:, 0], [0.25, 0.5, 0.75, 1.0])
        p2, d2, nxt2 = hz.spaced_points(r2, ds, 1.0, nxt)
        np.testing.assert_allclose(d2, [1.25, 1.5])
        np.testing.assert_allclose(p2, [[1.0, 0.25], [1.0, 0.5]])
        self.assertAlmostEqual(nxt2, 1.75)
        p3, d3, nxt3 = hz.spaced_points(np.array([[1.0, 0.6], [1.0, 0.65]]), ds, 1.6, nxt2)
        self.assertEqual(p3.shape, (0, 2))
        self.assertAlmostEqual(nxt3, 1.75)
        self.assertAlmostEqual(hz.polyline_length(r2), 0.6)


class BeliefMetricTests(unittest.TestCase):
    def test_normalization_clips_and_handles_zero_prior(self):
        p0 = bm.normalize_density(np.zeros((4, 4)))
        np.testing.assert_allclose(p0, 1 / 16)
        mu = np.array([[1.0, -1.0], [3.0, 0.0]])
        p = bm.normalize_density(mu, alpha=0.0)
        np.testing.assert_allclose(p, [[0.25, 0.0], [0.75, 0.0]])
        pa = bm.normalize_density(mu, alpha=0.1)
        np.testing.assert_allclose(pa, 0.9 * np.array([[0.25, 0], [0.75, 0]]) + 0.1 / 4)
        self.assertAlmostEqual(pa.sum(), 1.0)
        self.assertAlmostEqual(bm.negative_mass_fraction(mu), 1 / 5)

    def test_kl_and_hellinger_match_hand_computation(self):
        p = np.array([0.5, 0.25, 0.25])
        q = np.array([0.25, 0.25, 0.5])
        kl_hand = 0.5 * math.log(2) + 0 + 0.25 * math.log(0.5)
        self.assertAlmostEqual(bm.kl(p, q), kl_hand, places=12)
        self.assertAlmostEqual(bm.kl(q, p), 0.25 * math.log(0.5) + 0.5 * math.log(2), places=12)
        h_hand = math.sqrt(0.5 * ((math.sqrt(.5) - math.sqrt(.25)) ** 2 * 2))
        self.assertAlmostEqual(bm.hellinger(p, q), h_hand, places=12)
        self.assertAlmostEqual(bm.hellinger(p, p), 0.0)
        disjoint = bm.hellinger(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
        self.assertAlmostEqual(disjoint, 1.0)
        with self.assertRaises(ValueError):
            bm.kl(np.array([1.0, 0.0]), np.array([0.5, 0.5]))

    def test_belief_change_direction(self):
        mu_prev = np.zeros((2, 2))                 # prior -> uniform
        mu_t = np.array([[3.0, 1.0], [0.0, 0.0]])
        a = 1e-3
        pt = (1 - a) * np.array([0.75, 0.25, 0, 0]) + a / 4
        u = np.full(4, 0.25)
        self.assertAlmostEqual(bm.belief_change(mu_t, mu_prev), float(np.sum(pt * np.log(pt / u))), places=12)

    def test_rmse_capture_and_uncertainty(self):
        mu = np.array([[1.0, 0.0], [0.0, 0.0]])
        truth = np.array([[1.0, 0.0], [0.0, 2.0]])
        self.assertAlmostEqual(bm.belief_rmse(mu, truth), 1.0)
        # Top 50 % cells by belief: (0,0) and, tie broken by index, (0,1) -> truth mass 1/3.
        self.assertAlmostEqual(bm.captured_truth_mass(mu, truth, top_frac=0.5), 1 / 3)
        self.assertAlmostEqual(bm.uncertainty_proxy(np.array([[1.0, 2.0]])), 5.0)

    def test_joint_info_gain_matches_conditional_formula(self):
        import torch
        ls, s = 0.1, 0.05

        def k(a, b):
            return torch.exp(-0.5 * torch.cdist(a, b).pow(2) / ls ** 2)

        rng = np.random.default_rng(0)
        Xo, Xn = rng.uniform(size=(6, 2)), rng.uniform(size=(4, 2))
        to = lambda x: torch.as_tensor(x, dtype=torch.float64)  # noqa: E731
        Koo, Kon, Knn = k(to(Xo), to(Xo)), k(to(Xo), to(Xn)), k(to(Xn), to(Xn))
        Kc = Knn - Kon.T @ torch.linalg.solve(Koo + s ** 2 * torch.eye(6, dtype=torch.float64), Kon)
        direct = 0.5 * float(torch.logdet(torch.eye(4, dtype=torch.float64) + Kc / s ** 2))
        self.assertAlmostEqual(bm.joint_info_gain(k, Xo, Xn, s), direct, places=8)
        # Chain rule: gain(all | none) = gain(old | none) + gain(new | old).
        total = bm.joint_info_gain(k, np.zeros((0, 2)), np.vstack([Xo, Xn]), s)
        self.assertAlmostEqual(total, bm.joint_info_gain(k, np.zeros((0, 2)), Xo, s) + direct, places=8)
        self.assertEqual(bm.joint_info_gain(k, Xo, np.zeros((0, 2)), s), 0.0)

    def test_joint_info_gain_with_project_gp_kernel(self):
        sys.path.insert(0, str(_ARCH / 'exploration'))
        import torch
        from common.belief import GPBelief
        b = GPBelief(grid_res=8, lengthscale=0.08, noise=0.05, dtype=torch.float64)
        X = np.random.default_rng(1).uniform(size=(5, 2))
        g = bm.joint_info_gain(b._k, np.zeros((0, 2)), X, 0.05)
        self.assertGreater(g, 0.0)
        # Attentive Kernel (float32 network): same call with input_dtype, round-t kernel for both sets.
        from common.ak_belief import AKBelief
        ak = AKBelief(fit_iters=0, grid_res=8, noise=0.05)
        g_ak = bm.joint_info_gain(ak._k, X[:3], X[3:], 0.05, input_dtype=torch.float32)
        self.assertTrue(np.isfinite(g_ak) and g_ak > 0.0)

    def test_belief_row_keys(self):
        rng = np.random.default_rng(0)
        mu, sd, truth = rng.normal(size=(8, 8)), rng.uniform(size=(8, 8)), rng.uniform(size=(8, 8))
        row = bm.belief_row(mu, sd, truth)
        self.assertTrue(math.isnan(row['belief_change']))
        self.assertTrue(0 <= row['hellinger'] <= 1)
        row2 = bm.belief_row(mu, sd, truth, mu_prev=np.zeros((8, 8)))
        self.assertGreater(row2['belief_change'], 0)


class RecoveryTests(unittest.TestCase):
    H = np.arange(0.0, 7.0)  # horizons 0..6, d_max = 6

    def test_sustained_vs_first_hit(self):
        r = np.array([0.0, 0.5, 0.95, 0.8, 0.92, 0.93, 0.97])
        res = rc.sustained_recovery(self.H, r, 0.9, d_max=6)
        self.assertTrue(res.recovered)
        self.assertEqual(res.time, 4.0)
        self.assertEqual(res.first_hit, 2.0)
        self.assertFalse(res.admin_censored)

    def test_drop_at_end_is_not_recovered(self):
        r = np.array([0.0, 0.95, 0.95, 0.95, 0.95, 0.95, 0.85])
        res = rc.sustained_recovery(self.H, r, 0.9, d_max=6)
        self.assertFalse(res.recovered)
        self.assertEqual(res.time, 6.0)
        self.assertEqual(res.first_hit, 1.0)

    def test_admin_censoring(self):
        r = np.array([0.0, 0.5, 0.95, 0.96, np.nan, np.nan, np.nan])
        strict = rc.sustained_recovery(self.H, r, 0.9, d_max=6)
        self.assertFalse(strict.recovered)
        self.assertTrue(strict.admin_censored)
        self.assertEqual(strict.time, 3.0)
        lenient = rc.sustained_recovery(self.H, r, 0.9, d_max=6, require_full_followup=False)
        self.assertTrue(lenient.recovered)
        self.assertEqual(lenient.time, 2.0)
        with self.assertRaises(ValueError):
            rc.sustained_recovery(self.H, np.array([0, np.nan, 1, 1, 1, 1, 1.0]), 0.9, d_max=6)

    def test_recovery_ratio(self):
        np.testing.assert_allclose(rc.recovery_ratio([0.5, 0.2], 0.6, 0.2), [0.25, 1.0])
        with self.assertRaises(ValueError):
            rc.recovery_ratio(0.3, 0.2, 0.2)

    def test_rmdt_never_averages_only_successes(self):
        times = np.array([10.0, 20.0, 60.0, 60.0])
        events = np.array([True, True, False, False])
        rmdt = rc.rmdt_conservative(times, events, tau=60)
        self.assertAlmostEqual(rmdt, (10 + 20 + 60 + 60) / 4)
        self.assertNotAlmostEqual(rmdt, np.mean(times[events]))
        # Without admin censoring the KM restricted mean equals the simple formula.
        self.assertAlmostEqual(rc.rmst_km(times, events, tau=60), rmdt)
        np.testing.assert_allclose(rc.recovered_fraction_curve(times, events, [5, 10, 20, 60]),
                                   [0, 0.25, 0.5, 0.5])

    def test_km_with_early_censoring(self):
        # Run 3 censored at 15 (admin): KM drops by 1/2 at 20 (2 at risk -> 1 event).
        times = np.array([10.0, 15.0, 20.0, 60.0])
        events = np.array([True, False, True, False])
        knots, S = rc.km_curve(times, events)
        np.testing.assert_allclose(knots, [10, 20])
        np.testing.assert_allclose(S, [0.75, 0.375])
        self.assertAlmostEqual(rc.rmst_km(times, events, 60), 10 + 0.75 * 10 + 0.375 * 40)
        self.assertAlmostEqual(float(rc.km_curve(times, events, grid=[5])[0]), 1.0)
        self.assertGreater(rc.rmdt_conservative(times, events, 60), rc.rmst_km(times, events, 60) - 1e-9)


class StatsTests(unittest.TestCase):
    def test_paired_differences_aggregate_within_shape(self):
        a = {('s1', 0): 3.0, ('s1', 1): 5.0, ('s2', 0): 1.0}
        b = {('s1', 0): 1.0, ('s1', 1): 1.0, ('s2', 0): 2.0}
        units, d = st.paired_unit_differences(a, b)
        self.assertEqual(units, ['s1', 's2'])
        np.testing.assert_allclose(d, [3.0, -1.0])
        with self.assertRaises(ValueError):
            st.paired_unit_differences(a, {('s1', 0): 1.0})

    def test_holm_matches_hand_computation(self):
        res = st.holm([0.01, 0.04, 0.03, 0.20])
        np.testing.assert_allclose(res['p_adj'], [0.04, 0.09, 0.09, 0.20])
        np.testing.assert_array_equal(res['reject'], [True, False, False, False])
        np.testing.assert_allclose(st.holm([0.5, 0.6])['p_adj'], [1.0, 1.0])

    def test_wilcoxon_and_small_n_flag(self):
        d = np.array([1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        r = st.wilcoxon_units(d)
        self.assertLess(r['p'], 0.001)
        self.assertFalse(r['small_n'])
        self.assertTrue(st.wilcoxon_units(d[:5])['small_n'])
        self.assertEqual(st.wilcoxon_units(np.zeros(4))['p'], 1.0)

    def test_cluster_bootstrap_resamples_clusters(self):
        # Two clusters with very different means: the CI of the mean must reflect 2 clusters,
        # i.e. span (almost) both cluster means, not the tight unit-level spread.
        v = np.array([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
        cl = np.array(['a', 'a', 'a', 'b', 'b', 'b'])
        ci_cl = st.cluster_bootstrap_ci(v, cl, stat=np.mean, n_boot=2000)
        ci_unit = st.cluster_bootstrap_ci(v, None, stat=np.mean, n_boot=2000)
        self.assertEqual(ci_cl['n_clusters'], 2)
        self.assertEqual(ci_cl['lo'], 0.0)
        self.assertEqual(ci_cl['hi'], 10.0)
        self.assertGreater(ci_unit['lo'], 0.0)
        self.assertEqual(ci_cl['estimate'], 5.0)

    def test_sign_flip_and_wilson_and_fraction(self):
        r = st.sign_flip_test(np.array([1.0, 1, 1, 1, 1, 1]))
        self.assertAlmostEqual(r['p'], 2 / 64)
        lo, hi = st.wilson_ci(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=3)
        self.assertAlmostEqual(hi, 0.7634, places=3)
        fb = st.fraction_better(np.array([-1.0, -2, 0, 3]), n_boot=200)
        self.assertAlmostEqual(fb['estimate'], (1 + 1 + 0.5 + 0) / 4)


if __name__ == '__main__':
    unittest.main()
