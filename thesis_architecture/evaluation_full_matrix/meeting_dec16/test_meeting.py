"""Regression tests for the five-round active-sensing analysis."""
import unittest
import numpy as np
import pandas as pd
from analyze import enrich, family


class RoundTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(dict(
            kernel="ak", solver="tsvec", shape="A", method="dit630", variant=0,
            round=range(5), seg_len=[1., 2., 0., 1., 1.], path_len=[1., 3., 3., 4., 5.],
            belief_rmse=[.4, .2, .2, .25, .1], E_truth=1., swept06=.5, t_round=.5))

    def test_group_reset_order_and_stationary_round(self):
        rows = pd.concat([self.frame, self.frame.assign(variant=1)]).sample(frac=1, random_state=7)
        data = enrich(rows)
        np.testing.assert_allclose(data.rmse_gain_per_unit, [np.nan, .1, np.nan, -.05, .15] * 2)
        np.testing.assert_allclose(data.time_so_far, [.5, 1, 1.5, 2, 2.5] * 2)

    def test_invalid_inputs(self):
        for bad in [self.frame.iloc[1:], pd.concat([self.frame, self.frame.iloc[:1]]),
                    self.frame.assign(seg_len=1.), self.frame.assign(belief_rmse=np.nan)]:
            with self.assertRaises(ValueError):
                enrich(bad)

    def test_classes(self):
        self.assertEqual(family("rand_gmm_complex_20"), "Mixtures")
        self.assertEqual(family("line_1"), "Lines")
        self.assertEqual(family("islands_0"), "Islands")
        with self.assertRaises(ValueError):
            family("unknown")

    def test_pilot(self):
        data = enrich(pd.read_csv("pilot.csv"))
        self.assertEqual(len(data), 3250)
        self.assertEqual(data.delta_belief_rmse.isna().sum(), 650)
        self.assertTrue(data.groupby(["kernel","solver","method"])["shape"].nunique().eq(25).all())

    def test_guidance(self):
        data = pd.read_csv("active_guidance.csv")
        self.assertEqual(len(data), 60)
        self.assertTrue((data.calls == np.where(data.weight == 0., 0, 5)).all())
        self.assertFalse(data.pivot(index=["shape","round"], columns="weight", values="E_truth").isna().any().any())


if __name__ == "__main__":
    unittest.main()
