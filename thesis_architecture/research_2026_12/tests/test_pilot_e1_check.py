"""Tests for the E1 pilot calibration check (pilot_e1_check.py)."""
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from research_2026_12 import pilot_e1_check as pc  # noqa: E402


def test_truncate_interpolates_at_dmax():
    pts = pc.truncate([0, 50, 70], [1.0, 0.5, 0.3], 60)
    assert pts[:2] == [(0, 1.0), (50, 0.5)]
    assert pts[-1][0] == 60 and pts[-1][1] == pytest.approx(0.4)
    assert len(pts) == 3


def test_sustained_requires_staying_above_threshold():
    assert pc.sustained([(0, 0.0), (10, 0.95), (20, 0.85), (30, 0.92), (40, 0.93)], 0.9) == 30
    assert pc.sustained([(0, 0.0), (10, 0.95), (20, 0.85)], 0.9) is None


def test_summarize_uses_frozen_reference_and_counts_unrecovered():
    href = {"rbf": {"s": {"H0": 1.0, "H_ref": 0.0}}}
    rows = [dict(kernel="rbf", shape="s", method="m", round=str(i), cum_dist=str(d),
                 hellinger=str(h), t_round="1.0")
            for i, (d, h) in enumerate([(30, 0.05), (65, 0.05)])]
    rows += [dict(kernel="rbf", shape="s", method="n", round="0", cum_dist="65",
                  hellinger="0.5", t_round="2.0")]
    out = {o["method"]: o for o in pc.summarize(rows, href)}
    assert out["m"]["D_star_sustained"] == 30 and out["m"]["r_dmax"] == pytest.approx(0.95)
    assert out["n"]["D_star_sustained"] is None and out["n"]["wall_s"] == 2.0
    assert out["n"]["reached_dmax"]
