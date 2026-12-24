"""Unit tests for analyze_raw_vs_refined_mechanism.py."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_RES_DIR = _THIS_DIR.parent
if str(_RES_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_RES_DIR.parent))

from research_2026_12 import analyze_raw_vs_refined_mechanism as arm  # noqa: E402


def test_sample_grid_bilinear_exact_corners_and_orientation():
    # grid[iy, ix] = 10 * y + x where x = ix/(R-1), y = iy/(R-1)
    ax = np.linspace(0.0, 1.0, 64)
    gy, gx = np.meshgrid(ax, ax, indexing='ij')
    grid = 10.0 * gy + gx
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.37, 0.81]])
    vals = arm.sample_grid_bilinear(grid, pts)
    expected = 10.0 * pts[:, 1] + pts[:, 0]
    assert np.allclose(vals, expected, atol=1e-12)


def test_turning_per_m_straight_vs_right_angle():
    straight = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])
    assert math.isclose(arm.compute_turning_per_m(straight, 1.0), 0.0, abs_tol=1e-12)

    bend = np.array([[0.0, 0.0], [0.5, 0.0], [0.5, 0.5]])
    assert math.isclose(arm.compute_turning_per_m(bend, 1.0), math.pi / 2.0, rel_tol=1e-12)


def test_within_round_self_overlap_detects_loopback():
    # Straight line at ds=0.078 -> 0 self-overlap within r=0.04
    xs = np.linspace(0.1, 0.9, 11)
    line = np.stack([xs, np.full_like(xs, 0.5)], axis=-1)
    assert arm.compute_within_round_self_overlap(line, radius=0.04, min_gap=2) == 0.0

    # Folded back onto earlier point -> non-zero self-overlap
    folded = np.vstack([line[:5], line[3::-1]])
    ov = arm.compute_within_round_self_overlap(folded, radius=0.04, min_gap=2)
    assert ov > 0.3


def test_visit_field_fast_matches_direct_gaussian():
    obs = np.array([[0.25, 0.75], [0.60, 0.30]])
    v_fast = arm._visit_field_fast(obs, sigma=0.05)
    # Direct computation on GRID_PTS
    d2 = np.sum((arm.GRID_PTS[:, None, :] - obs[None, :, :]) ** 2, axis=-1)
    v_ref = np.sum(np.exp(-0.5 * d2 / (0.05 ** 2)), axis=1).reshape(64, 64)
    v_ref = v_ref / v_ref.max()
    assert np.allclose(v_fast, v_ref, atol=1e-12)


def test_method_to_stem_roundtrip_examples():
    assert arm.method_to_stem('dit630@0') == 'dit630_0'
    assert arm.method_to_stem('dit630+A25') == 'dit630_A25'
    assert arm.method_to_stem('igreedy') == 'igreedy'
