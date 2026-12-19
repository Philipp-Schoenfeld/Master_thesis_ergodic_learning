"""Tests for the equal-distance control in db_quality_probe (shorter, longer and equal-length refinements)."""
from __future__ import annotations

import numpy as np
import pytest

from db_quality_probe import matched_distance, prefix_by_length


def _line(length: float, n: int = 128) -> np.ndarray:
    """A straight (1, n, 2) segment from (0.1, 0.5) with the given length, non-uniformly parametrized."""
    u = np.linspace(0.0, 1.0, n) ** 2
    return np.stack([0.1 + length * u, np.full(n, 0.5)], axis=1)[None].astype(np.float32)


def _end_x(c: np.ndarray) -> float:
    return float(c[0, -1, 0])


@pytest.mark.parametrize("la, lb", [(0.6, 0.4), (0.4, 0.6), (0.5, 0.5)])
def test_matched_distance_uses_common_length_for_both(la, lb):
    seen = []
    common, sa, sb = matched_distance(_line(la), _line(lb), lambda c: (seen.append(c), _end_x(c))[1])
    assert common == pytest.approx(min(la, lb), rel=1e-5)
    # both curves were cut to the same distance and resampled identically
    assert sa == pytest.approx(0.1 + min(la, lb), abs=1e-5)
    assert sb == pytest.approx(sa, abs=1e-6)
    assert seen[0].shape == seen[1].shape == (1, 128, 2)
    np.testing.assert_allclose(seen[0], seen[1], atol=1e-5)


def test_prefix_is_uniform_in_arc_length():
    p = prefix_by_length(_line(0.6), 0.3)[0]
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    np.testing.assert_allclose(steps, 0.3 / 127, rtol=1e-3)


def test_prefix_refuses_longer_than_curve():
    with pytest.raises(ValueError):
        prefix_by_length(_line(0.4), 0.5)
