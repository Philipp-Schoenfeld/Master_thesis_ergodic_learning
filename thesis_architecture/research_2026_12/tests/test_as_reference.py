"""Tests for the E1.0 reference survey (as_reference.py): geometry, chunking, freezing rule."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from research_2026_12 import as_reference as ar  # noqa: E402


@pytest.mark.parametrize('spacing,expected', [(0.05, 20.0), (0.025, 40.0)])
def test_boustrophedon_covers_domain_with_expected_length(spacing, expected):
    path = ar.boustrophedon(spacing, start=(0.5, 0.5))
    lanes = path[1:]
    assert lanes[:, 0].min() == pytest.approx(spacing / 2) and lanes[:, 0].max() == pytest.approx(1 - spacing / 2)
    ys = np.unique(np.round(lanes[:, 1], 9))
    assert np.allclose(np.diff(ys), spacing)
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    # lanes + turns, plus the approach from (0.5, 0.5) to the first corner
    approach = np.linalg.norm(np.array([0.5, 0.5]) - spacing / 2)
    assert length - approach == pytest.approx(expected - spacing, abs=1e-6)


def test_split_by_length_preserves_path_and_chunk_lengths():
    path = ar.boustrophedon(0.05, start=(0.2, 0.7))
    pieces = ar.split_by_length(path, 5.0)
    seglen = lambda p: np.linalg.norm(np.diff(p, axis=0), axis=1).sum()  # noqa: E731
    total = seglen(path)
    assert sum(seglen(p) for p in pieces) == pytest.approx(total, abs=1e-9)
    assert all(seglen(p) == pytest.approx(5.0, abs=1e-9) for p in pieces[:-1])
    assert len(pieces) == int(np.ceil(total / 5.0))
    for a, b in zip(pieces[:-1], pieces[1:]):            # contiguous
        assert np.allclose(a[-1], b[0])
    assert np.allclose(pieces[0][0], path[0]) and np.allclose(pieces[-1][-1], path[-1])


def _rows(h_coarse, h_dense, h0=0.6):
    rows = []
    for seed, (hc, hd) in enumerate(zip(h_coarse, h_dense)):
        rows.append(dict(kernel='rbf', shape='X', seed=seed, spacing=0.05, H=hc, H0=h0))
        rows.append(dict(kernel='rbf', shape='X', seed=seed, spacing=0.025, H=hd, H0=h0))
    return rows


def test_freeze_keeps_coarse_reference_when_saturated():
    # gap = 0.6 - 0.2 = 0.4; 5 % = 0.02; drop 0.01 -> saturated
    out = ar.freeze(_rows([0.20, 0.21, 0.19], [0.19, 0.20, 0.18]))['rbf']['X']
    assert out['saturated'] and out['spacing_used'] == 0.05
    assert out['H_ref'] == pytest.approx(0.20)
    assert out['accept_below_prior'] and out['accept_spread']     # spread 0.02 < 0.04


def test_freeze_switches_to_dense_reference_when_not_saturated():
    out = ar.freeze(_rows([0.20, 0.21, 0.19], [0.15, 0.16, 0.14]))['rbf']['X']
    assert not out['saturated'] and out['spacing_used'] == 0.025
    assert out['H_ref'] == pytest.approx(0.15)


def test_freeze_flags_large_seed_spread():
    out = ar.freeze(_rows([0.20, 0.30, 0.10], [0.20, 0.30, 0.10]))['rbf']['X']
    assert out['saturated'] and not out['accept_spread']
