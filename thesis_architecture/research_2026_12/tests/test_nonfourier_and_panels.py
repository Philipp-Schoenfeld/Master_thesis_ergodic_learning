"""Unit tests for Section 7a non-Fourier metric check and 25-shape overview panels."""
from __future__ import annotations

import csv
import json
import pathlib
import sys

import numpy as np
import pytest

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(_HERE.parents[1]))

from research_2026_12 import analyze_nonfourier_and_panels as nf  # noqa: E402


def _bimodal_grid64() -> np.ndarray:
    c = (np.arange(64, dtype=np.float64) + 0.5) / 64.0
    gx, gy = np.meshgrid(c, c, indexing='xy')
    g1 = np.exp(-((gx - 0.25) ** 2 + (gy - 0.50) ** 2) / (2 * 0.05 ** 2))
    g2 = np.exp(-((gx - 0.75) ** 2 + (gy - 0.50) ** 2) / (2 * 0.05 ** 2))
    g = g1 + g2
    return g / g.sum()


def test_resample_arclen_equidistant_and_degenerate():
    # L-shaped path of total length 1.0 (0.5 horizontal + 0.5 vertical)
    xy = np.array([[0.0, 0.0], [0.5, 0.0], [0.5, 0.5]], dtype=np.float64)
    res = nf.resample_arclen(xy, m=11)
    assert res.shape == (11, 2)
    segs = np.hypot(np.diff(res[:, 0]), np.diff(res[:, 1]))
    np.testing.assert_allclose(segs, 0.1, atol=1e-12)
    np.testing.assert_allclose(res[5], [0.5, 0.0], atol=1e-12)

    # Degenerate zero-length path
    deg = np.array([[0.3, 0.4], [0.3, 0.4]], dtype=np.float64)
    res_deg = nf.resample_arclen(deg, m=8)
    assert res_deg.shape == (8, 2)
    np.testing.assert_allclose(res_deg, np.tile([0.3, 0.4], (8, 1)))


def test_block_sum_32_conserves_mass():
    g = _bimodal_grid64()
    p32 = nf.block_sum_32(g)
    assert p32.shape == (32, 32)
    assert np.isclose(p32.sum(), 1.0, atol=1e-12)
    assert np.all(p32 >= 0.0)
    # Left half and right half must be symmetric
    np.testing.assert_allclose(p32[:, :16].sum(), 0.5, atol=1e-12)


def test_mmd_and_sinkhorn_zero_and_bimodal_ordering():
    g = _bimodal_grid64()
    cache = nf.TargetMetricCache(g)
    loss_fn = nf._make_sinkhorn_loss()

    # Exact target support with matching weights -> MMD == 0
    mmd_zero = cache.mmd(cache.y64, weights=cache.wy64)
    assert mmd_zero < 1e-12

    # Bimodal-covering trajectory vs single-mode-only trajectory
    t = np.linspace(0.0, 2.0 * np.pi, 64)
    mode1 = np.stack([0.25 + 0.05 * np.cos(t), 0.50 + 0.05 * np.sin(t)], axis=-1)
    mode2 = np.stack([0.75 + 0.05 * np.cos(t), 0.50 + 0.05 * np.sin(t)], axis=-1)
    both = np.concatenate([mode1, mode2], axis=0)
    one_only = np.concatenate([mode1, mode1], axis=0)
    far_away = np.stack([0.10 + 0.01 * np.cos(np.linspace(0, 2 * np.pi, 128)),
                         0.10 + 0.01 * np.sin(np.linspace(0, 2 * np.pi, 128))], axis=-1)

    m_both = cache.mmd(both)
    m_one = cache.mmd(one_only)
    m_far = cache.mmd(far_away)
    assert 0.0 < m_both < m_one < m_far

    s_vals = cache.sinkhorn_batch(np.stack([both, one_only, far_away], axis=0), loss_fn)
    assert s_vals.shape == (3,)
    assert 0.0 <= s_vals[0] < s_vals[1] < s_vals[2]


def test_analyze_nonfourier_synthetic_end_to_end_and_duplicate_merge(tmp_path: pathlib.Path):
    g = _bimodal_grid64()
    t = np.linspace(0.0, 2.0 * np.pi, 64)
    mode1 = np.stack([0.25 + 0.05 * np.cos(t), 0.50 + 0.05 * np.sin(t)], axis=-1)
    mode2 = np.stack([0.75 + 0.05 * np.cos(t), 0.50 + 0.05 * np.sin(t)], axis=-1)
    good_xy = np.concatenate([mode1, mode2], axis=0).tolist()
    bad_xy = np.concatenate([mode1, mode1], axis=0).tolist()

    # Build a tiny synthetic VAL run with duplicate densities A and greek_upper_0 plus a third shape
    run_dir = tmp_path / 'e2_syn'
    (run_dir / 'cells').mkdir(parents=True)
    shapes = ['A', 'greek_upper_0', 'digit_5', 'rand_gmm_1']
    truths = {'VAL': {s: g for s in shapes}}

    idx = 0
    for sh in shapes:
        for meth, xy, e_arc, e_par in (
            ('dit630', good_xy, 0.10, 0.12),
            ('tsp_fill', bad_xy, 0.50, 0.45),
        ):
            rows = [dict(
                shape=sh, seed=0, method=meth, pool=16, stage='S1', solver='none',
                iterations=0, E_arclen=e_arc, E_param=e_par, length=4.5,
                jerk_constant=100.0, winner_xy=xy,
            )]
            (run_dir / 'cells' / f'cell_{idx:03d}.json').write_text(json.dumps(rows), encoding='utf-8')
            idx += 1

    out_dir = tmp_path / 'out'
    res = nf.analyze_nonfourier([('VAL', run_dir, 'VAL')], out_dir, truth_by_panel=truths, n_boot=50)
    assert (out_dir / 'rq2_nonfourier_summary.csv').is_file()
    assert (out_dir / 'rq2_nonfourier_correlations.csv').is_file()
    assert (out_dir / 'rq2_nonfourier_contrasts.csv').is_file()
    assert (out_dir / 'fig_rq2_nonfourier_comparison.png').is_file()

    # A and greek_upper_0 must merge into 1 unit -> 3 units total (not 4)
    c_rows = [r for r in res['contrasts'] if r['learned'] == 'dit630' and r['baseline'] == 'tsp_fill']
    assert len(c_rows) == 4  # sinkhorn_32, mmd_64, E_arclen, E_param
    for r in c_rows:
        assert r['n_units'] == 3
        assert r['median_ratio'] < 1.0
        assert r['same_direction_vs_E_arclen'] is True
        assert r['same_direction_vs_E_param'] is True


def test_plot_panel25_rq2_smoke(tmp_path: pathlib.Path):
    g = _bimodal_grid64()
    shapes = [f's{i}' for i in range(25)]
    truths = {s: g for s in shapes}
    xy = np.stack([np.linspace(0.2, 0.8, 32), np.full(32, 0.5)], axis=-1)
    cell_rows = [
        dict(shape='s0', seed=0, method='dit630', regime='N16_S1', E_arclen=0.4, winner_xy=xy),
        dict(shape='s0', seed=0, method='dit630', regime='N16_A100', E_arclen=0.1, winner_xy=xy),
    ]
    out_png = tmp_path / 'panel.png'
    nf.plot_panel25_rq2('VAL', shapes, truths, cell_rows, out_png, seed=0)
    assert out_png.is_file() and out_png.stat().st_size > 1000


def test_cli_help():
    with pytest.raises(SystemExit) as exc:
        nf.main(['--help'])
    assert exc.value.code == 0
