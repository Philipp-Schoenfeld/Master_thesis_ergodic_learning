"""Tests for analyze_e1_truth.py on synthetic paths and missions (CPU, seconds)."""
import math
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from research_2026_12 import analyze_e1_truth as t  # noqa: E402
from research_2026_12 import run_blind_missions as rbm  # noqa: E402,F401  (sets the module paths)


def test_prefix_cuts_at_the_exact_distance():
    path = np.array([[0.0, 0.0], [0.4, 0.0], [0.4, 0.4]])
    x = t.prefix(path, 0.6)
    assert np.allclose(x[-1], [0.4, 0.2])
    assert np.linalg.norm(np.diff(x, axis=0), axis=1).sum() == pytest.approx(0.6)
    assert t.prefix(path, 0.9) is None
    assert np.allclose(t.prefix(path, 0.8), path)


def test_energy_uses_the_grid_orientation_of_the_missions():
    # one bump at x = 0.75, y = 0.25 with truth[iy, ix]; the sensor of the missions must agree
    import torch
    import solver_adapters as sa
    from common.observation import sample_field
    axis = np.linspace(0, 1, 96)
    gy, gx = np.meshgrid(axis, axis, indexing='ij')
    truth = np.exp(-((gx - 0.75) ** 2 + (gy - 0.25) ** 2) / (2 * 0.06 ** 2))
    at = lambda x, y: float(sample_field(torch.as_tensor(truth), torch.tensor([[x, y]], dtype=torch.float64))[0])  # noqa: E731
    assert at(0.75, 0.25) > 0.99 and at(0.25, 0.75) < 0.01
    coeffs = sa.compute_phi_k(truth)
    a = np.linspace(0, 40 * np.pi, 20000)
    spiral = 0.1 * (a / a[-1])[:, None] * np.stack([np.cos(a), np.sin(a)], 1)
    e = lambda c: float(sa.ergodic_arclen_batch((spiral + c)[None], *coeffs)[0])  # noqa: E731
    assert e([0.75, 0.25]) < 0.2 * e([0.25, 0.75])


def test_missing_mission_is_rejected():
    ms = [_mission('ak', f's{i}', 0, m, 10.0) for m in ('dit630@0', 'lawn') for i in range(3)]
    t.require_complete(ms)
    with pytest.raises(SystemExit, match='incomplete'):
        t.require_complete(ms[:-1])


def _mission(kernel, shape, seed, method, value):
    m = dict(kernel=kernel, shape=shape, seed=seed, method=method, time90=value, rec90=True, time75=value,
             rec75=True)
    for d in t.HORIZONS:
        m.update({f'H_{d}': value / 100, f'Earc_{d}': value, f'Epar_{d}': value})
    return m


def test_contrasts_holm_family_and_missing_pairs():
    level = {m: 10.0 + i for i, m in enumerate(t.RAW + t.BASELINES + ('dit630+A25', 'unet630+A25', 'old500+A25'))}
    rng = np.random.default_rng(0)
    ms = [_mission('ak', f's{i}', s, m, v * rng.uniform(0.99, 1.01)) for m, v in level.items()
          for i in range(12) for s in range(2)]
    next(m for m in ms if m['method'] == 'dit630@0')['H_60'] = math.nan
    rows = t.all_contrasts(ms, 60.0, {}, 200)
    fam = [r for r in rows if r['family'] == 'raw_vs_baseline' and r['endpoint'] == 'log_E_30']
    assert len(fam) == 15 and all(r['family_size'] == 15 and r['p_holm'] >= r['p'] for r in fam)
    assert all(r['factor'] < 1 for r in fam)      # raw networks are the better methods here
    h60 = [r for r in rows if r['endpoint'] == 'H_60' and r['family'] == 'raw_vs_baseline']
    assert {r['n_pairs'] for r in h60 if r['method_a'] == 'dit630@0'} == {23}
    assert {r['n_pairs'] for r in h60 if r['method_a'] == 'old500@0'} == {24}
    agree = t.rank_agreement(ms, {}, 200)
    assert agree[0]['median_rho'] > 0.95          # both quantities rank the methods alike
