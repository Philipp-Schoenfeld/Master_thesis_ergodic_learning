"""Unit tests for analyze_e1_spatial_mechanism.py."""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
_ARCH = _HERE.parent.parent
for p in (_ARCH, _ARCH / 'exploration', _ARCH / 'evaluation_full_matrix'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from attentive_kernel_belief import BatchedAttentiveKernelGP  # noqa: E402
from ergodic_energy_torch import K_DEFAULT, target_coeffs_from_grid  # noqa: E402
from research_2026_12 import analyze_e1_spatial_mechanism as mod  # noqa: E402
from research_2026_12 import belief_metrics as bm  # noqa: E402


def test_exact_h2_and_spectral_additivity():
    spec = mod.make_spectral_basis(res=64, K=K_DEFAULT)
    xy = spec['xy']
    # Synthetic truth with a sharp Gaussian peak at (0.3, 0.7)
    d2 = (xy[:, 0] - 0.3) ** 2 + (xy[:, 1] - 0.7) ** 2
    truth = np.exp(-d2 / (2 * 0.06 ** 2)).reshape(64, 64)
    # Synthetic belief with a shifted peak + background halo
    d2_b = (xy[:, 0] - 0.35) ** 2 + (xy[:, 1] - 0.65) ** 2
    mu = (np.exp(-d2_b / (2 * 0.08 ** 2)) + 0.15 * np.exp(-((xy[:, 0] - 0.8) ** 2 + (xy[:, 1] - 0.2) ** 2) / 0.02)).reshape(64, 64)
    fg = mod.foreground_mask(truth)

    res = mod.decompose_belief(mu, truth, fg, spec)
    # 1. Exact H^2 = H^2_fg + H^2_bg and matches belief_metrics.hellinger
    assert abs((res['h2_fg'] + res['h2_bg']) - res['h2_total']) < 1e-14
    expected_h = bm.hellinger(bm.normalize_density(truth), bm.normalize_density(mu))
    assert abs(res['hellinger'] - expected_h) < 1e-13
    # 2. Exact spectral band additivity and match with ErgodicEnergy target_coeffs
    assert abs((res['e_belief_low'] + res['e_belief_mid'] + res['e_belief_high']) - res['e_belief_total']) < 1e-12
    p_b = bm.normalize_density(mu)
    p_t = bm.normalize_density(truth)
    k_t = torch.as_tensor(spec['k_idx'], dtype=torch.float64)
    c_b = target_coeffs_from_grid(torch.as_tensor(p_b, dtype=torch.float64), k_t).numpy()
    c_t = target_coeffs_from_grid(torch.as_tensor(p_t, dtype=torch.float64), k_t).numpy()
    e_ref = float(0.5 * 600.0 * np.sum(spec['lam'] * (c_b - c_t) ** 2))
    assert abs(res['e_belief_total'] - e_ref) < 1e-9
    # 3. Perfect match gives zero error
    zero = mod.decompose_belief(truth, truth, fg, spec)
    assert zero['h2_total'] < 1e-15 and zero['e_belief_total'] < 1e-15
    assert abs(zero['bg_false_mass'] - float(p_t[~fg].sum())) < 1e-14


def test_observation_geometry_hand_values():
    grid_xy = mod.make_grid_xy(res=11)  # 0.0, 0.1, ..., 1.0
    truth = np.zeros((11, 11), dtype=np.float64)
    truth[5, 5] = 1.0  # single point at (0.5, 0.5)
    fg = mod.foreground_mask(truth)
    obs_xy = np.array([[0.5, 0.5], [0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    obs_cd = np.array([1.0, 5.0, 20.0], dtype=np.float64)

    g10 = mod.observation_geometry(obs_xy, obs_cd, grid_xy, truth, fg, d_limit=10.0)
    assert g10['n_obs'] == 2
    # Farthest corner from {(0.5,0.5), (0,0)} is (1,1) at distance sqrt(0.5) from (0.5,0.5)
    assert abs(g10['h_fill'] - np.sqrt(0.5)) < 1e-12
    assert abs(g10['d_truth'] - 0.0) < 1e-12
    assert abs(g10['h_fill_fg'] - 0.0) < 1e-12
    assert abs(g10['obs_fg_frac'] - 0.5) < 1e-12


def test_ak_local_lengthscale_matches_pytorch_module():
    gen = torch.Generator(device='cpu').manual_seed(123)
    ak = BatchedAttentiveKernelGP(1, dtype=torch.float64, device='cpu', generator=gen)
    grid_xy = mod.make_grid_xy(res=16)
    fg = np.zeros((16, 16), dtype=bool)
    fg[4:10, 4:10] = True

    class _FakeNpz:
        def __init__(self, d):
            self._d = d
            self.files = list(d.keys())
        def __getitem__(self, k):
            return self._d[k]

    npz = _FakeNpz({
        'ak_r0__nn_w1': ak.nn_w1.detach().numpy(),
        'ak_r0__nn_b1': ak.nn_b1.detach().numpy(),
        'ak_r0__nn_w2': ak.nn_w2.detach().numpy(),
        'ak_r0__nn_b2': ak.nn_b2.detach().numpy(),
        'ak_r0__nn_w3': ak.nn_w3.detach().numpy(),
        'ak_r0__nn_b3': ak.nn_b3.detach().numpy(),
        'ak_r0__lengthscales': ak.lengthscales.detach().numpy(),
    })
    out = mod.ak_local_lengthscales(npz, 'r0', grid_xy, fg)
    assert out is not None
    # Cross-check directly against PyTorch _representation
    x_t = torch.as_tensor(grid_xy, dtype=torch.float64).unsqueeze(0)
    z = ak._representation(ak._scale(x_t))[0].detach().numpy()
    ell_ref = (z ** 2) @ (0.5 * ak.lengthscales.detach().numpy())
    assert abs(out['ak_ell_mean'] - float(ell_ref.mean())) < 1e-13
    assert abs(out['ak_ell_fg'] - float(ell_ref[fg.ravel()].mean())) < 1e-13
    assert abs(out['ak_ell_bg'] - float(ell_ref[~fg.ravel()].mean())) < 1e-13
    assert 0.005 <= out['ak_ell_mean'] <= 0.25


def test_duplicate_merge_and_paired_contrast():
    # A and greek_upper_0 should merge into one unit 'A'
    va = {('A', 0): 1.0, ('A', 1): 3.0, ('greek_upper_0', 0): 5.0, ('greek_upper_0', 1): 7.0,
          ('B', 0): 2.0, ('B', 1): 2.0}
    vb = {('A', 0): 0.0, ('A', 1): 0.0, ('greek_upper_0', 0): 0.0, ('greek_upper_0', 1): 0.0,
          ('B', 0): 1.0, ('B', 1): 1.0}
    c = mod._paired_contrast(va, vb, {'greek_upper_0': 'A'}, n_boot=200, seed=7)
    # Unit A diff = mean(mean(1,3)=2, mean(5,7)=6) = 4; Unit B diff = 1 -> median = 2.5
    assert c['n_units'] == 2
    assert c['n_pairs'] == 6
    assert abs(c['median_diff'] - 2.5) < 1e-12
    # Check vectorized bootstrap agrees with stats.cluster_bootstrap_ci on 20 unique units
    from research_2026_12 import stats as st
    arr = np.linspace(0.1, 2.0, 20)
    units = [f'u{i}' for i in range(20)]
    lo_f, hi_f = mod._fast_median_ci(arr, n_boot=5000, seed=42)
    ref = st.cluster_bootstrap_ci(arr, units, np.median, n_boot=5000, seed=42)
    assert abs(lo_f - ref['lo']) < 0.05 and abs(hi_f - ref['hi']) < 0.05
