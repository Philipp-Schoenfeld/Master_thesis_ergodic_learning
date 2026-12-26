"""Unit tests for research_2026_12/analyze_w6_v2_mechanism.py (pure CPU, no archive writes)."""
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pytest

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(_HERE.parents[1]))

from research_2026_12 import analyze_w6_v2_mechanism as mod  # noqa: E402


@pytest.mark.parametrize("prefix,glyph", [("rand_gmm_", "A"), ("conf_gmm_", "conf_U005A")])
def test_glyph_mixtures_excluded_from_gmm_family(prefix, glyph):
    family = {prefix + str(i): object() for i in range(6)}
    params = {**family, glyph: object()}
    assert mod._gmm_family_parameters(params) == family
    with pytest.raises(ValueError, match="six GMM"):
        mod._gmm_family_parameters({glyph: object()})


def test_pool_diversity_cp_identical_vs_spread():
    base = np.linspace(0.1, 0.9, 25)[:, None] * np.array([[1.0, 0.5]])
    same = np.repeat(base[None, :, :], 8, axis=0)
    d_same = mod.pool_diversity_cp(same)
    assert d_same['pool_pair_rms'] == pytest.approx(0.0, abs=1e-12)
    assert d_same['pool_cp_oob_frac'] == pytest.approx(0.0)
    assert d_same['pool_eff_rank'] == pytest.approx(0.0)

    # Two clusters shifted by +-0.2 along x: pairwise RMS between clusters is 0.4
    shifted = same.copy()
    shifted[4:, :, 0] += 0.2
    shifted[:4, :, 0] -= 0.2
    d_sh = mod.pool_diversity_cp(shifted)
    # 16 cross-cluster pairs of distance 0.4 out of 28 total pairs -> mean = 16/28 * 0.4
    assert d_sh['pool_pair_rms'] == pytest.approx((16.0 / 28.0) * 0.4, rel=1e-6)
    assert d_sh['pool_eff_rank'] == pytest.approx(1.0, rel=1e-6)
    # Points shifted out of [0,1] on the upper half (0.9 + 0.2 = 1.1) and lower half (0.1 - 0.2 = -0.1)
    assert d_sh['pool_cp_oob_frac'] == pytest.approx(1.0)
    assert d_sh['pool_cp_oob_max'] == pytest.approx(0.1, abs=1e-6)


def test_trajectory_support_and_gmm_coverage():
    # Two isotropic modes at (0.25, 0.5) and (0.75, 0.5) with sigma=0.05
    means = np.array([[0.25, 0.5], [0.75, 0.5]])
    covs = np.array([np.eye(2) * (0.05 ** 2), np.eye(2) * (0.05 ** 2)])
    weights = np.array([0.7, 0.3])

    # Path visiting only mode 0
    p_one = np.column_stack([np.linspace(0.20, 0.30, 50), np.full(50, 0.5)])
    c1 = mod.all_gmm_mode_coverage(p_one, means, covs, weights)
    assert c1['n_modes'] == 2
    assert c1['all_missed_frac'] == pytest.approx(0.5)
    assert c1['all_missed_mass'] == pytest.approx(0.3)
    assert c1['any_mode_missed'] == pytest.approx(1.0)

    # Path crossing both modes
    p_both = np.column_stack([np.linspace(0.20, 0.80, 50), np.full(50, 0.5)])
    c2 = mod.all_gmm_mode_coverage(p_both, means, covs, weights)
    assert c2['all_missed_frac'] == pytest.approx(0.0)
    assert c2['all_missed_mass'] == pytest.approx(0.0)
    assert c2['any_mode_missed'] == pytest.approx(0.0)

    # Grid support test: single quadrant hot
    grid = np.zeros((64, 64), dtype=np.float64)
    grid[16:48, 0:32] = 1.0  # y in [0.25, 0.75], x in [0, 0.5]
    sup1 = mod.trajectory_support_metrics(p_one, grid, thresh=0.1)
    assert sup1['fg_support_frac'] == pytest.approx(1.0)
    assert sup1['oob_point_frac'] == pytest.approx(0.0)

    p_oob = np.array([[-0.1, 0.5], [0.25, 0.5]])
    sup_oob = mod.trajectory_support_metrics(p_oob, grid, thresh=0.1)
    assert sup_oob['oob_point_frac'] == pytest.approx(0.5)
    assert sup_oob['fg_support_frac'] == pytest.approx(0.5)


def test_time_at_measured_vs_interpolated():
    times = {
        ('dit630', 16, 'adam', 0): 0.30,
        ('dit630', 16, 'adam', 25): 0.40,
        ('dit630', 16, 'adam', 100): 0.70,
        ('dit630', 16, 'adam', 500): 2.30,
    }
    s0, k0 = mod._time_at(times, 'dit630', 16, 0)
    assert s0 == pytest.approx(0.30) and k0 == 'measured'
    s50, k50 = mod._time_at(times, 'dit630', 16, 50)
    assert s50 == pytest.approx(0.50) and k50 == 'interpolated'
    s200, k200 = mod._time_at(times, 'dit630', 16, 200)
    assert s200 == pytest.approx(1.10) and k200 == 'interpolated'


def test_paired_log_ratio_and_duplicate_merge():
    # A and greek_upper_0 share density 'A', so their two differences average into one unit
    a = {
        ('A', 'A', 0): 2.0,
        ('A', 'greek_upper_0', 0): 0.5,  # log(2)+log(0.5)=0 -> unit mean 0 -> factor 1
        ('B', 'B', 0): 0.5,
        ('C', 'C', 0): 0.5,
    }
    b = {k: 1.0 for k in a}
    res = mod._paired_log_ratio(a, b, n_boot=200)
    assert res['n_units'] == 3
    assert res['n_pairs'] == 4
    assert res['factor'] == pytest.approx(0.5, rel=1e-6)
    assert res['n_better'] == 2
    # Verify vectorized bootstrap matches stats.cluster_bootstrap_ci bit-identically
    from research_2026_12.stats import cluster_bootstrap_ci, paired_unit_differences
    u, d = paired_unit_differences({k: math.log(v) for k, v in a.items()}, {k: math.log(v) for k, v in b.items()})
    ref = cluster_bootstrap_ci(d, u, stat=np.median, n_boot=200, seed=0)
    assert res['lo'] == pytest.approx(math.exp(ref['lo']), rel=1e-12)
    assert res['hi'] == pytest.approx(math.exp(ref['hi']), rel=1e-12)


def test_phys_smoothness_scaling_and_icc_tost_synthetic():
    # Synthetic CONF25-like curves index with 6 GMMs (factor=1.5) and 6 non-GMMs (factor=1.0), 10 seeds
    rows = []
    times = {}
    for net in mod.NETS:
        for suf, base_t in (('', 0.40), ('_c1', 0.20)):
            m = net + suf
            for k in (0, 25, 100, 500):
                times[m, 16, 'adam', k] = base_t + 0.002 * k
    shapes = [f'conf_gmm_{i}' for i in range(6)] + [f'conf_ana_poly_{i}' for i in range(6)]
    for sh in shapes:
        is_gmm = 'gmm' in sh
        for seed in range(10):
            for net in mod.NETS:
                for is_c1 in (False, True):
                    m = f'{net}_c1' if is_c1 else net
                    fac = 1.5 if (is_c1 and is_gmm) else 1.0
                    for it in (0, 25, 100, 200, 300):
                        st = 'S1' if it == 0 else 'S3'
                        L = 2.0 if not is_c1 else 4.0
                        rows.append(dict(
                            shape=sh, seed=str(seed), method=m, stage=st, iterations=str(it),
                            E_arclen=str(fac * (1.0 / (1.0 + 0.01 * it))),
                            E_param=str(fac * 0.5),
                            length=str(L),
                            jerk_param='100.0',
                            jerk_constant=str(10.0 * (L ** 3)),  # constant phys jerk = 10
                            acc_constant=str(5.0 * (L ** 2)),    # constant phys acc = 5
                            curvature_p95='20.0',
                            boundary='0',
                            feasible='True',
                        ))
    idx = mod._rows_by_key(rows)
    sm = mod.analyze_smoothness(dict(CONF25=idx), times, n_boot=100)
    jp = [r for r in sm if r['net'] == 'dit630' and r['contrast'] == 'K25' and r['metric'] == 'jerk_phys'][0]
    jc = [r for r in sm if r['net'] == 'dit630' and r['contrast'] == 'K25' and r['metric'] == 'jerk_constant'][0]
    assert jp['ratio_factor'] == pytest.approx(1.0, rel=1e-6)
    assert jc['ratio_factor'] == pytest.approx(8.0, rel=1e-6)

    icc_rows = mod.analyze_ten_seed_icc_tost(idx, times, n_boot=100)
    non_gmm = [r for r in icc_rows if r['net'] == 'dit630' and r['contrast'] == 'K25' and r['subset'] == 'non_gmm'][0]
    all_r = [r for r in icc_rows if r['net'] == 'dit630' and r['contrast'] == 'K25' and r['subset'] == 'all'][0]
    assert non_gmm['p_tost_05'] == pytest.approx(0.0, abs=1e-9)
    assert all_r['icc'] == pytest.approx(1.0, rel=1e-6)
    assert all_r['p_tost_05'] > 0.5
