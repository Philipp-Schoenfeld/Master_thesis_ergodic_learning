"""Unit tests for analyze_seed_stability_and_rq2_figures.py (CPU-only, fast)."""
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pytest

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(_HERE.parents[1]))

from research_2026_12 import analyze_seed_stability_and_rq2_figures as mod  # noqa: E402


def test_unbalanced_anova_icc_exact_balanced_and_unbalanced():
    # Balanced case: 4 groups, m=3 each, exact hand-computed MS_between and MS_within
    # Group means: 0, 2, 4, 6 -> grand mean = 3; SS_b = 3*(9+1+1+9) = 60 -> MS_b = 20
    # Within each group: [-1, 0, +1] -> SS_w = 4*2 = 8 -> MS_w = 8/8 = 1.0
    # var_between = (20 - 1) / 3 = 19/3, var_within = 1.0 -> ICC = (19/3) / (22/3) = 19/22
    vals = [-1, 0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7]
    units = ['u0'] * 3 + ['u1'] * 3 + ['u2'] * 3 + ['u3'] * 3
    res = mod.unbalanced_anova_icc(vals, units, m_nominal=3)
    assert res['n_units'] == 4
    assert res['n_obs'] == 12
    assert math.isclose(res['n0'], 3.0, rel_tol=1e-12)
    assert math.isclose(res['var_within'], 1.0, rel_tol=1e-12)
    assert math.isclose(res['var_between'], 19.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(res['icc'], 19.0 / 22.0, rel_tol=1e-12)
    expected_share = (19.0 / 3.0) / (19.0 / 3.0 + 1.0 / 3.0)
    assert math.isclose(res['shape_var_share_at_m'], expected_share, rel_tol=1e-12)
    assert math.isclose(res['se_gain_m_to_inf_pct'], 100.0 * (1.0 - math.sqrt(expected_share)), rel_tol=1e-12)

    # Unbalanced case: VAL-like (one merged unit of size 6, two units of size 3; N=12, K=3)
    # n0 = (12 - (36+9+9)/12) / 2 = (12 - 4.5) / 2 = 3.75
    vals_u = [0, 0, 0, 0, 0, 0, 10, 10, 10, 20, 20, 20]
    units_u = ['A'] * 6 + ['B'] * 3 + ['C'] * 3
    res_u = mod.unbalanced_anova_icc(vals_u, units_u, m_nominal=3)
    assert math.isclose(res_u['n0'], 3.75, rel_tol=1e-12)
    assert res_u['var_within'] == 0.0
    assert math.isclose(res_u['icc'], 1.0, rel_tol=1e-12)
    assert math.isclose(res_u['se_gain_m_to_inf_pct'], 0.0, abs_tol=1e-12)


def test_unbalanced_anova_zero_variance_and_nan_handling():
    vals = [60.0, 60.0, 60.0, 60.0, float('nan'), 60.0]
    units = ['u0', 'u0', 'u1', 'u1', 'u2', 'u2']
    res = mod.unbalanced_anova_icc(vals, units, m_nominal=3)
    assert res['n_obs'] == 5
    assert res['var_within'] == 0.0
    assert res['var_between'] == 0.0
    assert math.isnan(res['icc'])


def test_contrast_stability_and_val_duplicate_merge():
    # A and greek_upper_0 must merge into one density unit 'A' on VAL
    shapes = ['A', 'greek_upper_0', 'B', 'C', 'D', 'E']
    a_map, b_map = {}, {}
    for sh_i, sh in enumerate(shapes):
        for s in (0, 1, 2):
            b_map[(sh, s)] = 10.0
            # Pure constant shift -2.0 + tiny seed jitter
            a_map[(sh, s)] = 8.0 + 0.1 * (s - 1) + 0.2 * sh_i
    row = mod.evaluate_contrast_stability(a_map, b_map, (0, 1, 2), merge_val=True, is_log=False)
    assert row['n_units'] == 5  # A & greek_upper_0 merged!
    assert row['n_pairs'] == 18
    assert row['sign_agree_single'] == 3
    assert row['sign_agree_loso'] == 3
    assert row['max_abs_dev_loso'] < 0.2
    assert row['icc'] > 0.7


def test_out_dir_refuses_overwrite_by_default(tmp_path):
    existing = tmp_path / 'exists'
    existing.mkdir()
    with pytest.raises(FileExistsError):
        mod.run_all(existing, overwrite=False)


def test_s5_subset_count_and_real_data_reproduction_check(tmp_path):
    # Lightweight check on real S5 + VAL missions to verify 5-seed median reproduces -1.20
    res = mod.run_seed_stability(tmp_path / 'seeds_out')
    s5 = res['s5_subset_rows']
    assert len(s5) == 11  # C(5,3)=10 three-seed subsets + 1 full 5-seed row
    full = [r for r in s5 if r['k_seeds'] == 5][0]
    assert math.isclose(full['median_diff'], -1.20, abs_tol=1e-9)
    # Check F2a VAL old500 vs tsp_fill reproduces 1.69 (from 10_rq2_prior.md)
    f2a_old = [r for r in res['contrast_rows']
               if r['domain'] == 'RQ2' and r['panel'] == 'VAL'
               and r['family'] == 'F2a' and r['contrast'] == 'old500 / tsp_fill'][0]
    assert math.isclose(f2a_old['factor_all'], 1.69, abs_tol=0.015)
    assert f2a_old['n_units'] == 24


def test_rq2_curves_and_time_match_existing_arms_and_timing(tmp_path):
    res = mod.run_rq2_and_w6_curves(tmp_path / 'curves_out')
    # Check CONF25 dit630 Adam N=16 E_arclen/R* matches 10_rq2_prior.md table (8.9, 3.8, 1.6)
    dit_c = {r['iterations']: r['E_arclen_ratio'] for r in res['anytime_rows']
             if r['panel'] == 'CONF25' and r['solver'] == 'adam' and r['pool'] == 16 and r['method'] == 'dit630'}
    assert math.isclose(dit_c[25], 8.9, abs_tol=0.1)
    assert math.isclose(dit_c[100], 3.8, abs_tol=0.1)
    assert math.isclose(dit_c[1000], 1.6, abs_tol=0.1)
    # Check E2.2T timing reproduces 10_rq2_prior.md (dit630 0.36s @ 0, 0.69s @ 100)
    dit_t = {r['iterations']: r['seconds'] for r in res['time_rows'] if r['method'] == 'dit630'}
    assert math.isclose(dit_t[0], 0.36, abs_tol=0.015)
    assert math.isclose(dit_t[100], 0.69, abs_tol=0.015)
    # Check E6.2T has 9 methods x 4 budgets = 36 rows
    assert len(res['w6_time_rows']) == 36



def test_early_censoring_uses_common_horizon(tmp_path):
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    (analysis / "missions.csv").write_text(
        "rec90,time90,H_60,seed\nFalse,55,nan,0\nTrue,33,0.12,1\n", encoding="utf-8"
    )
    rows = mod._load_rq1_missions(tmp_path)
    assert rows[0]["rec90"] is False
    assert [mod.e1s.rmdt_value("90", 60)(row) for row in rows] == [60, 33]
    assert math.isnan(rows[0]["H_60"])
