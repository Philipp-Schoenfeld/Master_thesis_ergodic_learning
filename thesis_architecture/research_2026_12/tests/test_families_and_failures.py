"""Unit tests for section 7a shape-family stratification and RQ1 failure-case diagnostics."""
from __future__ import annotations

import csv
import math
import pathlib
import sys
from collections import Counter

import numpy as np
import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ergodic_dataset_generator import shape_library as lib         # noqa: E402
from research_2026_12 import analyze_e1_stats as e1s               # noqa: E402
from research_2026_12 import analyze_families_and_failures as aff  # noqa: E402
from research_2026_12 import confirm_shapes as cs                  # noqa: E402


def _write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def test_shape_family_mapping_val_and_conf25():
    val_counts = Counter(aff.shape_family(s) for s in lib.VALIDATION_SHAPES)
    assert val_counts == {'glyph': 8, 'gmm': 6, 'ana_poly': 7, 'organic': 4}
    # Duplicate pair A and greek_upper_0 both belong to glyph
    assert aff.shape_family('A') == 'glyph'
    assert aff.shape_family('greek_upper_0') == 'glyph'

    conf_names = [name for name, _, _, _ in cs.definitions()]
    conf_counts = Counter(aff.shape_family(s) for s in conf_names)
    assert conf_counts == {'glyph': 8, 'gmm': 6, 'ana_poly': 7, 'organic': 4}

    with pytest.raises(ValueError):
        aff.shape_family('nonexistent_shape_xyz')


def test_vectorized_bootstrap_matches_stats_module():
    from research_2026_12 import stats as st_mod
    vals = np.array([1.2, -0.5, 3.4, 0.0, 2.1, -1.7])
    for name, fn in (('median', np.median), ('mean', np.mean)):
        ref = st_mod.cluster_bootstrap_ci(vals, stat=fn, n_boot=500, seed=0)
        got = aff._boot_ci(vals, n_boot=500, seed=0, stat_name=name)
        assert math.isclose(got['estimate'], ref['estimate'], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(got['lo'], ref['lo'], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(got['hi'], ref['hi'], rel_tol=1e-12, abs_tol=1e-12)


def test_rq1_family_stratification_merges_duplicates_and_handles_nan(tmp_path):
    run_dir = tmp_path / 'e1_synth'
    missions = []
    etruth = []
    # 3 glyph shapes (A + greek_upper_0 merged -> 1 unit, plus digit_5 -> 2 units total)
    # 2 gmm shapes -> 2 units
    shapes = ['A', 'greek_upper_0', 'digit_5', 'rand_gmm_10', 'rand_gmm_20']
    for sh in shapes:
        for sd in (0, 1):
            for meth, t90, h60, et60 in (
                ('dit630@0', 20.0, 0.12, 5.0),
                ('dit630+A25', 30.0, 0.18, 6.0),
                ('old500@0', 25.0, math.nan if sh == 'rand_gmm_20' else 0.14, math.nan if sh == 'rand_gmm_20' else 4.0),
            ):
                missions.append(dict(
                    kernel='ak', shape=sh, seed=sd, method=meth,
                    H0=0.6, H_ref=0.1, H_at_0=0.6, r_dmax=0.95, r_max=0.95, r_gt1=False,
                    rec75=True, time75=10.0, first75=10.0, rec75_sens=True,
                    rec90=True, time90=t90, first90=t90, rec90_sens=True,
                    rec95=False, time95=60.0, first95=60.0, rec95_sens=False,
                    admin_censored=False, last_observed=60.0,
                    H_10=0.3, rmse_10=0.1, H_20=0.2, rmse_20=0.08, H_30=0.15, rmse_30=0.06,
                    H_45=0.13, rmse_45=0.05, H_60=h60, rmse_60=0.04,
                    n_rounds=12, final_cum_dist=60.0, n_obs=768, budget_conforming_frac=1.0,
                    wall_s=5.0, stop_reason='d_max', contended=False,
                ))
                etruth.append(dict(
                    kernel='ak', shape=sh, seed=sd, method=meth,
                    Earc_10=20.0, Earc_20=15.0, Earc_30=10.0, Earc_45=7.0, Earc_60=et60,
                    Epar_10=20.0, Epar_20=15.0, Epar_30=10.0, Epar_45=7.0, Epar_60=et60,
                ))
    _write_csv(run_dir / 'analysis' / 'missions.csv', missions)
    _write_csv(run_dir / 'analysis' / 'stats_truth' / 'e_truth.csv', etruth)

    s_rows, c_rows = aff.stratify_rq1([('VAL', run_dir, e1s.DEFAULT_DUPLICATES)], n_boot=200)
    # Glyph unit count must be 2 (A+greek_upper_0 merged + digit_5), not 3
    g_dit = [r for r in s_rows if r['family'] == 'glyph' and r['method'] == 'dit630@0'][0]
    assert g_dit['n_units'] == 2
    assert g_dit['small_n'] is True
    assert math.isclose(g_dit['rmdt90_med'], 20.0)
    # NaN handling: old500@0 on gmm has 2 units for RMDT90 but only 1 valid unit for H_60 and Earc_60
    gmm_old = [r for r in s_rows if r['family'] == 'gmm' and r['method'] == 'old500@0'][0]
    assert gmm_old['n_units'] == 2
    assert gmm_old['h60_n_units'] == 1
    assert gmm_old['etruth60_n_units'] == 1
    # Contrast sign: dit630@0 - dit630+A25 = -10.0 on RMDT90
    c_raw = [r for r in c_rows if r['family'] == 'glyph' and r['endpoint'] == 'RMDT90'
             and r['a'] == 'dit630@0' and r['b'] == 'dit630+A25'][0]
    assert c_raw['n_units'] == 2
    assert math.isclose(c_raw['median_diff'], -10.0)


def test_rq2_family_stratification_factors_and_smoothness(tmp_path):
    run_dir = tmp_path / 'e2_synth'
    rows = []
    shapes = ['A', 'greek_upper_0', 'digit_5', 'rand_gmm_10', 'rand_gmm_20']
    for sh in shapes:
        for sd in (0, 1):
            for method, ea_s1, ea_100, jk_s1, jk_100 in (
                ('dit630', 2.0, 0.5, 10.0, 20.0),
                ('tsp_fill', 4.0, 1.0, 12.0, 15.0),
            ):
                for pool in (1, 16):
                    for stage, solver, it, ea, jk in (
                        ('S1', 'none', 0, ea_s1, jk_s1),
                        ('S3', 'adam', 100, ea_100, jk_100),
                    ):
                        rows.append(dict(
                            shape=sh, seed=sd, start_x=0.5, start_y=0.5, layout='none',
                            method=method, pool=pool, steps=16, stage=stage, solver=solver, iterations=it,
                            raw_start_error=0.0, polish_grad_calls=0, polish_seconds=0.0, winner=0,
                            E_param=ea, E_arclen=ea, length=5.0, start_error=0.0, feasible='True',
                            spatially_valid_count=pool, collision='False', outside='False', boundary='False',
                            correction=0.0, acc_param=1.0, jerk_param=jk, acc_constant=1.0,
                            jerk_constant=jk, curvature_p95=1.0,
                            R_E_param=0.5, log_ratio_E_param=math.log(ea / 0.5), beats_E_param='False',
                            R_E_arclen=0.5, log_ratio_E_arclen=math.log(ea / 0.5), beats_E_arclen='False',
                        ))
    _write_csv(run_dir / 'curves.csv', rows)

    s_rows, c_rows = aff.stratify_rq2([('VAL', run_dir, e1s.DEFAULT_DUPLICATES)], n_boot=200)
    # dit630 / tsp_fill factor = 0.5 on both raw (N=1) and adam 100 (N=16)
    c_raw = [r for r in c_rows if r['family'] == 'glyph' and r['kind'] == 'raw'
             and r['metric'] == 'E_arclen' and r['a'] == 'dit630' and r['b'] == 'tsp_fill'][0]
    assert c_raw['n_units'] == 2
    assert math.isclose(c_raw['factor'], 0.5, rel_tol=1e-9)

    c_sm = [r for r in c_rows if r['family'] == 'gmm' and r['kind'] == 'smoothness'
            and r['solver'] == 'adam' and r['iterations'] == 100][0]
    assert math.isclose(c_sm['factor'], 2.0, rel_tol=1e-9)
    assert len(s_rows) > 0


def test_coverage_diagnostics_and_failure_classification():
    # Two separated peaks at (0.2, 0.2) and (0.8, 0.8) with equal mass
    lin = np.linspace(0.0, 1.0, 64)
    ys, xs = np.meshgrid(lin, lin, indexing='ij')
    p1 = np.exp(-((xs - 0.2) ** 2 + (ys - 0.2) ** 2) / (2 * 0.03 ** 2))
    p2 = np.exp(-((xs - 0.8) ** 2 + (ys - 0.8) ** 2) / (2 * 0.03 ** 2))
    truth = p1 + p2
    # Observe only near peak 1 -> ~50% of mass uncovered
    obs_one = np.array([[0.2, 0.2], [0.21, 0.19]])
    cov1 = aff.coverage_diagnostics(truth, obs_one, radius=0.08)
    assert 0.45 < cov1['mass_uncovered_r08'] < 0.55
    assert cov1['domain_uncovered_r04'] > 0.90
    assert aff.classify_failure('d_max', False, 0.60, cov1['mass_uncovered_r08'],
                                cov1['top50_uncovered_r08'], cov1['domain_uncovered_r04']) == 'spatial_or_domain_gap'

    # Observe both peaks -> nearly 0% mass uncovered, but domain still mostly uncovered at r=0.04
    obs_both = np.array([[0.2, 0.2], [0.8, 0.8]])
    cov2 = aff.coverage_diagnostics(truth, obs_both, radius=0.08)
    assert cov2['mass_uncovered_r08'] < 0.05
    assert aff.classify_failure('d_max', False, 0.80, cov2['mass_uncovered_r08'],
                                cov2['top50_uncovered_r08'], 0.05) == 'kernel_or_detail_gap'
    assert aff.classify_failure('d_max', False, 0.80, cov2['mass_uncovered_r08'],
                                cov2['top50_uncovered_r08'], 0.15) == 'spatial_or_domain_gap'
    assert aff.classify_failure('max_rounds', False, 0.85, 0.01, 0.01, 0.01) == 'premature_max_rounds'
    assert aff.classify_failure('d_max', False, 0.93, 0.01, 0.01, 0.01) == 'relapse_after_hit'
    assert aff.classify_failure('d_max', True, 0.96, 0.50, 0.50, 0.50) == 'recovered'


def test_failure_panel_plotting_end_to_end(tmp_path):
    run_dir = tmp_path / 'e1_plot'
    sh = 'conf_ana_poly_complex_900011'
    # Build minimal mission CSV, rounds CSV, horizons CSV, and npz
    missions = []
    rounds = []
    horizons = []
    for meth, rec90, stop, dist, n_rds, h_end in (
        ('old500@0', False, 'max_rounds', 55.8, 20, 0.25),
        ('dit630@0', True, 'd_max', 60.0, 12, 0.11),
    ):
        missions.append(dict(
            kernel='ak', shape=sh, seed=0, method=meth,
            H0=0.6, H_ref=0.1, H_at_0=0.6, r_dmax=0.70 if not rec90 else 0.98,
            r_max=0.72 if not rec90 else 0.99, r_gt1=False,
            rec75=True, time75=20.0, first75=20.0, rec75_sens=True,
            rec90=rec90, time90=60.0 if not rec90 else 35.0, first90=60.0 if not rec90 else 35.0, rec90_sens=rec90,
            rec95=False, time95=60.0, first95=60.0, rec95_sens=False,
            admin_censored=not rec90, last_observed=dist,
            H_10=0.4, rmse_10=0.1, H_20=0.35, rmse_20=0.1, H_30=0.30, rmse_30=0.1,
            H_45=0.27, rmse_45=0.1, H_60=math.nan if not rec90 else h_end, rmse_60=0.1,
            n_rounds=n_rds, final_cum_dist=dist, n_obs=600, budget_conforming_frac=0.5,
            wall_s=5.0, stop_reason=stop, contended=False,
        ))
        for r_i in range(n_rds):
            rounds.append(dict(
                kernel='ak', shape=sh, seed=0, method=meth, round=r_i,
                realized_len=dist / n_rds, cum_dist=(r_i + 1) * dist / n_rds,
                n_new=30, t_plan=0.4, info_gain=1.0, info_gain_per_m=0.2, info_gain_per_s=2.0,
                belief_change=0.1, belief_change_per_m=0.02, hellinger_end=h_end,
                hellinger_drop=0.01, hellinger_drop_per_m=0.002, hellinger_drop_per_s=0.02, contended=False,
            ))
        for d in (0.0, 15.0, 30.0, 45.0, 55.0):
            horizons.append(dict(
                kernel='ak', shape=sh, seed=0, method=meth, D=d, n_obs=int(d * 10),
                hellinger=0.6 - (0.6 - h_end) * (d / 60.0), kl_truth_belief=0.5,
                belief_rmse=0.1, captured_mass=0.5, uncertainty_proxy=1.0,
                neg_mass_frac=0.0, belief_change=0.1, r=0.5,
            ))
        npz_path = aff.mission_npz_path(run_dir, 'ak', sh, 0, meth)
        assert npz_path.name == f"s0__{meth.replace('@', '_')}.npz"
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        t = np.linspace(0, 1, 50)
        xy = np.stack([0.2 + 0.6 * t, 0.2 + 0.6 * np.sin(t * np.pi) * 0.5], axis=-1)
        np.savez(
            npz_path,
            path_xy=xy.astype(np.float32),
            obs_xy=xy.astype(np.float64),
            obs_cum_dist=np.linspace(0, dist, 50),
            mu=np.ones((n_rds + 1, 64, 64), dtype=np.float32) * 0.2,
            start=np.array([0.2, 0.2], dtype=np.float64),
        )
    _write_csv(run_dir / 'analysis' / 'missions.csv', missions)
    _write_csv(run_dir / 'analysis' / 'rounds_info.csv', rounds)
    _write_csv(run_dir / 'analysis' / 'horizons.csv', horizons)

    truth = np.ones((64, 64), dtype=np.float64)
    truths = {'CONF25': {sh: truth}}
    diff_rows, mech_rows, det_rows, all_diag = aff.analyze_rq1_failures(
        [('CONF25', run_dir, 'CONF25')], truth_by_panel=truths
    )
    assert len(diff_rows) == 1
    assert len(mech_rows) == 2
    assert any(r['category'] == 'premature_max_rounds' for r in det_rows)

    cases = aff.select_representative_cases(all_diag)
    assert len(cases) == 1
    out_png = tmp_path / 'panel.png'
    out_meta = tmp_path / 'panel_meta.csv'
    aff.plot_rq1_failure_panel(cases, {'CONF25': run_dir}, truths, out_png, out_meta)
    assert out_png.is_file() and out_png.stat().st_size > 1000
    assert out_meta.is_file()
