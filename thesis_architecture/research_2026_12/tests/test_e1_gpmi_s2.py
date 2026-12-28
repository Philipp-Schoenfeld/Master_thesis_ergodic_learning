"""Unit tests for #151: S2 RBF length-scale sensitivity of gpmi1 (coupled and misspecified)."""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pytest
import torch

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent))

from research_2026_12 import analyze_e1 as ae1  # noqa: E402
from research_2026_12 import analyze_e1_gpmi_s2 as ags2  # noqa: E402
from research_2026_12 import analyze_e1_stats as base  # noqa: E402
from research_2026_12 import run_blind_gpmi as rbg  # noqa: E402
from research_2026_12 import run_blind_gpmi_s2 as rgs2  # noqa: E402
from research_2026_12 import run_blind_missions as rbm  # noqa: E402
from research_2026_12 import run_blind_sensitivities as rbs  # noqa: E402


def test_coupled_build_belief_and_capture_see_overridden_lengthscale():
    """Live belief created inside mission_patches must have ls=0.04 and be identical to capture.belief."""
    import variant_runner as vr

    truth = torch.ones((16, 16), dtype=torch.float32)
    capture, cm = rgs2.mission_patches(0.04)
    with cm:
        b = vr.build_belief('none_known', truth, seed=0, device='cpu', gp_noise=0.05, gp_lengthscale=0.08, kernel='rbf')
        assert math.isclose(b.ls, 0.04, rel_tol=0.0, abs_tol=1e-12)
        assert capture.belief is b
        assert math.isclose(capture.belief.ls, 0.04, rel_tol=0.0, abs_tol=1e-12)
        # Positional argument path (6th arg is gp_lengthscale) must also be overridden
        b2 = vr.build_belief('none_known', truth, 0, 'cpu', 0.05, 0.08)
        assert math.isclose(b2.ls, 0.04, rel_tol=0.0, abs_tol=1e-12)
        assert capture.belief is b2


def test_misspec_view_changes_planner_kernel_without_mutating_scoring_belief():
    """Misspecified mode keeps live belief at 0.08 while gpmi plans with plan_lengthscale=0.04."""
    import variant_runner as vr

    truth = torch.ones((16, 16), dtype=torch.float32)
    capture, cm = rgs2.mission_patches(lengthscale=0.08, plan_lengthscale=0.04)
    with cm:
        b = vr.build_belief('none_known', truth, seed=0, device='cpu', gp_noise=0.05, gp_lengthscale=0.08, kernel='rbf')
        assert math.isclose(b.ls, 0.08, abs_tol=1e-12)
        assert capture.belief is b
        pts = torch.tensor([[0.25, 0.25], [0.35, 0.25]], dtype=torch.float32)
        b.observe(pts, torch.tensor([0.5, 0.4], dtype=torch.float32))

        view = rgs2._PlanBeliefView(b, 0.04)
        k_live = float(b._k(pts[:1], pts[1:]).item())
        k_plan = float(view._k(pts[:1], pts[1:]).item())
        assert math.isclose(k_live, math.exp(-0.5 * (0.1 / 0.08) ** 2), rel_tol=1e-5)
        assert math.isclose(k_plan, math.exp(-0.5 * (0.1 / 0.04) ** 2), rel_tol=1e-5)
        assert k_plan < k_live * 0.2
        assert math.isclose(b.ls, 0.08, abs_tol=1e-12)

        # Planned information gain over 1 round must differ between matched 0.08 and misspecified 0.04
        fn_match = rbg.gpmi_path_fn(1.0, 123, lambda: b, 5.0 / 64, 1)
        fn_mis = rbg.gpmi_path_fn(1.0, 123, lambda: view, 5.0 / 64, 1)
        p_match = fn_match(0, torch.tensor([0.5, 0.5]))
        p_mis = fn_mis(0, torch.tensor([0.5, 0.5]))
        assert not math.isclose(fn_match.planned[0], fn_mis.planned[0], rel_tol=1e-3)
        assert p_match.shape == p_mis.shape


def test_fingerprint_contains_both_extensions_and_matches_s2_base():
    """Protocol config and code_files must combine gpmi_v1 + blind_sensitivities_v1 + gpmi_s2_v1."""
    files = rgs2.code_files_combined()
    for required in ('run_blind_missions.py', 'run_blind_gpmi.py', 'run_w6.py',
                     'run_blind_sensitivities.py', 'run_blind_gpmi_s2.py'):
        assert required in files
        assert files[required].is_file()

    args = rbm.build_parser().parse_args(['--exp_id', 'x', '--kernels', 'rbf', '--methods', 'gpmi1'])
    cfg = rgs2.make_protocol_config(0.04, 0.04)(args)
    assert math.isclose(cfg['belief']['lengthscale'], 0.04, abs_tol=1e-12)
    assert cfg['extension'] == dict(version='gpmi_v1', methods={'gpmi1': 1, 'gpmi4': 4}, headings=32)
    assert cfg['sensitivity_extension'] == dict(version=rbs.EXTENSION_VERSION, start_mode='uniform', lengthscale=0.04)
    assert cfg['gpmi_s2_extension'] == dict(version='gpmi_s2_v1', mode='coupled', lengthscale=0.04, plan_lengthscale=0.04)

    cfg_mis = rgs2.make_protocol_config(0.08, 0.16)(args)
    assert math.isclose(cfg_mis['belief']['lengthscale'], 0.08, abs_tol=1e-12)
    assert 'sensitivity_extension' not in cfg_mis
    assert cfg_mis['gpmi_s2_extension'] == dict(version='gpmi_s2_v1', mode='misspec', lengthscale=0.08, plan_lengthscale=0.16)


def test_guards_reject_ak_and_non_gpmi_in_misspec():
    with pytest.raises(ValueError, match='RBF only'):
        rgs2.run_missions(['--exp_id', 'x', '--kernels', 'rbf,ak', '--methods', 'gpmi1', '--lengthscale', '0.04'])
    with pytest.raises(ValueError, match='only applies to'):
        rgs2.run_missions(['--exp_id', 'x', '--kernels', 'rbf', '--methods', 'igreedy',
                           '--lengthscale', '0.08', '--plan_lengthscale', '0.04'])


def test_smoke_coupled_and_misspec_missions_and_analysis(tmp_path):
    """End-to-end CPU smoke: S2 base vs coupled gpmi1 (ls=0.04), plus misspec (plan=0.04, score=0.08)."""
    out_root = tmp_path / 'runs'
    # Tiny 1-shape, 1-seed, 2-round coupled run (D_max=8, seg_budget=4)
    common = [
        '--out_root', str(out_root),
        '--shape_set', 'VAL', '--shapes', 'A',
        '--kernels', 'rbf', '--seeds', '0',
        '--seg_budget', '4.0', '--nominal_rounds', '2', '--max_rounds', '2', '--d_max', '8.0',
        '--device', 'cpu',
    ]
    assert rbs.run_missions(['--exp_id', 's2_base_smoke', '--methods', 'igreedy,lawn', '--lengthscale', '0.04'] + common) == 0
    assert rgs2.run_missions(['--exp_id', 's2_gpmi_smoke', '--methods', 'gpmi1', '--lengthscale', '0.04'] + common) == 0
    assert rgs2.run_missions(['--exp_id', 's2_mis_smoke', '--methods', 'gpmi1',
                              '--lengthscale', '0.08', '--plan_lengthscale', '0.04'] + common) == 0

    # Manifests must carry the exact lengthscale and extension metadata
    m_base = json.loads((out_root / 's2_base_smoke' / 'manifest.json').read_text(encoding='utf-8'))
    m_ext = json.loads((out_root / 's2_gpmi_smoke' / 'manifest.json').read_text(encoding='utf-8'))
    m_mis = json.loads((out_root / 's2_mis_smoke' / 'manifest.json').read_text(encoding='utf-8'))
    assert math.isclose(m_base['identity']['config']['belief']['lengthscale'], 0.04)
    assert math.isclose(m_ext['identity']['config']['belief']['lengthscale'], 0.04)
    assert m_ext['identity']['config']['sensitivity_extension'] == m_base['identity']['config']['sensitivity_extension']
    assert m_ext['identity']['config']['gpmi_s2_extension']['mode'] == 'coupled'
    assert math.isclose(m_mis['identity']['config']['belief']['lengthscale'], 0.08)
    assert m_mis['identity']['config']['gpmi_s2_extension'] == dict(
        version='gpmi_s2_v1', mode='misspec', lengthscale=0.08, plan_lengthscale=0.04)

    # Confirm actual trajectories differ between ls=0.04 and ls=0.08/plan=0.04 scoring beliefs (different mu)
    npz_c = next((out_root / 's2_gpmi_smoke').rglob('*.npz'))
    npz_m = next((out_root / 's2_mis_smoke').rglob('*.npz'))
    with np.load(npz_c) as zc, np.load(npz_m) as zm:
        assert zc['obs_xy'].shape[0] > 50 and zm['obs_xy'].shape[0] > 50
        # Same planning kernel (0.04) + same start + same RBF open-loop design => identical path_xy,
        # while live belief mu differs because coupled uses ls=0.04 and misspec uses ls=0.08!
        assert np.allclose(zc['path_xy'], zm['path_xy'], atol=1e-5)
        assert not np.allclose(zc['mu'], zm['mu'], atol=1e-3)


def test_analyse_levels_holm_duplicate_merge_and_short_window_guard():
    """Verify A=greek_upper_0 merge, Holm-6 adjustment, and conservative p=1 short-window guard."""
    shapes = ['A', 'greek_upper_0'] + [f's{i}' for i in range(10)]
    dup = dict(base.DEFAULT_DUPLICATES)
    methods = ('gpmi1', 'igreedy', 'dit630@0', 'dit630+A25')

    def make_level(label: str, ls: float, short_h: bool = False):
        ms, hs = [], []
        for idx, sh in enumerate(shapes):
            for sd in (0, 1, 2):
                for m in methods:
                    is_g = m == 'gpmi1'
                    t90 = 25.0 + idx * 0.5 if is_g else 45.0 + idx * 0.5
                    last_obs = 55.0 if (short_h and is_g and sh == 's0' and sd == 0) else 60.0
                    ms.append(dict(
                        kernel='rbf', shape=sh, seed=sd, method=m,
                        rec90=True, time90=t90, rec75=True, time75=t90 - 5.0,
                        last_observed=last_obs,
                    ))
                    for d in (5, 10, 20, 40, 60):
                        val = (0.10 if is_g else 0.25) if d <= last_obs else float('nan')
                        hs.append(dict(kernel='rbf', shape=sh, seed=sd, method=m, D=d, hellinger=val))
        return dict(label=label, score_ls=ls, plan_ls=ls, missions=ms, horizons=hs,
                    rounds_info=[], base_methods=ags2.PRIMARY_REF, e_truth=None)

    res = ags2.analyse_levels([make_level('ls=0.04', 0.04, False), make_level('ls=0.16', 0.16, True)],
                              'coupled', dup, n_boot=500)
    prim = res['primary']
    assert len(prim) == 12
    rmdt_rows = [r for r in prim if r['endpoint'] == 'RMDT90']
    hmean_rows = [r for r in prim if r['endpoint'] == 'H_mean']
    assert all(r['n_units'] == 11 for r in prim)  # A + greek_upper_0 merged: 12 -> 11
    assert all(r['family_size'] == 6 for r in prim)
    assert all(r['reject_holm'] and math.isclose(r['median_diff'], -20.0, abs_tol=1e-9) for r in rmdt_rows)
    # ls=0.16 has 1 short mission => conservative p_two == 1.0 while p_two_observed < 0.01
    h_ls16 = [r for r in hmean_rows if r['level'] == 'ls=0.16']
    assert all(r['short_window_missions'] == 1 and r['p_two'] == 1.0 and r['p_two_observed'] < 0.01 for r in h_ls16)
    h_ls04 = [r for r in hmean_rows if r['level'] == 'ls=0.04']
    assert all(r['short_window_missions'] == 0 and r['reject_holm'] for r in h_ls04)


def test_check_compatible_s2_refuses_mismatched_lengthscale():
    man_b = dict(identity=dict(config=dict(
        shape_set='VAL', obstacles='none', ds=5.0 / 64, seg_budget=5.0, d_max=60.0,
        nominal_rounds=12, max_rounds=20, kappa0=2.0, kappa1=0.0,
        sensor=dict(noise_std=0.05), belief=dict(gp_noise=0.05, lengthscale=0.04),
        planner=dict(n_init=16, cfm_steps=16),
        sensitivity_extension=dict(version=rbs.EXTENSION_VERSION, start_mode='uniform', lengthscale=0.04),
    )))
    man_e = dict(identity=dict(config=dict(
        shape_set='VAL', obstacles='none', ds=5.0 / 64, seg_budget=5.0, d_max=60.0,
        nominal_rounds=12, max_rounds=20, kappa0=2.0, kappa1=0.0,
        sensor=dict(noise_std=0.05), belief=dict(gp_noise=0.05, lengthscale=0.16),
        planner=dict(n_init=16, cfm_steps=16),
        extension=dict(version='gpmi_v1', methods={'gpmi1': 1, 'gpmi4': 4}, headings=32),
        sensitivity_extension=dict(version=rbs.EXTENSION_VERSION, start_mode='uniform', lengthscale=0.16),
        gpmi_s2_extension=dict(version='gpmi_s2_v1', mode='coupled', lengthscale=0.16, plan_lengthscale=0.16),
    )))
    cfg = dict(d_max=60, step=1, ak_rule='causal', gp_noise=0.05, lengthscale=0.04, href_sha='abc')
    with pytest.raises(ValueError):
        ags2.check_compatible_s2(man_b, man_e, cfg, cfg, 'coupled', 0.04, 0.04)


def test_cli_coupled_and_misspec_end_to_end(tmp_path, monkeypatch):
    """Exercise analyze_e1_gpmi_s2.main() end-to-end on synthetic run bundles (coupled + misspec)."""
    import csv

    runs_root = tmp_path / 'runs'
    shapes = ['A', 'greek_upper_0', 'digit_5', 'h_shape', 'rand_gmm_0', 'organic_0']

    def write_bundle(name: str, score_ls: float, plan_ls: float, mode: str | None, methods: tuple[str, ...]):
        rd = runs_root / name
        (rd / 'analysis').mkdir(parents=True, exist_ok=True)
        cfg = dict(
            shape_set='VAL', obstacles='none', ds=5.0 / 64, seg_budget=5.0, d_max=60.0,
            nominal_rounds=12, max_rounds=20, kappa0=2.0, kappa1=0.0,
            sensor=dict(noise_std=0.05), belief=dict(gp_noise=0.05, lengthscale=score_ls),
            planner=dict(n_init=16, cfm_steps=16),
        )
        if abs(score_ls - 0.08) > 1e-12:
            cfg['sensitivity_extension'] = dict(
                version=rbs.EXTENSION_VERSION, start_mode='uniform', lengthscale=score_ls)
        if mode is not None:
            cfg['extension'] = dict(version='gpmi_v1', methods={'gpmi1': 1, 'gpmi4': 4}, headings=32)
            if mode != 'e18':
                cfg['gpmi_s2_extension'] = dict(
                    version='gpmi_s2_v1', mode=mode, lengthscale=score_ls, plan_lengthscale=plan_ls)
        code_hashes = {'run_blind_missions.py': 'h1'}
        if abs(score_ls - 0.08) > 1e-12:
            code_hashes['run_blind_sensitivities.py'] = 'h2'
        if mode is not None:
            code_hashes.update({'run_blind_gpmi.py': 'h3', 'run_blind_sensitivities.py': 'h2',
                                'run_blind_gpmi_s2.py': 'h4'})
        fp = f'fp_{name}'
        (rd / 'manifest.json').write_text(
            json.dumps(dict(fingerprint=fp, identity=dict(config=cfg, checkpoints=dict(dit630='ck'), code=code_hashes))),
            encoding='utf-8')
        acfg = dict(version='analyze_e1_v1', d_max=60, step=1, ak_rule='causal',
                    gp_noise=0.05, lengthscale=score_ls, href_sha='h0', fingerprint=fp)
        (rd / 'analysis' / 'analysis_config.json').write_text(json.dumps(acfg), encoding='utf-8')

        m_rows, h_rows, r_rows = [], [], []
        for idx, sh in enumerate(shapes):
            for sd in (0, 1):
                for m in methods:
                    t90 = 28.0 + idx if m == 'gpmi1' else 48.0 + idx
                    m_rows.append(dict(
                        kernel='rbf', shape=sh, seed=sd, method=m,
                        rec90=True, time90=t90, rec75=True, time75=t90 - 4.0, last_observed=60.0,
                    ))
                    for d in (5, 10, 20, 40, 60):
                        h_rows.append(dict(
                            kernel='rbf', shape=sh, seed=sd, method=m, D=d,
                            hellinger=0.11 if m == 'gpmi1' else 0.24,
                        ))
                    r_rows.append(dict(
                        kernel='rbf', shape=sh, seed=sd, method=m, round=0,
                        realized_len=5.0, info_gain=25.0, t_plan=0.16, contended=False,
                    ))
        for fn, rows in (('missions.csv', m_rows), ('horizons.csv', h_rows), ('rounds_info.csv', r_rows)):
            with (rd / 'analysis' / fn).open('w', newline='', encoding='utf-8') as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    write_bundle('base_004', 0.04, 0.04, None, ags2.PRIMARY_REF)
    write_bundle('ext_004', 0.04, 0.04, 'coupled', ('gpmi1',))
    write_bundle('base_008', 0.08, 0.08, None, ags2.PRIMARY_REF)
    write_bundle('mis_004', 0.08, 0.04, 'misspec', ('gpmi1',))
    write_bundle('matched_008', 0.08, 0.08, 'e18', ('gpmi1',))
    write_bundle('matched_wrong_ls', 0.04, 0.04, 'e18', ('gpmi1',))

    # Exercise the default coefficient computation. Only the archived paths are synthetic.
    grid = np.ones((96, 96), dtype=np.float64)
    monkeypatch.setattr(rbm, 'load_shape_set', lambda *_: [(s, grid) for s in shapes])

    def fake_path_scores(run_dir, missions, coeffs):
        assert set(coeffs) == set(shapes)
        assert all(np.isfinite(part).all() for part in coeffs['A'])
        assert coeffs['A'][0].shape == (100,)
        scores = {}
        for m in missions:
            scores.setdefault(('rbf', m['method']), {})[m['shape'], m['seed']] = 0.0
        return scores

    monkeypatch.setattr(ags2.gconf, 'mission_e_arclen_60', fake_path_scores)
    out_c = tmp_path / 'out_coupled'
    assert ags2.main([
        'coupled', '--runs_root', str(runs_root),
        '--pair', '0.04:base_004:ext_004',
        '--out', str(out_c), '--n_boot', '200', '--allow_incomplete',
    ]) == 0
    assert (out_c / 's2_gpmi_coupled_e_truth.csv').is_file()
    assert (out_c / 's2_gpmi_coupled_primary.csv').is_file()
    assert (out_c / 's2_gpmi_coupled_cells.csv').is_file()
    assert json.loads((out_c / 'summary.json').read_text(encoding='utf-8'))['mode'] == 'coupled'

    out_m = tmp_path / 'out_misspec'
    assert ags2.main([
        'misspec', '--runs_root', str(runs_root),
        '--pair', '0.04:base_008:mis_004',
        '--matched_gpmi', 'matched_008',
        '--out', str(out_m), '--n_boot', '200', '--skip_e_truth', '--allow_incomplete',
    ]) == 0
    assert (out_m / 's2_gpmi_misspec_primary.csv').is_file()
    assert (out_m / 's2_gpmi_misspec_vs_matched.csv').is_file()
    assert json.loads((out_m / 'summary.json').read_text(encoding='utf-8'))['mode'] == 'misspec'

    # The matched reference must share protocol and H_ref with the base run (review #152)
    with pytest.raises(ValueError, match='different protocols'):
        ags2.main(['misspec', '--runs_root', str(runs_root), '--pair', '0.04:base_008:mis_004',
                   '--matched_gpmi', 'matched_wrong_ls', '--out', str(tmp_path / 'out_bad'),
                   '--n_boot', '200', '--skip_e_truth', '--allow_incomplete'])
