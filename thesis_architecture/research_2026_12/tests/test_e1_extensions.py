"""Tests of the E1.4 / E1.5 extension runner and analyses. CPU only, no networks, writes to tmp_path."""
import copy
import json

import numpy as np
import pytest
import torch

from research_2026_12 import analyze_e1_factorial as fac
from research_2026_12 import analyze_e1_obstacles as obs
from research_2026_12 import run_blind_extensions as ext
from research_2026_12 import run_blind_missions as rbm


def _args(*extra):
    return rbm.build_parser().parse_args(['--exp_id', 'x', '--device', 'cpu', '--max_rounds', '2',
                                          '--ak_fit_iters', '5', *extra])


@pytest.fixture(scope='module')
def truth():
    return dict(rbm.load_shape_set('VAL', ['A'], 96))['A']


@pytest.fixture(scope='module')
def ctx():
    return rbm.Context(_args())


@pytest.fixture(scope='module')
def ctx_obst():
    return rbm.Context(_args('--obstacles', 'dice6'))


def test_method_names():
    assert ext.parse_method('lin@0') == dict(kind='rays', model=None, iters=0)
    assert ext.parse_method('dit630+T40') == dict(kind='net', model='dit630', iters=40, solver='tsvec')
    assert ext.parse_method('lin+S60')['solver'] == 'sun'
    for m in rbm.M1:
        assert ext.parse_method(m) == rbm.parse_method(m)
    for bad in ('foo+T40', 'dit630+T0', 'dit630+X4', 'lin@5'):
        with pytest.raises(ValueError):
            ext.parse_method(bad)


def test_base_methods_are_unchanged(ctx, truth):
    """The extension must not alter a cell that E1.1 already contains."""
    a = rbm.run_one_mission(ctx, 'rbf', 'A', truth, 0, 'lin+A100')[0]
    pseed = int(rbm.rng_streams.RngStreams('E1', 'A', 0).seed_of('planner') % (2 ** 31 - 1))
    b = rbm.run_one_mission(ctx, 'rbf', 'A', truth, 0, 'lin+A100',
                            sources=ext.method_sources('lin+A100', ctx, pseed))[0]
    np.testing.assert_array_equal(a['path_xy'], b['path_xy'])
    np.testing.assert_array_equal(a['obs_val'], b['obs_val'])


def test_solver_cells_share_the_candidates_and_reduce_the_objective(ctx, truth):
    start = None
    init = None
    for m in ('lin@0', 'lin+T40', 'lin+U40', 'lin+S60'):
        arr, s = rbm.run_one_mission(ctx, 'rbf', 'A', truth, 0, m, sources=ext.method_sources(m, ctx, 1))
        start = arr['start'] if start is None else start
        np.testing.assert_array_equal(arr['start'], start)
        first = s['rounds'][0]
        init = first['E_init_best'] if init is None else init
        assert first['E_init_best'] == pytest.approx(init, rel=1e-6)
        assert np.isfinite(arr['path_xy']).all()
        np.testing.assert_allclose(arr['path_xy'][0], start, atol=1e-5)
        # Only the uncoupled Gauss-Newton solver has to descend: swarm repulsion can raise the energy (#57).
        if m == 'lin+U40':
            assert first['E_ref_best'] < init


def test_greedy_avoids_obstacles(ctx_obst, truth):
    for m in ('igreedy', 'cgreedy'):
        arr, s = rbm.run_one_mission(ctx_obst, 'rbf', 'A', truth, 0, m, sources=ext.method_sources(m, ctx_obst, 1))
        f = obs.feasibility(arr['path_xy'], s['rounds'], ctx_obst.obst)
        assert not f['collision'], f
        assert max(r['realized_len'] for r in s['rounds']) <= 5.0 + 1e-3
    with pytest.raises(NotImplementedError):
        ext.method_sources('lin+T40', ctx_obst, 1)


def test_missions_cli_restores_the_base_module(tmp_path):
    before = rbm.parse_method, rbm.method_sources, rbm.code_files, rbm.protocol_config
    args = ['--out_root', str(tmp_path), '--exp_id', 'e', '--methods', 'lin@0', '--kernels', 'rbf', '--shapes', 'A',
            '--seeds', '0', '--max_rounds', '1', '--device', 'cpu']
    assert ext.main(['missions', *args]) == 0
    assert (rbm.parse_method, rbm.method_sources, rbm.code_files, rbm.protocol_config) == before
    man = json.loads((tmp_path / 'e/manifest.json').read_text())['identity']
    assert man['config']['extension']['tsvec']['settings'] == ext.TSVEC
    assert {'run_blind_extensions.py', 'tsvec_svgd.py', 'sun_refine.py'} <= set(man['code'])
    with pytest.raises(rbm.fingerprint.IncompatibleResumeError):
        rbm.main([*args, '--resume', '--methods', 'lin+A100'])


def test_obstacle_survey_stays_free_and_is_fingerprinted(tmp_path):
    import workspace_obstacles as wo
    obst = wo.make_obstacles('dice6')
    path = ext.detour_boustrophedon(obst)(0.05, np.array([0.5, 0.5]))
    assert wo.path_stats(path, obst)['pen_max'] == 0
    assert ext.main(['href', '--obstacles', 'dice6', '--out_root', str(tmp_path), '--exp_id', 'h', '--shapes', 'A',
                     '--kernels', 'rbf', '--seeds', '0', '--device', 'cpu']) == 0
    cfg = json.loads((tmp_path / 'h/manifest.json').read_text())['identity']['config']
    assert cfg['obstacles'] == 'dice6'
    ref = json.loads((tmp_path / 'h/h_ref.json').read_text())['rbf']['A']
    assert ref['H_ref'] < ref['H0']


# --- factorial analysis -----------------------------------------------------------------------

def _synthetic(prior=-6.0, refine=2.0, inter=5.0):
    """Known additive structure: prior effect at K=0, refinement effect, interaction at K=100."""
    rng = np.random.default_rng(0)
    ms, hz = [], []
    shapes = [f'rand_gmm_simple_{i}' for i in range(12)] + [f'g{i}' for i in range(12)]
    for s in shapes:
        for seed in range(3):
            level = rng.normal(40, 3)          # shared by all methods: must cancel in the pairing
            for k in fac.base.KERNELS:
                for m in fac.CELLS + fac.SOLVER_CELLS:
                    net = not m.startswith('lin')
                    t = level + prior * net + refine * (not m.endswith('@0')) + inter * (net and m.endswith('A100'))
                    ms.append(dict(kernel=k, method=m, shape=s, seed=seed, last_observed=60, rec90=True, time90=t, rec75=True,
                                   time75=t / 2))
                    hz += [dict(kernel=k, method=m, shape=s, seed=seed, D=float(D), hellinger=t / 100)
                           for D in (0, 10, 30, 50)]
    return ms, hz


def test_factorial_recovers_known_effects():
    ms, hz = _synthetic()
    t = fac.analyse(ms, hz, {}, 200)
    assert len(t['e14_primary']) == 12 and {r['family_size'] for r in t['e14_primary']} == {6}
    for r in t['e14_primary']:
        assert r['median_diff'] == pytest.approx(5.0 if r['endpoint'] == 'RMDT90' else 0.05)
        assert r['reject_holm'] and r['n_units'] == 24
    by = {(r['effect'], r['net'], r['endpoint']): r['median_diff'] for r in t['e14_exploratory']}
    assert by['prior_at_K0', 'dit630', 'RMDT90'] == pytest.approx(-6)
    assert by['refinement_25_vs_0', 'lin', 'RMDT90'] == pytest.approx(2)
    assert by['interaction_25_vs_0', 'old500', 'RMDT90'] == pytest.approx(0, abs=1e-9)
    assert {(r['prior'], r['refinement']) for r in t['e14_reading']} == {('helps', 'hurts')}


def test_factorial_rejects_incomplete_and_duplicate_cells():
    ms, hz = _synthetic()
    with pytest.raises(ValueError, match='incomplete|unpaired'):
        fac.analyse(ms[:-1], hz, {}, 50)
    with pytest.raises(ValueError, match='duplicate'):
        fac.analyse(ms + ms[-1:], hz, {}, 50)


def test_panel_and_censoring_guards():
    shapes = [f's{i}' for i in range(25)]
    ms = [dict(kernel=k, method='lin@0', shape=s, seed=i, last_observed=60,
               admin_censored=False, rec75=False, rec90=False, rec95=False)
          for k in fac.base.KERNELS for s in shapes for i in range(3)]
    hz = [dict(m, D=d, hellinger=0.3) for m in ms for d in range(61)]
    fac.validate_panel(ms, hz, ['lin@0'], shapes)
    with pytest.raises(ValueError, match='incomplete'):
        fac.validate_panel([r for r in ms if r['shape'] != 's0'], hz, ['lin@0'], shapes)
    with pytest.raises(ValueError, match='incomplete'):
        fac.validate_panel(ms, hz[:-1], ['lin@0'], shapes)
    ms[-1].update(last_observed=59, admin_censored=True, rec90=True, time90=30)
    hz[-1]['hellinger'] = np.nan
    with pytest.raises(ValueError, match='invalid recovery'):
        fac.validate_panel(ms, hz, ['lin@0'], shapes)
    ms[-1]['rec90'] = False
    fac.validate_panel(ms, hz, ['lin@0'], shapes)
    assert fac.base.rmdt_value('90', 60)(ms[-1]) == 60


def test_truncated_mean_cannot_trigger_a_claim():
    ms, hz = _synthetic()
    ms[0].update(last_observed=59, rec90=False, rec75=False)
    tables = fac.analyse(ms, hz, {}, 50)
    affected = [r for r in tables['e14_primary'] if r.get('short_window_missions')]
    assert len(affected) == 1
    assert affected[0]['p_holm'] == 1 and affected[0]['family_size'] == 6
    assert affected[0]['p_observed'] < 0.05                # kept for the report, not used for the decision
    assert affected[0]['kernel'] == ms[0]['kernel'] and affected[0]['net'] == 'dit630'
    assert next(r for r in tables['e14_reading'] if r['kernel'] == ms[0]['kernel']
                and r['net'] == 'dit630' and r['endpoint'] == 'H_mean')['prior'] == 'unresolved'


def test_compatibility_guard():
    man = dict(fingerprint='a', identity=dict(config=dict(d_max=60), checkpoints=dict(x='1'), code=dict(f='h')))
    cfg = dict(version=1, d_max=60, step=1, ak_rule='causal', gp_noise=.05, lengthscale=.08, href_sha='r',
               fingerprint='a')
    other = copy.deepcopy(man)
    other['identity']['config']['extension'] = {}
    other['identity']['code']['new'] = 'n'
    fac.check_compatible(man, other, cfg, cfg)
    for path, val in (('config', dict(d_max=50)), ('code', dict(f='changed')), ('checkpoints', dict(x='2'))):
        bad = copy.deepcopy(other)
        bad['identity'][path] = val
        with pytest.raises(ValueError):
            fac.check_compatible(man, bad, cfg, cfg)
    with pytest.raises(ValueError):
        fac.check_compatible(man, other, cfg, dict(cfg, href_sha='other'))


def test_collision_is_detected(ctx_obst):
    import workspace_obstacles as wo
    c = wo.arrays(ctx_obst.obst)[0][0]
    rounds = [dict(obs_fallback=float('nan'), obs_viol_ref=float('nan'), realized_len=1.0)]
    line = np.array([[c[0] - 0.2, c[1]], [c[0] + 0.2, c[1]]])     # both ends free, segment through the centre
    assert obs.feasibility(line, rounds, ctx_obst.obst)['collision']
    assert obs.path_stats(line, ctx_obst.obst)['len_in_frac'] == pytest.approx(0.4)
    # A shallow chord whose endpoints (and hence a 0.002-spaced scan) are both free.
    for depth in (0.5e-6, 2e-6):
        a = c + [-0.0009, 0.08 - depth]
        b = c + [0.0009, 0.08 - depth]
        stats = obs.feasibility(np.array([a, a, b]), rounds, ctx_obst.obst)
        assert stats['pen_max'] == pytest.approx(depth)
        assert stats['collision'] == (depth > obs.PEN_TOL)


def test_survey_requires_both_spacings_shared_starts_and_fresh_reference():
    rows = [dict(kernel=k, shape='A', seed=j, spacing=h, H0=0.6, H=0.1 + h,
                 start_x=0.1 + j / 10, start_y=0.5)
            for k in fac.base.KERNELS for h in ext.asr.SPACINGS for j in range(3)]
    ref = ext.asr.freeze(rows)
    assert obs.check_survey(rows, ref, ['A'])['A', 1] == (0.2, 0.5)
    for bad in (rows[:-1], rows[:-1] + [rows[0]], [r for r in rows if r['spacing'] == 0.05]):
        with pytest.raises(ValueError, match='Missing'):
            obs.check_survey(bad, ref, ['A'])
    with pytest.raises(ValueError, match='starts'):
        obs.check_survey([dict(rows[0], start_y=0.6), *rows[1:]], ref, ['A'])
    with pytest.raises(ValueError, match='stale'):
        obs.check_survey(rows, {}, ['A'])
    rows[3]['H'] = 0.5
    with pytest.raises(ValueError, match='criteria'):
        obs.check_survey(rows, ext.asr.freeze(rows), ['A'])


def test_survey_spread_exception_is_opt_in_and_strict():
    rows = [dict(kernel=k, shape=s, seed=j, spacing=h, H0=0.6, H=0.1 + h,
                 start_x=0.1 + j / 10, start_y=0.5)
            for k in fac.base.KERNELS for s in ('A', 'B') for h in ext.asr.SPACINGS for j in range(3)]
    # Induce a spread failure only on rbf:A (spacing_used=0.025) while keeping H_ref < H0.
    for r in rows:
        if r['kernel'] == 'rbf' and r['shape'] == 'A' and r['spacing'] == 0.025 and r['seed'] == 2:
            r['H'] = 0.25
    ref = ext.asr.freeze(rows)
    assert not ref['rbf']['A']['accept_spread'] and ref['rbf']['A']['accept_below_prior']
    assert ref['ak']['A']['accept_spread'] and ref['rbf']['B']['accept_spread']
    # Default rejects any spread failure.
    with pytest.raises(ValueError, match='criteria'):
        obs.check_survey(rows, ref, ['A', 'B'])
    # Explicit allowlist permits only rbf:A.
    allow = obs.parse_spread_exceptions('rbf:A')
    assert allow == {('rbf', 'A')}
    assert obs.check_survey(rows, ref, ['A', 'B'], allow_spread_exceptions=allow)['A', 1] == (0.2, 0.5)
    # Wrong or unknown target still fails.
    with pytest.raises(ValueError, match='criteria'):
        obs.check_survey(rows, ref, ['A', 'B'], allow_spread_exceptions={('rbf', 'B')})
    with pytest.raises(ValueError, match='unknown spread exception'):
        obs.check_survey(rows, ref, ['A', 'B'], allow_spread_exceptions={('rbf', 'Z')})
    with pytest.raises(ValueError, match='kernel:shape'):
        obs.parse_spread_exceptions('bad_token')
    # Even an allowed target still fails if accept_below_prior is violated.
    bad_prior = copy.deepcopy(rows)
    for r in bad_prior:
        if r['kernel'] == 'rbf' and r['shape'] == 'A':
            r['H'] = 0.65
    with pytest.raises(ValueError, match='criteria'):
        obs.check_survey(bad_prior, ext.asr.freeze(bad_prior), ['A', 'B'], allow_spread_exceptions=allow)


def test_dice6_survey_geometry_for_all_val_starts(ctx_obst):
    obst = ctx_obst.obst
    survey = ext.detour_boustrophedon(obst)
    redrawn = 0
    for shape, _ in rbm.load_shape_set('VAL', None, 96):
        for seed in range(3):
            streams = rbm.rng_streams.RngStreams('E1', shape, seed)
            start = rbm.common_start(streams, obst)
            redrawn += not np.array_equal(start, streams.start())
            for spacing in ext.asr.SPACINGS:
                path = survey(spacing, start)
                np.testing.assert_array_equal(path[0], start)
                assert obs.path_stats(path, obst)['pen_max'] == 0.
    assert redrawn == 17


def test_first_round_join_is_one_to_one():
    from research_2026_12 import analyze_e1_round1 as r1
    row = dict(kernel='ak', shape='A', method='selfsup@0', seed=1, round=0, E_init_best=1.,
               E_ref_best=0.5, hellinger=0.1, realized_len=4., info_gain=1., info_gain_per_m=0.25)
    assert len(r1.first_round([row], [row])) == 1
    for a, b in ((2, 1), (1, 2), (1, 0), (0, 1)):
        with pytest.raises(ValueError, match='duplicate|unmatched'):
            r1.first_round([row] * a, [row] * b)


def test_round1_contrast_requires_pairing():
    from research_2026_12 import analyze_e1_round1 as r1
    raw = {(f's{i}', j): dict(E_init=1.0 + i, log_E_plan=0.0, hellinger=0.4, realized_len=5.0, info_gain=10.0,
                              info_gain_per_m=2.0) for i in range(8) for j in range(3)}
    ref = {k: dict(v, log_E_plan=-0.5 - 0.01 * int(k[0][1:]), hellinger=0.4 + 0.001 * int(k[0][1:]))
           for k, v in raw.items()}
    rows = {r['outcome']: r for r in r1.contrast(raw, ref, {}, 100)}
    assert rows['log_E_plan']['median_diff'] == pytest.approx(-0.535) and rows['log_E_plan']['n_refined_lower'] == 8
    assert rows['hellinger']['spearman_E_vs_H'] == pytest.approx(-1)
    ref['s0', 0]['E_init'] = 2.0
    with pytest.raises(ValueError, match='not paired'):
        r1.contrast(raw, ref, {}, 100)
    ref['s0', 0]['E_init'] = float('nan')
    with pytest.raises(ValueError, match='invalid raw energies'):
        r1.contrast(raw, ref, {}, 100)
