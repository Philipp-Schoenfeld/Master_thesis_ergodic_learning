"""Tests of the W6 runner (V2 sampler, V3 guidance) and of analyze_w6. CPU only, writes to tmp_path."""
import json
import math

import numpy as np
import pytest
import torch

from research_2026_12 import analyze_w6 as w6
from research_2026_12 import run_w6 as run
from research_2026_12 import run_blind_missions as rbm
from research_2026_12 import run_prior_quality as rq
from research_2026_12.rng_streams import RngStreams


@pytest.fixture(scope='module')
def ctx():
    return rbm.Context(rbm.build_parser().parse_args(['--exp_id', 'x', '--device', 'cpu', '--max_rounds', '2',
                                                      '--ak_fit_iters', '5', '--cfm_steps', '4', '--n_init', '2']))


@pytest.fixture(scope='module')
def truth():
    return dict(rbm.load_shape_set('VAL', ['A'], 96))['A']


@pytest.mark.parametrize('net', run.NETS)
def test_cached_sampler_is_paired_with_the_original(net):
    phi = dict(rq.targets('VAL'))['A']
    streams = RngStreams('RQ2', 'A', 0)
    start = streams.start().astype(np.float32)
    base, c2, c1 = (run.generate(m, 2, 4, phi, start, streams, 'cpu') for m in (net, f'{net}_c2', f'{net}_c1'))
    np.testing.assert_allclose(c2, base, atol=2e-4)
    assert np.abs(c1 - base).max() > 1e-3


def test_guided_method_names():
    assert run.parse_method('dit630g1+A25') == dict(rbm.parse_method('dit630+A25'), guide_beta=1.0)
    assert run.parse_method('old500g0@0')['guide_beta'] == 0.0
    for m in rbm.M1:
        assert run.parse_method(m) == rbm.parse_method(m)
    for bad in ('dit630g2@0', 'selfsupg1@0', 'ling1+A25', 'dit630g1'):
        with pytest.raises(ValueError):
            run.parse_method(bad)


def _mission(ctx, truth, kernel, method, weight=None):
    a, b = run.mission_patches()
    with a, b:
        pseed = int(RngStreams('E1', 'A', 0).seed_of('planner') % (2 ** 31 - 1))
        src = rbm.method_sources(method, ctx, pseed)
        guided = object.__getattribute__(src['planner'], '_inner')
        if weight is not None:
            guided.args.guide_weight = weight
        arrays, _ = rbm.run_one_mission(ctx, kernel, 'A', truth, 0, method, sources=src)
    return arrays, guided


@pytest.mark.parametrize('kernel', ['rbf', 'ak'])
def test_guidance_uses_the_live_belief(ctx, truth, kernel):
    plain = rbm.run_one_mission(ctx, kernel, 'A', truth, 0, 'dit630@0')[0]
    zero = _mission(ctx, truth, kernel, 'dit630g1@0', weight=0.0)[0]
    # Weight 0 = unguided planner. Later AK rounds only roughly: on the CPU two runs of the unchanged AK runner
    # already differ by up to 2e-3 (threaded kernel fit).
    round0 = plain['path_round'] == 0
    np.testing.assert_allclose(zero['path_xy'][round0], plain['path_xy'][round0], atol=1e-5)
    np.testing.assert_allclose(zero['path_xy'], plain['path_xy'], atol=1e-5 if kernel == 'rbf' else 1e-2)
    g1, guided = _mission(ctx, truth, kernel, 'dit630g1@0')
    g0 = _mission(ctx, truth, kernel, 'dit630g0@0')[0]
    assert len(guided.capture.belief.X) == len(g1['obs_xy'])                       # the mission belief, all rounds
    np.testing.assert_array_equal(g1['start'], plain['start'])
    assert np.isfinite(g1['path_xy']).all()
    first = [a['path_xy'][a['path_round'] == 0] for a in (plain, g0, g1)]
    assert not np.allclose(first[0][-1], first[1][-1], atol=1e-4)
    assert not np.allclose(first[1][-1], first[2][-1], atol=1e-4)


def test_guidance_lowers_its_objective(ctx):
    """The guided batch has a lower mean guide objective than the unguided one from the same noise."""
    from belief_guidance import SpectralInfoGuide
    gen = torch.Generator().manual_seed(1)
    belief = rbm.make_belief('rbf', 0.05, 0.08)
    belief.observe(torch.rand(20, 2, dtype=torch.float64, generator=gen),
                   torch.rand(20, dtype=torch.float64, generator=gen))
    phi = torch.as_tensor(dict(rq.targets('VAL'))['A'])
    target = ctx.ee.target_coeffs(phi)
    parts = rq.registry.sample_particles_from_grid(phi.numpy(), 256, seed=0, device='cpu')
    capture = run.BeliefCapture(lambda: belief)
    capture()
    value = []
    for weight in (0.0, 0.5):
        p = run.GuidedPlanner(ctx.planner('dit630'), ctx.ee, ctx.B32, 1.0, capture, weight=weight)
        torch.manual_seed(0)
        cps = p.plan(parts, n_candidates=4, start=torch.tensor([0.3, 0.4]), target_k=target)
        guide = SpectralInfoGuide(belief, phi, ctx.ee, ctx.B32, beta=1.0)
        value.append(float(guide.objective(cps).mean()))
    assert value[1] < value[0]


def test_patches_are_restored_and_fingerprinted(tmp_path):
    import variant_runner

    def state():
        return (rbm.parse_method, rbm.method_sources, rbm.code_files, rbm.protocol_config,
                variant_runner.build_belief)
    before = state()
    assert run.main(['missions', '--out_root', str(tmp_path), '--exp_id', 'e', '--methods', 'dit630g1@0', '--kernels',
                     'rbf', '--shapes', 'A', '--seeds', '0', '--max_rounds', '1', '--cfm_steps', '2', '--n_init', '2',
                     '--device', 'cpu']) == 0
    assert before == state()
    man = json.loads((tmp_path / 'e/manifest.json').read_text())['identity']
    assert man['config']['extension']['guide'] == run.GUIDE
    assert {'run_w6.py', 'belief_guidance.py'} <= set(man['code'])


def test_statistics():
    assert w6.tost(np.zeros(25), 0.05)['p_tost'] == 0
    d = np.random.default_rng(0).normal(0, 0.02, 24)
    assert w6.tost(d, 0.05)['p_tost'] < 1e-3
    assert w6.tost(d + math.log(1.05) + 0.02, 0.05)['p_tost'] > 0.5
    assert w6.p_less(d, math.log(1.05)) < 1e-3
    assert w6.p_less(d + 0.2, math.log(1.05)) > 0.5
    assert w6.tost_power(0.05, 24, 0.05) > 0.95 and w6.tost_power(0.3, 24, 0.05) < 0.01
    times = {('m', 1, 'adam', k): 0.2 + 0.002 * k for k in (0, 25, 100, 500)}
    assert w6.equal_time_budget(times, 0.4, 'm', 1) == pytest.approx(100)
    assert w6.neighbours(94, [0, 50, 100, 200]) == (50, 100)
    assert w6.neighbours(100, [0, 50, 100, 200]) == (100, 100)
    with pytest.raises(ValueError):
        w6.equal_time_budget(times, 9.0, 'm', 1)


def _curve_rows(factor):
    """Synthetic pool-16 curves of all networks: the _c1 arm has `factor` times the energy of CFG 2."""
    rng = np.random.default_rng(0)
    rows = []
    for i, shape in enumerate(f's{j}' for j in range(24)):
        for n in w6.NETS:
            for suffix, f in (('', 1.0), ('_c1', factor)):
                for it in (0, 25, 50, 100):
                    e = f * (2.0 + i) / (1 + it) * math.exp(rng.normal(0, 0.01))
                    rows.append(dict(layout='none', pool='16', stage='S3' if it else 'S1', solver='adam' if it else 'none',
                                     iterations=str(it), method=n + suffix, shape=shape, seed='0', E_arclen=str(e),
                                     E_param=str(e)))
    return rows


def test_v2_families(monkeypatch):
    monkeypatch.setattr(w6.e2, 'density', lambda s: s)
    times = {(n + s, pool, 'adam', k): b + 0.002 * k for n in w6.NETS for s, b in (('', 0.4), ('_c2', 0.3), ('_c1', 0.2))
             for pool in (1, 16) for k in (0, 25, 100, 500)}
    main, extra, speed = w6.v2(w6.e2.Curves(_curve_rows(1.0)), times)
    assert [r['family'] for r in main] == ['V2a'] * 3 + ['V2b'] * 3 and all(r['accept'] for r in main)
    assert {(r['it_a'], r['it_b']) for r in main[3:]} == {(100, 25)}           # 0.2 s saved = 100 steps, 125 -> 100
    cached = [r for r in extra if r['family'] == 'V2b_cached']
    assert len(cached) == 6 and {(r['b'][-3:], r['it_a']) for r in cached} == {('_c2', 50)}   # 0.1 s saved: 75 -> 50
    assert speed[-1]['time_factor'] == pytest.approx(0.4 / 0.6)
    assert all(r['accept_v2'] for r in main[3:])
    assert sum(r.get('family_size') == 3 and r.get('margin') == 0.1 for r in extra) == 3
    slow = {k: v + (0.05 if k[0].endswith('_c1') else 0) for k, v in times.items()}
    slow_results = w6.v2(w6.e2.Curves(_curve_rows(1.0)), slow)[0]
    assert all(r['accept'] and not r['accept_v2'] for r in slow_results[3:])
    worse = w6.v2(w6.e2.Curves(_curve_rows(1.2)), times)[0]
    assert not any(r['accept'] for r in worse[:3])


def test_v3_acceptance_needs_direction_and_size():
    def values(effect):
        rng = np.random.default_rng(1)
        keys = [(f's{i}', j) for i in range(24) for j in range(3)]
        base = {k: 40 + rng.normal(0, 1) for k in keys}
        out = {}
        for kernel in ('rbf', 'ak'):
            for rest in ('@0', '+A25'):
                for g, f in (('', 1.0), ('g0', 1.0), ('g1', effect)):
                    v = {k: f * x + rng.normal(0, 0.1) for k, x in base.items()}
                    out[kernel, f'dit630{g}{rest}'] = {e: v for e in ('RMDT90', 'RMDT75', 'H_mean', 'H_early', 'H_mid',
                                                                      'H_late')}
        return out
    for effect, accepted in ((0.8, True), (0.95, False), (1.2, False)):
        main, extra = w6.v3(values(effect), {}, 200)
        assert len(main) == 8 and all(r['accept'] == accepted and r['family_size'] == 4 for r in main)
        assert all(r['p_holm'] < 0.05 for r in main)
    assert {r['effect'] for r in extra} >= {'info_term@0', 'target_term+A25'}
    main, _ = w6.v3(values(0.8), {}, 200, censored={('ak', 'dit630g1@0'): 1})
    assert [(r['kernel'], r['effect'], r['endpoint']) for r in main if not r['accept']] == [
        ('ak', 'guided_vs_plain@0', 'H_mean')]


def test_v3_requires_the_full_distance_grid():
    cells = {('rbf', 'dit630@0')}
    shapes = [f's{i}' for i in range(25)]
    ms = [dict(kernel='rbf', method='dit630@0', shape=s, seed=j, last_observed=60, admin_censored=False)
          for s in shapes for j in range(3)]
    hz = [dict(m, D=d, hellinger=0.1) for m in ms for d in range(61)]
    assert w6.check_missions(ms, hz, cells, shapes) == {('rbf', 'dit630@0'): 0}
    for bad in (hz[:-1], hz + hz[:1], hz[:-1] + [dict(hz[-1], hellinger=np.nan)]):
        with pytest.raises(ValueError):
            w6.check_missions(ms, bad, cells, shapes)
    ms[-1].update(last_observed=59, admin_censored=True)
    hz[-1]['hellinger'] = np.nan
    assert w6.check_missions(ms, hz, cells, shapes) == {('rbf', 'dit630@0'): 1}
    with pytest.raises(ValueError):
        w6.check_missions(ms[:-1], hz[:-61], cells, shapes)


@pytest.mark.parametrize('kernel', ['rbf', 'ak'])
def test_guide_preserves_belief_and_start(ctx, kernel):
    b = rbm.make_belief(kernel, 0.05, 0.08)
    b.observe(torch.tensor([[0.3, 0.4]], dtype=torch.float64), torch.tensor([0.6], dtype=torch.float64))
    state = [b.X, b.y] + (list(b.ak.parameters()) if kernel == 'ak' else [])
    before = [t.clone() for t in state]
    capture = run.BeliefCapture(lambda: b)
    capture()
    p = run.GuidedPlanner(ctx.planner('dit630'), ctx.ee, ctx.B32, 1, capture)
    start = torch.tensor([0.3, 0.4])
    phi = np.ones((64, 64), np.float32)
    particles = rq.registry.sample_particles_from_grid(phi, 256, seed=0, device='cpu')
    cps = p.plan(particles, 2, start=start, target_k=ctx.ee.target_coeffs(torch.tensor(phi)))
    torch.testing.assert_close(cps[:, 0], start.expand(2, 2))
    after = [b.X, b.y] + (list(b.ak.parameters()) if kernel == 'ak' else [])
    for old, new in zip(before, after, strict=True):
        assert torch.equal(old, new)
