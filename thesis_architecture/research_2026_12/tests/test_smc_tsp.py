"""Unit tests for E1.9 (run_blind_smc_tsp.py and analyze_e1_smc_tsp.py). CPU only."""
from __future__ import annotations

import json
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

_HERE = pathlib.Path(__file__).resolve().parent
_ARCH = _HERE.parent.parent
if str(_ARCH) not in sys.path:
    sys.path.insert(0, str(_ARCH))

from research_2026_12 import analyze_e1_smc_tsp as ae19  # noqa: E402
from research_2026_12 import horizons  # noqa: E402
from research_2026_12 import run_blind_missions as rbm  # noqa: E402
from research_2026_12 import run_blind_smc_tsp as runner  # noqa: E402


def _make_light_ctx(seg_budget=5.0, obstacles='none'):
    from metrics_explore_exploit import ExploreExploitErgodic
    a = SimpleNamespace(seg_budget=seg_budget, obstacles=obstacles, device='cpu')
    obst = object() if obstacles != 'none' else None
    return SimpleNamespace(a=a, ee=ExploreExploitErgodic(K=10, device='cpu'), n_points=512, obst=obst)


def test_parse_and_obstacle_guard():
    for m in ('smc', 'tsp_ucb'):
        spec = runner.parse_method(m)
        assert spec == dict(kind=m, model=None, iters=0)
    assert runner.parse_method('igreedy')['kind'] == 'igreedy'
    ctx_obs = _make_light_ctx(obstacles='dice6')
    for m in ('smc', 'tsp_ucb'):
        with pytest.raises(NotImplementedError):
            runner.smc_tsp_sources(m, ctx_obs, 42)


def test_smc_and_tsp_ucb_paths_valid_and_budget_matched():
    ctx = _make_light_ctx(seg_budget=5.0)
    start = torch.tensor([0.25, 0.70], dtype=torch.float32)
    g = torch.linspace(0.0, 1.0, 64)
    yy, xx = torch.meshgrid(g, g, indexing='ij')
    peaked = torch.exp(-((xx - 0.75) ** 2 + (yy - 0.25) ** 2) / (2 * 0.07 ** 2))
    flat = torch.ones((64, 64), dtype=torch.float32)

    for m in ('smc', 'tsp_ucb'):
        src = runner.smc_tsp_sources(m, ctx, pseed=12345)
        fn = src['path_fn']
        for r, field in enumerate((flat, peaked)):
            seg = fn(r, start, field, mu=field, sd=flat) if getattr(fn, 'wants_belief', False) else fn(r, start, field)
            arr = seg.detach().cpu().numpy()
            assert arr.ndim == 2 and arr.shape[1] == 2
            assert np.all(np.isfinite(arr))
            assert np.all(arr >= -1e-5) and np.all(arr <= 1.0 + 1e-5)
            assert np.linalg.norm(arr[0] - start.numpy()) < 1e-4
            L = horizons.polyline_length(arr)
            assert 0.0 < L <= 5.0 + 1e-4, f'{m} round {r} exceeds budget: {L}'
            if m == 'smc':
                assert L >= 0.95 * 5.0, f'smc round {r} below P6 conformity (0.95*L): {L}'
            elif r == 0:
                # Flat field has full-domain maxima so budget-filled TSP fills nearly all of L
                assert L >= 4.50, f'tsp_ucb round 0 flat field too short: {L}'


def test_missions_paired_and_base_restored(tmp_path):
    before = rbm.parse_method, rbm.method_sources, rbm.code_files, rbm.protocol_config
    args = ['--out_root', str(tmp_path), '--shapes', 'A', '--seeds', '0',
            '--d_max', '10', '--nominal_rounds', '2', '--max_rounds', '3',
            '--device', 'cpu', '--ak_fit_iters', '0']
    assert runner.main(['--exp_id', 'e19', '--methods', 'smc,tsp_ucb,igreedy', '--kernels', 'rbf,ak', *args]) == 0
    assert (rbm.parse_method, rbm.method_sources, rbm.code_files, rbm.protocol_config) == before
    assert rbm.main(['--exp_id', 'base', '--methods', 'igreedy', '--kernels', 'rbf', *args]) == 0

    rec = {p.parent.parent.name + '/' + p.stem: np.load(p) for p in (tmp_path / 'e19/missions').rglob('*.npz')}
    assert len(rec) == 6
    base_npz = np.load(next((tmp_path / 'base/missions').rglob('*.npz')))
    np.testing.assert_array_equal(base_npz['path_xy'], rec['rbf/s0__igreedy']['path_xy'])
    for r in rec.values():
        np.testing.assert_array_equal(r['start'], base_npz['start'])
        n = min(len(r['obs_val']), len(base_npz['obs_val']))
        np.testing.assert_allclose((r['obs_val'] - r['obs_clean'])[:n],
                                   (base_npz['obs_val'] - base_npz['obs_clean'])[:n], atol=1e-12)
        assert (r['realized_len'] <= 5.0 + 1e-3).all() and (r['realized_len'] > 4.4).all()
        assert float(r['cum_dist'][-1]) >= 10.0 - 1e-5
    ident = json.loads((tmp_path / 'e19/manifest.json').read_text())['identity']
    assert ident['config']['extension']['methods'] == ['smc', 'tsp_ucb']
    assert 'run_blind_smc_tsp.py' in ident['code']
    with pytest.raises(ValueError):
        rbm.parse_method('smc')


def test_registered_protocol_and_analysis():
    args = rbm.build_parser().parse_args(['--exp_id', 'test', '--device', 'cpu'])
    def manifest(config):
        return dict(identity=dict(config=config, code={}, checkpoints={}), fingerprint='test')
    a, b = manifest(rbm.protocol_config(args)), manifest(runner.protocol_config(args))
    cfg = dict(version=1, d_max=60, step=1, ak_rule='causal', gp_noise=.05, lengthscale=.08,
               href_sha='sha', fingerprint='test')
    ae19.check_protocol(a, b, cfg, cfg)
    with pytest.raises(ValueError, match='H_ref'):
        ae19.check_protocol(a, b, cfg, dict(cfg, href_sha='other'))
    b['identity']['config']['extension']['smc_step'] = 0.05
    with pytest.raises(ValueError, match='E1.9'):
        ae19.check_protocol(a, b, cfg, cfg)

    # Synthetic 25-shape panel with A/greek_upper_0 duplicate
    ms, hz = [], []
    for i in range(25):
        shape = ['A', 'greek_upper_0'][i] if i < 2 else f's{i}'
        for seed in range(3):
            for k in ('rbf', 'ak'):
                for m in ae19.NEW + ae19.REFS:
                    t = 35.0 + i % 5 - 3.0 * (m == 'smc') - 5.0 * (m == 'tsp_ucb')
                    ms.append(dict(kernel=k, method=m, shape=shape, seed=seed, last_observed=60,
                                   admin_censored=False, rec75=True, time75=t / 2, rec90=True,
                                   time90=t, rec95=False, time95=60.0))
                    hz += [dict(kernel=k, method=m, shape=shape, seed=seed, D=d, hellinger=t / 100)
                           for d in range(61)]
    ae19.fac.validate_panel(ms, hz, ae19.NEW + ae19.REFS, {r['shape'] for r in ms})
    for r in hz:
        if r['method'] == 'old500@0' and r['shape'] == 's3' and r['D'] == 60:
            r['hellinger'] = np.nan
    tables = ae19.analyse(ms, hz, ae19.base.DEFAULT_DUPLICATES, n_boot=200)
    assert len(tables['e19_primary']) == 12
    pair = next(r for r in tables['e19_exploratory']
                if r['endpoint'] == 'H_60' and r['effect'] == 'smc_vs_old500@0')
    assert (pair['n_pairs'], pair['n_units'], pair['short_window_pairs'], pair['p']) == (72, 23, 3, 1)
    for row in tables['e19_primary']:
        assert (row['family_size'], row['n_units'], row['reject_holm']) == (6, 24, True)
        assert row['median_diff'] == pytest.approx(-3.0 if row['endpoint'] == 'RMDT90' else -0.03)
    vs_row = [r for r in tables['e19_exploratory'] if r['effect'] == 'tsp_ucb_vs_smc' and r['endpoint'] == 'RMDT90']
    assert [r['median_diff'] for r in vs_row] == pytest.approx([-2.0, -2.0])
