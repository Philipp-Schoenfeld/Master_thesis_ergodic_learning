"""Tests of the GP-consistent greedy information baseline. CPU only, writes to tmp_path."""
import json

import numpy as np
import pytest
import torch

from research_2026_12 import belief_metrics as bm
from research_2026_12 import run_blind_missions as rbm
from research_2026_12 import run_blind_gpmi as g

DS = 5.0 / 64


def _belief(kernel='rbf', n=20):
    b = rbm.make_belief(kernel, 0.05, 0.08)
    if n:
        xy = torch.rand((n, 2), generator=torch.Generator().manual_seed(1), dtype=torch.float64)
        super(type(b), b).observe(xy, torch.zeros(n)) if kernel == 'ak' else b.observe(xy, torch.zeros(n))
    return b


@pytest.mark.parametrize('kernel', ['rbf', 'ak'])
@pytest.mark.parametrize('lookahead', [1, 4])
def test_planned_gain_is_the_joint_information_gain(kernel, lookahead):
    b = _belief(kernel)
    fn = g.gpmi_path_fn(1.0, 0, lambda: b, DS, lookahead)
    path = fn(0, torch.tensor([0.5, 0.5])).double()
    assert path.shape == (13, 2) and (path >= 0).all() and (path <= 1).all()
    np.testing.assert_allclose((path[1:] - path[:-1]).norm(dim=-1), DS, atol=1e-6)
    want = bm.joint_info_gain(b._k, b.X.numpy(), path[1:].numpy(), b.noise)
    assert fn.planned[0] == pytest.approx(want, rel=1e-5)
    assert b.n_obs == 20                                    # the live belief is only read


def test_first_step_matches_brute_force():
    b, start = _belief(), torch.tensor([0.4, 0.6], dtype=torch.float64)
    ang = np.arange(32) * 2 * np.pi / 32
    dirs = DS * np.stack([np.cos(ang), np.sin(ang)], -1)
    for lookahead in (1, 3):
        rate = [max(bm.joint_info_gain(b._k, b.X.numpy(), start.numpy() + d * np.arange(1, m + 1)[:, None], b.noise) / m
                    for m in range(1, lookahead + 1)) for d in dirs]
        path = g.gpmi_path_fn(DS, 0, lambda: b, DS, lookahead)(0, start)
        np.testing.assert_allclose(path[1], start + torch.as_tensor(dirs[int(np.argmax(rate))]), atol=1e-6)
    var = b.posterior(start + torch.as_tensor(dirs))[1]
    path = g.gpmi_path_fn(DS, 0, lambda: b, DS, 1)(0, start)
    np.testing.assert_allclose(path[1], start + torch.as_tensor(dirs[int(var.argmax())]), atol=1e-6)


def test_lookahead_leaves_an_exhausted_corner():
    """Surrounded by dense measurements, the look-ahead heads for the unknown side."""
    b = rbm.make_belief('rbf', 0.05, 0.08)
    x = torch.linspace(0, 0.5, 14, dtype=torch.float64)
    b.observe(torch.cartesian_prod(x, torch.linspace(0, 1, 27, dtype=torch.float64)), torch.zeros(14 * 27))
    path = g.gpmi_path_fn(0.5, 0, lambda: b, DS, 8)(0, torch.tensor([0.2, 0.5]))
    assert path[-1, 0] > 0.5


def test_round_starts_and_ends_in_the_corner():
    b = _belief(n=0)
    path = g.gpmi_path_fn(5.0, 3, lambda: b, DS, 8)(0, torch.tensor([0.0, 1.0]))
    assert len(path) == 65 and (path >= 0).all() and (path <= 1).all()


def test_missions_are_paired_and_the_base_module_is_restored(tmp_path):
    before = rbm.parse_method, rbm.method_sources, rbm.code_files, rbm.protocol_config
    args = ['--out_root', str(tmp_path), '--shapes', 'A', '--seeds', '0', '--max_rounds', '2', '--device', 'cpu',
            '--ak_fit_iters', '0']
    assert g.main(['missions', '--exp_id', 'e', '--methods', 'gpmi4,gpmi1,igreedy', '--kernels', 'rbf,ak', *args]) == 0
    assert (rbm.parse_method, rbm.method_sources, rbm.code_files, rbm.protocol_config) == before
    assert rbm.main(['--exp_id', 'base', '--methods', 'igreedy', '--kernels', 'rbf', *args]) == 0
    rec = {p.parent.parent.name + '/' + p.stem: np.load(p) for p in (tmp_path / 'e/missions').rglob('*.npz')}
    assert len(rec) == 6
    base = np.load(next((tmp_path / 'base/missions').rglob('*.npz')))
    np.testing.assert_array_equal(base['path_xy'], rec['rbf/s0__igreedy']['path_xy'])
    for r in rec.values():
        np.testing.assert_array_equal(r['start'], base['start'])
        n = min(len(r['obs_val']), len(base['obs_val']))
        np.testing.assert_allclose((r['obs_val'] - r['obs_clean'])[:n], (base['obs_val'] - base['obs_clean'])[:n],
                                   atol=1e-12)
        assert (r['realized_len'] <= 5.0 + 1e-3).all() and (r['realized_len'] > 4.7).all()
    ident = json.loads((tmp_path / 'e/manifest.json').read_text())['identity']
    assert ident['config']['extension']['methods'] == g.METHODS and 'run_blind_gpmi.py' in ident['code']
    with pytest.raises(ValueError):
        rbm.parse_method('gpmi1')


def _panel():
    from research_2026_12 import analyze_e1_gpmi as an
    ms, hz = [], []
    for i in range(25):
        shape = ['A', 'greek_upper_0'][i] if i < 2 else f's{i}'
        for seed in range(3):
            for k in ('rbf', 'ak'):
                for m in an.NEW + an.REFS:
                    t = 30.0 + i % 5 - 4 * (m == 'gpmi1') - 6 * (m == 'gpmi4')
                    ms.append(dict(kernel=k, method=m, shape=shape, seed=seed, last_observed=60, admin_censored=False,
                                   rec75=True, time75=t / 2, rec90=True, time90=t, rec95=False, time95=60.))
                    hz += [dict(kernel=k, method=m, shape=shape, seed=seed, D=d, hellinger=t / 100) for d in range(61)]
    return an, ms, hz


def test_analysis_recovers_known_differences():
    an, ms, hz = _panel()
    an.fac.validate_panel(ms, hz, an.NEW + an.REFS, {r['shape'] for r in ms})
    t = an.analyse(ms, hz, {'greek_upper_0': 'A'}, 100)
    assert len(t['e18_primary']) == 12
    for r in t['e18_primary']:
        assert r['median_diff'] == pytest.approx(-4.0 if r['endpoint'] == 'RMDT90' else -0.04)
        assert (r['family_size'], r['n_units'], r['reject_holm']) == (6, 24, True)
    look = [r for r in t['e18_exploratory'] if r['effect'] == 'gpmi4_vs_gpmi1' and r['endpoint'] == 'RMDT90']
    assert [r['median_diff'] for r in look] == pytest.approx([-2, -2]) and all('p_holm' not in r for r in look)
    with pytest.raises(ValueError, match='incomplete'):
        an.fac.validate_panel(ms[1:], hz, an.NEW + an.REFS, {r['shape'] for r in ms})


def test_short_window_and_duplicate_weight():
    an, ms, hz = _panel()
    m = ms[0]
    assert m['method'] == 'gpmi1' and m['shape'] == 'A'
    m.update(last_observed=59, admin_censored=True, rec75=False, rec90=False)
    hz[60]['hellinger'] = np.nan
    an.fac.validate_panel(ms, hz, an.NEW + an.REFS, {r['shape'] for r in ms})
    tables = an.analyse(ms, hz, an.base.DEFAULT_DUPLICATES, 100)
    for row in tables['e18_primary']:
        if row['kernel'] == m['kernel'] and row['endpoint'] == 'H_mean':
            assert row['short_window_missions'] == 1
            assert row['p_observed'] < .05 and row['p'] == row['p_holm'] == 1
        else:
            assert row['reject_holm']
    cell = next(c for c in tables['e18_cells'] if (c['kernel'], c['method']) == (m['kernel'], 'gpmi1'))
    assert cell['share_rec90'] == pytest.approx(1 - 1 / (3 * 2 * 24))
    assert cell['mission_share_rec90'] == pytest.approx(74 / 75)


def test_registered_protocol():
    from research_2026_12 import analyze_e1_gpmi as an
    args = rbm.build_parser().parse_args(['--exp_id', 'test', '--device', 'cpu'])
    def manifest(config):
        return dict(identity=dict(config=config, code={}, checkpoints={}), fingerprint='test')
    a, b = manifest(rbm.protocol_config(args)), manifest(g.protocol_config(args))
    cfg = dict(version=1, d_max=60, step=1, ak_rule='causal', gp_noise=.05, lengthscale=.08,
               href_sha='sha', fingerprint='test')
    an.check_protocol(a, b, cfg, cfg)
    with pytest.raises(ValueError, match='H_ref'):
        an.check_protocol(a, b, cfg, dict(cfg, href_sha='other'))
    b['identity']['config']['extension']['headings'] = 16
    with pytest.raises(ValueError, match='E1.8'):
        an.check_protocol(a, b, cfg, cfg)
