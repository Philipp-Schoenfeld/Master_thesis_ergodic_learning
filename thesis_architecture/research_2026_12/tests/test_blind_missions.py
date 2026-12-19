"""Tests of research_2026_12/run_blind_missions.py (plan P3-P6, P11). CPU only, no networks."""
import json
import pathlib
import sys

import numpy as np
import pytest
import torch

_ARCH = pathlib.Path(__file__).resolve().parents[2]
if str(_ARCH) not in sys.path:
    sys.path.insert(0, str(_ARCH))

from research_2026_12 import fingerprint, rng_streams  # noqa: E402
from research_2026_12 import run_blind_missions as rbm  # noqa: E402

DS = 5.0 / 64


def _args(**over):
    a = rbm.build_parser().parse_args(['--exp_id', 'x', '--device', 'cpu', '--max_rounds', '2',
                                       '--ak_fit_iters', '5'])
    for k, v in over.items():
        setattr(a, k, v)
    return a


@pytest.fixture(scope='module')
def ctx():
    return rbm.Context(_args())


@pytest.fixture(scope='module')
def truth_A():
    return dict(rbm.load_shape_set('VAL', ['A'], 96))['A']


def _line(p0, p1, n=50):
    t = torch.linspace(0, 1, n, dtype=torch.float64)[:, None]
    return torch.as_tensor(p0, dtype=torch.float64) * (1 - t) + torch.as_tensor(p1, dtype=torch.float64) * t


def test_method_sets():
    assert len(rbm.M1) == 14 and len(set(rbm.M1)) == 14
    assert set(rbm.M1C) <= set(rbm.M1)
    assert rbm.parse_method('old500@0') == dict(kind='net', model='old500', iters=0)
    assert rbm.parse_method('dit630+A25')['iters'] == 25
    assert rbm.parse_method('lin+A500') == dict(kind='rays', model=None, iters=500)
    with pytest.raises(ValueError):
        rbm.parse_method('old500@5')
    assert rbm.expand_methods('M1c,rw')[-1] == 'rw'


def test_kappa_schedule_holds_after_nominal_rounds():
    k = rbm.kappas_for(_args(max_rounds=20))
    assert len(k) == 20 and k[0] == pytest.approx(3.0) and k[11] == pytest.approx(0.3)
    assert all(v == pytest.approx(0.3) for v in k[11:])


def test_sensor_spacing_continues_across_rounds():
    truth = torch.rand(96, 96, generator=torch.Generator().manual_seed(0))
    s = rbm.SpacedSensor(truth, DS, rng_streams.IndexedNoise(1, 0.05))
    s(0, _line([0.1, 0.1], [0.9, 0.1]))            # length 0.8
    s(1, _line([0.9, 0.1], [0.9, 0.7]))            # length 0.6
    arr = s.arrays()
    cum = arr['obs_cum_dist']
    assert cum[0] == pytest.approx(DS)               # the start itself is not measured
    assert np.allclose(np.diff(cum), DS)
    assert cum[-1] <= 1.4 + 1e-9 and 1.4 - cum[-1] < DS
    assert arr['obs_round'].tolist().count(0) == int(np.floor(0.8 / DS))
    # position = arc-length point on the polyline
    k = int(np.floor(0.8 / DS))                      # first observation of round 1
    assert np.allclose(arr['obs_xy'][k], [0.9, 0.1 + (cum[k] - 0.8)], atol=1e-9)
    assert s.round_len == pytest.approx([0.8, 0.6])


def test_identical_layouts_get_identical_noise_across_planners():
    """Two 'planners' drive the same overall path but split into rounds differently, a third one
    drives elsewhere: observation k always carries the same noise value."""
    truth = torch.rand(96, 96, generator=torch.Generator().manual_seed(1))
    rs = rng_streams.RngStreams('E1', 'A', 0)
    path = _line([0.1, 0.2], [0.9, 0.8], 200)
    a = rbm.SpacedSensor(truth, DS, rs.noise(0.05))
    a(0, path[:80]); a(1, path[79:])
    b = rbm.SpacedSensor(truth, DS, rs.noise(0.05))
    b(0, path[:130]); b(1, path[129:])
    c = rbm.SpacedSensor(truth, DS, rs.noise(0.05))
    c(0, _line([0.5, 0.5], [0.1, 0.9], 100))
    A, B, C = a.arrays(), b.arrays(), c.arrays()
    # positions agree up to float summation order of the arc length (round split differs)
    assert np.allclose(A['obs_xy'], B['obs_xy'], atol=1e-12)
    assert np.allclose(A['obs_val'], B['obs_val'], atol=1e-12)
    assert np.array_equal(A['obs_val'] - A['obs_clean'], B['obs_val'] - B['obs_clean'])
    n = min(len(A['obs_val']), len(C['obs_val']))
    assert np.allclose((A['obs_val'] - A['obs_clean'])[:n], (C['obs_val'] - C['obs_clean'])[:n])
    other = rbm.SpacedSensor(truth, DS, rng_streams.RngStreams('E1', 'A', 1).noise(0.05))
    other(0, path)
    assert not np.allclose(other.arrays()['obs_val'], A['obs_val'])


def test_common_start_is_truth_and_method_independent():
    s1 = rbm.common_start(rng_streams.RngStreams('E1', 'A', 0))
    s2 = rbm.common_start(rng_streams.RngStreams('E1', 'A', 0))
    assert np.array_equal(s1, s2) and np.all((s1 >= 0.1) & (s1 <= 0.9))
    assert not np.array_equal(s1, rbm.common_start(rng_streams.RngStreams('E1', 'A', 1)))


def test_lawn_round0_includes_approach():
    from sample_annealed_mission_overview import lawnmower_round_fn
    start = torch.tensor([0.7, 0.4])
    pts = rbm.lawn_fn(5.0, 3)(0, start, None)
    sweep = lawnmower_round_fn(5.0, 3)(0, start, None)
    assert torch.allclose(pts[0], start) and torch.allclose(pts[1:], sweep)
    approach = float(torch.linalg.norm(start - sweep[0]))
    assert rbm.horizons.polyline_length(pts.numpy()) == pytest.approx(
        approach + rbm.horizons.polyline_length(sweep.numpy()), rel=1e-6)


@pytest.mark.parametrize('kernel', ['rbf', 'ak'])
def test_mission_smoke_and_horizon_replay(ctx, truth_A, kernel):
    arrays, summary = rbm.run_one_mission(ctx, kernel, 'A', truth_A, 0, 'lawn')
    assert summary['n_rounds'] == 2 and summary['admin_censored'] and summary['stop_reason'] == 'max_rounds'
    start = np.asarray(summary['start'])
    # lawnmower round 0 = approach + full sweep (resampled driven polyline, corners kept to ~1e-3)
    assert arrays['path_xy'][0] == pytest.approx(start, abs=1e-6)
    assert arrays['realized_len'][0] > 5.0 * 0.9 + 0.5 * np.linalg.norm(start - 0.06)
    assert np.allclose(np.diff(arrays['obs_cum_dist']), DS)
    assert arrays['cum_dist'][-1] == pytest.approx(arrays['realized_len'].sum())
    assert arrays['mu'].shape == (3, 64, 64)
    # replay at round ends reproduces the stored beliefs (RBF exact; AK with the stored round state)
    for r in range(2):
        mu, sd = rbm.replay_belief(arrays, float(arrays['cum_dist'][r]), kernel, 0.05, 0.08)
        assert np.allclose(mu, arrays['mu'][r + 1], atol=1e-5)
        assert np.allclose(sd, arrays['sd'][r + 1], atol=1e-5)
    mu0, sd0 = rbm.replay_belief(arrays, 0.0, kernel, 0.05, 0.08)
    assert np.all(mu0 == 0) and np.allclose(sd0, 1.0)
    assert rbm.replay_belief(arrays, float(arrays['cum_dist'][-1]) + 1.0, kernel, 0.05, 0.08) is None
    if kernel == 'ak':
        assert any(k.startswith('ak_r1__') for k in arrays)
        assert any(k.startswith('ak_rinit__') for k in arrays)
        # mid-round 1 the causal replay uses the round-0 state, 'next_end' the round-1 state
        Dm = 0.5 * float(arrays['cum_dist'][0] + arrays['cum_dist'][1])
        mu_c, _ = rbm.replay_belief(arrays, Dm, kernel, 0.05, 0.08)
        mu_n, _ = rbm.replay_belief(arrays, Dm, kernel, 0.05, 0.08, ak_rule='next_end')
        assert np.isfinite(mu_c).all() and not np.allclose(mu_c, mu_n)


def test_ak_state_rule_is_causal():
    """W3-1r: the AK replay never uses hyperparameters fitted on observations beyond D."""
    ends = [5.0, 10.0]
    f = rbm.ak_state_round_for
    assert [f(ends, D) for D in (0.0, 2.5, 5.0, 7.0, 10.0)] == ['init', 'init', 0, 0, 1]
    assert [f(ends, D, 'next_end') for D in (2.5, 5.0, 7.0, 10.0)] == [0, 0, 1, 1]
    with pytest.raises(ValueError):
        f(ends, 1.0, 'other')


def test_ak_initial_state_matches_live_belief(truth_A):
    """With fit_iters=0 the live AK never changes, so every stored round state must equal the
    stored initial state; mid-round replay then uses exactly the live kernel."""
    ctx0 = rbm.Context(_args(ak_fit_iters=0))
    arrays, summary = rbm.run_one_mission(ctx0, 'ak', 'A', truth_A, 0, 'lawn')
    init = rbm.ak_state_of_round(arrays, 'init')
    for r in range(summary['n_rounds']):
        st = rbm.ak_state_of_round(arrays, r)
        assert st.keys() == init.keys()
        assert all(np.array_equal(st[k], init[k]) for k in init)
    D = 0.5 * float(arrays['cum_dist'][0])
    mu_c, _ = rbm.replay_belief(arrays, D, 'ak', 0.05, 0.08)
    mu_n, _ = rbm.replay_belief(arrays, D, 'ak', 0.05, 0.08, ak_rule='next_end')
    assert np.allclose(mu_c, mu_n, atol=1e-10)       # identical states -> identical replay
    assert isinstance(summary['planner_seed'], int)


def test_refuses_dead_lengthscale_flag(tmp_path):
    with pytest.raises(ValueError):
        rbm.main(['--exp_id', 'x', '--out_root', str(tmp_path), '--methods', 'lawn', '--kernels', 'rbf',
                  '--shapes', 'A', '--seeds', '0', '--device', 'cpu', '--lengthscale', '0.1'])
    assert not (tmp_path / 'x').exists()


def test_two_methods_same_layout_same_noise(ctx, truth_A):
    """Whole-mission check: the same path source under two method labels gives identical data."""
    arr1, _ = rbm.run_one_mission(ctx, 'rbf', 'A', truth_A, 1, 'lawn')
    arr2, _ = rbm.run_one_mission(ctx, 'rbf', 'A', truth_A, 1, 'lawn_copy',
                                  sources=dict(path_fn=rbm.lawn_fn(5.0, 2), seg_budget=None))
    assert np.array_equal(arr1['obs_val'], arr2['obs_val'])
    arr3, _ = rbm.run_one_mission(ctx, 'rbf', 'A', truth_A, 1, 'rw')
    n = min(len(arr1['obs_val']), len(arr3['obs_val']))
    assert np.allclose((arr1['obs_val'] - arr1['obs_clean'])[:n], (arr3['obs_val'] - arr3['obs_clean'])[:n])
    assert arr3['realized_len'][0] <= 5.0 + 1e-6


def test_main_writes_run_dir_and_refuses_incompatible_resume(tmp_path):
    base = ['--exp_id', 'e', '--out_root', str(tmp_path), '--methods', 'lawn,igreedy', '--kernels', 'rbf',
            '--shapes', 'A', '--seeds', '0', '--max_rounds', '1', '--device', 'cpu']
    assert rbm.main(base) == 0
    run = tmp_path / 'e'
    man = json.loads((run / 'manifest.json').read_text())
    assert set(man['identity']['checkpoints']) == set(rbm.NETS)
    assert 'sample_annealed_mission.py' in man['identity']['code']
    files = sorted(p.name for p in (run / 'missions' / 'rbf' / 'A').iterdir())
    assert files == ['s0__igreedy.json', 's0__igreedy.npz', 's0__lawn.json', 's0__lawn.npz']
    assert (run / 'rounds.csv').is_file()
    assert json.loads((run / 'status.json').read_text())['complete']
    with pytest.raises(fingerprint.RunDirExistsError):
        rbm.main(base)
    with pytest.raises(fingerprint.IncompatibleResumeError):
        rbm.main(base + ['--resume', '--ds', '0.1'])
    assert rbm.main(base + ['--resume']) == 0          # identical protocol: resumes, skips both
    assert json.loads((run / 'status.json').read_text())['skipped_existing'] == 2


def test_refuses_transfer_archive(tmp_path):
    with pytest.raises(ValueError):
        rbm.main(['--exp_id', 'x', '--out_root', str(rbm._REPO / 'transfer'), '--methods', 'lawn',
                  '--kernels', 'rbf', '--shapes', 'A', '--seeds', '0', '--device', 'cpu'])
