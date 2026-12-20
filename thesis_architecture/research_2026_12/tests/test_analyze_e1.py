"""Tests for the E1 horizon analysis (analyze_e1.py) on a synthetic RBF mission."""
import datetime as dt
import json
import os
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from research_2026_12 import analyze_e1 as ae          # noqa: E402
from research_2026_12 import belief_metrics, run_blind_missions as rbm  # noqa: E402

NOISE, LS = 0.05, 0.08


def _truth64():
    # same layout as GPBelief.posterior_grid: rows = y, columns = x, nodes linspace(0, 1)
    g = np.linspace(0, 1, 64)
    Y, X = np.meshgrid(g, g, indexing='ij')
    return np.exp(-((X - 0.3) ** 2 + (Y - 0.6) ** 2) / 0.02)


def _mission(n_rounds=3, per_round=12, seg=1.0):
    """Synthetic mission: per round `per_round` observations evenly along `seg` distance."""
    rng = np.random.default_rng(0)
    truth = _truth64()
    n = n_rounds * per_round
    xy = rng.uniform(0.05, 0.95, size=(n, 2))
    ij = np.clip(np.rint(xy * 63).astype(int), 0, 63)
    val = truth[ij[:, 1], ij[:, 0]] + rng.normal(0, 0.01, n)       # truth[row=y, col=x]
    cum = np.concatenate([r * seg + seg * (np.arange(1, per_round + 1) / per_round)
                          for r in range(n_rounds)])
    rec = dict(obs_xy=xy, obs_val=val, obs_cum_dist=cum,
               obs_round=np.repeat(np.arange(n_rounds), per_round).astype(np.int32),
               cum_dist=seg * np.arange(1, n_rounds + 1, dtype=float),
               realized_len=np.full(n_rounds, seg), t_plan=np.full(n_rounds, 0.5))
    mus = [np.zeros((64, 64))]
    for r in range(n_rounds):
        mu, _ = rbm.replay_belief(rec, float(rec['cum_dist'][r]), 'rbf', NOISE, LS)
        mus.append(np.asarray(mu))
    rec['mu'] = np.stack(mus)
    return rec, truth


def _rbf(a, b):
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return np.exp(-0.5 * d2 / LS ** 2)


def test_horizon_rows_prior_at_zero_and_nan_beyond_realized():
    rec, truth = _mission()
    rows = ae.horizon_rows(rec, 'rbf', truth, np.arange(0.0, 4.01, 0.5), NOISE, LS)
    h0 = belief_metrics.belief_row(np.zeros((64, 64)), np.ones((64, 64)), truth)['hellinger']
    assert rows[0]['hellinger'] == pytest.approx(h0) and rows[0]['n_obs'] == 0
    assert np.isnan(rows[0]['belief_change'])
    beyond = [r for r in rows if r['D'] > 3.0]
    assert beyond and all(np.isnan(r['hellinger']) for r in beyond)
    within = [r for r in rows if 0 < r['D'] <= 3.0]
    assert all(np.isfinite(r['hellinger']) for r in within)
    assert within[-1]['hellinger'] < h0       # few random points may be worse than the prior
    # the observation count at D follows cum_dist <= D exactly
    assert [r['n_obs'] for r in rows if r['D'] in (1.0, 2.0, 3.0)] == [12, 24, 36]


def test_round_info_gain_matches_closed_form_and_chain_rule():
    rec, truth = _mission()
    rows = ae.round_info_rows(rec, 'rbf', truth, NOISE, LS)
    assert [r['n_new'] for r in rows] == [12, 12, 12]
    xy, rnd = rec['obs_xy'], rec['obs_round']
    # round 1: 1/2 logdet(I + s^-2 K_new|old)
    xo, xn = xy[rnd < 1], xy[rnd == 1]
    Koo = _rbf(xo, xo) + NOISE ** 2 * np.eye(len(xo))
    Kcond = _rbf(xn, xn) - _rbf(xn, xo) @ np.linalg.solve(Koo, _rbf(xo, xn))
    ig1 = 0.5 * np.linalg.slogdet(np.eye(len(xn)) + Kcond / NOISE ** 2)[1]
    assert rows[1]['info_gain'] == pytest.approx(ig1, rel=1e-6)
    # chain rule: the per-round gains sum to the total gain of all observations
    total = 0.5 * np.linalg.slogdet(np.eye(len(xy)) + _rbf(xy, xy) / NOISE ** 2)[1]
    assert sum(r['info_gain'] for r in rows) == pytest.approx(total, rel=1e-6)
    assert rows[0]['info_gain_per_m'] == pytest.approx(rows[0]['info_gain'] / 1.0)
    assert rows[0]['info_gain_per_s'] == pytest.approx(rows[0]['info_gain'] / 0.5)
    # Hellinger drops telescope to H(prior) - H(last round-end belief)
    h0 = belief_metrics.belief_row(np.zeros((64, 64)), np.ones((64, 64)), truth)['hellinger']
    assert sum(r['hellinger_drop'] for r in rows) == pytest.approx(h0 - rows[-1]['hellinger_end'])


def _hrows(H):
    return [dict(D=float(d), hellinger=h, belief_rmse=0.0) for d, h in enumerate(H)]


def _summary_json(admin=False):
    return dict(admin_censored=admin, n_rounds=3, final_cum_dist=4.0, n_obs=10,
                budget_conforming_frac=1.0, wall_s=1.0, stop_reason='d_max')


def test_mission_summary_sustained_and_censored():
    href = dict(H0=1.0, H_ref=0.0)
    # r = 1 - H: 0, 0.95, 0.80, 0.92, 0.93 -> sustained 0.90 from D=3, first hit D=1
    m = ae.mission_summary(_hrows([1.0, 0.05, 0.20, 0.08, 0.07]), href, 4.0, _summary_json())
    assert m['rec90'] and m['time90'] == 3.0 and m['first90'] == 1.0
    assert m['rec75'] and m['time75'] == 1.0
    assert not m['rec95'] and m['time95'] == 4.0          # censored at d_max
    assert m['r_dmax'] == pytest.approx(0.93) and not m['r_gt1']
    # follow-up ends early: primary rule counts it as not recovered, sensitivity accepts it
    m2 = ae.mission_summary(_hrows([1.0, 0.05, 0.05, float('nan'), float('nan')]), href, 4.0,
                            _summary_json(admin=True))
    assert not m2['rec90'] and m2['rec90_sens'] and m2['last_observed'] == 2.0


def test_summarize_counts_unrecovered_runs():
    ms = []
    for i, (rec, t) in enumerate([(True, 10.0), (False, 60.0), (False, 60.0), (True, 30.0)]):
        m = {f'rec{k}': rec for k in ('75', '90', '95')}
        m.update({f'time{k}': t for k in ('75', '90', '95')})
        m.update(kernel='rbf', method='x', shape=f's{i % 2}', admin_censored=False, contended=False,
                 r_dmax=0.8, r_gt1=False, budget_conforming_frac=1.0, n_rounds=12,
                 **{f'H_{D}': 0.2 for D in ae.TABLE_HORIZONS})
        ms.append(m)
    row = ae.summarize(ms, 60.0)[0]
    assert row['n'] == 4 and row['p_rec90'] == 0.5
    assert row['rmdt90'] == pytest.approx((10 + 60 + 60 + 30) / 4)
    assert row['p_rec90_lo'] < 0.5 < row['p_rec90_hi']


def test_contention_windows(tmp_path):
    (tmp_path / 'cpu_contention_windows.json').write_text(json.dumps(dict(windows=[
        dict(window_start='2026-12-20T01:00:00', window_end='2026-12-20T01:10:00')])))
    (tmp_path / 'contended_missions.json').write_text(json.dumps(dict(
        window_start='2026-12-20T03:00:00', window_end='2026-12-20T03:05:00', missions=[])))
    wins = ae.load_windows(tmp_path)
    assert len(wins) == 2
    jp = tmp_path / 'm.json'
    jp.write_text('{}')
    for end, wall, expect in [('2026-12-20T01:12:00', 60, False), ('2026-12-20T01:12:00', 300, True),
                              ('2026-12-20T01:05:00', 1, True), ('2026-12-20T02:00:00', 10, False)]:
        ts = dt.datetime.fromisoformat(end).timestamp()
        os.utime(jp, (ts, ts))
        assert ae.is_contended(jp, wall, wins) is expect


def test_main_end_to_end_with_cache(tmp_path, monkeypatch):
    rec, truth = _mission()
    run = tmp_path / 'run'
    mdir = run / 'missions' / 'rbf' / 'S'
    mdir.mkdir(parents=True)
    np.savez_compressed(mdir / 's0__m.npz', **rec)
    (mdir / 's0__m.json').write_text(json.dumps(dict(kernel='rbf', shape='S', seed=0, method='m',
                                                     **_summary_json(), rounds=[])))
    (run / 'manifest.json').write_text(json.dumps(dict(fingerprint='f', identity=dict(config=dict(
        d_max=3.0, shape_set='VAL', sensor=dict(truth_res=64),
        belief=dict(gp_noise=NOISE, lengthscale=LS))))))
    href = tmp_path / 'href'
    href.mkdir()
    h0 = belief_metrics.belief_row(np.zeros((64, 64)), np.ones((64, 64)), truth)['hellinger']
    (href / 'h_ref.json').write_text(json.dumps(dict(rbf=dict(S=dict(H0=h0, H_ref=0.05)))))
    monkeypatch.setattr(rbm, 'load_shape_set', lambda *a, **k: [('S', truth)])
    monkeypatch.setattr(rbm, 'truth_on_grid', lambda t: t)
    argv = ['--run', str(run), '--href', str(href), '--step', '0.5']
    assert ae.main(argv) == 0
    out = run / 'analysis'
    for name in ('horizons.csv', 'missions.csv', 'rounds_info.csv', 'summary.csv', 'analysis_config.json'):
        assert (out / name).is_file()
    lines = (out / 'horizons.csv').read_text().strip().splitlines()
    assert len(lines) == 1 + 7                       # D = 0, 0.5, ..., 3.0
    cached = next((out / 'cache').rglob('*.json'))
    mtime = cached.stat().st_mtime_ns
    assert ae.main(argv) == 0                        # second run reuses the cache
    assert cached.stat().st_mtime_ns == mtime
