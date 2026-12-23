"""AK horizon replay vs. causal refit: the refit must equal a mission whose round ended at D."""
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from research_2026_12 import ak_refit_control as arc
from research_2026_12 import run_blind_missions as rbm

NOISE, LS, ITERS = 0.05, 0.08, 4


def _mission(ends, n=36, ds=0.1, seed=0):
    """Synthetic mission record: rounds end at the distances `ends`, fitted like the live belief."""
    from common.ak_belief import AKBelief
    rng = np.random.default_rng(seed)
    cum = ds * np.arange(1, n + 1)
    xy = 0.5 + 0.4 * np.stack([np.cos(2.1 * cum), np.sin(3.3 * cum)], 1)
    val = np.exp(-20 * ((xy - 0.6) ** 2).sum(1)) + 0.05 * rng.standard_normal(n)
    ends = np.asarray(ends, float)
    rnd = np.searchsorted(ends, cum - 1e-9, side='left')
    b = AKBelief(fit_iters=ITERS, seed=3, grid_res=rbm.GRID, lengthscale=LS, variance=1.0, noise=NOISE,
                 device='cpu', dtype=torch.float64)
    store = lambda tag: {f'ak_{tag}__{k}': v.numpy().copy() for k, v in b.ak.state_dict().items()}  # noqa: E731
    rec = dict(store('rinit'), obs_xy=xy, obs_val=val, obs_cum_dist=cum, obs_round=rnd, cum_dist=ends)
    mus, sds = [np.zeros((rbm.GRID,) * 2)], [np.ones((rbm.GRID,) * 2)]
    for r in range(len(ends)):
        m = rnd == r
        b.observe(torch.as_tensor(xy[m]), torch.as_tensor(val[m]))
        mu, sd = b.posterior_grid()
        mus.append(mu.numpy().copy()); sds.append(sd.numpy().copy())
        rec.update(store(f'r{r}'))
    return dict(rec, mu=np.stack(mus), sd=np.stack(sds))


def test_refit_equals_mission_that_ended_there():
    """Both missions share their observations; one ends round 1 at D = 2, the other at 2.4."""
    long, short = _mission([1.2, 2.4, 3.6]), _mission([1.2, 2.0, 3.6])
    refit, ends = arc.refit_beliefs(long, [2.0], NOISE, LS, ITERS)
    np.testing.assert_allclose(refit[2.0][0], short['mu'][2], atol=1e-10)
    causal = rbm.replay_belief(long, 2.0, 'ak', NOISE, LS)[0]
    assert np.abs(causal - short['mu'][2]).max() > 1e-6          # the control can see a difference
    for r in range(3):                                           # branches leave the chain untouched
        np.testing.assert_allclose(ends[r][0], long['mu'][r + 1], atol=1e-10)


def test_refit_before_first_round_end():
    long, short = _mission([1.2, 2.4]), _mission([0.7, 2.4])
    refit, _ = arc.refit_beliefs(long, [0.7], NOISE, LS, ITERS)
    np.testing.assert_allclose(refit[0.7][0], short['mu'][1], atol=1e-10)


def test_no_future_observations():
    a = _mission([1.2, 2.4, 3.6])
    b = dict(a, obs_val=a['obs_val'].copy())
    b['obs_val'][a['obs_cum_dist'] > 2.0 + 1e-9] += 5.0
    ra, rb = (arc.refit_beliefs(x, [1.0, 2.0], NOISE, LS, ITERS)[0] for x in (a, b))
    for D in (1.0, 2.0):
        np.testing.assert_array_equal(ra[D][0], rb[D][0])


def test_round_end_is_exact_and_rows():
    rec = _mission([1.0, 2.4, 3.6])
    truth = np.ones((64, 64)); truth[30:45, 30:45] = 20.0
    rows, ends = arc.analyze(rec, truth / truth.sum(), dict(H0=0.6, H_ref=0.2), [1.0, 1.5, 3.0, 9.0],
                             NOISE, LS, ITERS)
    assert [x['D'] for x in rows] == [1.0, 1.5, 3.0]             # beyond the mission: censored
    assert rows[0]['rel'] == pytest.approx(0.0, abs=1e-10) and rows[0]['state_round'] == 0
    assert rows[1]['since_fit'] == pytest.approx(0.5)
    assert rows[1]['rel'] == pytest.approx(abs(rows[1]['H_refit'] - rows[1]['H_causal']) / 0.4)
    assert max(x['rel'] for x in ends) < 1e-6


def test_summarize_requires_complete_panel(tmp_path):
    cells = tmp_path / 'x' / 'cells'
    cells.mkdir(parents=True)
    row = lambda D, rel: dict(D=float(D), state_round=0, since_fit=0.5, H_causal=0.3, H_refit=0.3 + rel,  # noqa: E731
                              dH=rel, rel=rel, r_causal=0.95, r_refit=0.80)
    end = dict(round=0, cum_dist=1.0, H_stored=0.3, H_chain=0.3, rel=0.0, max_dmu=0.0)
    (cells / 'a.json').write_text(json.dumps(dict(
        key=dict(shape='s', seed=0, method='m'), round_ends=[end],
        horizons=[row(D, 0.06) for D in range(1, 61)])))
    base = ['summarize', '--out_root', str(tmp_path), '--out', 'x', '--shapes', 's', '--methods', 'm']
    assert arc.main(base + ['--seeds', '0,1']) == 2
    assert not (tmp_path / 'x' / 'verdict.json').exists()
    assert arc.main(base + ['--seeds', '0']) == 0
    v = json.loads((tmp_path / 'x' / 'verdict.json').read_text())
    assert v['passed'] is False and v['n_rec90_causal'] == 1 and v['n_rec90_refit'] == 0
    assert v['rmdt90_refit'] == 60.0


def test_published_control_panel():
    """Audit the frozen P6 tables independently of the untracked mission files and cell JSONs."""
    root = Path(__file__).resolve().parents[3] / 'Kontext/2026-12-19_autonome_forschung/runs'
    panel = root / 'ak_refit_control'
    ref = json.loads((root / 'e1_0_href_val/h_ref.json').read_text(encoding='utf-8'))['ak']
    verdict = json.loads((panel / 'verdict.json').read_text(encoding='utf-8'))
    methods = ('dit630+A25', 'dit630@0', 'lin+A100', 'lawn', 'igreedy')
    pairs = list(itertools.product(('digit_5', 'rand_ana_poly_complex_30', 'rand_gmm_complex_30'), range(3)))
    cells = {(s, i, m): [] for s, i in pairs for m in methods}
    with (panel / 'horizons.csv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            cells[r['shape'], int(r['seed']), r['method']].append(r)
    times, errors = {}, []
    for key, rows in cells.items():
        assert [float(x['D']) for x in rows] == list(range(1, 61))
        h0, hr = (ref[key[0]][name] for name in ('H0', 'H_ref'))
        assert h0 > hr
        h = np.array([[float(x['H_causal']), float(x['H_refit'])] for x in rows])
        assert np.isfinite(h).all()
        errors.append(np.abs(h[:, 0] - h[:, 1]) / (h0 - hr))
        below = (h0 - h) / (h0 - hr) < 0.90
        times[key] = 1 + np.max(np.where(below, np.arange(1, 61)[:, None], 0), axis=0)
    assert verdict['n_missions'] == len(cells) and verdict['n'] == np.size(errors)
    assert verdict['median_rel'] == pytest.approx(np.median(errors))
    assert verdict['passed'] == (np.median(errors) <= 0.05)
    print('Distance, median relative error, p90')
    for d, e in enumerate(np.transpose(errors), 1):
        print(d, np.median(e), np.quantile(e, .9))
    with (panel / 'recovery.csv').open(encoding='utf-8') as f:
        remaining = set(cells)
        for r in csv.DictReader(f):
            key = r['shape'], int(r['seed']), r['method']
            remaining.remove(key)
            for name, t in zip(('causal', 'refit'), times[key]):
                assert r[f'rec90_{name}'] == str(t <= 60)
                assert float(r[f'time90_{name}']) == min(t, 60)
        assert not remaining
    print('Pair, mean restricted time difference under causal replay and refit')
    for a, b in itertools.combinations(methods, 2):
        delta = [np.minimum(times[s, i, a], 60) - np.minimum(times[s, i, b], 60) for s, i in pairs]
        print(a, b, np.mean(delta, axis=0))
