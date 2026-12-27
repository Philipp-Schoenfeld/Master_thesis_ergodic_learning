"""Tests for analyze_rq1_combined on synthetic tables."""
import json

import pytest

from research_2026_12 import analyze_rq1_combined as rc

SHAPES = ['A', 'greek_upper_0'] + [f's{i}' for i in range(23)]


def _tables(levels):
    """levels: method -> constant Hellinger error for D >= 1."""
    missions, horizons = [], []
    for kernel in ('rbf', 'ak'):
        for meth, h in levels.items():
            for s in SHAPES:
                for seed in range(3):
                    m = dict(kernel=kernel, shape=s, seed=seed, method=meth, last_observed=60.0, admin_censored=False)
                    for t in ('75', '90', '95'):
                        m.update({f'rec{t}': h < 0.3, f'time{t}': 10.0 if h < 0.3 else float('nan')})
                    missions.append(m)
                    horizons += [dict(kernel=kernel, shape=s, seed=seed, method=meth, D=float(d),
                                      hellinger=1.0 if d == 0 else h) for d in range(61)]
    return missions, horizons


def test_groups():
    assert all(rc.is_learned(m) for m in ('dit630@0', 'dit630+S60', 'old500+A100', 'selfsup@0'))
    assert not any(rc.is_learned(m) for m in ('lin+S60', 'lin@0', 'gpmi1', 'igreedy', 'lawn', 'rw'))


def test_learned_vs_other_takes_the_best_of_each_group_and_signs_the_gap():
    ms, hs = _tables({'dit630@0': .25, 'dit630+S60': .20, 'gpmi1': .15, 'lawn': .40})
    ranking = rc.base.best_per_horizon(ms, hs, rc.base.DEFAULT_DUPLICATES, 50)
    rows = rc.learned_vs_other(ranking, hs, rc.base.DEFAULT_DUPLICATES, 50)
    assert len(rows) == 2 * len(rc.base.BEST_HORIZONS)
    for r in rows:
        assert (r['learned'], r['other']) == ('dit630+S60', 'gpmi1')
        assert r['gap'] == pytest.approx(.05) and r['n_learned_better'] == 0
        assert r['n_units'] == 24 and r['n_pairs'] == 75       # duplicate density merged


def _write_run(root, run, ms, hs):
    a = root / run / 'analysis'
    a.mkdir(parents=True)
    (root / run / 'manifest.json').write_text('{}')
    (a / 'analysis_config.json').write_text(json.dumps({}))
    rc.base.write_csv(a / 'missions.csv', ms)
    rc.base.write_csv(a / 'horizons.csv', hs)


def test_load_merges_drops_gpmi4_and_refuses_clashes(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(rc, 'EXTENSIONS', (('x', lambda *a: calls.append(a)),))
    _write_run(tmp_path, rc.BASE, *_tables({'lawn': .4}))
    _write_run(tmp_path, 'x', *_tables({'gpmi1': .2, 'gpmi4': .2}))
    ms, hs = rc.load_tables(tmp_path)
    assert calls and {m['method'] for m in ms} == {'lawn', 'gpmi1'} == {h['method'] for h in hs}
    _write_run(tmp_path, 'y', *_tables({'lawn': .1}))
    monkeypatch.setattr(rc, 'EXTENSIONS', (('y', lambda *a: None),))
    with pytest.raises(ValueError, match='two runs'):
        rc.load_tables(tmp_path)


def test_incomplete_panel_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, 'EXTENSIONS', ())
    ms, hs = _tables({'lawn': .4})
    _write_run(tmp_path, rc.BASE, ms[1:], hs)
    with pytest.raises(ValueError):
        rc.load_tables(tmp_path)
