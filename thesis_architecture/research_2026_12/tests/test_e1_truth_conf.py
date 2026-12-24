"""Tests for analyze_e1_truth_conf.py: synthetic missions, plus a rehearsal on the stored VAL tables."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from research_2026_12 import analyze_e1_stats as base  # noqa: E402
from research_2026_12 import analyze_e1_truth as t  # noqa: E402
from research_2026_12 import analyze_e1_truth_conf as c  # noqa: E402

LEVEL = {'dit630@0': 20., 'old500@0': 22., 'lin+A100': 30., 'lawn': 40., 'igreedy': 15.}


def _missions(seed):
    rng = np.random.default_rng(seed)
    out = []
    for k in base.KERNELS:
        for m, level in LEVEL.items():
            for i in range(25):
                for s in range(3):
                    v = level * rng.uniform(0.95, 1.05)
                    r = dict(kernel=k, shape=f's{i}', seed=s, method=m, rec90=True, time90=v, rec75=True, time75=v)
                    for d in t.HORIZONS:
                        r.update({f'H_{d}': v / 100, f'Earc_{d}': v, f'Epar_{d}': v})
                    out.append(r)
    return out


def test_statuses_follow_the_fixed_rule():
    conf = _missions(0)
    table = t.all_contrasts(conf, 60.0, {}, 100)
    val = [dict(r) for r in table]
    pick = lambda a, b: next(r for r in val if (r['kernel'], r['method_a'], r['method_b'], r['endpoint'],  # noqa: E731
                                                r['family']) == ('rbf', a, b, 'RMDT90', 'raw_vs_baseline'))
    pick('dit630@0', 'lawn')['p_holm'] = 0.4            # same direction, but not significant on VAL
    pick('old500@0', 'lawn')['median_diff'] = 3.0       # opposite direction on VAL
    pick('old500@0', 'igreedy')['median_diff'] = 0.0    # no direction on VAL
    rows = c.evaluate(val, table, conf, {})
    assert len(rows) == 24 and {r['family_size'] for r in rows} == {12}
    got = {r['position']: r['status'] for r in rows if r['family'] == 'E1e_RMDT90'}
    assert got.pop('rbf | dit630@0 | lawn') == 'conf_only'
    assert all(r['confirmed'] == (r['status'] == 'confirmed') for r in rows)
    assert all(r['conf_reject'] for r in rows if r['status'] == 'conf_only')
    assert got.pop('rbf | old500@0 | lawn') == 'contradicted'
    assert got.pop('rbf | old500@0 | igreedy') == 'not_confirmed'
    assert set(got.values()) == {'confirmed'}


def test_incomplete_family_is_rejected():
    conf = _missions(1)
    table = t.all_contrasts(conf, 60.0, {}, 100)
    with pytest.raises(ValueError, match='needs all 12'):
        c.evaluate([r for r in table if r['method_b'] != 'lawn'], table, conf, {})


def test_rehearsal_on_stored_val_tables():
    run = base.RUNS_ROOT / 'e1_1_main_val'
    tables = run / 'analysis' / 'stats_truth'
    if not (tables / 'e_truth.csv').exists():
        pytest.skip('E1.1 tables not available')
    val = c.load(run, tables)
    contrasts = base.read_csv(tables / 'contrasts.csv')
    c.verify_panel(val, contrasts, True)
    next(r for r in contrasts if r['endpoint'] == 'RMDT90')['p_holm'] = 4
    with pytest.raises(ValueError, match='stale Holm'):
        c.verify_panel(val, contrasts, True)
    contrasts = base.read_csv(tables / 'contrasts.csv')
    rows = c.evaluate(contrasts, contrasts, val, base.DEFAULT_DUPLICATES)   # reproduces the stored medians and p
    assert len(rows) == 24 and all(r['n_units'] == 24 and r['testable'] for r in rows)
    assert not any(r['status'] == 'contradicted' for r in rows)


def test_short_path_removes_one_energy_pair_only():
    ms = _missions(13)
    ms[0].update(rec90=False, time90=30., Earc_60=np.nan)
    table = t.all_contrasts(ms, 60., {}, 50)
    c.verify_panel(ms, table, False)
    pair = ('rbf', 'dit630@0', 'lawn')
    assert c.select(table, 'log_E_60')[pair]['n_pairs'] == 74
    assert c.select(table, 'RMDT90')[pair]['n_pairs'] == 75
    c.select(table, 'log_E_60')[pair]['median_diff'] = np.nan
    with pytest.raises(ValueError, match='stale or incomplete'):
        c.verify_panel(ms, table, False)


def test_full_confirmation_with_synthetic_conf25(tmp_path, monkeypatch):
    val = base.RUNS_ROOT / 'e1_1_main_val'
    if not (val / 'analysis/stats_truth/e_truth.csv').exists():
        pytest.skip('E1.1 tables not available')
    conf = tmp_path / 'conf'
    analysis = conf / 'analysis'
    tables = analysis / 'stats_truth'
    tables.mkdir(parents=True)
    ms = _missions(27)
    for i, method in enumerate(sorted(c.e1conf.METHODS - set(LEVEL))):
        ms.extend(dict(r, method=method, H_60=r['H_60'] + i)
                  for r in list(ms) if r['method'] == 'lawn')
    for m in ms:
        m.update(shape='conf_' + m['shape'], final_cum_dist=61.)
    ms[0].update(rec90=False, Earc_60=np.nan, H_60=np.nan, final_cum_dist=56.)
    names = {m['shape'] for m in ms}
    columns = ('kernel', 'method', 'shape', 'seed', 'Earc_60')
    base.write_csv(tables / 'e_truth.csv', [{k: m[k] for k in columns} for m in ms])
    base.write_csv(analysis / 'missions.csv', [{k: v for k, v in m.items() if not k.startswith('E')}
                                              for m in ms])
    base.write_csv(tables / 'contrasts.csv', t.all_contrasts(ms, 60., {}, 50))
    read_panel = c.e1conf.read_panel
    monkeypatch.setattr(c.e1conf, 'read_panel', lambda path, panel: read_panel(path, panel)
                        if panel == 'VAL' else ({'truth_sha256': names}, []))
    out = tmp_path / 'out'
    c.main(['--conf_run', str(conf), '--out', str(out), '--n_boot', '50'])
    results = base.read_csv(out / 'raw_vs_baselines_directional.csv')
    assert len(results) == 24 and {r['n_pairs'] for r in results} == {74, 75}
    ranks = base.read_csv(out / 'rank_agreement_shared.csv')
    assert len(ranks) == 4 and all(r['n_methods'] == 8 for r in ranks)


def test_missing_shape_stops_by_default_and_uses_p1_when_opted_in():
    conf = _missions(31)
    for m in conf:
        if m['kernel'] == 'ak' and m['method'] == 'old500@0' and m['shape'] == 's0':
            m.update(rec90=False, time90=57.0, Earc_60=np.nan)
    table = t.all_contrasts(conf, 60.0, {}, 50)
    with pytest.raises(ValueError, match='stale or incomplete'):
        c.verify_panel(conf, table, False)
    c.verify_panel(conf, table, False, incomplete_unit_policy='p1')
    val = t.all_contrasts(_missions(32), 60.0, {}, 50)
    rows = c.evaluate(val, table, conf, {}, incomplete_unit_policy='p1', expected_units=25)
    rmdt = [r for r in rows if r['family'] == 'E1e_RMDT90']
    loge = [r for r in rows if r['family'] == 'E1e_logE60']
    assert all(r['timing'] == 'preregistered' and not r['incomplete_units'] and r['n_units'] == 25 for r in rmdt)
    assert all(r['timing'] == 'post hoc (p1)' for r in loge)
    inc = [r for r in loge if r['incomplete_units']]
    assert len(inc) == 3
    for r in inc:
        assert r['n_units'] == 24 and not r['testable']
        assert r['p_one_sided'] == 1.0 and r['p_holm'] == 1.0
        assert r['status'] == 'not_confirmed' and not r['confirmed'] and not r['conf_reject']
        assert r['p_worst_rank'] >= r['p_one_sided_observed'] and r['p_holm_worst_rank'] < 0.05
