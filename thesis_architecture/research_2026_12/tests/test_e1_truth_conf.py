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
    rows = c.evaluate(contrasts, contrasts, val, base.DEFAULT_DUPLICATES)   # reproduces the stored medians and p
    assert len(rows) == 24 and all(r['n_units'] == 24 and r['testable'] for r in rows)
    assert not any(r['status'] == 'contradicted' for r in rows)
