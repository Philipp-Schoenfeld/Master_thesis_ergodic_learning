"""Tests for analyze_e1_info_conf.py on synthetic missions and on the reviewed VAL table."""
import json

import numpy as np
import pytest

from research_2026_12 import analyze_e1_conf, analyze_e1_info as ai, analyze_e1_info_conf as c
from research_2026_12.analyze_e1_stats import RUNS_ROOT, read_csv
from research_2026_12.tests.test_e1_info import _mission

ROUND = {'igreedy': 4, 'dit630@0': 6, 'old500@0': 6, 'dit630+A25': 9, 'old500+A25': 9, 'unet630+A25': 9,
         'lin+A100': 9, 'lawn': 10}


def _conf(rounds=ROUND, seed=0):
    """Final error, variance and total gain follow the recovery round; the belief change is unrelated noise."""
    rng, out = np.random.default_rng(seed), []
    for k in ('rbf', 'ak'):
        for m, r in rounds.items():
            for i in range(25):
                for s in range(3):
                    x = _mission(k, m, f'conf_{i}', s, int(r + rng.integers(0, 2)), ig=200 - 5 * r + rng.uniform())
                    x['rounds'][-1].update(hellinger=(r + rng.uniform()) / 100, var_rel=(r + rng.uniform()) / 50,
                                           belief_change=rng.uniform())
                    out.append(x)
    return out


def test_families_match_the_methods_of_e16():
    assert {f: len(p) for f, p in c.POSITIONS.items()} == {'R1': 10, 'R2': 12}
    assert set(ROUND) == analyze_e1_conf.METHODS


def test_statuses_follow_the_fixed_rule():
    conf = _conf()
    table = ai.contrast_rows(conf, {}, 100)
    val = [dict(r) for r in table]
    # VAL also holds unet630@0, which E1.6 does not contain: it must be ignored, not break the family.
    val.append(dict(val[-1], method_a='unet630@0'))
    pick = lambda a, b: next(r for r in val if (r['kernel'], r['method_a'], r['method_b']) == ('rbf', a, b))  # noqa: E731
    pick('dit630@0', 'lawn')['p_holm'] = 0.4
    pick('old500@0', 'lawn')['median_diff'] = 3.0
    pick('old500@0', 'igreedy')['median_diff'] = 0.0
    rows = c.confirm(val, table, conf)
    assert [r['family_size'] for r in rows] == [10] * 10 + [12] * 12
    got = {r['position']: r for r in rows if r['family'] == 'E1f_R2'}
    assert got['rbf | dit630@0 | lawn']['status'] == 'conf_only'
    assert got['rbf | old500@0 | lawn']['status'] == 'contradicted'
    zero = got['rbf | old500@0 | igreedy']
    assert zero['status'] == 'not_confirmed' and not zero['testable'] and zero['p_one_sided'] == 1.0
    assert got['ak | dit630@0 | lin+A100']['status'] == 'confirmed'
    with pytest.raises(ValueError, match='needs all'):
        c.confirm([r for r in val if r['method_b'] != 'lawn'], table, conf)
    with pytest.raises(ValueError, match='do not match'):
        c.confirm(val, table, _conf(seed=1))


def test_statements_hold_and_fail_as_constructed():
    said, rho = c.statements(_conf(), {}, 100)
    assert len(said) == 13 and all(s['holds'] for s in said if 'RMRT90' in s['statement'] or 'goes with' in s['statement'])
    assert {r['n_methods'] for r in rho} == {8}
    said, _ = c.statements(_conf(dict(ROUND, igreedy=11)), {}, 100)
    bad = {s['statement'] for s in said if not s['holds']}
    assert {'igreedy has the lowest RMRT90', 'raw networks and igreedy have the three lowest RMRT90'} <= bad


def test_reviewed_val_table_is_accepted_and_stale_tables_are_refused(tmp_path):
    tables, analysis = RUNS_ROOT.parent / 'e1_1f_reviewed', RUNS_ROOT / 'e1_1_main_val' / 'analysis'
    if not (analysis / 'missions.csv').exists():
        pytest.skip('stored VAL run not available')
    rows = c.read_tables(tables, analysis, {'greek_upper_0': 'A'})
    assert len(rows) == 28 and rows == read_csv(tables / 'contrasts_rmrt90.csv')
    with pytest.raises(ValueError, match='stale'):
        c.read_tables(tables, analysis, {})
    cfg = json.loads((tables / 'stats_info_config.json').read_text(encoding='utf-8'))
    cfg['inputs']['missions.csv'] = 'other'
    (tmp_path / 'stats_info_config.json').write_text(json.dumps(cfg), encoding='utf-8')
    with pytest.raises(ValueError, match='stale'):
        c.read_tables(tmp_path, analysis, {'greek_upper_0': 'A'})
