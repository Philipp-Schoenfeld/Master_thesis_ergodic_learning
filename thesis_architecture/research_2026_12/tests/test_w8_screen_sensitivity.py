import json

import pytest

from research_2026_12 import w8_rescue
from research_2026_12 import w8_screen_sensitivity as sens
from research_2026_12.w8 import train_w8
from research_2026_12.tests.test_w8_screen_summary import _rows


def test_snapshot_comparison_keeps_density_merge_and_step_order():
    runs = {c: dict(full=_rows(c, 1, 'full')) for c in ('BB0', 'BB2')}
    for row in runs['BB2']['full']:
        if row['shape'] == 'A':
            row[sens.screen.Q_COL] *= 4
        elif row['shape'] == 'greek_upper_0':
            row[sens.screen.Q_COL] *= 0.125
        elif int(row['snapshot']) == 13320:
            row[sens.screen.Q_COL] *= 2
    result = sens.paired_snapshots(runs, 50)
    assert [r['snapshot'] for r in result] == [9990, 11655, 13320] * 2
    assert [r['wins'] for r in result] == [1, 1, 1, 0, 0, 0]
    assert all(r['n'] == 24 for r in result)
    assert [r['ratio'] for r in result] == pytest.approx([1, 1, 2, 1, 1, 1])
    for row in runs['BB2']['full']:
        if row['shape'] == 'shape1':
            row['shape'] = 'another'
    with pytest.raises(ValueError, match='Unpaired'):
        sens.paired_snapshots(runs, 10)


def test_metric_choice_and_tie_rule():
    ms = dict(BB0=100, BB2=50, BB3=60, BB4=10)
    units = {c: {f's{i}': v * (1 + i) for i in range(5)}
             for c, v in dict(BB0=1.0, BB2=1.04, BB3=1.2, BB4=2.0).items()}
    res = sens.pick(units, ms)
    assert res['R'] == 'BB2'                                  # within 5 % of BB0 and faster
    assert res['full_budget'] == ['BB0', 'BB2', 'BB3', 'BB4']
    # every resample keeps the constant ratios, so the choice never changes
    assert sens.r_bootstrap(units, ms, n_boot=200) == dict(BB0=0.0, BB2=1.0, BB3=0.0, BB4=0.0)
    units['BB3'].pop('s0')
    with pytest.raises(ValueError):
        sens.r_bootstrap(units, ms, n_boot=10)


def test_rescue_check_uses_the_registered_step_and_limit():
    rows = [dict(candidate=c, snapshot=s, q_e_arc_it25=v) for c, s, v in
            (('BB2', 3996, 0.4), ('BB7', 3996, 0.61), ('BB4', 3996, 0.6), ('BB4', 1998, 9.0))]
    res = sens.rescue_check(rows, 'BB2')
    assert res['BB7']['triggered'] and not res['BB4']['triggered'] and set(res) == {'BB4', 'BB7'}


def test_families_and_ratio():
    base = {'A': 1.0, 'digit_5': 2.0, 'rand_gmm_complex_30': 4.0}
    rows = sens.family_rows({'BB0': base, 'BB2': {k: v / 2 for k, v in base.items()}})
    assert all(r['ratio_bb0'] == pytest.approx(0.5) for r in rows if r['candidate'] == 'BB2')
    assert sum(r['n'] for r in rows if r['candidate'] == 'BB2') == 3


def test_rescue_changes_only_the_learning_rate(tmp_path):
    argv = ['--candidate', 'BB7', '--seed', '42']
    args = train_w8.parse_args(argv)
    normal, rescue = train_w8.make_recipe(args).to_json(), w8_rescue.make_recipe(args).to_json()
    assert rescue['lr'] == 3e-5 and {k for k in normal if normal[k] != rescue[k]} == {'lr'}
    seen = {}

    def fake_main(a):
        parsed = train_w8.parse_args(a)
        seen.update(lr=train_w8.make_recipe(parsed).lr, root=parsed.out_root.name, name=parsed.run_name)
        return 0

    original, train_w8.main = train_w8.main, fake_main
    try:
        assert w8_rescue.main(argv) == 0
    finally:
        train_w8.main = original
    assert seen == dict(lr=3e-5, root='w8_rescue', name='BB7-s42-lr3e-5')
    assert train_w8.make_recipe(args).lr == normal['lr']      # patch removed afterwards
    json.dumps(rescue)
