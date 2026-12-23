"""Tests for the axis-screening helper (synthetic runs, no training)."""
import csv
import json

import pytest

from research_2026_12 import w8_axis as ax
from research_2026_12 import w8_screen_summary as s
from research_2026_12.tests.test_w8_screen_summary import _rows
from research_2026_12.w8 import eval_w8, train_w8


def _write(d, cand, scale, ms, reference=None, early=1.0):
    for protocol in ('full', 'reduced'):
        p = d / 'eval' / f'VAL_{protocol}_raw'
        p.mkdir(parents=True)
        rows = _rows(cand, scale, protocol)
        for r in rows:
            r['reference'] = reference or ''
            if protocol == 'reduced' and int(r['snapshot']) == ax.RESCUE_SNAPSHOT:
                r[ax.RESCUE_COL] *= early
        with open(p / 'rows.csv', 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (d / 'summaries.jsonl').write_text(json.dumps(dict(reason='done', infer_ms_median=ms)) + '\n')


@pytest.fixture
def screen(tmp_path):
    runs = tmp_path / 'w8'
    for i in range(9):
        # BB2 best; BB3 within 5 % and faster -> R = BB3. BB7 lags early and triggers the rescue rule.
        _write(runs / f'BB{i}-s42', f'BB{i}', {2: 0.80, 3: 0.82}.get(i, 1.0 + i / 100), 50 if i == 3 else 100,
               early=3.0 if i == 7 else 1.0)
    return tmp_path


def _choose(root):
    return ax.choose_reference(s.load_runs(root / 'w8', 42), ax.load_rescues(root / 'rescue'), n_boot=50)


def test_freeze_needs_rescue_and_is_final(screen):
    with pytest.raises(ax.AxisError, match='rescue.*BB7'):
        _choose(screen)
    _write(screen / 'rescue' / 'BB7-s42-lr3e-5', 'BB7', 0.9, 100)
    choice = _choose(screen)
    assert choice['reference'] == 'BB3' and choice['rescue_replaced'] == ['BB7']
    path = screen / 'ref.json'
    ax.freeze(choice, path, 'test')
    ax.freeze(choice, path, 'again')   # idempotent
    assert ax.load_reference(path) == 'BB3'
    with pytest.raises(ax.AxisError, match='already froze'):
        ax.freeze(dict(choice, reference='BB2'), path, 'test')


def test_freeze_refuses_incomplete_and_rescued_reference(screen):
    _write(screen / 'rescue' / 'BB7-s42-lr3e-5', 'BB7', 0.1, 100)
    with pytest.raises(ax.AxisError, match='comes from a rescue'):
        _choose(screen)
    runs = s.load_runs(screen / 'w8', 42)
    del runs['BB1']
    with pytest.raises(ax.AxisError, match='incomplete.*BB1'):
        ax.choose_reference(runs, {}, n_boot=50)


def test_plan_commands_match_the_real_parsers(tmp_path):
    jobs = ax.jobs('BB2', out_root=tmp_path)
    assert {j['candidate'] for j in jobs} == set(train_w8.cands.VARIANTS) - {'TR1'}
    assert {j['candidate'] for j in ax.jobs('BB2', True)} == set(train_w8.cands.VARIANTS)
    for j in jobs:
        args = train_w8.parse_args(j['train_args'][2:] + ['--max_updates', '13320'])
        recipe = train_w8.make_recipe(args)
        assert args.reference == 'BB2' and recipe.seed == (43 if j['candidate'] == 'TR3a' else 42)
        assert j['run_name'] == f"{args.candidate}-s{args.seed}"
    few = [e for j in jobs for e in j['eval_args'] if '--steps' in e]
    assert len(few) == 6 and sum(str(tmp_path / 'BB2-s42') in e for e in few) == 3


def test_compare_and_sys1(tmp_path):
    root = tmp_path / 'w8'
    _write(root / 'BB2-s42', 'BB2', 1.0, 100)
    for cand, scale in (('CE1', 0.8), ('CE5', 0.7), ('GF1', 1.2), ('TR2', 0.9)):
        _write(root / f'{cand}-s42', cand, scale, 100, reference='BB2')
    _write(root / 'TR3a-s43', 'TR3a', 0.5, 100, reference='BB2')
    res = ax.compare(s.load_runs(root, 42), s.load_runs(root, 43)['TR3a'], 'BB2', n_boot=50)
    by = {r['candidate']: r for r in res['rows']}
    assert by['CE5']['q_ratio'] == pytest.approx(0.7) and by['CE5']['n_units'] == 24
    # one winner per axis; the seed replication never becomes a component
    assert res['summary']['sys1_components'] == ['CE5', 'TR2'] and res['summary']['sys1_needed']
    assert res['summary']['status'] == 'provisional' and 'GF2' in res['summary']['missing']
    _write(root / 'CE3-s42', 'CE3', 0.8, 100, reference='BB3')
    with pytest.raises(ax.AxisError, match='trained on'):
        ax.compare(s.load_runs(root, 42), None, 'BB2', n_boot=50)


def test_eval_flags_exist():
    text = open(eval_w8.__file__, encoding='utf-8').read()
    for flag in ('--run_dir', '--shape_set', '--snapshots', '--protocol', '--steps', '--device'):
        assert f"'{flag}'" in text
