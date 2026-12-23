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
            r['run'] = d.name
            r['snapshot_sha16'] = f"{int(r['snapshot']):016x}"
            r['sample_steps'] = '1' if cand in ('GF3', 'GF4', 'GF5') else '16'
            if protocol == 'reduced' and int(r['snapshot']) == ax.RESCUE_SNAPSHOT:
                r[ax.RESCUE_COL] *= early
        with open(p / 'rows.csv', 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (d / 'summaries.jsonl').write_text(json.dumps(dict(reason='done', infer_ms_median=ms)) + '\n')
    recipe = dict(seed=int(d.name.split('-s')[1][:2]), lr=3e-5 if d.name.endswith('-lr3e-5') else 1e-4,
                  extra=dict(reference=reference))
    (d / 'manifest.json').write_text(json.dumps(dict(identity=dict(config=dict(candidate=cand, recipe=recipe)))))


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


def test_replication_is_never_an_extra_candidate(tmp_path):
    root = tmp_path / 'w8'
    _write(root / 'BB2-s42', 'BB2', 1, 100)
    _write(root / 'TR3a-s43', 'TR3a', .1, 1, 'BB2', early=30)
    runs = s.load_runs(root, 42)
    replica = s.load_runs(root, 43)
    summary = ax.compare(runs, replica['TR3a'], 'BB2', n_boot=50)['summary']
    assert not summary['rescue_triggers'] and not summary['sys1_components']
    combined = {**runs, **replica}
    assert s.select(s.table(combined, 50), combined, n_boot=50)['full_budget'] == ['BB2']


def test_eval_flags_exist():
    text = open(eval_w8.__file__, encoding='utf-8').read()
    for flag in ('--run_dir', '--shape_set', '--snapshots', '--protocol', '--steps', '--device'):
        assert f"'{flag}'" in text


def test_refuse_partial_rescue_trigger(screen):
    runs = s.load_runs(screen / 'w8', 42)
    rows = runs['BB7']['reduced']
    rows.remove(next(r for r in rows if int(r['snapshot']) == 3996))
    with pytest.raises(ax.AxisError, match='rescue snapshot'):
        ax.choose_reference(runs, {}, n_boot=50)


def test_reject_mislabelled_rescue(screen):
    d = screen / 'rescue' / 'BB7-s42-lr3e-5'
    _write(d, 'BB7', .9, 100)
    m = json.loads((d / 'manifest.json').read_text())
    recipe = m['identity']['config']['recipe']
    for seed, lr in [(42, 1e-4), (43, 3e-5)]:
        recipe.update(seed=seed, lr=lr)
        (d / 'manifest.json').write_text(json.dumps(m))
        with pytest.raises(ax.AxisError, match='manifest'):
            _choose(screen)


def test_late_trigger_when_tie_set_narrows(tmp_path):
    # BB1 wins on time until BB3's rescue narrows the tie set. The new R (BB0)
    # also triggers BB2, whose already available rescue must enter the ranking.
    for i, (scale, ms, early) in enumerate([(1, 50, 1), (1.04, 25, 1.2), (1.6, 90, 1), (2, 80, 1)]):
        _write(tmp_path / 'w8' / f'BB{i}-s42', f'BB{i}', scale, ms, early=early)
    runs = s.load_runs(tmp_path / 'w8', 42)
    _write(tmp_path / 'rescue' / 'BB3-s42-lr3e-5', 'BB3', .97, 80)
    _write(tmp_path / 'rescue' / 'BB2-s42-lr3e-5', 'BB2', 1.1, 90)
    choice = ax.choose_reference(runs, ax.load_rescues(tmp_path / 'rescue'), tuple(runs), n_boot=50)
    assert choice['reference'] == 'BB0' and set(choice['rescue_replaced']) == {'BB2', 'BB3'}


def test_chain_checks_every_panel(tmp_path, monkeypatch):
    root = tmp_path / 'w8'
    _write(root / 'BB2-s42', 'BB2', 1, 100)
    for j in ax.jobs('BB2'):
        _write(root / j['run_name'], j['candidate'], 1, 100, 'BB2')
    runs = s.load_runs(root, 42)
    monkeypatch.setattr(eval_w8, 'load_shapes', lambda *_: [(r['shape'], None) for r in runs['BB2']['full'][:25]])
    for cand in ['BB2', 'GF2']:
        for step in ax.FEW_STEPS:
            path = root / f'{cand}-s42/eval/VAL_full_raw_steps{step}/rows.csv'
            path.parent.mkdir()
            rows = [dict(r, sample_steps=step) for r in runs[cand]['full'] if int(r['snapshot']) == ax.UPDATES]
            s.write_csv(path, rows)
    ax.check_outputs(root, 'BB2')
    with pytest.raises(ax.AxisError, match='missing run: TR1'):
        ax.check_outputs(root, 'BB2', True)
    for bad in (rows[:-1], [dict(rows[0], snapshot_sha16='stale')] + rows[1:]):
        s.write_csv(path, bad)
        with pytest.raises(ax.AxisError, match='few-step'):
            ax.check_outputs(root, 'BB2')
    s.write_csv(path, rows)
    red = root / 'TR3a-s43/eval/VAL_reduced_raw/rows.csv'
    s.write_csv(red, s.read_rows(red)[1:])
    with pytest.raises(ax.AxisError, match='curve snapshot 1998'):
        ax.check_outputs(root, 'BB2')


def test_compare_applies_exclusions_and_rescue(tmp_path):
    root = tmp_path / 'w8'
    _write(root / 'BB2-s42', 'BB2', 1, 100)
    for cand, scale in [('GF2', .65), ('CE3', .70), ('TR2', .80), ('TR1', .4)]:
        _write(root / f'{cand}-s42', cand, scale, 100, 'BB2', early=3 if cand == 'CE3' else 1)
    runs = s.load_runs(root, 42)
    summary = ax.compare(runs, None, 'BB2', n_boot=50)['summary']
    assert summary['sys1_components'] == ['GF2'] and summary['sys1_excluded'] == ['CE3', 'TR2']
    assert summary['rescue_missing'] == ['CE3'] and summary['locked_missing'] == ['TR1']
    _write(tmp_path / 'rescue' / 'CE3-s42-lr3e-5', 'CE3', .50, 100, 'BB2')
    result = ax.compare(runs, None, 'BB2', n_boot=50, rescues=ax.load_rescues(tmp_path / 'rescue'))
    assert result['summary']['rescue_replaced'] == ['CE3']
    assert result['summary']['sys1_components'] == ['CE3', 'TR2']
    runs['GF2']['full'][0]['sample_steps'] = '2'
    with pytest.raises(ax.AxisError, match='step count'):
        ax.compare(runs, None, 'BB2', n_boot=50)


@pytest.mark.parametrize('steps', ax.FEW_STEPS)
def test_backbone_few_step_dispatch(tmp_path, steps, monkeypatch):
    # Reach the real evaluator's budget check and verify its live configuration before model I/O.
    d = tmp_path / 'BB2-s42'
    monkeypatch.setattr(eval_w8, 'load_shapes', lambda *_: [])
    d.mkdir()
    cfg = dict(candidate='BB2', recipe=dict(seed=42))
    (d / 'manifest.json').write_text(json.dumps(dict(identity=dict(config=cfg), fingerprint='test')))
    cmd = ax.few_step_evals(d, True)[ax.FEW_STEPS.index(steps)]
    assert cmd[:3] == ['-m', 'research_2026_12.w8_axis', 'eval_w8_reference']
    with pytest.raises(SystemExit, match='no snapshots'):
        ax.main(cmd[2:] + ['--device', 'cpu'])
    assert eval_w8.STEPS == 16 and not (d / 'eval/VAL_full_raw').exists()
    man = json.loads((d / f'eval/VAL_full_raw_steps{steps}/manifest.json').read_text())
    assert man['identity']['config']['steps'] == steps
    assert man['identity']['config']['candidate'] == 'BB2'
    assert 'w8_axis.py' in man['identity']['code']
