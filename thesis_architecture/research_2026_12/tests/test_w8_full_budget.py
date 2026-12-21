"""Tests for the W8.3b full-budget planner, the cluster task table and the sbatch dry run."""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

ARCH = pathlib.Path(__file__).resolve().parents[2]
if str(ARCH) not in sys.path:
    sys.path.insert(0, str(ARCH))

from research_2026_12 import w8_full_budget as fb  # noqa: E402
from research_2026_12.w8 import data as w8data  # noqa: E402
from research_2026_12.w8 import eval_w8, train_w8  # noqa: E402

HAS_DB = w8data.DEFAULT_DB.exists()
SBATCH = ARCH / 'research_2026_12' / 'sbatch_w8_full.bash'
GIT_BASH = pathlib.Path(r'C:\Users\Philipp\AppData\Local\Programs\Git\usr\bin\bash.exe')
BASH = str(GIT_BASH) if GIT_BASH.is_file() else (shutil.which('bash') if os.name != 'nt' else None)


def sel(**kw):
    s = dict(frozen=True, seeds=[42, 43, 44],
             candidates=[dict(candidate='BB0'), dict(candidate='BB2'),
                         dict(candidate='CE1', reference='BB2'), dict(candidate='BB3')])
    s.update(kw)
    return s


@pytest.mark.parametrize('bad, msg', [
    (dict(frozen=False), 'frozen'),
    (dict(seeds=[43, 44, 45]), 'seeds'),
    (dict(seeds=[42, 43]), 'seeds'),
    (dict(candidates=[dict(candidate='BB2'), dict(candidate='BB3')]), 'BB0'),
    (dict(candidates=[dict(candidate='BB0'), dict(candidate='BB0')]), 'duplicate'),
    (dict(candidates=[dict(candidate='BB0'), dict(candidate='CE1'), dict(candidate='BB4'), dict(candidate='BB5')]), 'invalid'),
    (dict(candidates=[dict(candidate='BB0'), dict(candidate='BB9'), dict(candidate='BB4'), dict(candidate='BB5')]), 'invalid'),
    (dict(candidates=[dict(candidate='BB0'), dict(candidate='BB2', reference='BB0'), dict(candidate='BB4'), dict(candidate='BB5')]), 'invalid'),
    (dict(candidates=[dict(candidate='BB0')]), '4[.][.]'),
    (dict(candidates=[dict(candidate=c) for c in ('BB0', 'BB1', 'BB2', 'BB3', 'BB4', 'BB5')]), '4[.][.]'),
])
def test_selection_validation_rejects(bad, msg):
    with pytest.raises(fb.SelectionError, match=msg):
        fb.validate_selection(sel(**bad))


def test_missing_selection_file_is_refused(tmp_path):
    with pytest.raises(fb.SelectionError, match='not frozen'):
        fb.load_selection(tmp_path / 'none.json')
    assert fb.main(['plan', '--selection', str(tmp_path / 'none.json')]) == 3


def test_jobs_are_seed_major_with_seed42_first(tmp_path):
    jobs = fb.jobs(sel(seeds=[44, 43, 42]), tmp_path)
    assert [(j['seed'], j['run_name']) for j in jobs] == [
        (42, 'BB0-s42'), (42, 'BB2-s42'), (42, 'CE1-s42'), (42, 'BB3-s42'),
        (43, 'BB0-s43'), (43, 'BB2-s43'), (43, 'CE1-s43'), (43, 'BB3-s43'),
        (44, 'BB0-s44'), (44, 'BB2-s44'), (44, 'CE1-s44'), (44, 'BB3-s44')]
    ce1 = jobs[2]
    assert ce1['train_args'][:2] == ['-m', 'research_2026_12.w8.train_w8']
    assert ce1['train_args'][ce1['train_args'].index('--reference') + 1] == 'BB2'


def test_train_and_eval_args_parse_with_the_real_clis(tmp_path):
    for job in fb.jobs(sel(), tmp_path):
        args = train_w8.parse_args(job['train_args'][2:])
        assert args.max_updates == fb.FULL_UPDATES == 119880
        assert args.seed == job['seed'] and args.run_name == job['run_name']
        assert train_w8.make_recipe(args).max_updates == 119880
        assert len(job['eval_args']) == 4
        for ea in job['eval_args']:
            assert ea[:2] == ['-m', 'research_2026_12.w8.eval_w8']
            ns = eval_w8.parse_args(ea[2:]) if hasattr(eval_w8, 'parse_args') else None
            if ns is not None:
                assert ns.shape_set == 'VAL'
        weights = [ea[ea.index('--weights') + 1] for ea in job['eval_args']]
        assert weights == ['ema0.9999', 'raw', 'ema0.999', 'raw']
        # final-snapshot rows never go into the screening VAL_full_raw directory
        dirs = [pathlib.Path(ea[ea.index('--out_dir') + 1]).name for ea in job['eval_args'][:3]]
        assert dirs == ['VAL_full_ema0.9999_final', 'VAL_full_raw_final', 'VAL_full_ema0.999_final']
        assert '--out_dir' not in job['eval_args'][3]
        assert set(weights) <= set(eval_w8.WEIGHTS)
    # the EMA weights evaluated at the final snapshot are actually stored there
    from research_2026_12.w8.trainer import Recipe
    assert fb.FULL_UPDATES in Recipe().ema_snapshot_steps
    assert fb.FULL_UPDATES in Recipe().milestones


def _fake_manifest(out_root, name, fingerprint, identity):
    d = out_root / name
    d.mkdir(parents=True)
    (d / 'manifest.json').write_text(json.dumps(dict(fingerprint=fingerprint, identity=identity)),
                                     encoding='utf-8')


def test_resolve_seed42_three_modes(tmp_path):
    from fingerprint import fingerprint_of
    ident = dict(config=dict(candidate='BB0', recipe=dict(lr=1e-4)), checkpoints={}, code={'a.py': 'x'})
    fn = lambda e, s, r, o: ident  # noqa: E731
    entry = dict(candidate='BB0')
    assert fb.resolve_seed42(entry, tmp_path, fn)['mode'] == 'fresh'
    _fake_manifest(tmp_path, 'BB0-s42', fingerprint_of(ident), ident)
    r = fb.resolve_seed42(entry, tmp_path, fn)
    assert (r['mode'], r['run_name']) == ('continue_screening', 'BB0-s42')
    changed = dict(ident, code={'a.py': 'y'})
    r = fb.resolve_seed42(entry, tmp_path, lambda e, s, rn, o: changed)
    assert (r['mode'], r['run_name']) == ('fresh_after_mismatch', 'BB0-s42-full')
    assert 'code.a.py' in r['note']
    # resolved jobs use the resolved directory for training and evaluation
    jobs = fb.jobs(sel(candidates=[dict(candidate='BB0'), dict(candidate='BB3')]), tmp_path,
                   resolve=True, identity_fn=lambda e, s, rn, o: changed)
    assert jobs[0]['run_name'] == 'BB0-s42-full' and jobs[0]['run_dir'].endswith('BB0-s42-full')
    assert jobs[0]['eval_args'][0][jobs[0]['eval_args'][0].index('--run_dir') + 1] == jobs[0]['run_dir']
    assert jobs[1]['mode'] == 'fresh'


@pytest.mark.skipif(not HAS_DB, reason='LM training DB not available')
def test_expected_identity_matches_a_real_train_w8_run(tmp_path):
    """End to end: a (smoke-sized) screening run written by train_w8 is recognised as continuable,
    and any change of the hashed w8 code makes the planner move the full run to '-s42-full'."""
    code = train_w8.main(['--candidate', 'BB3', '--seed', '42', '--smoke', '--max_updates', '2',
                          '--out_root', str(tmp_path), '--run_name', 'BB3-s42', '--device', 'cpu'])
    assert code == 0
    entry = dict(candidate='BB3')
    smoke_ident = lambda e, s, rn, o: fb.expected_identity(e, s, rn, o, extra=['--smoke'])  # noqa: E731
    r = fb.resolve_seed42(entry, tmp_path, smoke_ident)
    assert r['mode'] == 'continue_screening', r['note']
    man = json.loads((tmp_path / 'BB3-s42' / 'manifest.json').read_text(encoding='utf-8'))
    man['identity']['code']['trainer.py'] = '0' * 64
    man['fingerprint'] = 'stale'
    (tmp_path / 'BB3-s42' / 'manifest.json').write_text(json.dumps(man), encoding='utf-8')
    r = fb.resolve_seed42(entry, tmp_path, smoke_ident)
    assert r['mode'] == 'fresh_after_mismatch' and 'trainer.py' in r['note']


def test_run_progress(tmp_path):
    d = tmp_path / 'BB0-s43'
    assert fb.run_progress(d) == dict(step=0, fraction=0.0, final_snapshot=False, evals=[])
    (d / 'snapshots').mkdir(parents=True)
    (d / 'train_log.jsonl').write_text('{"step": 5}\n{"step": 119880}\n\n', encoding='utf-8')
    (d / 'snapshots' / 'u119880.pt').write_bytes(b'')
    (d / 'eval' / 'VAL_full_ema0.9999').mkdir(parents=True)
    (d / 'eval' / 'VAL_full_ema0.9999' / 'rows.csv').write_text('a\n', encoding='utf-8')
    (d / 'eval' / 'VAL_full_raw').mkdir()
    p = fb.run_progress(d)
    assert p['step'] == 119880 and p['fraction'] == 1.0 and p['final_snapshot']
    assert p['evals'] == ['VAL_full_ema0.9999']


def test_aggregate_seeds_mean_unit_merge_and_incomplete():
    from research_2026_12.w8.eval_w8 import DUPLICATES
    dup, canon = next(iter(DUPLICATES.items()))
    rows = []
    def add(run, shape, v, snap=119880, w='ema0.9999'):
        rows.append(dict(candidate=run.split('-')[0], run=run, weights=w, shape_set='VAL', shape=shape,
                         snapshot=str(snap), q_e_arc_it200=str(v)))
    for run, f in (('BB0-s42-full', 1.0), ('BB0-s43', 4.0), ('BB0-s44', 2.0)):
        add(run, 'digit_5', 0.1 * f)
        add(run, canon, 0.2)
        add(run, dup, 0.8)
        add(run, 'digit_5', 99.0, snap=13320)        # other snapshots are ignored
    add('BB0-s42-full', 'cjk_0', 0.3)                # only one seed -> incomplete, not used
    summary, units = fb.aggregate_seeds(rows)
    s = summary['BB0|ema0.9999|VAL']
    assert s['n_units'] == 2 and s['incomplete'] == ['cjk_0']
    by_unit = {u['unit']: u['value'] for u in units}
    assert by_unit['digit_5'] == pytest.approx(0.7 / 3)
    assert by_unit[canon] == pytest.approx(0.5)
    assert s['q_full'] == pytest.approx((0.7 / 3 + 0.5) / 2)
    add('BB0-s43', 'digit_5', 0.5)
    with pytest.raises(ValueError, match='duplicate'):
        fb.aggregate_seeds(rows)


def test_planner_module_is_outside_the_fingerprinted_w8_package():
    names = set(train_w8.code_files())
    assert 'w8_full_budget.py' not in names
    assert pathlib.Path(fb.__file__).parent.name == 'research_2026_12'


def test_code_hash_tracks_every_fingerprinted_source(tmp_path, monkeypatch, capsys):
    """Review #49 F1: the chain's code-freeze guard must change with any train/eval source."""
    a, b = tmp_path / 'a.py', tmp_path / 'b.py'
    a.write_text('x = 1\n', encoding='utf-8')
    b.write_text('y = 1\n', encoding='utf-8')
    monkeypatch.setattr(train_w8, 'code_files', lambda: {'a.py': a})
    monkeypatch.setattr(eval_w8, 'code_files', lambda: {'b.py': b})
    h0 = fb.code_hash()
    assert h0 == fb.code_hash() and len(h0) == 64
    b.write_text('y = 2\n', encoding='utf-8')
    h1 = fb.code_hash()
    assert h1 != h0
    a.write_text('x = 2\n', encoding='utf-8')
    assert fb.code_hash() not in (h0, h1)
    # the CLI needs no frozen selection for this command
    assert fb.main(['codehash', '--selection', str(tmp_path / 'none.json')]) == 0
    assert capsys.readouterr().out.strip() == fb.code_hash()


def test_real_code_hash_covers_trainer_and_eval_sources():
    names = set(train_w8.code_files()) | {f'eval:{k}' for k in eval_w8.code_files()}
    assert {'trainer.py', 'data.py', 'train_w8.py', 'eval:eval_w8.py', 'eval:adam_svgd.py'} <= names
    assert len(fb.code_hash()) == 64


def _table(tmp_path):
    s = tmp_path / 'sel.json'
    s.write_text(json.dumps(sel()), encoding='utf-8')
    out = tmp_path / 'table.tsv'
    assert fb.main(['table', '--selection', str(s), '--out_root', str(tmp_path / 'runs'),
                    '--out', str(out)]) == 0
    return out


def test_table_format(tmp_path):
    lines = _table(tmp_path).read_text(encoding='utf-8').splitlines()
    assert lines[0].split('\t') == ['index', 'candidate', 'reference', 'seed', 'run_name']
    assert len(lines) == 13
    assert lines[3].split('\t') == ['2', 'CE1', 'BB2', '42', 'CE1-s42']
    assert lines[5].split('\t') == ['4', 'BB0', '-', '43', 'BB0-s43']


@pytest.mark.skipif(BASH is None, reason='no bash available')
@pytest.mark.parametrize('task, expect', [
    (2, ['--candidate CE1 --reference BB2 --seed 42 --max_updates 119880 --run_name CE1-s42',
         '--snapshots 119880 --weights ema0.9999 --protocol full --out_dir',
         'CE1-s42/eval/VAL_full_ema0.9999_final', '--snapshots all --weights raw']),
    (4, ['--candidate BB0 --seed 43 --max_updates 119880 --run_name BB0-s43']),
])
def test_sbatch_dry_run(tmp_path, task, expect):
    table = _table(tmp_path)
    env = dict(os.environ, DRY_RUN='1', SLURM_ARRAY_TASK_ID=str(task))
    res = subprocess.run([BASH, SBATCH.as_posix(), table.as_posix()], env=env, capture_output=True,
                         text=True, timeout=60)
    assert res.returncode == 0, res.stdout + res.stderr
    for e in expect:
        assert e in res.stdout, res.stdout
    assert 'srun' not in res.stdout and '--reference -' not in res.stdout
    bad = subprocess.run([BASH, SBATCH.as_posix(), table.as_posix()],
                         env=dict(env, SLURM_ARRAY_TASK_ID='99'), capture_output=True, text=True,
                         timeout=60)
    assert bad.returncode == 2 and 'no task 99' in bad.stdout


@pytest.mark.skipif(BASH is None, reason='no bash available')
def test_sbatch_script_syntax():
    res = subprocess.run([BASH, '-n', SBATCH.as_posix()], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr

def test_validate_final_panel():
    job = fb.jobs(sel())[2]
    row = dict(candidate='CE1', reference='BB2', run='CE1-s42', weights='raw', shape_set='VAL',
               snapshot='119880', early_iters='25', final_iters='200', q_e_arc_it200='0.1', qp_e_par_it200='0.2',
               q_e_arc_it25='0.3', qp_e_par_it25='0.4')
    panel = [dict(row, shape=str(i)) for i in range(25)]
    names = {r['shape'] for r in panel}
    fb.validate_panel(panel, job, 'raw', names)
    for invalid in [panel[:-1], panel + panel[:1]] + [
            panel[:-1] + [dict(panel[-1], **change)] for change in
            [dict(reference='BB1'), dict(snapshot=13320), dict(final_iters='10'), dict(q_e_arc_it200='nan'),
             dict(run='CE1-s44'), dict(weights='ema0.999')]]:
        with pytest.raises(ValueError):
            fb.validate_panel(invalid, job, 'raw', names)
