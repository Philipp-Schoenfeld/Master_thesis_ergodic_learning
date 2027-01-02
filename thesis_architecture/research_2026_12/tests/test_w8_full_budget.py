"""Tests for the W8.3b full-budget planner, the cluster task table and the sbatch dry run."""
from __future__ import annotations

import csv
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


ORDER = ['BB0-42', 'CE4-42', 'CE4-43', 'CE4-44', 'BB0-43', 'BB0-44', 'BB2-42', 'BB2-43', 'BB2-44']


def reduced(**kw):
    return dict(sel(candidates=[dict(candidate='BB0'), dict(candidate='CE4', reference='BB2'),
                                dict(candidate='BB2')]),
                amendment='decisions.md', job_order=ORDER,
                cutoff=dict(BB2='2027-01-09T00:00:00+01:00'), **kw)


def test_amended_selection_order_and_validation(tmp_path):
    s = reduced()
    fb.validate_selection(s)
    jobs = fb.jobs(s, tmp_path)
    assert [f"{j['candidate']}-{j['seed']}" for j in jobs] == ORDER
    plain = {j['run_name']: j for j in fb.jobs({k: v for k, v in s.items() if k != 'job_order'}, tmp_path)}
    assert all(plain[j['run_name']] == j for j in jobs)
    for change, msg in [(dict(amendment=None), '4[.][.]'), (dict(job_order=ORDER[:-1]), 'job_order'),
                        (dict(job_order=ORDER[:-1] + ['BB0-42']), 'job_order'),
                        (dict(cutoff=dict(BB0='2027-01-09T00:00:00+01:00')), 'cutoff'),
                        (dict(cutoff=dict(BB2='2027-01-09T00:00:00')), 'cutoff')]:
        with pytest.raises(fb.SelectionError, match=msg):
            fb.validate_selection(dict(s, **change))


def test_cutoff_uses_only_the_completion_time(tmp_path):
    import datetime as dt
    s = reduced()
    jobs = [j for j in fb.jobs(s, tmp_path) if j['candidate'] == 'BB2']
    limit = dt.datetime.fromisoformat(s['cutoff']['BB2']).timestamp()
    assert fb.missed_cutoff(s, jobs) == ['BB2']
    for j in jobs:
        root = pathlib.Path(j['run_dir'])
        (root / 'snapshots').mkdir(parents=True)
        snap = root / 'snapshots' / 'u119880.pt'
        snap.touch()
        os.utime(snap, (limit, limit))
        (root / 'summaries.jsonl').write_text(json.dumps(dict(
            reason='done', step=119880, candidate='BB2', seed=j['seed'])) + '\n', encoding='utf-8')
    assert fb.missed_cutoff(s, jobs) == []
    os.utime(snap, (limit + 1, limit + 1))
    assert fb.missed_cutoff(s, jobs) == ['BB2']
    os.utime(snap, (limit, limit))
    (root / 'summaries.jsonl').write_text(json.dumps(dict(
        reason='time_budget', step=119880, candidate='BB2', seed=44)), encoding='utf-8')
    assert fb.missed_cutoff(s, jobs) == ['BB2']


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
    # Different lengths: file_sha256 caches per (path, size, mtime) and two writes can share a clock tick.
    b.write_text('y = 22\n', encoding='utf-8')
    h1 = fb.code_hash()
    assert h1 != h0
    a.write_text('x = 22\n', encoding='utf-8')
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
               snapshot='119880', sample_steps='16', early_iters='25', final_iters='200',
               q_e_arc_it200='0.1', qp_e_par_it200='0.2',
               q_e_arc_it25='0.3', qp_e_par_it25='0.4')
    panel = [dict(row, shape=str(i)) for i in range(25)]
    names = {r['shape'] for r in panel}
    fb.validate_panel(panel, job, 'raw', names)
    for invalid in [panel[:-1], panel + panel[:1]] + [
            panel[:-1] + [dict(panel[-1], **change)] for change in
            [dict(reference='BB1'), dict(snapshot=13320), dict(final_iters='10'), dict(q_e_arc_it200='nan'),
             dict(sample_steps='4'),
             dict(run='CE1-s44'), dict(weights='ema0.999')]]:
        with pytest.raises(ValueError):
            fb.validate_panel(invalid, job, 'raw', names)

    for candidate in ('GF2', 'GF3', 'GF4', 'GF5'):
        steps = '16' if candidate == 'GF2' else '1'
        variant = dict(job, candidate=candidate, run_name=candidate + '-s42')
        rows = [dict(r, candidate=candidate, run=variant['run_name'], sample_steps=steps) for r in panel]
        fb.validate_panel(rows, variant, 'raw', names)
        with pytest.raises(ValueError):
            fb.validate_panel([dict(r, sample_steps='4') for r in rows], variant, 'raw', names)


def test_frozen_selection_must_match_both_screening_decisions():
    selection = sel()
    selection['candidates'][0]['reference'] = None
    ref = dict(frozen=True, reference='BB2', rescue_replaced=['BB3'])
    comparison = dict(reference='BB2', status='complete', missing=[], rescue_missing=[],
                      locked_missing=['TR1'], rescue_replaced=['CE1'])
    for entry in selection['candidates'][2:]:
        with pytest.raises(fb.SelectionError, match='learning rate'):
            fb.verify_screen(selection, ref, comparison)
        entry['lr'] = 3e-5
    fb.verify_screen(selection, ref, comparison)
    for change in (dict(status='provisional'), dict(rescue_missing=['GF1']),
                   dict(locked_missing=['CE1']), dict(reference='BB3'), dict(rescue_replaced=[])):
        with pytest.raises(fb.SelectionError):
            fb.verify_screen(selection, ref, dict(comparison, **change))
    with pytest.raises(fb.SelectionError, match='SYS1'):
        fb.verify_screen(selection, ref, dict(comparison, sys1_needed=True))
    fb.verify_screen(dict(selection, sys1_decision='decisions.md, x'), ref,
                     dict(comparison, sys1_needed=True))
    for change in (dict(lr=0.01), dict(lr='3e-5'), dict(candidate='TR3a')):
        selection['candidates'][2] = dict(dict(candidate='CE1', reference='BB2'), **change)
        with pytest.raises(fb.SelectionError):
            fb.validate_selection(selection)


def test_rescue_winner_keeps_rate_and_directory_across_seeds(tmp_path, monkeypatch):
    from fingerprint import fingerprint_of
    from research_2026_12 import w8_rescue
    monkeypatch.setattr(train_w8, 'w8data_db_sha', lambda db: 'mock-db')
    selection = sel()
    entry = selection['candidates'][2]
    entry['lr'] = 3e-5
    root = tmp_path / 'w8'
    retry = tmp_path / 'w8_rescue'
    name = 'CE1-s42-lr3e-5'
    ident = fb.expected_identity(entry, 42, name, retry)
    assert ident['config']['recipe']['lr'] == 3e-5
    _fake_manifest(retry, name, fingerprint_of(ident), ident)
    jobs = fb.jobs(selection, root, resolve=True)
    assert jobs[2]['mode'] == 'continue_screening'
    fb.check_existing(jobs[2])
    for job in jobs[2::4]:
        assert job['train_args'][1] == 'research_2026_12.w8_rescue'
        args = train_w8.parse_args(job['train_args'][2:])
        assert w8_rescue.make_recipe(args).lr == job['lr'] == 3e-5
        assert pathlib.Path(job['run_dir']) == retry / f'CE1-s{job["seed"]}-lr3e-5'
        assert all(job['run_dir'] in ea for ea in job['eval_args'])
    assert train_w8.make_recipe(args).lr == 1e-4
    path = retry / name / 'manifest.json'
    original = path.read_text(encoding='utf-8')
    stale = json.loads(original)
    stale['identity']['config']['recipe']['lr'] = 1e-4
    path.write_text(json.dumps(stale), encoding='utf-8')
    with pytest.raises(fb.SelectionError, match='incompatible'):
        fb.check_existing(jobs[2])
    path.write_text(original, encoding='utf-8')
    monkeypatch.setattr(train_w8, 'w8data_db_sha', lambda db: 'different-db')
    with pytest.raises(fb.SelectionError, match='incompatible'):
        fb.check_existing(jobs[2])
    new = fb.jobs(selection, root, resolve=True)[2]
    assert new['run_name'] == name + '-full'


@pytest.mark.skipif(BASH is None, reason='no bash available')
def test_rescue_table_dry_run(tmp_path):
    selection = sel()
    selection['candidates'][2]['lr'] = 3e-5
    table = tmp_path / 'retry.tsv'
    fb.write_table(fb.jobs(selection, tmp_path / 'w8'), table)
    result = subprocess.run([BASH, SBATCH.as_posix(), table.as_posix()],
                            env=dict(os.environ, DRY_RUN='1', SLURM_ARRAY_TASK_ID='6'),
                            capture_output=True, text=True, timeout=60, check=True)
    assert 'research_2026_12.w8_rescue --candidate CE1 --reference BB2 --seed 43' in result.stdout
    assert 'runs/w8_rescue/CE1-s43-lr3e-5/eval/' in result.stdout
    assert 'srun' not in result.stdout


def test_full_chain_requires_all_final_panels_and_learning_curve(tmp_path):
    job = fb.jobs(sel(), tmp_path)[0]
    root = pathlib.Path(job['run_dir'])
    (root / 'snapshots').mkdir(parents=True)
    shapes = {str(i) for i in range(25)}
    row = dict(candidate='BB0', run=job['run_name'], shape_set='VAL', snapshot=119880, sample_steps=16,
               early_iters=25, final_iters=200, q_e_arc_it200=0.1, qp_e_par_it200=0.2,
               q_e_arc_it25=0.3, qp_e_par_it25=0.4)

    def write(folder, rows):
        path = root / 'eval' / folder / 'rows.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    for weight in fb.EVAL_WEIGHTS:
        write(f'VAL_full_{weight}_final', [dict(row, weights=weight, shape=s) for s in shapes])
    reduced = []
    for step in train_w8.Recipe().milestones:
        (root / 'snapshots' / f'u{step:06d}.pt').touch()
        reduced.extend(dict(row, weights='raw', shape=s, snapshot=step, final_iters=25) for s in shapes)
    write('VAL_reduced_raw', reduced)
    fb.check_outputs(job, shapes)
    write('VAL_reduced_raw', reduced[25:])
    with pytest.raises(ValueError, match='incomplete'):
        fb.check_outputs(job, shapes)


@pytest.mark.skipif(os.name != 'nt', reason='Windows GPU queue')
def test_full_chain_guards_without_launching_jobs(tmp_path):
    """Load only the guard definitions. Simulate a request arriving during the hash check."""
    chain = fb.KONTEXT / 'runs/logs/w8_full_chain.ps1'
    script = r"""
$ErrorActionPreference = 'Stop'
$queue = $env:W8_TEST_DIR
$errors = $null
$ast = [Management.Automation.Language.Parser]::ParseFile($env:W8_CHAIN, [ref]$null, [ref]$errors)
if ($errors) { throw $errors }
$guards = $ast.FindAll({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and
                         $n.Name -in 'Test-GpuBusy','Assert-Safe','Test-TrainingComplete'}, $true)
foreach ($f in $guards) { . ([scriptblock]::Create($f.Extent.Text)) }
$pattern = $ast.Find({param($n) $n -is [Management.Automation.Language.AssignmentStatementAst] -and
                      $n.Left.VariablePath.UserPath -eq 'pattern'}, $true).Right.Expression.Value
$minCommitGb = $ast.Find({param($n) $n -is [Management.Automation.Language.AssignmentStatementAst] -and
                      $n.Left.VariablePath.UserPath -eq 'minCommitGb'}, $true).Right.Expression.Value
$script:freeKiB = 8 * 1MB
function Get-CimInstance {
  param($ClassName)
  if ($script:process -eq 'fail') { throw 'simulated query error' }
  if ($ClassName -eq 'Win32_OperatingSystem') { return [pscustomobject]@{FreeVirtualMemory=$script:freeKiB} }
  [pscustomobject]@{CommandLine = $script:process}
}
foreach ($case in 'fail','run_blind_gpmi','run_blind_extensions','w8_rescue','w8.train_w8','eval_w8',
                  'time_e26_steps_clean','run_particle_sensitivity','research_2026_12/analyze_e1.py',
                  'run_w6','w8_confirm','time_end_to_end','eval_w8_reference') {
  $script:process = $case
  if (-not (Test-GpuBusy)) { throw "missed $case" }
}
$script:process = 'relay_detach.py -- run_w6'
if (Test-GpuBusy) { throw 'detacher must not count as a runner' }
$script:freeKiB = $minCommitGb * 1MB - 1
if (-not (Test-GpuBusy)) { throw 'low commit headroom' }
$script:freeKiB++
if (Test-GpuBusy) { throw 'exact threshold' }
$job = [pscustomobject]@{run_dir=$queue; candidate='BB3'; seed=42}
New-Item -ItemType Directory "$queue/snapshots" | Out-Null
[IO.File]::WriteAllText("$queue/snapshots/u119880.pt", 'stub')
if (Test-TrainingComplete $job) { throw 'snapshot only' }
foreach ($reason in 'time_budget','signal','done') {
  $s = @{step=119880; stop_at=119880; reason=$reason; seed=42; candidate='BB3'}
  $s | ConvertTo-Json -Compress | Add-Content "$queue/summaries.jsonl"
  if ((Test-TrainingComplete $job) -ne ($reason -eq 'done')) { throw 'wrong completion state' }
}
$job.seed = 44
if (Test-TrainingComplete $job) { throw 'wrong seed' }
$codeHash0 = 'hash'
$script:hashes = 0
$script:sleeps = @()
function Get-FreeGiB { return 50 }
function Get-FullHash {
  $script:hashes++
  if ($script:hashes -eq 1) { [IO.File]::WriteAllText("$queue/urgent.request", 'test') }
  return $codeHash0
}
function Start-Sleep {
  param($Seconds)
  $script:sleeps += $Seconds
  if ($script:sleeps.Count -gt 3) { throw 'unexpected extra wait' }
  if ($Seconds -eq 300) { Remove-Item -LiteralPath "$queue/urgent.request" }
}
Assert-Safe 'simulation'
if (($script:sleeps -join ',') -ne '45,300,45' -or $script:hashes -ne 2) { throw 'missing recheck' }
$script:hashes = 0; $script:sleeps = @()
function Get-FullHash { if (++$script:hashes -le 2) { return '' }; return $codeHash0 }
function Start-Sleep { param($Seconds) $script:sleeps += $Seconds }
Assert-Safe 'hash failed twice'
if (($script:sleeps -join ',') -ne '45,300,45,300,45' -or $script:hashes -ne 3) { throw 'failed hash must be retried' }
function Get-FreeGiB { return 19.99 }
function Write-Status($obj) { if ($obj.stage -ne 'disk_guard') { throw 'wrong guard' } }
$script:sleeps = @()
Assert-Safe 'low space'
"""
    cmd = ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', script]
    env = dict(os.environ, W8_TEST_DIR=str(tmp_path), W8_CHAIN=str(chain))
    assert subprocess.run(cmd, env=env, timeout=30).returncode == 5


@pytest.mark.skipif(os.name != 'nt', reason='Windows GPU queue')
def test_full_chain_native_crash_limit(tmp_path):
    """Run only the job loop with stub exits. A time budget or signal is resumable."""
    chain = fb.KONTEXT / 'runs/logs/w8_full_chain.ps1'
    script = r"""
$ErrorActionPreference = 'Stop'
$errors = $null
$ast = [Management.Automation.Language.Parser]::ParseFile($env:W8_CHAIN, [ref]$null, [ref]$errors)
if ($errors) { throw $errors }
$loop = $ast.EndBlock.Statements | Where-Object {
  $_ -is [Management.Automation.Language.ForEachStatementAst] -and $_.Extent.Text.Contains('$runDir =')
}
$jobs = @([pscustomobject]@{run_name='test'; run_dir=$env:W8_TEST_DIR; train_args=@('stub')})
$maxInvocations = 40
$script:codes = @(75, -1073741819, 130, 75, -1073741819)
$script:count = 0
function Assert-Safe { }
function Test-TrainingComplete { return $false }
function Start-Sleep { }
function Invoke-Py($a) {
  if ($a -notcontains '--resume' -or $script:count -ge $script:codes.Count) { throw 'unexpected retry' }
  return $script:codes[$script:count++]
}
function Write-Status($obj) {
  if ($script:count -ne 5 -or $obj.native_exit -ne -1073741819) { throw 'incorrect crash count' }
}
. ([scriptblock]::Create($loop.Extent.Text))
throw 'chain should stop'
"""
    (tmp_path / 'checkpoint_last.pt').touch()
    cmd = ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', script]
    env = dict(os.environ, W8_TEST_DIR=str(tmp_path), W8_CHAIN=str(chain))
    assert subprocess.run(cmd, env=env, timeout=30).returncode == 6
