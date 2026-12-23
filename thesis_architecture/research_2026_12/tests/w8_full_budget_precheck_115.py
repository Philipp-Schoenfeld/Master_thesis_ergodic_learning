"""Author's CPU integration check using the local BB7 rescue as a *hypothetical* winner.

Run explicitly with pytest. Only tmp_path receives synthetic selections and panels.
The trainer is intercepted before it can open a run, and Bash is used in dry-run mode only.
"""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ARCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ARCH))
from research_2026_12 import w8_full_budget as fb, w8_rescue
from research_2026_12.w8 import eval_w8 as ev, train_w8
from fingerprint import file_sha256


def test_bb7_route(tmp_path, monkeypatch):
    selection = dict(frozen=True, seeds=[42, 43, 44], candidates=[
        dict(candidate='BB0'), dict(candidate='BB2'), dict(candidate='BB7', lr=3e-5),
        dict(candidate='CE1', reference='BB2', lr=3e-5)])
    reference = dict(frozen=True, reference='BB2', rescue_replaced=['BB7'])
    comparison = dict(reference='BB2', status='complete', missing=[], rescue_missing=[],
                      locked_missing=['TR1'], rescue_replaced=['CE1'])
    for name, data in [('sel', selection), ('axis_reference', reference), ('axis_summary', comparison)]:
        (tmp_path / (name + '.json')).write_text(json.dumps(data), encoding='utf-8')
    table = tmp_path / 'jobs.tsv'
    assert fb.main(['table', '--selection', str(tmp_path / 'sel.json'), '--verify_screen',
                    '--out', str(table)]) == 0
    jobs = fb.jobs(selection, resolve=True)
    assert jobs[2]['mode'] == 'continue_screening'
    fb.check_existing(jobs[2])
    bash = Path(os.environ['LOCALAPPDATA']) / 'Programs/Git/usr/bin/bash.exe'
    script = ARCH / 'research_2026_12/sbatch_w8_full.bash'

    def intercept(argv):
        args = train_w8.parse_args(argv)
        return args.out_root / args.run_name, train_w8.make_recipe(args)

    monkeypatch.setattr(train_w8, 'main', intercept)
    for i, job in enumerate(jobs):
        if job['candidate'] not in ('BB7', 'CE1'):
            assert job['lr'] == 1e-4
            continue
        path, recipe = w8_rescue.main(job['train_args'][2:])
        seed = 42 + i // 4
        name = f"{job['candidate']}-s{seed}-lr3e-5"
        assert recipe.seed == seed and recipe.lr == 3e-5 and recipe.max_updates == 119880
        assert path == Path(job['run_dir']) == fb.KONTEXT / 'runs/w8_rescue' / name
        assert all(ev.parse_args(a[2:]).run_dir == path for a in job['eval_args'])
        result = subprocess.run([bash, script.as_posix(), table.as_posix()], cwd=ARCH, timeout=30,
                                env=dict(os.environ, DRY_RUN='1', SLURM_ARRAY_TASK_ID=str(i)),
                                capture_output=True, text=True, check=True)
        assert 'research_2026_12.w8_rescue --candidate ' + job['candidate'] in result.stdout
        assert result.stdout.count(f'--run_dir ../Kontext/{fb.KONTEXT.name}/runs/w8_rescue/{name} ') == 4
        assert 'srun' not in result.stdout


def test_bb7_eval_schema(tmp_path):
    name = 'BB7-s42-lr3e-5'
    source = fb.KONTEXT / 'runs/w8_rescue' / name
    root = tmp_path / name
    (root / 'snapshots').mkdir(parents=True)
    job = dict(run_dir=str(root), run_name=name, candidate='BB7', reference=None)
    expected = {key for key, _ in ev.load_shapes('VAL', 25)}
    assert len(expected) == 25
    milestones = train_w8.Recipe().milestones
    assert len(milestones) == 14 and milestones[-1] == 119880
    for step in milestones:
        (root / 'snapshots' / f'u{step:06d}.pt').touch()

    for protocol, steps in [('reduced', milestones[:6]), ('full', ev.LATE_SNAPSHOTS)]:
        path = source / 'eval' / f'VAL_{protocol}_raw' / 'rows.csv'
        ev._done_keys(path)
        with path.open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 25 * len(steps)
        for step in steps:
            panel = [r for r in rows if int(r['snapshot']) == step]
            fb.validate_panel(panel, job, 'raw', expected, step=step, reduced=protocol == 'reduced')
            digest = file_sha256(source / 'snapshots' / f'u{step:06d}.pt')[:16]
            assert {r['snapshot_sha16'] for r in panel} == {digest}
        # Replay the last real CSV schema and values under synthetic snapshot/weight labels.
        template = [r for r in rows if int(r['snapshot']) == steps[-1]]
        for weight in (fb.EVAL_WEIGHTS if protocol == 'full' else ['raw']):
            tag = f'VAL_full_{weight}_final' if protocol == 'full' else 'VAL_reduced_raw'
            target = root / 'eval' / tag / 'rows.csv'
            target.parent.mkdir(parents=True)
            with target.open('w', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=ev.FIELDS)
                writer.writeheader()
                for step in (milestones if protocol == 'reduced' else [119880]):
                    writer.writerows(dict(r, snapshot=step, weights=weight) for r in template)
            assert len(ev._done_keys(target)) == (350 if protocol == 'reduced' else 25)
    fb.check_outputs(job, expected)
