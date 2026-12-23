"""W8.3a axis screening on the reference backbone R (06_w8_plan.md sections 1b-1d and 4.2-4.3).

Commands (run from ``thesis_architecture/``)::

    python -m research_2026_12.w8_axis freeze  --decision "decisions.md, 23.12. ..."
    python -m research_2026_12.w8_axis plan    [--include_tr1]
    python -m research_2026_12.w8_axis compare --out_dir ../Kontext/2026-12-19_autonome_forschung/w8/axis

``freeze`` applies the registered rule of ``w8_screen_summary.select`` (smallest Q, ties within 5 % decided by
warm inference time) and writes ``w8/axis_reference.json``. It refuses while a backbone panel is incomplete or a
triggered rescue run (section 8: more than 50 % behind R after 3996 updates) is missing, and it never overwrites
a different frozen reference. A rescue run replaces the original in the ranking if its Q is smaller.

``plan`` prints the ordered job list for ``runs/logs/w8_axis_chain.ps1`` as JSON. TR3a is a no-op in this fp32
recipe and therefore runs with seed 43 as the seed replication of R (review #48); it is never a candidate.
TR1 is locked until its independent verification and needs ``--include_tr1``.

`check` verifies the training manifests, screening panels and six few-step panels after the chain.
`compare` writes the paired ratio of every finished axis variant to R and the components of SYS1: variants whose
bootstrap CI upper bound on Q lies below 1, at most one per axis (smallest paired ratio, decisions.md 23.12.2026).

This module lives outside the ``w8`` package because ``train_w8.code_files()`` hashes every file in there.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from research_2026_12 import w8_screen_summary as summ  # noqa: E402

KONTEXT = HERE.parents[1] / 'Kontext' / '2026-12-19_autonome_forschung'
RUNS = KONTEXT / 'runs' / 'w8'
RESCUE_RUNS = KONTEXT / 'runs' / 'w8_rescue'
REFERENCE_FILE = KONTEXT / 'w8' / 'axis_reference.json'
UPDATES = 13320
SCREEN_STEPS = (1998, 3996, 6660, *summ.eval_w8.LATE_SNAPSHOTS)
RESCUE_SNAPSHOT, RESCUE_FACTOR, RESCUE_COL = 3996, 1.5, 'q_e_arc_it25'
# TR3a first: it gives the noise floor against which every one-seed difference is read.
ORDER = ('TR3a', 'CE1', 'CE5', 'CE3', 'CE2', 'CE4', 'GF4', 'GF3', 'GF1', 'GF2', 'GF5', 'TR3b', 'TR2')
LOCKED = ('TR1',)
SEEDS = {'TR3a': 43}
FEW_STEPS = (1, 2, 4)


class AxisError(ValueError):
    pass


def rescue_triggers(curve_rows: list, reference: str) -> dict:
    """Backbones/variants more than 50 % behind ``reference`` at 3996 updates: name -> ratio of medians."""
    at = {r['candidate']: float(r[RESCUE_COL]) for r in curve_rows
          if int(r['snapshot']) == RESCUE_SNAPSHOT and r[RESCUE_COL] != ''}
    if reference not in at:
        raise AxisError(f'no reduced-protocol value of {reference} at {RESCUE_SNAPSHOT} updates')
    return {c: v / at[reference] for c, v in at.items() if v / at[reference] > RESCUE_FACTOR}


def load_rescues(rescue_dir: pathlib.Path) -> dict:
    out = {}
    for d in sorted(pathlib.Path(rescue_dir).glob('*-s42-lr3e-5')):
        path = d / 'eval' / 'VAL_full_raw' / 'rows.csv'
        if path.is_file():
            rows = summ.read_rows(path)
            if summ.complete(rows):
                name = d.name.split('-s42')[0]
                red = d / 'eval' / 'VAL_reduced_raw' / 'rows.csv'
                if red.is_file():
                    out[name] = dict(dir=d, full=rows, reduced=summ.read_rows(red), train=summ.train_info(d))
    return out


def _check_rows(rows, candidate, run_name, steps=None):
    steps = str(steps or (1 if candidate in ('GF3', 'GF4', 'GF5') else 16))
    if any((r['candidate'], r['run'], r['shape_set'], r['weights'], r.get('sample_steps')) !=
           (candidate, run_name, 'VAL', 'raw', steps) for r in rows):
        raise AxisError(f'wrong screening run, protocol or step count for {run_name}')


def _check_screen(run, candidate, shapes, *, rescue=False):
    """Validate training identity and the complete learning curve before ranking a run."""
    seed = SEEDS.get(candidate, 42)
    name = f'{candidate}-s{seed}' + ('-lr3e-5' if rescue else '')
    actual, recipe = summ.eval_w8.run_candidate(run['dir'])
    ref = recipe.get('extra', {}).get('reference')
    if (actual != candidate or recipe['seed'] != seed or recipe['lr'] != (3e-5 if rescue else 1e-4)
            or any((r.get('reference') or None) != ref for r in run['full'] + run['reduced'])):
        raise AxisError(f'inconsistent training manifest for {name}')
    _check_rows(run['full'], candidate, name)
    if not summ.complete(run['full']) or {r['shape'] for r in run['full']} != shapes:
        raise AxisError(f'unpaired VAL panel for {candidate}')
    for step in SCREEN_STEPS:
        rows = [r for r in run['reduced'] if int(r['snapshot']) == step]
        _check_rows(rows, candidate, name)
        if (len(rows) != 25 or {r['shape'] for r in rows} != shapes
                or any(r['early_iters'] != '25' or r['final_iters'] != '25'
                       or any(not r.get(k) or not 0 < float(r[k]) < math.inf for k in summ.CURVE_COLS)
                       for r in rows)):
            label = 'rescue snapshot' if step == RESCUE_SNAPSHOT else 'curve snapshot'
            raise AxisError(f'incomplete or invalid {label} {step} for {candidate}')


def choose_reference(runs: dict, rescues: dict, expected=summ.BACKBONES, n_boot: int = 10_000) -> dict:
    runs = {c: r for c, r in runs.items() if c in summ.BACKBONES}
    missing = [c for c in expected if c not in runs or not summ.complete(runs[c]['full'])
               or not any(int(r['snapshot']) == RESCUE_SNAPSHOT for r in runs[c]['reduced'])]
    if missing:
        raise AxisError(f'backbone screening incomplete: {missing}')
    shapes = {r['shape'] for r in runs[expected[0]]['full']}
    for c, run in runs.items():
        _check_screen(run, c, shapes)
        if not 0 < float(run['train'].get('infer_ms_median', 0)) < math.inf:
            raise AxisError(f'missing warm inference time for {c}')
    curve_rows = summ.curves(runs)

    def rank(pool):
        tab = summ.table(pool, n_boot)
        return summ.select(tab, pool, expected, n_boot)['R'], {r['candidate']: r[summ.Q_COL] for r in tab}

    provisional, q_original = rank(runs)
    triggered = rescue_triggers(curve_rows, provisional)
    if missing := sorted(set(triggered) - set(rescues)):
        raise AxisError(f'registered rescue run (lr 3e-5) missing for {missing}: {triggered}')
    merged, replaced = dict(runs), []
    # A better rescue may narrow the 5% tie set and change R. Check newly triggered runs too.
    checked = set()
    ref, q = provisional, q_original
    while pending := sorted(triggered.keys() - checked):
        for c in pending:
            if c not in rescues:
                raise AxisError(f'registered rescue run (lr 3e-5) missing for {c} against R = {ref}')
            _check_screen(rescues[c], c, shapes, rescue=True)
            if not 0 < float(rescues[c]['train'].get('infer_ms_median', 0)) < math.inf:
                raise AxisError(f'incomplete rescue for {c}')
            if summ.table({c: rescues[c]}, n_boot)[0][summ.Q_COL] < q_original[c]:
                merged[c] = rescues[c]
                replaced.append(c)
            checked.add(c)
        ref, q = rank(merged)
        if ref in replaced:
            raise AxisError(f'R = {ref} comes from a rescue run; the axis runs would need lr 3e-5 (not implemented)')
        triggered.update(rescue_triggers(curve_rows, ref))
    return dict(reference=ref, q=q, rescue_triggers=triggered, rescue_replaced=replaced)


def load_reference(path) -> str:
    path = pathlib.Path(path)
    if not path.is_file():
        raise AxisError(f'no frozen reference {path}')
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('frozen') is not True or data.get('reference') not in summ.BACKBONES:
        raise AxisError(f'{path} holds no frozen backbone')
    return data['reference']


def freeze(choice: dict, path, decision: str) -> None:
    path = pathlib.Path(path)
    if path.exists():
        old = load_reference(path)
        if old != choice['reference']:
            raise AxisError(f'{path} already froze {old}, the rule now gives {choice["reference"]}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(frozen=True, frozen_at=time.strftime('%Y-%m-%dT%H:%M:%S'), decision=decision,
                                    rule='06_w8_plan.md 4.2', **choice), indent=1), encoding='utf-8')


def _eval(run_dir, *extra) -> list:
    return ['-m', 'research_2026_12.w8.eval_w8', '--run_dir', str(run_dir), '--shape_set', 'VAL', *extra]


def few_step_evals(run_dir, reference=False) -> list:
    """Extra evaluations of the last snapshot with 1, 2 and 4 steps (never used for selection)."""
    prefix = ['-m', 'research_2026_12.w8_axis', 'eval_w8_reference'] if reference else _eval(run_dir)[:2]
    return [prefix + ['--run_dir', str(run_dir), '--shape_set', 'VAL', '--snapshots', str(UPDATES),
                      '--protocol', 'full', '--steps', str(s)] for s in FEW_STEPS]


def eval_w8_reference(argv):
    """Run the unchanged evaluator with a process-local default step budget for the CFM control."""
    from research_2026_12.w8 import eval_w8

    args = eval_w8.parse_args(argv)
    candidate, recipe = eval_w8.run_candidate(args.run_dir)
    if (candidate not in summ.BACKBONES or recipe['seed'] != 42 or args.steps not in FEW_STEPS
            or args.snapshots != str(UPDATES) or args.weights != 'raw' or args.shape_set != 'VAL'
            or args.protocol != 'full' or args.out_dir is not None or args.smoke
            or args.refine_iters != 200 or args.n_shapes != 25):
        raise AxisError('expected the seed-42 backbone at 13320, full VAL, 1/2/4 steps')
    args.out_dir = args.run_dir / 'eval' / f'VAL_full_raw_steps{args.steps}'
    # eval_w8 only accepts non-default budgets for GF2. Keep the actual backbone identity,
    # include this adapter in the fingerprint, and never write to VAL_full_raw.
    steps, files = eval_w8.STEPS, eval_w8.code_files
    try:
        eval_w8.STEPS = args.steps
        eval_w8.code_files = lambda: {**files(), 'w8_axis.py': pathlib.Path(__file__)}
        print(eval_w8.evaluate(args))
    finally:
        eval_w8.STEPS, eval_w8.code_files = steps, files
    return 0


def jobs(reference: str, include_tr1: bool = False, out_root=RUNS) -> list:
    out = []
    for cand in ORDER + (LOCKED if include_tr1 else ()):
        seed = SEEDS.get(cand, 42)
        name = f'{cand}-s{seed}'
        run_dir = pathlib.Path(out_root) / name
        evals = [_eval(run_dir, '--snapshots', 'late', '--protocol', 'full'),
                 _eval(run_dir, '--snapshots', 'all', '--protocol', 'reduced')]
        if cand == 'GF2':   # few-step family: the same step counts for R make the comparison fair
            evals += few_step_evals(run_dir) + few_step_evals(pathlib.Path(out_root) / f'{reference}-s42', True)
        out.append(dict(candidate=cand, reference=reference, seed=seed, run_name=name, run_dir=str(run_dir),
                        train_args=['-m', 'research_2026_12.w8.train_w8', '--candidate', cand, '--reference',
                                    reference, '--seed', str(seed)],
                        eval_args=evals))
    return out


def check_outputs(root, reference, include_tr1=False):
    """An evaluator can exit successfully with missing snapshots. Require all planned outputs."""
    runs = summ.load_runs(root, 42)
    runs.update({k: v for k, v in summ.load_runs(root, 43).items() if k in SEEDS})
    shapes = {name for name, _ in summ.eval_w8.load_shapes('VAL', 25)}
    for c in (reference, *ORDER, *(LOCKED if include_tr1 else ())):
        if c not in runs:
            raise AxisError(f'missing run: {c}')
        run = runs[c]
        _check_screen(run, c, shapes)
        if c != reference and any(r['reference'] != reference for r in run['full']):
            raise AxisError(f'{c} was not trained on {reference}')
        if c not in (reference, 'GF2'):
            continue
        last = {r['shape']: r['snapshot_sha16'] for r in run['full'] if int(r['snapshot']) == UPDATES}
        for steps in FEW_STEPS:
            path = run['dir'] / 'eval' / f'VAL_full_raw_steps{steps}' / 'rows.csv'
            rows = summ.read_rows(path) if path.is_file() else []
            _check_rows(rows, c, run['dir'].name, steps)
            if (len(rows) != 25 or {r['shape'] for r in rows} != shapes
                    or any(int(r['snapshot']) != UPDATES or r['snapshot_sha16'] != last[r['shape']]
                           or r['reference'] != run['full'][0]['reference']
                           or (r['early_iters'], r['final_iters']) != ('25', '200')
                           or any(not r.get(k) or not 0 < float(r[k]) < math.inf for k in summ.Q_COLS)
                           for r in rows)):
                raise AxisError(f'missing or incompatible few-step panel: {path}')


def compare(runs: dict, seed_replication: dict | None, reference: str, n_boot: int = 10_000,
            *, include_tr1=False, rescues=None) -> dict:
    """Paired per-unit ratios to R (Q and Q_param) and the SYS1 components."""
    if reference not in runs or not summ.complete(runs[reference]['full']):
        raise AxisError(f'incomplete panel of the reference {reference}')
    eligible = ORDER + (LOCKED if include_tr1 else ())
    pool = {c: r for c, r in runs.items() if c in eligible and c not in SEEDS}
    if seed_replication is not None:
        pool['TR3a'] = seed_replication
    shapes = {r['shape'] for r in runs[reference]['full']}
    _check_screen(runs[reference], reference, shapes)
    for cand, run in pool.items():
        if summ.complete(run['full']):
            _check_screen(run, cand, shapes)
            if {r.get('reference') for r in run['reduced'] + run['full']} != {reference}:
                raise AxisError(f'{cand} was trained on a different reference than {reference}')
    screened = {c: r for c, r in pool.items() if c not in SEEDS and summ.complete(r['full'])}
    triggered = rescue_triggers(summ.curves({reference: runs[reference], **screened}), reference)
    rescues = rescues or {}
    replaced = []
    for c in triggered.keys() & rescues.keys():
        retry = rescues[c]
        _check_screen(retry, c, shapes, rescue=True)
        if {r.get('reference') for r in retry['full']} != {reference}:
            raise AxisError(f'unpaired rescue for {c}')
        if summ.table({c: retry}, n_boot)[0][summ.Q_COL] < summ.table({c: pool[c]}, n_boot)[0][summ.Q_COL]:
            pool[c] = retry
            replaced.append(c)
    base = {c: summ.unit_values(runs[reference]['full'], c) for c in summ.Q_COLS[:2]}
    rows, incomplete = [], []
    for cand, run in sorted(pool.items()):
        if not summ.complete(run['full']):
            incomplete.append(cand)
            continue
        found = {r.get('reference') for r in run['full']}
        if found != {reference}:
            raise AxisError(f'{cand} was trained on {found}, not on {reference}')
        row = dict(candidate=cand, axis=summ.family(cand)[:2], reference=reference,
                   role='seed replication of R' if cand in SEEDS else 'candidate')
        for col, tag in zip(summ.Q_COLS[:2], ('q', 'qp')):
            pr = summ.paired_ratio(summ.unit_values(run['full'], col), base[col], n_boot)
            row.update({f'{tag}_ratio': pr['ratio'], f'{tag}_lo': pr['lo'], f'{tag}_hi': pr['hi'],
                        f'{tag}_p_wilcoxon': pr['p'], f'{tag}_wins': pr['wins'], 'n_units': pr['n']})
        rows.append(row)
    winners = {}
    for r in sorted(rows, key=lambda r: r['q_ratio']):
        if r['role'] == 'candidate' and r['q_hi'] < 1:
            winners.setdefault(r['axis'], r['candidate'])
    # Apply the exclusions in variants.adapt and data.make_batch in increasing ratio order.
    kept, excluded = [], []
    for c in winners.values():
        combo = set(kept + [c])
        dense = bool(combo & {'CE2', 'CE3', 'CE4'})
        conflict = (('GF2' in combo and any(x.startswith('CE') for x in combo))
                    or (any(x.startswith('GF') for x in combo) and (dense or 'TR2' in combo))
                    or (dense and 'TR1' in combo))
        (excluded if conflict else kept).append(c)
    expected = [c for c in eligible if c not in pool or c in incomplete]
    pending = sorted(triggered.keys() - rescues.keys())
    return dict(rows=rows, summary=dict(
        reference=reference, sys1_components=sorted(kept), sys1_needed=len(kept) > 1,
        sys1_excluded=excluded, rescue_triggers=triggered, rescue_missing=pending, rescue_replaced=sorted(replaced),
        missing=expected, locked_missing=[] if include_tr1 else list(LOCKED),
        status='provisional' if expected or pending else 'complete'))


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == 'eval_w8_reference':
        return eval_w8_reference(argv[1:])
    ap = argparse.ArgumentParser(description='W8 axis screening: freeze R, job list, comparison with R.')
    ap.add_argument('command', choices=['freeze', 'plan', 'check', 'compare'])
    ap.add_argument('--runs_dir', type=pathlib.Path, default=RUNS)
    ap.add_argument('--rescue_dir', type=pathlib.Path, default=RESCUE_RUNS)
    ap.add_argument('--reference_file', type=pathlib.Path, default=REFERENCE_FILE)
    ap.add_argument('--decision', default='', help='freeze: pointer to the decisions.md entry (required)')
    ap.add_argument('--include_tr1', action='store_true', help='plan/compare: TR1 was released by an independent review')
    ap.add_argument('--out_dir', type=pathlib.Path, help='compare: folder for axis_vs_R.csv and axis_summary.json')
    ap.add_argument('--n_boot', type=int, default=10_000)
    args = ap.parse_args(argv)
    try:
        if args.command == 'freeze':
            if not args.decision:
                ap.error('freeze needs --decision')
            choice = choose_reference(summ.load_runs(args.runs_dir, 42), load_rescues(args.rescue_dir),
                                      n_boot=args.n_boot)
            freeze(choice, args.reference_file, args.decision)
            print(json.dumps(choice, indent=1))
            return 0
        reference = load_reference(args.reference_file)
        if args.command == 'plan':
            print(json.dumps(jobs(reference, args.include_tr1, args.runs_dir)))
            return 0
        if args.command == 'check':
            check_outputs(args.runs_dir, reference, args.include_tr1)
            return 0
        if args.out_dir is None:
            ap.error('compare needs --out_dir')
        res = compare(summ.load_runs(args.runs_dir, 42), summ.load_runs(args.runs_dir, 43).get('TR3a'), reference,
                      args.n_boot, include_tr1=args.include_tr1, rescues=load_rescues(args.rescue_dir))
    except AxisError as err:
        print(json.dumps(dict(error=str(err))))
        return 3
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summ.write_csv(args.out_dir / 'axis_vs_R.csv', res['rows'])
    (args.out_dir / 'axis_summary.json').write_text(json.dumps(res['summary'], indent=1), encoding='utf-8')
    print(json.dumps(res['summary'], indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
