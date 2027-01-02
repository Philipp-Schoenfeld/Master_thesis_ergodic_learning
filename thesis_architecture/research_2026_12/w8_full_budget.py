"""W8.3b full-budget runs: job list, resume resolution, progress and the cluster task table.

Plan: Kontext/2026-12-19_autonome_forschung/06_w8_plan.md section 4.5 (119 880 updates, seeds
42/43/44, VAL evaluation). The selection itself is frozen in decisions.md and written to a
selection file (default ``Kontext/.../w8/full_budget_selection.json``)::

    {"frozen": true, "frozen_at": "2026-12-28T10:00", "decision": "decisions.md, 28.12. ...",
     "seeds": [42, 43, 44],
     "candidates": [{"candidate": "BB0"}, {"candidate": "BB2"},
                    {"candidate": "CE1", "reference": "BB2"}, {"candidate": "BB3"}]}

Set "lr": 3e-5 only on winners of the registered rescue. All three seeds then use
the rescue wrapper and its separate output tree. The default is 1e-4.
If ``axis_summary.json`` says ``sys1_needed``, add "sys1_decision": "<decisions.md entry>".

A reduced selection (2-3 candidates) needs "amendment": "<decisions.md entry and review>". Optional
fields: "job_order": ["BB0-42", "CE4-42", ...] (every candidate-seed pair once, replaces the
seed-major order) and "cutoff": {"BB2": "2027-01-09T00:00:00+01:00"} (clock-only rule used by
``w8_confirm``: a candidate not fully trained by then enters the Holm family with p = 1).

This module lives outside the ``w8`` package on purpose: ``train_w8.code_files()`` hashes every
``w8/*.py`` into the run fingerprint, so a new file there would make every screening run
unresumable and the seed-42 full runs could no longer continue them.

Seed 42 continues the screening run ``<name>-s42`` when its fingerprint still matches the
current code and configuration (plan section 2). If the fingerprint differs (e.g. a reviewer fix
in ``w8/*.py`` after the screening), the full run starts fresh in ``<name>-s42-full``; the
differences are reported. Seeds 43/44 always run in ``<name>-s<seed>``.

Commands (run from ``thesis_architecture/``)::

    python -m research_2026_12.w8_full_budget plan     [--selection F] [--resolve]
    python -m research_2026_12.w8_full_budget status   [--selection F]
    python -m research_2026_12.w8_full_budget table    [--selection F] --verify_screen --out w8_full_table.tsv
    python -m research_2026_12.w8_full_budget codehash   (hash of all fingerprinted W8 sources)

``plan`` prints the ordered job list as JSON (used by ``runs/logs/w8_full_chain.ps1``); with
``--resolve`` the seed-42 run directory is resolved against the existing manifests. ``table``
writes the tab-separated task table for ``research_2026_12/sbatch_w8_full.bash`` (cluster option, never
submitted by the agents).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import pathlib
import statistics
import sys

_RESEARCH = pathlib.Path(__file__).resolve().parent
_THESIS = _RESEARCH.parent
for _p in (str(_THESIS), str(_RESEARCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research_2026_12.w8 import candidates as cands  # noqa: E402
from research_2026_12.w8 import data as w8data  # noqa: E402

FULL_UPDATES = 119880
SEEDS = (42, 43, 44)
SCREEN_SEED = 42
KONTEXT = w8data.REPO_ROOT / 'Kontext' / '2026-12-19_autonome_forschung'
DEFAULT_SELECTION = KONTEXT / 'w8' / 'full_budget_selection.json'
DEFAULT_OUT_ROOT = KONTEXT / 'runs' / 'w8'
# Pre-registered (decisions.md, W8.3b entry): primary weights of the full runs first.
EVAL_WEIGHTS = ('ema0.9999', 'raw', 'ema0.999')
MAX_CANDIDATES = 5   # BB0 + three by Q + at most one family-completing fourth (plan 4.4)
DEFAULT_LR = 1e-4
RESCUE_LR = 3e-5


class SelectionError(ValueError):
    pass


def load_selection(path) -> dict:
    path = pathlib.Path(path)
    if not path.is_file():
        raise SelectionError(f'no selection file {path}; the full-budget set is not frozen yet')
    sel = json.loads(path.read_text(encoding='utf-8'))
    validate_selection(sel)
    return sel


def validate_selection(sel: dict) -> None:
    if sel.get('frozen') is not True:
        raise SelectionError('selection is not marked "frozen": true')
    seeds = [int(s) for s in sel.get('seeds', SEEDS)]
    if sorted(seeds) != list(SEEDS):
        raise SelectionError(f'need seeds {SEEDS}, got {seeds}')
    entries = sel.get('candidates') or []
    names = [run_label(e) for e in entries]
    if len(set(names)) != len(names):
        raise SelectionError(f'duplicate candidates: {names}')
    if 'BB0' not in names:
        raise SelectionError('BB0 (current baseline) must always be in the full-budget set (plan 4.4)')
    least = 2 if sel.get('amendment') else 4
    if not least <= len(entries) <= MAX_CANDIDATES:
        raise SelectionError(f'expected {least}..{MAX_CANDIDATES} candidates, got {len(entries)}')
    order = sel.get('job_order')
    if order is not None and sorted(order) != sorted(f'{n}-{s}' for n in names for s in seeds):
        raise SelectionError('job_order must list every candidate-seed pair exactly once')
    for name, when in sel.get('cutoff', {}).items():
        if name not in names or name == 'BB0':
            raise SelectionError(f'cutoff for a candidate outside the comparison family: {name}')
        try:
            aware = dt.datetime.fromisoformat(when).tzinfo is not None
        except (TypeError, ValueError):
            aware = False
        if not aware:
            raise SelectionError(f'cutoff needs an ISO time with UTC offset: {when}')
    if len({e["reference"] for e in entries if e.get("reference")}) > 1:
        raise SelectionError("axis variants must share the frozen reference")
    for e in entries:
        if e['candidate'] == 'TR3a':
            raise SelectionError('TR3a is a seed replication, not a candidate')
        if e.get('lr', DEFAULT_LR) not in (DEFAULT_LR, RESCUE_LR):
            raise SelectionError(f'invalid learning rate in {e}')
        try:
            cands.resolve(e['candidate'], e.get('reference'))
        except (KeyError, ValueError) as err:
            raise SelectionError(f'invalid candidate entry {e}: {err}') from err


def verify_screen(sel, reference, summary):
    """Reconcile the frozen selection with both parts of the screening before launch."""
    ref = reference.get('reference')
    if (reference.get('frozen') is not True or ref not in cands.CANDIDATES
            or summary.get('reference') != ref or summary.get('status') != 'complete'
            or summary.get('missing') != [] or summary.get('rescue_missing') != []):
        raise SelectionError('missing or inconsistent screening results')
    if summary.get('sys1_needed') and not sel.get('sys1_decision'):
        raise SelectionError('SYS1 is due (plan section 1d): record its result as "sys1_decision" in the selection')
    replaced = set(reference['rescue_replaced']) | set(summary['rescue_replaced'])
    for entry in sel['candidates']:
        name = entry['candidate']
        if (entry.get('reference') or ref) != ref or name in summary['locked_missing']:
            raise SelectionError(f'wrong reference or locked candidate: {name}')
        if (entry.get('lr', DEFAULT_LR) == RESCUE_LR) != (name in replaced):
            raise SelectionError(f'selection learning rate disagrees with screening: {name}')


def run_label(entry: dict) -> str:
    """Run-name stem. Axis variants keep their own name (the reference is in the fingerprint)."""
    return entry['candidate']


def _name(entry, seed):
    return f'{run_label(entry)}-s{seed}' + ('-lr3e-5' if entry.get('lr') == RESCUE_LR else '')


def train_args(entry: dict, seed: int, run_name: str) -> list[str]:
    module = 'w8_rescue' if entry.get('lr') == RESCUE_LR else 'w8.train_w8'
    a = ['-m', 'research_2026_12.' + module, '--candidate', entry['candidate']]
    if entry.get('reference'):
        a += ['--reference', entry['reference']]
    return a + ['--seed', str(seed), '--max_updates', str(FULL_UPDATES), '--run_name', run_name]


def eval_args(run_dir: str) -> list[list[str]]:
    """VAL evaluation of a finished full run: the final snapshot with the full protocol for each
    weight set (primary first), then the reduced protocol over all raw snapshots (learning curve;
    rows already evaluated in the screening are skipped by eval_w8's resume).
    The final-snapshot evaluations get their own directories ``eval/VAL_full_<w>_final`` so the
    screening ``eval/VAL_full_raw/rows.csv`` (source of the screening Q) never mixes in u119880."""
    base = ['-m', 'research_2026_12.w8.eval_w8', '--run_dir', run_dir, '--shape_set', 'VAL']
    out = [base + ['--snapshots', str(FULL_UPDATES), '--weights', w, '--protocol', 'full',
                   '--out_dir', str(pathlib.Path(run_dir) / 'eval' / f'VAL_full_{w}_final')]
           for w in EVAL_WEIGHTS]
    out.append(base + ['--snapshots', 'all', '--weights', 'raw', '--protocol', 'reduced'])
    return out


def expected_identity(entry: dict, seed: int, run_name: str, out_root, extra=()) -> dict:
    """Identity block train_w8 would write for this job (no file is written). ``extra``: further
    train_w8 flags (tests use '--smoke')."""
    from fingerprint import build_identity
    from research_2026_12.w8 import train_w8
    args = train_w8.parse_args(train_args(entry, seed, run_name)[2:] + ['--out_root', str(out_root)]
                               + list(extra))
    if entry.get('lr') == RESCUE_LR:
        from research_2026_12 import w8_rescue
        recipe = w8_rescue.make_recipe(args)
    else:
        recipe = train_w8.make_recipe(args)
    if recipe.lr != entry.get('lr', DEFAULT_LR):
        raise SelectionError('training recipe differs from the frozen learning rate')
    sources = train_w8.code_files()
    if args.candidate == 'TR1':
        sources['family'] = w8data._RESEARCH / 'analyze_e27.py'
    return build_identity(train_w8.run_config(args, recipe), code_files=sources)


def resolve_seed42(entry: dict, out_root, identity_fn=expected_identity) -> dict:
    """Decide where the seed-42 full run lives: continue the screening run if compatible."""
    from fingerprint import diff_identity, fingerprint_of
    out_root = pathlib.Path(out_root)
    screen = _name(entry, SCREEN_SEED)
    man = out_root / screen / 'manifest.json'
    if not man.is_file():
        return dict(run_name=screen, mode='fresh', note='no screening run found')
    existing = json.loads(man.read_text(encoding='utf-8'))
    ident = identity_fn(entry, SCREEN_SEED, screen, out_root)
    if existing.get('fingerprint') == fingerprint_of(ident):
        return dict(run_name=screen, mode='continue_screening', note='fingerprint matches')
    diffs = diff_identity(existing.get('identity', {}), ident)
    return dict(run_name=f'{screen}-full', mode='fresh_after_mismatch',
                note='screening run fingerprint differs: ' + '; '.join(diffs[:6]))


def jobs(sel: dict, out_root=DEFAULT_OUT_ROOT, resolve: bool = False,
         identity_fn=expected_identity) -> list[dict]:
    """Seed-major order: every candidate gets one full seed before any gets a second, so partial
    results are always balanced across candidates; seed 42 first (cheapest, it resumes).
    A frozen ``job_order`` in the selection replaces this order."""
    out_root = pathlib.Path(out_root)
    seeds = sorted(int(s) for s in sel.get('seeds', SEEDS))
    seeds.remove(SCREEN_SEED)
    seeds.insert(0, SCREEN_SEED)
    out = []
    for seed in seeds:
        for e in sel['candidates']:
            root = out_root.with_name(out_root.name + '_rescue') if e.get('lr') == RESCUE_LR else out_root
            if seed == SCREEN_SEED:
                info = (resolve_seed42(e, root, identity_fn) if resolve else
                        dict(run_name=_name(e, seed), mode='unresolved', note=''))
            else:
                info = dict(run_name=_name(e, seed), mode='fresh', note='')
            run_dir = root / info['run_name']
            out.append(dict(candidate=e['candidate'], reference=e.get('reference'), seed=seed,
                            lr=e.get('lr', DEFAULT_LR),
                            run_name=info['run_name'], run_dir=str(run_dir), mode=info['mode'],
                            note=info['note'], train_args=train_args(e, seed, info['run_name']),
                            eval_args=eval_args(str(run_dir))))
    if sel.get('job_order'):
        out.sort(key=lambda j: sel['job_order'].index(f"{j['candidate']}-{j['seed']}"))
    return out


def trained_at(job):
    """Completion time of a finished training (final snapshot), None while it is unfinished."""
    root = pathlib.Path(job['run_dir'])
    log, snap = root / 'summaries.jsonl', root / 'snapshots' / f'u{FULL_UPDATES:06d}.pt'
    if not log.is_file() or not snap.is_file():
        return None
    last = json.loads([x for x in log.read_text(encoding='utf-8').splitlines() if x.strip()][-1])
    if (last.get('reason'), last.get('step'), last.get('candidate'), last.get('seed')) != (
            'done', FULL_UPDATES, job['candidate'], job['seed']):
        return None
    return dt.datetime.fromtimestamp(snap.stat().st_mtime, dt.timezone.utc)


def missed_cutoff(sel, job_list):
    """Candidates with a frozen cutoff that lack a finished seed at that time (clock-only rule)."""
    late = []
    for name, when in sel.get('cutoff', {}).items():
        times = [trained_at(j) for j in job_list if j['candidate'] == name]
        if len(times) != len(SEEDS) or any(t is None or t > dt.datetime.fromisoformat(when) for t in times):
            late.append(name)
    return late


def run_progress(run_dir) -> dict:
    """Committed updates (last train_log step), final snapshot and evaluated weight sets."""
    run_dir = pathlib.Path(run_dir)
    step = 0
    log = run_dir / 'train_log.jsonl'
    if log.is_file():
        with log.open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    step = max(step, int(json.loads(line)['step']))
    final = (run_dir / 'snapshots' / f'u{FULL_UPDATES:06d}.pt').is_file()
    evals = sorted(p.name for p in (run_dir / 'eval').glob('VAL_*') if (p / 'rows.csv').is_file()) \
        if (run_dir / 'eval').is_dir() else []
    return dict(step=step, fraction=step / FULL_UPDATES, final_snapshot=final, evals=evals)


def aggregate_seeds(rows, column='q_e_arc_it200', snapshot=FULL_UPDATES, seeds=SEEDS) -> tuple:
    """Pre-registered full-budget Q (decisions.md, W8.3b): per (candidate, weights, shape) the
    arithmetic mean over the seeds at the final snapshot, A/greek_upper_0 merged into one unit
    (eval_w8.unit_of), Q_full = median over units. Shapes missing a seed are reported and left
    out, never averaged over fewer seeds. Returns (summary dict, per-unit rows for paired tests)."""
    from research_2026_12.w8.eval_w8 import unit_of
    per = {}
    for r in rows:
        if int(r['snapshot']) != snapshot or r.get(column, '') in ('', None):
            continue
        seed = int(r['run'].split('-s')[1].split('-')[0])
        key = (r['candidate'], r['weights'], r['shape_set'])
        cell = per.setdefault(key, {}).setdefault(r['shape'], {})
        if seed in cell:
            raise ValueError(f"duplicate row {key} {r['shape']} seed {seed}")
        cell[seed] = float(r[column])
        if not math.isfinite(cell[seed]) or cell[seed] <= 0:
            raise ValueError(f"invalid {column} in {key}")
    summary, unit_rows = {}, []
    for key, shapes in sorted(per.items()):
        units, incomplete = {}, []
        for shape, by_seed in shapes.items():
            if not all(s in by_seed for s in seeds):
                incomplete.append(shape)
                continue
            units.setdefault(unit_of(shape), []).append(statistics.fmean(by_seed[s] for s in seeds))
        vals = {u: statistics.fmean(v) for u, v in units.items()}
        for u, v in sorted(vals.items()):
            unit_rows.append(dict(candidate=key[0], weights=key[1], shape_set=key[2], unit=u,
                                  column=column, value=v))
        summary['|'.join(key)] = dict(q_full=statistics.median(vals.values()) if vals else float('nan'),
                                      n_units=len(vals), incomplete=sorted(incomplete), column=column)
    return summary, unit_rows


def validate_panel(panel, job, weights, expected, shape_set='VAL', *, step=FULL_UPDATES, reduced=False):
    """Reject missing targets, smoke results and foreign runs before pooling seeds."""
    if len(panel) != len(expected) or {r['shape'] for r in panel} != expected:
        raise ValueError(f"incomplete {shape_set} panel for {job['run_name']}")
    # Direct predictors use one pass. GF2's shorter sensitivity runs cannot replace the main panel.
    sample_steps = '1' if job['candidate'] in ('GF3', 'GF4', 'GF5') else '16'
    for r in panel:
        if (r['candidate'] != job['candidate'] or r['run'] != job['run_name']
                or r['weights'] != weights or r['shape_set'] != shape_set
                or int(r['snapshot']) != step or r.get('sample_steps') != sample_steps
                or (r.get('early_iters'), r.get('final_iters')) != ('25', '25' if reduced else '200')
                or (r.get('reference') or None) != job['reference']):
            raise ValueError(f"unexpected evaluation row for {job['run_name']}")
        cols = ('q_e_arc_it25', 'qp_e_par_it25')
        for col in (cols if reduced else cols + ('q_e_arc_it200', 'qp_e_par_it200')):
            if not r.get(col) or not math.isfinite(float(r[col])) or float(r[col]) <= 0:
                raise ValueError(f"missing or invalid {col} for {job['run_name']}")


def check_outputs(job, expected):
    """An evaluator can succeed with a missing intermediate snapshot. Require all 17 panels."""
    from research_2026_12.w8.trainer import Recipe
    root = pathlib.Path(job['run_dir'])
    for weights in EVAL_WEIGHTS:
        path = root / 'eval' / f'VAL_full_{weights}_final' / 'rows.csv'
        with path.open(encoding='utf-8', newline='') as f:
            validate_panel(list(csv.DictReader(f)), job, weights, expected)
    with (root / 'eval' / 'VAL_reduced_raw' / 'rows.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    for step in Recipe().milestones:
        if not (root / 'snapshots' / f'u{step:06d}.pt').is_file():
            raise ValueError(f'missing snapshot {step} for {root}')
        panel = [r for r in rows if int(r['snapshot']) == step]
        validate_panel(panel, job, 'raw', expected, step=step, reduced=True)


def check_existing(job):
    """Do not skip an already finished run from another recipe or code revision."""
    from fingerprint import fingerprint_of
    root = pathlib.Path(job['run_dir'])
    if not root.exists():
        return
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    identity = expected_identity(job, job['seed'], job['run_name'], root.parent)
    if manifest.get('identity') != identity or manifest.get('fingerprint') != fingerprint_of(identity):
        raise SelectionError(f'incompatible full-budget run: {root}')


def code_hash() -> str:
    """SHA-256 over every source file that enters a W8 training or evaluation fingerprint
    (train_w8.code_files, eval_w8.code_files, analyze_e27.py for TR1).

    Any edit to one of them makes every unfinished run unresumable (IncompatibleResumeError) and
    would mix code versions across the seeds of one candidate. The full-budget chain records this
    hash once and stops before the next training/evaluation call when it changes (review #49 F1)."""
    import hashlib
    from fingerprint import file_sha256
    from research_2026_12.w8 import eval_w8, train_w8
    files = dict(train_w8.code_files())
    files.update({f'eval:{k}': v for k, v in eval_w8.code_files().items()})
    files['family'] = w8data._RESEARCH / 'analyze_e27.py'
    lines = [f'{k}={file_sha256(v)}' for k, v in sorted(files.items())]
    return hashlib.sha256('\n'.join(lines).encode('utf-8')).hexdigest()


def write_table(job_list: list[dict], path) -> None:
    """Tab-separated task table for the SLURM array (one line per job, index = array task id).
    Columns: index, candidate, reference ('-' if none), seed, run_name (includes rescue suffix)."""
    lines = ['\t'.join(['index', 'candidate', 'reference', 'seed', 'run_name'])]
    for i, j in enumerate(job_list):
        lines.append('\t'.join([str(i), j['candidate'], j['reference'] or '-', str(j['seed']),
                                j['run_name']]))
    pathlib.Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='W8.3b full-budget job list, status and cluster table.')
    ap.add_argument('command', choices=['plan', 'status', 'table', 'aggregate', 'check', 'codehash'])
    ap.add_argument('--verify_screen', action='store_true', help='require completed screening and matching rates')
    ap.add_argument('--selection', type=pathlib.Path, default=DEFAULT_SELECTION)
    ap.add_argument('--out_root', type=pathlib.Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument('--resolve', action='store_true',
                    help='plan: resolve the seed-42 run dir against existing screening manifests')
    ap.add_argument('--out', type=pathlib.Path,
                    help='table: output TSV path; aggregate: per-unit CSV path (optional)')
    ap.add_argument('--weights', default='ema0.9999', help='aggregate: weight set (primary ema0.9999)')
    ap.add_argument('--skip', action='append', default=[], metavar='CANDIDATE',
                    help='aggregate/check: leave out an unfinished candidate of the selection (repeatable)')
    args = ap.parse_args(argv)
    if args.command == 'codehash':     # needs no selection
        print(code_hash())
        return 0
    try:
        sel = load_selection(args.selection)
        if args.verify_screen:
            def read(name):
                return json.loads((args.selection.parent / name).read_text(encoding='utf-8'))
            verify_screen(sel, read('axis_reference.json'), read('axis_summary.json'))
    except (SelectionError, OSError, KeyError) as err:
        print(json.dumps(dict(error=str(err))))
        return 3
    if args.command == 'plan':
        planned = jobs(sel, args.out_root, resolve=args.resolve)
        if args.verify_screen:
            try:
                for job in planned:
                    check_existing(job)
            except (SelectionError, OSError, KeyError) as err:
                print(json.dumps(dict(error=str(err))))
                return 3
        print(json.dumps(planned))
    elif args.command == 'status':
        rows = [dict(run_name=j['run_name'], seed=j['seed'], **run_progress(j['run_dir']))
                for j in jobs(sel, args.out_root, resolve=True)]
        print(json.dumps(rows, indent=1))
    elif args.command in ('aggregate', 'check'):
        from research_2026_12.w8.eval_w8 import load_shapes
        expected = {name for name, _ in load_shapes('VAL', 25)}
        if len(expected) != 25:
            raise ValueError('VAL must contain 25 distinct shape names')
        if set(args.skip) - {run_label(e) for e in sel['candidates']}:
            ap.error('--skip names a candidate outside the selection')
        rows = []
        for j in jobs(sel, args.out_root, resolve=True):
            if j['candidate'] in args.skip:
                continue
            if args.command == 'check':
                check_outputs(j, expected)
                continue
            p = pathlib.Path(j['run_dir']) / 'eval' / f'VAL_full_{args.weights}_final' / 'rows.csv'
            if not p.is_file():
                ap.error(f'missing final evaluation: {p}')
            with p.open(encoding='utf-8', newline='') as fh:
                panel = list(csv.DictReader(fh))
            validate_panel(panel, j, args.weights, expected)
            rows.extend(panel)
        if args.command == 'check':
            return 0
        seeds = tuple(sorted(int(s) for s in sel.get('seeds', SEEDS)))
        out, unit_rows = {}, []
        for col in ('q_e_arc_it200', 'qp_e_par_it200', 'q_e_arc_it25', 'qp_e_par_it25'):
            s, u = aggregate_seeds(rows, col, seeds=seeds)
            out[col] = s
            unit_rows += u
        if args.out is not None and unit_rows:
            with args.out.open('w', encoding='utf-8', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=list(unit_rows[0]))
                w.writeheader()
                w.writerows(unit_rows)
        print(json.dumps(out, indent=1))
    else:
        if args.out is None:
            ap.error('table needs --out')
        # The cluster continues no local screening run unless it was synced; names are resolved
        # locally so a synced compatible run is continued and a mismatch gets its own directory.
        write_table(jobs(sel, args.out_root, resolve=True), args.out)
        print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
