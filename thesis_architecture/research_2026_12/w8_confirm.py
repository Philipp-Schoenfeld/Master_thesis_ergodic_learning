"""Paired W8 CONF25 confirmation on the frozen full-budget selection (plan 4.6).

The Holm family always covers every selected candidate against BB0. A candidate that missed its
frozen cutoff enters with p = 1 and is not evaluated (decisions.md 02.01.2027, review M1/M2)."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import stats, w8_full_budget as full

WEIGHT = full.EVAL_WEIGHTS[0]
Q = 'q_e_arc_it200'
METRICS = (Q, 'qp_e_par_it200', 'q_e_arc_it25', 'qp_e_par_it25')
FROZEN = ('dit630', 'old500', 'selfsup')


def read_panel(job, grids):
    from .w8 import eval_w8 as ev
    root = Path(job['run_dir'])
    folder = root / 'eval' / f'CONF25_full_{WEIGHT}'
    train = json.loads((root / 'manifest.json').read_text('utf-8'))
    cfg = json.loads((folder / 'manifest.json').read_text('utf-8'))['identity']['config']
    candidate, recipe = ev.run_candidate(root)
    if candidate != job['candidate'] or int(recipe['seed']) != job['seed']:
        raise ValueError(f'wrong training run: {root}')
    direct = candidate in ('GF3', 'GF4', 'GF5')
    expected = dict(grids=grids, train_fingerprint=train['fingerprint'], n_shapes=25,
                    steps=1 if direct else 16, cfg=None if direct else 2.0,
                    pairing='stageA: starts seed 42, particles 100+i, x0 1000+i',
                    protocol='full', shape_set='CONF25', weights=WEIGHT, n_cand=16,
                    candidate=candidate, run=root.name)
    if any(cfg[k] != v for k, v in expected.items()):
        raise ValueError(f'incompatible evaluation: {folder}')
    snap, = ev.list_snapshots(root, str(full.FULL_UPDATES))
    from .fingerprint import file_sha256
    digest = file_sha256(snap)[:16]
    with (folder / 'rows.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    full.validate_panel(rows, job, WEIGHT, set(grids), shape_set='CONF25')
    if any(r['snapshot_sha16'] != digest for r in rows):
        raise ValueError(f'wrong snapshot: {folder}')
    return rows


def unit_means(panels, names, shapes):
    """Collapse training replicates once, keeping the 25 paired target units."""
    if len(set(shapes)) != 25 or set(panels) != {(c, s) for c in names for s in full.SEEDS}:
        raise ValueError('incomplete CONF25 design')
    units = {}
    for c in names:
        seeds = []
        for s in full.SEEDS:
            rows = panels[c, s]
            index = {r['shape']: r for r in rows}
            if len(rows) != 25 or set(index) != set(shapes):
                raise ValueError('missing or duplicate target')
            seeds.append([[float(index[t][m]) for m in METRICS] for t in shapes])
        x = np.asarray(seeds)
        if not np.isfinite(x).all() or np.any(x <= 0):
            raise ValueError('invalid score')
        units[c] = x.mean(axis=0)
    return units


def comparisons(units, frozen=None, n_boot=10000, incomplete=()):
    """Rows are in identical shape order. External benchmarks are descriptive only.
    ``incomplete``: selected candidates without a finished design, kept in the Holm family with p = 1."""
    if set(incomplete) & set(units):
        raise ValueError('candidate is both complete and incomplete')
    if frozen is not None and set(frozen) != set(FROZEN):
        raise ValueError('incomplete frozen benchmarks')
    out, primary = [], []
    for base, ref in {'BB0': units['BB0'], **(frozen or {})}.items():
        for name, a in units.items():
            if name == base:
                continue
            if (ref.shape != a.shape or ref.shape != (25, len(METRICS))
                    or not np.isfinite(ref).all() or np.any(ref <= 0)):
                raise ValueError('invalid paired benchmark')
            for i, metric in enumerate(METRICS):
                x, y = a[:, i], ref[:, i]
                ci = stats.cluster_bootstrap_ci(x / y, n_boot=n_boot)
                row = dict(candidate=name, baseline=base, metric=metric, n=len(x),
                           median=float(np.median(x)), baseline_median=float(np.median(y)),
                           ratio=ci['estimate'], lo=ci['lo'], hi=ci['hi'],
                           delta=float(np.median(x-y)), wins=int((x < y).sum()),
                           p='', p_holm='', downstream='', status='complete')
                if base == 'BB0' and metric == Q:
                    row['p'] = stats.wilcoxon_units(x-y)['p']
                    primary.append(row)
                if base == 'dit630' and metric == Q:
                    row['downstream'] = ci['hi'] < 1
                out.append(row)
    for name in incomplete:
        row = dict(dict.fromkeys(out[0], ''), candidate=name, baseline='BB0', metric=Q, n=0, p=1.0,
                   status='incomplete_at_cutoff')
        primary.append(row)
        out.append(row)
    for row, p in zip(primary, stats.holm([r['p'] for r in primary])['p_adj']):
        row['p_holm'] = float(p)
    return out


def load_frozen(path, grids):
    """Frozen benchmark rows from ``w8_frozen_panel`` (rows.csv next to its manifest.json).

    Refuses smoke runs, foreign pairings, other shape grids and incomplete panels."""
    path = Path(path)
    man = json.loads((path.parent / 'manifest.json').read_text('utf-8'))
    from .fingerprint import fingerprint_of
    from .w8_frozen_panel import valid_row
    identity = man['identity']
    cfg = identity['config']
    if (man.get('fingerprint') != fingerprint_of(identity)
            or set(identity.get('checkpoints', {})) != set(FROZEN)
            or cfg.get('protocol') != 'full'
            or cfg.get('iters') != dict(steps=16, early=25, refine=200)):
        raise ValueError('incompatible frozen panel manifest')
    if (cfg.get('kind') != 'w8_frozen_panel' or cfg.get('smoke') or cfg.get('shape_set') != 'CONF25'
            or cfg.get('pairing') != 'stageA: starts seed 42, particles 100+i, x0 1000+i'
            or cfg.get('grids') != grids or cfg.get('n_cand') != 16 or cfg.get('steps') != 16
            or cfg.get('cfg') != 2.0):
        raise ValueError(f'incompatible frozen panel manifest: {path.parent}')
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    shapes = sorted(grids)
    index = {(r['candidate'], r['shape']): r for r in rows}
    if (len(rows) != 75 or set(index) != {(c, t) for c in FROZEN for t in shapes}
            or any(not valid_row(r, identity)
                   for r in rows)):
        raise ValueError('incompatible frozen panel')
    return {c: np.array([[float(index[c, t][m]) for m in METRICS] for t in shapes]) for c in FROZEN}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, default=full.DEFAULT_SELECTION)
    parser.add_argument('--out', type=Path, required=True, help='New directory for F8 tables')
    parser.add_argument('--frozen', type=Path, help='Matched Stage A CONF25 rows for all three benchmarks')
    args = parser.parse_args()
    sel = full.load_selection(args.selection)
    from .confirm_shapes import hashes, load_conf25
    grids = hashes(load_conf25(64))
    shapes = sorted(grids)
    jobs = full.jobs(sel, resolve=True)
    late = full.missed_cutoff(sel, jobs)
    jobs = [j for j in jobs if j['candidate'] not in late]
    names = [e['candidate'] for e in sel['candidates'] if e['candidate'] not in late]
    panels = {(j['candidate'], j['seed']): read_panel(j, grids) for j in jobs}
    units = unit_means(panels, names, shapes)
    frozen = load_frozen(args.frozen, grids) if args.frozen else None
    result = comparisons(units, frozen, incomplete=late)
    means = [dict(candidate=c, shape=t, **dict(zip(METRICS, a[i])))
             for c, a in units.items() for i, t in enumerate(shapes)]
    args.out.mkdir(parents=True, exist_ok=False)
    from .fingerprint import file_sha256, git_state
    inputs = dict(selection=str(args.selection), selection_sha256=file_sha256(args.selection),
                  frozen=str(args.frozen) if args.frozen else None,
                  frozen_sha256=file_sha256(args.frozen) if args.frozen else None,
                  runs=sorted(j['run_dir'] for j in jobs), incomplete_at_cutoff=late,
                  code_sha256=file_sha256(__file__), git=git_state())
    (args.out / 'inputs.json').write_text(json.dumps(inputs, indent=2), encoding='utf-8')
    for filename, rows in [('units.csv', means), ('contrasts.csv', result)]:
        with (args.out / filename).open('x', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if frozen is None:
        print('F8 only. Downstream decision pending matched frozen benchmarks.')


if __name__ == '__main__':
    main()

