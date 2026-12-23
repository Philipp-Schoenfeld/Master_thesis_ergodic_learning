"""Descriptive VAL intervals for W8 screening. Only read completed full panels."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from . import w8_axis, w8_screen_summary as screen

LAST = screen.eval_w8.LATE_SNAPSHOTS[-1]
EXTRA = ('raw_e_par_first', 'raw_len_first', 'raw_e_arc_median', 'raw_e_par_median',
         'raw_e_par_at_arc', 'raw_e_arc_at_par', 'raw_len_at_par', 'raw_hel_sel', 'boundary_frac_sel',
         'q_len_it25', 'qp_len_it25', 'q_len_it200', 'qp_len_it200', 'q_e_par_it25', 'qp_e_arc_it25',
         'q_e_par_it200', 'qp_e_arc_it200', 'bom1_e_par_it200', 'bom1_len_it200',
         *(f'bom{m}_e_arc_it200' for m in screen.eval_w8.BOM_SIZES),
         *(f'{stage}_{metric}' for stage in ('raw', 'q') for metric in screen.eval_w8.SMOOTH_KEYS))
PAIRED = ('raw_e_arc_first', 'raw_e_arc_sel', 'raw_e_par_first', 'raw_e_par_sel',
          'q_e_arc_it25', 'qp_e_par_it25', 'q_e_arc_it200', 'qp_e_par_it200',
          'raw_len_sel', 'q_len_it200')


def last_values(rows, col):
    """Keep the two starts on the shared density together, with one vote in the median."""
    groups = {}
    for row in rows:
        if int(row['snapshot']) == LAST:
            groups.setdefault(screen.eval_w8.unit_of(row['shape']), []).append(float(row[col]))
    return {k: mean(groups[k]) for k in sorted(groups)}


def intervals(rows, n_boot=10000):
    if not screen.complete(rows) or len(rows) != 75:
        raise ValueError('Expected a complete 25 x 3 VAL panel')
    last = [r for r in rows if int(r['snapshot']) == LAST]
    shapes = {r['shape'] for r in last}
    if len(shapes) != 25 or any(r['shape'] not in shapes or r['weights'] != 'raw'
                                or r['shape_set'] != 'VAL' for r in rows):
        raise ValueError('Inconsistent screening panel')
    out = []

    def add(window, metric, values):
        if len(values) != 24 or not all(map(math.isfinite, values)):
            raise ValueError(f'Invalid density values for {metric}')
        ci = screen.stats.cluster_bootstrap_ci(values, n_boot=n_boot, seed=42)
        out.append(dict(candidate=last[0]['candidate'], window=window, metric=metric,
                        **ci, mean=mean(values), maximum=max(values)))

    for col in screen.Q_COLS:
        add('late', col, list(screen.unit_values(rows, col).values()))
    data = {}
    for col in dict.fromkeys(screen.RAW_COLS + EXTRA + screen.Q_COLS):
        data[col] = list(last_values(last, col).values())
        add(str(LAST), col, data[col])
    for key in screen.eval_w8.SMOOTH_KEYS:
        add(str(LAST), 'delta_' + key,
            [a - b for a, b in zip(data['q_' + key], data['raw_' + key])])
    return out


def check_pairing(run, candidate, grids, *, rescue=False):
    """Reject mixed training, shape or evaluation settings before reporting any comparisons."""
    w8_axis._check_screen(run, candidate, set(grids), rescue=rescue)
    root = run['dir']
    train = json.loads((root / 'manifest.json').read_text('utf-8'))
    direct = candidate in ('GF3', 'GF4', 'GF5')
    hashes = {}
    for protocol in ('full', 'reduced'):
        folder = root / 'eval' / f'VAL_{protocol}_raw'
        cfg = json.loads((folder / 'manifest.json').read_text('utf-8'))['identity']['config']
        expected = dict(run=root.name, candidate=candidate, train_fingerprint=train['fingerprint'],
                        shape_set='VAL', grids=grids, n_shapes=25, n_cand=16, weights='raw',
                        protocol=protocol, cfg=None if direct else 2.0, steps=1 if direct else 16,
                        pairing='stageA: starts seed 42, particles 100+i, x0 1000+i')
        # Reduced evaluations store the same iteration settings but stop at "early".
        if (any(cfg.get(k) != v for k, v in expected.items()) or
                cfg['iters'] != dict(steps=expected['steps'], early=25, refine=200)):
            raise ValueError(f'Incompatible evaluation settings in {folder}')
        for row in run[protocol]:
            sha = row['snapshot_sha16']
            if not sha or hashes.setdefault(int(row['snapshot']), sha) != sha:
                raise ValueError(f'Inconsistent snapshot in {folder}')
    if not set(run['train']['cum_seconds']).issuperset(range(1, LAST + 1)):
        raise ValueError(f'Incomplete training times for {root}')


def report(root, out, n_boot=10000):
    runs = screen.load_runs(root / 'runs/w8', 42)
    base = runs[screen.BASELINE]
    grids = json.loads((base['dir'] / 'eval/VAL_full_raw/manifest.json').read_text('utf-8'))['identity']['config']['grids']
    retries = w8_axis.load_rescues(root / 'runs/w8_rescue')
    results, paired = [], []
    for pool in (runs, retries):
        for candidate, run in pool.items():
            check_pairing(run, candidate, grids, rescue=pool is retries)
            rows = run['full']
            results.extend(dict(r, run=run['dir'].name) for r in intervals(rows, n_boot))
            if run is base:
                continue
            for col in PAIRED:
                ratio = screen.paired_ratio(last_values(rows, col), last_values(base['full'], col), n_boot)
                paired.append(dict(run=run['dir'].name, baseline=base['dir'].name, metric=col, **ratio))
    out.mkdir(parents=True, exist_ok=True)
    screen.write_csv(out / 'intervals.csv', results)
    screen.write_csv(out / 'paired_last.csv', paired)
    if retries:
        screen.write_csv(out / 'rescue_table.csv', screen.table(retries, n_boot))
        screen.write_csv(out / 'rescue_curves.csv', screen.curves(retries))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Research report directory')
    parser.add_argument('--out_dir', type=Path, help='Alternative directory for reproductions')
    args = parser.parse_args()
    report(args.root, args.out_dir or args.root / 'w8/screen')
