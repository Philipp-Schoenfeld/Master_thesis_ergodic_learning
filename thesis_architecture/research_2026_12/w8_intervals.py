"""Descriptive VAL intervals for W8 screening. Only read completed full panels."""
import argparse
import math
from pathlib import Path
from statistics import mean

from . import w8_screen_summary as screen

LAST = screen.eval_w8.LATE_SNAPSHOTS[-1]
EXTRA = ('raw_e_par_first', 'q_len_it200', 'qp_len_it200', 'raw_len_at_par',
         'q_e_par_it200', 'raw_e_par_at_arc', 'raw_jerk_param', 'q_jerk_param')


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
        groups = {}
        for row in last:
            groups.setdefault(screen.eval_w8.unit_of(row['shape']), []).append(float(row[col]))
        data[col] = [mean(groups[k]) for k in sorted(groups)]
        add(str(LAST), col, data[col])
    for key in ('jerk_constant', 'jerk_param', 'curvature_p95'):
        add(str(LAST), 'delta_' + key,
            [a - b for a, b in zip(data['q_' + key], data['raw_' + key])])
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Research report directory')
    root = parser.parse_args().root
    runs = screen.load_runs(root / 'runs/w8', 42)
    result = [row for run in runs.values() if screen.complete(run['full'])
              for row in intervals(run['full'])]
    if not result:
        parser.error('No complete screening panels')
    screen.write_csv(root / 'w8/screen/intervals.csv', result)
