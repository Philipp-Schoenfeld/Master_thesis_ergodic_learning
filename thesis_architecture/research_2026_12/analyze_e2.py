"""RQ2 analysis: the registered families F2a-F2c plus descriptive tables (plan section 2, E2.1/E2.2/E2.4/E2.5).

Input is the output of run_prior_quality.py (curves.csv, thresholds.csv) and time_end_to_end.py; read-only, CPU.

F2a  raw quality       log(E_arclen / R*) at S1, one sample (N = 1), network vs tsp_fill          (3 tests)
F2b  convergence       iterations to 1.5 x R* (E_arclen), best of N = 16, network vs 16 rays,
                       per solver, censored at the horizon (Adam/TSVEC 1000, Sun 600)              (9 tests)
F2c  smoothness        log jerk ratio (constant speed) after / before refinement of the same dit630
                       candidate (N = 1) at the final budget, per solver, against 0                (3 tests)

Differences are averaged over the three starts within each density (A and greek_upper_0 merged); medians
with percentile bootstrap CIs over densities, two-sided Wilcoxon, Holm within each family. Lower is better.
Everything outside F2a-F2c is exploratory. Pool-16 TSVEC is the coupled beta = 1 swarm (see 09_e2_7.md, #57).

    python research_2026_12/analyze_e2.py --run e2_1_curves_val --time_run e2_2t_time_val --out <new dir>
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12.analyze_e27 import density  # noqa: E402
from research_2026_12.stats import holm, paired_unit_differences, wilcoxon_units  # noqa: E402

RUNS = _HERE.parents[1] / 'Kontext' / '2026-12-19_autonome_forschung' / 'runs'
NETS = ('old500', 'dit630', 'unet630')          # registered; selfsup is reported as exploratory
ALL_NETS = NETS + ('selfsup',)
BASELINES = ('ray', 'rw', 'tsp_fill', 'lawn')
HORIZON = dict(adam=1000, tsvec=1000, sun=600)
METRICS = ('E_arclen', 'E_param')
SMOOTH = ('jerk_constant', 'jerk_param', 'acc_constant', 'curvature_p95', 'length')
EQUAL = math.log(1.1)


def read(path):
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def unit_key(r):
    return density(r['shape']), r['shape'], int(r['seed'])


class Curves:
    """(pool, stage, solver, iterations, method) -> {unit key: row}; duplicate rows are an error."""

    def __init__(self, rows):
        self.cells = {}
        for r in rows:
            if r['layout'] != 'none':
                continue
            cell = self.cells.setdefault((int(r['pool']), r['stage'], r['solver'], int(r['iterations']),
                                          r['method']), {})
            if unit_key(r) in cell:
                raise ValueError(f'duplicate curve row {unit_key(r)}')
            cell[unit_key(r)] = r
        self.methods = {k[4] for k in self.cells}
        sizes = {len(c) for c in self.cells.values()}
        if len(sizes) != 1:
            raise ValueError(f'incomplete curve cells: {sorted(sizes)}')

    def state(self, method, pool, solver, it):
        key = (pool, 'S1', 'none', 0, method) if it == 0 else (pool, 'S3', solver, it, method)
        return self.cells[key]

    def values(self, method, pool, solver, it, column):
        return {k: float(r[column]) for k, r in self.state(method, pool, solver, it).items()}


def hits(rows, pool, metric, factor):
    """(solver, method) -> {unit key: (iterations, event)} from thresholds.csv; censored at the horizon."""
    out = {}
    for r in rows:
        if (int(r['pool']), r['metric'], float(r['factor']), r['layout']) != (pool, metric, factor, 'none'):
            continue
        if int(r['horizon']) != HORIZON[r['solver']]:
            raise ValueError(f"unexpected horizon {r['horizon']} for {r['solver']}")
        out.setdefault((r['solver'], r['method']), {})[unit_key(r)] = (int(r['iterations']), r['event'] == 'True')
    return out


@functools.lru_cache(maxsize=None)
def _draws(k, n_boot=10_000, seed=0):
    """The resampling indices of stats.cluster_bootstrap_ci for k single-unit clusters."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.integers(0, k, size=k) for _ in range(n_boot)])


def median_ci(d):
    """Vectorized stats.cluster_bootstrap_ci(d) (median, one unit per cluster); identical values."""
    lo, hi = np.quantile(np.median(np.asarray(d)[_draws(len(d))], axis=1), [0.025, 0.975])
    return dict(estimate=float(np.median(d)), lo=float(lo), hi=float(hi))


def contrast(x, y=None, /, **labels):
    """Unit summary of the paired differences x - y (y None: x against 0)."""
    units, d = paired_unit_differences(x, dict.fromkeys(x, 0.0) if y is None else y)
    ci, w = median_ci(d), wilcoxon_units(d)
    return dict(labels, n_units=len(units), n_pairs=len(x), n_lower=int(np.sum(d < 0)), n_higher=int(np.sum(d > 0)),
                median_diff=ci['estimate'], ci_lo=ci['lo'], ci_hi=ci['hi'], mean_diff=float(d.mean()), p=w['p'])


def add_factor(r):
    return dict(r, factor=math.exp(r['median_diff']), factor_lo=math.exp(r['ci_lo']), factor_hi=math.exp(r['ci_hi']))


def with_holm(rows):
    h = holm([r['p'] for r in rows])
    return [dict(r, family_size=len(rows), p_holm=float(p), reject_holm=bool(j))
            for r, p, j in zip(rows, h['p_adj'], h['reject'])]


def iterations(h):
    return {k: float(v[0]) for k, v in h.items()}


def primary(cur, thresholds):
    raw = [add_factor(contrast(cur.values(n, 1, None, 0, 'log_ratio_E_arclen'),
                               cur.values('tsp_fill', 1, None, 0, 'log_ratio_E_arclen'),
                               family='F2a', solver='none', a=n, b='tsp_fill', endpoint='log(E_arclen/R*) S1 N=1'))
           for n in NETS]
    h = hits(thresholds, 16, 'E_arclen', 1.5)
    conv = [dict(contrast(iterations(h[s, n]), iterations(h[s, 'ray']), family='F2b', solver=s, a=n, b='ray',
                          endpoint='iterations to 1.5 R* N=16'),
                 reached_a=np.mean([v[1] for v in h[s, n].values()]),
                 reached_b=np.mean([v[1] for v in h[s, 'ray'].values()])) for s in HORIZON for n in NETS]
    smooth = [add_factor(contrast(smooth_ratio(cur, 'dit630', 1, s, HORIZON[s], 'jerk_constant'), family='F2c',
                                  solver=s, a='dit630', b='own start',
                                  endpoint='log jerk ratio after/before N=1')) for s in HORIZON]
    return with_holm(raw), with_holm(conv), with_holm(smooth)


def smooth_ratio(cur, method, pool, solver, it, column):
    before, after = (cur.values(method, pool, solver, i, column) for i in (0, it))
    return {k: math.log(after[k] / before[k]) for k in before}


def exploratory(cur, thresholds):
    rows = []
    methods = [n for n in ALL_NETS if n in cur.methods]
    bases = [b for b in BASELINES if b in cur.methods]
    for pool in (1, 16):
        for m in METRICS:
            for n in methods:
                for b in bases:
                    rows.append(add_factor(contrast(
                        cur.values(n, pool, None, 0, f'log_ratio_{m}'), cur.values(b, pool, None, 0, f'log_ratio_{m}'),
                        kind='raw', solver='none', pool=pool, metric=m, iterations=0, a=n, b=b)))
                    for s in HORIZON:
                        for it in (25, 100, HORIZON[s]):
                            x, y = (cur.values(q, pool, s, it, f'log_ratio_{m}') for q in (n, b))
                            r = add_factor(contrast(x, y, kind='fixed_budget', solver=s, pool=pool, metric=m,
                                                    iterations=it, a=n, b=b))
                            _, d = paired_unit_differences(x, y)
                            rows.append(dict(r, share_equal=float(np.mean(np.abs(d) < EQUAL)),
                                             share_base_not_worse=float(np.mean(d > -EQUAL))))
            for f in (2.0, 1.5, 1.1):
                h = hits(thresholds, pool, m, f)
                rows += [contrast(iterations(h[s, n]), iterations(h[s, b]), kind=f'iterations_to_{f}', solver=s,
                                  pool=pool, metric=m, iterations='', a=n, b=b)
                         for s in HORIZON for n in methods for b in bases]
    return rows


def arm_table(cur, thresholds):
    """Per arm, pool, solver and budget: density-weighted medians and success rates."""
    def med(vals, f=np.median):
        _, u = paired_unit_differences(vals, dict.fromkeys(vals, 0.0))
        return float(f(u))
    rows = []
    for pool in (1, 16):
        for s in HORIZON:
            its = sorted({k[3] for k in cur.cells if k[0] == pool and k[1] == 'S3' and k[2] == s})
            for m in sorted(cur.methods):
                for it in sorted({0, *its}):
                    if it == 0 and s != 'adam':
                        continue                                # S1 does not depend on the solver
                    lr = {q: cur.values(m, pool, s, it, f'log_ratio_{q}') for q in METRICS}
                    row = dict(pool=pool, solver='none' if it == 0 else s, iterations=it, method=m)
                    for q in METRICS:
                        row[f'ratio_{q}'] = math.exp(med(lr[q]))
                        for f in (2.0, 1.5):
                            ok = {k: float(v <= math.log(f)) for k, v in lr[q].items()}
                            row[f'share_within_{f}_{q}'] = med(ok, np.mean)
                    for c in SMOOTH + ('start_error',):
                        row[c] = med(cur.values(m, pool, s, it, c))
                    row['boundary_mean'] = med(cur.values(m, pool, s, it, 'boundary'), np.mean)
                    row['feasible_rate'] = med({k: float(r['feasible'] == 'True')
                                                for k, r in cur.state(m, pool, s, it).items()}, np.mean)
                    rows.append(row)
    return rows


def smooth_table(cur):
    """N = 1 follows one candidate; N = 16 compares the winners before and after, which may differ."""
    return [add_factor(contrast(smooth_ratio(cur, m, pool, s, it, c), kind='smoothness', solver=s, pool=pool,
                                iterations=it, column=c, a=m, b='own start'))
            for pool in (1, 16) for m in sorted(cur.methods) for s in HORIZON
            for it in (25, 100, HORIZON[s]) for c in SMOOTH]


def timing_table(rows, thresholds):
    """Measured wall time (median of the repeats per shape): fixed budgets and first hit of 1.5 R* / 2 R*."""
    out, per = [], {}
    for r in rows:
        per.setdefault((r['method'], int(r['pool']), r['solver'], int(r['iterations'])), {}).setdefault(
            unit_key(r), []).append(float(r['measured_seconds']))
    for (m, pool, s, it), v in sorted(per.items()):
        t = [np.median(x) for x in v.values()]
        out.append(dict(kind='budget', method=m, pool=pool, solver=s, metric='', factor='', iterations=it, n=len(t),
                        median_s=float(np.median(t)), reached=''))
    hit = {}
    for r in thresholds:
        if float(r['factor']) in (1.5, 2.0):
            hit.setdefault((r['metric'], float(r['factor']), int(r['pool']), r['solver'], r['method']), {}).setdefault(
                unit_key(r), []).append((float(r['measured_seconds']), r['event'] == 'True'))
    for (q, f, pool, s, m), v in sorted(hit.items()):
        secs = {k: float(np.median([x[0] for x in g])) for k, g in v.items()}
        row = dict(kind='time_to_threshold', method=m, pool=pool, solver=s, metric=q, factor=f, iterations='',
                   n=len(secs), median_s=float(np.median(list(secs.values()))),
                   reached=float(np.mean([np.mean([x[1] for x in g]) for g in v.values()])))
        for b in ('ray', 'tsp_fill'):
            other = {k: float(np.median([x[0] for x in g])) for k, g in hit[q, f, pool, s, b].items()}
            c = contrast(secs, other)
            row.update({f'diff_vs_{b}_s': c['median_diff'], f'lo_{b}': c['ci_lo'], f'hi_{b}': c['ci_hi'],
                        f'faster_than_{b}': c['n_lower'], f'slower_than_{b}': c['n_higher']})
        out.append(row)
    return out


def equal_time_table(cur, time_rows):
    """Exploratory error ratios on the timing panel, dit630 (N = 16, 100 Adam steps) vs a baseline budget.

    The baseline budgets are chosen from the measured seconds: rays get about twice the time, tsp_fill the same.
    """
    panel = {unit_key(r) for r in time_rows if int(r['pool']) == 16}
    out = []
    for b, it in (('ray', 500), ('tsp_fill', 100)):
        for q in METRICS:
            x, y = (cur.values(m, 16, 'adam', i, f'log_ratio_{q}') for m, i in (('dit630', 100), (b, it)))
            out.append(add_factor(contrast({k: x[k] for k in panel}, {k: y[k] for k in panel}, kind='timing_panel',
                                           solver='adam', pool=16, metric=q, a='dit630', iterations_a=100,
                                           b=b, iterations_b=it)))
    return out


def write(path, rows):
    names = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'x', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=names, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', required=True, help='curve run directory name (E2.1 or E2.5)')
    p.add_argument('--time_run', default='', help='optional timing run (E2.2T)')
    p.add_argument('--out', required=True, help='new output directory')
    a = p.parse_args(argv)
    d = RUNS / a.run
    status = json.loads((d / 'status.json').read_text(encoding='utf-8'))
    if status['complete_cells'] != status['total_cells']:
        raise SystemExit(f'incomplete run: {status}')
    cur, thr = Curves(read(d / 'curves.csv')), read(d / 'thresholds.csv')
    out = pathlib.Path(a.out)
    out.mkdir(parents=True)                      # refuses an existing directory
    fams = primary(cur, thr)
    write(out / 'primary.csv', [r for f in fams for r in f])
    write(out / 'exploratory.csv', exploratory(cur, thr))
    write(out / 'arms.csv', arm_table(cur, thr))
    write(out / 'smoothness.csv', smooth_table(cur))
    if a.time_run:
        time_rows = read(RUNS / a.time_run / 'timing.csv')
        write(out / 'timing.csv', timing_table(time_rows, read(RUNS / a.time_run / 'thresholds.csv')))
        write(out / 'timing_error.csv', equal_time_table(cur, time_rows))
    for f in fams:
        for r in f:
            print(f"{r['family']} {r['solver']:5s} {r['a']:7s} vs {r['b']:9s} median {r['median_diff']:+.3f} "
                  f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] lower {r['n_lower']}/{r['n_units']} "
                  f"p={r['p']:.3g} p_holm={r['p_holm']:.3g}"
                  + (f" x{r['factor']:.2f}" if 'factor' in r else f" reached {r['reached_a']:.2f}/{r['reached_b']:.2f}"))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
