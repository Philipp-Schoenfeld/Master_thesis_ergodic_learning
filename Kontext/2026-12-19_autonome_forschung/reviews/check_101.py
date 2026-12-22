"""Read-only numerical audit of the frozen VAL and CONF25 tables for reviews 94, 104 and 101."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / 'thesis_architecture'))


def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def check_holm(rows):
    level = 0
    for i, (p, row) in enumerate(sorted(rows, key=lambda x: x[0])):
        level = max(level, min(1., (len(rows)-i)*p))
        assert np.isclose(level, float(row['p_holm']), atol=1e-12, rtol=0)


def units(pairs):
    by_name = defaultdict(list)
    by_density = defaultdict(list)
    for (name, _), v in pairs.items():
        by_name[name].append(v)
    for name, vs in by_name.items():
        by_density['A' if name == 'greek_upper_0' else name].append(np.mean(vs))
    return np.array([np.mean(v) for v in by_density.values()])


def test_p(x, alt='two-sided'):
    v = x[x != 0]
    return wilcoxon(v, alternative=alt).pvalue if len(v) else 1.


def prior():
    val = {}
    tables = ROOT/'e2_main'
    directed = {r['position']: r for r in read(tables/'directional/f2_directional.csv')}
    for panel, name in [('val', 'e2_1_curves_val'), ('conf', 'e2_5_curves_conf')]:
        run = ROOT/'runs'/name
        cells = defaultdict(dict)
        starts = defaultdict(set)
        for r in read(run/'curves.csv'):
            key = r['shape'], r['seed']
            starts[key].add((r['start_x'], r['start_y'], r['R_E_arclen']))
            group = cells[int(r['pool']), r['method'], r['stage'], r['solver'], int(r['iterations'])]
            assert key not in group
            group[key] = r
        assert len(starts) == 75 and all(len(s) == 1 for s in starts.values())
        assert all(g.keys() == starts.keys() for g in cells.values())
        hits = defaultdict(dict)
        for r in read(run/'thresholds.csv'):
            if (r['metric'], r['pool'], r['factor']) != ('E_arclen', '16', '1.5'):
                continue
            k = r['shape'], r['seed']
            m, s = r['method'], r['solver']
            trace = [(i, g[k]) for (n, a, st, solver, i), g in cells.items()
                     if n == 16 and m == a and (st == 'S1' or solver == s)]
            success = [i for i, row in trace if float(row['E_arclen']) <= 1.5*float(row['R_E_arclen'])]
            limit = 600 if s == 'sun' else 1000
            assert int(r['iterations']) == min(success, default=limit)
            assert bool(success) == (r['event'] == 'True') and k not in hits[s, m]
            hits[s, m][k] = int(r['iterations'])
        groups = defaultdict(list)
        for row in read(tables/panel/'primary.csv'):
            f, s, a, b = [row[c] for c in ('family', 'solver', 'a', 'b')]
            pos = ' | '.join([s, a, b])
            x = cells[1, a, 'S1', 'none', 0]
            y = cells[1, b, 'S1', 'none', 0] if f == 'F2a' else None
            if f == 'F2a':
                v = {k: np.log(float(x[k]['E_arclen'])/float(y[k]['E_arclen'])) for k in starts}
            elif f == 'F2b':
                v = {k: hits[s, a][k] - hits[s, b][k] for k in starts}
            else:
                z = cells[1, a, 'S3', s, 600 if s == 'sun' else 1000]
                v = {k: np.log(float(z[k]['jerk_constant'])/float(x[k]['jerk_constant'])) for k in starts}
            diff = units(v)
            assert len(diff) == int(row['n_units']) and np.isclose(np.median(diff), float(row['median_diff']))
            assert np.isclose(test_p(diff), float(row['p']), atol=1e-12, rtol=0)
            groups[f].append((test_p(diff), row))
            if panel == 'val':
                val[pos] = np.sign(np.median(diff))
            else:
                p = (test_p(diff, 'less' if val[pos] < 0 else 'greater') if val[pos] else 1.)
                assert np.isclose(p, float(directed[pos]['p_one_sided']), atol=1e-12, rtol=0)
                groups[f+'-directed'].append((p, directed[pos]))
        for g in groups.values():
            check_holm(g)
        print(panel, 'primary checks', sum(map(len, groups.values())))
        for m in ['dit630', 'old500', 'unet630', 'ray', 'tsp_fill', 'selfsup']:
            def valid(stage):
                return sum(r['feasible']=='True' for r in cells[1, m, stage, 'none', 0].values())
            print(m, 'valid S0/S1', valid('S0'), valid('S1'))
    measures = defaultdict(lambda: defaultdict(list))
    for r in read(ROOT/'runs/e2_2t_time_val/timing.csv'):
        measures[r['method'], r['solver'], r['pool'], r['iterations']][r['shape']].append(float(r['measured_seconds']))
    for r in read(tables/'val/timing.csv'):
        if r['kind'] == 'budget':
            group = measures[r['method'], r['solver'], r['pool'], r['iterations']]
            assert len(group) == 10 and all(len(v) == 3 for v in group.values())
            assert np.median([np.median(v) for v in group.values()]) == float(r['median_s'])
    print('Timing cells', len(measures))


def active():
    from research_2026_12.run_blind_missions import load_shape_set

    run = ROOT/'runs/e1_1_main_val'
    a = run/'analysis'
    t = a/'stats_truth'
    cfg = json.loads((run/'manifest.json').read_text())['identity']['config']
    truth = dict(load_shape_set('VAL', None, cfg['sensor']['truth_res']))['A'].astype(float)
    freq = np.arange(10)
    basis = np.cos(np.pi * np.outer(freq, np.linspace(0, 1, len(truth))))
    target = basis @ truth @ basis.T / truth.sum()
    with np.load(run/'missions/ak/A/s0__cgreedy.npz') as data:
        xy = data['path_xy'].astype(float)
    length = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    w = np.minimum(length, np.maximum(0, 60 - np.r_[0, length.cumsum()[:-1]]))
    mid = xy[:-1] + np.diff(xy, axis=0) * (w / np.maximum(length, 1e-16))[:, None] / 2
    cx, cy = [np.cos(np.pi * np.outer(z, freq)) for z in mid.T]
    error = (cy.T * w) @ cx / 60 - target
    e = 300*np.sum(error**2 / (1 + freq**2 + freq[:, None]**2)**1.5)
    tab = read(t/'e_truth.csv')
    stored = next(float(r['Earc_60']) for r in tab if (r['kernel'], r['method'], r['shape'], r['seed']) ==
                  ('ak', 'cgreedy', 'A', '0'))
    assert abs(e-stored) < 1e-9
    print('E_truth', e, stored)
    missions = read(a/'missions.csv')
    assert len({tuple(m[c] for c in ('kernel','method','shape','seed')) for m in missions}) == len(missions) == 2100
    for kernel in ['ak', 'rbf']:
        sets = defaultdict(dict)
        for m in missions:
            if m['kernel'] == kernel:
                sets[m['method']][m['shape'], m['seed']] = float(m['time90']) if m['rec90']=='True' else 60
        rows = []
        for r in read(t/'contrasts.csv'):
            if (r['kernel'], r['endpoint'], r['family']) == (kernel, 'RMDT90', 'raw_vs_baseline'):
                x, y = sets[r['method_a']], sets[r['method_b']]
                assert len(x) == len(y) == 75
                d = units({k: x[k]-y[k] for k in x})
                assert len(d) == 24 and abs(np.median(d)-float(r['median_diff'])) < 1e-10
                rows.append((test_p(d), r))
        assert len(rows) == 15
        check_holm(rows)
        print(kernel, 'RMDT90 checks', len(rows))


if __name__ == '__main__':
    prior()
    active()
