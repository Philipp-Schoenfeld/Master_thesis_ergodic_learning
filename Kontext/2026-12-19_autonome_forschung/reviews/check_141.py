"""Re-check the leftover report values of review #136 and recompute w6/v1_conf_c1 from raw curves (CPU, read-only)."""
import collections
import csv
import math
import pathlib

import numpy as np
from scipy.stats import wilcoxon

K = pathlib.Path(__file__).resolve().parents[1]


def rd(rel):
    with open(K / rel, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def acquisition():
    rows = rd('e1_raw_vs_refined_mechanism/acquisition_comparison.csv')
    print('# acquisition: source methods', sorted({(r['panel'], r['kernel'], r['source_method']) for r in rows}))
    print('rounds', sorted({int(r['round']) for r in rows}))
    for r in sorted(rows, key=lambda r: (r['panel'], r['kernel'], r['source_method'], r['acquisition'], int(r['round']))):
        if r['source_method'] == 'dit630@0' or len({x['source_method'] for x in rows}) == 1:
            print(r['panel'], r['kernel'], r['acquisition'], r['round'], *(f"{float(r[c]):.3f}" for c in (
                'eff_area_median', 'hellinger_to_sd_median', 'hellinger_to_truth_median', 'mass_on_top20_mu_median')))


def c24():
    print('\n# C24')
    cell = collections.defaultdict(list)
    for r in rd('rq3_c21_c27/c24_w5_smoothness.csv'):
        cell[r['solver'], r['smooth_order']].append(r)
    for k, rs in cell.items():
        rs.sort(key=lambda r: float(r['w_smooth']))
        for c in ('w_smooth', 'hel_median_all', 'jerk_median_all', 'jerk_phys_median_all', 'path_len_median_all'):
            print(*k, c, *(f'{float(r[c]):.4g}' for r in rs))
        hel, jerk = ([float(r[c]) for r in rs] for c in ('hel_median_all', 'jerk_median_all'))
        print('   hel increasing', all(np.diff(hel) >= 0), '| jerk decreasing', all(np.diff(jerk) <= 0))


def w8():
    print('\n# W8')
    rows = rd('w8_diagnostics/w8_inductive_bias.csv')
    for m in sorted({r['metric'] for r in rows}):
        print(m, *(f"{r['label']}={float(r['median']):.4g}" for r in rows if r['metric'] == m))


def p10():
    print('\n# P10 interpolation')
    rows = rd('plan_gaps_audit/p10_interpolation_validation.csv')
    for ds in ('e2_2t_time_val', 'e6_2_time_val', None):
        for model, it in (('linear_0_500', 25), ('linear_0_500', 100), ('proportional_500', 25)):
            v = [r for r in rows if r['interp_model'] == model and int(r['iterations']) == it and ds in (None, r['dataset'])]
            if v:
                a = np.array([float(r['abs_rel_err_median']) for r in v])
                s = np.abs([float(r['signed_rel_err_median']) for r in v])
                print(ds, model, it, 'cells', len(v), 'pass', sum(r['pass_median_15pct'] == 'True' for r in v),
                      f'median abs {np.median(a):.4f} | median of |signed median| {np.median(s):.4f}'
                      f' | mean {a.mean():.4f} | max {a.max():.4f}')
    per = collections.defaultdict(list)
    for ds in ('e2_2t_time_val', 'e6_2_time_val'):
        for r in rd(f'runs/{ds}/timing.csv'):
            per[ds, r['solver'], r['pool'], r['method'], r['shape'], r['seed'], int(r['iterations'])].append(
                float(r['measured_seconds']))
    t = {k: float(np.median(v)) for k, v in per.items()}
    for scope in (('e2_2t_time_val',), ('e2_2t_time_val', 'e6_2_time_val')):
        for it in (25, 100):
            lin, prop = [], []
            for k in {k[:-1] for k in t if k[0] in scope}:
                if all((*k, i) in t for i in (0, it, 500)):
                    a, b, c = t[(*k, 0)], t[(*k, it)], t[(*k, 500)]
                    lin.append(abs(a + it / 500 * (c - a) - b) / b)
                    prop.append(abs(it / 500 * c - b) / b)
            print('pooled over shapes', scope, it, len(lin), f'lin {np.median(lin):.4f} prop {np.median(prop):.4f}')


def v1c1():
    print('\n# v1_conf_c1 from raw curves')
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rd('runs/e6_2_time_val/timing.csv'):
        if r['solver'] == 'adam':
            per[r['method'], int(r['pool']), int(r['iterations'])][r['shape']].append(float(r['measured_seconds']))
    t = {k: float(np.median([np.median(x) for x in v.values()])) for k, v in per.items()}
    cur, feas = {}, collections.defaultdict(list)
    for r in rd('runs/e6_2_pool_conf/curves.csv'):
        if r['winner'] != '1' and r['winner'] != 'True' and r['stage'] == 'S0':
            pass
        if r['stage'] == 'S1' or (r['stage'] == 'S3' and r['solver'] == 'adam'):
            k = r['method'], int(r['pool']), int(r['iterations'])
            if r['stage'] == 'S3' and k[2] == 0:
                continue
            key = (*k, r['shape'], r['seed'])
            assert key not in cur, key
            cur[key] = float(r['E_arclen']), float(r['E_param'])
            feas[k].append(r['feasible'] == 'True')

    def contrast(a, b, metric):
        d = collections.defaultdict(list)
        for (m, n, it, s, sd), v in cur.items():
            if (m, n, it) == a:
                d[s].append(math.log(v[metric]) - math.log(cur[(*b, s, sd)][metric]))
        return np.array([np.mean(v) for v in d.values()]), sum(map(len, d.values()))

    ref = {(r['a'], r['metric'], int(r['it_a']), int(r['it_b'])): float(r['factor'])
           for f in ('v1_primary', 'v1_exploratory') for r in rd(f'w6/v1_conf_c1/{f}.csv')}
    err = 0.0
    its = sorted({k[2] for k in cur})
    for net in ('old500_c1', 'dit630_c1', 'unet630_c1'):
        budgets = [(0, 0, 'V1a')]
        for k16 in (25, 100):
            pts = sorted((i, s) for (m, n, i), s in t.items() if m == net and n == 1)
            x, y = np.array(pts, float).T
            k1 = float(np.interp(t[net, 16, k16], y, x))
            lo, hi = max(i for i in its if i <= k1), min(i for i in its if i >= k1)
            print(f'{net} K={k16} target {t[net, 16, k16]:.4f}s K\'={k1:.1f} below {lo} above {hi}', end=' ')
            print(f'extra time at K={hi}: {t[net, 1, hi] / t[net, 16, k16] - 1:+.3f}' if (net, 1, hi) in t else
                  f'extra time at K={hi} (interp): {np.interp(hi, x, y) / t[net, 16, k16] - 1:+.3f}')
            budgets += [(k16, hi, 'above'), (k16, lo, 'below')]
        for a, b, tag in budgets:
            for mi, metric in enumerate(('E_arclen', 'E_param')):
                d, n = contrast((net, 16, a), (net, 1, b), mi)
                f = math.exp(np.median(d))
                rf = ref.get((f'{net} N=16', metric, a, b))
                err = max(err, abs(f - rf)) if rf is not None else err
                bound = math.log(0.8 if tag == 'V1a' else 1.05)
                p = wilcoxon(d - bound, alternative='less').pvalue
                print(f'  {tag} {a} vs {b} {metric}: factor {f:.3f} (csv {rf}) lower {np.sum(d < 0)}/{len(d)}'
                      f' pairs {n} p1 {p:.3g} | feasible {sum(feas[net, 16, a])}/{len(feas[net, 16, a])}'
                      f' vs {sum(feas[net, 1, b])}/{len(feas[net, 1, b])}')
    print(f'max |factor - csv| = {err:.3g}')


if __name__ == '__main__':
    acquisition()
    c24()
    w8()
    p10()
    v1c1()
