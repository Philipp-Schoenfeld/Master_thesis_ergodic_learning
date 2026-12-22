"""Mechanical recomputation of E1.1e for task #94 (author pre-check by Claude Code, no verdict).

Shares no analysis code with analyze_e1_truth.py / analyze_e1_stats.py / stats.py. Only the 25 hidden
densities come from the runner, and they are checked against the noise-free measurements stored in each
mission. E_truth is integrated exactly along every path segment instead of by midpoints.

    python reviews/e1_1e_precheck_94.py [--stats <stats_truth dir>]
"""
import argparse
import csv
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'thesis_architecture'))
RUN = HERE.parent / 'runs' / 'e1_1_main_val'
DS = (10, 20, 30, 45, 60)
RAW = ('dit630@0', 'unet630@0', 'old500@0')
BASE = ('lin+A100', 'lin+A500', 'lawn', 'cgreedy', 'igreedy')
REFINED = [('dit630+A25', 'lin+A100'), ('old500+A25', 'lin+A100'), ('lin+A100', 'lawn'), ('dit630+A25', 'lawn'),
           ('dit630+A25', 'igreedy')] + [(f'{n}@0', f'{n}+A25') for n in ('dit630', 'unet630', 'old500')]

K = np.array([(i, j) for i in range(10) for j in range(10)], float)
LAM = (1 + (K ** 2).sum(1)) ** -1.5


def rows(path):
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def target(truth):
    n = truth.shape[0]
    c = np.cos(np.pi * np.outer(np.arange(10), np.linspace(0, 1, n)))       # (k, grid)
    return np.einsum('iy,jx,yx->ji', c, c, truth / truth.sum()).reshape(-1)  # first index = x frequency


def e_truth(path, phi, dists):
    """Exact line integral of cos(pi k1 x) cos(pi k2 y) per segment; list of E at each distance."""
    p = np.asarray(path, float)
    step = np.diff(p, axis=0)
    ln = np.hypot(step[:, 0], step[:, 1])
    cum = np.concatenate([[0], np.cumsum(ln)])

    def mean_basis(a, d):
        out = 0
        for sgn in (1, -1):
            k = K * [1, sgn]
            half = np.pi * (d @ k.T) / 2
            out = out + 0.5 * np.cos(np.pi * (a @ k.T) + half) * np.sinc(half / np.pi)
        return out
    integ = np.concatenate([np.zeros((1, 100)), np.cumsum(mean_basis(p[:-1], step) * ln[:, None], 0)])
    res = []
    for D in dists:
        if cum[-1] < D - 1e-3:
            res.append(math.nan)
            continue
        i = min(int(np.searchsorted(cum, D, side='right')) - 1, len(ln) - 1)
        w = min((D - cum[i]) / max(ln[i], 1e-15), 1.0)
        c = (integ[i] + mean_basis(p[i:i + 1], w * step[i:i + 1])[0] * w * ln[i]) / (cum[i] + w * ln[i])
        res.append(300 * float((LAM * (c - phi) ** 2).sum()))
    return res, cum


def at(field, xy):
    n = field.shape[0]
    g = np.clip(xy, 0, 1) * (n - 1)
    i = np.minimum(g.astype(int), n - 2)
    fx, fy = (g - i).T
    ix, iy = i.T
    return (field[iy, ix] * (1 - fx) * (1 - fy) + field[iy, ix + 1] * fx * (1 - fy)
            + field[iy + 1, ix] * (1 - fx) * fy + field[iy + 1, ix + 1] * fx * fy)


def exact_wilcoxon(d):
    """Two-sided signed-rank p with midranks: exact null distribution by convolution (zeros dropped)."""
    d = np.round(d, 9)
    d = d[d != 0]
    if not len(d):
        return 1.0
    a = np.abs(d)
    r2 = np.array([(a < x).sum() * 2 + (a == x).sum() + 1 for x in a], int)   # twice the midrank
    dist = np.zeros(r2.sum() + 1)
    dist[0] = 1
    for r in r2:
        new = 0.5 * dist
        new[r:] += 0.5 * dist[:-r]
        dist = new
    w = r2[d > 0].sum()
    return min(1.0, 2 * min(dist[:w + 1].sum(), dist[w:].sum()))


def holm(p):
    out, run = [0.0] * len(p), 0.0
    for i, k in enumerate(sorted(range(len(p)), key=lambda j: p[j])):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        out[k] = run
    return out


def unit_mean(vals):
    """{(shape, seed): v} -> {density: v}: mean over seeds, then over the two names of the same density."""
    names, dens = {}, {}
    for (s, _), v in vals.items():
        names.setdefault(s, []).append(v)
    for s, v in names.items():
        dens.setdefault('A' if s == 'greek_upper_0' else s, []).append(sum(v) / len(v))
    return {s: sum(v) / len(v) for s, v in dens.items()}


def midranks(v):
    v = np.asarray(v)
    return np.array([(v < x).sum() + ((v == x).sum() + 1) / 2 for x in v])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stats', type=pathlib.Path, default=RUN / 'analysis' / 'stats_truth')
    stats = ap.parse_args().stats
    from research_2026_12 import run_blind_missions as rbm
    truths = dict(rbm.load_shape_set('VAL', None, 96))
    same = [(a, b) for a in truths for b in truths if a < b and np.allclose(truths[a], truths[b])]
    print('identical densities:', same)
    phi = {s: target(np.asarray(t, float)) for s, t in truths.items()}

    missions = rows(RUN / 'analysis' / 'missions.csv')
    stored = {(r['kernel'], r['shape'], int(r['seed']), r['method']): r for r in rows(stats / 'e_truth.csv')}
    print('missions', len(missions), 'stored', len(stored))
    val, w = {}, dict(E_rel=0.0, truth=0.0, obs_on_path=0.0, dist=0.0)
    nan_mismatch, short = 0, []
    for m in missions:
        key = (m['kernel'], m['shape'], int(m['seed']), m['method'])
        npz, _ = rbm.mission_paths(RUN, *key)
        with np.load(npz) as z:
            path, oxy, ocl, ocd, cd = (z[k] for k in ('path_xy', 'obs_xy', 'obs_clean', 'obs_cum_dist', 'cum_dist'))
        e, cum = e_truth(path, phi[key[1]], DS)
        for D, x in zip(DS, e):
            y = float(stored[key][f'Earc_{D}'])
            if math.isnan(x) != math.isnan(y):
                nan_mismatch += 1
            elif math.isnan(x):
                short.append((*key, D, round(float(cum[-1]), 2)))
            else:
                w['E_rel'] = max(w['E_rel'], abs(x / y - 1))
        w['truth'] = max(w['truth'], np.abs(at(np.asarray(truths[key[1]], float), oxy) - ocl).max())
        on = np.stack([np.interp(ocd, cum, path[:, i]) for i in (0, 1)], 1)
        w['obs_on_path'] = max(w['obs_on_path'], np.abs(on - oxy).max())
        w['dist'] = max(w['dist'], abs(cum[-1] - cd[-1]))
        r = {f'log_E_{D}': (math.log(x) if x == x else math.nan) for D, x in zip(DS, e)}
        r.update({f'H_{D}': float(m[f'H_{D}']) for D in DS})
        r.update({f'E_{D}': x for D, x in zip(DS, e)})
        for t in ('75', '90'):
            r[f'RMDT{t}'] = min(float(m[f'time{t}']), 60.0) if m[f'rec{t}'] == 'True' else 60.0
        val[key] = r
    print('max deviations', w, '| NaN mismatch', nan_mismatch, '| too short', short)

    def diff(kern, a, b, end):
        d = {}
        for (k, s, sd, meth), r in val.items():
            if k == kern and meth == a:
                x = r[end] - val[(k, s, sd, b)][end]
                if x == x:
                    d[(s, sd)] = x
        return np.array(list(unit_mean(d).values())), len(d)

    con = {(r['kernel'], r['method_a'], r['method_b'], r['endpoint']): r for r in rows(stats / 'contrasts.csv')}
    dev = dict(median=0.0, p_untied=0.0, p_any=0.0)
    flips, seen = [], 0
    for kern in ('rbf', 'ak'):
        for end in ('RMDT90', 'RMDT75', 'H_30', 'H_60', 'log_E_30', 'log_E_60'):
            fam = [(a, b) for a in RAW for b in BASE]
            ps, qs = [], []
            for a, b in fam + (REFINED if end.startswith('log') else []):
                d, n = diff(kern, a, b, end)
                q = con[(kern, a, b, end)]
                seen += 1
                assert len(d) == int(q['n_units']) and n == int(q['n_pairs']), (kern, a, b, end)
                dev['median'] = max(dev['median'], abs(np.median(d) - float(q['median_diff'])))
                p = exact_wilcoxon(d)
                dev['p_any'] = max(dev['p_any'], abs(p - float(q['p'])))
                nz = np.abs(np.round(d[np.round(d, 9) != 0], 9))
                if len(set(nz)) == len(nz):
                    dev['p_untied'] = max(dev['p_untied'], abs(p - float(q['p'])))
                if (a, b) in fam:
                    ps.append(p)
                    qs.append(float(q['p_holm']))
            for (a, b), h, s in zip(fam, holm(ps), qs):
                if (h < 0.05) != (s < 0.05):
                    flips.append((kern, a, b, end, round(h, 4), round(s, 4)))
    print('contrasts', seen, 'of', len(con), '| max dev', dev, '| Holm decisions changed by exact ties:', flips)

    # text claims
    meths = sorted({k[3] for k in val})
    med = {}
    for kern in ('rbf', 'ak'):
        for D in (30, 60):
            for end in ('E', 'H'):
                u = {m: unit_mean({(s, sd): r[f'{end}_{D}'] for (k, s, sd, mm), r in val.items()
                                   if k == kern and mm == m and r[f'{end}_{D}'] == r[f'{end}_{D}']}) for m in meths}
                med[kern, D, end] = u
                order = sorted(meths, key=lambda m: np.median(list(u[m].values())))
                print(kern, D, end, ' '.join(f'{m}={np.median(list(u[m].values())):.3g}' for m in order))
    stats_med = rows(stats / 'medians.csv')
    print('max |Epar/Earc-1| of medians per D:',
          {D: round(max(abs(float(r[f'Epar_{D}']) / float(r[f'Earc_{D}']) - 1) for r in stats_med), 4) for D in DS})
    planners = [m for m in meths if m not in ('lawn', 'rw', 'igreedy', 'cgreedy')]
    for kern in ('rbf', 'ak'):
        for label, ms in (('all 14', meths), ('10 ergodic planners', planners),
                          ('8 without selfsup', [m for m in planners if not m.startswith('selfsup')])):
            e, h = med[kern, 60, 'E'], med[kern, 60, 'H']
            rho = [np.corrcoef(midranks([e[m][s] for m in ms]), midranks([h[m][s] for m in ms]))[0, 1]
                   for s in sorted(e['lawn'])]
            rng = np.random.default_rng(0)
            lo, hi = np.quantile([np.median(rng.choice(rho, len(rho))) for _ in range(10_000)], [0.025, 0.975])
            print('rank correlation', kern, label, f'median {np.median(rho):.4f} [{lo:.3f}; {hi:.3f}] min {min(rho):.3f} '
                  f'max {max(rho):.3f} positive {sum(x > 0 for x in rho)}/{len(rho)}')
    # share of missions that never recover (RMDT90 = 60)
    for kern in ('rbf', 'ak'):
        for m in RAW + BASE:
            c = [val[k]['RMDT90'] >= 60 for k in val if k[0] == kern and k[3] == m]
            print('censored RMDT90', kern, m, f'{np.mean(c):.0%}', end=' ; ')
        print()


if __name__ == '__main__':
    main()
