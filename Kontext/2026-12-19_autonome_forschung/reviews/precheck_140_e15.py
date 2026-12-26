"""Recompute E1.5 (dice6 obstacles) from the raw mission files without the analysis scripts (CPU, read-only).

Own GP posterior (NumPy/SciPy, prefix trick), own Hellinger and recovery rule, own circle test and own paired
statistics. Only the target densities are loaded through the project (shape library).
Usage: .venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/precheck_140_e15.py [--ak_seeds 0]
"""
import argparse
import collections
import csv
import json
import math
import pathlib
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import wilcoxon

K = pathlib.Path(__file__).resolve().parents[1]
REPO = K.parents[1]
RUN, FREE = K / 'runs/e1_5_dice6_val', K / 'runs/e1_1_main_val'
sys.path.insert(0, str(REPO / 'thesis_architecture'))
G = np.linspace(0.0, 1.0, 64)
GRID = np.stack(np.meshgrid(G, G, indexing='xy'), -1).reshape(-1, 2)   # row = y, column = x
CIRCLES = np.array([(x, y) for x in (0.27, 0.73) for y in (0.2, 0.5, 0.8)])
METHODS = ['dit630@0', 'old500@0', 'dit630+A25', 'unet630+A25', 'old500+A25', 'lin+A100', 'igreedy', 'lawn']


def rd(p):
    with open(p, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def density(m):
    m = np.clip(m, 0, None).ravel()
    s = m.sum()
    q = m / s if s > 0 else np.full(m.size, 1 / m.size)
    return 0.999 * q + 0.001 / m.size


def sqd(a, b):
    return np.clip((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T, 0, None)


def k_rbf(a, b, _):
    return np.exp(-0.5 * sqd(a, b) / 0.08 ** 2)


def k_ak(a, b, st):
    a, b = 2 * a - 1, 2 * b - 1

    def z(x):
        h = np.tanh(x @ st['nn_w1'][0] + st['nn_b1'][0])
        h = np.tanh(h @ st['nn_w2'][0] + st['nn_b2'][0])
        o = h @ st['nn_w3'][0] + st['nn_b3'][0]
        e = np.exp(o - o.max(1, keepdims=True))
        e /= e.sum(1, keepdims=True)
        return e / np.linalg.norm(e, axis=1, keepdims=True)
    za, zb, d2, mix = z(a), z(b), sqd(a, b), 0.0
    for p, ls in enumerate(st['lengthscales']):
        mix = mix + (za[:, p:p + 1] * zb[:, p][None]) * np.exp(-0.5 * d2 / ls ** 2)
    return math.log1p(math.exp(float(st['raw_amplitude'][0]))) * (za @ zb.T) * mix


def prefix_means(kern, st, X, y, ns):
    """Posterior means on the grid for the first n observations, n in ns, from one factorization."""
    n = max(ns)
    if n == 0:
        return {0: np.zeros(len(GRID))}
    X, y = X[:n], y[:n]
    L = np.linalg.cholesky(kern(X, X, st) + 0.05 ** 2 * np.eye(n))
    A = solve_triangular(L, kern(X, GRID, st), lower=True)
    b = solve_triangular(L, y, lower=True)
    return {m: b[:m] @ A[:m] for m in ns}


def hell_curve(z, kernel, pt):
    X, y, cum, end = z['obs_xy'], z['obs_val'], z['obs_cum_dist'], z['cum_dist']
    H, groups = np.full(61, np.nan), collections.defaultdict(list)
    for D in range(61):
        if D > end[-1] + 1e-9:
            break
        n = int((cum <= D + 2e-9).sum())
        done = int((end <= D + 1e-9).sum())          # AK state of the last completed round (causal)
        groups[done if kernel == 'ak' else 0].append((D, n))
    for g, items in groups.items():
        st = None
        if kernel == 'ak':
            pre = 'ak_rinit__' if g == 0 else f'ak_r{g - 1}__'
            st = {k[len(pre):]: z[k] for k in z.files if k.startswith(pre)}
        mu = prefix_means(k_ak if kernel == 'ak' else k_rbf, st, X, y, sorted({n for _, n in items}))
        for D, n in items:
            H[D] = math.sqrt(max(0.0, 0.5 * np.sum((np.sqrt(density(mu[n])) - np.sqrt(pt)) ** 2)))
    return H


def rmdt(H, h0, href, thr=0.9):
    """(recovered, distance): sustained to D = 60, everything else counts as 60."""
    r = (h0 - H) / (h0 - href)
    if np.isnan(H).any() or r[-1] < thr:
        return False, 60.0
    below = np.flatnonzero(r < thr)
    return True, float(below[-1] + 1 if below.size else 0)


def clearance(path):
    """Smallest distance of the driven polyline to a circle boundary (negative = inside)."""
    a, d = path[:-1], np.diff(path, axis=0)
    dd = np.maximum((d ** 2).sum(1), 1e-30)
    t = np.clip(((CIRCLES[:, None] - a) * d).sum(-1) / dd, 0, 1)
    return float(np.linalg.norm(a + t[..., None] * d - CIRCLES[:, None], axis=-1).min() - 0.08)


def units(diff):
    """Seed means per density; A and greek_upper_0 are the same density."""
    per = collections.defaultdict(list)
    for (shape, seed), v in diff.items():
        if math.isfinite(v):
            per[shape].append(v)
    dens = collections.defaultdict(list)
    for s, v in per.items():
        dens['A' if s == 'greek_upper_0' else s].append(np.mean(v))
    return np.round([np.mean(v) for v in dens.values()], 12)


def pval(u):
    return 1.0 if not np.any(u) else float(wilcoxon(u).pvalue)


def holm(ps):
    o, out, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = run
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ak_seeds', type=int, nargs='*', default=[0])
    ap.add_argument('--ak_shapes', nargs='*', default=['A', 'digit_5', 'organic_30', 'rand_gmm_complex_0'])
    a = ap.parse_args()
    from research_2026_12 import run_blind_missions as rbm
    truth = {n: density(rbm.truth_on_grid(t)) for n, t in rbm.load_shape_set('VAL', None, 96)}
    href = json.loads((K / 'runs/e1_0_href_val_dice6/h_ref.json').read_text(encoding='utf-8'))
    csvm = {(m['kernel'], m['shape'], int(m['seed']), m['method']): m for m in rd(RUN / 'analysis/missions.csv')}
    hz = collections.defaultdict(lambda: np.full(61, np.nan))
    for r in rd(RUN / 'analysis/horizons.csv'):
        hz[r['kernel'], r['shape'], int(r['seed']), r['method']][int(float(r['D']))] = float(r['hellinger'])
    files = sorted((RUN / 'missions').rglob('*.json'))
    print('missions', len(files), 'csv', len(csvm), 'horizon curves', len(hz))
    val, own_n, dmax_h, bad, clear, early, own_e = {}, 0, {'rbf': 0.0, 'ak': 0.0}, [], [], [], {}
    starts = {}
    for jp in files:
        s = json.loads(jp.read_text(encoding='utf-8'))
        key = (s['kernel'], s['shape'], s['seed'], s['method'])
        starts.setdefault(key[1:3], set()).add(tuple(s['start']))
        with np.load(jp.with_suffix('.npz')) as z:
            clear.append((clearance(z['path_xy'].astype(float)), key))
            if key[0] == 'rbf' or (key[2] in a.ak_seeds and key[1] in a.ak_shapes):
                H = hell_curve(z, key[0], truth[key[1]])
                own_n += 1
                if (np.isnan(H) != np.isnan(hz[key])).any():
                    bad.append((key, 'censoring'))
                dmax_h[key[0]] = max(dmax_h[key[0]], float(np.nanmax(np.abs(H - hz[key]))))
            else:
                H = hz[key]
        h0 = math.sqrt(0.5 * np.sum((np.sqrt(np.full(4096, 1 / 4096)) - np.sqrt(truth[key[1]])) ** 2))
        e = href[key[0]][key[1]]
        if abs(h0 - e['H0']) > 1e-9:
            bad.append((key, 'H0'))
        rec, t = rmdt(H, h0, e['H_ref'])
        m = csvm[key]
        t_csv = float(m['time90']) if m['rec90'] == 'True' else 60.0
        if rec != (m['rec90'] == 'True') or t != t_csv:
            bad.append((key, rec, t, t_csv))
        if np.isnan(H[60]):
            early.append((key, s['n_rounds'], round(s['final_cum_dist'], 1)))
        val[key], own_e[key] = (rec, t, H), H
    print('own posteriors', own_n, 'max |H - csv|', dmax_h, 'mismatches', len(bad), bad[:5])
    print('min clearance to a physical circle', min(clear), 'touching', sum(c < -1e-6 for c, _ in clear))
    print('ended before D = 60', early)
    print('form-seed pairs with more than one start', sum(len(v) > 1 for v in starts.values()))
    same = set()
    for jp in (FREE / 'missions/rbf').rglob('*dit630_0.json'):
        s = json.loads(jp.read_text(encoding='utf-8'))
        if tuple(s['start']) in starts[s['shape'], s['seed']]:
            same.add((s['shape'], s['seed']))
    print('unchanged starts', len(same))

    print('\n# recovery'); K2 = ('ak', 'rbf')
    for meth in METHODS:
        out = [meth]
        for k in K2:
            v = [x for q, x in val.items() if q[0] == k and q[3] == meth]
            out.append(f'{k}: n={len(v)} rec={np.mean([x[0] for x in v]):.3f} rmdt={np.mean([x[1] for x in v]):.2f}')
        print(*out, sep=' | ')

    def contrast(k, x, y, f):
        return units({q[1:3]: f(v) - f(val[k, q[1], q[2], y]) for q, v in val.items() if q[0] == k and q[3] == x})

    print('\n# F1')
    f1 = rd(RUN / 'analysis/stats/f1_primary_contrasts.csv')
    us = [contrast(r['kernel'], r['method_a'], r['method_b'], lambda v: v[1]) for r in f1]
    ps = [pval(u) for u in us]
    for r, u, p, h in zip(f1, us, ps, holm(ps)):
        print(r['kernel'], r['method_a'], '-', r['method_b'], len(u), f'{np.median(u):+.3f} p={p:.4g} holm={h:.4g}',
              f"| csv {float(r['median_diff']):+.3f} {float(r['p']):.4g} {float(r['p_holm']):.4g}")

    print('\n# raw networks against baselines (families of 6)')
    etr = {(r['kernel'], r['shape'], int(r['seed']), r['method']): math.log(float(r['Earc_60']))
           if float(r['Earc_60']) == float(r['Earc_60']) else math.nan for r in rd(RUN / 'analysis/stats_truth/e_truth.csv')}
    pairs = [(x, y) for x in ('dit630@0', 'old500@0') for y in ('igreedy', 'lin+A100', 'lawn')]
    for k in ('rbf', 'ak'):
        R = [contrast(k, x, y, lambda v: v[1]) for x, y in pairs]
        Hh = [contrast(k, x, y, lambda v: v[2][60]) for x, y in pairs]
        E = [units({q[1:3]: v - etr[k, q[1], q[2], y] for q, v in etr.items() if q[0] == k and q[3] == x})
             for x, y in pairs]
        ph = [holm([pval(u) for u in fam]) for fam in (R, Hh, E)]
        for i, (x, y) in enumerate(pairs):
            print(k, x, '-', y, f'RMDT {np.median(R[i]):+.2f} holm={ph[0][i]:.2g} | H60 {np.median(Hh[i]):+.4f} '
                  f'holm={ph[1][i]:.2g} | E x{math.exp(np.median(E[i])):.2f} holm={ph[2][i]:.2g}')
        for n in ('dit630', 'old500'):
            u = contrast(k, n + '@0', n + '+A25', lambda v: v[1])
            print(k, n, f'raw - A25 {np.median(u):+.2f} p={pval(u):.2g}')

    print('\n# cost of the obstacles (dice6 - free), all pairs and unchanged starts')
    fr = collections.defaultdict(lambda: np.full(61, np.nan))
    for r in rd(FREE / 'analysis/horizons.csv'):
        if r['method'] in METHODS:
            fr[r['kernel'], r['shape'], int(r['seed']), r['method']][int(float(r['D']))] = float(r['hellinger'])
    for meth in METHODS:
        out = [f'{meth:12s}']
        for k in ('rbf', 'ak'):
            for sub in (None, same):
                q = [q for q in val if q[0] == k and q[3] == meth and (sub is None or q[1:3] in sub)]
                m = units({x[1:3]: np.nanmean(val[x][2][1:]) - np.nanmean(fr[x][1:]) for x in q})
                e = units({x[1:3]: val[x][2][60] - fr[x][60] for x in q})
                out.append(f'{k} {"same" if sub else "all "} {np.median(m):+.3f} {np.median(e):+.3f}')
        print(*out, sep=' | ')

    print('\n# is the extra cost of igreedy larger than that of each other method? (exploratory, Holm over 7)')
    for k in ('rbf', 'ak'):
        for name, f in (('H_mean', lambda h: np.nanmean(h[1:])), ('H60', lambda h: h[60])):
            for lab, sub in (('all', None), ('same', same)):
                res = []
                for meth in METHODS:
                    if meth == 'igreedy':
                        continue
                    d = {}
                    for q in val:
                        if q[0] == k and q[3] == meth and (sub is None or q[1:3] in sub):
                            g = q[:3] + ('igreedy',)
                            d[q[1:3]] = (f(val[g][2]) - f(fr[g])) - (f(val[q][2]) - f(fr[q]))
                    res.append((meth, units(d)))
                for (meth, u), h in zip(res, holm([pval(u) for _, u in res])):
                    print(k, name, lab, 'igreedy -', meth, f'{np.median(u):+.4f} holm={h:.2g}')


if __name__ == '__main__':
    main()
