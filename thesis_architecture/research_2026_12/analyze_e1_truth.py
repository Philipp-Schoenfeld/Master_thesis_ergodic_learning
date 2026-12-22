"""E1.1e (exploratory): ergodicity of the driven path against the hidden truth, and the raw networks vs the baselines.

Closes two gaps of the E1.1 report (rules fixed before the computation, decisions.md 22.12.2026 14:38):
1. E_truth is a registered secondary endpoint of RQ1 (plan section 1) but was never computed. It is evaluated
   from the stored driven path at common cumulative distances, as point mean and arc-length weighted.
2. The raw networks (`X@0`) had no paired contrast with the baselines. Holm runs per kernel and endpoint over
   the 15 comparisons (3 networks x 5 baselines).
Also: rank correlation of E_truth and the belief error over methods, per density (check E3.14 / claim C29).

    python research_2026_12/analyze_e1_truth.py --run e1_1_main_val --out <new dir>
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys

import numpy as np
from scipy.stats import spearmanr

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import analyze_e1_stats as base  # noqa: E402

HORIZONS = (10, 20, 30, 45, 60)
RAW = ('dit630@0', 'unet630@0', 'old500@0')
BASELINES = ('lin+A100', 'lin+A500', 'lawn', 'cgreedy', 'igreedy')
E_PAIRS = base.PRIMARY_CONTRASTS + tuple((f'{n}@0', f'{n}+A25') for n in ('dit630', 'unet630', 'old500'))


def prefix(path, distance):
    """Driven path up to a cumulative distance, with an interpolated end point; None if it ends earlier."""
    path = np.asarray(path, dtype=np.float64)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    if cum[-1] < distance - 1e-3:
        return None
    n = int(np.searchsorted(cum, distance, side='right'))
    if n >= len(path):
        return path
    w = (distance - cum[n - 1]) / max(cum[n] - cum[n - 1], 1e-12)
    return np.vstack([path[:n], path[n - 1] + w * (path[n] - path[n - 1])])


def path_errors(path, coeffs):
    import solver_adapters as sa
    out = {}
    for d in HORIZONS:
        x = prefix(path, d)
        out[f'Earc_{d}'] = float(sa.ergodic_arclen_batch(x[None], *coeffs)[0]) if x is not None else math.nan
        out[f'Epar_{d}'] = float(sa.ergodic_param_batch(x[None], *coeffs)[0]) if x is not None else math.nan
    return out


def require_complete(missions):
    missing = base.check_complete(missions)
    if missing:
        raise SystemExit(f'incomplete factorial, e.g. {missing[:2]}')


def finite_pairs(missions, kernel, a, b, fn):
    """Rows of two methods, restricted to (shape, seed) pairs where the endpoint exists for both."""
    rows = {m: {(r['shape'], r['seed']): r for r in missions if r['kernel'] == kernel and r['method'] == m}
            for m in (a, b)}
    keep = [k for k in rows[a] if k in rows[b]
            and math.isfinite(fn(rows[a][k])) and math.isfinite(fn(rows[b][k]))]
    return [rows[m][k] for m in (a, b) for k in keep]


def contrast(missions, kernel, a, b, endpoint, fn, dup, n_boot):
    row = base.contrast_row(finite_pairs(missions, kernel, a, b, fn), kernel, a, b, endpoint, fn, dup, n_boot)
    if row and endpoint.startswith('log_E'):
        row.update(factor=math.exp(row['median_diff']), factor_lo=math.exp(row['ci_lo']),
                   factor_hi=math.exp(row['ci_hi']))
    return row


def all_contrasts(missions, d_max, dup, n_boot):
    log_e = lambda d: (lambda m: math.log(m[f'Earc_{d}']))  # noqa: E731
    ends = {'RMDT90': base.rmdt_value('90', d_max), 'RMDT75': base.rmdt_value('75', d_max),
            'H_30': lambda m: float(m['H_30']), 'H_60': lambda m: float(m['H_60']),
            'log_E_30': log_e(30), 'log_E_60': log_e(60)}
    rows = []
    for kernel in base.KERNELS:
        for name, fn in ends.items():
            family = [contrast(missions, kernel, a, b, name, fn, dup, n_boot) for a in RAW for b in BASELINES]
            family = [r for r in family if r]
            if family:
                for r, p in zip(family, base.stats.holm([r['p'] for r in family])['p_adj']):
                    r.update(family='raw_vs_baseline', family_size=len(family), p_holm=float(p))
                rows += family
            if name.startswith('log_E'):
                extra = [contrast(missions, kernel, a, b, name, fn, dup, n_boot) for a, b in E_PAIRS]
                rows += [dict(r, family='uncorrected', family_size=0, p_holm=math.nan) for r in extra if r]
    return rows


def medians(missions, dup, n_boot):
    rows = []
    for kernel in base.KERNELS:
        for method in base.METHOD_ORDER:
            ms = [m for m in missions if m['kernel'] == kernel and m['method'] == method]
            if not ms:
                continue
            row = dict(kernel=kernel, method=method, n_missions=len(ms))
            for key in [f'{e}_{d}' for e in ('Earc', 'Epar') for d in HORIZONS]:
                v = {(m['shape'], m['seed']): m[key] for m in ms if math.isfinite(m[key])}
                ci = base.stats.cluster_bootstrap_ci(base.two_step_unit_means(v, dup)[1], n_boot=n_boot)
                row.update({key: ci['estimate'], f'{key}_lo': ci['lo'], f'{key}_hi': ci['hi']})
            rows.append(row)
    return rows


def rank_agreement(missions, dup, n_boot, d=60):
    """Spearman over methods between E_truth and the belief error, one value per density."""
    rows = []
    for kernel in base.KERNELS:
        per_method = {}
        for method in base.METHOD_ORDER:
            v = {(m['shape'], m['seed']): (m[f'Earc_{d}'], m[f'H_{d}']) for m in missions
                 if m['kernel'] == kernel and m['method'] == method
                 and math.isfinite(m[f'Earc_{d}']) and math.isfinite(float(m[f'H_{d}']))}
            if v:
                per_method[method] = [dict(zip(*base.two_step_unit_means({k: x[i] for k, x in v.items()}, dup)[:2]))
                                      for i in (0, 1)]
        if len(per_method) < 3:
            continue
        units = sorted(set.intersection(*(set(v[0]) for v in per_method.values())))
        rho = [spearmanr([v[0][u] for v in per_method.values()], [v[1][u] for v in per_method.values()]).statistic
               for u in units]
        ci = base.stats.cluster_bootstrap_ci(rho, n_boot=n_boot)
        rows.append(dict(kernel=kernel, horizon=d, n_methods=len(per_method), n_units=len(units),
                         median_rho=ci['estimate'], ci_lo=ci['lo'], ci_hi=ci['hi'],
                         min_rho=min(rho), max_rho=max(rho), n_positive=int(sum(r > 0 for r in rho))))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', default='e1_1_main_val')
    p.add_argument('--out', required=True, type=pathlib.Path, help='new output directory')
    p.add_argument('--n_boot', type=int, default=10_000)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=False)
    from research_2026_12 import run_blind_missions as rbm
    import json
    import solver_adapters as sa
    run = base.RUNS_ROOT / a.run
    cfg = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))['identity']['config']
    coeffs = {name: sa.compute_phi_k(truth) for name, truth in
              rbm.load_shape_set(cfg['shape_set'], None, cfg['sensor']['truth_res'])}
    missions = base.read_csv(run / 'analysis' / 'missions.csv')
    require_complete(missions)
    for m in missions:
        npz, _ = rbm.mission_paths(run, m['kernel'], m['shape'], m['seed'], m['method'])
        with np.load(npz) as rec:
            m.update(path_errors(rec['path_xy'], coeffs[m['shape']]))
    keys = ['kernel', 'shape', 'seed', 'method'] + [f'{e}_{d}' for e in ('Earc', 'Epar') for d in HORIZONS]
    base.write_csv(a.out / 'e_truth.csv', [{k: m[k] for k in keys} for m in missions])
    dup = base.DEFAULT_DUPLICATES if cfg['shape_set'] == 'VAL' else {}
    base.write_csv(a.out / 'medians.csv', medians(missions, dup, a.n_boot))
    base.write_csv(a.out / 'contrasts.csv', all_contrasts(missions, cfg['d_max'], dup, a.n_boot))
    base.write_csv(a.out / 'rank_agreement.csv', rank_agreement(missions, dup, a.n_boot))
    print(f'wrote {a.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
