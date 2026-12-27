"""E1.9 supplement (descriptive, rule in decisions.md 27.12.2026 18:26). CPU, read-only on the runs.

1. e_truth.csv / e_truth_contrasts.csv: ergodicity of the driven path against the hidden truth for smc and
   tsp_ucb, with the functions of analyze_e1_truth.py, paired with the reviewed E1.1 values. No tests.
2. rates.csv: planning time per round (contended missions excluded) and information gain per metre.
3. families.csv: RMDT90 differences of smc and tsp_ucb per shape family.
4. recheck.csv: the 12 registered contrasts recomputed from missions.csv/horizons.csv without the analysis module.
5. vs_best.csv: tsp_ucb and smc against the best methods of E1.4 and E1.8. Added after seeing the results, so
   post hoc; p-values are uncorrected.

    .venv/Scripts/python.exe thesis_architecture/research_2026_12/e19_supplement.py --out <new dir>
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import re
import sys

import numpy as np
from scipy.stats import wilcoxon

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import analyze_e1_stats as base  # noqa: E402
from research_2026_12 import analyze_e1_truth as truth  # noqa: E402

BASE, EXT, NEW = 'e1_1_main_val', 'e1_9_smc_tsp_val', ('smc', 'tsp_ucb')
REFS = ('dit630@0', 'lin+A100', 'igreedy')
BEST = {'e1_8_gpmi_val': ('gpmi1',), 'e1_4_factorial_val': ('dit630+S60', 'lin+S60')}


def family(shape: str) -> str:
    s = re.sub(r'^rand_|(_complex)?_\d+$', '', shape)
    return {'gmm': 'gmm', 'ana_poly': 'analytic', 'organic': 'organic'}.get(s, 'glyph')


def ci_row(diffs, n_boot):
    """Two-step unit means (duplicate density merged) and median with cluster bootstrap CI."""
    units, d, _ = base.two_step_unit_means(diffs, base.DEFAULT_DUPLICATES)
    ci = base.stats.cluster_bootstrap_ci(d, n_boot=n_boot)
    return dict(n_pairs=len(diffs), n_units=len(units), median=ci['estimate'], lo=ci['lo'], hi=ci['hi'],
                n_negative=int(np.sum(d < 0)))


def e_truth(root):
    """E_truth rows of E1.1 (stored, reviewed) plus the two new methods (computed here)."""
    from research_2026_12 import run_blind_missions as rbm  # adds the solver paths
    import solver_adapters as sa
    rows = base.read_csv(root / BASE / 'analysis/stats_truth/e_truth.csv')
    cfg = json.loads((root / EXT / 'manifest.json').read_text(encoding='utf-8'))['identity']['config']
    coeffs = {n: sa.compute_phi_k(t) for n, t in rbm.load_shape_set('VAL', None, cfg['sensor']['truth_res'])}
    new = []
    for m in base.read_csv(root / EXT / 'analysis/missions.csv'):
        npz, _ = rbm.mission_paths(root / EXT, m['kernel'], m['shape'], m['seed'], m['method'])
        with np.load(npz) as rec:
            new.append(dict({k: m[k] for k in ('kernel', 'shape', 'seed', 'method')},
                            **truth.path_errors(rec['path_xy'], coeffs[m['shape']])))
    # The recomputation of one stored E1.1 mission guards against a wrong truth resolution.
    r = next(x for x in rows if x['method'] == 'igreedy')
    npz, _ = rbm.mission_paths(root / BASE, r['kernel'], r['shape'], r['seed'], r['method'])
    with np.load(npz) as rec:
        check = truth.path_errors(rec['path_xy'], coeffs[r['shape']])['Earc_60']
    if not math.isclose(check, r['Earc_60'], rel_tol=1e-6):
        raise ValueError(f'E_truth differs from the stored E1.1 value: {check} vs {r["Earc_60"]}')
    return rows, new


def by_key(rows, kernel, method, fn):
    return {(r['shape'], r['seed']): fn(r) for r in rows if (r['kernel'], r['method']) == (kernel, method)}


def paired(rows, kernel, a, b, fn):
    x, y = by_key(rows, kernel, a, fn), by_key(rows, kernel, b, fn)
    return {k: x[k] - y[k] for k in x if k in y and math.isfinite(x[k] - y[k])}


def rates(info, missions, methods, n_boot):
    contended = {(m['kernel'], m['shape'], m['seed'], m['method']) for m in missions if m['contended']}
    out = []
    for kernel in base.KERNELS:
        for meth in methods:
            rs = [r for r in info if (r['kernel'], r['method']) == (kernel, meth)]
            clean = [r for r in rs if (kernel, r['shape'], r['seed'], meth) not in contended]
            gain, dist = collections.defaultdict(float), collections.defaultdict(float)
            for r in rs:
                gain[r['shape'], r['seed']] += r['info_gain']
                dist[r['shape'], r['seed']] += r['realized_len']
            ci = ci_row({k: gain[k] / dist[k] for k in gain}, n_boot)
            out.append(dict(kernel=kernel, method=meth, n_missions=len(gain),
                            n_clean=len({(r['shape'], r['seed']) for r in clean}),
                            t_plan_median=float(np.median([r['t_plan'] for r in clean])),
                            round_len_median=float(np.median([r['realized_len'] for r in rs])),
                            gain_per_m_rounds=float(np.median([r['info_gain_per_m'] for r in rs])),
                            gain_per_m_mission=ci['median'], lo=ci['lo'], hi=ci['hi']))
    return out


def recheck(missions, horizons):
    """Registered families from scratch: seed mean, duplicate density merged, two-sided Wilcoxon, Holm."""
    vals = {'RMDT90': {}, 'mean_H': collections.defaultdict(list)}
    for m in missions:
        vals['RMDT90'][m['kernel'], m['method'], m['shape'], m['seed']] = (
            min(float(m['time90']), 60.0) if m['rec90'] else 60.0)
    for h in horizons:
        if 1 <= h['D'] <= 60:
            vals['mean_H'][h['kernel'], h['method'], h['shape'], h['seed']].append(h['hellinger'])
    vals['mean_H'] = {k: float(np.mean(v)) for k, v in vals['mean_H'].items()}
    out = []
    for end, table in vals.items():
        fam = []
        for kernel in base.KERNELS:
            for ref in REFS:
                per = collections.defaultdict(list)
                for (k, m, s, seed), v in table.items():
                    if (k, m) == (kernel, 'smc'):
                        per[s].append(v - table[kernel, ref, s, seed])
                d = {s: float(np.mean(v)) for s, v in per.items()}
                d['A'] = (d['A'] + d.pop('greek_upper_0')) / 2
                x = np.round(list(d.values()), 12)
                fam.append(dict(endpoint=end, kernel=kernel, reference=ref, n_units=len(x),
                                median_diff=float(np.median(x)), n_smc_better=int(np.sum(x < 0)),
                                p=float(wilcoxon(x[x != 0]).pvalue)))
        run = 0.0
        for i, r in enumerate(sorted(fam, key=lambda r: r['p'])):
            run = max(run, min(1.0, r['p'] * (len(fam) - i)))
            r['p_holm'] = run
        out += fam
    return out


def vs_best(missions, horizons, root, n_boot):
    """Post hoc: both new methods against the best methods of the other runs (same pairs, same units)."""
    missions, horizons = list(missions), list(horizons)
    for run, methods in BEST.items():
        missions += [m for m in base.read_csv(root / run / 'analysis/missions.csv') if m['method'] in methods]
        horizons += [h for h in base.read_csv(root / run / 'analysis/horizons.csv') if h['method'] in methods]
    out = []
    for kernel in base.KERNELS:
        for meth in NEW:
            for ref in ('igreedy', 'dit630@0') + tuple(m for ms in BEST.values() for m in ms):
                sel = [h for h in horizons if h['kernel'] == kernel and h['method'] in (meth, ref)]
                diffs = {'RMDT90': paired(missions, kernel, meth, ref, base.rmdt_value('90', 60.0))}
                for D in (10, 20, 30, 45, 60):
                    diffs[f'H_{D}'] = paired([h for h in sel if h['D'] == D], kernel, meth, ref,
                                             lambda r: r['hellinger'])
                for end, d in diffs.items():
                    x = np.round(base.two_step_unit_means(d, base.DEFAULT_DUPLICATES)[1], 12)
                    p = float(wilcoxon(x[x != 0]).pvalue) if np.any(x) else 1.0
                    out.append(dict(kernel=kernel, method=meth, reference=ref, endpoint=end, **ci_row(d, n_boot),
                                    p_uncorrected=p))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--out', required=True, type=pathlib.Path, help='new output directory')
    p.add_argument('--n_boot', type=int, default=10_000)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=False)
    root = base.RUNS_ROOT
    def both(name):
        return (base.read_csv(root / BASE / 'analysis' / name) + base.read_csv(root / EXT / 'analysis' / name))
    missions, horizons, info = both('missions.csv'), both('horizons.csv'), both('rounds_info.csv')

    base.write_csv(a.out / 'recheck.csv', recheck(missions, horizons))
    base.write_csv(a.out / 'vs_best.csv', vs_best(missions, horizons, root, a.n_boot))
    base.write_csv(a.out / 'rates.csv', rates(info, missions, NEW + REFS + ('cgreedy', 'lawn'), a.n_boot))
    rmdt = base.rmdt_value('90', 60.0)
    fams = sorted({family(m['shape']) for m in missions})
    rows = []
    for kernel in base.KERNELS:
        for meth in NEW:
            for ref in REFS:
                d = paired(missions, kernel, meth, ref, rmdt)
                rows += [dict(kernel=kernel, method=meth, reference=ref, family=f,
                              **ci_row({k: v for k, v in d.items() if family(k[0]) == f}, a.n_boot)) for f in fams]
    base.write_csv(a.out / 'families.csv', rows)

    old, new = e_truth(root)
    base.write_csv(a.out / 'e_truth.csv', new)
    rows = []
    for kernel in base.KERNELS:
        for meth in NEW + REFS + ('lawn', 'old500@0'):
            v = {k: x for k, x in by_key(old + new, kernel, meth, lambda r: r['Earc_60']).items() if math.isfinite(x)}
            rows.append(dict(kernel=kernel, method=meth, reference='', scale='value', **ci_row(v, a.n_boot)))
        for meth in NEW:
            for ref in REFS + (('smc',) if meth != 'smc' else ()):
                c = ci_row(paired(old + new, kernel, meth, ref, lambda r: math.log(r['Earc_60'])), a.n_boot)
                c.update({k: math.exp(c[k]) for k in ('median', 'lo', 'hi')})
                rows.append(dict(kernel=kernel, method=meth, reference=ref, scale='factor', **c))
    base.write_csv(a.out / 'e_truth_contrasts.csv', rows)
    print(f'[E1.9 supplement] wrote {a.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
