"""E1.9 analysis: classical ergodic feedback (smc) and informed non-ergodic TSP (tsp_ucb) vs E1.1.

Pre-registered before any GPU run (decisions.md 24.12.2026):
  - Differences smc - X are paired on (shape, seed), averaged per shape, duplicates merged (24 VAL units);
    lower is better, so a negative value favours smc.
  - Two primary families of 6 two-sided Wilcoxon tests (X in {dit630@0, lin+A100, igreedy}; both kernels),
    Holm-corrected within each family: F-E19-RMDT90 and F-E19-mean_H.
  - Everything else (including all tsp_ucb contrasts and smc vs remaining arms) is exploratory without Holm.

    python thesis_architecture/research_2026_12/analyze_e1_smc_tsp.py --base e1_1_main_val --ext e1_9_smc_tsp_val
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import analyze_e1_factorial as fac  # noqa: E402
from research_2026_12 import run_blind_smc_tsp as runner  # noqa: E402

base = fac.base
PRIMARY_REF = ('dit630@0', 'lin+A100', 'igreedy')
REFS = base.METHOD_ORDER
NEW = runner.METHODS
ENDPOINTS = ('RMDT90', 'RMDT75') + tuple(fac.PHASES) + ('H_60',)


def analyse(missions, horizons, duplicates, n_boot: int) -> dict:
    values = fac.endpoint_values(missions, horizons)
    for r in horizons:
        if r['D'] == 60 and np.isfinite(r['hellinger']):
            values[r['kernel'], r['method']].setdefault('H_60', {})[r['shape'], r['seed']] = r['hellinger']
    for r in missions:
        values[r['kernel'], r['method']].setdefault('last_observed', {})[r['shape'], r['seed']] = r['last_observed']

    def row(k, a, b, e, family):
        if e == 'H_60':
            left, right = (values[k, m].get(e, {}) for m in (a, b))
            pairs = left.keys() & right.keys()
            missing = len(values[k, a]['last_observed']) - len(pairs)
            if not pairs:
                return dict(kernel=k, effect=f'{a}_vs_{b}', endpoint=e, family=family,
                            n_pairs=0, n_units=0, short_window_pairs=missing, p=1.0)
            paired = {(k, m): {e: {key: data[key] for key in pairs}}
                      for m, data in ((a, left), (b, right))}
            result = fac.effect_row(paired, k, f'{a}_vs_{b}', [(1, a), (-1, b)], e,
                                    duplicates, n_boot, family=family, short_window_pairs=missing)
            if missing:
                result.update(p_observed=result['p'], p=1.0)
            return result
        return fac.effect_row(values, k, f'{a}_vs_{b}', [(1, a), (-1, b)], e, duplicates, n_boot, family=family)

    primary = []
    for e in fac.PRIMARY:
        fam = [row(k, 'smc', b, e, f'F-E19-{e}') for k in base.KERNELS for b in PRIMARY_REF]
        h = base.stats.holm([r['p'] for r in fam])
        for r, p, rej in zip(fam, h['p_adj'], h['reject']):
            r.update(family_size=len(fam), p_holm=float(p), reject_holm=bool(rej))
        primary += fam

    pairs = [(a, b) for a in NEW for b in REFS] + [('tsp_ucb', 'smc')]
    explo = [row(k, a, b, e, 'exploratory') for k in base.KERNELS for a, b in pairs for e in ENDPOINTS]

    cells = []
    for k in base.KERNELS:
        for m in NEW + REFS:
            ms = [r for r in missions if (r['kernel'], r['method']) == (k, m)]
            units, rec, _ = base.two_step_unit_means(
                {(r['shape'], r['seed']): float(r['rec90']) for r in ms}, duplicates
            )
            c = dict(
                kernel=k, method=m, n=len(ms), n_units=len(units),
                share_rec90=float(np.mean(rec)),
                mission_share_rec90=float(np.mean([r['rec90'] for r in ms])),
            )
            for e in ENDPOINTS:
                observations = values[k, m].get(e, {})
                _, u, _ = base.two_step_unit_means(observations, duplicates)
                c.update({f'{e}_median': float(np.median(u)) if u.size else np.nan,
                          f'{e}_mean': float(np.mean(u)) if u.size else np.nan,
                          f'{e}_n': len(observations), f'{e}_n_units': len(u)})
            cells.append(c)
    return dict(e19_primary=primary, e19_exploratory=explo, e19_cells=cells)


def check_protocol(man_a, man_b, cfg_a, cfg_b) -> None:
    """Require shared E1.1 protocol plus exact E1.9 smc/tsp_ucb extension parameters."""
    fac.check_compatible(man_a, man_b, cfg_a, cfg_b)
    cfg = man_b['identity']['config']
    registered = dict(
        version='smc_tsp_v1',
        methods=['smc', 'tsp_ucb'],
        smc_step=runner.SMC_STEP,
        smc_headings=runner.SMC_HEADINGS,
        tsp_n_points=runner.TSP_N_POINTS,
        tsp_min_dist=runner.TSP_MIN_DIST,
        tsp_source=runner.TSP_SOURCE,
        tsp_fill=runner.TSP_FILL,
    )
    if (cfg['shape_set'] != 'VAL' or cfg['obstacles'] != 'none' or cfg.get('extension') != registered
            or cfg_b['d_max'] != 60 or cfg_b['step'] != 1 or cfg_b['ak_rule'] != 'causal'):
        raise ValueError('unexpected E1.9 protocol')


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--base', default='e1_1_main_val')
    p.add_argument('--ext', default='e1_9_smc_tsp_val')
    p.add_argument('--out', default='', help='default: <ext run>/analysis/smc_tsp')
    p.add_argument('--n_boot', type=int, default=10_000)
    a = p.parse_args(argv)
    man_a, cfg_a, ms_a, hz_a = fac.read_run(a.base)
    man_b, cfg_b, ms_b, hz_b = fac.read_run(a.ext)
    check_protocol(man_a, man_b, cfg_a, cfg_b)
    from research_2026_12 import run_blind_missions as rbm
    cfg = man_b['identity']['config']
    shapes = {s for s, _ in rbm.load_shape_set('VAL', None, cfg['sensor']['truth_res'])}
    ms, hz = ([r for r in x if r['method'] in REFS] + [r for r in y if r['method'] in NEW]
              for x, y in ((ms_a, ms_b), (hz_a, hz_b)))
    fac.validate_panel(ms, hz, NEW + REFS, shapes)
    tables = analyse(ms, hz, base.DEFAULT_DUPLICATES, a.n_boot)
    out = pathlib.Path(a.out) if a.out else base.RUNS_ROOT / a.ext / 'analysis' / 'smc_tsp'
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        base.write_csv(out / f'{name}.csv', rows)
    for r in tables['e19_primary']:
        print(f"[E1.9] {r['family']} {r['kernel']} {r['effect']}: {r['median_diff']:+.4g} "
              f"[{r['ci_lo']:+.4g}, {r['ci_hi']:+.4g}] p_holm={r['p_holm']:.3g}")
    print(f'[E1.9] wrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
