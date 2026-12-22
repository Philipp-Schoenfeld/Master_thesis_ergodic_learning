"""E1.8 analysis: GP-consistent greedy information baseline (gpmi1, gpmi4) against the E1.1 missions.

Registered before the data (decisions.md 22.12.2026, #96). Differences gpmi1 - X are paired on (shape, seed),
averaged per shape, duplicates merged (24 VAL units); lower is better, so a negative value favours gpmi1.
Two families of 6 two-sided tests (X = igreedy, dit630@0, dit630+A25; both kernels), Holm within each: RMDT90
and mean H over D = 1..60. Everything else, including all gpmi4 rows, is exploratory without Holm.

    python research_2026_12/analyze_e1_gpmi.py --base e1_1_main_val --ext e1_8_gpmi_val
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

base = fac.base
PRIMARY_REF = ('igreedy', 'dit630@0', 'dit630+A25')
REFS = PRIMARY_REF + ('old500@0', 'unet630@0', 'lin+A100', 'lawn', 'cgreedy')
NEW = ('gpmi1', 'gpmi4')
ENDPOINTS = ('RMDT90', 'RMDT75') + tuple(fac.PHASES)


def analyse(missions, horizons, duplicates, n_boot):
    values = fac.endpoint_values(missions, horizons)
    for r in missions:
        values[r['kernel'], r['method']].setdefault('last_observed', {})[r['shape'], r['seed']] = r['last_observed']

    def row(k, a, b, e, family):
        return fac.effect_row(values, k, f'{a}_vs_{b}', [(1, a), (-1, b)], e, duplicates, n_boot, family=family)
    primary = []
    for e in fac.PRIMARY:
        fam = [row(k, 'gpmi1', b, e, f'F-E18-{e}') for k in base.KERNELS for b in PRIMARY_REF]
        h = base.stats.holm([r['p'] for r in fam])
        for r, p, rej in zip(fam, h['p_adj'], h['reject']):
            r.update(family_size=len(fam), p_holm=float(p), reject_holm=bool(rej))
        primary += fam
    pairs = [(a, b) for a in NEW for b in REFS] + [('gpmi4', 'gpmi1')]
    explo = [row(k, a, b, e, 'exploratory') for k in base.KERNELS for a, b in pairs for e in ENDPOINTS]
    cells = []
    for k in base.KERNELS:
        for m in NEW + REFS:
            ms = [r for r in missions if (r['kernel'], r['method']) == (k, m)]
            units, rec, _ = base.two_step_unit_means(
                {(r['shape'], r['seed']): float(r['rec90']) for r in ms}, duplicates)
            c = dict(kernel=k, method=m, n=len(ms), n_units=len(units), share_rec90=float(np.mean(rec)),
                     mission_share_rec90=float(np.mean([r['rec90'] for r in ms])))
            for e in ENDPOINTS:
                _, u, _ = base.two_step_unit_means(values[k, m][e], duplicates)
                c.update({f'{e}_median': float(np.median(u)), f'{e}_mean': float(np.mean(u))})
            cells.append(c)
    return dict(e18_primary=primary, e18_exploratory=explo, e18_cells=cells)


def check_protocol(man_a, man_b, cfg_a, cfg_b):
    """Require the registered look-aheads and heading count as well as the shared E1.1 protocol."""
    fac.check_compatible(man_a, man_b, cfg_a, cfg_b)
    cfg = man_b['identity']['config']
    registered = dict(version='gpmi_v1', methods={'gpmi1': 1, 'gpmi4': 4}, headings=32)
    if (cfg['shape_set'] != 'VAL' or cfg['obstacles'] != 'none' or cfg.get('extension') != registered
            or cfg_b['d_max'] != 60 or cfg_b['step'] != 1 or cfg_b['ak_rule'] != 'causal'):
        raise ValueError('unexpected E1.8 protocol')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--base', default='e1_1_main_val')
    p.add_argument('--ext', default='e1_8_gpmi_val')
    p.add_argument('--out', default='', help='default: <ext run>/analysis/gpmi')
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
    out = pathlib.Path(a.out) if a.out else base.RUNS_ROOT / a.ext / 'analysis' / 'gpmi'
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        base.write_csv(out / f'{name}.csv', rows)
    for r in tables['e18_primary']:
        print(f"[E1.8] {r['family']} {r['kernel']} {r['effect']}: {r['median_diff']:+.4g} "
              f"[{r['ci_lo']:+.4g}, {r['ci_hi']:+.4g}] p_holm={r['p_holm']:.3g}")
    print(f'[E1.8] wrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
