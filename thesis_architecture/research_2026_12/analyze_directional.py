"""Directional confirmation of the primary families on CONF25 (plan section 5, [R1-m3], [R2]; #90).

One-sided Wilcoxon tests in the direction of the VAL screening median, Holm over the complete original
family (F1: 10, F2a: 3, F2b: 9, F2c: 3). A VAL median of zero gives no directional hypothesis: the position
stays in the family with p = 1 and testable = False. Directions come only from the stored VAL tables.

The CONF25 unit differences are recomputed from the raw tables and must reproduce the stored two-sided
medians and p-values; the two-sided tables and F1-raw are not changed. For E2.5 the rule was made precise
after the data were seen, so its output is marked timing = 'post hoc'. For E1.6 it was fixed beforehand.

    python research_2026_12/analyze_directional.py --family F2 --out <new dir>
    python research_2026_12/analyze_directional.py --family F1 --out <new dir>     (after E1.6)
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
from scipy.stats import wilcoxon

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import analyze_e1_conf as e1conf  # noqa: E402
from research_2026_12 import analyze_e1_stats as e1  # noqa: E402
from research_2026_12 import analyze_e2 as e2  # noqa: E402
from research_2026_12.stats import holm, paired_unit_differences, wilcoxon_units  # noqa: E402

SIZES = dict(F1=10, F2a=3, F2b=9, F2c=3, E1e_RMDT90=12, E1e_logE60=12,   # E1e_*: analyze_e1_truth_conf.py
             E1f_R1=10, E1f_R2=12)                                       # E1f_*: analyze_e1_info_conf.py
TOL = 1e-9


def one_sided(d, sign):
    """P-value of H1 'differences lie on the side of ``sign``'; zeros dropped as in stats.wilcoxon_units."""
    nz = np.asarray(d, float)
    nz = nz[nz != 0]
    if sign == 0 or not nz.size:
        return 1.0
    return float(wilcoxon(nz, zero_method='wilcox', alternative='less' if sign < 0 else 'greater').pvalue)


def directional_family(family, val, conf, diffs, timing):
    """val, conf: {key: stored two-sided row}; diffs: {key: CONF25 unit differences}. One complete family."""
    if not len(val) == SIZES[family] or not set(val) == set(conf) == set(diffs):
        raise ValueError(f'{family} needs all {SIZES[family]} positions in VAL, CONF25 and the raw data')
    rows = []
    for key, d in diffs.items():
        v, c, two = val[key], conf[key], wilcoxon_units(d)
        if abs(np.median(d) - float(c['median_diff'])) > TOL or abs(two['p'] - float(c['p'])) > TOL:
            raise ValueError(f'{family} {key}: recomputed differences do not match the stored two-sided row')
        vm = float(v['median_diff'])
        sign = 0 if abs(vm) <= TOL else int(np.sign(vm))
        rows.append(dict(family=family, family_size=SIZES[family], position=' | '.join(key), timing=timing,
                         val_median=vm, val_p_holm=float(v['p_holm']),
                         val_direction={-1: 'lower', 0: 'none', 1: 'higher'}[sign], testable=sign != 0,
                         conf_median=float(c['median_diff']), conf_lo=float(c['ci_lo']), conf_hi=float(c['ci_hi']),
                         n_units=len(d), n_lower=int(np.sum(d < 0)), n_higher=int(np.sum(d > 0)),
                         p_two_sided=two['p'], p_one_sided=one_sided(d, sign)))
    h = holm([r['p_one_sided'] for r in rows])
    for r, p, reject in zip(rows, h['p_adj'], h['reject']):
        r.update(p_holm=float(p), confirmed=bool(reject))
    return rows


def f2_diffs(curves, thresholds):
    """CONF25 unit differences of F2a-F2c with the registered definitions of analyze_e2.primary."""
    cur, h = e2.Curves(curves), e2.hits(thresholds, 16, 'E_arclen', 1.5)
    unit = lambda x, y: paired_unit_differences(x, y)[1]                                  # noqa: E731
    raw = lambda m: cur.values(m, 1, None, 0, 'log_ratio_E_arclen')                       # noqa: E731
    smooth = {s: e2.smooth_ratio(cur, 'dit630', 1, s, e2.HORIZON[s], 'jerk_constant') for s in e2.HORIZON}
    return dict(
        F2a={('none', n, 'tsp_fill'): unit(raw(n), raw('tsp_fill')) for n in e2.NETS},
        F2b={(s, n, 'ray'): unit(e2.iterations(h[s, n]), e2.iterations(h[s, 'ray']))
             for s in e2.HORIZON for n in e2.NETS},
        F2c={(s, 'dit630', 'own start'): unit(x, dict.fromkeys(x, 0.0)) for s, x in smooth.items()})


def f1_diffs(missions, d_max=60.0):
    fn = e1.rmdt_value('90', d_max)
    return {(k, a, b): e1.paired_unit_diffs(e1.mission_values(missions, k, a, fn),
                                            e1.mission_values(missions, k, b, fn), {})[1]
            for k in e1.KERNELS for a, b in e1.PRIMARY_CONTRASTS}


def index(rows, columns):
    out = {tuple(r[c] for c in columns): r for r in rows}
    if len(out) != len(rows):
        raise ValueError('duplicate contrast rows')
    return out


def run_f2(tables, run):
    val, conf = (e2.read(tables / s / 'primary.csv') for s in ('val', 'conf'))
    diffs = f2_diffs(e2.read(run / 'curves.csv'), e2.read(run / 'thresholds.csv'))
    cols = ('solver', 'a', 'b')
    return [r for f in diffs for r in directional_family(
        f, index([x for x in val if x['family'] == f], cols), index([x for x in conf if x['family'] == f], cols),
        diffs[f], 'post hoc')]


def run_f1(val_run, conf_run):
    _, val = e1conf.read_panel(val_run / 'analysis', 'VAL')
    cfg, conf = e1conf.read_panel(conf_run / 'analysis', 'CONF25')
    missions = e1.read_csv(conf_run / 'analysis' / 'missions.csv')
    e1conf.check_missions(missions, cfg['truth_sha256'])
    cols = ('kernel', 'method_a', 'method_b')
    return directional_family('F1', index(val, cols), index(conf, cols), f1_diffs(missions), 'preregistered')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--family', required=True, choices=('F1', 'F2'))
    p.add_argument('--out', required=True, help='new output directory')
    p.add_argument('--e2_tables', default=str(e2.RUNS.parent / 'e2_main'), help='directory with val/ and conf/')
    p.add_argument('--e2_conf_run', default='e2_5_curves_conf')
    p.add_argument('--e1_val_run', default='e1_1_main_val')
    p.add_argument('--e1_conf_run', default='e1_6_conf')
    a = p.parse_args(argv)
    if a.family == 'F2':
        rows = run_f2(pathlib.Path(a.e2_tables), e2.RUNS / a.e2_conf_run)
    else:
        rows = run_f1(e2.RUNS / a.e1_val_run, e2.RUNS / a.e1_conf_run)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    e2.write(out / f'{a.family.lower()}_directional.csv', rows)
    for r in rows:
        print(f"[{r['family']}] {r['position']}: VAL {r['val_direction']}, CONF25 {r['conf_median']:+.3f}, "
              f"p1={r['p_one_sided']:.3g} p_holm={r['p_holm']:.3g} confirmed={r['confirmed']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
