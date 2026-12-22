"""CONF25 confirmation of the exploratory E1.1e contrasts (#100): raw networks vs baselines, and E_truth.

Rule fixed before the E1.6 run started (decisions.md 22.12.2026, #97/#100). Two families of 12 tests:
2 networks (dit630@0, old500@0) x 3 baselines (lin+A100, lawn, igreedy) x 2 kernels, endpoints RMDT90 and
log E_truth(60). One-sided Wilcoxon in the direction of the VAL median, Holm over all 12. Status per position:
  confirmed      CONF25 rejects after Holm and VAL was already significant after Holm
  conf_only      CONF25 rejects after Holm, but VAL had not been significant
  contradicted   CONF25 median on the other side with a two-sided p < 0.05 (uncorrected warning flag)
  not_confirmed  everything else; this is not evidence of equality
Also (descriptive): rank correlation of E_truth and belief error over the 8 methods that both panels share.

    python research_2026_12/analyze_e1_truth.py --run e1_6_conf --out <runs>/e1_6_conf/analysis/stats_truth
    python research_2026_12/analyze_e1_truth_conf.py --out <new dir>
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import analyze_directional as ad  # noqa: E402
from research_2026_12 import analyze_e1_conf as e1conf  # noqa: E402
from research_2026_12 import analyze_e1_stats as base  # noqa: E402
from research_2026_12 import analyze_e1_truth as truth  # noqa: E402

NETS = ('dit630@0', 'old500@0')
BASELINES = ('lin+A100', 'lawn', 'igreedy')
KEYS = [(k, a, b) for k in base.KERNELS for a in NETS for b in BASELINES]
ENDPOINTS = {'E1e_RMDT90': ('RMDT90', base.rmdt_value('90', 60.0)),
             'E1e_logE60': ('log_E_60', lambda m: math.log(m['Earc_60']))}


def select(contrasts, endpoint):
    """The 12 stored two-sided rows of one endpoint."""
    rows = [r for r in contrasts if r['family'] == 'raw_vs_baseline' and r['endpoint'] == endpoint
            and (r['kernel'], r['method_a'], r['method_b']) in KEYS]
    return ad.index(rows, ('kernel', 'method_a', 'method_b'))


def unit_diffs(missions, fn, dup):
    out = {}
    for k, a, b in KEYS:
        ms = truth.finite_pairs(missions, k, a, b, fn)
        out[k, a, b] = base.paired_unit_diffs(base.mission_values(ms, k, a, fn),
                                              base.mission_values(ms, k, b, fn), dup)[1]
    return out


def status(row):
    if row['confirmed']:
        return 'confirmed' if row['val_p_holm'] < 0.05 else 'conf_only'
    opposite = row['testable'] and row['conf_median'] * row['val_median'] < 0
    return 'contradicted' if opposite and row['p_two_sided'] < 0.05 else 'not_confirmed'


def evaluate(val_contrasts, conf_contrasts, conf_missions, dup):
    rows = []
    for family, (endpoint, fn) in ENDPOINTS.items():
        fam = ad.directional_family(family, select(val_contrasts, endpoint), select(conf_contrasts, endpoint),
                                    unit_diffs(conf_missions, fn, dup), 'preregistered')
        rows += [dict(r, endpoint=endpoint, status=status(r)) for r in fam]
    return rows


def load(run, tables):
    """missions.csv joined with e_truth.csv; both must describe exactly the same missions."""
    key = lambda r: (r['kernel'], r['shape'], r['seed'], r['method'])  # noqa: E731
    missions = base.read_csv(run / 'analysis' / 'missions.csv')
    energy = ad.index(base.read_csv(tables / 'e_truth.csv'), ('kernel', 'shape', 'seed', 'method'))
    if {key(m) for m in missions} != set(energy) or len(missions) != len(energy):
        raise ValueError(f'{tables} does not match the missions of {run}')
    return [{**m, **energy[key(m)]} for m in missions]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--val_run', default='e1_1_main_val')
    p.add_argument('--conf_run', default='e1_6_conf')
    p.add_argument('--tables', default='stats_truth', help='analyze_e1_truth.py output below <run>/analysis')
    p.add_argument('--n_boot', type=int, default=10_000)
    p.add_argument('--out', required=True, type=pathlib.Path, help='new output directory')
    a = p.parse_args(argv)
    val_run, conf_run = base.RUNS_ROOT / a.val_run, base.RUNS_ROOT / a.conf_run
    e1conf.read_panel(val_run / 'analysis', 'VAL')
    cfg, _ = e1conf.read_panel(conf_run / 'analysis', 'CONF25')
    val, conf = (load(r, r / 'analysis' / a.tables) for r in (val_run, conf_run))
    e1conf.check_missions(conf, cfg['truth_sha256'])
    contrasts = [base.read_csv(r / 'analysis' / a.tables / 'contrasts.csv') for r in (val_run, conf_run)]
    rows = evaluate(*contrasts, conf, {})
    shared = [m for m in val if m['method'] in e1conf.METHODS]
    ranks = [dict(r, panel=panel) for panel, ms, dup in
             (('VAL', shared, base.DEFAULT_DUPLICATES), ('CONF25', conf, {}))
             for r in truth.rank_agreement(ms, dup, a.n_boot)]
    a.out.mkdir(parents=True, exist_ok=False)
    base.write_csv(a.out / 'raw_vs_baselines_directional.csv', rows)
    base.write_csv(a.out / 'rank_agreement_shared.csv', ranks)
    for r in rows:
        print(f"[{r['family']}] {r['position']}: VAL {r['val_median']:+.3f}, CONF25 {r['conf_median']:+.3f} "
              f"[{r['conf_lo']:+.3f}, {r['conf_hi']:+.3f}] p_holm={r['p_holm']:.3g} {r['status']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
