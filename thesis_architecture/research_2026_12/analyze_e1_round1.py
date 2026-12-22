"""E1.1d (exploratory): what do 25 refinement steps change in round 1 of the blind missions?

Round 1 is the only exactly paired round: raw (`X@0`) and refined (`X+A25`) missions share the start,
the planning target and the random streams of the 16 raw candidates (checked: equal best raw energy,
which does not prove that all 16 are identical). Later rounds are planned from different beliefs.
Per network and kernel, over base shapes (seeds averaged, duplicate
density merged), refined minus raw:
    planning energy of the driven prefix (log ratio), Hellinger(truth, belief) after the round, joint GP
    information gain of the round (per unit length), driven length;
plus the Spearman correlation over base shapes between the energy change and the Hellinger change.
Exploratory: no Holm correction, the question was raised by the E1.1 results.

    python research_2026_12/analyze_e1_round1.py --run e1_1_main_val
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
from scipy.stats import spearmanr

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import analyze_e1_stats as base  # noqa: E402

NETS = ('dit630', 'unet630', 'old500', 'selfsup')
OUTCOMES = ('log_E_plan', 'hellinger', 'info_gain', 'info_gain_per_m', 'realized_len')
INIT_RTOL = 1e-5


def first_round(rounds, info):
    """{(kernel, method): {(shape, seed): row}} with the planner and the belief quantities of round 1."""
    extra = {}
    for r in info:
        if r['round'] == 0:
            key = r['kernel'], r['method'], r['shape'], r['seed']
            if key in extra:
                raise ValueError(f'duplicate first-round information for {key}')
            extra[key] = r
    out = {}
    for r in rounds:
        if r['round'] != 0:
            continue
        key = r['kernel'], r['method'], r['shape'], r['seed']
        i = extra.pop(key, None)
        if i is None:
            raise ValueError(f'duplicate or unmatched first round for {key}')
        out.setdefault((r['kernel'], r['method']), {})[r['shape'], r['seed']] = dict(
            E_init=r['E_init_best'], log_E_plan=np.log(r['E_ref_best']) if r['E_ref_best'] > 0 else np.nan,
            hellinger=r['hellinger'], realized_len=r['realized_len'], info_gain=i['info_gain'],
            info_gain_per_m=i['info_gain_per_m'])
    if extra:
        raise ValueError('unmatched first-round information')
    return out


def contrast(raw, refined, duplicates, n_boot):
    if raw.keys() != refined.keys():
        raise ValueError('unpaired missions')
    e_raw, e_ref = (np.array([x[k]['E_init'] for k in raw], float) for x in (raw, refined))
    if not (np.isfinite(e_raw).all() and np.isfinite(e_ref).all() and (e_raw > 0).all()):
        raise ValueError('invalid raw energies in round 1')
    dev = float((np.abs(e_raw - e_ref) / e_raw).max())
    if dev > INIT_RTOL:
        raise ValueError(f'round 1 is not paired: raw energies differ by {dev:.2g}')
    rows, diffs = [], {}
    for name in OUTCOMES:
        if not all(np.isfinite(row[name]) for arm in (raw, refined) for row in arm.values()):
            raise ValueError(f'invalid first-round outcome: {name}')
        _, d = base.paired_unit_diffs({k: v[name] for k, v in refined.items()},
                                      {k: v[name] for k, v in raw.items()}, duplicates)
        diffs[name] = d
        ci = base.stats.cluster_bootstrap_ci(d, n_boot=n_boot)
        rows.append(dict(outcome=name, n_units=len(d), n_pairs=len(raw), median_diff=ci['estimate'],
                         ci_lo=ci['lo'], ci_hi=ci['hi'], n_refined_lower=int((d < 0).sum()),
                         p=base.stats.wilcoxon_units(d)['p']))
    rho = spearmanr(diffs['log_E_plan'], diffs['hellinger'])
    for r in rows:
        r.update(spearman_E_vs_H=float(rho.statistic), spearman_p=float(rho.pvalue))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', default='e1_1_main_val')
    p.add_argument('--n_boot', type=int, default=10_000)
    a = p.parse_args(argv)
    run = base.RUNS_ROOT / a.run
    data = first_round(base.read_csv(run / 'rounds.csv'), base.read_csv(run / 'analysis/rounds_info.csv'))
    config = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))['identity']['config']
    dup = base.DEFAULT_DUPLICATES if config['shape_set'] == 'VAL' else {}
    rows = []
    for k in base.KERNELS:
        for net in NETS:
            if (k, f'{net}@0') in data and (k, f'{net}+A25') in data:
                rows += [dict(kernel=k, net=net, **r) for r in
                         contrast(data[k, f'{net}@0'], data[k, f'{net}+A25'], dup, a.n_boot)]
    out = run / 'analysis' / 'stats' / 'round1_refinement.csv'
    base.write_csv(out, rows)
    for r in rows:
        print(f"{r['kernel']} {r['net']:8s} {r['outcome']:16s} {r['median_diff']:+.4f} [{r['ci_lo']:+.4f}, "
              f"{r['ci_hi']:+.4f}] lower {r['n_refined_lower']}/{r['n_units']} p={r['p']:.2g} "
              f"rho={r['spearman_E_vs_H']:+.2f}")
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
