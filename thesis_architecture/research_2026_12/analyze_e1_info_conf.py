"""CONF25 confirmation of the round-based findings of E1.1f (#110): RMRT90 contrasts and information measures.

Rule fixed before the E1.6 run started (decisions.md 23.12.2026, #110). Secondary endpoint.
  Contrasts   families R1 (10) and R2 (12, the two raw networks that E1.6 contains). One-sided Wilcoxon in the
              direction of the reviewed VAL median, Holm over the complete family. A VAL median of zero gives no
              direction (p = 1). Status labels as in analyze_e1_truth_conf.status.
  Statements  descriptive orderings of RMRT90 and signs of the rank correlations, checked on both panels over the
              same eight methods. They carry no p-value; 'holds' refers to the point estimates or to the interval.
              For belief change the criterion is a lower CI limit <= 0, not evidence of no association.

    python research_2026_12/analyze_e1_info.py --run e1_6_conf --duplicates=
    python research_2026_12/analyze_e1_info_conf.py --out <new dir>
    python research_2026_12/analyze_e1_info_conf.py --val_only --out <new dir>     (statements on VAL only)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import analyze_directional as ad  # noqa: E402
from research_2026_12 import analyze_e1_conf as e1conf  # noqa: E402
from research_2026_12 import analyze_e1_info as info  # noqa: E402
from research_2026_12 import analyze_e1_stats as base  # noqa: E402
from research_2026_12.analyze_e1_truth_conf import status  # noqa: E402

COLS = ('kernel', 'method_a', 'method_b')
RAW = ('dit630@0', 'old500@0')
POSITIONS = {f: [(k, a, b) for k in base.KERNELS for a, b in pairs if {a, b} <= e1conf.METHODS]
             for f, pairs in info.FAMILIES}


def rmrt_diffs(missions, positions, dup):
    """Unit differences of RMRT90, rounded like the reviewed two-sided test to keep exact rank ties."""
    fn = lambda m: m['rec']['k90']                                                         # noqa: E731
    vals = lambda k, x: info._values([m for m in missions                                  # noqa: E731
                                      if (m['kernel'], m['method']) == (k, x)], fn)
    return {(k, a, b): np.round(base.paired_unit_diffs(vals(k, a), vals(k, b), dup)[1], 12) for k, a, b in positions}


def confirm(val_table, conf_table, conf_missions):
    rows = []
    for fam, positions in POSITIONS.items():
        pick = lambda t: {k: r for k, r in ad.index([r for r in t if r['family'] == fam], COLS).items()  # noqa: E731
                          if k in positions}
        for r in ad.directional_family(f'E1f_{fam}', pick(val_table), pick(conf_table),
                                       rmrt_diffs(conf_missions, positions, {}), 'preregistered'):
            label = status(r)
            rows.append(dict(r, endpoint='RMRT90', status=label, conf_reject=r['confirmed'],
                             confirmed=label == 'confirmed'))
    return rows


def statements(missions, dup, n_boot):
    """Descriptive statements on one panel, restricted to the eight shared methods. Also returns the correlations."""
    ms = [m for m in missions if m['method'] in e1conf.METHODS]
    rec = {(r['kernel'], r['method']): r for r in info.recovery_rows(ms, dup, n_boot) if r['threshold'] == 0.90}
    rho = [r for r in info.agreement_rows(ms, dup, n_boot) if r['subset'] == 'all']
    # Means of integer counts can tie exactly even when their last floating-point bits differ.
    val = lambda k, col: {m: round(rec[k, m][col], 12) for m in sorted(e1conf.METHODS)}     # noqa: E731
    text = lambda d: '; '.join(f'{m} {v:.2f}' for m, v in sorted(d.items(), key=lambda x: x[1]))  # noqa: E731
    out = []

    def add(name, kernel, holds, detail):
        out.append(dict(statement=name, kernel=kernel, holds=bool(holds), detail=detail))

    ak, rbf, p = val('ak', 'rmrt'), val('rbf', 'rmrt'), val('ak', 'p_recovered')
    add('igreedy has the lowest RMRT90', 'ak', all(ak['igreedy'] < v for m, v in ak.items() if m != 'igreedy'), text(ak))
    add('igreedy recovers the largest share', 'ak', all(p['igreedy'] > v for m, v in p.items() if m != 'igreedy'), text(p))
    front = {*RAW, 'igreedy'}
    add('raw networks and igreedy have the three lowest RMRT90', 'rbf',
        max(rbf[m] for m in front) < min(v for m, v in rbf.items() if m not in front), text(rbf))
    for k, r in (('rbf', rbf), ('ak', ak)):
        for net in RAW:
            fine = net.replace('@0', '+A25')
            add(f'{net} has a lower RMRT90 than {fine}', k, r[net] < r[fine], f'{r[net]:.2f} vs {r[fine]:.2f}')
    by = {(r['kernel'], r['measure']): r for r in rho}
    for k in base.KERNELS:
        ci = lambda x: '{rho_median:+.2f} [{rho_lo:+.2f}, {rho_hi:+.2f}]'.format(**by[k, x])       # noqa: E731,B023
        add('lower summed variance goes with lower final error', k, by[k, 'var_rel']['rho_lo'] > 0, ci('var_rel'))
        add('larger total information gain goes with lower final error', k, by[k, 'ig_total']['rho_lo'] > 0,
            ci('ig_total'))
        add('larger belief change does not go with lower final error', k, by[k, 'belief_change_sum']['rho_lo'] <= 0,
            ci('belief_change_sum'))
    return out, rho


def read_tables(tables, analysis, duplicates):
    """Two-sided contrast table of analyze_e1_info.py; stale or differently configured exports are refused."""
    cfg = json.loads((tables / 'stats_info_config.json').read_text(encoding='utf-8'))
    panel = 'VAL' if duplicates else 'CONF25'
    manifest = json.loads((analysis.parent / 'manifest.json').read_text(encoding='utf-8'))
    if (manifest['identity']['config']['shape_set'] != panel
            or cfg['version'] != info.VERSION or cfg['k_max'] != info.K_MAX or cfg['duplicates'] != duplicates
            or cfg['script_sha'] != base._sha(pathlib.Path(info.__file__))
            or cfg['n_boot'] != 10_000 or cfg['n_missions'] != (2100 if duplicates else 1200)
            or any(cfg['inputs'][f] != base._sha(analysis / f) for f in ('missions.csv', 'rounds_info.csv'))):
        raise ValueError(f'incompatible or stale tables in {tables}')
    return base.read_csv(tables / 'contrasts_rmrt90.csv')


def verify_contrasts(table, missions, duplicates):
    """Rebuild the original two-sided families before restricting the comparison to shared arms."""
    keys = ('family', *COLS)
    stored = ad.index(table, keys)
    expected = ad.index(info.contrast_rows(missions, duplicates, 10_000), keys)
    # The reviewed VAL R2 Holm correction includes six unet630@0 positions absent on CONF25.
    if stored.keys() != expected.keys() or len(stored) != (28 if duplicates else 22):
        raise ValueError('incomplete or unexpected RMRT90 families')
    fields = ('n_units', 'n_pairs', 'family_size', 'median_diff', 'ci_lo', 'ci_hi', 'p', 'p_holm')
    for key, row in stored.items():
        if row['endpoint'] != 'RMRT90' or any(
                not np.isclose(row[f], expected[key][f], atol=1e-12, rtol=0) for f in fields):
            raise ValueError(f'stale RMRT90 contrast: {key}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--val_run', default='e1_1_main_val')
    p.add_argument('--conf_run', default='e1_6_conf')
    p.add_argument('--val_tables', type=pathlib.Path, default=base.RUNS_ROOT.parent / 'e1_1f_reviewed')
    p.add_argument('--conf_tables', type=pathlib.Path, help='default: <conf_run>/analysis/stats_info')
    p.add_argument('--val_only', action='store_true', help='only the descriptive statements on VAL')
    p.add_argument('--n_boot', type=int, default=10_000)
    p.add_argument('--out', required=True, type=pathlib.Path, help='new output directory')
    a = p.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    if a.out.exists():
        raise SystemExit(f'{a.out} exists')
    val_dir, conf_dir = base.RUNS_ROOT / a.val_run, base.RUNS_ROOT / a.conf_run
    val_table = read_tables(a.val_tables, val_dir / 'analysis', base.DEFAULT_DUPLICATES)
    panels, rows = [('VAL', val_dir, base.DEFAULT_DUPLICATES, val_table)], []
    if not a.val_only:
        conf_table = read_tables(a.conf_tables or conf_dir / 'analysis' / 'stats_info', conf_dir / 'analysis', {})
        panels.append(('CONF25', conf_dir, {}, conf_table))
    said, rhos = [], []
    for panel, run, dup, table in panels:
        ms = info.load_missions(run)
        verify_contrasts(table, ms, dup)
        if panel == 'CONF25':
            rows = confirm(val_table, table, ms)
        s, r = statements(ms, dup, a.n_boot)
        said += [dict(panel=panel, **x) for x in s]
        rhos += [dict(panel=panel, **x) for x in r]
    a.out.mkdir(parents=True)
    if rows:
        base.write_csv(a.out / 'rmrt90_directional.csv', rows)
    base.write_csv(a.out / 'statements.csv', said)
    base.write_csv(a.out / 'agreement_shared.csv', rhos)
    for r in rows:
        print(f"[{r['family']}] {r['position']}: VAL {r['val_median']:+.2f}, CONF25 {r['conf_median']:+.2f} "
              f"[{r['conf_lo']:+.2f}, {r['conf_hi']:+.2f}] p_holm={r['p_holm']:.3g} {r['status']}")
    for s in said:
        print(f"[{s['panel']}] {s['kernel']:3s} {s['statement']}: {s['holds']} ({s['detail']})")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
