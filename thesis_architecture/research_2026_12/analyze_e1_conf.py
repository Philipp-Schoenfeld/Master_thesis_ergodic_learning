"""E1.6: confirmation of the RQ1 contrasts on CONF25 (plan section 1, decisions.md 21.12.2026 08:57).

Reads the analyze_e1 / analyze_e1_stats output of the CONF25 run and writes next to it
  f1_raw.csv          pre-registered family F1-raw (Holm, 4 tests): one-sided paired Wilcoxon of
                      'X@0 has a smaller RMDT90 than X+A25' for X in {dit630, old500} x {RBF, AK},
  f1_replication.csv  F1 on CONF25 next to the VAL screening: direction, and whether the CONF25
                      median lies in the VAL 95 % CI (plan acceptance rule for E1.6).

    python research_2026_12/analyze_e1_conf.py --run e1_6_conf --val_run e1_1_main_val
"""
import argparse
import json
import pathlib

import numpy as np
from scipy.stats import wilcoxon

if __package__:
    from . import analyze_e1_stats as base
else:
    import analyze_e1_stats as base

RAW_NETS = ('dit630', 'old500')
METHODS = {'dit630+A25', 'old500+A25', 'unet630+A25', 'lin+A100', 'lawn', 'igreedy',
           'dit630@0', 'old500@0'}


def check_missions(missions, expected_shapes=None):
    """Exactly 8 methods x 2 kernels x 25 CONF25 shapes x 3 seeds."""
    keys = [(m['kernel'], m['method'], m['shape'], m['seed']) for m in missions]
    shapes = {m['shape'] for m in missions}
    want = {(k, m, s, i) for k in base.KERNELS for m in METHODS for s in shapes for i in range(3)}
    if (len(keys) != len(set(keys)) or set(keys) != want or len(shapes) != 25
            or not all(s.startswith('conf_') for s in shapes)
            or (expected_shapes is not None and shapes != set(expected_shapes))):
        raise ValueError(f'expected 1200 distinct CONF25 missions, got {len(keys)} over {len(shapes)} shapes')
    for m in missions:
        if not isinstance(m['rec90'], bool) or (m['rec90'] and
                (m.get('admin_censored') or not 0 <= m['time90'] <= 60)):
            raise ValueError('invalid sustained recovery at D_max=60')


def one_sided_p(d):
    """H1: differences (raw minus refined) lie below zero; zeros dropped as in stats.wilcoxon_units."""
    nz = np.asarray(d, float)
    nz = nz[nz != 0]
    return float(wilcoxon(nz, zero_method='wilcox', alternative='less').pvalue) if nz.size else 1.0


def raw_family(missions, d_max=60.0, n_boot=10_000):
    rows = []
    for kernel in base.KERNELS:
        for net in RAW_NETS:
            a, b, fn = f'{net}@0', f'{net}+A25', base.rmdt_value('90', d_max)
            r = base.contrast_row(missions, kernel, a, b, 'RMDT90', fn, {}, n_boot)
            if r is None:
                raise ValueError(f'missing arm for {kernel}/{net}')
            _, d = base.paired_unit_diffs(base.mission_values(missions, kernel, a, fn),
                                          base.mission_values(missions, kernel, b, fn), {})
            r['p_two_sided'] = r.pop('p')
            r['wilcoxon_stat_two_sided'] = r.pop('wilcoxon_stat')
            r['n_nonzero'] = int(np.count_nonzero(d))
            r['p_one_sided'] = one_sided_p(d)
            rows.append(r)
    h = base.stats.holm([r['p_one_sided'] for r in rows])
    for r, p, reject in zip(rows, h['p_adj'], h['reject']):
        r.update(family='F1-raw', family_size=len(rows), p_holm=float(p), reject_holm=bool(reject))
    return rows


def replication(conf, val):
    """Join F1 on (kernel, a, b). A zero median has no direction, so it is reported as 'none'."""
    index = {(r['kernel'], r['method_a'], r['method_b']): r for r in val}
    if (len(conf) != 10 or len(val) != 10 or len(index) != 10
            or {(r['kernel'], r['method_a'], r['method_b']) for r in conf} != index.keys()):
        raise ValueError('both panels need the full F1 family of 10 tests')
    out = []
    for c in conf:
        v = index[c['kernel'], c['method_a'], c['method_b']]
        signs = np.sign([v['median_diff'], c['median_diff']])
        out.append(dict(
            kernel=c['kernel'], method_a=c['method_a'], method_b=c['method_b'],
            val_median=v['median_diff'], val_lo=v['ci_lo'], val_hi=v['ci_hi'], val_p_holm=v['p_holm'],
            conf_median=c['median_diff'], conf_lo=c['ci_lo'], conf_hi=c['ci_hi'], conf_p_holm=c['p_holm'],
            val_mean=v['mean_diff'], conf_mean=c['mean_diff'],
            direction='none' if 0 in signs else ('same' if signs[0] == signs[1] else 'opposite'),
            conf_median_in_val_ci=bool(v['ci_lo'] <= c['median_diff'] <= v['ci_hi']),
            significant_in_both=bool(v['reject_holm'] and c['reject_holm'] and signs[0] * signs[1] > 0)))
    return out


def read_panel(adir, panel):
    """Reject stale or partial F1 exports before comparing them to the new raw family."""
    manifest = json.loads((adir.parent / 'manifest.json').read_text(encoding='utf-8'))
    cfg = manifest['identity']['config']
    replay = json.loads((adir / 'analysis_config.json').read_text(encoding='utf-8'))
    stats = json.loads((adir / 'stats/stats_config.json').read_text(encoding='utf-8'))
    if (cfg['shape_set'] != panel or any(x['d_max'] != 60 for x in (cfg, replay, stats))
            or replay['fingerprint'] != manifest['fingerprint'] or replay['step'] != 1
            or replay['ak_rule'] != 'causal' or stats['inputs']['missions'] != base._sha(adir / 'missions.csv')):
        raise ValueError(f'incompatible or stale {panel} analysis')
    rows = base.read_csv(adir / 'stats/f1_primary_contrasts.csv')
    expected = {(k, a, b) for k in base.KERNELS for a, b in base.PRIMARY_CONTRASTS}
    if ({(r['kernel'], r['method_a'], r['method_b']) for r in rows} != expected
            or any(r['endpoint'] != 'RMDT90' or r['n_pairs'] != 75 or r['family_size'] != 10
                   or r['n_units'] != (24 if panel == 'VAL' else 25) for r in rows)):
        raise ValueError(f'incomplete F1 contrasts for {panel}')
    return cfg, rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', default='e1_6_conf')
    p.add_argument('--val_run', default='e1_1_main_val')
    p.add_argument('--n_boot', type=int, default=10_000)
    a = p.parse_args(argv)
    adir = pathlib.Path(base.RUNS_ROOT) / a.run / 'analysis'
    cfg, conf = read_panel(adir, 'CONF25')
    _, val = read_panel(base.RUNS_ROOT / a.val_run / 'analysis', 'VAL')
    missions = base.read_csv(adir / 'missions.csv')
    check_missions(missions, cfg['truth_sha256'])
    raw = raw_family(missions, n_boot=a.n_boot)
    rep = replication(conf, val)
    base.write_csv(adir / 'stats' / 'f1_raw.csv', raw)
    base.write_csv(adir / 'stats' / 'f1_replication.csv', rep)
    for r in raw:
        print(f"[F1-raw] {r['kernel']:3s} {r['method_a']} vs {r['method_b']}: {r['median_diff']:+.2f} "
              f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] p1={r['p_one_sided']:.3g} p_holm={r['p_holm']:.3g}")
    for r in rep:
        print(f"[F1] {r['kernel']:3s} {r['method_a']} vs {r['method_b']}: VAL {r['val_median']:+.2f} "
              f"CONF25 {r['conf_median']:+.2f} direction={r['direction']} in VAL CI={r['conf_median_in_val_ci']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
