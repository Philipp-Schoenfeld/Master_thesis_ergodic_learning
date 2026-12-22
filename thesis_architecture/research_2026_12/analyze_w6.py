"""W6 variants V1 (best of N), V2 (cheaper inference), V3 (belief guidance): analysis. Read-only, CPU.

Rules: decisions.md 22.12.2026 (#71). Units are the 24 (VAL) or 25 (CONF25) densities, differences are
averaged over the three starts first. Factors below 1 favour the first arm.

    python research_2026_12/analyze_w6.py v1 --run e2_5_curves_conf --time_run e2_2t_time_val --out <new dir>
    python research_2026_12/analyze_w6.py plan_v2 --out <new dir>
    python research_2026_12/analyze_w6.py v2 --run e6_2_cfg_conf --time_run e6_2_time_val --out <new dir>
    python research_2026_12/analyze_w6.py v1 --run e6_2_pool_conf --time_run e6_2_time_val --suffix _c1 --out <new dir>
    python research_2026_12/analyze_w6.py v3 --base_run e1_1_main_val --run e6_3_guided_val --out <new dir>
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import analyze_e2 as e2  # noqa: E402
from research_2026_12.analyze_e1_factorial import check_missions  # noqa: E402
from research_2026_12.stats import holm, paired_unit_differences  # noqa: E402

NETS = e2.NETS
GAIN, MARGIN = math.log(0.8), math.log(1.05)
MARGINS = (0.05, 0.10)                     # V2 equivalence bands; 5 % is the registered one
STAGE_A = _HERE.parent / 'evaluation_full_matrix/stageA_model_probes/results/stageA_dev.csv'


def p_less(d, bound):
    """One-sided Wilcoxon p-value for H1: the median of d lies below bound."""
    from scipy.stats import wilcoxon
    x = np.asarray(d, float) - bound
    x = x[x != 0]
    return float(wilcoxon(x, alternative='less').pvalue) if x.size else 1.0


def tost(d, margin):
    """Paired t TOST on the mean of d against +-log(1 + margin); larger of the two one-sided p-values."""
    from scipy.stats import t
    d, m = np.asarray(d, float), math.log1p(margin)
    if d.size < 2 or not np.isfinite(d).all():
        raise ValueError('TOST requires at least two finite differences')
    se, df = d.std(ddof=1) / math.sqrt(d.size), d.size - 1
    half = t.ppf(0.95, df) * se
    p = (max(t.sf((d.mean() + m) / se, df), t.cdf((d.mean() - m) / se, df))
         if se else float(abs(d.mean()) >= m))
    return dict(margin=margin, mean_factor=math.exp(d.mean()), lo90=math.exp(d.mean() - half),
                hi90=math.exp(d.mean() + half), sd_log=float(d.std(ddof=1)), n_units=int(d.size), p_tost=float(p))


def tost_power(sd, n, margin, n_sim=20_000, seed=0):
    """Power of the TOST at true equality for normal unit differences."""
    from scipy.stats import t
    rng = np.random.default_rng(seed)
    x = rng.normal(0, sd, (n_sim, n))
    se, m = x.std(axis=1, ddof=1) / math.sqrt(n), math.log1p(margin)
    return float(np.mean(np.abs(x.mean(axis=1)) + t.ppf(0.95, n - 1) * se < m))


def median_times(rows):
    """(method, pool, solver, iterations) -> median over shapes of the per-shape repeat median."""
    per = {}
    for r in rows:
        key = r['method'], int(r['pool']), r['solver'], int(r['iterations'])
        per.setdefault(key, {}).setdefault(e2.unit_key(r), []).append(float(r['measured_seconds']))
    return {k: float(np.median([np.median(x) for x in v.values()])) for k, v in per.items()}


def equal_time_budget(times, target, method_1, pool_1, solver='adam'):
    """Iterations (interpolated between measured budgets) that arm 1 can afford in `target` seconds."""
    pts = sorted((k[3], v) for k, v in times.items() if k[:3] == (method_1, pool_1, solver))
    its, secs = np.array(pts, float).T
    if (np.diff(secs) <= 0).any():
        raise ValueError(f'measured time of {method_1} N={pool_1} does not increase with the budget')
    if not secs[0] <= target <= secs[-1]:
        raise ValueError(f'{target:.3f} s outside the measured range of {method_1} N={pool_1}')
    return float(np.interp(target, secs, its))


def neighbours(k, stored):
    """Nearest stored checkpoints (below, at or above) of a fractional budget; None beyond the last one."""
    stored = sorted(stored)
    return max(s for s in stored if s <= k), min((s for s in stored if s >= k), default=None)


def row(x, y, **labels):
    r = e2.add_factor(e2.contrast(x, y, **labels))
    return r, paired_unit_differences(x, y)[1]


def with_holm(rows, key):
    h = holm([r[key] for r in rows])
    return [dict(r, family_size=len(rows), p_holm=float(p), accept=bool(j))
            for r, p, j in zip(rows, h['p_adj'], h['reject'])]


def log_energy(cur, method, pool, it, metric='E_arclen'):
    """log E of the pool winner; R* cancels in every paired contrast."""
    return {k: math.log(v) for k, v in cur.values(method, pool, 'adam', it, metric).items()}


def v1(cur, times, nets=NETS):
    stored = sorted({k[3] for k in cur.cells if k[1] == 'S3' and k[2] == 'adam'} | {0})

    def logs(m, pool, it, metric='E_arclen'):
        return log_energy(cur, m, pool, it, metric)
    raw, timed, extra = [], [], []
    for n in nets:
        r, d = row(logs(n, 16, 0), logs(n, 1, 0), family='V1a', a=f'{n} N=16', b=f'{n} N=1', metric='E_arclen',
                   it_a=0, it_b=0)
        raw.append(dict(r, bound=0.8, p_one_sided=p_less(d, GAIN)))
    for k16 in (25, 100):
        for n in nets:
            target = times[n, 16, 'adam', k16]
            k1 = equal_time_budget(times, target, n, 1)
            below, above = neighbours(k1, stored)
            for kind, k in (('at_or_above', above), ('below', below)):
                for metric in e2.METRICS:
                    r, d = row(logs(n, 16, k16, metric), logs(n, 1, k, metric), a=f'{n} N=16', b=f'{n} N=1',
                               metric=metric, it_a=k16, it_b=k)
                    r.update(family='V1b', seconds=target, k_equal_time=k1, checkpoint=kind, bound=1.05,
                             p_one_sided=p_less(d, MARGIN))
                    main = (k16, kind, metric) == (25, 'at_or_above', 'E_arclen')
                    (timed if main else extra).append(r)
    for m in [*nets, *(b for b in ('selfsup', 'ray') if b in cur.methods)]:
        for it in (0, 25, 100, 1000):
            for metric in e2.METRICS:
                extra.append(row(logs(m, 16, it, metric), logs(m, 1, it, metric), family='pool_gain', a=f'{m} N=16',
                                 b=f'{m} N=1', metric=metric, it_a=it, it_b=it)[0])
    return with_holm(raw, 'p_one_sided') + with_holm(timed, 'p_one_sided'), extra


def plan_v2(rows):
    """Stage A spread of CFG 1 / CFG 2 and the resulting TOST power at true equality.

    Stage A has one start per shape. Three starts reduce only the within-shape part of the variance, so
    the power is bracketed: no reduction (rho = 1) and full averaging (rho = 0)."""
    cells = {}
    for r in rows:
        cells.setdefault((r['model'], r['config']), {})[r['shape']] = r
    out = []
    for model in sorted({k[0] for k in cells}):
        a, b = cells[model, 'euler16_cfg1'], cells[model, 'euler16_cfg2']
        speed = np.median([float(a[s]['sample_ms']) / float(b[s]['sample_ms']) for s in b])
        for col in ('raw_e_arc_best', 'p2m16_e_arc_it20', 'p2m16_e_arc_it50', 'p2m16_e_arc_it200'):
            pair = [{(e2.density(s), s): math.log(float(c[s][col])) for s in c} for c in (a, b)]
            d = paired_unit_differences(*pair)[1]
            for m in MARGINS:
                t = tost(d, m)
                out.append(dict(model=model, column=col, time_factor=float(speed), **t,
                                power_worst=tost_power(t['sd_log'], 24, m),
                                power_best=tost_power(t['sd_log'] / math.sqrt(3), 24, m)))
    return out


def v2(cur, times):
    """CFG 1 with cached conditioning (method suffix _c1) against CFG 2, best of 16, Adam refinement.

    V2a: equivalence after 25 steps. V2b: the saved time is spent on more Adam steps, rounded down to a
    stored checkpoint, i.e. against V2; superiority over CFG 2 after 25 steps."""
    main, secondary, timed, extra = [], [], [], []
    stored = sorted({k[3] for k in cur.cells if k[1] == 'S3' and k[2] == 'adam'} | {0})
    for n in NETS:
        target = times[n, 16, 'adam', 25]
        k = equal_time_budget(times, target, f'{n}_c1', 16)
        below = neighbours(k, stored)[0]
        for metric in e2.METRICS:
            r, d = row(log_energy(cur, f'{n}_c1', 16, below, metric), log_energy(cur, n, 16, 25, metric), family='V2b',
                       a=f'{n}_c1', b=n, metric=metric, it_a=below, it_b=25)
            r.update(seconds=target, k_equal_time=k, p_one_sided=p_less(d, 0.0))
            (timed if metric == 'E_arclen' else extra).append(r)
            # Exploratory control: CFG 2 with the same cached conditioning (_c2, identical curves). Separates the
            # effect of dropping the unconditional pass from that of caching.
            seconds = times[f'{n}_c2', 16, 'adam', 25]
            k_c2 = equal_time_budget(times, seconds, f'{n}_c1', 16)
            it = neighbours(k_c2, stored)[0]
            r, d = row(log_energy(cur, f'{n}_c1', 16, it, metric), log_energy(cur, n, 16, 25, metric),
                       family='V2b_cached', a=f'{n}_c1', b=f'{n}_c2', metric=metric, it_a=it, it_b=25)
            r.update(seconds=seconds, k_equal_time=k_c2, p_one_sided=p_less(d, 0.0))
            extra.append(r)
        for it in (0, 25, 100):
            for metric in e2.METRICS:
                r, d = row(log_energy(cur, f'{n}_c1', 16, it, metric), log_energy(cur, n, 16, it, metric),
                           family='V2a', a=f'{n}_c1', b=n, metric=metric, it_a=it, it_b=it)
                for m in MARGINS:
                    group = (main if m == 0.05 else secondary) if (it, metric) == (25, 'E_arclen') else extra
                    group.append(dict(r, **tost(d, m)))
    speed = [dict(a=f'{n}_{v}', b=n, pool=pool, iterations=it, seconds_a=times[f'{n}_{v}', pool, 'adam', it],
                  seconds_b=times[n, pool, 'adam', it],
                  time_factor=times[f'{n}_{v}', pool, 'adam', it] / times[n, pool, 'adam', it])
             for n in NETS for v in ('c2', 'c1') for pool in (1, 16) for it in (0, 25, 100)]
    extra.extend(with_holm(secondary, 'p_tost'))
    timed = with_holm(timed, 'p_one_sided')
    for r in timed:
        ratio = times[r['a'], 16, 'adam', 0] / times[r['b'], 16, 'adam', 0]
        r.update(raw_time_factor=ratio, time_ok=ratio <= 0.60, accept_v2=r['accept'] and ratio <= 0.60)
    return with_holm(main, 'p_tost') + timed, extra, speed


def v3_effects(net='dit630', refined=False):
    """(label, signed cells) of the guidance contrasts; negative differences favour the first cell."""
    out = []
    for rest in ('@0', '+A25'):
        plain, g0, g1 = f'{net}{rest}', f'{net}g0{rest}', f'{net}g1{rest}'
        out += [(f'guided_vs_plain{rest}', [(1, g1), (-1, plain)]), (f'info_term{rest}', [(1, g1), (-1, g0)]),
                (f'target_term{rest}', [(1, g0), (-1, plain)])]
    if refined:                              # an unguided cell with at least the planning time of the guided one
        out.append(('guided_vs_A100', [(1, f'{net}g1+A25'), (-1, f'{net}+A100')]))
    return out


def v3(values, duplicates, n_boot, refined=False, censored=None):
    """Registered: g1 against the unguided planner, raw and +A25, both kernels; Holm within each endpoint."""
    from research_2026_12 import analyze_e1_factorial as fac
    main, extra = [], []
    for endpoint in ('RMDT90', 'H_mean', 'RMDT75', 'H_early', 'H_mid', 'H_late'):
        fam = []
        for kernel in fac.base.KERNELS:
            for label, terms in v3_effects(refined=refined):
                r = fac.effect_row(values, kernel, label, terms, endpoint, duplicates, n_boot)
                a, b = (float(np.mean(fac.base.two_step_unit_means(values[kernel, m][endpoint], duplicates)[1]))
                        for _, m in terms)
                r.update(mean_a=a, mean_b=b, mean_reduction=1 - a / b)
                r['short_missions'] = sum((censored or {}).get((kernel, m), 0) for _, m in terms)
                registered = endpoint in fac.PRIMARY and label.startswith('guided_vs_plain')
                (fam if registered else extra).append(r)
        if fam:
            # A truncated distance average is descriptive only. Keep the four-test family intact.
            h = holm([1.0 if endpoint == 'H_mean' and r['short_missions'] else r['p'] for r in fam])
            main += [dict(r, family=f'V3-{endpoint}', family_size=len(fam), p_holm=float(p),
                          accept=bool(p < 0.05 and r['mean_a'] <= 0.90 * r['mean_b']))
                     for r, p in zip(fam, h['p_adj'])]
    return main, extra


def planning_times(runs):
    """Median measured planning seconds per round, by kernel and method (missions with warm-up included)."""
    t = {}
    for run in runs:
        for r in e2.read(e2.RUNS / run / 'rounds.csv'):
            t.setdefault((r['kernel'], r['method']), []).append(float(r['t_plan']))
    return [dict(kernel=k, method=m, rounds=len(v), median_t_plan=float(np.median(v)))
            for (k, m), v in sorted(t.items()) if m.startswith('dit630')]


def load_v3(base_run, run, refined_run=''):
    from research_2026_12 import analyze_e1_factorial as fac
    man, cfg, missions, horizons = fac.read_run(base_run)
    for other in filter(None, (run, refined_run)):
        m, c, ms, hz = fac.read_run(other)
        fac.check_compatible(man, m, cfg, c)
        missions, horizons = missions + ms, horizons + hz
    cells = {(k, m) for k in fac.base.KERNELS for _, terms in v3_effects(refined=bool(refined_run)) for _, m in terms}
    with (e2.RUNS / base_run / 'invocations.jsonl').open(encoding='utf-8') as fh:
        shapes = {s for line in fh for s in json.loads(line)['shapes']}
    short = check_missions(missions, horizons, cells, shapes)
    return fac.endpoint_values(missions, horizons), fac.base.DEFAULT_DUPLICATES, short


def load(run, mode='curves', *, v2_panel=False):
    d = e2.RUNS / run
    status = json.loads((d / 'status.json').read_text(encoding='utf-8'))
    if status['complete_cells'] != status['total_cells']:
        raise SystemExit(f'incomplete run {run}: {status}')
    cfg = json.loads((d / 'manifest.json').read_text(encoding='utf-8'))['identity']['config']
    timing = mode == 'timing'
    n_seeds = 1 if timing else 10 if v2_panel and cfg['shape_set'] == 'CONF25' else 3
    if (cfg['mode'] != mode or cfg['smoke'] or cfg['steps'] != [16] or cfg['obstacles'] != 'none'
            or cfg['seeds'] != list(range(n_seeds)) or cfg.get('fixed_start_seed') is not None
            or len(cfg['targets']) != (10 if timing else 25) or cfg['shape_set'] not in ('VAL', 'CONF25')):
        raise ValueError(f'unexpected W6 design: {run}')
    rows = e2.read(d / f'{mode}.csv')
    keys = set(itertools.product(cfg['targets'], cfg['seeds']))
    starts = {}
    for r in rows:
        key = r['shape'], int(r['seed'])
        xy = float(r['start_x']), float(r['start_y'])
        if key not in keys or starts.setdefault(key, xy) != xy or r['steps'] != '16' or r['layout'] != 'none':
            raise ValueError(f'unpaired W6 row in {run}: {key}')
    if timing:
        expected = set(itertools.product(keys, cfg['methods'], (1, 16), (0, 25, 100, 500), range(3)))
        for r in rows:
            if r['solver'] != 'adam':
                continue
            key = ((r['shape'], int(r['seed'])), r['method'], int(r['pool']), int(r['iterations']), int(r['repeat']))
            if key not in expected or not 0 < float(r['measured_seconds']) < math.inf:
                raise ValueError(f'invalid or duplicate timing row {key}')
            expected.remove(key)
        if expected or cfg['shape_set'] != 'VAL':
            raise ValueError(f'incomplete VAL timing panel: {run}')
        return median_times(rows)
    cur = e2.Curves(rows)
    if any(len(c) != len(keys) for c in cur.cells.values()):
        raise ValueError(f'incomplete W6 panel: {run}')
    return cur


def show(rows, p):
    for r in rows:
        k = f" ({r['k_equal_time']:.0f})" if 'k_equal_time' in r else ''
        print(f"{r['family']:4s} {r['a']:14s} vs {r['b']:12s} K={r['it_a']} vs {r['it_b']}{k} factor {r['factor']:.3f} "
              f"[{r['factor_lo']:.3f}, {r['factor_hi']:.3f}] p={r.get(p, r.get('p_tost', math.nan)):.3g} "
              f"p_holm={r['p_holm']:.3g} accept={r['accept']}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('command', choices=['v1', 'plan_v2', 'v2', 'v3'])
    p.add_argument('--run', default='', help='curve run (v1: pools 1 and 16; v2: CFG 2 and _c1 methods, pool 16; v3: guided missions)')
    p.add_argument('--suffix', default='', help='v1 only: method suffix of the network arms, e.g. _c1')
    p.add_argument('--time_run', default='', help='timing run')
    p.add_argument('--base_run', default='', help='v3 only: run with the unguided cells (E1.1 or E1.6)')
    p.add_argument('--refined_run', default='', help='v3 only: run with dit630+A100 (E1.4), planning-time control')
    p.add_argument('--n_boot', type=int, default=10_000, help='v3 only')
    p.add_argument('--out', required=True, help='new output directory')
    a = p.parse_args(argv)
    needed = dict(plan_v2=(), v1=('run', 'time_run'), v2=('run', 'time_run'), v3=('run', 'base_run'))[a.command]
    if not all(getattr(a, k) for k in needed):
        p.error(f'{a.command} needs its input runs')
    if a.command == 'plan_v2':
        tables = dict(v2_plan=plan_v2(e2.read(STAGE_A)))
    elif a.command == 'v3':
        values, duplicates, short = load_v3(a.base_run, a.run, a.refined_run)
        tables = dict(zip(('v3_primary', 'v3_exploratory'), v3(values, duplicates, a.n_boot, bool(a.refined_run), short)))
        tables['v3_time'] = planning_times(filter(None, (a.base_run, a.run, a.refined_run)))
        for r in tables['v3_primary']:
            print(f"{r['family']} {r['kernel']} {r['effect']}: {r['median_diff']:+.4g} [{r['ci_lo']:+.4g}, "
                  f"{r['ci_hi']:+.4g}] mean reduction {r['mean_reduction']:.1%} p_holm={r['p_holm']:.3g} "
                  f"accept={r['accept']}")
    else:
        times = load(a.time_run, 'timing')
        if a.command == 'v1':
            tables = dict(zip(('v1_primary', 'v1_exploratory'), v1(load(a.run), times, [n + a.suffix for n in NETS])))
            show(tables['v1_primary'], 'p_one_sided')
        else:
            tables = dict(zip(('v2_primary', 'v2_exploratory', 'v2_time'), v2(load(a.run, v2_panel=True), times)))
            show(tables['v2_primary'], 'p_one_sided')
            for r in tables['v2_primary']:
                if r['family'] == 'V2b':
                    print(f"{r['a']} raw time factor={r['raw_time_factor']:.3f} accept_v2={r['accept_v2']}")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True)                      # refuses an existing directory
    for name, rows in tables.items():
        e2.write(out / f'{name}.csv', rows)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
