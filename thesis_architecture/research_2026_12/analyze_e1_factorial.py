"""E1.4 analysis: prior x refinement factorial of the blind missions (plan section 1, RQ1.4).

Merges the analyze_e1 outputs of E1.1 (7 of the 12 init x K cells) and E1.4 (5 cells + 6 solver cells)
after checking that both runs share protocol, code, checkpoints and H_ref. Differences are paired on
(shape, seed), averaged per shape, duplicates merged into one unit (24 VAL units), lower is better.

Registered before the E1.4 data (decisions.md 22.12.2026, #70): the interaction
    DiD = (net+A100 - lin+A100) - (net@0 - lin@0)
for 3 networks x 2 kernels. DiD > 0: the advantage of the learned start shrinks with refinement.
Two families of 6 tests, Holm within each: RMDT90 (endpoint of the plan, censored at D_max) and mean H
over D = 1..60 (no ceiling). All other rows are exploratory simple effects without Holm.

    python research_2026_12/analyze_e1_factorial.py --base e1_1_main_val --ext e1_4_factorial_val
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
from research_2026_12 import analyze_e1_stats as base  # noqa: E402
from research_2026_12.analyze_e27 import family as shape_family  # noqa: E402

NETS = ('dit630', 'unet630', 'old500')
INITS = NETS + ('lin',)
BUDGETS = (0, 25, 100)
SOLVERS = ('T40', 'U40', 'S60')          # TSVEC coupled beta 100, TSVEC uncoupled beta 1, Sun
SOLVER_CELLS = tuple(f'{i}+{s}' for s in SOLVERS for i in ('dit630', 'lin'))
# Distance windows standing for rounds 1-3 / 4-8 / 9-12 at L = 5.
PHASES = dict(H_mean=(1, 60), H_early=(1, 15), H_mid=(16, 40), H_late=(41, 60))
PRIMARY = ('RMDT90', 'H_mean')


def cell(init, k):
    return f'{init}@0' if k == 0 else f'{init}+A{k}'


CELLS = tuple(cell(i, k) for i in INITS for k in BUDGETS)


def check_compatible(man_a, man_b, cfg_a, cfg_b):
    """Both runs must differ only in what the extension adds."""
    a, b = man_a['identity'], man_b['identity']
    conf_b = {k: v for k, v in b['config'].items() if k != 'extension'}
    if a['config'] != conf_b or a['checkpoints'] != b['checkpoints']:
        raise ValueError('E1.1 and E1.4 use different protocols or checkpoints')
    changed = [k for k, v in a['code'].items() if b['code'].get(k) != v]
    if changed:
        raise ValueError(f'code changed between the runs: {changed}')
    keys = ('version', 'd_max', 'step', 'ak_rule', 'gp_noise', 'lengthscale', 'href_sha')
    if any(cfg_a[k] != cfg_b[k] for k in keys):
        raise ValueError('the runs were analysed with different settings or H_ref')
    if cfg_a['fingerprint'] != man_a['fingerprint'] or cfg_b['fingerprint'] != man_b['fingerprint']:
        raise ValueError('stale analysis: fingerprint does not match the run manifest')


def check_missions(missions, horizons, cells, shapes):
    """Require the registered grid, allowing only right-censored suffixes of H(D)."""
    if len(set(shapes)) != 25:
        raise ValueError('expected 25 distinct shape names')
    expected = {(k, m, s, j) for k, m in cells for s in shapes for j in range(3)}
    last, seen, short = {}, {}, {}
    for r in missions:
        cell = r['kernel'], r['method']
        if cell not in cells:
            continue
        key = (*cell, r['shape'], r['seed'])
        if key in last:
            raise ValueError(f'duplicate mission {key}')
        last[key] = r['last_observed']
        if last[key] not in range(61) or (last[key] < 60) != r['admin_censored']:
            raise ValueError(f'inconsistent censoring {key}')
        short[cell] = short.get(cell, 0) + int(last[key] < 60)
    if set(last) != expected:
        raise ValueError('incomplete or unexpected missions')
    for r in horizons:
        key = r['kernel'], r['method'], r['shape'], r['seed']
        if key[:2] not in cells:
            continue
        d = r['D']
        grid = seen.setdefault(key, set())
        if key not in last or d not in range(61) or d in grid:
            raise ValueError(f'unexpected or duplicate horizon {key} at {d}')
        grid.add(d)
        if np.isfinite(r['hellinger']) != (d <= last[key]):
            raise ValueError(f'inconsistent H at {key}, D={d}')
    if set(seen) != expected or any(len(grid) != 61 for grid in seen.values()):
        raise ValueError('incomplete horizons')
    return short


def validate_panel(missions, horizons, methods, shapes):
    """Validate the selected VAL cells before computing any E1.4 or E1.5 contrasts."""
    cells = {(k, m) for k in base.KERNELS for m in methods}
    check_missions(missions, horizons, cells, shapes)
    for r in missions:
        if (r['kernel'], r['method']) not in cells:
            continue
        for tag in ('75', '90', '95'):
            event = r[f'rec{tag}']
            if not isinstance(event, bool) or (event and (r['admin_censored'] or not 0 <= r[f'time{tag}'] <= 60)):
                raise ValueError(f'invalid recovery at {tag}%')


def endpoint_values(missions, horizons, d_max=60.0):
    """{(kernel, method): {endpoint: {(shape, seed): value}}}; lower is better for every endpoint."""
    out = {}
    for m in missions:
        d = out.setdefault((m['kernel'], m['method']), {})
        key = m['shape'], m['seed']
        for tag in ('75', '90'):
            vals = d.setdefault(f'RMDT{tag}', {})
            if key in vals:
                raise ValueError(f'duplicate mission {m["kernel"]}/{m["method"]}/{key}')
            vals[key] = base.rmdt_value(tag, d_max)(m)
    acc = {}
    for h in horizons:
        for name, (lo, hi) in PHASES.items():
            if lo <= h['D'] <= hi:
                acc.setdefault((h['kernel'], h['method'], name, h['shape'], h['seed']), []).append(h['hellinger'])
    for (k, meth, name, shape, seed), v in acc.items():
        v = np.asarray(v, float)
        # Missions stopped early by the round cap keep their observed horizons (E1.1: 2 of 2100).
        out[k, meth].setdefault(name, {})[shape, seed] = float(np.nanmean(v))
    return out


def combine(values, kernel, terms, endpoint):
    """Signed sum of cells per (shape, seed); all cells must cover the same missions."""
    cols = [(sign, values[kernel, meth][endpoint]) for sign, meth in terms]
    keys = set(cols[0][1])
    if any(set(c) != keys for _, c in cols):
        raise ValueError(f'unpaired missions in {kernel}/{endpoint}: {[m for _, m in terms]}')
    return {key: sum(sign * c[key] for sign, c in cols) for key in keys}


def effect_row(values, kernel, label, terms, endpoint, duplicates, n_boot, shapes=None, **extra):
    d = combine(values, kernel, terms, endpoint)
    if shapes is not None:
        d = {k: v for k, v in d.items() if k[0] in shapes}
    units, u, _ = base.two_step_unit_means(d, duplicates)
    ci = base.stats.cluster_bootstrap_ci(u, n_boot=n_boot)
    w = base.stats.wilcoxon_units(u)
    # Keep truncated H averages descriptive. RMDT always uses the conservative horizon.
    if endpoint in PHASES and 'last_observed' in values[kernel, terms[0][1]]:
        short = sum(values[kernel, m].get('last_observed', {}).get(key, 60) < PHASES[endpoint][1]
                    for _, m in terms for key in d)
        extra.update(short_window_missions=short, p_observed=w['p'])     # descriptive only
        if short:
            w['p'] = 1.0
    return dict(kernel=kernel, effect=label, endpoint=endpoint, **extra,
                terms=' '.join(f'{"+" if s > 0 else "-"}[{m}]' for s, m in terms),
                n_units=len(units), n_pairs=len(d), n_nonzero=int(np.count_nonzero(u)),
                median_diff=ci['estimate'], ci_lo=ci['lo'], ci_hi=ci['hi'], mean_diff=float(np.mean(u)),
                p=w['p'], small_n=w['small_n'])


def interaction(net, k):
    return [(1, cell(net, k)), (-1, cell('lin', k)), (-1, cell(net, 0)), (1, cell('lin', 0))]


def primary_rows(values, duplicates, n_boot):
    rows = []
    for endpoint in PRIMARY:
        fam = [effect_row(values, k, 'interaction_100_vs_0', interaction(net, 100), endpoint, duplicates,
                          n_boot, net=net, family=f'F-E14-{endpoint}')
               for k in base.KERNELS for net in NETS]
        h = base.stats.holm([r['p'] for r in fam])
        for r, p, rej in zip(fam, h['p_adj'], h['reject']):
            r.update(family_size=len(fam), p_holm=float(p), reject_holm=bool(rej))
        rows += fam
    return rows


def exploratory_effects():
    """(label, net, terms) of the simple effects and solver contrasts."""
    out = [('interaction_25_vs_0', net, interaction(net, 25)) for net in NETS]
    out += [(f'prior_at_K{k}', net, [(1, cell(net, k)), (-1, cell('lin', k))]) for net in NETS for k in BUDGETS]
    out += [(f'refinement_{k}_vs_0', i, [(1, cell(i, k)), (-1, cell(i, 0))]) for i in INITS for k in (25, 100)]
    for s in SOLVERS:
        out.append((f'prior_with_{s}', 'dit630', [(1, f'dit630+{s}'), (-1, f'lin+{s}')]))
        out += [(f'{s}_vs_A100', i, [(1, f'{i}+{s}'), (-1, f'{i}+A100')]) for i in ('dit630', 'lin')]
        out += [(f'{s}_vs_raw', i, [(1, f'{i}+{s}'), (-1, f'{i}@0')]) for i in ('dit630', 'lin')]
    return out


def benefit(prior, refine):
    """Reading rule per kernel x network from the K = 0 prior effect and the 25-step refinement of the net."""
    def side(r):
        if r.get('short_window_missions'):
            return 'unresolved'
        return 'helps' if r['ci_hi'] < 0 else 'hurts' if r['ci_lo'] > 0 else 'unresolved'
    return dict(prior=side(prior), refinement=side(refine))


def check_grid(values):
    keys = None
    for k in base.KERNELS:
        for m in CELLS + SOLVER_CELLS:
            if (k, m) not in values:
                raise ValueError(f'missing cell {k}/{m}')
            here = set(values[k, m]['RMDT90'])
            keys = keys or here
            if here != keys:
                raise ValueError(f'incomplete cell {k}/{m}')
    shapes = {s for s, _ in keys}
    if keys != {(s, i) for s in shapes for i in range(3)}:
        raise ValueError('expected seeds 0, 1, 2 for every shape')
    return shapes


def analyse(missions, horizons, duplicates, n_boot):
    values = endpoint_values(missions, horizons)
    for r in missions:
        values[r['kernel'], r['method']].setdefault('last_observed', {})[r['shape'], r['seed']] = r['last_observed']
    shapes = check_grid(values)
    primary = primary_rows(values, duplicates, n_boot)
    endpoints = ('RMDT90', 'RMDT75') + tuple(PHASES)
    explo = [effect_row(values, k, label, terms, e, duplicates, n_boot, net=net, family='exploratory')
             for k in base.KERNELS for label, net, terms in exploratory_effects() for e in endpoints]
    groups = {}
    for s in shapes:
        groups.setdefault(shape_family(s), set()).add(s)
    by_family = [effect_row(values, k, label, terms, 'H_mean', duplicates, n_boot, shapes=g, net=net,
                            family='exploratory', shape_family=f)
                 for k in base.KERNELS for f, g in sorted(groups.items())
                 for label, net, terms in exploratory_effects() if label.startswith(('prior', 'refinement'))]
    find = {(r['kernel'], r['effect'], r['net'], r['endpoint']): r for r in explo}
    reading = [dict(kernel=k, net=net, endpoint=e,
                    **benefit(find[k, 'prior_at_K0', net, e], find[k, 'refinement_25_vs_0', net, e]))
               for k in base.KERNELS for net in NETS for e in PRIMARY]
    means = []
    for (k, m), per in sorted(values.items()):
        if m in CELLS + SOLVER_CELLS:
            row = dict(kernel=k, method=m, n=len(per['RMDT90']))
            for e in endpoints:
                _, u, _ = base.two_step_unit_means(per[e], duplicates)
                row.update({f'{e}_median': float(np.median(u)), f'{e}_mean': float(np.mean(u))})
            means.append(row)
    return dict(e14_primary=primary, e14_exploratory=explo, e14_by_family=by_family,
                e14_reading=reading, e14_cells=means)


def read_run(run):
    d = base.RUNS_ROOT / run
    man = json.loads((d / 'manifest.json').read_text(encoding='utf-8'))
    cfg = json.loads((d / 'analysis/analysis_config.json').read_text(encoding='utf-8'))
    return man, cfg, base.read_csv(d / 'analysis/missions.csv'), base.read_csv(d / 'analysis/horizons.csv')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--base', default='e1_1_main_val')
    p.add_argument('--ext', default='e1_4_factorial_val')
    p.add_argument('--out', default='', help='default: <ext run>/analysis/factorial')
    p.add_argument('--n_boot', type=int, default=10_000)
    a = p.parse_args(argv)
    man_a, cfg_a, ms_a, hz_a = read_run(a.base)
    man_b, cfg_b, ms_b, hz_b = read_run(a.ext)
    check_compatible(man_a, man_b, cfg_a, cfg_b)
    from research_2026_12 import run_blind_missions as rbm
    from research_2026_12.run_blind_extensions import EXTENSION
    cfg = man_b['identity']['config']
    if (cfg['shape_set'] != 'VAL' or cfg['obstacles'] != 'none' or cfg['extension'] != EXTENSION
            or cfg_b['d_max'] != 60 or cfg_b['step'] != 1 or cfg_b['ak_rule'] != 'causal'):
        raise ValueError('unexpected E1.4 protocol')
    shapes = {s for s, _ in rbm.load_shape_set('VAL', None, cfg['sensor']['truth_res'])}
    validate_panel(ms_a + ms_b, hz_a + hz_b, CELLS + SOLVER_CELLS, shapes)
    tables = analyse(ms_a + ms_b, hz_a + hz_b, base.DEFAULT_DUPLICATES, a.n_boot)
    out = pathlib.Path(a.out) if a.out else base.RUNS_ROOT / a.ext / 'analysis' / 'factorial'
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        base.write_csv(out / f'{name}.csv', rows)
    for r in tables['e14_primary']:
        print(f"[E1.4] {r['family']} {r['kernel']} {r['net']}: {r['median_diff']:+.4g} "
              f"[{r['ci_lo']:+.4g}, {r['ci_hi']:+.4g}] p_holm={r['p_holm']:.3g}")
    print(f'[E1.4] wrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
