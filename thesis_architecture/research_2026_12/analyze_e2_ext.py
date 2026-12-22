"""RQ2 extensions: E2.6 (ODE steps, pool size) and E2.3 (out-of-distribution shapes, obstacles).

Rules were fixed in decisions.md (22.12.2026, #76) before any main run. Read-only on run data, CPU.

steps  F-STEP (3 tests): is 16 Euler steps non-inferior to 100? log E_arclen ratio 16/100, N = 16, Adam@25,
       mean over starts per density, one-sided Wilcoxon against log 1.1, Holm over the networks.
ood    F-OOD (6 tests): network vs tsp_fill on the stress set, log E_arclen ratio, (S1, N = 1) and
       (Adam@100, N = 16), two-sided. Unit = family x instance (levels of one instance are not independent).
obs    F-OBS (6 tests): network vs tsp_fill on VAL with four obstacle layouts, (S2, N = 1) and
       (Adam@100, N = 16), two-sided. Endpoint = win score per cell: +1 if only the network is feasible or
       both are and its E_arclen is lower, -1 for the opposite, 0 if neither is feasible; mean over layouts.

R* cancels in every registered contrast, so the cheaper 8 x 1000 references only affect absolute distances.

    python research_2026_12/analyze_e2_ext.py steps --runs e2_6_steps_val e2_6_pools_val --out <new dir>
    python research_2026_12/analyze_e2_ext.py ood --runs e2_3_stress --out <new dir>
    python research_2026_12/analyze_e2_ext.py obs --runs e2_3_narrow_gate e2_3_diagonal_barrier ... --out <new dir>
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12.analyze_e2 import METRICS, NETS, RUNS, add_factor, contrast, read, with_holm, write  # noqa: E402
from research_2026_12.analyze_e27 import density  # noqa: E402
from research_2026_12.stats import cluster_bootstrap_ci, paired_unit_differences  # noqa: E402

BASE = 'tsp_fill'
MARGIN = math.log(1.1)
LAYOUTS = ('narrow_gate', 'diagonal_barrier', 'u_trap', 'dice6')
STRESS = re.compile(r'stress_(?P<family>[a-z]+)_(?P<level>.+)_s(?P<instance>\d+)$')
ID = ('shape', 'seed', 'layout', 'method', 'pool', 'steps', 'stage', 'solver', 'iterations')


def load(runs):
    """All curve rows of complete runs; a cell that occurs in two runs is an error."""
    rows, seen = [], set()
    for name in runs:
        status = json.loads((RUNS / name / 'status.json').read_text(encoding='utf-8'))
        if status['complete_cells'] != status['total_cells']:
            raise SystemExit(f'incomplete run {name}: {status}')
        rows += read(RUNS / name / 'curves.csv')
    for r in rows:
        key = tuple(r[c] for c in ID)
        if key in seen:
            raise ValueError(f'duplicate curve row {key}')
        seen.add(key)
    return rows


def select(rows, unit=density, **where):
    """{(unit, shape, layout, seed): row}; the final-stage filters are plain column values."""
    out = {}
    for r in rows:
        if all(r[c] == str(v) for c, v in where.items()):
            key = (unit(r['shape']), r['shape'], r['layout'], int(r['seed']))
            if key in out:
                raise ValueError(f'ambiguous selection {where} for {key}')
            out[key] = r
    if not out:
        raise ValueError(f'no rows for {where}')
    return out


def state(solver, it, raw='S1'):
    return dict(stage=raw, solver='none', iterations=0) if it == 0 else dict(stage='S3', solver=solver, iterations=it)


def logs(cells, metric='E_arclen'):
    return {k: math.log(float(r[metric])) for k, r in cells.items()}


def values_of(rows, column, cast=int):
    return sorted({cast(r[column]) for r in rows})


def recorded(rows, budgets=(25, 100, 1000)):
    """The start state and every reported budget that the run recorded, per solver."""
    have = {(r['solver'], int(r['iterations'])) for r in rows}
    return [('none', 0)] + sorted((s, i) for s, i in have if s != 'none' and i in budgets)


# --- E2.6 -------------------------------------------------------------------------------------------------------

def noninferior(x, y, margin=MARGIN, **labels):
    """One-sided Wilcoxon of the unit differences against ``margin`` (H0: median >= margin)."""
    from scipy.stats import wilcoxon
    _, d = paired_unit_differences(x, y)
    shifted = (d - margin)[d != margin]
    return dict(add_factor(contrast(x, y, **labels)), margin=math.exp(margin),
                p=float(wilcoxon(shifted, alternative='less').pvalue) if len(shifted) else 1.0)


def steps_primary(rows):
    return with_holm([noninferior(*(logs(select(rows, method=n, pool=16, steps=s, **state('adam', 25)))
                                    for s in (16, 100)),
                                  family='F-STEP', a=f'{n} 16 steps', b=f'{n} 100 steps', pool=16, iterations=25)
                      for n in NETS])


def grid_table(rows):
    """Every (steps, pool) cell against 100 steps of the same pool and against N = 64 of the same steps."""
    seeds = {}
    for r in rows:
        seeds.setdefault((r['method'], int(r['steps']), int(r['pool'])), set()).add(r['seed'])
    out = []
    for (m, s, n), have in sorted(seeds.items()):
        for it in values_of(rows, 'iterations'):
            for q in METRICS:
                x = logs(select(rows, method=m, pool=n, steps=s, **state('adam', it)), q)
                for kind, other in (('vs_100_steps', (m, 100, n)), ('vs_pool_64', (m, s, 64))):
                    if other not in seeds or other == (m, s, n):
                        continue
                    y = logs(select(rows, method=m, pool=other[2], steps=other[1], **state('adam', it)), q)
                    common = {k: x[k] for k in x if k in y}       # the pool grid has one start only
                    out.append(add_factor(contrast(common, {k: y[k] for k in common}, kind=kind, method=m, steps=s,
                                                   pool=n, iterations=it, metric=q)))
    return out


def pool_rule(table, methods=NETS):
    """Smallest N within 10 % of N = 64 (upper CI bound) for every network at 16 steps, E_arclen."""
    out = []
    for it in sorted({r['iterations'] for r in table}):
        part = [r for r in table if r['kind'] == 'vs_pool_64' and r['steps'] == 16 and r['metric'] == 'E_arclen'
                and r['iterations'] == it]
        ok = [n for n in sorted({r['pool'] for r in part})
              if {r['method'] for r in part if r['pool'] == n and r['factor_hi'] <= 1.1} >= set(methods)]
        out.append(dict(iterations=it, pool=ok[0] if ok else 'no saturation below 64' if part else 'N = 64 not run'))
    return out


# --- E2.3 OOD ---------------------------------------------------------------------------------------------------

def stress_unit(name):
    m = STRESS.match(name)
    if not m:
        raise ValueError(f'not a stress shape: {name}')
    return f"{m['family']}_{m['instance']}"


def ood_primary(rows):
    out = []
    for pool, it in ((1, 0), (16, 100)):
        for n in NETS:
            x, y = (logs(select(rows, stress_unit, method=q, pool=pool, **state('adam', it))) for q in (n, BASE))
            units, d = paired_unit_differences(x, y)
            ci = cluster_bootstrap_ci(d, [u.rsplit('_', 1)[0] for u in units])   # sensitivity: whole families
            out.append(dict(add_factor(contrast(x, y, family='F-OOD', a=n, b=BASE, pool=pool, iterations=it)),
                            family_ci_lo=math.exp(ci['lo']), family_ci_hi=math.exp(ci['hi'])))
    return with_holm(out)


def ood_table(rows):
    """Exploratory contrasts overall, per family and per level, for every solver, pool, budget and metric."""
    out = []
    bases = [b for b in (BASE, 'ray') if b in values_of(rows, 'method', str)]
    nets = [m for m in values_of(rows, 'method', str) if m not in (BASE, 'ray')]
    states = recorded(rows)
    for pool in values_of(rows, 'pool'):
        for s, it in states:
            for q in METRICS:
                val = {m: logs(select(rows, stress_unit, method=m, pool=pool, **state(s, it)), q) for m in nets+bases}
                groups = {'all': set(val[nets[0]])}
                for k in val[nets[0]]:
                    m = STRESS.match(k[1])
                    groups.setdefault(m['family'], set()).add(k)
                    groups.setdefault(f"{m['family']}/{m['level']}", set()).add(k)
                for g, keys in sorted(groups.items()):
                    for n in nets:
                        for b in bases:
                            out.append(add_factor(contrast(
                                {k: val[n][k] for k in keys}, {k: val[b][k] for k in keys},
                                group=g, solver=s, pool=pool, iterations=it, metric=q, a=n, b=b)))
    return out


# --- E2.3 obstacles -----------------------------------------------------------------------------------------------

def feasible(r):
    return r['feasible'] == 'True'


def win_score(a, b, metric='E_arclen'):
    if feasible(a) != feasible(b):
        return 1.0 if feasible(a) else -1.0
    if not feasible(a):
        return 0.0
    return float(np.sign(float(b[metric]) - float(a[metric])))


def obs_contrast(x, y, metric='E_arclen', /, **labels):
    if set(x) != set(y):
        raise ValueError('unpaired obstacle cells')
    both = [k for k in x if feasible(x[k]) and feasible(y[k])]
    row = contrast({k: win_score(x[k], y[k], metric) for k in x}, **labels)
    row = dict(row, better_units=row.pop('n_higher'), worse_units=row.pop('n_lower'))   # +1 is a network win
    row.update(feasible_a=float(np.mean([feasible(r) for r in x.values()])),
               feasible_b=float(np.mean([feasible(r) for r in y.values()])), n_both_feasible=len(both))
    if both:
        f = add_factor(contrast({k: math.log(float(x[k][metric])) for k in both},
                                {k: math.log(float(y[k][metric])) for k in both}))
        row.update({c: f[c] for c in ('factor', 'factor_lo', 'factor_hi')})
    return row


def obs_primary(rows):
    have = set(values_of(rows, 'layout', str))
    if have != set(LAYOUTS):
        raise ValueError(f'the registered family needs all layouts, got {sorted(have)}')
    return with_holm([obs_contrast(*(select(rows, method=q, pool=pool, **state('adam', it, 'S2')) for q in (n, BASE)),
                                   family='F-OBS', a=n, b=BASE, pool=pool, iterations=it)
                      for pool, it in ((1, 0), (16, 100)) for n in NETS])


def obs_table(rows):
    out = []
    methods = values_of(rows, 'method', str)
    states = recorded(rows)
    for lay in values_of(rows, 'layout', str):
        for pool in values_of(rows, 'pool'):
            for s, it in states:
                cells = {m: select(rows, method=m, pool=pool, layout=lay, **state(s, it, 'S2')) for m in methods}
                for m in methods:
                    if m in (BASE, 'ray'):
                        continue
                    for b in (BASE, 'ray'):
                        for q in METRICS:
                            out.append(obs_contrast(cells[m], cells[b], q, layout=lay, pool=pool, solver=s,
                                                    iterations=it, metric=q, a=m, b=b))
    return out


# --- descriptive arm table -----------------------------------------------------------------------------------------

def arm_table(rows, unit, group):
    """Medians and rates per group, arm and recorded state (S0-S2 and all solver checkpoints)."""
    cells = {}
    for r in rows:
        key = (group(r), r['method'], int(r['pool']), int(r['steps']), r['stage'], r['solver'], int(r['iterations']))
        cells.setdefault(key, []).append(r)
    out = []
    for key, part in sorted(cells.items()):
        row = dict(zip(('group', 'method', 'pool', 'steps', 'stage', 'solver', 'iterations'), key), n=len(part),
                   n_units=len({unit(r['shape']) for r in part}),
                   feasible_rate=float(np.mean([feasible(r) for r in part])),
                   collision_rate=float(np.mean([r['collision'] == 'True' for r in part])))
        for c in ('E_arclen', 'E_param', 'length', 'jerk_constant', 'jerk_param', 'correction', 'polish_seconds',
                  'polish_grad_calls', 'raw_start_error'):
            row[c] = float(np.median([float(r[c]) for r in part]))
        for q in METRICS:
            v = [float(r[f'log_ratio_{q}']) for r in part if r.get(f'log_ratio_{q}')]
            row[f'n_reference_{q}'] = len(v)
            row[f'ratio_{q}'] = math.exp(np.median(v)) if v else ''
        out.append(row)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('mode', choices=['steps', 'ood', 'obs'])
    p.add_argument('--runs', nargs='+', required=True, help='complete run_prior_quality.py run directory names')
    p.add_argument('--out', required=True, help='new output directory')
    a = p.parse_args(argv)
    rows = load(a.runs)
    if a.mode == 'steps':
        prim, table, unit = steps_primary(rows), grid_table(rows), density
        extra = pool_rule(table)
        arms = arm_table(rows, unit, lambda r: f"seed{r['seed']}")
    elif a.mode == 'ood':
        prim, table, unit, extra = ood_primary(rows), ood_table(rows), stress_unit, None
        arms = arm_table(rows, unit, lambda r: STRESS.match(r['shape'])['family'])
    else:
        prim, table, unit, extra = obs_primary(rows), obs_table(rows), density, None
        arms = arm_table(rows, unit, lambda r: r['layout'])
    out = pathlib.Path(a.out)
    out.mkdir(parents=True)                      # refuses an existing directory
    write(out / 'primary.csv', prim)
    write(out / 'exploratory.csv', table)
    write(out / 'arms.csv', arms)
    if extra:
        write(out / 'pool_rule.csv', extra)
        print(extra)
    for r in prim:
        print(f"{r['family']} {r['a']} vs {r['b']} N={r['pool']} it={r['iterations']} median {r['median_diff']:+.3f} "
              f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] units {r['n_units']} p={r['p']:.3g} p_holm={r['p_holm']:.3g}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
