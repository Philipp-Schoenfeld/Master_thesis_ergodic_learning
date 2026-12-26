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
import itertools
import json
import math
import pathlib
import re
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12.analyze_e2 import (METRICS, NETS, RUNS, add_factor, contrast, read,  # noqa: E402
                                         timing_table, with_holm, write)
from research_2026_12.analyze_e27 import density  # noqa: E402
from research_2026_12.fingerprint import file_sha256  # noqa: E402
from research_2026_12.stats import cluster_bootstrap_ci, paired_unit_differences  # noqa: E402

BASE = 'tsp_fill'
MARGIN = math.log(1.1)
LAYOUTS = ('narrow_gate', 'diagonal_barrier', 'u_trap', 'dice6')
STRESS = re.compile(r'stress_(?P<family>[a-z]+)_(?P<level>.+)_s(?P<instance>\d+)$')
ID = ('shape', 'seed', 'layout', 'method', 'pool', 'steps', 'stage', 'solver', 'iterations')
STEPS = (4, 8, 16, 32, 100)
ARMS = (*NETS, 'selfsup', BASE, 'ray')
CHECKPOINTS = (5, 10, 25, 50, 100, 200, 500, 1000)


def target_names(mode):
    if mode == 'ood':
        from evaluation_full_matrix.stress_shapes import FAMILIES
        return {f'stress_{fam}_{tag}{v:g}_s{i}' for fam, (tag, levels, _) in FAMILIES.items()
                for v in levels for i in range(6)}
    frozen = json.loads((RUNS / 'e2_0_ref3000_val' / 'manifest.json').read_bytes())
    names = set(frozen['identity']['config']['targets'])
    if len(names) != 25 or len(set(map(density, names))) != 24:
        raise ValueError('incomplete frozen VAL panel')
    return names


def validate_panel(mode, rows):
    """Check the registered grid independently of the reported job counts, including symmetric losses."""
    steps = mode == 'steps'
    layouts = LAYOUTS if mode == 'obs' else ('none',)
    states = [(s, 'none', 0) for s in (('S0', 'S1', 'S2') if mode == 'obs' else ('S0', 'S1'))]
    states += [('S3', 'adam', 25)] if steps else [
        ('S3', solver, k) for solver in ('adam', 'tsvec') for k in CHECKPOINTS]
    expected = {(shape, seed, layout, method, pool, count, *state)
                for shape, layout, method, pool, count, state in itertools.product(
                    target_names(mode), layouts, NETS if steps else ARMS,
                    (1, 4, 16, 64) if steps else (1, 16), STEPS if steps else (16,), states)
                for seed in range(3 if steps and pool == 16 else 1)}
    starts = {}
    for r in rows:
        key = (r['shape'], int(r['seed']), r['layout'], r['method'], int(r['pool']), int(r['steps']),
               r['stage'], r['solver'], int(r['iterations']))
        if key not in expected:
            raise ValueError(f'unexpected or duplicate curve row {key}')
        expected.remove(key)
        xy = (float(r['start_x']), float(r['start_y']))
        if not all(map(math.isfinite, xy)) or starts.setdefault(key[:3], xy) != xy:
            raise ValueError(f'unpaired start {key}')
        if not steps and (float(r['tsvec_beta']), r['tsvec_coupling']) != (100., 'fixed'):
            raise ValueError(f'wrong TSVEC setting {key}')
        if r['feasible'] not in ('True', 'False') or not all(0 < float(r[q]) < math.inf for q in METRICS):
            raise ValueError(f'invalid outcome {key}')
    if expected:
        raise ValueError(f'incomplete {mode} panel, missing {len(expected)} rows, e.g. {min(expected)}')
    return starts


def check_manifests(mode, runs, time_run):
    """A smoke run, mismatched model, or a stale reference must never enter a registered table."""
    first = None
    for name in [*runs, *([time_run] if time_run else [])]:
        identity = json.loads((RUNS / name / 'manifest.json').read_bytes())['identity']
        c = identity['config']
        if first is None:
            first = identity
        ref = RUNS / c['reference_id'] if c.get('reference_id') else None
        if (c['mode'] != ('timing' if name == time_run else 'curves') or c['smoke']
                or c['shape_set'] != ('stress' if mode == 'ood' else 'VAL')
                or c['beta']['adam'] != 100 or c.get('fixed_start_seed') is not None
                or c['device'] != 'cuda' or c['cfg'] != 2 or c['particles'] != 256
                or identity['checkpoints'] != first['checkpoints'] or identity['code'] != first['code']
                or not ref or file_sha256(ref / 'best_known.csv') != c['reference_csv']):
            raise ValueError(f'incompatible run {name}')
        src = json.loads((ref / 'manifest.json').read_bytes())
        rc = src['identity']['config']
        if (src['fingerprint'] != c['reference_fingerprint'] or rc['obstacles'] != c['obstacles']
                or rc['stability'] != (mode == 'steps') or rc['budgets'] != ([3000] if mode == 'steps' else [1000])
                or any(rc['targets'][k] != v for k, v in c['targets'].items())):
            raise ValueError(f'incompatible reference for {name}')


def step_times(name, starts):
    """Summarize measured warm timings separately for each ODE count, never pooling different counts."""
    folder = RUNS / name
    status = json.loads((folder / 'status.json').read_bytes())
    manifest = folder / 'manifest.json'
    if manifest.exists():
        spec = json.loads(manifest.read_bytes())
        cfg = spec['identity']['config']
        if spec.get('extra', {}).get('single_model_resident') or 'timing_wrapper_sha256' in cfg:
            audit = json.loads((folder / 'vram_audit.json').read_bytes())
            expected_hash = file_sha256(_HERE / 'time_e26_steps_clean.py')
            if (cfg.get('timing_wrapper_sha256') != expected_hash or cfg.get('max_ratio') != 2.0
                    or audit['max_ratio_limit'] != 2.0 or audit['flagged_cells']
                    or len(audit['cells']) != 60):
                raise ValueError('Unverified single-resident timing audit')
    names = sorted(target_names('steps') - {'greek_upper_0'})
    targets = [names[i] for i in np.linspace(0, len(names)-1, 10, dtype=int)]
    expected = set(itertools.product(targets, NETS, (1, 16), STEPS, (0, 25), range(3)))
    per_step = {s: [] for s in STEPS}
    for r in read(folder / 'timing.csv'):
        key = (r['shape'], r['method'], int(r['pool']), int(r['steps']), int(r['iterations']), int(r['repeat']))
        if (key not in expected or r['solver'] != 'adam' or r['layout'] != 'none' or r['seed'] != '0'
                or starts[r['shape'], 0, 'none'] != (float(r['start_x']), float(r['start_y']))
                or not 0 < float(r['measured_seconds']) < math.inf):
            raise ValueError(f'invalid or duplicate timing row {key}')
        expected.remove(key)
        per_step[key[3]].append(r)
    if expected or status['complete_cells'] != status['total_cells']:
        raise ValueError('incomplete timing panel')
    return [dict(row, steps=s) for s, part in per_step.items() for row in timing_table(part, [])]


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
    # Subtracting separately rounded log energies can turn a tie at 1.10 into a signed difference.
    shifted = np.round(d - margin, decimals=12)
    shifted = shifted[shifted != 0]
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
              if {r['method'] for r in part if r['pool'] == n and round(r['factor_hi'], 12) <= 1.1} >= set(methods)]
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
    row['better_units'] = row.pop('n_higher')   # +1 is a network win
    row['worse_units'] = row.pop('n_lower')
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
    p.add_argument('--time_run', help='E2.6 time_end_to_end.py run directory name')
    p.add_argument('--out', required=True, help='new output directory')
    a = p.parse_args(argv)
    rows = load(a.runs)
    if a.time_run and a.mode != 'steps':
        p.error('--time_run applies only to steps')
    starts = validate_panel(a.mode, rows)
    check_manifests(a.mode, a.runs, a.time_run)
    times = step_times(a.time_run, starts) if a.time_run else []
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
    if times:
        write(out / 'timing.csv', times)
    if extra:
        write(out / 'pool_rule.csv', extra)
        print(extra)
    for r in prim:
        print(f"{r['family']} {r['a']} vs {r['b']} N={r['pool']} it={r['iterations']} median {r['median_diff']:+.3f} "
              f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] units {r['n_units']} p={r['p']:.3g} p_holm={r['p_holm']:.3g}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
