"""E1.9-CONF: confirmation of the simple tour (tsp_ucb) and the classical ergodic feedback (smc) on CONF25.

Rule: decisions.md 27.12.2026 (#155), written before any CONF25 mission of the two methods. Differences are
method - reference per (shape, seed), averaged over 3 seeds per density; lower is better.
  - Direction of every one-sided Wilcoxon test: sign of the VAL median, frozen by `freeze` in val_directions.csv.
    A VAL median of zero gives no direction and p = 1.
  - Holm over the complete family, one family per endpoint (RMDT90, mean H over D = 1..60), both kernels:
      tsp (primary, 6 tests)    tsp_ucb vs dit630@0, igreedy, gpmi1
      smc (secondary, 6 tests)  smc     vs dit630@0, igreedy, lin+A100
      sun (secondary, 2 tests)  tsp_ucb vs dit630+S60, only if the E1.6-Sun run is complete
  - A mission that ends inside an H window sets p = 1 for that window (as in E1.6 and E1.8); RMDT90 is
    censored at 60. Status labels as in analyze_e1_gpmi_conf.classify_status.
  - Everything else (other references and endpoints, E_truth, rates) is exploratory without Holm.

    python research_2026_12/analyze_e1_smc_tsp_conf.py freeze
    python research_2026_12/analyze_e1_smc_tsp_conf.py analyse
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import analyze_e1_gpmi_conf as gc  # noqa: E402
from research_2026_12 import e19_supplement as sup  # noqa: E402
from research_2026_12 import run_blind_smc_tsp as runner  # noqa: E402

fac, base = gc.fac, gc.base
FAMILIES = {'tsp': ('tsp_ucb', ('dit630@0', 'igreedy', 'gpmi1')),
            'smc': ('smc', ('dit630@0', 'igreedy', 'lin+A100')),
            'sun': ('tsp_ucb', ('dit630+S60',))}
# First run of each set is the protocol reference for all others.
VAL_RUNS = {'e1_1_main_val': ('dit630@0', 'igreedy', 'lin+A100'), 'e1_9_smc_tsp_val': runner.METHODS,
            'e1_8_gpmi_val': ('gpmi1',), 'e1_4_factorial_val': ('dit630+S60',)}
CONF_RUNS = {'e1_6_conf': gc.CONF_BASE_METHODS, 'e1_9_smc_tsp_conf': runner.METHODS, 'e1_8_gpmi_conf': ('gpmi1',)}
SUN_RUN = {'e1_6_sun_conf': ('dit630+S60',)}
ENDPOINTS = gc.ENDPOINTS + ('log_E_truth_60',)
WINDOW_END = dict(gc.WINDOW_END, log_E_truth_60=60)
DIRECTIONS = base.RUNS_ROOT.parent / 'e1_9_conf' / 'val_directions.csv'


def load_runs(runs: dict, shape_set: str):
    """Merge the analysed runs after checking protocol, code, checkpoints, H_ref and completeness."""
    from research_2026_12 import run_blind_missions as rbm
    ms, hz, ref = [], [], None
    for run, methods in runs.items():
        man, cfg, m, h = fac.read_run(run)
        conf = man['identity']['config']
        ref = ref or (man, cfg)
        if ref[0] is not man:
            fac.check_compatible(ref[0], man, ref[1], cfg)
        if (conf['shape_set'] != shape_set or conf['obstacles'] != 'none'
                or (cfg['d_max'], cfg['step'], cfg['ak_rule']) != (60, 1, 'causal')):
            raise ValueError(f'{run}: unexpected protocol')
        if set(methods) == set(runner.METHODS) and conf.get('extension') != runner_extension():
            raise ValueError(f'{run}: unexpected smc/tsp_ucb parameters')
        shapes = {s for s, _ in rbm.load_shape_set(shape_set, None, conf['sensor']['truth_res'])}
        m, h = ([r for r in x if r['method'] in methods] for x in (m, h))
        fac.validate_panel(m, h, methods, shapes)
        ms += m
        hz += h
    return ms, hz


def runner_extension() -> dict:
    return dict(version='smc_tsp_v1', methods=['smc', 'tsp_ucb'], smc_step=0.025, smc_headings=32,
                tsp_n_points=12, tsp_min_dist=0.10, tsp_source='phi', tsp_fill=True)


def collect(missions, horizons) -> dict:
    """{(kernel, method): {endpoint: {(shape, seed): value}}} including the last observed distance."""
    values = fac.endpoint_values(missions, horizons)
    for r in horizons:
        if r['D'] == 60 and math.isfinite(r['hellinger']):
            values[r['kernel'], r['method']].setdefault('H_60', {})[r['shape'], r['seed']] = r['hellinger']
    for r in missions:
        values[r['kernel'], r['method']].setdefault('last', {})[r['shape'], r['seed']] = r['last_observed']
    return values


def contrast(values, kernel, a, b, endpoint, duplicates, n_boot) -> tuple[np.ndarray, dict]:
    """Unit differences a - b and their description; both methods must cover the same missions."""
    la, lb = values[kernel, a]['last'], values[kernel, b]['last']
    if set(la) != set(lb):
        raise ValueError(f'unpaired missions: {kernel} {a} {b}')
    va, vb = values[kernel, a].get(endpoint, {}), values[kernel, b].get(endpoint, {})
    diffs = {k: va[k] - vb[k] for k in la if k in va and k in vb and math.isfinite(va[k] - vb[k])}
    units, u, _ = base.two_step_unit_means(diffs, duplicates)
    u = np.round(u, 12)
    end = WINDOW_END.get(endpoint, 0)
    ci = gc.stats.cluster_bootstrap_ci(u, n_boot=n_boot)
    return u, dict(kernel=kernel, method=a, reference=b, endpoint=endpoint, n_units=len(units), n_pairs=len(diffs),
                   n_nonzero=int(np.count_nonzero(u)), n_better=int(np.sum(u < 0)),
                   short_window_missions=sum(min(la[k], lb[k]) < end for k in la),
                   median_diff=ci['estimate'], ci_lo=ci['lo'], ci_hi=ci['hi'], mean_diff=float(np.mean(u)))


def family_rows(values, duplicates, n_boot, families, directions=None) -> list[dict]:
    """VAL (directions None): two-sided tests. CONF25: one-sided tests in the frozen VAL direction."""
    out = []
    for name in families:
        a, refs = FAMILIES[name]
        for e in fac.PRIMARY:
            fam = []
            for k in base.KERNELS:
                for b in refs:
                    u, row = contrast(values, k, a, b, e, duplicates, n_boot)
                    val = directions[name, k, b, e] if directions else None
                    side = 'greater' if val and val['median_diff'] > 0 else 'less'
                    p_one, p_two, _ = gc.directional_wilcoxon(u, side)
                    if val and val['median_diff'] == 0:
                        p_one, side = 1.0, 'none'
                    p = p_one if val else p_two
                    blocked = row['short_window_missions'] > 0
                    row.update(family=name, p_observed=p, p=1.0 if blocked else p, p_two=1.0 if blocked else p_two)
                    if val:
                        row.update(direction=side, val_median=val['median_diff'], val_reject=val['reject_holm'])
                    fam.append(row)
            h = gc.stats.holm([r['p'] for r in fam])
            for r, p, rej in zip(fam, h['p_adj'], h['reject']):
                r.update(family_size=len(fam), p_holm=float(p), reject_holm=bool(rej))
                if directions:
                    r['status'] = gc.classify_status(r['val_median'], r['val_reject'], r['median_diff'], bool(rej),
                                                     r['p_two'])
            out += fam
    return out


def load_directions(path) -> dict:
    out = {(r['family'], r['kernel'], r['reference'], r['endpoint']):
           dict(median_diff=float(r['median_diff']), reject_holm=str(r['reject_holm']) == 'True')
           for r in base.read_csv(path)}
    want = {(f, k, b, e) for f, (_, refs) in FAMILIES.items() for k in base.KERNELS for b in refs for e in fac.PRIMARY}
    if set(out) != want:
        raise ValueError(f'{path}: unexpected set of directions')
    return out


def exploratory_rows(values, refs, n_boot) -> list[dict]:
    out = []
    for k in base.KERNELS:
        for a in runner.METHODS:
            for b in refs + (('smc',) if a == 'tsp_ucb' else ()):
                for e in ENDPOINTS:
                    u, row = contrast(values, k, a, b, e, {}, n_boot)
                    p = gc.directional_wilcoxon(u, 'less')[1]
                    row.update(p_uncorrected=1.0 if row['short_window_missions'] else p)
                    if e.startswith('log_'):
                        row.update({f'factor_{n}': math.exp(row[c]) for n, c in
                                    (('median', 'median_diff'), ('lo', 'ci_lo'), ('hi', 'ci_hi'))})
                    out.append(row)
    return out


def cell_rows(missions, values, methods) -> list[dict]:
    out = []
    for k in base.KERNELS:
        for m in methods:
            rec = {(r['shape'], r['seed']): float(r['rec90']) for r in missions
                   if (r['kernel'], r['method']) == (k, m)}
            row = dict(kernel=k, method=m, n=len(rec), share_rec90=float(np.mean(list(rec.values()))),
                       n_short=sum(v < 60 for v in values[k, m]['last'].values()))
            for e in ENDPOINTS:
                u = base.two_step_unit_means(values[k, m].get(e, {}), {})[1]
                row[f'{e}_median'] = float(np.median(u)) if u.size else math.nan
            out.append(row)
    return out


def add_e_truth(values, missions, runs) -> None:
    """log E_truth(60): stored reviewed values for E1.6, recomputed from the saved paths for the other runs."""
    from research_2026_12 import run_blind_missions as rbm  # adds the solver paths
    import solver_adapters as sa
    first, *others = runs
    man = json.loads((base.RUNS_ROOT / first / 'manifest.json').read_text(encoding='utf-8'))
    res = man['identity']['config']['sensor']['truth_res']
    coeffs = {n: sa.compute_phi_k(t) for n, t in rbm.load_shape_set('CONF25', None, res)}
    for r in base.read_csv(base.RUNS_ROOT / first / 'analysis/stats_truth/e_truth.csv'):
        if r['method'] in runs[first] and math.isfinite(r['Earc_60']) and r['Earc_60'] > 0.0:
            values[r['kernel'], r['method']].setdefault('log_E_truth_60', {})[r['shape'], r['seed']] = \
                math.log(r['Earc_60'])
    for run in others:
        sel = [m for m in missions if m['method'] in runs[run]]
        for cell, d in gc.mission_e_arclen_60(base.RUNS_ROOT / run, sel, coeffs).items():
            values[cell]['log_E_truth_60'] = d


def sun_ready() -> bool:
    d = base.RUNS_ROOT / next(iter(SUN_RUN))
    status = d / 'status.json'
    return (status.is_file() and json.loads(status.read_text(encoding='utf-8')).get('complete') is True
            and all((d / 'analysis' / f).is_file()
                    for f in ('missions.csv', 'horizons.csv', 'rounds_info.csv', 'analysis_config.json')))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('command', choices=('freeze', 'analyse'))
    p.add_argument('--out', type=pathlib.Path, help='freeze: CSV file; analyse: directory '
                   '(default <ext run>/analysis/smc_tsp_conf)')
    p.add_argument('--directions', type=pathlib.Path, default=DIRECTIONS)
    p.add_argument('--n_boot', type=int, default=10_000)
    a = p.parse_args(argv)

    if a.command == 'freeze':
        out = a.out or DIRECTIONS
        if out.exists():
            raise SystemExit(f'{out} is frozen already')
        rows = family_rows(collect(*load_runs(VAL_RUNS, 'VAL')), base.DEFAULT_DUPLICATES, a.n_boot, FAMILIES)
        out.parent.mkdir(parents=True, exist_ok=True)
        base.write_csv(out, rows)
    else:
        directions = load_directions(a.directions)
        with_sun = sun_ready()
        runs = dict(CONF_RUNS, **(SUN_RUN if with_sun else {}))
        missions, horizons = load_runs(runs, 'CONF25')
        values = collect(missions, horizons)
        add_e_truth(values, missions, runs)
        out = a.out or base.RUNS_ROOT / 'e1_9_smc_tsp_conf' / 'analysis' / 'smc_tsp_conf'
        out.mkdir(parents=True, exist_ok=True)
        rows = family_rows(values, {}, a.n_boot, [f for f in FAMILIES if f != 'sun' or with_sun], directions)
        refs = tuple(m for run, ms in runs.items() if run != 'e1_9_smc_tsp_conf' for m in ms)
        base.write_csv(out / 'e19_conf_families.csv', rows)
        base.write_csv(out / 'e19_conf_exploratory.csv', exploratory_rows(values, refs, a.n_boot))
        base.write_csv(out / 'e19_conf_cells.csv', cell_rows(missions, values, runner.METHODS + refs))
        info = [r for run, ms in runs.items() for r in base.read_csv(base.RUNS_ROOT / run / 'analysis/rounds_info.csv')
                if r['method'] in ms]
        base.write_csv(out / 'e19_conf_rates.csv', sup.rates(info, missions, runner.METHODS + refs, a.n_boot))
        if not with_sun:
            print('[E1.9-CONF] E1.6-Sun is not complete: family sun not evaluated')
    for r in rows:
        print(f"[E1.9-CONF] {r['family']} {r['endpoint']} {r['kernel']} {r['method']} vs {r['reference']}: "
              f"{r['median_diff']:+.4g} [{r['ci_lo']:+.4g}, {r['ci_hi']:+.4g}] p_holm={r['p_holm']:.3g} "
              f"{r.get('status', '')}")
    print(f'[E1.9-CONF] wrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())