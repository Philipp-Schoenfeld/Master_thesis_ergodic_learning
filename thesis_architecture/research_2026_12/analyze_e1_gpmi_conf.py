"""E1.8-CONF: CONF25 out-of-sample confirmation of the GP-consistent greedy baseline (gpmi1).

Merges the analyze_e1 outputs of the frozen CONF25 run (`e1_6_conf`: 8 methods) with the CONF25
gpmi1 run (`e1_8_gpmi_conf`: 25 CONF25 shapes x 2 kernels x 3 seeds = 150 missions) produced by
the reviewed `run_blind_gpmi.py` under identical CONF25 shapes, starts, noise streams, planner
seeds, and H_ref.

Pre-registered (decisions.md 27.12.2026, before any CONF25 gpmi1 mission exists):
  - Two primary directional confirmation families of 6 one-sided paired Wilcoxon tests each
    (n = 25 independent CONF25 densities, 3-seed means per shape, 12-decimal rounding as in
    #109/#112, Holm within each family, alpha = 0.05):
      F-E18-CONF-RMDT90 and F-E18-CONF-H_mean:
        {rbf, ak} x gpmi1 vs {igreedy, dit630@0, dit630+A25}.
    Test direction is fixed strictly by the reviewed VAL median in
    `runs/e1_8_gpmi_val/analysis/gpmi/e18_primary.csv`.
  - Status rule (identical to #100/#110):
      confirmed      Holm-significant on CONF25 in VAL direction AND Holm-significant on VAL
      conf_only      Holm-significant on CONF25 in VAL direction, not Holm-significant on VAL
      contradicted   CONF25 median has opposite sign to VAL AND two-sided raw p < 0.05
      not_confirmed  otherwise (never implies equivalence)
  - Short-window guard: for every H window, H_60 and log_E_truth_60, any mission ending before the end of
    the window triggers conservative p = 1.0 (same rule as analyze_e1_factorial.effect_row in E1.8);
    the observed p is reported separately. RMDT90 stays censored at 60.
  - Exploratory outputs (no Holm): gpmi1 vs all 7 non-rw/non-selfsup E1.6 methods across
    RMDT90/RMDT75/H_mean/H_early/H_late/H_60, E_truth(60) directly from saved .npz paths,
    and per-cell clean planning time / IG per metre.

    python research_2026_12/analyze_e1_gpmi_conf.py --base e1_6_conf --ext e1_8_gpmi_conf
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np
from scipy.stats import wilcoxon

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import analyze_e1_factorial as fac  # noqa: E402
from research_2026_12 import analyze_e1_gpmi as gpmi  # noqa: E402
from research_2026_12 import analyze_e1_stats as base  # noqa: E402
from research_2026_12 import analyze_e1_truth as truth  # noqa: E402
from research_2026_12 import stats  # noqa: E402

PRIMARY_REF = gpmi.PRIMARY_REF  # ('igreedy', 'dit630@0', 'dit630+A25')
CONF_BASE_METHODS = ('dit630@0', 'dit630+A25', 'old500@0', 'old500+A25', 'lin+A100', 'lawn', 'igreedy')
EXT_METHODS = ('gpmi1',)
ENDPOINTS = ('RMDT90', 'RMDT75') + tuple(fac.PHASES) + ('H_60',)
WINDOW_END = dict({e: hi for e, (_, hi) in fac.PHASES.items()}, H_60=60)   # RMDT stays censored at 60
DEFAULT_VAL_PRIMARY = base.RUNS_ROOT / 'e1_8_gpmi_val' / 'analysis' / 'gpmi' / 'e18_primary.csv'


def check_protocol_conf(man_a: dict, man_b: dict, cfg_a: dict, cfg_b: dict) -> None:
    """Require shared CONF25 E1.6 protocol plus the registered gpmi_v1 extension parameters."""
    fac.check_compatible(man_a, man_b, cfg_a, cfg_b)
    cfg_a_id = man_a['identity']['config']
    cfg_b_id = man_b['identity']['config']
    registered = dict(version='gpmi_v1', methods={'gpmi1': 1, 'gpmi4': 4}, headings=32)
    if (cfg_a_id.get('shape_set') != 'CONF25' or cfg_b_id.get('shape_set') != 'CONF25'
            or cfg_b_id.get('obstacles') != 'none' or cfg_b_id.get('extension') != registered
            or cfg_b.get('d_max') != 60 or cfg_b.get('step') != 1 or cfg_b.get('ak_rule') != 'causal'):
        raise ValueError('unexpected E1.8-CONF protocol')


def directional_wilcoxon(u: np.ndarray, direction: str) -> tuple[float, float, int]:
    """Paired Wilcoxon with 12-decimal rounding (#109/#112): returns (p_one_sided, p_two_sided, n_nonzero)."""
    arr = np.round(np.asarray(u, dtype=float), 12)
    nz = arr[arr != 0.0]
    if nz.size == 0:
        return 1.0, 1.0, 0
    alt = 'less' if direction == 'less' else 'greater'
    p_one = float(wilcoxon(nz, alternative=alt, zero_method='wilcox', method='auto').pvalue)
    p_two = float(wilcoxon(nz, alternative='two-sided', zero_method='wilcox', method='auto').pvalue)
    return p_one, p_two, int(nz.size)


def classify_status(val_med: float, val_sig: bool, conf_med: float, conf_sig_holm: bool, p_two: float) -> str:
    if conf_sig_holm:
        return 'confirmed' if val_sig else 'conf_only'
    if val_med != 0.0 and conf_med * val_med < 0.0 and p_two < 0.05:
        return 'contradicted'
    return 'not_confirmed'


def load_val_directions(path: pathlib.Path) -> dict[tuple[str, str, str], dict]:
    """Read frozen VAL medians and Holm verdicts from reviewed e18_primary.csv."""
    rows = base.read_csv(path)
    out = {}
    for r in rows:
        key = (r['kernel'], r['effect'], r['endpoint'])
        out[key] = dict(
            val_median=float(r['median_diff']),
            val_p_holm=float(r['p_holm']),
            val_reject=str(r['reject_holm']) == 'True',
        )
    expected = {(k, f'gpmi1_vs_{b}', e) for e in fac.PRIMARY for k in base.KERNELS for b in PRIMARY_REF}
    if set(out) != expected:
        raise ValueError(f'VAL primary table mismatch: missing={sorted(expected - set(out))}')
    return out


def _unit_differences(values: dict, kernel: str, a: str, b: str, endpoint: str) -> tuple[np.ndarray, int, int]:
    """Per-shape paired means for (a - b) on CONF25 (no duplicate merge); returns (u, n_pairs, short_missions)."""
    va = values[kernel, a].get(endpoint, {})
    vb = values[kernel, b].get(endpoint, {})
    la = values[kernel, a]['last_observed']
    lb = values[kernel, b]['last_observed']
    all_keys = sorted(set(la) & set(lb))
    end = WINDOW_END.get(endpoint, 60)
    short = sum(1 for key in all_keys if la[key] < end - 1e-9 or lb[key] < end - 1e-9)
    pairs = [k for k in all_keys if k in va and k in vb and math.isfinite(va[k]) and math.isfinite(vb[k])]
    by_shape: dict[str, list[float]] = {}
    for shape, seed in pairs:
        by_shape.setdefault(shape, []).append(float(va[shape, seed]) - float(vb[shape, seed]))
    u = np.array([float(np.mean(by_shape[s])) for s in sorted(by_shape)], dtype=float)
    return u, len(pairs), short


def analyse_conf(
    missions: list[dict],
    horizons: list[dict],
    val_dirs: dict[tuple[str, str, str], dict],
    n_boot: int = 10_000,
    rounds_info: list[dict] | None = None,
) -> dict:
    """Compute primary directional confirmation tables, exploratory contrasts, and cell summaries."""
    values = fac.endpoint_values(missions, horizons)
    for r in horizons:
        if r['D'] == 60 and math.isfinite(r['hellinger']):
            values[r['kernel'], r['method']].setdefault('H_60', {})[r['shape'], r['seed']] = float(r['hellinger'])
    for r in missions:
        values[r['kernel'], r['method']].setdefault('last_observed', {})[r['shape'], r['seed']] = float(r['last_observed'])

    primary = []
    for e in fac.PRIMARY:
        fam_rows = []
        for k in base.KERNELS:
            for b in PRIMARY_REF:
                effect = f'gpmi1_vs_{b}'
                vinfo = val_dirs[(k, effect, e)]
                vmed = vinfo['val_median']
                direction = 'less' if vmed < 0.0 else ('greater' if vmed > 0.0 else 'none')
                u, n_pairs, short = _unit_differences(values, k, 'gpmi1', b, e)
                ci = stats.cluster_bootstrap_ci(u, n_boot=n_boot)
                if direction == 'none':
                    p_obs, p_two, n_nz = 1.0, 1.0, int(np.sum(np.round(u, 12) != 0.0))
                else:
                    p_obs, p_two, n_nz = directional_wilcoxon(u, direction)
                p_use = 1.0 if (e == 'H_mean' and short > 0) else p_obs
                fam_rows.append(dict(
                    kernel=k, effect=effect, endpoint=e, family=f'F-E18-CONF-{e}',
                    val_median=vmed, val_p_holm=vinfo['val_p_holm'], val_reject=vinfo['val_reject'],
                    val_direction=direction, n_units=int(u.size), n_pairs=n_pairs, n_nonzero=n_nz,
                    short_window_missions=short, median_diff=ci['estimate'], ci_lo=ci['lo'], ci_hi=ci['hi'],
                    mean_diff=float(np.mean(u)) if u.size else math.nan,
                    p_one_observed=p_obs, p_one=p_use, p_two=p_two,
                ))
        h = stats.holm([r['p_one'] for r in fam_rows])
        for r, pa, rj in zip(fam_rows, h['p_adj'], h['reject']):
            r['family_size'] = len(fam_rows)
            r['p_holm'] = float(pa)
            r['reject_holm'] = bool(rj)
            r['status'] = classify_status(r['val_median'], r['val_reject'], r['median_diff'], bool(rj), r['p_two'])
        primary.extend(fam_rows)

    exploratory = []
    for k in base.KERNELS:
        for b in CONF_BASE_METHODS:
            for e in ENDPOINTS:
                u, n_pairs, short = _unit_differences(values, k, 'gpmi1', b, e)
                ci = stats.cluster_bootstrap_ci(u, n_boot=n_boot)
                _, p_two_obs, n_nz = directional_wilcoxon(u, 'less')
                p_use = 1.0 if (e in WINDOW_END and short > 0) else p_two_obs
                exploratory.append(dict(
                    kernel=k, effect=f'gpmi1_vs_{b}', endpoint=e, family='exploratory',
                    n_units=int(u.size), n_pairs=n_pairs, n_nonzero=n_nz,
                    short_window_missions=short, median_diff=ci['estimate'], ci_lo=ci['lo'], ci_hi=ci['hi'],
                    mean_diff=float(np.mean(u)) if u.size else math.nan,
                    p_two_observed=p_two_obs, p_two=p_use,
                ))

    plan_times: dict[tuple[str, str], list[float]] = {}
    ig_per_m: dict[tuple[str, str], list[float]] = {}
    if rounds_info:
        by_m: dict[tuple[str, str, str, int], list[dict]] = {}
        for r in rounds_info:
            by_m.setdefault((r['kernel'], r['method'], r['shape'], int(r['seed'])), []).append(r)
        for (k, m, _s, _sd), rows in by_m.items():
            if not any(str(x.get('contended', 'False')) == 'True' for x in rows):
                plan_times.setdefault((k, m), []).extend(float(x['t_plan']) for x in rows)
            tot_len = sum(float(x['realized_len']) for x in rows)
            tot_ig = sum(float(x['info_gain']) for x in rows)
            if tot_len > 0:
                ig_per_m.setdefault((k, m), []).append(tot_ig / tot_len)

    cells = []
    for k in base.KERNELS:
        for m in EXT_METHODS + CONF_BASE_METHODS:
            ms = [r for r in missions if (r['kernel'], r['method']) == (k, m)]
            by_s: dict[str, list[float]] = {}
            for r in ms:
                by_s.setdefault(r['shape'], []).append(1.0 if r['rec90'] else 0.0)
            row = dict(
                kernel=k, method=m, n=len(ms), n_units=len(by_s),
                share_rec90=float(np.mean([np.mean(v) for v in by_s.values()])),
                mission_share_rec90=float(np.mean([1.0 if r['rec90'] else 0.0 for r in ms])),
                t_plan_med_clean=float(np.median(plan_times[(k, m)])) if (k, m) in plan_times else math.nan,
                ig_per_m_med=float(np.median(ig_per_m[(k, m)])) if (k, m) in ig_per_m else math.nan,
            )
            for e in ENDPOINTS:
                obs = values[k, m].get(e, {})
                s_map: dict[str, list[float]] = {}
                for (sh, _sd), v in obs.items():
                    if math.isfinite(v):
                        s_map.setdefault(sh, []).append(float(v))
                u = np.array([float(np.mean(s_map[s])) for s in sorted(s_map)], dtype=float)
                row[f'{e}_median'] = float(np.median(u)) if u.size else math.nan
                row[f'{e}_mean'] = float(np.mean(u)) if u.size else math.nan
            cells.append(row)

    summary = dict(
        n_primary=len(primary),
        confirmed=[f"{r['family']}:{r['kernel']}:{r['effect']}" for r in primary if r['status'] == 'confirmed'],
        contradicted=[f"{r['family']}:{r['kernel']}:{r['effect']}" for r in primary if r['status'] == 'contradicted'],
        rbf_all_6_confirmed=all(r['status'] == 'confirmed' for r in primary if r['kernel'] == 'rbf'),
    )
    return dict(e18_conf_primary=primary, e18_conf_exploratory=exploratory, e18_conf_cells=cells, summary=summary)


def mission_e_arclen_60(run_dir: pathlib.Path, missions: list[dict], coeffs: dict) -> dict[tuple[str, str], dict[tuple[str, int], float]]:
    """Compute log(E_arclen(60)) directly from saved mission .npz paths using analyze_e1_truth.prefix."""
    from research_2026_12 import run_blind_missions as rbm
    import solver_adapters as sa
    out: dict[tuple[str, str], dict[tuple[str, int], float]] = {}
    for m in missions:
        npz, _ = rbm.mission_paths(run_dir, m['kernel'], m['shape'], int(m['seed']), m['method'])
        with np.load(npz) as rec:
            x = truth.prefix(rec['path_xy'], 60.0)
        if x is not None:
            val = float(sa.ergodic_arclen_batch(x[None], *coeffs[m['shape']])[0])
            if math.isfinite(val) and val > 0.0:
                out.setdefault((m['kernel'], m['method']), {})[(m['shape'], int(m['seed']))] = math.log(val)
    return out


def compute_e_truth_conf(base_run: str, ext_run: str, n_boot: int) -> list[dict]:
    """Compute exploratory log E_arclen_truth(60) contrasts for gpmi1 vs CONF_BASE_METHODS."""
    from research_2026_12 import run_blind_missions as rbm
    import solver_adapters as sa
    base_dir = base.RUNS_ROOT / base_run
    ext_dir = base.RUNS_ROOT / ext_run
    e_base = base.read_csv(base_dir / 'analysis' / 'stats_truth' / 'e_truth.csv')
    by_km: dict[tuple[str, str], dict[tuple[str, int], float]] = {}
    for r in e_base:
        val = float(r['Earc_60'])
        if math.isfinite(val) and val > 0.0:
            by_km.setdefault((r['kernel'], r['method']), {})[(r['shape'], int(r['seed']))] = math.log(val)

    cfg = json.loads((ext_dir / 'manifest.json').read_text(encoding='utf-8'))['identity']['config']
    coeffs = {name: sa.compute_phi_k(phi) for name, phi in
              rbm.load_shape_set(cfg['shape_set'], None, cfg['sensor']['truth_res'])}
    ms_ext = [m for m in base.read_csv(ext_dir / 'analysis' / 'missions.csv') if m['method'] in EXT_METHODS]
    for km, d in mission_e_arclen_60(ext_dir, ms_ext, coeffs).items():
        by_km[km] = d

    ms_all = base.read_csv(base_dir / 'analysis' / 'missions.csv') + ms_ext
    last_obs: dict[tuple[str, str], dict[tuple[str, int], float]] = {}
    for m in ms_all:
        last_obs.setdefault((m['kernel'], m['method']), {})[(m['shape'], int(m['seed']))] = float(m['last_observed'])

    out = []
    for k in base.KERNELS:
        for b in CONF_BASE_METHODS:
            va = by_km.get((k, 'gpmi1'), {})
            vb = by_km.get((k, b), {})
            la, lb = last_obs[(k, 'gpmi1')], last_obs[(k, b)]
            all_keys = sorted(set(la) & set(lb))
            short = sum(1 for key in all_keys if la[key] < 60.0 - 1e-9 or lb[key] < 60.0 - 1e-9)
            pairs = [key for key in all_keys if key in va and key in vb]
            by_s: dict[str, list[float]] = {}
            for sh, sd in pairs:
                by_s.setdefault(sh, []).append(va[sh, sd] - vb[sh, sd])
            u = np.array([float(np.mean(by_s[s])) for s in sorted(by_s)], dtype=float)
            ci = stats.cluster_bootstrap_ci(u, n_boot=n_boot)
            _, p_two_obs, n_nz = directional_wilcoxon(u, 'less')
            out.append(dict(
                kernel=k, effect=f'gpmi1_vs_{b}', endpoint='log_E_arclen_60', family='exploratory',
                n_units=int(u.size), n_pairs=len(pairs), n_nonzero=n_nz, short_window_missions=short,
                factor=math.exp(ci['estimate']), factor_lo=math.exp(ci['lo']), factor_hi=math.exp(ci['hi']),
                p_two_observed=p_two_obs, p_two=1.0 if short > 0 else p_two_obs,
            ))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--base', default='e1_6_conf')
    p.add_argument('--ext', default='e1_8_gpmi_conf')
    p.add_argument('--val_primary', type=pathlib.Path, default=DEFAULT_VAL_PRIMARY)
    p.add_argument('--out', default='', help='default: <ext run>/analysis/gpmi_conf')
    p.add_argument('--n_boot', type=int, default=10_000)
    p.add_argument('--skip_e_truth', action='store_true')
    a = p.parse_args(argv)

    man_a, cfg_a, ms_a, hz_a = fac.read_run(a.base)
    man_b, cfg_b, ms_b, hz_b = fac.read_run(a.ext)
    check_protocol_conf(man_a, man_b, cfg_a, cfg_b)

    from research_2026_12 import run_blind_missions as rbm
    cfg = man_b['identity']['config']
    shapes = sorted({s for s, _ in rbm.load_shape_set('CONF25', None, cfg['sensor']['truth_res'])})
    if len(shapes) != 25 or not all(s.startswith('conf_') for s in shapes):
        raise ValueError(f'expected 25 conf_* shapes, got {len(shapes)}')
    ms = [r for r in ms_a if r['method'] in CONF_BASE_METHODS] + [r for r in ms_b if r['method'] in EXT_METHODS]
    hz = [r for r in hz_a if r['method'] in CONF_BASE_METHODS] + [r for r in hz_b if r['method'] in EXT_METHODS]
    fac.validate_panel(ms, hz, EXT_METHODS + CONF_BASE_METHODS, shapes)

    ri = []
    for run in (a.base, a.ext):
        rip = base.RUNS_ROOT / run / 'analysis' / 'rounds_info.csv'
        if rip.exists():
            ri.extend(base.read_csv(rip))
    val_dirs = load_val_directions(a.val_primary)
    res = analyse_conf(ms, hz, val_dirs, n_boot=a.n_boot, rounds_info=ri)

    out = pathlib.Path(a.out) if a.out else base.RUNS_ROOT / a.ext / 'analysis' / 'gpmi_conf'
    out.mkdir(parents=True, exist_ok=True)
    for name in ('e18_conf_primary', 'e18_conf_exploratory', 'e18_conf_cells'):
        base.write_csv(out / f'{name}.csv', res[name])
    if not a.skip_e_truth:
        et_rows = compute_e_truth_conf(a.base, a.ext, a.n_boot)
        base.write_csv(out / 'e18_conf_e_truth.csv', et_rows)
    (out / 'e18_conf_summary.json').write_text(json.dumps(res['summary'], indent=2), encoding='utf-8')
    for r in res['e18_conf_primary']:
        print(f"[E1.8-CONF] {r['family']} {r['kernel']} {r['effect']}: {r['median_diff']:+.4g} "
              f"[{r['ci_lo']:+.4g}, {r['ci_hi']:+.4g}] p_holm={r['p_holm']:.3g} -> {r['status']}")
    print(f'[E1.8-CONF] wrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
