"""Analysis for #151: S2 RBF length-scale sensitivity of gpmi1 (coupled and misspecified arms).

Read-only on run directories; reuses `analyze_e1_factorial`, `analyze_e1_gpmi`,
`analyze_e1_gpmi_conf`, `analyze_e1_stats`, and `stats`.

Pre-registered exploratory rules (decisions.md, 27.12.2026, #151):
  - `coupled`: pairs `e1_s2_gpmi_ls004_val` with `e1_s2_ls004_val` (ls=0.04) and
    `e1_s2_gpmi_ls016_val` with `e1_s2_ls016_val` (ls=0.16) on VAL RBF (n = 24 merged densities,
    A=greek_upper_0, 3 seeds = 75 missions per arm/level).
    Own exploratory Holm families (6 two-sided Wilcoxon tests each, 12-decimal rounding,
    10,000-resample cluster bootstrap 95% CIs, alpha = 0.05):
      F-S2-GPMI-RMDT90: {0.04, 0.16} x gpmi1 vs {igreedy, dit630@0, dit630+A25}
      F-S2-GPMI-H_mean: same 6 contrasts (short-window guard: p = 1.0 if last_observed < 60)
    Plus exploratory comparisons vs all 8 S2 methods across all endpoints, E_truth(60) from saved
    .npz paths, clean planning times, and optional matched-ls=0.08 context from e1_8_gpmi_val.
  - `misspec`: pairs `e1_s2_gpmi_mis004_val` (plan=0.04, score=0.08) and `e1_s2_gpmi_mis016_val`
    (plan=0.16, score=0.08) against `e1_1_main_val` (and optionally `e1_8_gpmi_val` matched gpmi1)
    on VAL RBF (n = 24 merged densities, 3 seeds).
    Own exploratory Holm families: F-S2-GPMI-MIS-RMDT90 and F-S2-GPMI-MIS-H_mean (6 tests each),
    plus exploratory degradation contrast against matched gpmi1 (plan=0.08, score=0.08).

Usage (from repository root):
    python thesis_architecture/research_2026_12/analyze_e1_gpmi_s2.py coupled \
        --pair 0.04:e1_s2_ls004_val:e1_s2_gpmi_ls004_val \
        --pair 0.16:e1_s2_ls016_val:e1_s2_gpmi_ls016_val \
        --out Kontext/2026-12-19_autonome_forschung/e1_sens/s2_gpmi_coupled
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
from research_2026_12 import analyze_e1_gpmi_conf as gconf  # noqa: E402
from research_2026_12 import analyze_e1_stats as base  # noqa: E402
from research_2026_12 import analyze_e1_truth as truth  # noqa: E402
from research_2026_12 import run_blind_gpmi_s2 as rgs2  # noqa: E402
from research_2026_12 import run_blind_missions as rbm  # noqa: E402
from research_2026_12 import run_blind_sensitivities as rbs  # noqa: E402
from research_2026_12 import stats  # noqa: E402

PRIMARY_REF = gpmi.PRIMARY_REF  # ('igreedy', 'dit630@0', 'dit630+A25')
S2_BASE_METHODS = tuple(rbm.expand_methods('M1c,dit630@0,old500@0'))
ENDPOINTS = gconf.ENDPOINTS
WINDOW_END = gconf.WINDOW_END


def _two_sided_wilcoxon(u: np.ndarray) -> tuple[float, int]:
    """Two-sided Wilcoxon signed-rank test with 12-decimal rounding (#109/#112)."""
    arr = np.round(np.asarray(u, dtype=float), 12)
    nz = arr[arr != 0.0]
    if nz.size == 0:
        return 1.0, 0
    p = float(wilcoxon(nz, alternative='two-sided', zero_method='wilcox', method='auto').pvalue)
    return p, int(nz.size)


def check_compatible_s2(
    man_base: dict,
    man_ext: dict,
    cfg_base: dict,
    cfg_ext: dict,
    expected_mode: str,
    expected_score_ls: float,
    expected_plan_ls: float,
) -> None:
    """Verify strict pairing between base S2/E1.1 run and gpmi_s2 extension run."""
    cb = man_base['identity']['config']
    ce = man_ext['identity']['config']
    s2_ext = ce.get('gpmi_s2_extension') or {}
    if (s2_ext.get('version') != rgs2.EXTENSION_VERSION
            or s2_ext.get('mode') != expected_mode
            or abs(float(s2_ext.get('lengthscale', -1.0)) - expected_score_ls) > 1e-9
            or abs(float(s2_ext.get('plan_lengthscale', -1.0)) - expected_plan_ls) > 1e-9):
        raise ValueError(f'gpmi_s2_extension mismatch: got {s2_ext}')
    man_ext_stripped = dict(
        man_ext,
        identity=dict(
            man_ext['identity'],
            config={k: v for k, v in ce.items() if k != 'gpmi_s2_extension'},
        ),
    )
    fac.check_compatible(man_base, man_ext_stripped, cfg_base, cfg_ext)
    reg_gpmi = dict(version='gpmi_v1', methods={'gpmi1': 1, 'gpmi4': 4}, headings=32)
    if (cb.get('shape_set') != 'VAL' or ce.get('shape_set') != 'VAL'
            or cb.get('obstacles') != 'none' or ce.get('obstacles') != 'none'
            or ce.get('extension') != reg_gpmi):
        raise ValueError('unexpected base/ext shape_set, obstacles, or gpmi extension')
    b_ls = float(cb['belief']['lengthscale'])
    e_ls = float(ce['belief']['lengthscale'])
    if abs(b_ls - expected_score_ls) > 1e-9 or abs(e_ls - expected_score_ls) > 1e-9:
        raise ValueError(f'lengthscale mismatch: base={b_ls}, ext={e_ls}, expected={expected_score_ls}')
    if expected_mode == 'coupled' and abs(expected_score_ls - rbs.DEFAULT_LENGTHSCALE) > 1e-12:
        expected_sens = dict(version=rbs.EXTENSION_VERSION, start_mode='uniform', lengthscale=expected_score_ls)
        if cb.get('sensitivity_extension') != expected_sens or ce.get('sensitivity_extension') != expected_sens:
            raise ValueError('sensitivity_extension mismatch between S2 base and gpmi_s2 ext')
    if cfg_ext.get('d_max') != 60 or cfg_ext.get('step') != 1 or cfg_ext.get('ak_rule') != 'causal':
        raise ValueError('unexpected analyze_e1 analysis_config')


def parse_duplicates_spec(spec: str) -> dict[str, str]:
    """Parse 'greek_upper_0=A,b=a' into alias -> canonical mapping (matching analyze_e1_stats)."""
    out: dict[str, str] = {}
    for item in (x.strip() for x in spec.split(',') if x.strip()):
        if '=' not in item:
            raise ValueError(f'expected alias=canonical in --duplicates, got {item!r}')
        alias, canon = (p.strip() for p in item.split('=', 1))
        out[alias] = canon
    return out


def _unit_differences(
    values: dict,
    a: str,
    b: str,
    endpoint: str,
    dup: dict[str, str],
) -> tuple[np.ndarray, int, int]:
    """Per-density paired means for (a - b) on VAL RBF using canonical two-step duplicate merge."""
    va = values['rbf', a].get(endpoint, {})
    vb = values['rbf', b].get(endpoint, {})
    la = values['rbf', a]['last_observed']
    lb = values['rbf', b]['last_observed']
    all_keys = sorted(set(la) & set(lb))
    end = WINDOW_END.get(endpoint, 60)
    short = sum(1 for key in all_keys if la[key] < end - 1e-9 or lb[key] < end - 1e-9)
    pairs = [k for k in all_keys if k in va and k in vb and math.isfinite(va[k]) and math.isfinite(vb[k])]
    if not pairs:
        return np.array([], dtype=float), 0, short
    va_f = {k: float(va[k]) for k in pairs}
    vb_f = {k: float(vb[k]) for k in pairs}
    _, u = base.paired_unit_diffs(va_f, vb_f, dup)
    return u, len(pairs), short


def _build_values(missions: list[dict], horizons: list[dict]) -> dict:
    values = fac.endpoint_values(missions, horizons)
    for r in horizons:
        if r['D'] == 60 and math.isfinite(r['hellinger']):
            values[r['kernel'], r['method']].setdefault('H_60', {})[r['shape'], r['seed']] = float(r['hellinger'])
    for r in missions:
        values[r['kernel'], r['method']].setdefault('last_observed', {})[r['shape'], r['seed']] = float(r['last_observed'])
    return values


def _check_panel_rbf(missions: list[dict], methods: tuple[str, ...], n_expected_per_method: int | None = None) -> None:
    """Ensure every required method has complete, duplicate-free RBF missions over identical (shape, seed) keys."""
    ref_keys = None
    for m in methods:
        rows = [r for r in missions if r['kernel'] == 'rbf' and r['method'] == m]
        keys = [(r['shape'], int(r['seed'])) for r in rows]
        if len(keys) != len(set(keys)):
            raise ValueError(f'duplicate RBF missions for {m}')
        if n_expected_per_method is not None and len(keys) != n_expected_per_method:
            raise ValueError(f'expected {n_expected_per_method} RBF missions for {m}, got {len(keys)}')
        ks = set(keys)
        if ref_keys is None:
            ref_keys = ks
        elif ks != ref_keys:
            raise ValueError(f'(shape, seed) mismatch for {m}: diff={len(ks ^ ref_keys)}')


def analyse_levels(
    level_items: list[dict],
    mode: str,
    dup: dict[str, str],
    n_boot: int = 10_000,
    matched_gpmi_values: dict | None = None,
) -> dict:
    """Run paired comparisons across length-scale levels and apply Holm per endpoint family.

    Each entry in `level_items` has keys:
        label (str), score_ls (float), plan_ls (float), missions (list), horizons (list),
        rounds_info (list | None), base_methods (tuple[str, ...]), e_truth (dict | None)
    """
    fam_prefix = 'F-S2-GPMI' if mode == 'coupled' else 'F-S2-GPMI-MIS'
    primary_rows: list[dict] = []
    exploratory_rows: list[dict] = []
    cell_rows: list[dict] = []
    etruth_rows: list[dict] = []
    matched_rows: list[dict] = []

    values_by_level = {}
    for item in level_items:
        values_by_level[item['label']] = _build_values(item['missions'], item['horizons'])

    for e in fac.PRIMARY:
        fam = []
        for item in level_items:
            vals = values_by_level[item['label']]
            for opp in PRIMARY_REF:
                u, n_pairs, short = _unit_differences(vals, 'gpmi1', opp, e, dup)
                ci = stats.cluster_bootstrap_ci(u, n_boot=n_boot)
                p_obs, n_nz = _two_sided_wilcoxon(u)
                p_use = 1.0 if (e in WINDOW_END and short > 0) else p_obs
                fam.append(dict(
                    mode=mode, level=item['label'], score_ls=item['score_ls'], plan_ls=item['plan_ls'],
                    kernel='rbf', effect=f'gpmi1_vs_{opp}', endpoint=e, family=f'{fam_prefix}-{e}',
                    n_units=int(u.size), n_pairs=n_pairs, n_nonzero=n_nz,
                    short_window_missions=short, median_diff=ci['estimate'], ci_lo=ci['lo'], ci_hi=ci['hi'],
                    mean_diff=float(np.mean(u)) if u.size else math.nan,
                    p_two_observed=p_obs, p_two=p_use,
                ))
        h = stats.holm([r['p_two'] for r in fam])
        for r, pa, rj in zip(fam, h['p_adj'], h['reject']):
            r['family_size'] = len(fam)
            r['p_holm'] = float(pa)
            r['reject_holm'] = bool(rj)
        primary_rows.extend(fam)

    for item in level_items:
        vals = values_by_level[item['label']]
        lbl = item['label']
        for opp in item['base_methods']:
            for e in ENDPOINTS:
                u, n_pairs, short = _unit_differences(vals, 'gpmi1', opp, e, dup)
                ci = stats.cluster_bootstrap_ci(u, n_boot=n_boot)
                p_obs, n_nz = _two_sided_wilcoxon(u)
                p_use = 1.0 if (e in WINDOW_END and short > 0) else p_obs
                exploratory_rows.append(dict(
                    mode=mode, level=lbl, score_ls=item['score_ls'], plan_ls=item['plan_ls'],
                    kernel='rbf', effect=f'gpmi1_vs_{opp}', endpoint=e, family='exploratory',
                    n_units=int(u.size), n_pairs=n_pairs, n_nonzero=n_nz,
                    short_window_missions=short, median_diff=ci['estimate'], ci_lo=ci['lo'], ci_hi=ci['hi'],
                    mean_diff=float(np.mean(u)) if u.size else math.nan,
                    p_two_observed=p_obs, p_two=p_use,
                ))

        if item.get('e_truth'):
            et = item['e_truth']
            la = vals['rbf', 'gpmi1']['last_observed']
            for opp in item['base_methods']:
                if ('rbf', 'gpmi1') not in et or ('rbf', opp) not in et:
                    continue
                lb = vals['rbf', opp]['last_observed']
                all_keys = sorted(set(la) & set(lb))
                short = sum(1 for k in all_keys if la[k] < 60.0 - 1e-9 or lb[k] < 60.0 - 1e-9)
                pairs = [k for k in all_keys if k in et['rbf', 'gpmi1'] and k in et['rbf', opp]]
                if pairs:
                    _, u = base.paired_unit_diffs(
                        {k: float(et['rbf', 'gpmi1'][k]) for k in pairs},
                        {k: float(et['rbf', opp][k]) for k in pairs},
                        dup,
                    )
                else:
                    u = np.array([], dtype=float)
                ci = stats.cluster_bootstrap_ci(u, n_boot=n_boot)
                p_obs, n_nz = _two_sided_wilcoxon(u)
                p_use = 1.0 if short > 0 else p_obs
                etruth_rows.append(dict(
                    mode=mode, level=lbl, score_ls=item['score_ls'], plan_ls=item['plan_ls'],
                    kernel='rbf', effect=f'gpmi1_vs_{opp}', endpoint='log_E_truth_60',
                    n_units=int(u.size), n_pairs=len(pairs), n_nonzero=n_nz,
                    short_window_missions=short,
                    ratio_median=math.exp(ci['estimate']) if math.isfinite(ci['estimate']) else math.nan,
                    ratio_lo=math.exp(ci['lo']) if math.isfinite(ci['lo']) else math.nan,
                    ratio_hi=math.exp(ci['hi']) if math.isfinite(ci['hi']) else math.nan,
                    p_two_observed=p_obs, p_two=p_use,
                ))

        if matched_gpmi_values is not None and mode == 'misspec':
            for e in fac.PRIMARY:
                comb = {
                    ('rbf', 'gpmi1_mis'): vals['rbf', 'gpmi1'],
                    ('rbf', 'gpmi1_matched'): matched_gpmi_values['rbf', 'gpmi1'],
                }
                u, n_pairs, short = _unit_differences(comb, 'gpmi1_mis', 'gpmi1_matched', e, dup)
                ci = stats.cluster_bootstrap_ci(u, n_boot=n_boot)
                p_obs, n_nz = _two_sided_wilcoxon(u)
                p_use = 1.0 if (e in WINDOW_END and short > 0) else p_obs
                matched_rows.append(dict(
                    mode=mode, level=lbl, score_ls=item['score_ls'], plan_ls=item['plan_ls'],
                    kernel='rbf', effect='gpmi1_misspec_vs_matched008', endpoint=e,
                    n_units=int(u.size), n_pairs=n_pairs, n_nonzero=n_nz,
                    short_window_missions=short, median_diff=ci['estimate'], ci_lo=ci['lo'], ci_hi=ci['hi'],
                    mean_diff=float(np.mean(u)) if u.size else math.nan,
                    p_two_observed=p_obs, p_two=p_use,
                ))

        plan_times: dict[str, list[float]] = {}
        ig_per_m: dict[str, list[float]] = {}
        if item.get('rounds_info'):
            by_m: dict[tuple[str, str, int], list[dict]] = {}
            for r in item['rounds_info']:
                if r['kernel'] == 'rbf':
                    by_m.setdefault((r['method'], r['shape'], int(r['seed'])), []).append(r)
            for (m, _sh, _sd), rows in by_m.items():
                if not any(str(x.get('contended', 'False')) == 'True' for x in rows):
                    plan_times.setdefault(m, []).extend(float(x['t_plan']) for x in rows)
                tot_len = sum(float(x['realized_len']) for x in rows)
                tot_ig = sum(float(x['info_gain']) for x in rows)
                if tot_len > 0:
                    ig_per_m.setdefault(m, []).append(tot_ig / tot_len)

        for m in ('gpmi1',) + tuple(item['base_methods']):
            ms = [r for r in item['missions'] if r['kernel'] == 'rbf' and r['method'] == m]
            rec_map = {(r['shape'], int(r['seed'])): (1.0 if r['rec90'] else 0.0) for r in ms}
            rec_units, rec_u, _ = base.two_step_unit_means(rec_map, dup) if rec_map else ([], np.array([]), {})
            row = dict(
                mode=mode, level=lbl, score_ls=item['score_ls'], plan_ls=item['plan_ls'],
                kernel='rbf', method=m, n=len(ms), n_units=len(rec_units),
                share_rec90=float(np.mean(rec_u)) if rec_u.size else math.nan,
                mission_share_rec90=float(np.mean([1.0 if r['rec90'] else 0.0 for r in ms])) if ms else math.nan,
                t_plan_med_clean=float(np.median(plan_times[m])) if m in plan_times else math.nan,
                ig_per_m_med=float(np.median(ig_per_m[m])) if m in ig_per_m else math.nan,
            )
            for e in ENDPOINTS:
                obs = {k: float(v) for k, v in vals['rbf', m].get(e, {}).items() if math.isfinite(v)}
                _, u, _ = base.two_step_unit_means(obs, dup) if obs else ([], np.array([]), {})
                row[f'{e}_median'] = float(np.median(u)) if u.size else math.nan
                row[f'{e}_mean'] = float(np.mean(u)) if u.size else math.nan
            cell_rows.append(row)

    summary = dict(
        mode=mode,
        n_primary=len(primary_rows),
        n_reject_holm=sum(1 for r in primary_rows if r['reject_holm']),
        all_primary_favor_gpmi1=all(r['reject_holm'] and r['median_diff'] < 0.0 for r in primary_rows),
    )
    return dict(
        primary=primary_rows,
        exploratory=exploratory_rows,
        cells=cell_rows,
        e_truth=etruth_rows,
        vs_matched=matched_rows,
        summary=summary,
    )


def _resolve_run_dir(run_arg: str, runs_root: pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(run_arg)
    return p if p.is_dir() else runs_root / run_arg


def _load_run_bundle(run_arg: str, runs_root: pathlib.Path):
    rd = _resolve_run_dir(run_arg, runs_root)
    man = json.loads((rd / 'manifest.json').read_text(encoding='utf-8'))
    cfg = json.loads((rd / 'analysis' / 'analysis_config.json').read_text(encoding='utf-8'))
    ms = [r for r in base.read_csv(rd / 'analysis' / 'missions.csv') if r['kernel'] == 'rbf']
    hs = [r for r in base.read_csv(rd / 'analysis' / 'horizons.csv') if r['kernel'] == 'rbf']
    ri_path = rd / 'analysis' / 'rounds_info.csv'
    ri = [r for r in base.read_csv(ri_path) if r['kernel'] == 'rbf'] if ri_path.is_file() else []
    return rd, man, cfg, ms, hs, ri


def _parse_pair(spec: str) -> tuple[float, str, str]:
    parts = spec.split(':')
    if len(parts) != 3:
        raise ValueError(f'expected <lengthscale>:<base_run>:<ext_run>, got {spec!r}')
    return float(parts[0]), parts[1], parts[2]


def _write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_cli(mode: str, argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog=f'analyze_e1_gpmi_s2.py {mode}')
    p.add_argument('--pair', action='append', required=True,
                   help='Repeated <ls>:<base_run>:<ext_run> (for misspec, <ls> is plan_lengthscale).')
    p.add_argument('--out', required=True, help='Output directory for CSVs and summary.json.')
    p.add_argument('--runs_root', default=str(base.RUNS_ROOT),
                   help='Root directory containing run folders (default Kontext/.../runs).')
    p.add_argument('--duplicates', default='greek_upper_0=A',
                   help='Duplicate density spec alias=canonical (default greek_upper_0=A).')
    p.add_argument('--matched_gpmi', default=None,
                   help='Optional matched ls=0.08 gpmi run (e.g. e1_8_gpmi_val) for misspec degradation.')
    p.add_argument('--n_boot', type=int, default=10_000)
    p.add_argument('--skip_e_truth', action='store_true', help='Skip .npz E_truth(60) recomputation.')
    p.add_argument('--allow_incomplete', action='store_true',
                   help='Disable the 75-mission completeness guard (for unit tests/smokes only).')
    a = p.parse_args(argv)

    runs_root = pathlib.Path(a.runs_root)
    dup = parse_duplicates_spec(a.duplicates)
    level_items = []
    coeffs = None
    if not a.skip_e_truth:
        import solver_adapters as sa
        coeffs = {sh: sa.compute_phi_k(g) for sh, g in rbm.load_shape_set('VAL', None, 96)}

    for raw in a.pair:
        ls_val, base_arg, ext_arg = _parse_pair(raw)
        score_ls = ls_val if mode == 'coupled' else rbs.DEFAULT_LENGTHSCALE
        plan_ls = ls_val
        rd_b, man_b, cfg_b, ms_b, hs_b, ri_b = _load_run_bundle(base_arg, runs_root)
        rd_e, man_e, cfg_e, ms_e, hs_e, ri_e = _load_run_bundle(ext_arg, runs_root)
        check_compatible_s2(man_b, man_e, cfg_b, cfg_e, mode, score_ls, plan_ls)

        avail_base = sorted({r['method'] for r in ms_b})
        base_methods = tuple(m for m in S2_BASE_METHODS if m in avail_base)
        for req_m in PRIMARY_REF:
            if req_m not in base_methods:
                raise ValueError(f'base run {base_arg} missing required method {req_m}')
        ms_b_filt = [r for r in ms_b if r['method'] in base_methods]
        hs_b_filt = [r for r in hs_b if r['method'] in base_methods]
        ri_b_filt = [r for r in ri_b if r['method'] in base_methods]
        ms_e_filt = [r for r in ms_e if r['method'] == 'gpmi1']
        hs_e_filt = [r for r in hs_e if r['method'] == 'gpmi1']
        ri_e_filt = [r for r in ri_e if r['method'] == 'gpmi1']

        merged_ms = ms_b_filt + ms_e_filt
        merged_hs = hs_b_filt + hs_e_filt
        merged_ri = ri_b_filt + ri_e_filt
        _check_panel_rbf(merged_ms, ('gpmi1',) + base_methods, None if a.allow_incomplete else 75)

        e_truth = None
        if coeffs is not None:
            e_truth = gconf.mission_e_arclen_60(rd_b, ms_b_filt, coeffs)
            e_truth.update(gconf.mission_e_arclen_60(rd_e, ms_e_filt, coeffs))

        label = f'ls={ls_val:.2f}' if mode == 'coupled' else f'plan={ls_val:.2f}_score=0.08'
        level_items.append(dict(
            label=label, score_ls=score_ls, plan_ls=plan_ls,
            missions=merged_ms, horizons=merged_hs, rounds_info=merged_ri,
            base_methods=base_methods, e_truth=e_truth,
        ))

    matched_vals = None
    if a.matched_gpmi and mode == 'misspec':
        _, man_m, cfg_m, ms_m, hs_m, _ = _load_run_bundle(a.matched_gpmi, runs_root)
        fac.check_compatible(man_b, man_m, cfg_b, cfg_m)      # same protocol, code and H_ref as the scored base run
        if man_m['identity']['config'].get('extension') != man_e['identity']['config']['extension']:
            raise ValueError('--matched_gpmi is not a gpmi_v1 run')
        ms_m = [r for r in ms_m if r['method'] == 'gpmi1']
        hs_m = [r for r in hs_m if r['method'] == 'gpmi1']
        gpmi_mis = [dict(r, method='gpmi1_mis') for r in ms_e_filt]
        _check_panel_rbf(ms_m + gpmi_mis, ('gpmi1', 'gpmi1_mis'), None if a.allow_incomplete else 75)
        matched_vals = _build_values(ms_m, hs_m)

    res = analyse_levels(level_items, mode, dup, n_boot=a.n_boot, matched_gpmi_values=matched_vals)
    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / f's2_gpmi_{mode}_primary.csv', res['primary'])
    _write_csv(out_dir / f's2_gpmi_{mode}_exploratory.csv', res['exploratory'])
    _write_csv(out_dir / f's2_gpmi_{mode}_cells.csv', res['cells'])
    if res['e_truth']:
        _write_csv(out_dir / f's2_gpmi_{mode}_e_truth.csv', res['e_truth'])
    if res['vs_matched']:
        _write_csv(out_dir / f's2_gpmi_{mode}_vs_matched.csv', res['vs_matched'])
    (out_dir / 'summary.json').write_text(json.dumps(res['summary'], indent=2), encoding='utf-8')
    print(json.dumps(res['summary'], indent=2))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('command', choices=['coupled', 'misspec'])
    a = p.parse_args(argv[:1] or ['--help'])
    return run_cli(a.command, argv[1:])


if __name__ == '__main__':
    raise SystemExit(main())
