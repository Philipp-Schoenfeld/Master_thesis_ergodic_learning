"""E1.6-Sun: CONF25 out-of-sample confirmation of the E1.4 Sun FM-Stein breakthrough and S20 budget ablation.

Merges the analyze_e1 outputs of the frozen CONF25 run (`e1_6_conf`: dit630@0, dit630+A25, igreedy, lawn, ...)
with the Sun extension run (`e1_6_sun_conf`: dit630+S60, lin+S60, dit630+S20) produced by the already-reviewed
`run_blind_extensions.py` under identical CONF25 shapes, starts, noise streams, planner seeds and H_ref.

Pre-registered (decisions.md 25.12.2026, before any CONF25 Sun run exists):
  - Primary family F-E16-SUN-RMDT (7 one-sided paired Wilcoxon tests on RMDT90, Holm over 7, n = 25 CONF25 shapes):
      rbf/ak: dit630+S60 < dit630@0, dit630+S60 < lin+S60, dit630+S60 < dit630+A25;
      rbf:    dit630+S60 < igreedy.
  - Co-primary Pareto family F-E16-SUN-ETRUTH (4 one-sided tests on log(E_arclen_truth(60)), Holm over 4):
      rbf/ak: dit630+S60 < dit630@0, dit630+S60 < igreedy.
      Short-window missions (last_observed < 60) follow the conservative incomplete_unit_policy='p1' rule.
  - Secondary budget family F-E16-SUN-S20 (4 one-sided tests on RMDT90, Holm over 4):
      rbf/ak: dit630+S20 < dit630@0, dit630+S20 < dit630+A25.
  - Exploratory secondary contrasts (no Holm): ak dit630+S60 vs igreedy (two-sided), dit630+S20 vs dit630+S60,
    H_mean, RMRT90, clean planning time per round (excluding contended missions), and 4-family stratification.

    python research_2026_12/analyze_e16_sun.py --base e1_6_conf --ext e1_6_sun_conf
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import analyze_e1_factorial as fac  # noqa: E402
from research_2026_12 import analyze_e1_stats as base  # noqa: E402
from research_2026_12 import analyze_e1_truth as truth  # noqa: E402
from research_2026_12 import analyze_families_and_failures as fam  # noqa: E402
from research_2026_12 import stats  # noqa: E402

SUN_METHODS = ('dit630+S60', 'lin+S60', 'dit630+S20')
BASE_METHODS = ('dit630@0', 'dit630+A25', 'igreedy', 'lawn', 'lin+A100')
ALL_COMPARE = ('dit630+S60', 'dit630+S20', 'lin+S60', 'dit630@0', 'dit630+A25', 'igreedy', 'lawn', 'lin+A100')

F_SUN_RMDT = (
    ('rbf', 'dit630+S60', 'dit630@0'),
    ('ak',  'dit630+S60', 'dit630@0'),
    ('rbf', 'dit630+S60', 'lin+S60'),
    ('ak',  'dit630+S60', 'lin+S60'),
    ('rbf', 'dit630+S60', 'dit630+A25'),
    ('ak',  'dit630+S60', 'dit630+A25'),
    ('rbf', 'dit630+S60', 'igreedy'),
)

F_SUN_ETRUTH = (
    ('rbf', 'dit630+S60', 'dit630@0'),
    ('ak',  'dit630+S60', 'dit630@0'),
    ('rbf', 'dit630+S60', 'igreedy'),
    ('ak',  'dit630+S60', 'igreedy'),
)

F_SUN_S20 = (
    ('rbf', 'dit630+S20', 'dit630@0'),
    ('ak',  'dit630+S20', 'dit630@0'),
    ('rbf', 'dit630+S20', 'dit630+A25'),
    ('ak',  'dit630+S20', 'dit630+A25'),
)

SECONDARY_PAIRS = (
    ('ak',  'dit630+S60', 'igreedy'),
    ('rbf', 'dit630+S20', 'dit630+S60'),
    ('ak',  'dit630+S20', 'dit630+S60'),
    ('rbf', 'dit630+S20', 'lin+S60'),
    ('ak',  'dit630+S20', 'lin+S60'),
    ('rbf', 'dit630+S20', 'igreedy'),
    ('ak',  'dit630+S20', 'igreedy'),
    ('rbf', 'dit630+S60', 'lawn'),
    ('ak',  'dit630+S60', 'lawn'),
)

FAMILIES_ORDER = ('glyph', 'gmm', 'analytic_polygon', 'organic')


def check_compatible_conf(man_base: dict, man_ext: dict, cfg_base: dict, cfg_ext: dict) -> None:
    """Verify protocol, checkpoints, code and H_ref match between e1_6_conf and e1_6_sun_conf."""
    fac.check_compatible(man_base, man_ext, cfg_base, cfg_ext)
    if man_base['identity']['config'].get('shape_set') != 'CONF25':
        raise ValueError('base run must have shape_set == CONF25')
    if man_ext['identity']['config'].get('shape_set') != 'CONF25':
        raise ValueError('extension run must have shape_set == CONF25')


def check_sun_missions(missions_ext: list[dict], horizons_ext: list[dict], shapes: list[str]) -> None:
    """Require exactly 25 distinct conf_* shapes x 3 seeds x 2 kernels x 3 Sun methods = 450 missions."""
    if len(set(shapes)) != 25 or not all(str(s).startswith('conf_') for s in shapes):
        raise ValueError(f'expected 25 conf_* shapes, got {len(set(shapes))}')
    fac.validate_panel(missions_ext, horizons_ext, SUN_METHODS, shapes)


def one_sided_wilcoxon_less(u: np.ndarray) -> tuple[float, float, int]:
    """One-sided paired Wilcoxon (H1: median < 0) with 12-decimal rounding as in #109/#112."""
    arr = np.round(np.asarray(u, dtype=float), 12)
    nz = arr[arr != 0.0]
    if nz.size == 0:
        return 1.0, 0.0, 0
    res = wilcoxon(nz, zero_method='wilcox', alternative='less')
    return float(res.pvalue), float(res.statistic), int(nz.size)


def two_sided_wilcoxon(u: np.ndarray) -> tuple[float, float, int]:
    arr = np.round(np.asarray(u, dtype=float), 12)
    nz = arr[arr != 0.0]
    if nz.size == 0:
        return 1.0, 0.0, 0
    res = wilcoxon(nz, zero_method='wilcox', alternative='two-sided')
    return float(res.pvalue), float(res.statistic), int(nz.size)


def load_or_compute_e_truth(
    run_dir: pathlib.Path,
    missions: list[dict],
    use_cache: bool = True,
) -> dict[tuple[str, str, str, int], float]:
    """Return {(kernel, method, shape, seed): Earc_60} from cached e_truth.csv or stored mission npz files."""
    cached = run_dir / 'analysis' / 'stats_truth' / 'e_truth.csv'
    out: dict[tuple[str, str, str, int], float] = {}
    if use_cache and cached.is_file():
        for r in base.read_csv(cached):
            out[(r['kernel'], r['method'], r['shape'], int(r['seed']))] = float(r['Earc_60'])
        if all((m['kernel'], m['method'], m['shape'], int(m['seed'])) in out for m in missions):
            return out
    # Compute directly from mission npz paths (read-only) exactly as in analyze_e1_truth.py
    from research_2026_12 import run_blind_missions as rbm
    import solver_adapters as sa
    cfg = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))['identity']['config']
    needed_shapes = {m['shape'] for m in missions if (m['kernel'], m['method'], m['shape'], int(m['seed'])) not in out}
    coeffs = {
        name: sa.compute_phi_k(grid)
        for name, grid in rbm.load_shape_set(cfg['shape_set'], sorted(needed_shapes), cfg['sensor']['truth_res'])
    }
    for m in missions:
        key = (m['kernel'], m['method'], m['shape'], int(m['seed']))
        if key in out:
            continue
        npz, _ = rbm.mission_paths(run_dir, m['kernel'], m['shape'], int(m['seed']), m['method'])
        if not npz.is_file():
            raise FileNotFoundError(f'missing mission npz for E_truth: {npz}')
        with np.load(npz) as z:
            errs = truth.path_errors(z['path_xy'], coeffs[m['shape']])
        out[key] = float(errs['Earc_60'])
    return out


def compute_plan_times(rounds_rows: list[dict], missions: list[dict]) -> dict[tuple[str, str], dict]:
    """Compute per-round planning times (clean = non-contended missions only) and mission wall times."""
    contended = {(m['kernel'], m['method'], m['shape'], int(m['seed'])): bool(m.get('contended', False))
                 for m in missions}
    by_km_all: dict[tuple[str, str], list[float]] = defaultdict(list)
    by_km_clean: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rounds_rows:
        km = (r['kernel'], r['method'])
        t = float(r['t_plan'])
        if not math.isfinite(t):
            continue
        by_km_all[km].append(t)
        key = (r['kernel'], r['method'], r['shape'], int(r['seed']))
        if not contended.get(key, False):
            by_km_clean[km].append(t)
    out = {}
    for km in set(by_km_all) | set(by_km_clean):
        a = np.asarray(by_km_all[km], dtype=float)
        c = np.asarray(by_km_clean[km], dtype=float)
        out[km] = dict(
            t_plan_med_all=float(np.median(a)) if a.size else math.nan,
            t_plan_med_clean=float(np.median(c)) if c.size else math.nan,
            n_rounds_clean=int(c.size),
            n_rounds_all=int(a.size),
        )
    return out


def paired_contrast(
    values_by_km: dict[tuple[str, str], dict[tuple[str, int], float]],
    kernel: str,
    method_a: str,
    method_b: str,
    endpoint: str,
    shapes: list[str],
    n_boot: int,
    one_sided: bool = True,
    is_log: bool = False,
) -> dict:
    """Paired per-(shape, seed) difference averaged over 3 seeds per independent CONF25 shape."""
    va = values_by_km[kernel, method_a]
    vb = values_by_km[kernel, method_b]
    unit_diffs = []
    missing_units = 0
    valid_pairs = 0
    for sh in sorted(shapes):
        diffs = []
        for s in (0, 1, 2):
            a_val = va.get((sh, s), math.nan)
            b_val = vb.get((sh, s), math.nan)
            if math.isfinite(a_val) and math.isfinite(b_val):
                diffs.append(a_val - b_val)
                valid_pairs += 1
        if len(diffs) == 3:
            unit_diffs.append(float(np.mean(diffs)))
        elif len(diffs) > 0:
            # Partial seeds on this shape: track as incomplete unit for conservative p1 guard
            unit_diffs.append(float(np.mean(diffs)))
            missing_units += 1
        else:
            missing_units += 1
    u = np.asarray(unit_diffs, dtype=float)
    ci = stats.cluster_bootstrap_ci(u, n_boot=n_boot) if u.size else dict(estimate=math.nan, lo=math.nan, hi=math.nan)
    p_obs, stat_obs, n_nz = one_sided_wilcoxon_less(u) if one_sided else two_sided_wilcoxon(u)
    p_two, _, _ = two_sided_wilcoxon(u)
    # Conservative incomplete_unit_policy='p1' if any unit lacks all 3 paired observations
    p_cons = 1.0 if missing_units > 0 else p_obs
    row = dict(
        kernel=kernel,
        method_a=method_a,
        method_b=method_b,
        endpoint=endpoint,
        n_units=int(u.size),
        n_pairs=int(valid_pairs),
        incomplete_units=int(missing_units),
        n_nonzero=int(n_nz),
        median_diff=float(ci['estimate']),
        ci_lo=float(ci['lo']),
        ci_hi=float(ci['hi']),
        mean_diff=float(np.mean(u)) if u.size else math.nan,
        frac_a_lower=float(np.mean(u < 0.0)) if u.size else math.nan,
        frac_a_higher=float(np.mean(u > 0.0)) if u.size else math.nan,
        wilcoxon_stat=float(stat_obs),
        p_observed=float(p_obs),
        p_conservative=float(p_cons),
        p_two_sided=float(p_two),
    )
    if is_log and math.isfinite(row['median_diff']):
        row.update(
            factor=math.exp(row['median_diff']),
            factor_lo=math.exp(row['ci_lo']),
            factor_hi=math.exp(row['ci_hi']),
        )
    else:
        row.update(factor=math.nan, factor_lo=math.nan, factor_hi=math.nan)
    return row


def apply_holm(rows: list[dict], family_name: str) -> list[dict]:
    h = stats.holm([r['p_conservative'] for r in rows])
    for r, p_adj, rej in zip(rows, h['p_adj'], h['reject']):
        r.update(family=family_name, family_size=len(rows), p_holm=float(p_adj), reject_holm=bool(rej))
    return rows


def evaluate_acceptance(
    f_rmdt: list[dict],
    f_etruth: list[dict],
    f_s20: list[dict],
    summary_by_km: dict[tuple[str, str], dict],
) -> dict:
    """Deterministic evaluation of the pre-registered E1.6-Sun acceptance criteria."""
    rm = {(r['kernel'], r['method_a'], r['method_b']): r for r in f_rmdt}
    et = {(r['kernel'], r['method_a'], r['method_b']): r for r in f_etruth}
    s2 = {(r['kernel'], r['method_a'], r['method_b']): r for r in f_s20}

    s60_beats_raw = (
        (rm['rbf', 'dit630+S60', 'dit630@0']['reject_holm'] or rm['ak', 'dit630+S60', 'dit630@0']['reject_holm'])
        and rm['rbf', 'dit630+S60', 'dit630@0']['median_diff'] < 0
        and rm['ak', 'dit630+S60', 'dit630@0']['median_diff'] < 0
    )
    s60_beats_lin = (
        (rm['rbf', 'dit630+S60', 'lin+S60']['reject_holm'] or rm['ak', 'dit630+S60', 'lin+S60']['reject_holm'])
        and rm['rbf', 'dit630+S60', 'lin+S60']['median_diff'] < 0
        and rm['ak', 'dit630+S60', 'lin+S60']['median_diff'] < 0
    )
    s60_beats_a25 = (
        rm['rbf', 'dit630+S60', 'dit630+A25']['reject_holm']
        and rm['ak', 'dit630+S60', 'dit630+A25']['reject_holm']
    )
    etruth_all = all(r['reject_holm'] for r in et.values())
    s60_beats_igreedy_rbf = bool(rm['rbf', 'dit630+S60', 'igreedy']['reject_holm'])

    s20_beats_a25 = (
        s2['rbf', 'dit630+S20', 'dit630+A25']['reject_holm']
        and s2['ak', 'dit630+S20', 'dit630+A25']['reject_holm']
    )
    s20_not_worse_raw = (
        s2['rbf', 'dit630+S20', 'dit630@0']['median_diff'] <= 0.0
        and s2['ak', 'dit630+S20', 'dit630@0']['median_diff'] <= 0.0
    )
    speedups = {}
    for k in ('rbf', 'ak'):
        t60 = summary_by_km[k, 'dit630+S60']['t_plan_med_clean']
        t20 = summary_by_km[k, 'dit630+S20']['t_plan_med_clean']
        speedups[k] = (1.0 - t20 / t60) if (math.isfinite(t60) and t60 > 0 and math.isfinite(t20)) else math.nan
    s20_fast_enough = all(math.isfinite(v) and v >= 0.40 for v in speedups.values())

    return dict(
        confirm_sun_breakthrough=bool(s60_beats_raw and s60_beats_lin and s60_beats_a25 and etruth_all),
        s60_beats_raw=bool(s60_beats_raw),
        s60_beats_lin=bool(s60_beats_lin),
        s60_beats_a25=bool(s60_beats_a25),
        s60_beats_igreedy_rbf=bool(s60_beats_igreedy_rbf),
        etruth_4of4_confirmed=bool(etruth_all),
        confirm_s20_fast_preset=bool(s20_beats_a25 and s20_not_worse_raw and s20_fast_enough),
        s20_beats_a25=bool(s20_beats_a25),
        s20_not_worse_raw=bool(s20_not_worse_raw),
        s20_time_reduction_frac=speedups,
        s20_fast_enough_ge40pct=bool(s20_fast_enough),
    )


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = list(rows[0].keys())
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def make_figure(out_png: pathlib.Path, summary_rows: list[dict]) -> None:
    """2x2 summary figure in CLAUDE.md aesthetic (white bg, light grey grid, #1A1A2E text)."""
    by_km = {(r['kernel'], r['method']): r for r in summary_rows}
    methods = [m for m in ALL_COMPARE if ('rbf', m) in by_km]
    colors = {
        'dit630+S60': '#00C853',
        'dit630+S20': '#2E7D32',
        'lin+S60': '#66BB6A',
        'dit630@0': '#1565C0',
        'dit630+A25': '#7B1FA2',
        'igreedy': '#EF6C00',
        'lawn': '#757575',
        'lin+A100': '#546E7A',
    }
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8), facecolor='white')
    for ax in axes.flat:
        ax.set_facecolor('white')
        ax.grid(True, alpha=0.2, color='#999999')
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        for sp in ('left', 'bottom'):
            ax.spines[sp].set_color('#cccccc')
        ax.tick_params(colors='#555555', labelsize=9)

    # Panel (a) RBF RMDT90, Panel (b) AK RMDT90
    for idx, (k, title) in enumerate([('rbf', '(a) CONF25 RBF: RMDT90 (lower is better)'),
                                      ('ak', '(b) CONF25 AK: RMDT90 (lower is better)')]):
        ax = axes[0, idx]
        y = np.arange(len(methods))
        meds = [by_km[k, m]['rmdt90_med'] for m in methods]
        lo = [max(0.0, by_km[k, m]['rmdt90_med'] - by_km[k, m]['rmdt90_lo']) for m in methods]
        hi = [max(0.0, by_km[k, m]['rmdt90_hi'] - by_km[k, m]['rmdt90_med']) for m in methods]
        cols = [colors.get(m, '#333333') for m in methods]
        ax.barh(y, meds, color=cols, alpha=0.85, height=0.62)
        ax.errorbar(meds, y, xerr=[lo, hi], fmt='none', ecolor='#1A1A2E', elinewidth=1.2, capsize=3)
        ax.set_yticks(y)
        ax.set_yticklabels(methods, color='#1A1A2E', fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 65)
        ax.set_xlabel('RMDT90 (cumulative distance m)', color='#1A1A2E', fontsize=9.5)
        ax.set_title(title, color='#1A1A2E', fontsize=10.5, fontweight='bold')

    # Panel (c) Pareto: RMDT90 vs E_truth(60)
    ax = axes[1, 0]
    for k, marker in [('rbf', 'o'), ('ak', 's')]:
        for m in methods:
            r = by_km[k, m]
            if math.isfinite(r['rmdt90_med']) and math.isfinite(r['earc60_med']):
                ax.scatter(r['rmdt90_med'], r['earc60_med'], s=68, marker=marker,
                           color=colors.get(m, '#333333'), edgecolor='#1A1A2E', linewidth=0.6,
                           label=f'{m} ({k.upper()})' if k == 'ak' else None)
                if k == 'ak' and m in ('dit630+S60', 'dit630+S20', 'dit630@0', 'igreedy', 'dit630+A25'):
                    ax.annotate(m, (r['rmdt90_med'], r['earc60_med']),
                                xytext=(4, 3), textcoords='offset points', fontsize=8, color='#1A1A2E')
    ax.set_xlabel('RMDT90 (m, lower is better)', color='#1A1A2E', fontsize=9.5)
    ax.set_ylabel('Median E_arclen_truth(60) (lower is better)', color='#1A1A2E', fontsize=9.5)
    ax.set_title('(c) Pareto Front: Recovery vs Truth Ergodicity (circle=RBF, square=AK)',
                 color='#1A1A2E', fontsize=10.0, fontweight='bold')

    # Panel (d) Planning time per round vs RMDT90 (AK)
    ax = axes[1, 1]
    for m in methods:
        r = by_km['ak', m]
        if math.isfinite(r['t_plan_med_clean']) and math.isfinite(r['rmdt90_med']):
            ax.scatter(r['t_plan_med_clean'], r['rmdt90_med'], s=78,
                       color=colors.get(m, '#333333'), edgecolor='#1A1A2E', linewidth=0.7)
            ax.annotate(m, (r['t_plan_med_clean'], r['rmdt90_med']),
                        xytext=(5, 3), textcoords='offset points', fontsize=8.5, color='#1A1A2E')
    ax.set_xlabel('Clean median planning time per round (s, AK)', color='#1A1A2E', fontsize=9.5)
    ax.set_ylabel('AK RMDT90 (m, lower is better)', color='#1A1A2E', fontsize=9.5)
    ax.set_title('(d) Compute-Recovery Trade-off on CONF25 (AK)', color='#1A1A2E', fontsize=10.5, fontweight='bold')

    fig.suptitle('E1.6-Sun: CONF25 Out-of-Sample Confirmation of Sun FM-Stein',
                 color='#1A1A2E', fontsize=12.5, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor='white')
    plt.close(fig)


def analyse(base_dir: pathlib.Path, ext_dir: pathlib.Path, out_dir: pathlib.Path, n_boot: int = 10_000) -> dict:
    """Run the full pre-registered E1.6-Sun confirmation analysis and write CSVs, JSON and figure."""
    man_b = json.loads((base_dir / 'manifest.json').read_text(encoding='utf-8'))
    man_e = json.loads((ext_dir / 'manifest.json').read_text(encoding='utf-8'))
    cfg_b = json.loads((base_dir / 'analysis' / 'analysis_config.json').read_text(encoding='utf-8'))
    cfg_e = json.loads((ext_dir / 'analysis' / 'analysis_config.json').read_text(encoding='utf-8'))
    check_compatible_conf(man_b, man_e, cfg_b, cfg_e)

    m_b = base.read_csv(base_dir / 'analysis' / 'missions.csv')
    h_b = base.read_csv(base_dir / 'analysis' / 'horizons.csv')
    r_b = base.read_csv(base_dir / 'analysis' / 'rounds_info.csv')
    m_e = base.read_csv(ext_dir / 'analysis' / 'missions.csv')
    h_e = base.read_csv(ext_dir / 'analysis' / 'horizons.csv')
    r_e = base.read_csv(ext_dir / 'analysis' / 'rounds_info.csv')

    shapes = sorted({m['shape'] for m in m_e})
    check_sun_missions(m_e, h_e, shapes)
    if sorted({m['shape'] for m in m_b}) != shapes:
        raise ValueError('base and extension runs do not share the exact 25 CONF25 shapes')

    missions = [m for m in m_b if m['method'] in BASE_METHODS] + m_e
    horizons = [h for h in h_b if h['method'] in BASE_METHODS] + h_e
    rounds = [r for r in r_b if r['method'] in BASE_METHODS] + r_e

    ep = fac.endpoint_values(missions, horizons, d_max=60.0)
    et_b = load_or_compute_e_truth(base_dir, [m for m in m_b if m['method'] in BASE_METHODS])
    et_e = load_or_compute_e_truth(ext_dir, m_e)
    et_all = {**et_b, **et_e}

    # Build lookup dictionaries per endpoint
    vals_rmdt = {km: ep[km]['RMDT90'] for km in ep}
    vals_hmean = {km: ep[km]['H_mean'] for km in ep}
    vals_log_et: dict[tuple[str, str], dict[tuple[str, int], float]] = defaultdict(dict)
    vals_et: dict[tuple[str, str], dict[tuple[str, int], float]] = defaultdict(dict)
    vals_rmrt: dict[tuple[str, str], dict[tuple[str, int], float]] = defaultdict(dict)
    for m in missions:
        km = (m['kernel'], m['method'])
        k4 = (m['kernel'], m['method'], m['shape'], int(m['seed']))
        ev = et_all.get(k4, math.nan)
        vals_et[km][(m['shape'], int(m['seed']))] = ev
        vals_log_et[km][(m['shape'], int(m['seed']))] = math.log(ev) if (math.isfinite(ev) and ev > 0) else math.nan
        vals_rmrt[km][(m['shape'], int(m['seed']))] = float(m['n_rounds'])

    # Pre-registered families
    f_rmdt = apply_holm([
        paired_contrast(vals_rmdt, k, a, b, 'RMDT90', shapes, n_boot, one_sided=True)
        for k, a, b in F_SUN_RMDT
    ], 'F-E16-SUN-RMDT')

    f_etruth = apply_holm([
        paired_contrast(vals_log_et, k, a, b, 'log_Earc_60', shapes, n_boot, one_sided=True, is_log=True)
        for k, a, b in F_SUN_ETRUTH
    ], 'F-E16-SUN-ETRUTH')

    f_s20 = apply_holm([
        paired_contrast(vals_rmdt, k, a, b, 'RMDT90', shapes, n_boot, one_sided=True)
        for k, a, b in F_SUN_S20
    ], 'F-E16-SUN-S20')

    # Exploratory secondary contrasts (two-sided, no Holm)
    sec_rows = []
    for k, a, b in SECONDARY_PAIRS:
        for ep_name, vmap, is_log in [
            ('RMDT90', vals_rmdt, False),
            ('H_mean', vals_hmean, False),
            ('log_Earc_60', vals_log_et, True),
        ]:
            row = paired_contrast(vmap, k, a, b, ep_name, shapes, n_boot, one_sided=False, is_log=is_log)
            row.update(family='exploratory_secondary', family_size=0, p_holm=math.nan, reject_holm=False)
            sec_rows.append(row)

    # Per-method summary across all compared methods
    ptimes = compute_plan_times(rounds, missions)
    summary_rows = []
    summary_by_km = {}
    for k in base.KERNELS:
        for meth in ALL_COMPARE:
            if (k, meth) not in vals_rmdt:
                continue
            rm_units = np.array([np.mean([vals_rmdt[k, meth][s, i] for i in range(3)]) for s in shapes])
            hm_units = np.array([np.mean([vals_hmean[k, meth][s, i] for i in range(3)]) for s in shapes])
            et_units = np.array([np.nanmean([vals_et[k, meth][s, i] for i in range(3)]) for s in shapes])
            et_fin = et_units[np.isfinite(et_units)]
            rm_ci = stats.cluster_bootstrap_ci(rm_units, n_boot=n_boot)
            hm_ci = stats.cluster_bootstrap_ci(hm_units, n_boot=n_boot)
            et_ci = stats.cluster_bootstrap_ci(et_fin, n_boot=n_boot) if et_fin.size else dict(estimate=math.nan, lo=math.nan, hi=math.nan)
            m_sub = [m for m in missions if m['kernel'] == k and m['method'] == meth]
            pt = ptimes.get((k, meth), dict(t_plan_med_all=math.nan, t_plan_med_clean=math.nan, n_rounds_clean=0, n_rounds_all=0))
            row = dict(
                kernel=k,
                method=meth,
                n_missions=len(m_sub),
                rec90_rate=float(np.mean([bool(m['rec90']) for m in m_sub])),
                rec95_rate=float(np.mean([bool(m['rec95']) for m in m_sub])),
                short_window_n=int(sum(int(m['last_observed']) < 60 for m in m_sub)),
                rmdt90_med=float(rm_ci['estimate']),
                rmdt90_lo=float(rm_ci['lo']),
                rmdt90_hi=float(rm_ci['hi']),
                h_mean_med=float(hm_ci['estimate']),
                h_mean_lo=float(hm_ci['lo']),
                h_mean_hi=float(hm_ci['hi']),
                earc60_med=float(et_ci['estimate']),
                earc60_lo=float(et_ci['lo']),
                earc60_hi=float(et_ci['hi']),
                n_rounds_med=float(np.median([float(m['n_rounds']) for m in m_sub])),
                final_dist_med=float(np.median([float(m['final_cum_dist']) for m in m_sub])),
                **pt,
            )
            summary_rows.append(row)
            summary_by_km[k, meth] = row

    # 4-family stratification across the 25 CONF25 shapes
    fam_rows = []
    by_fam: dict[str, list[str]] = defaultdict(list)
    for s in shapes:
        by_fam[fam.shape_family(s)].append(s)
    for k in base.KERNELS:
        for f_name in FAMILIES_ORDER:
            f_shapes = sorted(by_fam.get(f_name, []))
            if not f_shapes:
                continue
            for a, b in [('dit630+S60', 'dit630@0'), ('dit630+S60', 'lin+S60'),
                         ('dit630+S60', 'igreedy'), ('dit630+S20', 'dit630+S60')]:
                u = np.array([np.mean([vals_rmdt[k, a][s, i] - vals_rmdt[k, b][s, i] for i in range(3)]) for s in f_shapes])
                ci = stats.cluster_bootstrap_ci(u, n_boot=min(n_boot, 4000))
                fam_rows.append(dict(
                    kernel=k, family=f_name, n_shapes=len(f_shapes),
                    method_a=a, method_b=b, endpoint='RMDT90',
                    median_diff=float(ci['estimate']), ci_lo=float(ci['lo']), ci_hi=float(ci['hi']),
                    frac_a_lower=float(np.mean(u < 0.0)),
                ))

    verdict = evaluate_acceptance(f_rmdt, f_etruth, f_s20, summary_by_km)
    diag = dict(
        base_run=str(base_dir.name),
        ext_run=str(ext_dir.name),
        n_shapes=len(shapes),
        family_counts={k: len(v) for k, v in sorted(by_fam.items())},
        verdict=verdict,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / 'f_sun_rmdt.csv', f_rmdt)
    write_csv(out_dir / 'f_sun_etruth.csv', f_etruth)
    write_csv(out_dir / 'f_sun_s20.csv', f_s20)
    write_csv(out_dir / 'secondary_contrasts.csv', sec_rows)
    write_csv(out_dir / 'method_summary.csv', summary_rows)
    write_csv(out_dir / 'by_family.csv', fam_rows)
    (out_dir / 'e16_sun_diagnostics.json').write_text(json.dumps(diag, indent=2), encoding='utf-8')
    make_figure(out_dir / 'fig_e1_6_sun_conf.png', summary_rows)
    return diag


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--base', default='e1_6_conf')
    p.add_argument('--ext', default='e1_6_sun_conf')
    p.add_argument('--out', default=None)
    p.add_argument('--n_boot', type=int, default=10_000)
    a = p.parse_args(argv)
    runs = pathlib.Path(base.RUNS_ROOT)
    out = pathlib.Path(a.out) if a.out else runs.parent / 'e1_6_sun_conf'
    diag = analyse(runs / a.base, runs / a.ext, out, n_boot=a.n_boot)
    print(json.dumps(diag, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
