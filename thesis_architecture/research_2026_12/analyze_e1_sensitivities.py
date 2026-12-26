"""Analysis and plotting for E1.7 (126-shape stress OOD) and S1-S4, S6-S8 RQ1 sensitivities.

Reuses `stats`, `recovery`, and `run_blind_sensitivities.stress_family_map` on top of the
`analysis/missions.csv` tables produced by `analyze_e1.py`. Read-only on run directories.

Subcommands:
    e17   Analyze E1.7 (126 stress shapes across 7 families x 18 shapes, seed 0, RBF & AK).
          Reports overall summary, 7-family breakdown, paired contrasts (F1_ood, F1_raw_ood,
          E1e_ood) with shape-level Wilcoxon + Holm AND 7-family cluster bootstrap CIs + exact
          7-family sign-flip p-values, OOD failure cases, and a summary figure.
    sens  Analyze one-factor RQ1 sensitivities (S1-S4, S6-S8) paired against the E1.1 VAL
          baseline (`A/greek_upper_0` merged to 24 independent densities): within-method shifts
          (RMDT90 and raw H(60)) and stability of the 4 headline RQ1 contrasts across levels.

Run from the repository root:
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_e1_sensitivities.py e17 --run e1_7_stress --out ...
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_e1_sensitivities.py sens --base e1_1_main_val --spec S2:ls=0.04:e1_s2_ls004_val --out ...
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import itertools
import json
import math
import pathlib
import statistics as st
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import recovery, stats  # noqa: E402
from research_2026_12 import run_blind_missions as rbm  # noqa: E402
from research_2026_12 import run_blind_sensitivities as rbs  # noqa: E402

STRESS_FAMILIES = ('islands', 'far', 'imbalance', 'thin', 'strokes', 'rings', 'multiscale')

# Registered OOD contrast families matching E1.6 (8 methods: M1c + dit630@0, old500@0).
F1_OOD = [
    ('rbf', 'dit630+A25', 'lin+A100'),
    ('rbf', 'old500+A25', 'lin+A100'),
    ('rbf', 'lin+A100', 'lawn'),
    ('rbf', 'dit630+A25', 'lawn'),
    ('rbf', 'dit630+A25', 'igreedy'),
    ('ak', 'dit630+A25', 'lin+A100'),
    ('ak', 'old500+A25', 'lin+A100'),
    ('ak', 'lin+A100', 'lawn'),
    ('ak', 'dit630+A25', 'lawn'),
    ('ak', 'dit630+A25', 'igreedy'),
]
F1_RAW_OOD = [
    ('rbf', 'dit630@0', 'dit630+A25'),
    ('rbf', 'old500@0', 'old500+A25'),
    ('ak', 'dit630@0', 'dit630+A25'),
    ('ak', 'old500@0', 'old500+A25'),
]
E1E_OOD = [
    (k, net, base)
    for k in ('rbf', 'ak')
    for net in ('dit630@0', 'old500@0')
    for base in ('lin+A100', 'lawn', 'igreedy')
]
HEADLINE_CONTRASTS = (
    ('dit630+A25', 'igreedy'),
    ('dit630@0', 'dit630+A25'),
    ('dit630@0', 'lawn'),
    ('dit630@0', 'lin+A100'),
)
# Methods whose trajectories are invariant to pool size (S3), ODE steps (S4), or UCB kappa (S8).
INVARIANT_ARMS = {
    'S3': frozenset({'lawn', 'igreedy'}),
    'S4': frozenset({'lin+A100', 'lawn', 'igreedy'}),
    'S8': frozenset({'lawn', 'igreedy'}),
}

PLOT_COLORS = {
    'igreedy': '#1565C0',
    'dit630@0': '#00C853',
    'old500@0': '#2E7D32',
    'dit630+A25': '#EF6C00',
    'old500+A25': '#AD1457',
    'unet630+A25': '#6A1B9A',
    'lin+A100': '#546E7A',
    'lawn': '#37474F',
}


def resolve_run_dir(run_arg: str, out_root: pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(run_arg)
    return p if p.is_dir() else out_root / run_arg


def parse_duplicates(spec: str) -> dict[str, str]:
    """'A=greek_upper_0,B=C' -> map alias to canonical density unit label."""
    out: dict[str, str] = {}
    for item in (x.strip() for x in spec.split(',') if x.strip()):
        parts = [p.strip() for p in item.split('=') if p.strip()]
        if len(parts) < 2:
            raise ValueError(f'invalid duplicate spec item {item!r}')
        canon = '+'.join(sorted(parts))
        for p in parts:
            out[p] = canon
    return out


def load_missions_csv(run_dir: pathlib.Path) -> list[dict]:
    path = run_dir / 'analysis' / 'missions.csv'
    if not path.is_file():
        raise FileNotFoundError(f'missing {path}; run analyze_e1 first')
    rows = []
    with path.open('r', encoding='utf-8', newline='') as fh:
        for r in csv.DictReader(fh):
            rows.append(dict(
                kernel=r['kernel'],
                shape=r['shape'],
                seed=int(r['seed']),
                method=r['method'],
                rec75=r['rec75'] == 'True',
                time75=float(r['time75']),
                rec90=r['rec90'] == 'True',
                time90=float(r['time90']),
                rec95=r['rec95'] == 'True',
                time95=float(r['time95']),
                H_60=float(r['H_60']) if r.get('H_60', '') != '' else float('nan'),
                H_30=float(r['H_30']) if r.get('H_30', '') != '' else float('nan'),
                r_dmax=float(r['r_dmax']) if r.get('r_dmax', '') != '' else float('nan'),
                n_rounds=int(float(r['n_rounds'])),
                final_cum_dist=float(r['final_cum_dist']),
                n_obs=int(float(r['n_obs'])),
                admin_censored=r['admin_censored'] == 'True',
                wall_s=float(r['wall_s']),
            ))
    return rows


def load_manifest_config(run_dir: pathlib.Path) -> dict:
    p = run_dir / 'manifest.json'
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding='utf-8')).get('identity', {}).get('config', {})


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _check_grid(rows, group, shapes):
    """Require the registered factorial panel even if both arms lose identical rows."""
    methods = (set(rbm.M1C) | {'dit630@0', 'old500@0'}) - INVARIANT_ARMS.get(group, set())
    kernels = ('rbf',) if group == 'S2' else ('rbf', 'ak')
    expected = set(itertools.product(kernels, methods, shapes, range(1 if group == 'E17' else 3)))
    keys = [(r['kernel'], r['method'], r['shape'], r['seed']) for r in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(f'Incomplete or duplicate {group} panel, expected {len(expected)} missions')


def _check_factor(base, cfg, group):
    """Keep the other experimental factors fixed when reusing the E1.1 baseline."""
    expected = copy.deepcopy(base)
    if group == 'S1':
        length = cfg['seg_budget']
        limits = {3.0: (20, 34), 4.0: (15, 25), 6.1: (10, 18)}
        if length not in limits:
            raise ValueError('Unregistered S1 budget')
        expected['seg_budget'] = length
        expected['nominal_rounds'], expected['max_rounds'] = limits[length]
    elif group == 'S2':
        expected['belief']['lengthscale'] = cfg['belief']['lengthscale']
    elif group in ('S3', 'S4'):
        parameter = 'n_init' if group == 'S3' else 'cfm_steps'
        expected['planner'][parameter] = cfg['planner'][parameter]
    elif group == 'S7':
        expected['sensor']['noise_std'] = cfg['sensor']['noise_std']
    elif group == 'S8':
        expected.update(kappa0=1.0, kappa1=1.0)
    if group in ('S2', 'S6'):
        expected['sensitivity_extension'] = dict(
            version=rbs.EXTENSION_VERSION, start_mode='truth' if group == 'S6' else 'uniform',
            lengthscale=expected['belief']['lengthscale'])
    if cfg != expected:
        raise ValueError(f'Additional protocol change in {group}')


def _check_replay(folder, group, level, d_max):
    man = json.loads((folder / 'manifest.json').read_bytes())
    cfg = man['identity']['config']
    replay = json.loads((folder / 'analysis/analysis_config.json').read_bytes())
    if (replay['fingerprint'] != man['fingerprint'] or replay['ak_rule'] != 'causal'
            or replay['step'] != 1 or replay['d_max'] != d_max or d_max != 60
            or replay['lengthscale'] != cfg['belief']['lengthscale']
            or replay['gp_noise'] != cfg['belief']['gp_noise']):
        raise ValueError(f'Stale or incompatible replay for {folder}')
    href = pathlib.Path(replay['href'])
    if hashlib.sha256(href.read_bytes()).hexdigest()[:16] != replay['href_sha']:
        raise ValueError(f'Changed reference for {folder}')
    ref = load_manifest_config(href.parent)
    if (ref['shape_set'] != cfg['shape_set'] or ref['lengthscale'] != replay['lengthscale']
            or ref.get('truth_sha256') != cfg.get('truth_sha256')):
        raise ValueError(f'Incompatible reference for {folder}')
    if group == 'E17':
        if cfg['shape_set'] != 'stress' or len(cfg.get('truth_sha256', {})) != 126:
            raise ValueError('Missing stress fingerprints')
        return
    expected = {
        'S1': f"L={cfg['seg_budget']}", 'S2': f"ls={cfg['belief']['lengthscale']}",
        'S3': f"N={cfg['planner']['n_init']}", 'S4': f"steps={cfg['planner']['cfm_steps']}",
        'S6': f"start={cfg.get('sensitivity_extension', {}).get('start_mode', 'uniform')}",
        'S7': f"noise={cfg['sensor']['noise_std']}", 'S8': f"kappa={cfg['kappa0']}",
    }
    if group == 'S7' and level == 'noise=0.10':
        level = 'noise=0.1'
    if group not in expected or expected[group] != level or (group == 'S8' and cfg['kappa1'] != 1):
        raise ValueError(f'Wrong sensitivity label for {folder}')


def _metric_value(row: dict, metric: str, d_max: float) -> float:
    if metric == 'rmdt90':
        return float(row['time90']) if row['rec90'] else float(d_max)
    if metric == 'rmdt75':
        return float(row['time75']) if row['rec75'] else float(d_max)
    if metric == 'H_60':
        return float(row['H_60'])
    raise ValueError(f'unknown metric {metric!r}')


def _paired_unit_diffs(
    rows_a: list[dict],
    rows_b: list[dict],
    metric: str,
    d_max: float,
    dup_map: dict[str, str],
) -> tuple[list[str], np.ndarray, int]:
    """Pair by exact (shape, seed), average within shape, then merge duplicate densities equally."""
    a_map = {(r['shape'], r['seed']): _metric_value(r, metric, d_max) for r in rows_a}
    b_map = {(r['shape'], r['seed']): _metric_value(r, metric, d_max) for r in rows_b}
    if len(a_map) != len(rows_a) or len(b_map) != len(rows_b):
        raise ValueError('Duplicate (shape, seed) keys')
    if set(a_map) != set(b_map):
        diff = sorted(set(a_map) ^ set(b_map))[:5]
        raise ValueError(f'unpaired (shape, seed) keys: {diff}')
    by_shape: dict[str, list[float]] = defaultdict(list)
    n_dropped_nan = 0
    for key in sorted(a_map):
        va, vb = a_map[key], b_map[key]
        if not (math.isfinite(va) and math.isfinite(vb)):
            n_dropped_nan += 1
            continue
        by_shape[key[0]].append(va - vb)
    # First aggregate over seeds per original shape name, then merge duplicate density names equally.
    by_unit: dict[str, list[float]] = defaultdict(list)
    for sh in sorted(by_shape):
        unit = dup_map.get(sh, sh)
        by_unit[unit].append(float(np.mean(by_shape[sh])))
    units = sorted(by_unit)
    vals = np.array([float(np.mean(by_unit[u])) for u in units], dtype=np.float64)
    return units, vals, n_dropped_nan


def _summarize_group(ms: list[dict], d_max: float) -> dict:
    ev90 = np.array([m['rec90'] for m in ms], dtype=bool)
    tt90 = np.array([m['time90'] for m in ms], dtype=float)
    ev75 = np.array([m['rec75'] for m in ms], dtype=bool)
    tt75 = np.array([m['time75'] for m in ms], dtype=float)
    lo90, hi90 = stats.wilson_ci(int(ev90.sum()), int(ev90.size))
    h60 = [m['H_60'] for m in ms if math.isfinite(m['H_60'])]
    rdm = [m['r_dmax'] for m in ms if math.isfinite(m['r_dmax'])]
    len_per_r = [m['final_cum_dist'] / max(1, m['n_rounds']) for m in ms]
    return dict(
        n_missions=len(ms),
        n_shapes=len({m['shape'] for m in ms}),
        p_rec90=float(ev90.mean()) if ev90.size else float('nan'),
        p_rec90_lo=lo90,
        p_rec90_hi=hi90,
        rmdt90=recovery.rmdt_conservative(tt90, ev90, d_max),
        rmdt75=recovery.rmdt_conservative(tt75, ev75, d_max),
        median_H_60=st.median(h60) if h60 else float('nan'),
        n_H_60_finite=len(h60),
        median_r_dmax=st.median(rdm) if rdm else float('nan'),
        median_rounds=st.median(m['n_rounds'] for m in ms),
        median_len_per_round=st.median(len_per_r),
        median_n_obs=st.median(m['n_obs'] for m in ms),
        n_admin_censored=sum(1 for m in ms if m['admin_censored']),
    )


def _style_axis(ax) -> None:
    ax.set_facecolor('white')
    ax.grid(True, color='#cccccc', alpha=0.35, linewidth=0.7)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color('#cccccc')
    ax.tick_params(colors='#444444', labelsize=8.5)


# ---------------------------------------------------------------------------------------------
# E1.7 Stress OOD analysis
# ---------------------------------------------------------------------------------------------

def analyze_e17(
    run_dir: pathlib.Path,
    out_dir: pathlib.Path,
    d_max: float = 60.0,
    n_boot: int = 10_000,
    allow_partial: bool = False,
    family_map: dict[str, str] | None = None,
) -> dict:
    rows = load_missions_csv(run_dir)
    if not rows:
        raise ValueError(f'no rows in {run_dir}/analysis/missions.csv')
    fmap = family_map if family_map is not None else rbs.stress_family_map()
    unknown = sorted({r['shape'] for r in rows if r['shape'] not in fmap})
    if unknown:
        raise KeyError(f'shapes missing from stress family map: {unknown[:5]}')
    for r in rows:
        r['family'] = fmap[r['shape']]

    kernels = sorted({r['kernel'] for r in rows})
    methods = sorted({r['method'] for r in rows})
    shapes = sorted({r['shape'] for r in rows})
    if not allow_partial and len(shapes) != 126:
        raise ValueError(f'E1.7 expects 126 stress shapes, found {len(shapes)} (pass --allow_partial for smoke)')
    if not allow_partial:
        _check_grid(rows, 'E17', fmap)
        _check_replay(run_dir, 'E17', '', d_max)

    # 1. Overall summary per (kernel, method)
    summary_rows = []
    by_km = defaultdict(list)
    for r in rows:
        by_km[(r['kernel'], r['method'])].append(r)
    for k in kernels:
        for m in methods:
            ms = by_km.get((k, m), [])
            if ms:
                summary_rows.append(dict(kernel=k, method=m, **_summarize_group(ms, d_max)))

    # 2. Per-family breakdown (7 stress families)
    fam_rows = []
    by_kfm = defaultdict(list)
    for r in rows:
        by_kfm[(r['kernel'], r['family'], r['method'])].append(r)
    fams_present = [f for f in STRESS_FAMILIES if any(r['family'] == f for r in rows)]
    for k in kernels:
        for fam in fams_present:
            for m in methods:
                ms = by_kfm.get((k, fam, m), [])
                if ms:
                    fam_rows.append(dict(kernel=k, family=fam, method=m, **_summarize_group(ms, d_max)))

    # 3. Paired contrasts across stress shapes with both shape-level and 7-family cluster inference
    contrast_specs = (
        [('F1_ood', c) for c in F1_OOD]
        + [('F1_raw_ood', c) for c in F1_RAW_OOD]
        + [('E1e_ood', c) for c in E1E_OOD]
    )
    contrast_rows = []
    for metric in ('rmdt90', 'H_60'):
        by_fam_family: dict[str, list[dict]] = defaultdict(list)
        for fam_name, (k, ma, mb) in contrast_specs:
            ra, rb = by_km.get((k, ma), []), by_km.get((k, mb), [])
            if not ra or not rb:
                continue
            units, diffs, n_nan = _paired_unit_diffs(ra, rb, metric, d_max, dup_map={})
            if diffs.size == 0:
                if not allow_partial:
                    raise ValueError(f'No paired observations for {k}/{ma}/{mb}/{metric}')
                continue
            fams = np.array([fmap[u] for u in units])
            ci_shape = stats.cluster_bootstrap_ci(diffs, clusters=None, stat=np.median, n_boot=n_boot, seed=0)
            ci_fam = stats.cluster_bootstrap_ci(diffs, clusters=fams, stat=np.median, n_boot=n_boot, seed=1)
            wx = stats.wilcoxon_units(diffs)
            fb = stats.fraction_better(diffs, clusters=fams, lower_is_better=True, n_boot=n_boot, seed=2)
            # Family-level means for exact 7-family sign-flip test
            fam_labels, fam_means = stats.aggregate_units(diffs, fams, how='mean')
            sf = stats.sign_flip_test(fam_means, seed=3)
            n_fam_better = int(np.sum(fam_means < 0.0))
            n_fam_worse = int(np.sum(fam_means > 0.0))
            by_fam_family[fam_name].append(dict(
                family_group=fam_name,
                metric=metric,
                kernel=k,
                method_a=ma,
                method_b=mb,
                n_units=int(diffs.size),
                n_dropped_nan=int(n_nan),
                n_families=int(len(fam_labels)),
                median_diff=ci_shape['estimate'],
                ci_shape_lo=ci_shape['lo'],
                ci_shape_hi=ci_shape['hi'],
                ci_fam_lo=ci_fam['lo'],
                ci_fam_hi=ci_fam['hi'],
                mean_fam_diff=sf['mean'],
                wilcoxon_p=wx['p'],
                wilcoxon_p_holm=float('nan'),
                sign_flip_p=sf['p'],
                sign_flip_p_holm=float('nan'),
                frac_better=fb['estimate'],
                frac_better_lo=fb['lo'],
                frac_better_hi=fb['hi'],
                n_families_better=n_fam_better,
                n_families_worse=n_fam_worse,
                small_n_families=bool(len(fam_labels) <= 10),
            ))
        for fam_name, group in by_fam_family.items():
            # Retain short H(60) windows descriptively and keep their family positions.
            adj_w = stats.holm([1.0 if g['n_dropped_nan'] else g['wilcoxon_p'] for g in group])['p_adj']
            adj_s = stats.holm([1.0 if g['n_dropped_nan'] else g['sign_flip_p'] for g in group])['p_adj']
            for g, pw, ps in zip(group, adj_w, adj_s):
                g['wilcoxon_p_holm'] = float(pw)
                g['sign_flip_p_holm'] = float(ps)
                contrast_rows.append(g)

    # 4. OOD failure cases: per (kernel, family, shape) recovery fraction across methods
    by_ks = defaultdict(list)
    for r in rows:
        by_ks[(r['kernel'], r['family'], r['shape'])].append(r)
    fail_rows = []
    for (k, fam, sh), ms in sorted(by_ks.items()):
        rec_rate = float(np.mean([m['rec90'] for m in ms]))
        h60_valid = [(m['H_60'], m['method']) for m in ms if math.isfinite(m['H_60'])]
        worst_h, worst_m = max(h60_valid) if h60_valid else (float('nan'), '')
        best_h, best_m = min(h60_valid) if h60_valid else (float('nan'), '')
        fail_rows.append(dict(
            kernel=k,
            family=fam,
            shape=sh,
            n_methods=len(ms),
            rec_frac=rec_rate,
            n_admin_censored=sum(1 for m in ms if m['admin_censored']),
            median_H_60=st.median(v for v, _ in h60_valid) if h60_valid else float('nan'),
            best_method=best_m,
            best_H_60=best_h,
            worst_method=worst_m,
            worst_H_60=worst_h,
        ))
    fail_rows.sort(key=lambda r: (r['kernel'], r['rec_frac'], -r['median_H_60'] if math.isfinite(r['median_H_60']) else 0.0))

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / 'e17_summary.csv', summary_rows)
    write_csv(out_dir / 'e17_by_family.csv', fam_rows)
    write_csv(out_dir / 'e17_contrasts.csv', contrast_rows)
    write_csv(out_dir / 'e17_failures.csv', fail_rows)

    fig_path = out_dir / 'fig_e17_stress_ood.png'
    _plot_e17(fam_rows, fams_present, kernels, fig_path)

    meta = dict(
        run_dir=str(run_dir),
        d_max=float(d_max),
        n_boot=int(n_boot),
        allow_partial=bool(allow_partial),
        n_shapes=len(shapes),
        n_families=len(fams_present),
        kernels=kernels,
        methods=methods,
    )
    (out_dir / 'e17_meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return meta


def _plot_e17(fam_rows: list[dict], families: list[str], kernels: list[str], out_path: pathlib.Path) -> None:
    if not fam_rows or not families or not kernels:
        return
    plot_methods = [m for m in ('igreedy', 'dit630@0', 'old500@0', 'dit630+A25', 'lin+A100', 'lawn')
                    if any(r['method'] == m for r in fam_rows)]
    if not plot_methods:
        plot_methods = sorted({r['method'] for r in fam_rows})
    lookup = {(r['kernel'], r['family'], r['method']): r['rmdt90'] for r in fam_rows}
    fig, axes = plt.subplots(1, len(kernels), figsize=(6.5 * len(kernels), 4.6), facecolor='white', sharey=True)
    if len(kernels) == 1:
        axes = [axes]
    x = np.arange(len(families))
    width = 0.8 / max(1, len(plot_methods))
    for ax, k in zip(axes, kernels):
        _style_axis(ax)
        for idx, m in enumerate(plot_methods):
            vals = [lookup.get((k, f, m), float('nan')) for f in families]
            offset = (idx - (len(plot_methods) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width * 0.92, label=m,
                   color=PLOT_COLORS.get(m, '#607D8B'), alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels(families, rotation=25, ha='right')
        ax.set_title(f'E1.7 Stress OOD — {k.upper()} (RMDT90)', color='#1A1A2E', fontsize=11, fontweight='bold')
        ax.set_ylabel('RMDT90 (censored at D = 60)', color='#1A1A2E', fontsize=9.5)
    axes[-1].legend(frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, facecolor='white')
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# One-factor sensitivity analysis (S1-S4, S6-S8)
# ---------------------------------------------------------------------------------------------

def analyze_sensitivities(
    base_dir: pathlib.Path,
    specs: list[tuple[str, str, pathlib.Path]],
    out_dir: pathlib.Path,
    duplicates: str = 'A=greek_upper_0',
    d_max: float = 60.0,
    n_boot: int = 10_000,
    allow_partial: bool = False,
    pair_invariant_from_base: bool = False,
) -> dict:
    dup_map = parse_duplicates(duplicates)
    base_rows = load_missions_csv(base_dir)
    base_cfg = load_manifest_config(base_dir)
    base_by_km = defaultdict(list)
    for r in base_rows:
        base_by_km[(r['kernel'], r['method'])].append(r)

    summary_rows: list[dict] = []
    within_rows: list[dict] = []
    stability_rows: list[dict] = []

    # Include baseline summary rows for reference
    for (k, m), ms in sorted(base_by_km.items()):
        summary_rows.append(dict(group='BASE', level='E1.1', run_id=base_dir.name,
                                 kernel=k, method=m, **_summarize_group(ms, d_max)))

    within_groups: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for group, level, run_dir in specs:
        run_rows = load_missions_csv(run_dir)
        run_cfg = load_manifest_config(run_dir)
        if base_cfg and run_cfg:
            for key in ('family', 'shape_set', 'd_max'):
                if key in base_cfg and key in run_cfg and base_cfg[key] != run_cfg[key]:
                    raise ValueError(f'incompatible {key} between base ({base_cfg[key]}) and '
                                     f'{run_dir.name} ({run_cfg[key]})')
        by_km = defaultdict(list)
        for r in run_rows:
            by_km[(r['kernel'], r['method'])].append(r)
        kernels = sorted({r['kernel'] for r in run_rows})
        methods = sorted({r['method'] for r in run_rows})
        shapes_run = sorted({r['shape'] for r in run_rows})
        if not allow_partial and len(shapes_run) != 25:
            raise ValueError(f'{run_dir.name} has {len(shapes_run)} shapes (expected 25; use --allow_partial for smoke)')
        if not allow_partial:
            _check_grid(run_rows, group, {r['shape'] for r in base_rows})
            _check_replay(run_dir, group, level, d_max)
            _check_factor(base_cfg, run_cfg, group)

        # 1. Descriptive summary for this level
        for k in kernels:
            for m in methods:
                ms = by_km.get((k, m), [])
                if ms:
                    summary_rows.append(dict(group=group, level=level, run_id=run_dir.name,
                                             kernel=k, method=m, **_summarize_group(ms, d_max)))

        # 2. Within-method paired shift: sensitivity level - E1.1 baseline
        for metric in ('rmdt90', 'H_60'):
            for k in kernels:
                for m in methods:
                    rs = by_km.get((k, m), [])
                    if not rs:
                        continue
                    keys_needed = {(r['shape'], r['seed']) for r in rs}
                    rb = [r for r in base_by_km.get((k, m), []) if (r['shape'], r['seed']) in keys_needed]
                    if len(rb) != len(rs):
                        raise ValueError(f'base {base_dir.name} missing pairs for {group}/{level}/{k}/{m}')
                    units, diffs, n_nan = _paired_unit_diffs(rs, rb, metric, d_max, dup_map=dup_map)
                    if diffs.size == 0:
                        if not allow_partial:
                            raise ValueError(f'No paired observations for {group}/{level}/{k}/{m}/{metric}')
                        continue
                    ci = stats.cluster_bootstrap_ci(diffs, stat=np.median, n_boot=n_boot, seed=0)
                    wx = stats.wilcoxon_units(diffs)
                    fb = stats.fraction_better(diffs, lower_is_better=True, n_boot=n_boot, seed=1)
                    within_groups[(group, metric)].append(dict(
                        group=group,
                        level=level,
                        run_id=run_dir.name,
                        metric=metric,
                        kernel=k,
                        method=m,
                        n_units=int(diffs.size),
                        n_dropped_nan=int(n_nan),
                        median_delta=ci['estimate'],
                        ci_lo=ci['lo'],
                        ci_hi=ci['hi'],
                        wilcoxon_p=wx['p'],
                        wilcoxon_p_holm=float('nan'),
                        frac_improved=fb['estimate'],
                        small_n=wx['small_n'],
                    ))

        # 3. Headline RQ1 contrast stability at this level
        inv_set = INVARIANT_ARMS.get(group, frozenset())
        for metric in ('rmdt90', 'H_60'):
            for k in kernels:
                for ma, mb in HEADLINE_CONTRASTS:
                    ra = by_km.get((k, ma), [])
                    rb = by_km.get((k, mb), [])
                    b_source = 'same_run'
                    if ra and not rb and pair_invariant_from_base and mb in inv_set:
                        keys_a = {(r['shape'], r['seed']) for r in ra}
                        rb = [r for r in base_by_km.get((k, mb), []) if (r['shape'], r['seed']) in keys_a]
                        b_source = 'base_invariant'
                    if not ra or not rb or len(ra) != len(rb):
                        continue
                    units, diffs, n_nan = _paired_unit_diffs(ra, rb, metric, d_max, dup_map=dup_map)
                    if diffs.size == 0:
                        continue
                    ci = stats.cluster_bootstrap_ci(diffs, stat=np.median, n_boot=n_boot, seed=0)
                    wx = stats.wilcoxon_units(diffs)
                    fb = stats.fraction_better(diffs, lower_is_better=True, n_boot=n_boot, seed=1)
                    # Also compute matching E1.1 baseline contrast on the exact same keys
                    keys_pair = {(r['shape'], r['seed']) for r in ra}
                    ba = [r for r in base_by_km.get((k, ma), []) if (r['shape'], r['seed']) in keys_pair]
                    bb = [r for r in base_by_km.get((k, mb), []) if (r['shape'], r['seed']) in keys_pair]
                    base_med = float('nan')
                    if len(ba) == len(keys_pair) and len(bb) == len(keys_pair):
                        _, bdiffs, _ = _paired_unit_diffs(ba, bb, metric, d_max, dup_map=dup_map)
                        if bdiffs.size:
                            base_med = float(np.median(bdiffs))
                    same_sign = bool(
                        math.isfinite(base_med)
                        and base_med != 0.0
                        and ci['estimate'] != 0.0
                        and (base_med > 0) == (ci['estimate'] > 0)
                    )
                    stability_rows.append(dict(
                        group=group,
                        level=level,
                        run_id=run_dir.name,
                        metric=metric,
                        kernel=k,
                        method_a=ma,
                        method_b=mb,
                        b_source=b_source,
                        n_units=int(diffs.size),
                        n_dropped_nan=int(n_nan),
                        median_diff=ci['estimate'],
                        ci_lo=ci['lo'],
                        ci_hi=ci['hi'],
                        wilcoxon_p=wx['p'],
                        frac_better=fb['estimate'],
                        base_median_diff=base_med,
                        same_sign_as_base=same_sign,
                        small_n=wx['small_n'],
                    ))

    # Apply Holm correction per (group, metric) family in within-method table
    for (_, _), grp in sorted(within_groups.items()):
        adj = stats.holm([1.0 if g['n_dropped_nan'] else g['wilcoxon_p'] for g in grp])['p_adj']
        for g, pa in zip(grp, adj):
            g['wilcoxon_p_holm'] = float(pa)
            within_rows.append(g)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / 'sens_summary.csv', summary_rows)
    write_csv(out_dir / 'sens_within_method.csv', within_rows)
    write_csv(out_dir / 'sens_contrast_stability.csv', stability_rows)

    fig_path = out_dir / 'fig_e1_sensitivities.png'
    _plot_sensitivities(within_rows, fig_path)

    meta = dict(
        base_dir=str(base_dir),
        specs=[dict(group=g, level=l, run_dir=str(d)) for g, l, d in specs],
        duplicates=duplicates,
        d_max=float(d_max),
        n_boot=int(n_boot),
        allow_partial=bool(allow_partial),
        pair_invariant_from_base=bool(pair_invariant_from_base),
    )
    (out_dir / 'sens_meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return meta


def _plot_sensitivities(within_rows: list[dict], out_path: pathlib.Path) -> None:
    rmdt_rows = [r for r in within_rows if r['metric'] == 'rmdt90']
    if not rmdt_rows:
        return
    groups = sorted({r['group'] for r in rmdt_rows})
    n_g = len(groups)
    fig, axes = plt.subplots(1, n_g, figsize=(max(5.0, 4.6 * n_g), 4.4), facecolor='white', sharey=True)
    if n_g == 1:
        axes = [axes]
    for ax, grp in zip(axes, groups):
        _style_axis(ax)
        sub = [r for r in rmdt_rows if r['group'] == grp]
        labels = [f"{r['level']} ({r['kernel']})\n{r['method']}" for r in sub]
        y = np.arange(len(sub))
        med = np.array([r['median_delta'] for r in sub])
        lo = np.array([r['ci_lo'] for r in sub])
        hi = np.array([r['ci_hi'] for r in sub])
        cols = [PLOT_COLORS.get(r['method'], '#546E7A') for r in sub]
        ax.axvline(0.0, color='#444444', linestyle='--', linewidth=0.9)
        ax.errorbar(med, y, xerr=[np.maximum(0.0, med - lo), np.maximum(0.0, hi - med)],
                    fmt='o', ecolor='#666666', elinewidth=1.1, capsize=2.5, markersize=5,
                    color='#1A1A2E')
        for yi, mi, c in zip(y, med, cols):
            ax.scatter([mi], [yi], color=c, s=28, zorder=4)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.set_xlabel('Delta RMDT90 vs E1.1 (< 0 = faster)', color='#1A1A2E', fontsize=9)
        ax.set_title(f'Sensitivity {grp}', color='#1A1A2E', fontsize=10.5, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, facecolor='white')
    plt.close(fig)


def parse_spec(s: str, out_root: pathlib.Path) -> tuple[str, str, pathlib.Path]:
    parts = s.split(':', 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError(f'expected GROUP:LEVEL:RUN_ID, got {s!r}')
    return parts[0].strip(), parts[1].strip(), resolve_run_dir(parts[2].strip(), out_root)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Analyze E1.7 (stress OOD) and S1-S8 RQ1 sensitivities.')
    sub = p.add_subparsers(dest='cmd', required=True)

    p17 = sub.add_parser('e17', help='Analyze E1.7 126-shape stress OOD missions.')
    p17.add_argument('--run', required=True)
    p17.add_argument('--out', required=True)
    p17.add_argument('--out_root', default=str(rbm.DEFAULT_OUT_ROOT))
    p17.add_argument('--d_max', type=float, default=60.0)
    p17.add_argument('--n_boot', type=int, default=10_000)
    p17.add_argument('--allow_partial', action='store_true')

    ps = sub.add_parser('sens', help='Analyze one-factor RQ1 sensitivities against E1.1 baseline.')
    ps.add_argument('--base', default='e1_1_main_val')
    ps.add_argument('--spec', action='append', required=True,
                    help='GROUP:LEVEL:RUN_ID (repeatable), e.g. S2:ls=0.04:e1_s2_ls004_val')
    ps.add_argument('--out', required=True)
    ps.add_argument('--out_root', default=str(rbm.DEFAULT_OUT_ROOT))
    ps.add_argument('--duplicates', default='A=greek_upper_0')
    ps.add_argument('--d_max', type=float, default=60.0)
    ps.add_argument('--n_boot', type=int, default=10_000)
    ps.add_argument('--allow_partial', action='store_true')
    ps.add_argument('--pair_invariant_from_base', action='store_true',
                    help='For S3/S4/S8, also evaluate headline contrasts against invariant arms in --base.')
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    root = pathlib.Path(a.out_root)
    if a.cmd == 'e17':
        meta = analyze_e17(resolve_run_dir(a.run, root), pathlib.Path(a.out),
                           d_max=a.d_max, n_boot=a.n_boot, allow_partial=a.allow_partial)
        print(f'[e17] done: {meta}', flush=True)
        return 0
    specs = [parse_spec(s, root) for s in a.spec]
    meta = analyze_sensitivities(
        resolve_run_dir(a.base, root), specs, pathlib.Path(a.out),
        duplicates=a.duplicates, d_max=a.d_max, n_boot=a.n_boot,
        allow_partial=a.allow_partial, pair_invariant_from_base=a.pair_invariant_from_base,
    )
    print(f'[sens] done: {meta}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
