"""Section 7a exploratory analyses: shape-family stratification (RQ1/RQ2) and RQ1 failure analysis.

Read-only CPU analysis over the finished main runs (`e1_1_main_val`, `e1_6_conf`,
`e2_1_curves_val`, `e2_5_curves_conf`). Does not touch any locked/fingerprinted runner or
write into any existing run directory.

Subcommands
-----------
* ``families``: Stratified exploratory summary and paired contrasts by canonical shape family
  (``glyph``, ``gmm``, ``ana_poly``, ``organic``) for RQ1 (RMDT90, rec90 rate, H(60), E_truth(60))
  and RQ2 (raw S1 E_arclen/E_param, Adam/Sun S3 residual ratios to R*, smoothness jerk ratio).
  Per-base-shape aggregation (VAL merges duplicate densities ``A`` and ``greek_upper_0`` inside
  ``glyph``), unit-clustered 95% percentile bootstrap CIs, raw two-sided Wilcoxon p-values
  (no new primary Holm families), and explicit ``small_n`` flags (n_units <= 10).
* ``failures``: Systematic RQ1 failure-case analysis across all VAL (2 100) and CONF25 (1 200)
  missions: shape difficulty table across core methods, mechanism breakdown (premature 20-round
  stop, transient recovery / relapse, spatial blind spot vs kernel/detail smoothing), detailed
  diagnostic table for all premature stops and worst-H(60) cases, and a reproducible 4x3 panel
  figure in the project's CLAUDE.md visualization style.
* ``all``: Run both ``families`` and ``failures`` plus the family overview figure.

Usage (CPU only, from repo root):
    python thesis_architecture/research_2026_12/analyze_families_and_failures.py all --out <new dir>
"""
from __future__ import annotations

import argparse
import csv
import functools
import math
import pathlib
import sys
from collections import Counter, defaultdict

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import analyze_e1_stats as e1s  # noqa: E402
from research_2026_12 import analyze_e2 as e2         # noqa: E402
from research_2026_12 import belief_metrics as bm     # noqa: E402
from research_2026_12 import stats                    # noqa: E402

RUNS_ROOT = _HERE.parents[1] / 'Kontext' / '2026-12-19_autonome_forschung' / 'runs'
DEFAULT_OUT = _HERE.parents[1] / 'Kontext' / '2026-12-19_autonome_forschung' / 'section7a_families_failures'

FAMILIES = ('glyph', 'gmm', 'ana_poly', 'organic')
FAMILY_LABELS = {
    'glyph': 'Glyphs / Letters',
    'gmm': 'GMM',
    'ana_poly': 'Analytic Polygons',
    'organic': 'Organic',
}

VAL_GLYPHS = frozenset({'A', 'greek_upper_0', 'korean_5', 'digit_5', 'a_lc', 'cjk_0', 'cjk_10', 'cjk_20'})
RQ1_CORE_METHODS = ('dit630@0', 'old500@0', 'dit630+A25', 'lin+A100', 'igreedy', 'lawn')
RQ1_FAMILY_CONTRASTS = (
    ('dit630+A25', 'igreedy'),
    ('dit630@0', 'dit630+A25'),
    ('old500@0', 'old500+A25'),
    ('dit630@0', 'igreedy'),
    ('dit630@0', 'lin+A100'),
    ('dit630@0', 'lawn'),
    ('old500@0', 'igreedy'),
    ('old500@0', 'lin+A100'),
    ('old500@0', 'lawn'),
    ('lin+A100', 'lawn'),
)

# Thresholds for deterministic failure-mechanism classification (documented in report).
BLIND_SPOT_RADIUS = 0.08
FINE_GAP_RADIUS = 0.04
BLIND_SPOT_UNCOVERED_THRESH = 0.10
FINE_DOMAIN_GAP_THRESH = 0.10


def shape_family(name: str) -> str:
    """Map any VAL or CONF25 shape name to one of the four canonical families."""
    if name in VAL_GLYPHS or name.startswith('conf_U'):
        return 'glyph'
    if name.startswith(('rand_gmm', 'conf_gmm')):
        return 'gmm'
    if name.startswith(('rand_ana_poly', 'conf_ana_poly')):
        return 'ana_poly'
    if name.startswith(('organic_', 'conf_organic_')):
        return 'organic'
    raise ValueError(f'unknown shape family for {name!r}')


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


@functools.lru_cache(maxsize=None)
def _boot_draws(k: int, n_boot: int, seed: int = 0) -> np.ndarray:
    """Identical draw sequence to stats.cluster_bootstrap_ci for k single-unit clusters."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.integers(0, k, size=k) for _ in range(n_boot)])


def _boot_ci(values: np.ndarray, n_boot: int, seed: int = 0, stat_name: str = 'median') -> dict:
    """Vectorized percentile bootstrap identical to stats.cluster_bootstrap_ci."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return dict(estimate=math.nan, lo=math.nan, hi=math.nan, n_units=0)
    sampled = arr[_boot_draws(int(arr.size), n_boot, seed)]
    if stat_name == 'mean':
        reps = sampled.mean(axis=1)
        est = float(arr.mean())
    else:
        reps = np.median(sampled, axis=1)
        est = float(np.median(arr))
    lo, hi = np.quantile(reps, [0.025, 0.975])
    return dict(estimate=est, lo=float(lo), hi=float(hi), n_units=int(arr.size))


# ---------------------------------------------------------------------------------------------
# Part 1: Shape-family stratification (RQ1 and RQ2)
# ---------------------------------------------------------------------------------------------

def _load_rq1_joined(run_dir: pathlib.Path) -> list[dict]:
    """Read missions.csv and join Earc_60 / Epar_60 from stats_truth/e_truth.csv."""
    missions = e1s.read_csv(run_dir / 'analysis' / 'missions.csv')
    et_path = run_dir / 'analysis' / 'stats_truth' / 'e_truth.csv'
    et_map: dict[tuple, dict] = {}
    if et_path.is_file():
        for r in e1s.read_csv(et_path):
            et_map[(r['kernel'], r['shape'], r['seed'], r['method'])] = r
    out = []
    for m in missions:
        row = dict(m)
        row['family'] = shape_family(m['shape'])
        et = et_map.get((m['kernel'], m['shape'], m['seed'], m['method']))
        row['Earc_60'] = float(et['Earc_60']) if et is not None else math.nan
        row['Epar_60'] = float(et['Epar_60']) if et is not None else math.nan
        out.append(row)
    return out


def _rq1_unit_values(rows: list[dict], fn, dup: dict) -> tuple[list[str], np.ndarray, int]:
    vals = {}
    for r in rows:
        v = float(fn(r))
        if math.isfinite(v):
            vals[(r['shape'], r['seed'])] = v
    if not vals:
        return [], np.array([], dtype=np.float64), 0
    units, arr, _ = e1s.two_step_unit_means(vals, dup)
    return units, arr, len(vals)


def _rq1_paired_family_contrast(rows_a: list[dict], rows_b: list[dict], fn, dup: dict,
                                n_boot: int, is_log: bool = False) -> dict | None:
    map_a = {(r['shape'], r['seed']): float(fn(r)) for r in rows_a}
    map_b = {(r['shape'], r['seed']): float(fn(r)) for r in rows_b}
    keep = sorted(k for k in map_a if k in map_b and math.isfinite(map_a[k]) and math.isfinite(map_b[k]))
    if not keep:
        return None
    va = {k: map_a[k] for k in keep}
    vb = {k: map_b[k] for k in keep}
    units, diffs = e1s.paired_unit_diffs(va, vb, dup)
    ci = _boot_ci(diffs, n_boot=n_boot, seed=0, stat_name='median')
    w = stats.wilcoxon_units(diffs)
    return dict(
        n_units=len(units),
        n_pairs=len(keep),
        small_n=bool(len(units) <= 10),
        n_better=int(np.sum(diffs < 0)),
        n_worse=int(np.sum(diffs > 0)),
        median_diff=ci['estimate'],
        ci_lo=ci['lo'],
        ci_hi=ci['hi'],
        factor=math.exp(ci['estimate']) if is_log else math.nan,
        factor_lo=math.exp(ci['lo']) if is_log else math.nan,
        factor_hi=math.exp(ci['hi']) if is_log else math.nan,
        p_raw=w['p'],
    )


def stratify_rq1(panels: list[tuple[str, pathlib.Path, dict]], n_boot: int = 10_000,
                 d_max: float = 60.0) -> tuple[list[dict], list[dict]]:
    """Compute exploratory family summaries and paired contrasts for RQ1."""
    summary_rows: list[dict] = []
    contrast_rows: list[dict] = []
    rmdt_fn = e1s.rmdt_value('90', d_max)

    for panel_name, run_dir, dup in panels:
        rows = _load_rq1_joined(run_dir)
        by_kf: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in rows:
            by_kf[(r['kernel'], r['family'])].append(r)

        for kernel in e1s.KERNELS:
            for fam in FAMILIES:
                sub = by_kf.get((kernel, fam), [])
                if not sub:
                    continue
                by_m: dict[str, list[dict]] = defaultdict(list)
                for r in sub:
                    by_m[r['method']].append(r)
                methods = [m for m in e1s.METHOD_ORDER if m in by_m]
                for method in methods:
                    ms = by_m[method]
                    u_rmdt, a_rmdt, n_m = _rq1_unit_values(ms, rmdt_fn, dup)
                    _, a_rec, _ = _rq1_unit_values(ms, lambda m: 1.0 if m['rec90'] else 0.0, dup)
                    u_h60, a_h60, _ = _rq1_unit_values(ms, lambda m: float(m['H_60']), dup)
                    u_et, a_et, _ = _rq1_unit_values(ms, lambda m: float(m['Earc_60']), dup)

                    c_rmdt = _boot_ci(a_rmdt, n_boot)
                    c_rec = _boot_ci(a_rec, n_boot, stat_name='mean')
                    c_h60 = _boot_ci(a_h60, n_boot)
                    c_et = _boot_ci(a_et, n_boot)
                    summary_rows.append(dict(
                        panel=panel_name, kernel=kernel, family=fam, method=method,
                        n_units=len(u_rmdt), n_missions=n_m, small_n=bool(len(u_rmdt) <= 10),
                        rmdt90_med=c_rmdt['estimate'], rmdt90_lo=c_rmdt['lo'], rmdt90_hi=c_rmdt['hi'],
                        rec90_rate=c_rec['estimate'], rec90_lo=c_rec['lo'], rec90_hi=c_rec['hi'],
                        h60_n_units=len(u_h60), h60_med=c_h60['estimate'], h60_lo=c_h60['lo'], h60_hi=c_h60['hi'],
                        etruth60_n_units=len(u_et), etruth60_med=c_et['estimate'],
                        etruth60_lo=c_et['lo'], etruth60_hi=c_et['hi'],
                    ))

                endpoints = (
                    ('RMDT90', rmdt_fn, False),
                    ('H_60', lambda m: float(m['H_60']), False),
                    ('log_E_truth_60', lambda m: math.log(float(m['Earc_60'])) if float(m['Earc_60']) > 0 else math.nan, True),
                )
                for a_meth, b_meth in RQ1_FAMILY_CONTRASTS:
                    if a_meth not in by_m or b_meth not in by_m:
                        continue
                    for ep_name, ep_fn, is_log in endpoints:
                        res = _rq1_paired_family_contrast(by_m[a_meth], by_m[b_meth], ep_fn, dup, n_boot, is_log=is_log)
                        if res is None:
                            continue
                        contrast_rows.append(dict(
                            panel=panel_name, kernel=kernel, family=fam, endpoint=ep_name,
                            a=a_meth, b=b_meth, **res,
                        ))
    return summary_rows, contrast_rows


def _rq2_unit_aggregate(cell_rows: dict[tuple, dict], col_fn, dup: dict) -> tuple[list[str], np.ndarray]:
    """Aggregate RQ2 rows (density, shape, seed) -> per-density unit means, matching analyze_e2."""
    by_shape: dict[str, list[float]] = defaultdict(list)
    for (_dens, shape, _seed), r in cell_rows.items():
        v = float(col_fn(r))
        if math.isfinite(v):
            by_shape[shape].append(v)
    by_unit: dict[str, list[float]] = defaultdict(list)
    for shape, vs in by_shape.items():
        by_unit[e1s.unit_of(shape, dup)].append(float(np.mean(vs)))
    units = sorted(by_unit)
    return units, np.array([float(np.mean(by_unit[u])) for u in units], dtype=np.float64)


def _rq2_paired_family_contrast(cell_a: dict[tuple, dict], cell_b: dict[tuple, dict] | None,
                                fn, dup: dict, n_boot: int) -> dict | None:
    """Paired log-difference contrast (cell_a - cell_b, or cell_a vs 0 if cell_b is None)."""
    va = {(shape, seed): float(fn(r)) for (_d, shape, seed), r in cell_a.items() if math.isfinite(float(fn(r)))}
    if cell_b is None:
        vb = {k: 0.0 for k in va}
    else:
        vb = {(shape, seed): float(fn(r)) for (_d, shape, seed), r in cell_b.items() if math.isfinite(float(fn(r)))}
    keep = sorted(set(va) & set(vb))
    if not keep:
        return None
    units, diffs = e1s.paired_unit_diffs({k: va[k] for k in keep}, {k: vb[k] for k in keep}, dup)
    ci = _boot_ci(diffs, n_boot=n_boot, seed=0, stat_name='median')
    w = stats.wilcoxon_units(diffs)
    return dict(
        n_units=len(units),
        n_pairs=len(keep),
        small_n=bool(len(units) <= 10),
        n_better=int(np.sum(diffs < 0)),
        n_worse=int(np.sum(diffs > 0)),
        factor=math.exp(ci['estimate']),
        factor_lo=math.exp(ci['lo']),
        factor_hi=math.exp(ci['hi']),
        median_log_diff=ci['estimate'],
        ci_lo=ci['lo'],
        ci_hi=ci['hi'],
        p_raw=w['p'],
    )


def stratify_rq2(panels: list[tuple[str, pathlib.Path, dict]], n_boot: int = 10_000) -> tuple[list[dict], list[dict]]:
    """Compute exploratory family summaries and paired contrasts for RQ2."""
    summary_rows: list[dict] = []
    contrast_rows: list[dict] = []

    states_summary = (
        (1, 'none', 0),
        (16, 'none', 0),
        (16, 'adam', 25),
        (16, 'adam', 100),
        (16, 'adam', 1000),
        (16, 'sun', 100),
        (16, 'sun', 600),
        (1, 'adam', 25),
        (1, 'adam', 100),
        (1, 'adam', 1000),
        (1, 'sun', 600),
    )

    for panel_name, run_dir, dup in panels:
        cur = e2.Curves(e2.read(run_dir / 'curves.csv'))
        methods = [m for m in (*e2.ALL_NETS, *e2.BASELINES) if m in cur.methods]
        nets = [m for m in e2.ALL_NETS if m in cur.methods]
        bases = [b for b in ('tsp_fill', 'ray') if b in cur.methods]

        def filter_fam(cell: dict, fam: str) -> dict:
            return {k: r for k, r in cell.items() if shape_family(r['shape']) == fam}

        for fam in FAMILIES:
            for pool, solver, it in states_summary:
                for method in methods:
                    key = (pool, 'S1', 'none', 0, method) if it == 0 else (pool, 'S3', solver, it, method)
                    if key not in cur.cells:
                        continue
                    cell = filter_fam(cur.cells[key], fam)
                    if not cell:
                        continue
                    units, a_ea = _rq2_unit_aggregate(cell, lambda r: float(r['E_arclen']), dup)
                    _, a_ep = _rq2_unit_aggregate(cell, lambda r: float(r['E_param']), dup)
                    _, a_rea = _rq2_unit_aggregate(cell, lambda r: float(r['log_ratio_E_arclen']), dup)
                    _, a_rep = _rq2_unit_aggregate(cell, lambda r: float(r['log_ratio_E_param']), dup)
                    _, a_len = _rq2_unit_aggregate(cell, lambda r: float(r['length']), dup)
                    _, a_jk = _rq2_unit_aggregate(cell, lambda r: float(r['jerk_constant']), dup)

                    c_ea = _boot_ci(a_ea, n_boot)
                    c_ep = _boot_ci(a_ep, n_boot)
                    c_rea = _boot_ci(a_rea, n_boot)
                    c_rep = _boot_ci(a_rep, n_boot)

                    # Smoothness ratio S3 / S1 for same (pool, method) when it > 0
                    jr_med = jr_lo = jr_hi = math.nan
                    if it > 0 and (pool, 'S1', 'none', 0, method) in cur.cells:
                        s1_cell = filter_fam(cur.cells[(pool, 'S1', 'none', 0, method)], fam)
                        res_j = _rq2_paired_family_contrast(
                            cell, s1_cell, lambda r: math.log(float(r['jerk_constant'])), dup, n_boot
                        )
                        if res_j is not None:
                            jr_med, jr_lo, jr_hi = res_j['factor'], res_j['factor_lo'], res_j['factor_hi']

                    summary_rows.append(dict(
                        panel=panel_name, family=fam, method=method, pool=pool, solver=solver, iterations=it,
                        n_units=len(units), n_cells=len(cell), small_n=bool(len(units) <= 10),
                        E_arclen_med=c_ea['estimate'], E_arclen_lo=c_ea['lo'], E_arclen_hi=c_ea['hi'],
                        E_param_med=c_ep['estimate'], E_param_lo=c_ep['lo'], E_param_hi=c_ep['hi'],
                        ratio_E_arclen_med=math.exp(c_rea['estimate']),
                        ratio_E_arclen_lo=math.exp(c_rea['lo']),
                        ratio_E_arclen_hi=math.exp(c_rea['hi']),
                        ratio_E_param_med=math.exp(c_rep['estimate']),
                        ratio_E_param_lo=math.exp(c_rep['lo']),
                        ratio_E_param_hi=math.exp(c_rep['hi']),
                        length_med=float(np.median(a_len)),
                        jerk_const_med=float(np.median(a_jk)),
                        jerk_ratio_med=jr_med, jerk_ratio_lo=jr_lo, jerk_ratio_hi=jr_hi,
                    ))

            # Paired contrasts per family: raw (N=1), refined (N=16, Adam 25/100/1000 & Sun 100/600)
            contrast_specs = [
                ('raw', 1, 'none', 0),
                ('refined', 16, 'adam', 25),
                ('refined', 16, 'adam', 100),
                ('refined', 16, 'adam', 1000),
                ('refined', 16, 'sun', 100),
                ('refined', 16, 'sun', 600),
            ]
            for kind, pool, solver, it in contrast_specs:
                for metric in e2.METRICS:
                    col = f'log_ratio_{metric}'
                    for net in nets:
                        ka = (pool, 'S1', 'none', 0, net) if it == 0 else (pool, 'S3', solver, it, net)
                        if ka not in cur.cells:
                            continue
                        ca = filter_fam(cur.cells[ka], fam)
                        for base_m in bases:
                            kb = (pool, 'S1', 'none', 0, base_m) if it == 0 else (pool, 'S3', solver, it, base_m)
                            if kb not in cur.cells:
                                continue
                            cb = filter_fam(cur.cells[kb], fam)
                            res = _rq2_paired_family_contrast(ca, cb, lambda r, c=col: float(r[c]), dup, n_boot)
                            if res is None:
                                continue
                            contrast_rows.append(dict(
                                panel=panel_name, family=fam, kind=kind, solver=solver, pool=pool,
                                iterations=it, metric=metric, a=net, b=base_m, **res,
                            ))

            # Smoothness ratio after/before for dit630 N=1
            for solver, it in (('adam', 25), ('adam', 100), ('adam', 1000), ('sun', 600)):
                ka = (1, 'S3', solver, it, 'dit630')
                kb = (1, 'S1', 'none', 0, 'dit630')
                if ka in cur.cells and kb in cur.cells:
                    ca = filter_fam(cur.cells[ka], fam)
                    cb = filter_fam(cur.cells[kb], fam)
                    res = _rq2_paired_family_contrast(
                        ca, cb, lambda r: math.log(float(r['jerk_constant'])), dup, n_boot
                    )
                    if res is not None:
                        contrast_rows.append(dict(
                            panel=panel_name, family=fam, kind='smoothness', solver=solver, pool=1,
                            iterations=it, metric='jerk_constant', a='dit630', b='own_S1', **res,
                        ))

    return summary_rows, contrast_rows


# ---------------------------------------------------------------------------------------------
# Part 2: RQ1 failure-case diagnostics and panel figure
# ---------------------------------------------------------------------------------------------

def _grid_coords(res: int = 64) -> np.ndarray:
    """Grid coordinates matching belief.GPBelief: row=y, col=x, shape (res*res, 2) in (x, y)."""
    lin = np.linspace(0.0, 1.0, res, dtype=np.float64)
    ys, xs = np.meshgrid(lin, lin, indexing='ij')
    return np.stack([xs.ravel(), ys.ravel()], axis=-1)


def _safe_name(s: str) -> str:
    return ''.join(c if (c.isalnum() or c in '-_') else '_' for c in str(s))


def mission_npz_path(run_dir: pathlib.Path, kernel: str, shape: str, seed: int, method: str) -> pathlib.Path:
    """Match run_blind_missions.mission_paths naming for mission archives."""
    return run_dir / 'missions' / kernel / _safe_name(shape) / f's{seed}__{_safe_name(method)}.npz'


def coverage_diagnostics(truth64: np.ndarray, obs_xy: np.ndarray,
                         radius: float = BLIND_SPOT_RADIUS) -> dict[str, float]:
    """Spatial coverage diagnostics on the 64x64 grid at coarse (r=0.08) and fine (r=0.04) scales."""
    from scipy.spatial import cKDTree

    p = bm.normalize_density(truth64, alpha=0.0).ravel()
    pts = np.asarray(obs_xy, dtype=np.float64)
    if pts.size == 0:
        return dict(mass_uncovered_r08=1.0, mass_uncovered_r04=1.0,
                    domain_uncovered_r08=1.0, domain_uncovered_r04=1.0,
                    top50_uncovered_r08=1.0)
    grid = _grid_coords(truth64.shape[0])
    dists, _ = cKDTree(pts).query(grid, workers=1)
    unc08 = dists > radius
    unc04 = dists > FINE_GAP_RADIUS

    # Top-50% high-density mass mask (sorted descending until cumulative mass >= 0.50)
    order = np.argsort(p)[::-1]
    csum = np.cumsum(p[order])
    cutoff = int(np.searchsorted(csum, 0.50, side='left')) + 1
    top_idx = order[:min(cutoff, p.size)]
    top_mass = float(p[top_idx].sum())
    top50_unc = float(p[top_idx][unc08[top_idx]].sum() / top_mass) if top_mass > 0 else 0.0
    return dict(
        mass_uncovered_r08=float(p[unc08].sum()),
        mass_uncovered_r04=float(p[unc04].sum()),
        domain_uncovered_r08=float(unc08.mean()),
        domain_uncovered_r04=float(unc04.mean()),
        top50_uncovered_r08=top50_unc,
    )


def classify_failure(stop_reason: str, rec90: bool, r_max: float,
                     mass_uncovered_r08: float, top50_uncovered_r08: float,
                     domain_uncovered_r04: float = 0.0) -> str:
    """Deterministic primary mechanism tag for a non-recovered (censored) RQ1 mission."""
    if rec90:
        return 'recovered'
    if stop_reason != 'd_max':
        return 'premature_max_rounds'
    if r_max >= 0.90:
        return 'relapse_after_hit'
    if (mass_uncovered_r08 >= BLIND_SPOT_UNCOVERED_THRESH
            or top50_uncovered_r08 >= BLIND_SPOT_UNCOVERED_THRESH
            or domain_uncovered_r04 >= FINE_DOMAIN_GAP_THRESH):
        return 'spatial_or_domain_gap'
    return 'kernel_or_detail_gap'


def _load_truth_grids(shape_set: str) -> dict[str, np.ndarray]:
    from research_2026_12 import run_blind_missions as rbm
    return {name: np.asarray(arr, dtype=np.float64) for name, arr in rbm.load_shape_set(shape_set, None, 64)}


def analyze_rq1_failures(panels: list[tuple[str, pathlib.Path, str]],
                         truth_by_panel: dict[str, dict[str, np.ndarray]] | None = None
                         ) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Audit all missions across VAL and CONF25 for failure rates and mechanisms."""
    difficulty_rows: list[dict] = []
    mechanism_rows: list[dict] = []
    detailed_failures: list[dict] = []
    all_mission_diag: list[dict] = []

    for panel_name, run_dir, shape_set in panels:
        missions = e1s.read_csv(run_dir / 'analysis' / 'missions.csv')
        rounds_raw = e1s.read_csv(run_dir / 'analysis' / 'rounds_info.csv')
        rounds_map: dict[tuple, list[dict]] = defaultdict(list)
        for rr in rounds_raw:
            rounds_map[(rr['kernel'], rr['shape'], rr['seed'], rr['method'])].append(rr)
        for v in rounds_map.values():
            v.sort(key=lambda x: int(x['round']))

        truths = truth_by_panel[panel_name] if truth_by_panel is not None else _load_truth_grids(shape_set)
        missions_root = run_dir / 'missions'

        by_km: dict[tuple[str, str], list[dict]] = defaultdict(list)
        by_ks_core: dict[tuple[str, str], list[dict]] = defaultdict(list)

        for m in missions:
            k, sh, sd, meth = m['kernel'], m['shape'], int(m['seed']), m['method']
            fam = shape_family(sh)
            rec90 = bool(m['rec90'])
            r_max = float(m['r_max'])
            r_end = float(m['r_dmax'])
            stop_reason = str(m['stop_reason'])
            rrs = rounds_map.get((k, sh, sd, meth), [])
            lens = [float(x['realized_len']) for x in rrs]
            mean_len = float(np.mean(lens)) if lens else math.nan
            min_len = float(np.min(lens)) if lens else math.nan
            r0_h = float(rrs[0]['hellinger_end']) if rrs else math.nan

            # Compute spatial coverage for all non-recovered missions AND all core-method missions
            npz_path = mission_npz_path(run_dir, k, sh, sd, meth)
            need_cov = (not rec90) or (meth in RQ1_CORE_METHODS)
            if need_cov:
                if not npz_path.is_file():
                    raise FileNotFoundError(f'missing mission archive: {npz_path}')
                with np.load(npz_path) as d:
                    obs_xy = np.asarray(d['obs_xy'], dtype=np.float64)
                    # Restrict to observations up to D = 60 for fair horizon comparison
                    obs_d = np.asarray(d['obs_cum_dist'], dtype=np.float64)
                    obs_xy = obs_xy[obs_d <= 60.0 + 1e-9]
                cov = coverage_diagnostics(truths[sh], obs_xy)
            else:
                cov = dict(mass_uncovered_r08=math.nan, mass_uncovered_r04=math.nan,
                           domain_uncovered_r08=math.nan, domain_uncovered_r04=math.nan,
                           top50_uncovered_r08=math.nan)

            cause = classify_failure(
                stop_reason, rec90, r_max,
                cov['mass_uncovered_r08'] if math.isfinite(cov['mass_uncovered_r08']) else 0.0,
                cov['top50_uncovered_r08'] if math.isfinite(cov['top50_uncovered_r08']) else 0.0,
                cov['domain_uncovered_r04'] if math.isfinite(cov['domain_uncovered_r04']) else 0.0,
            )
            h60 = float(m['H_60'])
            h_end = h60 if math.isfinite(h60) else (float(rrs[-1]['hellinger_end']) if rrs else math.nan)
            h_ref = float(m['H_ref'])
            h0 = float(m['H0'])
            r_last = r_end if math.isfinite(r_end) else (
                (h0 - h_end) / (h0 - h_ref) if (math.isfinite(h_end) and h0 > h_ref) else math.nan
            )
            diag = dict(
                panel=panel_name, kernel=k, shape=sh, family=fam, seed=sd, method=meth,
                rec90=rec90, stop_reason=stop_reason, cause_tag=cause,
                n_rounds=int(m['n_rounds']), final_cum_dist=float(m['final_cum_dist']),
                n_obs=int(m['n_obs']), mean_round_len=mean_len, min_round_len=min_len,
                H0=h0, H_ref=h_ref, H_60=h60, H_end=h_end,
                H_gap_end=h_end - h_ref if math.isfinite(h_end) else math.nan,
                r_end=r_end, r_last=r_last, r_max=r_max,
                relapse_drop=max(0.0, r_max - r_last) if math.isfinite(r_last) else 0.0,
                r0_hellinger=r0_h, r0_drop=h0 - r0_h if math.isfinite(r0_h) else math.nan,
                **cov,
            )
            all_mission_diag.append(diag)
            by_km[(k, meth)].append(diag)
            if meth in RQ1_CORE_METHODS:
                by_ks_core[(k, sh)].append(diag)

        # 1. Per-shape difficulty across core methods
        for (k, sh), items in sorted(by_ks_core.items()):
            h60_vals = [x['H_60'] for x in items if math.isfinite(x['H_60'])]
            hend_vals = [x['H_end'] for x in items if math.isfinite(x['H_end'])]
            unc_vals = [x['mass_uncovered_r08'] for x in items if math.isfinite(x['mass_uncovered_r08'])]
            dom_vals = [x['domain_uncovered_r04'] for x in items if math.isfinite(x['domain_uncovered_r04'])]
            difficulty_rows.append(dict(
                panel=panel_name, kernel=k, shape=sh, family=items[0]['family'],
                n_core_missions=len(items),
                rec90_rate=float(np.mean([x['rec90'] for x in items])),
                n_censored=int(sum(not x['rec90'] for x in items)),
                n_premature=int(sum(x['cause_tag'] == 'premature_max_rounds' for x in items)),
                n_relapse=int(sum(x['cause_tag'] == 'relapse_after_hit' for x in items)),
                n_spatial_or_domain_gap=int(sum(x['cause_tag'] == 'spatial_or_domain_gap' for x in items)),
                n_kernel_gap=int(sum(x['cause_tag'] == 'kernel_or_detail_gap' for x in items)),
                H0=items[0]['H0'], H_ref=items[0]['H_ref'],
                mean_H_60=float(np.mean(h60_vals)) if h60_vals else math.nan,
                max_H_60=float(np.max(h60_vals)) if h60_vals else math.nan,
                mean_H_end=float(np.mean(hend_vals)) if hend_vals else math.nan,
                mean_uncovered_r08=float(np.mean(unc_vals)) if unc_vals else math.nan,
                mean_domain_uncovered_r04=float(np.mean(dom_vals)) if dom_vals else math.nan,
            ))

        # 2. Failure mechanism breakdown per (panel, kernel, method)
        for (k, meth), items in sorted(by_km.items()):
            counts = Counter(x['cause_tag'] for x in items)
            n = len(items)
            cens = n - counts['recovered']
            unc_c = [x['mass_uncovered_r08'] for x in items if not x['rec90'] and math.isfinite(x['mass_uncovered_r08'])]
            dom_c = [x['domain_uncovered_r04'] for x in items if not x['rec90'] and math.isfinite(x['domain_uncovered_r04'])]
            dom_all = [x['domain_uncovered_r04'] for x in items if math.isfinite(x['domain_uncovered_r04'])]
            len_c = [x['mean_round_len'] for x in items if not x['rec90'] and math.isfinite(x['mean_round_len'])]
            mechanism_rows.append(dict(
                panel=panel_name, kernel=k, method=meth, n_missions=n,
                n_censored=cens, censored_rate=cens / n,
                n_premature=counts['premature_max_rounds'],
                n_relapse=counts['relapse_after_hit'],
                n_spatial_or_domain_gap=counts['spatial_or_domain_gap'],
                n_kernel_gap=counts['kernel_or_detail_gap'],
                med_uncovered_r08_censored=float(np.median(unc_c)) if unc_c else math.nan,
                med_domain_unc04_censored=float(np.median(dom_c)) if dom_c else math.nan,
                med_domain_unc04_all=float(np.median(dom_all)) if dom_all else math.nan,
                med_round_len_censored=float(np.median(len_c)) if len_c else math.nan,
            ))

        # 3. Detailed table: all premature stops + top worst H_gap_end per kernel among core methods
        premature = [x for x in all_mission_diag if x['panel'] == panel_name and x['cause_tag'] == 'premature_max_rounds']
        for x in sorted(premature, key=lambda r: (r['kernel'], r['shape'], r['seed'])):
            detailed_failures.append(dict(category='premature_max_rounds', **x))
        for k in e1s.KERNELS:
            core_cens = [x for x in all_mission_diag
                         if x['panel'] == panel_name and x['kernel'] == k
                         and x['method'] in RQ1_CORE_METHODS and not x['rec90']
                         and x['cause_tag'] != 'premature_max_rounds']
            core_cens.sort(key=lambda r: -(r['H_gap_end'] if math.isfinite(r['H_gap_end']) else -1.0))
            for x in core_cens[:8]:
                detailed_failures.append(dict(category=f'worst_gap_{k}', **x))

    difficulty_rows.sort(key=lambda r: (r['panel'], r['kernel'], r['rec90_rate'], -(r['mean_H_end'] if math.isfinite(r['mean_H_end']) else 0.0)))
    return difficulty_rows, mechanism_rows, detailed_failures, all_mission_diag


def select_representative_cases(all_diag: list[dict]) -> list[tuple[str, dict, dict]]:
    """Select 4 distinct, representative RQ1 failure cases paired with a strong comparator.

    Each returned item is ``(case_label, failed_diag, comparator_diag)`` sharing the exact
    same ``(panel, kernel, shape, seed)``.
    """
    index = {(d['panel'], d['kernel'], d['shape'], d['seed'], d['method']): d for d in all_diag}

    def best_comparator(d: dict, preferred: tuple[str, ...]) -> dict:
        cands = [index[(d['panel'], d['kernel'], d['shape'], d['seed'], m)]
                 for m in preferred if m != d['method']
                 and (d['panel'], d['kernel'], d['shape'], d['seed'], m) in index]
        if not cands:
            cands = [x for x in all_diag
                     if (x['panel'], x['kernel'], x['shape'], x['seed']) == (d['panel'], d['kernel'], d['shape'], d['seed'])
                     and x['method'] != d['method']]
        cands.sort(key=lambda x: (not x['rec90'], x['H_end'] if math.isfinite(x['H_end']) else 9.0))
        return cands[0]

    cases: list[tuple[str, dict, dict]] = []

    # Case 1: Premature 20-round stop on CONF25 (ak old500@0 on conf_ana_poly_complex_900011)
    c1 = [d for d in all_diag if d['panel'] == 'CONF25' and d['cause_tag'] == 'premature_max_rounds']
    if c1:
        c1.sort(key=lambda d: d['final_cum_dist'])
        pick = c1[0]
        cases.append(('1. Premature 20-round stop (short AK paths)', pick, best_comparator(pick, ('dit630@0', 'igreedy'))))

    # Case 2: Over-exploitation / fine domain gap on multimodal GMM under AK
    c2 = [d for d in all_diag if d['kernel'] == 'ak' and d['family'] == 'gmm'
          and d['cause_tag'] == 'spatial_or_domain_gap'
          and d['method'] in ('dit630+A25', 'dit630@0', 'old500@0', 'lin+A100')]
    if c2:
        c2.sort(key=lambda d: -(d['domain_uncovered_r04'] if math.isfinite(d['domain_uncovered_r04']) else -1.0))
        pick = c2[0]
        cases.append(('2. Over-exploitation / fine domain gap (AK GMM)', pick, best_comparator(pick, ('igreedy', 'dit630@0'))))

    # Case 3: Relapse after hitting r >= 0.90 under AK (late kernel refit / non-monotonicity)
    c3 = [d for d in all_diag if d['kernel'] == 'ak' and d['cause_tag'] == 'relapse_after_hit'
          and d['method'] in ('dit630+A25', 'old500+A25', 'old500@0', 'lin+A100')]
    if c3:
        c3.sort(key=lambda d: -d['relapse_drop'])
        pick = c3[0]
        cases.append(('3. Transient recovery relapse (AK refit)', pick, best_comparator(pick, ('igreedy', 'dit630@0'))))

    # Case 4: High-frequency thin glyph non-recovery under fixed RBF (kernel smoothing limit)
    c4 = [d for d in all_diag if d['kernel'] == 'rbf' and d['family'] == 'glyph'
          and d['cause_tag'] == 'kernel_or_detail_gap' and d['method'] in ('dit630@0', 'dit630+A25', 'igreedy')]
    if c4:
        c4.sort(key=lambda d: -(d['H_gap_end'] if math.isfinite(d['H_gap_end']) else -1.0))
        pick = c4[0]
        cases.append(('4. Fine-stroke smoothing gap (RBF glyph)', pick, best_comparator(pick, ('igreedy', 'old500@0', 'dit630@0'))))

    return cases


def _load_horizon_curve(run_dir: pathlib.Path, kernel: str, shape: str, seed: int, method: str) -> tuple[np.ndarray, np.ndarray]:
    """Read H(D) curve for a single mission from analysis/horizons.csv."""
    ds, hs = [], []
    with (run_dir / 'analysis' / 'horizons.csv').open(newline='', encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            if (r['kernel'] == kernel and r['shape'] == shape
                    and int(r['seed']) == seed and r['method'] == method):
                d = float(r['D'])
                h = float(r['hellinger'])
                if math.isfinite(h):
                    ds.append(d)
                    hs.append(h)
    return np.asarray(ds, dtype=np.float64), np.asarray(hs, dtype=np.float64)


def plot_rq1_failure_panel(cases: list[tuple[str, dict, dict]],
                           run_dirs: dict[str, pathlib.Path],
                           truth_by_panel: dict[str, dict[str, np.ndarray]],
                           out_png: pathlib.Path,
                           out_meta_csv: pathlib.Path) -> None:
    """Render 4x3 RQ1 failure-case diagnostic panel in strict CLAUDE.md Aesthetics."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from evaluation_full_matrix import viz

    if not cases:
        return
    nrows = len(cases)
    fig, axes = plt.subplots(nrows, 3, figsize=(11.6, 3.25 * nrows + 0.65),
                             facecolor='white', squeeze=False, layout='constrained')
    meta_rows = []

    for row_idx, (label, fail, comp) in enumerate(cases):
        rdir = run_dirs[fail['panel']]
        truth = truth_by_panel[fail['panel']][fail['shape']]
        npz_fail = mission_npz_path(rdir, fail['kernel'], fail['shape'], fail['seed'], fail['method'])
        with np.load(npz_fail) as d:
            path_xy = np.asarray(d['path_xy'], dtype=np.float64)
            obs_xy = np.asarray(d['obs_xy'], dtype=np.float64)
            obs_d = np.asarray(d['obs_cum_dist'], dtype=np.float64)
            mu_last = np.asarray(d['mu'][-1], dtype=np.float64)
            start = np.asarray(d['start'], dtype=np.float64)

        # Clip path/obs to D <= 60 if mission ran slightly past D = 60
        obs_xy = obs_xy[obs_d <= 60.0 + 1e-9]
        mu_pos = np.clip(mu_last, 0.0, None)
        if mu_pos.max() > 0:
            mu_pos = mu_pos / mu_pos.max()

        # Col 1: Ground truth density + driven path (#00C853) + observations (#444444)
        ax0 = axes[row_idx, 0]
        viz.style_axes(ax0)
        viz.draw_density(ax0, truth)
        if obs_xy.size:
            ax0.scatter(obs_xy[:, 0], obs_xy[:, 1], s=6, alpha=0.30, color='#444444', zorder=2)
        viz.draw_curve(ax0, path_xy, first=True, color='#00C853')
        ax0.scatter(start[0], start[1], s=32, color='#1A1A2E', edgecolors='white', linewidths=0.8, zorder=5)
        ax0.set_ylabel(label, fontsize=8.5, color='#1A1A2E', fontweight='bold')
        ax0.set_title(
            f"{fail['panel']} | {fail['shape']} (s{fail['seed']}, {fail['kernel'].upper()})\n"
            f"{fail['method']}: D={fail['final_cum_dist']:.1f}, {fail['n_rounds']} rds, mean L={fail['mean_round_len']:.2f}",
            fontsize=8.2, color='#1A1A2E',
        )

        # Col 2: Reconstructed final belief (clipped & normalized)
        ax1 = axes[row_idx, 1]
        viz.style_axes(ax1)
        viz.draw_density(ax1, mu_pos)
        ax1.set_title(
            f"Final belief mu (clipped, norm.)\n"
            f"H_end={fail['H_end']:.3f} vs H_ref={fail['H_ref']:.3f} (r_last={fail['r_last']:.2f}, dom04={100*fail['domain_uncovered_r04']:.1f}%)",
            fontsize=8.0, color='#555',
        )

        # Col 3: H(D) curve vs cumulative distance (failing method vs paired best comparator)
        ax2 = axes[row_idx, 2]
        ax2.set_facecolor('white')
        ax2.grid(alpha=0.2, color='#ccc')
        for sp in ax2.spines.values():
            sp.set_color('#ccc')
        d_f, h_f = _load_horizon_curve(rdir, fail['kernel'], fail['shape'], fail['seed'], fail['method'])
        d_c, h_c = _load_horizon_curve(rdir, comp['kernel'], comp['shape'], comp['seed'], comp['method'])
        h_thr90 = fail['H_ref'] + 0.10 * (fail['H0'] - fail['H_ref'])
        ax2.plot(d_f, h_f, color='#00C853', lw=2.2, alpha=0.95, label=f"{fail['method']} (fail)")
        ax2.plot(d_c, h_c, color='#1565C0', lw=2.0, alpha=0.90,
                 label=f"{comp['method']} ({'rec' if comp['rec90'] else 'cens'})")
        ax2.axhline(h_thr90, color='#555', ls='--', lw=1.0, label='r = 0.90 threshold')
        ax2.axhline(fail['H_ref'], color='#888', ls=':', lw=1.0, label='H_ref (dense)')
        ax2.set_xlim(0, 60)
        ax2.set_ylim(bottom=0.0)
        ax2.set_xlabel('Cumulative distance D', fontsize=8, color='#555')
        ax2.set_ylabel('Hellinger error H(D)', fontsize=8, color='#555')
        ax2.tick_params(labelsize=7.5, colors='#555')
        ax2.legend(fontsize=7.0, frameon=True, facecolor='white', edgecolor='#ccc', loc='upper right')
        ax2.set_title(
            f"H(D) trajectory (r_max={fail['r_max']:.2f}, drop={fail['relapse_drop']:.2f})",
            fontsize=8.2, color='#1A1A2E',
        )

        meta_rows.append(dict(
            row=row_idx + 1, case_label=label,
            panel=fail['panel'], kernel=fail['kernel'], shape=fail['shape'], family=fail['family'],
            seed=fail['seed'], failed_method=fail['method'], cause_tag=fail['cause_tag'],
            final_cum_dist=fail['final_cum_dist'], n_rounds=fail['n_rounds'],
            mean_round_len=fail['mean_round_len'], H_end=fail['H_end'], H_ref=fail['H_ref'],
            r_end=fail['r_end'], r_last=fail['r_last'], r_max=fail['r_max'],
            mass_uncovered_r08=fail['mass_uncovered_r08'],
            domain_uncovered_r04=fail['domain_uncovered_r04'],
            comparator_method=comp['method'], comparator_rec90=comp['rec90'],
            comparator_H_end=comp['H_end'], comparator_domain_unc04=comp['domain_uncovered_r04'],
        ))

    fig.suptitle(
        'RQ1 Failure-Case Diagnostics   |   Representative Non-Recovered Missions (VAL & CONF25)',
        fontsize=11.5, color='#1A1A2E',
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=155, facecolor='white')
    plt.close(fig)
    write_csv(out_meta_csv, meta_rows)


def plot_family_summary(rq1_sum: list[dict], rq2_con: list[dict], out_png: pathlib.Path) -> None:
    """Compact 2x2 overview plot: RQ1 AK RMDT90 and RQ2 Adam-100 ratio by shape family."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), facecolor='white', layout='constrained')
    colors = {'igreedy': '#1565C0', 'dit630@0': '#00C853', 'dit630+A25': '#7CB342',
              'lin+A100': '#555555', 'lawn': '#9E9E9E'}
    x = np.arange(len(FAMILIES))

    # Row 0: RQ1 AK RMDT90 across VAL (left) and CONF25 (right)
    rq1_idx = {(r['panel'], r['kernel'], r['family'], r['method']): r for r in rq1_sum}
    rq1_methods = ('igreedy', 'dit630@0', 'dit630+A25', 'lin+A100', 'lawn')
    width = 0.15
    for col_i, panel in enumerate(('VAL', 'CONF25')):
        ax = axes[0, col_i]
        ax.set_facecolor('white')
        ax.grid(axis='y', alpha=0.2, color='#ccc')
        for sp in ax.spines.values():
            sp.set_color('#ccc')
        for m_i, meth in enumerate(rq1_methods):
            offs = (m_i - 2) * width
            meds, lo_err, hi_err = [], [], []
            for fam in FAMILIES:
                r = rq1_idx.get((panel, 'ak', fam, meth))
                med = r['rmdt90_med'] if r else math.nan
                lo = r['rmdt90_lo'] if r else math.nan
                hi = r['rmdt90_hi'] if r else math.nan
                meds.append(med)
                lo_err.append(max(0.0, med - lo) if math.isfinite(med) else 0.0)
                hi_err.append(max(0.0, hi - med) if math.isfinite(med) else 0.0)
            ax.bar(x + offs, meds, width=width * 0.92, color=colors[meth], alpha=0.88, label=meth)
            ax.errorbar(x + offs, meds, yerr=[lo_err, hi_err], fmt='none', ecolor='#1A1A2E', elinewidth=0.9, capsize=2)
        fam_ns = [int(rq1_idx[(panel, 'ak', f, 'igreedy')]['n_units']) for f in FAMILIES]
        ax.set_xticks(x)
        ax.set_xticklabels([f"{FAMILY_LABELS[f]}\n(n={n})" for f, n in zip(FAMILIES, fam_ns)], fontsize=8.3, color='#1A1A2E')
        ax.set_ylim(0, 64)
        ax.set_ylabel('RMDT90 (lower = faster recovery)', fontsize=8.5, color='#555')
        ax.set_title(f'RQ1 Active Sensing (AK, {panel}) — RMDT90 by Family', fontsize=9.5, color='#1A1A2E')
        ax.tick_params(labelsize=8, colors='#555')
        if col_i == 0:
            ax.legend(fontsize=7.5, frameon=True, facecolor='white', edgecolor='#ccc', ncol=2, loc='upper left')

    # Row 1: RQ2 Adam 100 N=16 factor (dit630 vs tsp_fill and ray, E_arclen & E_param)
    rq2_idx = {(r['panel'], r['family'], r['solver'], r['pool'], r['iterations'], r['metric'], r['a'], r['b']): r
               for r in rq2_con if r['kind'] == 'refined'}
    bars = [
        ('E_arclen', 'tsp_fill', 'E_arclen vs tsp_fill', '#00C853'),
        ('E_param', 'tsp_fill', 'E_param vs tsp_fill', '#1565C0'),
        ('E_arclen', 'ray', 'E_arclen vs ray', '#7CB342'),
        ('E_param', 'ray', 'E_param vs ray', '#5C6BC0'),
    ]
    w2 = 0.18
    for col_i, panel in enumerate(('VAL', 'CONF25')):
        ax = axes[1, col_i]
        ax.set_facecolor('white')
        ax.grid(axis='y', alpha=0.2, color='#ccc')
        for sp in ax.spines.values():
            sp.set_color('#ccc')
        for b_i, (metric, base_m, lbl, col) in enumerate(bars):
            offs = (b_i - 1.5) * w2
            vals, lo_e, hi_e = [], [], []
            for fam in FAMILIES:
                r = rq2_idx.get((panel, fam, 'adam', 16, 100, metric, 'dit630', base_m))
                v = r['factor'] if r else math.nan
                lo = r['factor_lo'] if r else math.nan
                hi = r['factor_hi'] if r else math.nan
                vals.append(v)
                lo_e.append(max(0.0, v - lo) if math.isfinite(v) else 0.0)
                hi_e.append(max(0.0, hi - v) if math.isfinite(v) else 0.0)
            ax.bar(x + offs, vals, width=w2 * 0.90, color=col, alpha=0.88, label=lbl)
            ax.errorbar(x + offs, vals, yerr=[lo_e, hi_e], fmt='none', ecolor='#1A1A2E', elinewidth=0.9, capsize=2)
        ax.axhline(1.0, color='#1A1A2E', ls='--', lw=1.0)
        ax.set_yscale('log')
        ax.set_ylim(0.06, 12.0)
        ax.set_yticks([0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0])
        ax.set_yticklabels(['0.1', '0.25', '0.5', '1.0', '2.0', '5.0', '10'])
        fam_ns2 = [int(rq2_idx[(panel, f, 'adam', 16, 100, 'E_arclen', 'dit630', 'tsp_fill')]['n_units']) for f in FAMILIES]
        ax.set_xticks(x)
        ax.set_xticklabels([f"{FAMILY_LABELS[f]}\n(n={n})" for f, n in zip(FAMILIES, fam_ns2)], fontsize=8.3, color='#1A1A2E')
        ax.set_ylabel('Error factor dit630 / baseline (log scale)', fontsize=8.5, color='#555')
        ax.set_title(f'RQ2 Prior Value ({panel}, Adam 100, N=16) by Family', fontsize=9.5, color='#1A1A2E')
        ax.tick_params(labelsize=8, colors='#555')
        if col_i == 0:
            ax.legend(fontsize=7.5, frameon=True, facecolor='white', edgecolor='#ccc', ncol=2, loc='upper right')

    fig.suptitle(
        'Section 7a Exploratory Stratification by Shape Family (Medians & 95% Unit Bootstrap CIs, n=4-8/family)',
        fontsize=11.0, color='#1A1A2E',
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=155, facecolor='white')
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Section 7a shape-family stratification and RQ1 failure-case analysis.')
    p.add_argument('mode', choices=('families', 'failures', 'all'))
    p.add_argument('--runs_root', type=pathlib.Path, default=RUNS_ROOT)
    p.add_argument('--e1_val', default='e1_1_main_val')
    p.add_argument('--e1_conf', default='e1_6_conf')
    p.add_argument('--e2_val', default='e2_1_curves_val')
    p.add_argument('--e2_conf', default='e2_5_curves_conf')
    p.add_argument('--out', type=pathlib.Path, default=DEFAULT_OUT)
    p.add_argument('--n_boot', type=int, default=10_000)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    rroot = a.runs_root

    rq1_sum = rq2_con = None
    if a.mode in ('families', 'all'):
        rq1_panels = [
            ('VAL', rroot / a.e1_val, e1s.DEFAULT_DUPLICATES),
            ('CONF25', rroot / a.e1_conf, {}),
        ]
        rq2_panels = [
            ('VAL', rroot / a.e2_val, e1s.DEFAULT_DUPLICATES),
            ('CONF25', rroot / a.e2_conf, {}),
        ]
        rq1_sum, rq1_con = stratify_rq1(rq1_panels, n_boot=a.n_boot)
        rq2_sum, rq2_con = stratify_rq2(rq2_panels, n_boot=a.n_boot)
        write_csv(out / 'rq1_family_summary.csv', rq1_sum)
        write_csv(out / 'rq1_family_contrasts.csv', rq1_con)
        write_csv(out / 'rq2_family_summary.csv', rq2_sum)
        write_csv(out / 'rq2_family_contrasts.csv', rq2_con)
        plot_family_summary(rq1_sum, rq2_con, out / 'family_stratification_summary.png')
        print(f'[families] wrote RQ1 ({len(rq1_sum)} sum, {len(rq1_con)} contrasts) '
              f'and RQ2 ({len(rq2_sum)} sum, {len(rq2_con)} contrasts) to {out}')

    if a.mode in ('failures', 'all'):
        fail_panels = [
            ('VAL', rroot / a.e1_val, 'VAL'),
            ('CONF25', rroot / a.e1_conf, 'CONF25'),
        ]
        truths = {p: _load_truth_grids(ss) for p, _, ss in fail_panels}
        diff_rows, mech_rows, det_rows, all_diag = analyze_rq1_failures(fail_panels, truth_by_panel=truths)
        write_csv(out / 'rq1_shape_difficulty.csv', diff_rows)
        write_csv(out / 'rq1_failure_mechanisms.csv', mech_rows)
        write_csv(out / 'rq1_premature_and_worst.csv', det_rows)
        cases = select_representative_cases(all_diag)
        run_dirs = {p: d for p, d, _ in fail_panels}
        plot_rq1_failure_panel(cases, run_dirs, truths,
                               out / 'rq1_failure_cases.png', out / 'rq1_failure_cases_meta.csv')
        print(f'[failures] audited {len(all_diag)} missions; wrote {len(diff_rows)} shape rows, '
              f'{len(mech_rows)} mechanism rows, {len(cases)} panel cases to {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
