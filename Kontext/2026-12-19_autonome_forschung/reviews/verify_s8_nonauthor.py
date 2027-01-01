"""Independent non-author verification of S8 (constant UCB weight kappa = 1 vs schedule 3.0 -> 0.3 in RQ1, 08 §25).

CPU-only, single-threaded, pure NumPy/SciPy/stdlib (asserts neither torch nor jax is imported),
strictly read-only on all run and archive folders. Does NOT import analyze_e1_sensitivities.py,
e1_s8_supplement.py, run_blind_missions.py, or run_blind_sensitivities.py.

Usage:
    $env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    .venv/Scripts/python.exe -u Kontext/2026-12-19_autonome_forschung/reviews/verify_s8_nonauthor.py
"""
from __future__ import annotations

import ast
import collections
import csv
import json
import math
import pathlib
import sqlite3
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verify_e19_conf_nonauthor as v  # noqa: E402

assert 'torch' not in sys.modules and 'jax' not in sys.modules, 'torch/jax must not be imported'

K = v.K
REPO = v.REPO
RUNS = v.RUNS
S8_DIR = K / 'e1_sens' / 's8_kappa'

LEVELS = {'schedule': 'e1_1_main_val', 'kappa1': 'e1_s8_kappa1_val'}
METHODS = ('dit630@0', 'old500@0', 'lin+A100', 'dit630+A25', 'old500+A25', 'unet630+A25')
FIXED = ('igreedy', 'lawn')
EXTRA = {'gpmi1': 'e1_8_gpmi_val', 'tsp_ucb': 'e1_9_smc_tsp_val'}
KERNELS = ('rbf', 'ak')
MERGE = {'greek_upper_0': 'A'}

failures: list[str] = []


def check(ok: bool, msg: str) -> None:
    print(('ok    ' if ok else 'FAIL  ') + msg, flush=True)
    if not ok:
        failures.append(msg)


def read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def flatten_cfg(cfg: dict) -> dict:
    out = dict(cfg)
    for sub in ('planner', 'belief', 'sensor', 'solver', 'sensitivity_extension'):
        pl = out.pop(sub, None)
        if isinstance(pl, dict):
            for k, val in pl.items():
                out[f'{sub}.{k}'] = val
    return out


def sustained_time(xs: np.ndarray, rs: np.ndarray, thr: float, d_max: float = 60.0) -> tuple[bool, float]:
    ok = np.isfinite(rs) & (rs >= thr)
    if not ok.size or not ok[-1]:
        return False, float(d_max)
    bad = np.flatnonzero(~ok)
    idx = int(bad[-1] + 1) if bad.size else 0
    return True, float(xs[idx])


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def holm(ps: list[float]) -> list[float]:
    p = np.asarray(ps, dtype=np.float64)
    out = np.empty_like(p)
    mx = 0.0
    for rank, idx in enumerate(np.argsort(p, kind='stable')):
        mx = max(mx, min(1.0, (len(p) - rank) * float(p[idx])))
        out[idx] = mx
    return out.tolist()


def paired_units(
    a_map: dict[tuple[str, int], float],
    b_map: dict[tuple[str, int], float],
    digits: int | None = None,
) -> tuple[list[str], np.ndarray, int]:
    assert set(a_map) == set(b_map)
    by_shape: dict[str, list[float]] = collections.defaultdict(list)
    n_nan = 0
    for key in sorted(a_map):
        va, vb = a_map[key], b_map[key]
        if not (math.isfinite(va) and math.isfinite(vb)):
            n_nan += 1
            continue
        by_shape[key[0]].append(va - vb)
    by_unit: dict[str, list[float]] = collections.defaultdict(list)
    for sh in sorted(by_shape):
        by_unit[MERGE.get(sh, sh)].append(float(np.mean(by_shape[sh])))
    units = sorted(by_unit)
    vals = np.array([float(np.mean(by_unit[u])) for u in units], dtype=np.float64)
    if digits is not None:
        vals = np.round(vals, digits)
    return units, vals, n_nan


def single_units(v_map: dict[tuple[str, int], float], digits: int | None = None) -> tuple[list[str], np.ndarray, int]:
    by_shape: dict[str, list[float]] = collections.defaultdict(list)
    n_nan = 0
    for key in sorted(v_map):
        val = v_map[key]
        if not math.isfinite(val):
            n_nan += 1
            continue
        by_shape[key[0]].append(val)
    by_unit: dict[str, list[float]] = collections.defaultdict(list)
    for sh in sorted(by_shape):
        by_unit[MERGE.get(sh, sh)].append(float(np.mean(by_shape[sh])))
    units = sorted(by_unit)
    vals = np.array([float(np.mean(by_unit[u])) for u in units], dtype=np.float64)
    if digits is not None:
        vals = np.round(vals, digits)
    return units, vals, n_nan


def boot_ci(vals: np.ndarray, stat=np.median, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    reps = stat(vals[idx], axis=1)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return float(stat(vals)), float(lo), float(hi)


def wx_p(vals: np.ndarray) -> float:
    nz = vals[vals != 0.0]
    if nz.size == 0:
        return 1.0
    return float(wilcoxon(nz, alternative='two-sided', zero_method='wilcox').pvalue)


def load_val_truth_numpy() -> tuple[list[str], dict[str, np.ndarray]]:
    src = REPO / 'thesis_architecture/research_2026_12/analyze_teachers_c18_c30.py'
    fn = next(
        n for n in ast.parse(src.read_text(encoding='utf-8-sig')).body
        if isinstance(n, ast.FunctionDef) and n.name == 'pdf_on_grid_fast'
    )
    ns = {'np': np, 'math': math}
    exec(compile(ast.Module([fn], type_ignores=[]), str(src), 'exec'), ns)
    pdf = ns['pdf_on_grid_fast']
    db = REPO / 'thesis_architecture/ergodic_dataset_generator/ergodic_dataset_775.db'
    con = sqlite3.connect(f'file:{db.as_posix()}?mode=ro&immutable=1', uri=True)
    params: dict[str, str] = {}
    for sh, p in con.execute("SELECT shape_name, density_params FROM ergodic_pairs WHERE split='val' ORDER BY id"):
        params.setdefault(sh, p)
    con.close()
    shapes = list(params)[:25]
    truth64 = {}
    for sh in shapes:
        g96 = np.asarray(pdf(json.loads(params[sh]), 96), dtype=np.float64)
        g96 = g96 / g96.max()
        truth64[sh] = v.norm_density(v.resample_96_to_64(g96))
    return shapes, truth64


def main() -> int:
    print('=== INDEPENDENT NON-AUTHOR AUDIT OF S8 (CONSTANT KAPPA = 1 IN RQ1) ===', flush=True)
    base_man = json.loads((RUNS / LEVELS['schedule'] / 'manifest.json').read_text(encoding='utf-8'))
    s8_man = json.loads((RUNS / LEVELS['kappa1'] / 'manifest.json').read_text(encoding='utf-8'))
    s8_st = json.loads((RUNS / LEVELS['kappa1'] / 'status.json').read_text(encoding='utf-8'))
    href_data = json.loads((RUNS / 'e1_0_href_val' / 'h_ref.json').read_text(encoding='utf-8'))

    # 1. Manifest, status, analysis_config parity
    base_cfg = flatten_cfg(base_man['identity']['config'])
    s8_cfg = flatten_cfg(s8_man['identity']['config'])
    changed = {k: (base_cfg.get(k), s8_cfg.get(k)) for k in sorted(set(base_cfg) | set(s8_cfg)) if base_cfg.get(k) != s8_cfg.get(k)}
    shared_code_diff = {
        k for k in s8_man['identity']['code']
        if k in base_man['identity']['code'] and s8_man['identity']['code'][k] != base_man['identity']['code'][k]
    }
    print(f'  config diffs vs E1.1: {changed}', flush=True)
    expected_keys = {'kappa0', 'kappa1'}
    check(
        set(changed) == expected_keys
        and float(s8_cfg.get('kappa0')) == 1.0
        and float(s8_cfg.get('kappa1')) == 1.0
        and float(base_cfg.get('kappa0')) == 3.0
        and float(base_cfg.get('kappa1')) == 0.3
        and s8_man['identity']['checkpoints'] == base_man['identity']['checkpoints']
        and len(shared_code_diff) == 0
        and s8_man.get('resumes') == []
        and s8_st.get('complete') is True
        and s8_st.get('total') == 900
        and s8_st.get('new') == 900
        and s8_st.get('skipped_existing') == 0
        and s8_st.get('budget_hit') is False,
        f'S8 manifest/status/checkpoints/code parity ok (keys={sorted(changed)}, code_diff={sorted(shared_code_diff)}, '
        f'done={s8_st.get("new")}/{s8_st.get("total")}, min={s8_st.get("minutes"):.1f})',
    )
    acfg = json.loads((RUNS / LEVELS['kappa1'] / 'analysis/analysis_config.json').read_text(encoding='utf-8'))
    href_name = pathlib.Path(str(acfg.get('href', ''))).parent.name
    check(href_name == 'e1_0_href_val' and float(acfg.get('d_max', 0)) == 60.0,
          f'S8 analysis_config href={href_name}, d_max={acfg.get("d_max")}')

    # Rebuild VAL truth grids in pure NumPy
    shapes, truth = load_val_truth_numpy()
    prior = v.norm_density(np.zeros(4096))
    max_h0_err = max(abs(v.hellinger(prior, truth[s]) - href_data['rbf'][s]['H0']) for s in shapes)
    check(len(shapes) == 25 and max_h0_err < 1e-6, f'VAL truth grids rebuilt in pure NumPy (max |dH0|={max_h0_err:.2e})')

    # 2. Direct raw .npz audit across ALL 900 pairs (starts, noise, kappa, round 1/2 paths, on-target shares)
    bad_start = 0
    bad_noise = 0
    max_noise_diff = 0.0
    max_kap_s8_err = 0.0
    max_kap_e11_err = 0.0
    same_r1 = 0
    same_r2 = 0
    checked_pairs = 0
    expected_sched12 = np.linspace(3.0, 0.3, 12)
    on_target: dict[tuple[str, str, str, str], dict[tuple[str, int], float]] = collections.defaultdict(dict)
    all_sched_kappas = []

    for k in KERNELS:
        for m in METHODS:
            for sh in shapes:
                for sd in (0, 1, 2):
                    p_s8 = v.mission_paths(RUNS / LEVELS['kappa1'], k, sh, sd, m)[0]
                    p_e11 = v.mission_paths(RUNS / LEVELS['schedule'], k, sh, sd, m)[0]
                    with np.load(p_s8, allow_pickle=False) as zs, np.load(p_e11, allow_pickle=False) as ze:
                        if not np.array_equal(zs['start'], ze['start']):
                            bad_start += 1
                        es = zs['obs_val'] - zs['obs_clean']
                        ee = ze['obs_val'] - ze['obs_clean']
                        n = min(len(es), len(ee))
                        dn = float(np.abs(es[:n] - ee[:n]).max())
                        max_noise_diff = max(max_noise_diff, dn)
                        if dn > 1e-12:
                            bad_noise += 1
                        ks = zs['kappa']
                        ke = ze['kappa']
                        max_kap_s8_err = max(max_kap_s8_err, float(np.abs(ks - 1.0).max()))
                        exp_ke = np.array([expected_sched12[r] if r < 12 else 0.3 for r in range(len(ke))])
                        max_kap_e11_err = max(max_kap_e11_err, float(np.abs(ke - exp_ke).max()))
                        all_sched_kappas.extend(ke.tolist())
                        if np.array_equal(zs['path_xy'][zs['path_round'] == 0], ze['path_xy'][ze['path_round'] == 0]):
                            same_r1 += 1
                        if np.array_equal(zs['path_xy'][zs['path_round'] == 1], ze['path_xy'][ze['path_round'] == 1]):
                            same_r2 += 1
                        for lv, z in (('schedule', ze), ('kappa1', zs)):
                            for lo, hi in ((0, 5), (5, 20), (20, 45), (45, 60)):
                                sel = (z['obs_cum_dist'] > lo) & (z['obs_cum_dist'] <= hi)
                                on_target[(lv, k, m, f'on{lo}-{hi}')][(sh, sd)] = float(np.mean(z['obs_clean'][sel] > 0.05))
                        checked_pairs += 1

    check(
        checked_pairs == 900 and bad_start == 0 and bad_noise == 0
        and max_kap_s8_err < 1e-12 and max_kap_e11_err < 1e-12 and same_r1 == 900,
        f'raw .npz audit ALL 900 pairs: bad_start={bad_start}, bad_noise={bad_noise} (max={max_noise_diff:.2e}), '
        f'max|kappa_s8-1|={max_kap_s8_err:.2e}, max|kappa_e11-sched|={max_kap_e11_err:.2e}, same_r1={same_r1}/900, same_r2={same_r2}/900',
    )
    print(f'  schedule 12-round mean kappa = {expected_sched12.mean():.4f} (round 9 [idx 8] = {expected_sched12[8]:.4f}, round 10 [idx 9] = {expected_sched12[9]:.4f}); '
          f'actual executed mean across all E1.1 rounds = {np.mean(all_sched_kappas):.4f}', flush=True)

    # 3. Load missions.csv and horizons.csv
    parsed: dict[tuple[str, str, str], list[dict]] = collections.defaultdict(list)
    hz_by_key: dict[tuple[str, str, str, str, int], dict[float, float]] = {}
    early_missions = []
    rec90_mismatch = 0

    for lv, run_id in LEVELS.items():
        rdir = RUNS / run_id
        for r in read_csv(rdir / 'analysis/missions.csv'):
            rec = dict(
                shape=r['shape'],
                seed=int(r['seed']),
                rec90=(r['rec90'] == 'True'),
                time90=float(r['time90']),
                rec75=(r['rec75'] == 'True'),
                time75=float(r['time75']),
                H_60=float(r['H_60']),
                r_dmax=float(r['r_dmax']),
                n_rounds=int(r['n_rounds']),
                final_cum_dist=float(r['final_cum_dist']),
                n_obs=int(r['n_obs']),
                admin_censored=(r['admin_censored'] == 'True'),
            )
            if r['method'] in METHODS:
                parsed[(lv, r['kernel'], r['method'])].append(rec)
                if rec['final_cum_dist'] < 60.0 - 1e-9 or not math.isfinite(rec['H_60']):
                    early_missions.append((lv, r['kernel'], r['method'], r['shape'], int(r['seed']), rec['final_cum_dist'], rec['n_rounds']))
            elif lv == 'schedule':
                parsed[('base_all', r['kernel'], r['method'])].append(rec)
                if r['method'] in FIXED:
                    parsed[('schedule', r['kernel'], r['method'])].append(rec)
                    parsed[('kappa1', r['kernel'], r['method'])].append(rec)

        for r in read_csv(rdir / 'analysis/horizons.csv'):
            if float(r['D']) <= 60.0 + 1e-9:
                if r['method'] in METHODS:
                    hz_by_key.setdefault((lv, r['kernel'], r['method'], r['shape'], int(r['seed'])), {})[float(r['D'])] = float(r['hellinger'])
                elif lv == 'schedule' and r['method'] in FIXED:
                    hz_by_key.setdefault(('schedule', r['kernel'], r['method'], r['shape'], int(r['seed'])), {})[float(r['D'])] = float(r['hellinger'])
                    hz_by_key.setdefault(('kappa1', r['kernel'], r['method'], r['shape'], int(r['seed'])), {})[float(r['D'])] = float(r['hellinger'])

    # Load EXTRA baselines (gpmi1, tsp_ucb)
    for m_ex, run_id in EXTRA.items():
        rdir = RUNS / run_id
        for r in read_csv(rdir / 'analysis/missions.csv'):
            if r['method'] == m_ex:
                rec = dict(
                    shape=r['shape'],
                    seed=int(r['seed']),
                    rec90=(r['rec90'] == 'True'),
                    time90=float(r['time90']),
                    rec75=(r['rec75'] == 'True'),
                    time75=float(r['time75']),
                    H_60=float(r['H_60']),
                    r_dmax=float(r['r_dmax']),
                    n_rounds=int(r['n_rounds']),
                    final_cum_dist=float(r['final_cum_dist']),
                    n_obs=int(r['n_obs']),
                    admin_censored=(r['admin_censored'] == 'True'),
                )
                parsed[('schedule', r['kernel'], m_ex)].append(rec)
                parsed[('kappa1', r['kernel'], m_ex)].append(rec)
        for r in read_csv(rdir / 'analysis/horizons.csv'):
            if r['method'] == m_ex and float(r['D']) <= 60.0 + 1e-9:
                hz_by_key.setdefault(('schedule', r['kernel'], m_ex, r['shape'], int(r['seed'])), {})[float(r['D'])] = float(r['hellinger'])
                hz_by_key.setdefault(('kappa1', r['kernel'], m_ex, r['shape'], int(r['seed'])), {})[float(r['D'])] = float(r['hellinger'])

    for lv in LEVELS:
        for k in KERNELS:
            for m in METHODS:
                for r in parsed[(lv, k, m)]:
                    h60 = hz_by_key[(lv, k, m, r['shape'], r['seed'])].get(60.0, float('nan'))
                    h0, href = href_data[k][r['shape']]['H0'], href_data[k][r['shape']]['H_ref']
                    r60 = (h0 - h60) / (h0 - href)
                    if bool(math.isfinite(r60) and r60 >= 0.90) != r['rec90']:
                        rec90_mismatch += 1
    check(rec90_mismatch == 0, f'rec90 matches (r(60) >= 0.90) across all 1,800 missions (mismatches={rec90_mismatch})')

    print(f'Early-ended missions across all 1,800 S8+E1.1 missions: {len(early_missions)}', flush=True)
    for lv, k, m, sh, sd, fcd, nr in early_missions:
        with np.load(v.mission_paths(RUNS / LEVELS[lv], k, sh, sd, m)[0], allow_pickle=False) as z:
            cd_last = float(z['cum_dist'][-1])
            n_r = len(z['cum_dist'])
            h_cur = v.own_hell_curve(z, k, truth[sh])
            h0, href = href_data[k][sh]['H0'], href_data[k][sh]['H_ref']
            fin = np.flatnonzero(np.isfinite(h_cur))
            last_d = int(fin[-1])
            last_r = (h0 - h_cur[last_d]) / (h0 - href)
            print(f'  early: {lv:8s} {k} {m} {sh} s{sd}: npz_D={cd_last:.4f} (csv={fcd:.4f}), rounds={n_r}/20, last_D={last_d}, r(last_D)={last_r:.4f}', flush=True)
    check(len(early_missions) == 3, f'exactly 3 early-ended missions (2 in E1.1, 1 in S8): found {len(early_missions)}')

    # 4. Reproduce sens_summary.csv (40 rows)
    def summarize(ms: list[dict]) -> dict:
        ev90 = np.array([m['rec90'] for m in ms], dtype=bool)
        tt90 = np.array([min(m['time90'], 60.0) if m['rec90'] else 60.0 for m in ms], dtype=float)
        tt75 = np.array([min(m['time75'], 60.0) if m['rec75'] else 60.0 for m in ms], dtype=float)
        lo90, hi90 = wilson_ci(int(ev90.sum()), int(ev90.size))
        h60 = [m['H_60'] for m in ms if math.isfinite(m['H_60'])]
        rdm = [m['r_dmax'] for m in ms if math.isfinite(m['r_dmax'])]
        return dict(
            n_missions=len(ms),
            p_rec90=float(ev90.mean()),
            p_rec90_lo=lo90,
            p_rec90_hi=hi90,
            rmdt90=float(tt90.mean()),
            rmdt75=float(tt75.mean()),
            median_H_60=float(np.median(h60)),
            n_H_60_finite=len(h60),
            median_r_dmax=float(np.median(rdm)),
            median_rounds=float(np.median([m['n_rounds'] for m in ms])),
            median_len_per_round=float(np.median([m['final_cum_dist'] / max(1, m['n_rounds']) for m in ms])),
            median_n_obs=float(np.median([m['n_obs'] for m in ms])),
            n_admin_censored=sum(1 for m in ms if m['admin_censored']),
        )

    stored_sum = read_csv(S8_DIR / 'sens_summary.csv')
    max_sum_err = 0.0
    for row in stored_sum:
        if row['level'] == 'E1.1':
            ms = parsed[('schedule', row['kernel'], row['method'])] or parsed[('base_all', row['kernel'], row['method'])]
        else:
            ms = parsed[('kappa1', row['kernel'], row['method'])]
        got = summarize(ms)
        for col in ('p_rec90', 'p_rec90_lo', 'p_rec90_hi', 'rmdt90', 'rmdt75', 'median_H_60', 'median_r_dmax',
                    'median_rounds', 'median_len_per_round', 'median_n_obs'):
            max_sum_err = max(max_sum_err, abs(got[col] - float(row[col])))
        assert got['n_missions'] == int(row['n_missions']) and got['n_H_60_finite'] == int(row['n_H_60_finite'])
        assert got['n_admin_censored'] == int(row['n_admin_censored'])
    check(len(stored_sum) == 40 and max_sum_err < 1e-12, f'sens_summary.csv (40 rows) reproduced: max |d|={max_sum_err:.2e}')

    def metric_map(lv: str, k: str, m: str, metric: str) -> dict[tuple[str, int], float]:
        out = {}
        for r in parsed[(lv, k, m)]:
            if metric == 'rmdt90':
                val = min(r['time90'], 60.0) if r['rec90'] else 60.0
            elif metric == 'rmdt75':
                val = min(r['time75'], 60.0) if r['rec75'] else 60.0
            elif metric == 'H_60':
                val = r['H_60']
            elif metric == 'rec90':
                val = 1.0 if r['rec90'] else 0.0
            elif metric.startswith('H_'):
                D = float(metric[2:])
                val = hz_by_key[(lv, k, m, r['shape'], r['seed'])].get(D, float('nan'))
            else:
                raise ValueError(metric)
            out[(r['shape'], r['seed'])] = val
        return out

    # 5. Reproduce sens_within_method.csv (24 rows) + tie-split audit + no-NaN-rule check
    stored_within = read_csv(S8_DIR / 'sens_within_method.csv')
    max_w_err = 0.0
    tie_splits_within = []
    for metric in ('rmdt90', 'H_60'):
        rows_m = [r for r in stored_within if r['metric'] == metric]
        ps_raw, ps_rnd, ps_no_rule = [], [], []
        for r in rows_m:
            _, d_raw, n_nan = paired_units(metric_map('kappa1', r['kernel'], r['method'], metric),
                                           metric_map('schedule', r['kernel'], r['method'], metric), digits=None)
            _, d_rnd, _ = paired_units(metric_map('kappa1', r['kernel'], r['method'], metric),
                                       metric_map('schedule', r['kernel'], r['method'], metric), digits=12)
            med, lo, hi = boot_ci(d_raw, np.median, 10_000, seed=0)
            p_raw = wx_p(d_raw)
            p_rnd = wx_p(d_rnd)
            if abs(p_raw - p_rnd) > 1e-9:
                tie_splits_within.append((metric, r['kernel'], r['method'], p_raw, p_rnd))
            assert n_nan == int(r['n_dropped_nan']) and len(d_raw) == int(r['n_units'])
            frac_imp = float(np.mean(d_raw < 0) + 0.5 * np.mean(d_raw == 0))
            max_w_err = max(
                max_w_err,
                abs(med - float(r['median_delta'])),
                abs(lo - float(r['ci_lo'])),
                abs(hi - float(r['ci_hi'])),
                abs(p_raw - float(r['wilcoxon_p'])),
                abs(frac_imp - float(r['frac_improved'])),
            )
            ps_raw.append(1.0 if n_nan else p_raw)
            ps_rnd.append(1.0 if n_nan else p_rnd)
            ps_no_rule.append(p_raw)
        h_raw = holm(ps_raw)
        h_rnd = holm(ps_rnd)
        h_no_rule = holm(ps_no_rule)
        for hr, hrnd, hnr, r in zip(h_raw, h_rnd, h_no_rule, rows_m):
            max_w_err = max(max_w_err, abs(hr - float(r['wilcoxon_p_holm'])))
            assert (hr < 0.05) == (hrnd < 0.05) == (hnr < 0.05)
        print(f'  within {metric}: min p_holm={min(h_raw):.6f}, min p_holm(rounded)={min(h_rnd):.6f}, min p_holm(no NaN rule)={min(h_no_rule):.6f}', flush=True)
    check(len(stored_within) == 24 and max_w_err < 1e-12, f'sens_within_method.csv (24 rows incl. CIs & Holm) reproduced: max |d|={max_w_err:.2e}')
    print(f'Float-noise tie splits in sens_within_method (24 rows): {tie_splits_within}', flush=True)

    # 6. Reproduce sens_contrast_stability.csv (16 rows) + tie-split audit
    stored_stab = read_csv(S8_DIR / 'sens_contrast_stability.csv')
    max_s_err = 0.0
    tie_splits_stab = []
    n_same_sign = 0
    max_p_stab = 0.0
    for r in stored_stab:
        _, d_raw, n_nan = paired_units(metric_map('kappa1', r['kernel'], r['method_a'], r['metric']),
                                       metric_map('kappa1', r['kernel'], r['method_b'], r['metric']), digits=None)
        _, d_rnd, _ = paired_units(metric_map('kappa1', r['kernel'], r['method_a'], r['metric']),
                                   metric_map('kappa1', r['kernel'], r['method_b'], r['metric']), digits=12)
        med, lo, hi = boot_ci(d_raw, np.median, 10_000, seed=0)
        p_raw = wx_p(d_raw)
        p_rnd = wx_p(d_rnd)
        max_p_stab = max(max_p_stab, p_raw)
        if abs(p_raw - p_rnd) > 1e-9:
            tie_splits_stab.append((r['metric'], r['kernel'], r['method_a'], r['method_b'], p_raw, p_rnd))
        _, bd, _ = paired_units(metric_map('schedule', r['kernel'], r['method_a'], r['metric']),
                                metric_map('schedule', r['kernel'], r['method_b'], r['metric']), digits=None)
        bmed = float(np.median(bd))
        same = (bmed != 0.0) and (med != 0.0) and ((bmed > 0) == (med > 0))
        if same:
            n_same_sign += 1
        assert same == (r['same_sign_as_base'] == 'True') and n_nan == int(r['n_dropped_nan'])
        exp_bs = 'base_invariant' if r['method_b'] in FIXED else 'same_run'
        assert r['b_source'] == exp_bs
        max_s_err = max(
            max_s_err,
            abs(med - float(r['median_diff'])),
            abs(lo - float(r['ci_lo'])),
            abs(hi - float(r['ci_hi'])),
            abs(p_raw - float(r['wilcoxon_p'])),
            abs(bmed - float(r['base_median_diff'])),
        )
    check(len(stored_stab) == 16 and max_s_err < 1e-12, f'sens_contrast_stability.csv (16 rows incl. CIs & p) reproduced: max |d|={max_s_err:.2e}')
    check(n_same_sign == 16 and abs(max_p_stab - 0.002088092944569853) < 1e-12,
          f'16/16 same sign as E1.1, max uncorrected p={max_p_stab:.6f} (0.0021)')
    print(f'Float-noise tie splits in sens_contrast_stability (16 rows): {tie_splits_stab}', flush=True)

    # 7. Direct raw .npz GP-posterior replay (bypassing horizons.csv / missions.csv!)
    print('\n--- Direct raw .npz GP-posterior replay (450 full RBF missions + 32 stratified AK missions) ---', flush=True)
    v.RBF_LS = 0.08
    raw_cache: dict[tuple[str, str, str, str, int], tuple[np.ndarray, float]] = {}

    def replay_arm(lv: str, k: str, m: str, shape_list=None, seed_list=(0, 1, 2)):
        out = {}
        max_dh = 0.0
        shs = shapes if shape_list is None else shape_list
        for sh in shs:
            h0, href = href_data[k][sh]['H0'], href_data[k][sh]['H_ref']
            for sd in seed_list:
                key = (lv, k, m, sh, sd)
                if key not in raw_cache:
                    npz_p = v.mission_paths(RUNS / LEVELS[lv], k, sh, sd, m)[0]
                    with np.load(npz_p, allow_pickle=False) as z:
                        h_cur = v.own_hell_curve(z, k, truth[sh])
                    r_cur = (h0 - h_cur) / (h0 - href)
                    _, t90 = sustained_time(np.arange(61, dtype=float), r_cur, 0.90, 60.0)
                    raw_cache[key] = (h_cur, t90)
                h_cur, t90 = raw_cache[key]
                stored_hz = hz_by_key[(lv, k, m, sh, sd)]
                for D in range(61):
                    if math.isfinite(h_cur[D]):
                        max_dh = max(max_dh, abs(h_cur[D] - stored_hz[float(D)]))
                out[(sh, sd)] = (t90, float(h_cur[60]))
        print(f'  raw .npz GP replay {lv:8s} {k} {m:10s}: {len(out)} missions, max |dH(0..60)| = {max_dh:.2e}', flush=True)
        check(max_dh < 1e-6, f'raw .npz replay {lv} {k} {m} ({len(out)} missions) matches horizons.csv (<1e-6)')
        return out

    # Both Holm-significant RBF H(60) shifts + RBF dit630@0 (450 missions total!)
    for m_sig in ('dit630+A25', 'old500+A25', 'dit630@0'):
        ra = replay_arm('kappa1', 'rbf', m_sig)
        rb = replay_arm('schedule', 'rbf', m_sig)
        _, d_t, _ = paired_units({k: x[0] for k, x in ra.items()}, {k: x[0] for k, x in rb.items()})
        _, d_h, _ = paired_units({k: x[1] for k, x in ra.items()}, {k: x[1] for k, x in rb.items()})
        st_t = next(r for r in stored_within if (r['kernel'], r['metric'], r['method']) == ('rbf', 'rmdt90', m_sig))
        st_h = next(r for r in stored_within if (r['kernel'], r['metric'], r['method']) == ('rbf', 'H_60', m_sig))
        check(abs(float(np.median(d_t)) - float(st_t['median_delta'])) < 1e-12 and abs(wx_p(d_t) - float(st_t['wilcoxon_p'])) < 1e-12,
              f'RAW .npz full shift RBF {m_sig} RMDT90={np.median(d_t):+.4f} p={wx_p(d_t):.4e}')
        check(abs(float(np.median(d_h)) - float(st_h['median_delta'])) < 1e-7 and abs(wx_p(d_h) - float(st_h['wilcoxon_p'])) < 1e-7,
              f'RAW .npz full shift RBF {m_sig} H(60)={np.median(d_h):+.5f} p={wx_p(d_h):.4e}')

    # Stratified AK raw .npz replay (4 families x 4 methods x 2 levels = 32 missions)
    ak_shapes = ['A', 'rand_gmm_complex_10', 'rand_ana_poly_complex_30', 'organic_30']
    for lv in ('kappa1', 'schedule'):
        for m in ('dit630@0', 'old500@0', 'dit630+A25', 'lin+A100'):
            replay_arm(lv, 'ak', m, shape_list=ak_shapes, seed_list=(0,))

    # 8. Audit Table 25.2 (all 12 rows x 10 numbers = 120 numeric entries!)
    print('\n--- Table 25.2 audit (24-density mean RMDT90 / median H60 + paired shifts) ---', flush=True)
    expected_25_2 = {
        ('rbf', 'dit630@0'):    ((51.6, 0.208), (53.9, 0.217), (0.00, 0.00, 4.33),  (0.007, 0.001, 0.010)),
        ('rbf', 'old500@0'):    ((49.9, 0.212), (52.4, 0.215), (1.83, -1.33, 6.00), (0.000, -0.005, 0.007)),
        ('rbf', 'lin+A100'):    ((57.4, 0.236), (58.8, 0.240), (0.00, 0.00, 0.67),  (0.002, -0.003, 0.009)),
        ('rbf', 'dit630+A25'):  ((58.4, 0.231), (59.4, 0.243), (0.00, 0.00, 0.00),  (0.014, 0.004, 0.017)),
        ('rbf', 'old500+A25'):  ((58.9, 0.231), (58.6, 0.246), (0.00, 0.00, 0.00),  (0.014, 0.002, 0.018)),
        ('rbf', 'unet630+A25'): ((58.9, 0.237), (59.3, 0.241), (0.00, 0.00, 0.00),  (0.007, -0.005, 0.013)),
        ('ak',  'dit630@0'):    ((37.4, 0.133), (38.4, 0.142), (0.50, -2.00, 2.33), (0.003, 0.000, 0.006)),
        ('ak',  'old500@0'):    ((39.9, 0.147), (41.3, 0.143), (2.17, -0.67, 4.00), (0.002, -0.005, 0.005)),
        ('ak',  'lin+A100'):    ((45.3, 0.154), (47.2, 0.157), (1.33, -2.33, 4.00), (-0.001, -0.004, 0.007)),
        ('ak',  'dit630+A25'):  ((45.3, 0.148), (45.7, 0.154), (0.17, -1.67, 3.33), (0.003, -0.002, 0.008)),
        ('ak',  'old500+A25'):  ((47.1, 0.146), (47.8, 0.154), (0.33, -2.67, 1.33), (0.006, -0.004, 0.007)),
        ('ak',  'unet630+A25'): ((46.1, 0.147), (47.0, 0.150), (0.00, -3.00, 3.33), (0.000, -0.006, 0.007)),
    }
    bad_25_2 = []
    rec_info = []
    for (k, m), (exp_b, exp_k, exp_dt, exp_dh) in expected_25_2.items():
        _, ub_t, _ = single_units(metric_map('schedule', k, m, 'rmdt90'))
        _, ub_h, _ = single_units(metric_map('schedule', k, m, 'H_60'))
        _, uk_t, _ = single_units(metric_map('kappa1', k, m, 'rmdt90'))
        _, uk_h, _ = single_units(metric_map('kappa1', k, m, 'H_60'))
        _, ub_rec, _ = single_units(metric_map('schedule', k, m, 'rec90'))
        _, uk_rec, _ = single_units(metric_map('kappa1', k, m, 'rec90'))
        _, d_t, _ = paired_units(metric_map('kappa1', k, m, 'rmdt90'), metric_map('schedule', k, m, 'rmdt90'))
        _, d_h, _ = paired_units(metric_map('kappa1', k, m, 'H_60'), metric_map('schedule', k, m, 'H_60'))
        gt = tuple(round(x, 2) for x in boot_ci(d_t, np.median, 10_000, seed=0))
        gh = tuple(round(x, 3) for x in boot_ci(d_h, np.median, 10_000, seed=0))
        got_b = (float(ub_t.mean()), float(np.median(ub_h)))
        got_k = (float(uk_t.mean()), float(np.median(uk_h)))
        ok_b = abs(got_b[0] - exp_b[0]) <= 0.05 + 1e-12 and abs(got_b[1] - exp_b[1]) <= 0.0005 + 1e-12
        ok_k = abs(got_k[0] - exp_k[0]) <= 0.05 + 1e-12 and abs(got_k[1] - exp_k[1]) <= 0.0005 + 1e-12
        if not (ok_b and ok_k and gt == exp_dt and gh == exp_dh):
            bad_25_2.append((k, m, got_b, exp_b, got_k, exp_k, gt, exp_dt, gh, exp_dh))
        rec_info.append((k, m, ub_rec.mean(), uk_rec.mean()))
    check(len(bad_25_2) == 0, f'Table 25.2 all 120 numeric cells match 24-density stats within rounding (mismatches={bad_25_2})')
    for k, m, rb, rk in rec_info:
        print(f'  rec90 (24-density) {k:3s} {m:11s}: {rb*100:.2f}% -> {rk*100:.2f}% (d={(rk-rb)*100:+.2f}pp)', flush=True)

    # 9. Audit Table 25.3 (all 8 rows x 2 columns = 48 numbers)
    expected_25_3 = {
        ('rbf', 'dit630+A25', 'igreedy'): ((6.83, 1.67, 9.08), (7.00, 1.67, 12.33)),
        ('rbf', 'dit630@0', 'dit630+A25'): ((-5.25, -10.33, -2.00), (-4.42, -8.00, 0.00)),
        ('rbf', 'dit630@0', 'lawn'): ((-7.50, -11.00, -2.33), (-4.00, -8.00, 0.00)),
        ('rbf', 'dit630@0', 'lin+A100'): ((-3.67, -7.67, 0.00), (-4.33, -7.00, 0.00)),
        ('ak', 'dit630+A25', 'igreedy'): ((10.17, 7.00, 18.33), (9.67, 7.67, 20.00)),
        ('ak', 'dit630@0', 'dit630+A25'): ((-7.50, -9.67, -4.67), (-6.50, -10.33, -4.00)),
        ('ak', 'dit630@0', 'lawn'): ((-10.17, -14.00, -5.00), (-10.50, -13.00, -4.33)),
        ('ak', 'dit630@0', 'lin+A100'): ((-5.67, -10.00, -2.83), (-7.33, -11.00, -6.00)),
    }
    bad_25_3 = []
    for (k, a, b), (exp_b, exp_k) in expected_25_3.items():
        _, db, _ = paired_units(metric_map('schedule', k, a, 'rmdt90'), metric_map('schedule', k, b, 'rmdt90'))
        _, dk, _ = paired_units(metric_map('kappa1', k, a, 'rmdt90'), metric_map('kappa1', k, b, 'rmdt90'))
        gb = tuple(round(x, 2) for x in boot_ci(db, np.median, 10_000, seed=0))
        gk = tuple(round(x, 2) for x in boot_ci(dk, np.median, 10_000, seed=0))
        if gb != exp_b or gk != exp_k:
            bad_25_3.append((k, a, b, gb, exp_b, gk, exp_k))
    check(len(bad_25_3) == 0, f'Table 25.3 all 48 numeric cells match (mismatches={bad_25_3})')

    # 10. Exhaustive §25.4 audit
    print('\n--- Section 25.4 audit: on-target shares, ALL horizons D=1..60, contrasts vs gpmi1/igreedy/tsp_ucb ---', flush=True)
    for w in ('on5-20', 'on20-45', 'on45-60'):
        meds, ps = [], []
        for k in KERNELS:
            for m in METHODS:
                _, d, _ = paired_units(on_target[('kappa1', k, m, w)], on_target[('schedule', k, m, w)], digits=12)
                med = float(np.median(d))
                p = wx_p(d)
                meds.append((med, k, m, p))
                ps.append(p)
        lo_m = min(meds, key=lambda x: x[0])
        hi_m = max(meds, key=lambda x: x[0])
        print(f'  {w}: min={lo_m[0]*100:+.2f}pp ({lo_m[1]} {lo_m[2]} p={lo_m[3]:.2e}), '
              f'max={hi_m[0]*100:+.2f}pp ({hi_m[1]} {hi_m[2]} p={hi_m[3]:.2e}), max_p={max(ps):.2e}', flush=True)

    # RBF D=30..60 and specifically D=45
    print('  RBF shifts at D=30, 45, 60 (all 6 methods):', flush=True)
    for m in METHODS:
        parts = []
        for D in (30, 45, 60):
            _, d, _ = paired_units(metric_map('kappa1', 'rbf', m, f'H_{D}'), metric_map('schedule', 'rbf', m, f'H_{D}'), digits=12)
            med, lo, hi = boot_ci(d, np.median, 10_000, seed=0)
            parts.append(f'D={D}: {med:+.4f} [{lo:+.4f};{hi:+.4f}] p={wx_p(d):.3g}')
        print(f'    rbf {m:11s} | ' + ' | '.join(parts), flush=True)

    # Check RBF lin+A100 across ALL D=1..60 for any p < 0.05
    lin_rbf_sig = []
    for D in range(1, 61):
        _, d, _ = paired_units(metric_map('kappa1', 'rbf', 'lin+A100', f'H_{D}'), metric_map('schedule', 'rbf', 'lin+A100', f'H_{D}'), digits=12)
        p = wx_p(d)
        if p < 0.05:
            lin_rbf_sig.append((D, float(np.median(d)), p))
    print(f'  RBF lin+A100 horizons with p < 0.05 (D=1..60): {lin_rbf_sig}', flush=True)

    # Check ALL AK shifts across ALL D=1..60 for any p < 0.05
    print('  AK horizons with p < 0.05 across all 6 methods (D=1..60):', flush=True)
    for m in METHODS:
        hits = []
        for D in range(1, 61):
            _, d, _ = paired_units(metric_map('kappa1', 'ak', m, f'H_{D}'), metric_map('schedule', 'ak', m, f'H_{D}'), digits=12)
            p = wx_p(d)
            if p < 0.05:
                hits.append((D, round(float(np.median(d)), 4), round(p, 4)))
        print(f'    ak {m:11s}: {len(hits)} hits -> {hits[:8]}' + (' ...' if len(hits) > 8 else ''), flush=True)
        for D in (10, 20, 30, 45, 60):
            _, d, _ = paired_units(metric_map('kappa1', 'ak', m, f'H_{D}'), metric_map('schedule', 'ak', m, f'H_{D}'), digits=12)
            if m == 'old500@0' and D in (20, 45):
                print(f'      ak old500@0 D={D}: med={np.median(d):+.4f} p={wx_p(d):.4f}', flush=True)

    # Contrasts of raw networks vs gpmi1, igreedy, tsp_ucb
    print('\n--- Raw networks vs gpmi1 / igreedy / tsp_ucb (schedule vs kappa1) ---', flush=True)
    for k in KERNELS:
        for base in ('gpmi1', 'igreedy', 'tsp_ucb'):
            for net in ('dit630@0', 'old500@0'):
                parts = []
                for lv in ('schedule', 'kappa1'):
                    _, d, _ = paired_units(metric_map(lv, k, net, 'rmdt90'), metric_map(lv, k, base, 'rmdt90'), digits=12)
                    med, lo, hi = boot_ci(d, np.median, 10_000, seed=0)
                    parts.append(f'{lv}: {med:+.2f} [{lo:+.2f}; {hi:+.2f}] p={wx_p(d):.3g}')
                print(f'  {k:3s} {net} - {base:7s} RMDT90 | ' + ' | '.join(parts), flush=True)

    print(f'\n=== SUMMARY: {len(failures)} failures ===', flush=True)
    for f in failures:
        print('  FAILURE:', f, flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
