"""Independent non-author verification of S6 (starts drawn from the true density in RQ1, 08_rq1_e1_1.md section 24).

CPU-only, single-threaded, pure NumPy/SciPy/stdlib (asserts neither torch nor jax is imported),
strictly read-only on all run and archive folders. Does NOT import analyze_e1_sensitivities.py,
e1_s6_supplement.py, run_blind_missions.py, or run_blind_sensitivities.py.

Usage:
    $env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    .venv/Scripts/python.exe -u Kontext/2026-12-19_autonome_forschung/reviews/verify_s6_nonauthor.py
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
S6_DIR = K / 'e1_sens' / 's6_start'

LEVELS = {'blind': 'e1_1_main_val', 'truth': 'e1_s6_truthstart_val'}
METHODS = ('igreedy', 'dit630@0', 'old500@0', 'lin+A100', 'dit630+A25', 'old500+A25', 'unet630+A25', 'lawn')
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


def load_val_truth_numpy() -> tuple[list[str], dict[str, np.ndarray], dict[str, np.ndarray]]:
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
    truth96_max1 = {}
    for sh in shapes:
        g96 = np.asarray(pdf(json.loads(params[sh]), 96), dtype=np.float64)
        g96 = g96 / g96.max()
        truth96_max1[sh] = g96
        truth64[sh] = v.norm_density(v.resample_96_to_64(g96))
    return shapes, truth64, truth96_max1


def main() -> int:
    print('=== INDEPENDENT NON-AUTHOR AUDIT OF S6 (TRUTH-CONDITIONED START IN RQ1) ===', flush=True)
    base_man = json.loads((RUNS / LEVELS['blind'] / 'manifest.json').read_text(encoding='utf-8'))
    s6_man = json.loads((RUNS / LEVELS['truth'] / 'manifest.json').read_text(encoding='utf-8'))
    s6_st = json.loads((RUNS / LEVELS['truth'] / 'status.json').read_text(encoding='utf-8'))
    href_data = json.loads((RUNS / 'e1_0_href_val' / 'h_ref.json').read_text(encoding='utf-8'))

    # 1. Manifest, status, analysis_config parity
    base_cfg = flatten_cfg(base_man['identity']['config'])
    s6_cfg = flatten_cfg(s6_man['identity']['config'])
    changed = {k for k in set(base_cfg) | set(s6_cfg) if base_cfg.get(k) != s6_cfg.get(k)}
    shared_code_diff = {
        k for k in s6_man['identity']['code']
        if k in base_man['identity']['code'] and s6_man['identity']['code'][k] != base_man['identity']['code'][k]
    }
    expected_changed = {'sensitivity_extension.lengthscale', 'sensitivity_extension.start_mode', 'sensitivity_extension.version'}
    check(
        changed == expected_changed
        and s6_cfg['sensitivity_extension.start_mode'] == 'truth'
        and float(s6_cfg['sensitivity_extension.lengthscale']) == 0.08
        and s6_man['identity']['checkpoints'] == base_man['identity']['checkpoints']
        and len(shared_code_diff) == 0
        and s6_man.get('resumes') == []
        and s6_st.get('complete') is True
        and s6_st.get('total') == 1200
        and s6_st.get('new') == 1200
        and s6_st.get('skipped_existing') == 0
        and s6_st.get('budget_hit') is False,
        f'S6 manifest/status/checkpoints/code parity ok (changed={sorted(changed)}, code_diff={sorted(shared_code_diff)}, '
        f'done={s6_st.get("new")}/{s6_st.get("total")}, min={s6_st.get("minutes"):.1f})',
    )
    acfg = json.loads((RUNS / LEVELS['truth'] / 'analysis/analysis_config.json').read_text(encoding='utf-8'))
    href_name = pathlib.Path(str(acfg.get('href', ''))).parent.name
    check(href_name == 'e1_0_href_val' and float(acfg.get('d_max', 0)) == 60.0,
          f'S6 analysis_config href={href_name}, d_max={acfg.get("d_max")}')

    # Rebuild VAL truth grids in pure NumPy
    shapes, truth, truth96 = load_val_truth_numpy()
    prior = v.norm_density(np.zeros(4096))
    max_h0_err = max(abs(v.hellinger(prior, truth[s]) - href_data['rbf'][s]['H0']) for s in shapes)
    check(len(shapes) == 25 and max_h0_err < 1e-6, f'VAL truth grids rebuilt in pure NumPy (max |dH0|={max_h0_err:.2e})')

    # 2. Direct raw .npz audit of starts, first observations, and noise across ALL 1,200 pairs
    bad_start_method = 0
    bad_start_kernel = 0
    bad_noise = 0
    max_noise_diff = 0.0
    checked_pairs = 0
    starts_by_lv: dict[tuple[str, str, int], np.ndarray] = {}
    c0_by_lv_method: dict[tuple[str, str], list[float]] = collections.defaultdict(list)
    s6_oob_box = 0
    s6_oob_dom = 0

    for sh in shapes:
        for sd in (0, 1, 2):
            for lv, run_id in LEVELS.items():
                st_ref = None
                for k in KERNELS:
                    st_k = None
                    for m in METHODS:
                        with np.load(v.mission_paths(RUNS / run_id, k, sh, sd, m)[0], allow_pickle=False) as z:
                            st = z['start'].copy()
                            c0 = float(z['obs_clean'][0])
                            if k == 'rbf':
                                c0_by_lv_method[(lv, m)].append(c0)
                            if st_k is None:
                                st_k = st
                            elif not np.array_equal(st, st_k):
                                bad_start_method += 1
                            if lv == 'truth':
                                with np.load(v.mission_paths(RUNS / LEVELS['blind'], k, sh, sd, m)[0], allow_pickle=False) as zb:
                                    eps_t = z['obs_val'] - z['obs_clean']
                                    eps_b = zb['obs_val'] - zb['obs_clean']
                                    n = min(len(eps_t), len(eps_b))
                                    d_eps = float(np.abs(eps_t[:n] - eps_b[:n]).max())
                                    max_noise_diff = max(max_noise_diff, d_eps)
                                    if d_eps > 1e-12:
                                        bad_noise += 1
                                    checked_pairs += 1
                    if st_ref is None:
                        st_ref = st_k
                    elif not np.array_equal(st_k, st_ref):
                        bad_start_kernel += 1
                starts_by_lv[(lv, sh, sd)] = st_ref
                if lv == 'truth':
                    if np.any((st_ref < 0.0) | (st_ref > 1.0)):
                        s6_oob_dom += 1
                    if np.any((st_ref < 0.1) | (st_ref > 0.9)):
                        s6_oob_box += 1

    check(
        bad_start_method == 0 and bad_start_kernel == 0 and bad_noise == 0 and checked_pairs == 1200,
        f'raw .npz audit ALL 1,200 pairs: shared start across 8 methods & 2 kernels (bad_m={bad_start_method}, bad_k={bad_start_kernel}), '
        f'obs-index noise bit-identical (bad_noise={bad_noise}, max_d={max_noise_diff:.2e})',
    )
    dists = np.array([np.linalg.norm(starts_by_lv[('truth', sh, sd)] - starts_by_lv[('blind', sh, sd)])
                      for sh in shapes for sd in (0, 1, 2)])
    c0_b_dit = np.array(c0_by_lv_method[('blind', 'dit630@0')])
    c0_t_dit = np.array(c0_by_lv_method[('truth', 'dit630@0')])
    c0_max_diff_across_m = {
        lv: max(float(np.abs(np.array(c0_by_lv_method[(lv, m)]) - np.array(c0_by_lv_method[(lv, 'dit630@0')])).max())
                for m in METHODS)
        for lv in LEVELS
    }
    print(f'  start distance truth vs blind (75 pairs): median={np.median(dists):.4f}, mean={np.mean(dists):.4f}, '
          f'min={np.min(dists):.4f}, max={np.max(dists):.4f}, S6 outside [0,1]^2={s6_oob_dom}, outside [0.1,0.9]^2={s6_oob_box}', flush=True)
    for lv in LEVELS:
        vals_st = []
        for sh in shapes:
            g = truth96[sh]
            for sd in (0, 1, 2):
                x, y = starts_by_lv[(lv, sh, sd)]
                ix = int(np.clip(round(float(x) * 95), 0, 95))
                iy = int(np.clip(round(float(y) * 95), 0, 95))
                vals_st.append(float(g[iy, ix]))
        a = np.array(vals_st)
        print(f'  true density at start ({lv:5s}): median={np.median(a):.4f}, mean={np.mean(a):.4f}, '
              f'share>0.05={np.mean(a>0.05):.3f}, share>0.5={np.mean(a>0.5):.3f}', flush=True)
    print(f'  first obs_clean (RBF dit630@0): blind median={np.median(c0_b_dit):.4f} (share>0.05={np.mean(c0_b_dit>0.05):.3f}), '
          f'truth median={np.median(c0_t_dit):.4f} (share>0.05={np.mean(c0_t_dit>0.05):.3f}); max diff across 8 methods={c0_max_diff_across_m}', flush=True)
    check(round(float(np.median(dists)), 2) == 0.34
          and round(float(np.median(c0_b_dit)), 2) == 0.20
          and round(float(np.median(c0_t_dit)), 2) == 0.47,
          '§24.1 start-distance (0.34) and first-measurement density medians (0.20 -> 0.47) match')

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
            elif lv == 'blind':
                parsed[('base_all', r['kernel'], r['method'])].append(rec)

        for r in read_csv(rdir / 'analysis/horizons.csv'):
            if r['method'] in METHODS and float(r['D']) <= 60.0 + 1e-9:
                hz_by_key.setdefault((lv, r['kernel'], r['method'], r['shape'], int(r['seed'])), {})[float(r['D'])] = float(r['hellinger'])

    # Check rec90 == (r[60] >= 0.90) consistency
    for lv in LEVELS:
        for k in KERNELS:
            for m in METHODS:
                for r in parsed[(lv, k, m)]:
                    h60 = hz_by_key[(lv, k, m, r['shape'], r['seed'])].get(60.0, float('nan'))
                    h0, href = href_data[k][r['shape']]['H0'], href_data[k][r['shape']]['H_ref']
                    r60 = (h0 - h60) / (h0 - href)
                    if bool(math.isfinite(r60) and r60 >= 0.90) != r['rec90']:
                        rec90_mismatch += 1
    check(rec90_mismatch == 0, f'rec90 matches (r(60) >= 0.90) across all 2,400 missions (mismatches={rec90_mismatch})')

    print(f'Early-ended missions across all 2,400 S6+E1.1 missions: {len(early_missions)}', flush=True)
    for lv, k, m, sh, sd, fcd, nr in early_missions:
        with np.load(v.mission_paths(RUNS / LEVELS[lv], k, sh, sd, m)[0], allow_pickle=False) as z:
            cd_last = float(z['cum_dist'][-1])
            n_r = len(z['cum_dist'])
            h_cur = v.own_hell_curve(z, k, truth[sh])
            h0, href = href_data[k][sh]['H0'], href_data[k][sh]['H_ref']
            fin = np.flatnonzero(np.isfinite(h_cur))
            last_d = int(fin[-1])
            last_r = (h0 - h_cur[last_d]) / (h0 - href)
            print(f'  early: {lv:5s} {k} {m} {sh} s{sd}: npz_D={cd_last:.4f} (csv={fcd:.4f}), rounds={n_r}/20, last_D={last_d}, r(last_D)={last_r:.4f}', flush=True)
    check(len(early_missions) == 3, f'exactly 3 early-ended missions (2 in E1.1, 1 in S6): found {len(early_missions)}')

    # 4. Reproduce sens_summary.csv (44 rows)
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

    stored_sum = read_csv(S6_DIR / 'sens_summary.csv')
    max_sum_err = 0.0
    for row in stored_sum:
        if row['level'] == 'E1.1':
            ms = parsed[('blind', row['kernel'], row['method'])] or parsed[('base_all', row['kernel'], row['method'])]
        else:
            ms = parsed[('truth', row['kernel'], row['method'])]
        got = summarize(ms)
        for col in ('p_rec90', 'p_rec90_lo', 'p_rec90_hi', 'rmdt90', 'rmdt75', 'median_H_60', 'median_r_dmax',
                    'median_rounds', 'median_len_per_round', 'median_n_obs'):
            max_sum_err = max(max_sum_err, abs(got[col] - float(row[col])))
        assert got['n_missions'] == int(row['n_missions']) and got['n_H_60_finite'] == int(row['n_H_60_finite'])
        assert got['n_admin_censored'] == int(row['n_admin_censored'])
    check(len(stored_sum) == 44 and max_sum_err < 1e-12, f'sens_summary.csv (44 rows) reproduced: max |d|={max_sum_err:.2e}')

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

    # 5. Reproduce sens_within_method.csv (32 rows) + tie-split audit + no-NaN-rule check
    stored_within = read_csv(S6_DIR / 'sens_within_method.csv')
    max_w_err = 0.0
    tie_splits_within = []
    for metric in ('rmdt90', 'H_60'):
        rows_m = [r for r in stored_within if r['metric'] == metric]
        ps_raw, ps_rnd, ps_no_rule = [], [], []
        for r in rows_m:
            _, d_raw, n_nan = paired_units(metric_map('truth', r['kernel'], r['method'], metric),
                                           metric_map('blind', r['kernel'], r['method'], metric), digits=None)
            _, d_rnd, _ = paired_units(metric_map('truth', r['kernel'], r['method'], metric),
                                       metric_map('blind', r['kernel'], r['method'], metric), digits=12)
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
        for hr, hrnd, r in zip(h_raw, h_rnd, rows_m):
            max_w_err = max(max_w_err, abs(hr - float(r['wilcoxon_p_holm'])))
            assert (hr < 0.05) == (hrnd < 0.05)
        print(f'  within {metric}: min p_holm={min(h_raw):.6f}, min p_holm(rounded)={min(h_rnd):.6f}, min p_holm(no NaN rule)={min(h_no_rule):.6f}', flush=True)
    check(len(stored_within) == 32 and max_w_err < 1e-12, f'sens_within_method.csv (32 rows incl. CIs & Holm) reproduced: max |d|={max_w_err:.2e}')
    print(f'Float-noise tie splits in sens_within_method (32 rows): {tie_splits_within}', flush=True)

    # 6. Reproduce sens_contrast_stability.csv (16 rows) + tie-split audit
    stored_stab = read_csv(S6_DIR / 'sens_contrast_stability.csv')
    max_s_err = 0.0
    tie_splits_stab = []
    n_same_sign = 0
    max_p_stab = 0.0
    for r in stored_stab:
        _, d_raw, n_nan = paired_units(metric_map('truth', r['kernel'], r['method_a'], r['metric']),
                                       metric_map('truth', r['kernel'], r['method_b'], r['metric']), digits=None)
        _, d_rnd, _ = paired_units(metric_map('truth', r['kernel'], r['method_a'], r['metric']),
                                   metric_map('truth', r['kernel'], r['method_b'], r['metric']), digits=12)
        med, lo, hi = boot_ci(d_raw, np.median, 10_000, seed=0)
        p_raw = wx_p(d_raw)
        p_rnd = wx_p(d_rnd)
        max_p_stab = max(max_p_stab, p_raw)
        if abs(p_raw - p_rnd) > 1e-9:
            tie_splits_stab.append((r['metric'], r['kernel'], r['method_a'], r['method_b'], p_raw, p_rnd))
        _, bd, _ = paired_units(metric_map('blind', r['kernel'], r['method_a'], r['metric']),
                                metric_map('blind', r['kernel'], r['method_b'], r['metric']), digits=None)
        bmed = float(np.median(bd))
        same = (bmed != 0.0) and (med != 0.0) and ((bmed > 0) == (med > 0))
        if same:
            n_same_sign += 1
        assert same == (r['same_sign_as_base'] == 'True') and n_nan == int(r['n_dropped_nan'])
        max_s_err = max(
            max_s_err,
            abs(med - float(r['median_diff'])),
            abs(lo - float(r['ci_lo'])),
            abs(hi - float(r['ci_hi'])),
            abs(p_raw - float(r['wilcoxon_p'])),
            abs(bmed - float(r['base_median_diff'])),
        )
    check(len(stored_stab) == 16 and max_s_err < 1e-12, f'sens_contrast_stability.csv (16 rows incl. CIs & p) reproduced: max |d|={max_s_err:.2e}')
    check(n_same_sign == 16 and max_p_stab < 0.0003, f'16/16 same sign as E1.1, max uncorrected p={max_p_stab:.6f} (<0.0003)')
    print(f'Float-noise tie splits in sens_contrast_stability (16 rows): {tie_splits_stab}', flush=True)

    # 7. Direct raw .npz GP-posterior replay (bypassing horizons.csv / missions.csv!)
    print('\n--- Direct raw .npz GP-posterior replay (300 full RBF missions + 32 stratified AK missions) ---', flush=True)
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
                out[(sh, sd)] = (t90, float(h_cur[5]), float(h_cur[60]))
        print(f'  raw .npz GP replay {lv:5s} {k} {m:10s}: {len(out)} missions, max |dH(0..60)| = {max_dh:.2e}', flush=True)
        check(max_dh < 1e-6, f'raw .npz replay {lv} {k} {m} ({len(out)} missions) matches horizons.csv (<1e-6)')
        return out

    # Full 150-mission RBF shift: dit630@0 truth vs blind
    r_t = replay_arm('truth', 'rbf', 'dit630@0')
    r_b = replay_arm('blind', 'rbf', 'dit630@0')
    _, d_rt, _ = paired_units({k: x[0] for k, x in r_t.items()}, {k: x[0] for k, x in r_b.items()})
    _, d_rh, _ = paired_units({k: x[2] for k, x in r_t.items()}, {k: x[2] for k, x in r_b.items()})
    st_rt = next(r for r in stored_within if (r['kernel'], r['metric'], r['method']) == ('rbf', 'rmdt90', 'dit630@0'))
    st_rh = next(r for r in stored_within if (r['kernel'], r['metric'], r['method']) == ('rbf', 'H_60', 'dit630@0'))
    check(abs(float(np.median(d_rt)) - float(st_rt['median_delta'])) < 1e-12 and abs(wx_p(d_rt) - float(st_rt['wilcoxon_p'])) < 1e-12,
          f'RAW .npz full shift RBF dit630@0 truth-blind RMDT90={np.median(d_rt):+.4f} p={wx_p(d_rt):.4e}')
    check(abs(float(np.median(d_rh)) - float(st_rh['median_delta'])) < 1e-7 and abs(wx_p(d_rh) - float(st_rh['wilcoxon_p'])) < 1e-7,
          f'RAW .npz full shift RBF dit630@0 truth-blind H(60)={np.median(d_rh):+.5f} p={wx_p(d_rh):.4e}')

    # Full 150-mission RBF shift: igreedy truth vs blind (checks early H(5) too!)
    ig_t = replay_arm('truth', 'rbf', 'igreedy')
    ig_b = replay_arm('blind', 'rbf', 'igreedy')
    _, d_ig_h5, _ = paired_units({k: x[1] for k, x in ig_t.items()}, {k: x[1] for k, x in ig_b.items()}, digits=12)
    m5, lo5, hi5 = boot_ci(d_ig_h5, np.median, 10_000, seed=0)
    print(f'  RAW .npz full shift RBF igreedy H(5): median={m5:+.4f} [{lo5:+.4f}; {hi5:+.4f}] p={wx_p(d_ig_h5):.4f}', flush=True)

    # Stratified AK raw .npz replay (4 families x 4 methods x 2 levels = 32 missions)
    ak_shapes = ['A', 'rand_gmm_complex_10', 'rand_ana_poly_complex_30', 'organic_30']
    for lv in ('truth', 'blind'):
        for m in ('igreedy', 'dit630@0', 'dit630+A25', 'lawn'):
            replay_arm(lv, 'ak', m, shape_list=ak_shapes, seed_list=(0,))

    # 8. Audit Table 24.2 (all 16 rows x 5 columns = 80 numbers) & recovery-rate swings
    print('\n--- Table 24.2 audit (24-density mean RMDT90 / median H60 + paired shift) ---', flush=True)
    expected_24_2 = {
        ('rbf', 'igreedy'): ((50.3, 0.213), (52.1, 0.215), (0.17, -0.33, 4.00)),
        ('rbf', 'dit630@0'): ((51.6, 0.208), (51.0, 0.206), (-0.17, -2.67, 0.00)),
        ('rbf', 'old500@0'): ((49.9, 0.212), (49.1, 0.206), (0.00, -5.00, 4.67)),
        ('rbf', 'lin+A100'): ((57.4, 0.236), (58.3, 0.238), (0.00, 0.00, 2.00)),
        ('rbf', 'dit630+A25'): ((58.4, 0.231), (58.3, 0.231), (0.00, 0.00, 0.00)),
        ('rbf', 'old500+A25'): ((58.9, 0.231), (59.2, 0.231), (0.00, 0.00, 0.00)),
        ('rbf', 'unet630+A25'): ((58.9, 0.237), (58.4, 0.232), (0.00, 0.00, 0.00)),
        ('rbf', 'lawn'): ((59.5, 0.255), (59.9, 0.256), (0.00, 0.00, 0.00)),
        ('ak', 'igreedy'): ((30.5, 0.131), (31.7, 0.128), (0.83, -0.17, 2.00)),
        ('ak', 'dit630@0'): ((37.4, 0.133), (37.2, 0.140), (0.17, -1.67, 1.67)),
        ('ak', 'old500@0'): ((39.9, 0.147), (38.6, 0.149), (0.00, -2.00, 1.33)),
        ('ak', 'lin+A100'): ((45.3, 0.154), (46.2, 0.153), (0.83, -3.00, 5.33)),
        ('ak', 'dit630+A25'): ((45.3, 0.148), (47.6, 0.151), (2.00, 0.33, 4.00)),
        ('ak', 'old500+A25'): ((47.1, 0.146), (45.7, 0.152), (-0.50, -2.67, 1.67)),
        ('ak', 'unet630+A25'): ((46.1, 0.147), (46.5, 0.155), (1.50, -0.50, 3.33)),
        ('ak', 'lawn'): ((48.0, 0.153), (47.5, 0.160), (0.00, -2.00, 1.67)),
    }
    bad_24_2 = []
    rec_swings = []
    for (k, m), (exp_b, exp_t, exp_sh) in expected_24_2.items():
        _, ub_t, _ = single_units(metric_map('blind', k, m, 'rmdt90'))
        _, ub_h, _ = single_units(metric_map('blind', k, m, 'H_60'))
        _, ut_t, _ = single_units(metric_map('truth', k, m, 'rmdt90'))
        _, ut_h, _ = single_units(metric_map('truth', k, m, 'H_60'))
        _, ub_rec, _ = single_units(metric_map('blind', k, m, 'rec90'))
        _, ut_rec, _ = single_units(metric_map('truth', k, m, 'rec90'))
        _, d_sh, _ = paired_units(metric_map('truth', k, m, 'rmdt90'), metric_map('blind', k, m, 'rmdt90'))
        smed, slo, shi = boot_ci(d_sh, np.median, 10_000, seed=0)
        got_b = (float(ub_t.mean()), float(np.median(ub_h)))
        got_t = (float(ut_t.mean()), float(np.median(ut_h)))
        got_sh = (round(smed, 2), round(slo, 2), round(shi, 2))
        ok_b = abs(got_b[0] - exp_b[0]) <= 0.05 + 1e-12 and abs(got_b[1] - exp_b[1]) <= 0.0005 + 1e-12
        ok_t = abs(got_t[0] - exp_t[0]) <= 0.05 + 1e-12 and abs(got_t[1] - exp_t[1]) <= 0.0005 + 1e-12
        if not (ok_b and ok_t and got_sh == exp_sh):
            bad_24_2.append((k, m, got_b, exp_b, got_t, exp_t, got_sh, exp_sh))
        if abs(abs(got_t[0] - exp_t[0]) - 0.05) < 1e-9:
            print(f'  exact rounding midpoint in Table 24.2: {k} {m} truth RMDT90={got_t[0]:.6f} (reported {exp_t[0]:.1f})', flush=True)
        rec_swings.append((abs(ut_rec.mean() - ub_rec.mean()), k, m, ub_rec.mean(), ut_rec.mean()))
    check(len(bad_24_2) == 0, f'Table 24.2 all 80 numeric cells match 24-density stats within rounding tolerance (mismatches={bad_24_2})')
    rec_swings.sort(reverse=True)
    print('  Top recovery-rate swings (24-density weighted):',
          [(k, m, f'{b*100:.1f}%->{t*100:.1f}% (d={(t-b)*100:+.1f}pp)') for _, k, m, b, t in rec_swings[:5]], flush=True)

    # 9. Audit Table 24.3 (all 8 rows x 2 columns = 48 numbers)
    expected_24_3 = {
        ('rbf', 'dit630+A25', 'igreedy'): ((6.83, 1.67, 9.08), (4.00, 0.67, 8.33)),
        ('rbf', 'dit630@0', 'dit630+A25'): ((-5.25, -10.33, -2.00), (-6.92, -10.67, -1.67)),
        ('rbf', 'dit630@0', 'lawn'): ((-7.50, -11.00, -2.33), (-6.67, -10.67, -2.33)),
        ('rbf', 'dit630@0', 'lin+A100'): ((-3.67, -7.67, 0.00), (-5.50, -10.33, -2.33)),
        ('ak', 'dit630+A25', 'igreedy'): ((10.17, 7.00, 18.33), (11.33, 7.67, 19.00)),
        ('ak', 'dit630@0', 'dit630+A25'): ((-7.50, -9.67, -4.67), (-7.83, -14.00, -5.33)),
        ('ak', 'dit630@0', 'lawn'): ((-10.17, -14.00, -5.00), (-8.67, -15.67, -4.67)),
        ('ak', 'dit630@0', 'lin+A100'): ((-5.67, -10.00, -2.83), (-7.50, -12.33, -4.00)),
    }
    bad_24_3 = []
    for (k, a, b), (exp_b, exp_t) in expected_24_3.items():
        _, db, _ = paired_units(metric_map('blind', k, a, 'rmdt90'), metric_map('blind', k, b, 'rmdt90'))
        _, dt, _ = paired_units(metric_map('truth', k, a, 'rmdt90'), metric_map('truth', k, b, 'rmdt90'))
        gb = tuple(round(x, 2) for x in boot_ci(db, np.median, 10_000, seed=0))
        gt = tuple(round(x, 2) for x in boot_ci(dt, np.median, 10_000, seed=0))
        if gb != exp_b or gt != exp_t:
            bad_24_3.append((k, a, b, gb, exp_b, gt, exp_t))
    check(len(bad_24_3) == 0, f'Table 24.3 all 48 numeric cells match (mismatches={bad_24_3})')

    # 10. Exhaustive §24.4 audit: EVERY horizon D=1..60 across ALL 8 methods x 2 kernels!
    print('\n--- Section 24.4 audit: early horizons, D=20..60 max |median shift|, raw nets vs igreedy ---', flush=True)
    for k in KERNELS:
        for m in ('igreedy', 'lawn', 'dit630@0', 'old500@0', 'dit630+A25'):
            for D in (1, 2, 3, 5, 10, 15, 20):
                _, d, _ = paired_units(metric_map('truth', k, m, f'H_{D}'), metric_map('blind', k, m, f'H_{D}'), digits=12)
                med, lo, hi = boot_ci(d, np.median, 10_000, seed=0)
                mn, mlo, mhi = boot_ci(d, np.mean, 2_000, seed=0)
                p = wx_p(d)
                if D in (5, 10) or (D in (1, 2, 3) and m in ('igreedy', 'lawn')):
                    print(f'  {k:3s} {m:10s} H({D:2d}): median={med:+.4f} [{lo:+.4f}; {hi:+.4f}] p={p:.4g} | mean={mn:+.4f} [{mlo:+.4f}; {mhi:+.4f}]', flush=True)

    # Check ALL D in 10..60 for significant benefit (median < 0 and p < 0.05) AND check D in 20..60 max |median|!
    sig_after_10 = []
    max_abs_med_20_60 = (0.0, '', '', 0)
    over_007 = []
    for k in KERNELS:
        for m in METHODS:
            for D in range(10, 61):
                _, d, _ = paired_units(metric_map('truth', k, m, f'H_{D}'), metric_map('blind', k, m, f'H_{D}'), digits=12)
                med = float(np.median(d))
                p = wx_p(d)
                if p < 0.05 and med < 0:
                    sig_after_10.append((k, m, D, med, p))
                if D >= 20:
                    if abs(med) > max_abs_med_20_60[0]:
                        max_abs_med_20_60 = (abs(med), k, m, D, med, p)
                    if abs(med) >= 0.007:
                        over_007.append((k, m, D, med, p))
    print(f'  Significant benefits (med < 0, p < 0.05) at D=10..60 across all 8 methods x 2 kernels: {sig_after_10}', flush=True)
    max_abs_med_4 = (0.0, '', '', 0)
    for k in KERNELS:
        for m in METHODS:
            for D in (20, 30, 45, 60):
                _, d, _ = paired_units(metric_map('truth', k, m, f'H_{D}'), metric_map('blind', k, m, f'H_{D}'), digits=12)
                med = float(np.median(d))
                if abs(med) > max_abs_med_4[0]:
                    max_abs_med_4 = (abs(med), k, m, D, med)
    print(f'  Max |median shift| on D in {{20,30,45,60}}: {max_abs_med_4}', flush=True)
    print(f'  Max |median shift| over ALL D=20..60 (8 methods x 2 kernels x 41 horizons = 656 cells): {max_abs_med_20_60}', flush=True)
    print(f'  Cells with |median shift| >= 0.007 at D=20..60: {over_007}', flush=True)

    # Raw networks vs igreedy (RMDT90 and H_60)
    print('\n--- Raw networks vs igreedy (blind vs truth) ---', flush=True)
    for k in KERNELS:
        for net in ('dit630@0', 'old500@0'):
            for metric in ('rmdt90', 'H_60'):
                parts = []
                for lv in ('blind', 'truth'):
                    _, d, n_nan = paired_units(metric_map(lv, k, net, metric), metric_map(lv, k, 'igreedy', metric), digits=12)
                    med, lo, hi = boot_ci(d, np.median, 10_000, seed=0)
                    fmt = '{:+.2f}' if metric == 'rmdt90' else '{:+.4f}'
                    parts.append(f'{lv}: {fmt.format(med)} [{fmt.format(lo)}; {fmt.format(hi)}] p={wx_p(d):.3g} ({int((d<0).sum())}/{len(d)})')
                print(f'  {k:3s} {net} - igreedy {metric:6s} | ' + ' | '.join(parts), flush=True)

    print(f'\n=== SUMMARY: {len(failures)} failures ===', flush=True)
    for f in failures:
        print('  FAILURE:', f, flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
