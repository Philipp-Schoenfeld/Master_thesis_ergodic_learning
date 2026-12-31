"""Independent non-author verification of S4 (ODE steps in RQ1: 4 / 16 / 32 on VAL, 08_rq1_e1_1.md section 23).

CPU-only, single-threaded, pure NumPy/SciPy/stdlib (asserts neither torch nor jax is imported),
strictly read-only on all run and archive folders. Does NOT import analyze_e1_sensitivities.py,
e1_s4_supplement.py, run_blind_missions.py, or run_blind_sensitivities.py.

Usage:
    $env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    .venv/Scripts/python.exe -u Kontext/2026-12-19_autonome_forschung/reviews/verify_s4_nonauthor.py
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
S4_DIR = K / 'e1_sens' / 's4_steps'

LEVELS = {'4': 'e1_s4_st4_val', '16': 'e1_1_main_val', '32': 'e1_s4_st32_val'}
NETS = ('dit630@0', 'old500@0', 'dit630+A25', 'old500+A25', 'unet630+A25')
FIXED = {
    'e1_1_main_val': ('igreedy', 'lin+A100', 'lawn'),
    'e1_9_smc_tsp_val': ('tsp_ucb',),
    'e1_8_gpmi_val': ('gpmi1',),
}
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
    pl = out.pop('planner', None)
    if isinstance(pl, dict):
        for k, val in pl.items():
            out[f'planner.{k}'] = val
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
    truth = {}
    for sh in shapes:
        g96 = np.asarray(pdf(json.loads(params[sh]), 96), dtype=np.float64)
        g96 = g96 / g96.max()
        truth[sh] = v.norm_density(v.resample_96_to_64(g96))
    return shapes, truth


def main() -> int:
    print('=== INDEPENDENT NON-AUTHOR AUDIT OF S4 (ODE STEPS IN RQ1) ===', flush=True)
    base_man = json.loads((RUNS / LEVELS['16'] / 'manifest.json').read_text(encoding='utf-8'))
    base_cfg = flatten_cfg(base_man['identity']['config'])
    base_ckpts = base_man['identity']['checkpoints']
    base_code = base_man['identity']['code']
    href_data = json.loads((RUNS / 'e1_0_href_val' / 'h_ref.json').read_text(encoding='utf-8'))

    # 1. Manifests, completeness, config parity
    for lv, run_id in LEVELS.items():
        rdir = RUNS / run_id
        man = json.loads((rdir / 'manifest.json').read_text(encoding='utf-8'))
        st = json.loads((rdir / 'status.json').read_text(encoding='utf-8'))
        cfg = flatten_cfg(man['identity']['config'])
        changed = {k for k in set(cfg) | set(base_cfg) if cfg.get(k) != base_cfg.get(k)}
        shared_code_diff = {k for k in man['identity']['code'] if k in base_code and man['identity']['code'][k] != base_code[k]}
        exp_steps = int(lv)
        ok_cfg = (
            changed <= {'planner.cfm_steps'}
            and int(cfg['planner.cfm_steps']) == exp_steps
            and man['identity']['checkpoints'] == base_ckpts
            and len(shared_code_diff) == 0
            and st.get('complete') is True
        )
        check(
            ok_cfg,
            f'steps={lv} ({run_id}): cfg/ckpts/code/complete ok (changed={sorted(changed)}, '
            f'done={st.get("n_done")}/{st.get("n_total")}, code_diff={sorted(shared_code_diff)})',
        )
        acfg = json.loads((rdir / 'analysis/analysis_config.json').read_text(encoding='utf-8'))
        href_name = pathlib.Path(str(acfg.get('href', ''))).parent.name
        check(
            href_name == 'e1_0_href_val' and float(acfg.get('d_max', 0)) == 60.0,
            f'steps={lv}: analysis_config href={href_name}, d_max={acfg.get("d_max")}',
        )

    # Load VAL truth grids in pure NumPy
    shapes, truth = load_val_truth_numpy()
    prior = v.norm_density(np.zeros(4096))
    max_h0_err = max(abs(v.hellinger(prior, truth[s]) - href_data['rbf'][s]['H0']) for s in shapes)
    check(len(shapes) == 25 and max_h0_err < 1e-6, f'VAL truth grids rebuilt in pure NumPy (max |dH0|={max_h0_err:.2e})')

    # 2. Direct raw .npz pairing check across steps=4, 16, 32 AND fixed runs (gpmi1, tsp_ucb)
    bad_start = 0
    bad_noise = 0
    checked_pairs = 0
    for k in KERNELS:
        for m in NETS:
            for sh in shapes:
                for sd in (0, 1, 2):
                    with np.load(v.mission_paths(RUNS / LEVELS['16'], k, sh, sd, m)[0], allow_pickle=False) as z0:
                        st0 = z0['start'].copy()
                        eps0 = (z0['obs_val'] - z0['obs_clean']).copy()
                    for lv in ('4', '32'):
                        with np.load(v.mission_paths(RUNS / LEVELS[lv], k, sh, sd, m)[0], allow_pickle=False) as z:
                            checked_pairs += 1
                            if not np.array_equal(z['start'], st0):
                                bad_start += 1
                            eps = z['obs_val'] - z['obs_clean']
                            n = min(len(eps), len(eps0))
                            if not np.allclose(eps[:n], eps0[:n], atol=1e-12):
                                bad_noise += 1
    check(
        bad_start == 0 and bad_noise == 0 and checked_pairs == 1500,
        f'raw .npz start & obs-index noise pairing across ALL 1,500 S4 mission pairs (bad_start={bad_start}, bad_noise={bad_noise})',
    )

    # Also check fixed baseline pairing (gpmi1, tsp_ucb vs E1.1 dit630@0)
    bad_fixed = 0
    checked_fixed = 0
    for k in KERNELS:
        for sh in shapes:
            for sd in (0, 1, 2):
                with np.load(v.mission_paths(RUNS / LEVELS['16'], k, sh, sd, 'dit630@0')[0], allow_pickle=False) as z0:
                    st0 = z0['start'].copy()
                    eps0 = (z0['obs_val'] - z0['obs_clean']).copy()
                for r_id, arm in (('e1_8_gpmi_val', 'gpmi1'), ('e1_9_smc_tsp_val', 'tsp_ucb')):
                    with np.load(v.mission_paths(RUNS / r_id, k, sh, sd, arm)[0], allow_pickle=False) as z:
                        checked_fixed += 1
                        if not np.array_equal(z['start'], st0):
                            bad_fixed += 1
                        eps = z['obs_val'] - z['obs_clean']
                        n = min(len(eps), len(eps0))
                        if not np.allclose(eps[:n], eps0[:n], atol=1e-12):
                            bad_fixed += 1
    check(bad_fixed == 0 and checked_fixed == 300, f'raw .npz start & noise pairing for gpmi1 & tsp_ucb ({checked_fixed} pairs, bad={bad_fixed})')

    # 3. Load missions, horizons, rounds_info, rounds.csv
    parsed: dict[tuple[str, str, str], list[dict]] = collections.defaultdict(list)
    hz_by_key: dict[tuple[str, str, str, str, int], dict[float, float]] = {}
    rd_by_key: dict[tuple[str, str, str, str, int], list[tuple[int, float, float]]] = collections.defaultdict(list)
    energy_by_key: dict[tuple[str, str, str, str, int], list[float]] = collections.defaultdict(list)
    early_missions = []

    sources = [(lv, run_id, NETS) for lv, run_id in LEVELS.items()] + [
        ('fixed', run_id, arms) for run_id, arms in FIXED.items()
    ]
    for lv, run_id, arms in sources:
        rdir = RUNS / run_id
        for r in read_csv(rdir / 'analysis/missions.csv'):
            if lv == '16' or r['method'] in arms:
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
                if r['method'] in arms:
                    parsed[(lv, r['kernel'], r['method'])].append(rec)
                    if lv != 'fixed' and (rec['final_cum_dist'] < 60.0 - 1e-9 or not math.isfinite(rec['H_60'])):
                        early_missions.append((lv, r['kernel'], r['method'], r['shape'], int(r['seed']), rec['final_cum_dist'], rec['n_rounds']))
                elif lv == '16':
                    # Keep all 14 E1.1 methods for sens_summary reproduction
                    parsed[('base_all', r['kernel'], r['method'])].append(rec)

        for r in read_csv(rdir / 'analysis/horizons.csv'):
            if r['method'] in arms and float(r['D']) <= 60.0 + 1e-9:
                hz_by_key.setdefault((lv, r['kernel'], r['method'], r['shape'], int(r['seed'])), {})[float(r['D'])] = float(r['hellinger'])

        for r in read_csv(rdir / 'analysis/rounds_info.csv'):
            if r['method'] in arms:
                rd_by_key[(lv, r['kernel'], r['method'], r['shape'], int(r['seed']))].append(
                    (int(r['round']), float(r['cum_dist']), float(r['realized_len']))
                )

        if lv != 'fixed':
            for r in read_csv(rdir / 'rounds.csv'):
                if r['method'] in arms:
                    energy_by_key[(lv, r['kernel'], r['method'], r['shape'], int(r['seed']))].append(float(r['E_ref_best']))

    print(f'Early-ended missions across all 2,250 S4+E1.1 learned-net missions: {len(early_missions)}', flush=True)
    for lv, k, m, sh, sd, fcd, nr in early_missions:
        with np.load(v.mission_paths(RUNS / LEVELS[lv], k, sh, sd, m)[0], allow_pickle=False) as z:
            cd_last = float(z['cum_dist'][-1])
            n_r = len(z['cum_dist'])
            h_cur = v.own_hell_curve(z, k, truth[sh])
            h0, href = href_data[k][sh]['H0'], href_data[k][sh]['H_ref']
            fin = np.flatnonzero(np.isfinite(h_cur))
            last_d = int(fin[-1])
            last_r = (h0 - h_cur[last_d]) / (h0 - href)
            print(f'  early: steps={lv} {k} {m} {sh} s{sd}: npz_D={cd_last:.4f} (csv={fcd:.4f}), rounds={n_r}/20, last_D={last_d}, r(last_D)={last_r:.4f}', flush=True)
    check(len(early_missions) == 3, f'exactly 3 early-ended missions (2 at 16 steps, 1 at 32 steps, 0 at 4 steps): found {len(early_missions)}')

    # 4. Reproduce sens_summary.csv (48 rows)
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

    stored_sum = read_csv(S4_DIR / 'sens_summary.csv')
    max_sum_err = 0.0
    for row in stored_sum:
        if row['level'] == 'E1.1':
            ms = parsed[('16', row['kernel'], row['method'])] or parsed[('base_all', row['kernel'], row['method'])]
        else:
            lv = row['level'].split('=')[1]
            ms = parsed[(lv, row['kernel'], row['method'])]
        got = summarize(ms)
        for col in ('p_rec90', 'p_rec90_lo', 'p_rec90_hi', 'rmdt90', 'rmdt75', 'median_H_60', 'median_r_dmax',
                    'median_rounds', 'median_len_per_round', 'median_n_obs'):
            max_sum_err = max(max_sum_err, abs(got[col] - float(row[col])))
        assert got['n_missions'] == int(row['n_missions']) and got['n_H_60_finite'] == int(row['n_H_60_finite'])
        assert got['n_admin_censored'] == int(row['n_admin_censored'])
    check(len(stored_sum) == 48 and max_sum_err < 1e-12, f'sens_summary.csv (48 rows) reproduced: max |d|={max_sum_err:.2e}')

    def metric_map(lv: str, k: str, m: str, metric: str) -> dict[tuple[str, int], float]:
        use_lv = lv if m in NETS else 'fixed'
        out = {}
        for r in parsed[(use_lv, k, m)]:
            if metric == 'rmdt90':
                val = min(r['time90'], 60.0) if r['rec90'] else 60.0
            elif metric == 'rmdt75':
                val = min(r['time75'], 60.0) if r['rec75'] else 60.0
            elif metric == 'H_60':
                val = r['H_60']
            elif metric == 'H_45':
                val = hz_by_key[(use_lv, k, m, r['shape'], r['seed'])].get(45.0, float('nan'))
            elif metric == 'rec90':
                val = 1.0 if r['rec90'] else 0.0
            else:
                raise ValueError(metric)
            out[(r['shape'], r['seed'])] = val
        return out

    # 5. Reproduce sens_within_method.csv (40 rows) + tie-split audit + no-NaN-rule Holm check
    stored_within = read_csv(S4_DIR / 'sens_within_method.csv')
    max_w_err = 0.0
    tie_splits_within = []
    for metric in ('rmdt90', 'H_60'):
        rows_m = [r for r in stored_within if r['metric'] == metric]
        ps_raw = []
        ps_rnd = []
        ps_no_nan_rule = []
        for r in rows_m:
            lv = r['level'].split('=')[1]
            _, d_raw, n_nan = paired_units(metric_map(lv, r['kernel'], r['method'], metric),
                                           metric_map('16', r['kernel'], r['method'], metric), digits=None)
            _, d_rnd, _ = paired_units(metric_map(lv, r['kernel'], r['method'], metric),
                                       metric_map('16', r['kernel'], r['method'], metric), digits=12)
            med, lo, hi = boot_ci(d_raw, np.median, 10_000, seed=0)
            p_raw = wx_p(d_raw)
            p_rnd = wx_p(d_rnd)
            if abs(p_raw - p_rnd) > 1e-9:
                tie_splits_within.append((metric, r['kernel'], r['level'], r['method'], p_raw, p_rnd))
            assert n_nan == int(r['n_dropped_nan']) and len(d_raw) == int(r['n_units'])
            max_w_err = max(
                max_w_err,
                abs(med - float(r['median_delta'])),
                abs(lo - float(r['ci_lo'])),
                abs(hi - float(r['ci_hi'])),
                abs(p_raw - float(r['wilcoxon_p'])),
            )
            ps_raw.append(1.0 if n_nan else p_raw)
            ps_rnd.append(1.0 if n_nan else p_rnd)
            ps_no_nan_rule.append(p_raw)
        h_raw = holm(ps_raw)
        h_rnd = holm(ps_rnd)
        h_no_rule = holm(ps_no_nan_rule)
        for hr, hrnd, hnr, r in zip(h_raw, h_rnd, h_no_rule, rows_m):
            max_w_err = max(max_w_err, abs(hr - float(r['wilcoxon_p_holm'])))
            assert (hr < 0.05) == (hrnd < 0.05)
            if r['method'] == 'old500@0' and r['kernel'] == 'ak' and r['level'] == 'steps=4' and metric == 'H_60':
                print(f'  AK old500@0 H_60 steps=4: raw p={float(r["wilcoxon_p"]):.6f}, p_holm(rule)={hr:.4f}, p_holm(without NaN rule)={hnr:.6f}', flush=True)
        min_h = min(h_raw)
        print(f'  within {metric}: min p_holm = {min_h:.6f}, min p_holm(rounded) = {min(h_rnd):.6f}', flush=True)
    check(len(stored_within) == 40 and max_w_err < 1e-12, f'sens_within_method.csv (40 rows incl. CIs & Holm) reproduced: max |d|={max_w_err:.2e}')
    print(f'Float-noise tie splits in sens_within_method (40 rows): {tie_splits_within}', flush=True)

    # 6. Reproduce sens_contrast_stability.csv (32 rows) + tie-split audit
    stored_stab = read_csv(S4_DIR / 'sens_contrast_stability.csv')
    max_s_err = 0.0
    tie_splits_stab = []
    n_same_sign = 0
    max_p_stab = 0.0
    for r in stored_stab:
        lv = r['level'].split('=')[1]
        _, d_raw, n_nan = paired_units(metric_map(lv, r['kernel'], r['method_a'], r['metric']),
                                       metric_map(lv, r['kernel'], r['method_b'], r['metric']), digits=None)
        _, d_rnd, _ = paired_units(metric_map(lv, r['kernel'], r['method_a'], r['metric']),
                                   metric_map(lv, r['kernel'], r['method_b'], r['metric']), digits=12)
        med, lo, hi = boot_ci(d_raw, np.median, 10_000, seed=0)
        p_raw = wx_p(d_raw)
        p_rnd = wx_p(d_rnd)
        max_p_stab = max(max_p_stab, p_raw)
        if abs(p_raw - p_rnd) > 1e-9:
            tie_splits_stab.append((r['metric'], r['kernel'], r['level'], r['method_a'], r['method_b'], p_raw, p_rnd))
        _, bd, _ = paired_units(metric_map('16', r['kernel'], r['method_a'], r['metric']),
                                metric_map('16', r['kernel'], r['method_b'], r['metric']), digits=None)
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
    check(len(stored_stab) == 32 and max_s_err < 1e-12, f'sens_contrast_stability.csv (32 rows incl. CIs & p) reproduced: max |d|={max_s_err:.2e}')
    check(n_same_sign == 32 and max_p_stab < 0.005, f'32/32 same sign as E1.1, max uncorrected p={max_p_stab:.6f} (<0.005)')
    print(f'Float-noise tie splits in sens_contrast_stability (32 rows): {tie_splits_stab}', flush=True)

    # 7. Direct raw .npz GP-posterior replay (bypassing horizons.csv / missions.csv!)
    print('\n--- Direct raw .npz GP-posterior replay (225 full RBF missions + 16 stratified AK missions) ---', flush=True)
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
        print(f'  raw .npz GP replay steps={lv} {k} {m}: {len(out)} missions, max |dH(0..60)| = {max_dh:.2e}', flush=True)
        check(max_dh < 1e-6, f'raw .npz replay steps={lv} {k} {m} ({len(out)} missions) matches horizons.csv (<1e-6)')
        return out

    # Full 150-mission RBF shift: dit630@0 steps=4 vs 16
    r4 = replay_arm('4', 'rbf', 'dit630@0')
    r16 = replay_arm('16', 'rbf', 'dit630@0')
    _, d_r_t, _ = paired_units({k: x[0] for k, x in r4.items()}, {k: x[0] for k, x in r16.items()})
    _, d_r_h, _ = paired_units({k: x[1] for k, x in r4.items()}, {k: x[1] for k, x in r16.items()})
    st_rt = next(r for r in stored_within if (r['level'], r['kernel'], r['metric'], r['method']) == ('steps=4', 'rbf', 'rmdt90', 'dit630@0'))
    st_rh = next(r for r in stored_within if (r['level'], r['kernel'], r['metric'], r['method']) == ('steps=4', 'rbf', 'H_60', 'dit630@0'))
    check(abs(float(np.median(d_r_t)) - float(st_rt['median_delta'])) < 1e-12 and abs(wx_p(d_r_t) - float(st_rt['wilcoxon_p'])) < 1e-12,
          f'RAW .npz full shift RBF dit630@0 4-16 RMDT90 = {np.median(d_r_t):+.4f} p={wx_p(d_r_t):.4e}')
    check(abs(float(np.median(d_r_h)) - float(st_rh['median_delta'])) < 1e-7 and abs(wx_p(d_r_h) - float(st_rh['wilcoxon_p'])) < 1e-7,
          f'RAW .npz full shift RBF dit630@0 4-16 H(60) = {np.median(d_r_h):+.5f} p={wx_p(d_r_h):.4e}')

    # Full 150-mission RBF contrast: dit630@0 vs dit630+A25 at steps=4 (reuses r4!)
    a4 = replay_arm('4', 'rbf', 'dit630+A25')
    _, d_c_t, _ = paired_units({k: x[0] for k, x in r4.items()}, {k: x[0] for k, x in a4.items()})
    st_ct = next(r for r in stored_stab if (r['level'], r['kernel'], r['metric'], r['method_a'], r['method_b']) == ('steps=4', 'rbf', 'rmdt90', 'dit630@0', 'dit630+A25'))
    check(abs(float(np.median(d_c_t)) - float(st_ct['median_diff'])) < 1e-12 and abs(wx_p(d_c_t) - float(st_ct['wilcoxon_p'])) < 1e-12,
          f'RAW .npz full contrast RBF steps=4 dit630@0 - dit630+A25 RMDT90 = {np.median(d_c_t):+.4f} p={wx_p(d_c_t):.4e}')

    # Stratified AK raw .npz replay (4 families x 4 cells = 16 missions)
    ak_shapes = ['A', 'rand_gmm_complex_10', 'rand_ana_poly_complex_30', 'organic_30']
    replay_arm('4', 'ak', 'dit630@0', shape_list=ak_shapes, seed_list=(0,))
    replay_arm('4', 'ak', 'old500@0', shape_list=ak_shapes, seed_list=(0,))
    replay_arm('32', 'ak', 'dit630@0', shape_list=ak_shapes, seed_list=(0,))
    replay_arm('32', 'ak', 'old500+A25', shape_list=ak_shapes, seed_list=(0,))

    # 8. Audit Table 23.2 (24-density weighted mean RMDT90 / median H60)
    print('\n--- Table 23.2 check (24-density mean RMDT90 / median H60) ---', flush=True)
    expected_23_2 = {
        ('rbf', 'dit630@0'): ((46.7, 0.208), (51.6, 0.208), (51.9, 0.212)),
        ('rbf', 'old500@0'): ((47.2, 0.210), (49.9, 0.212), (49.5, 0.213)),
        ('rbf', 'dit630+A25'): ((59.2, 0.237), (58.4, 0.231), (58.5, 0.226)),
        ('rbf', 'old500+A25'): ((59.2, 0.232), (58.9, 0.231), (59.7, 0.241)),
        ('rbf', 'unet630+A25'): ((58.8, 0.226), (58.9, 0.237), (58.2, 0.235)),
        ('ak', 'dit630@0'): ((34.4, 0.135), (37.4, 0.133), (40.0, 0.142)),
        ('ak', 'old500@0'): ((34.0, 0.136), (39.9, 0.147), (37.4, 0.149)),
        ('ak', 'dit630+A25'): ((45.0, 0.147), (45.3, 0.148), (44.8, 0.150)),
        ('ak', 'old500+A25'): ((44.5, 0.150), (47.1, 0.146), (48.4, 0.155)),
        ('ak', 'unet630+A25'): ((45.5, 0.154), (46.1, 0.147), (46.1, 0.145)),
    }
    bad_23_2 = []
    for (k, m), triples in expected_23_2.items():
        for lv, (exp_t, exp_h) in zip(('4', '16', '32'), triples):
            _, ut, _ = single_units(metric_map(lv, k, m, 'rmdt90'))
            _, uh, _ = single_units(metric_map(lv, k, m, 'H_60'))
            gt = round(float(ut.mean()), 1)
            gh = round(float(np.median(uh)), 3)
            if abs(gt - exp_t) > 1e-9 or abs(gh - exp_h) > 1e-9:
                bad_23_2.append((k, m, lv, (gt, gh), (exp_t, exp_h)))
    check(len(bad_23_2) == 0, f'Table 23.2 all 60 values match 24-density stats (mismatches={bad_23_2})')

    # 9. Audit section 23.4 exploratory claims
    print('\n--- Section 23.4 audit: round-1 & all-round path energy, round lengths, matched replans, baseline contrasts ---', flush=True)
    # 9a. Path energy ratios (round 1 vs all rounds)
    for k in KERNELS:
        for m in NETS:
            for part, sl in (('round 1', slice(0, 1)), ('all rounds', slice(None))):
                amap, bmap = {}, {}
                for sh in shapes:
                    for sd in (0, 1, 2):
                        ea = energy_by_key[('4', k, m, sh, sd)][sl]
                        eb = energy_by_key[('16', k, m, sh, sd)][sl]
                        amap[(sh, sd)] = float(np.mean(np.log(ea)))
                        bmap[(sh, sd)] = float(np.mean(np.log(eb)))
                _, du, _ = paired_units(amap, bmap, digits=12)
                med, lo, hi = boot_ci(du, np.median, 10_000, seed=0)
                print(f'  energy ratio steps=4/16 {k:3s} {m:11s} {part:10s}: {math.exp(med):.3f} [{math.exp(lo):.3f}; {math.exp(hi):.3f}] p={wx_p(du):.2e} worse={int((du>0).sum())}/{len(du)}', flush=True)

    # Check if RBF and AK round-1 energies are identical or different!
    r1_diff_k = 0.0
    for lv in ('4', '16', '32'):
        for m in NETS:
            for sh in shapes:
                for sd in (0, 1, 2):
                    e_rbf = energy_by_key[(lv, 'rbf', m, sh, sd)][0]
                    e_ak = energy_by_key[(lv, 'ak', m, sh, sd)][0]
                    r1_diff_k = max(r1_diff_k, abs(e_rbf - e_ak))
    print(f'  max |E_round1(RBF) - E_round1(AK)| across all 2,250 missions: {r1_diff_k:.3e}', flush=True)

    # 9b. Round lengths & matched replans (both definitions: starts < D and completed_rounds <= D + 1e-6)
    for k in KERNELS:
        for m in ('dit630@0', 'old500@0'):
            lens = {}
            for lv in ('4', '16', '32'):
                lmap = {}
                for sh in shapes:
                    for sd in (0, 1, 2):
                        rl = [x[2] for x in sorted(rd_by_key[(lv, k, m, sh, sd)])]
                        lmap[(sh, sd)] = float(np.median(rl))
                _, ul, _ = single_units(lmap, digits=12)
                lens[lv] = float(np.median(ul))
            print(f'  median round length (24-density median) {k:3s} {m}: 4={lens["4"]:.3f}, 16={lens["16"]:.3f}, 32={lens["32"]:.3f}', flush=True)
            for D in (45, 60):
                eq_st, eq_co = {}, {}
                extras_st, extras_co = [], []
                for sh in shapes:
                    for sd in (0, 1, 2):
                        e4 = np.array([x[1] for x in sorted(rd_by_key[('4', k, m, sh, sd)])])
                        e16 = np.array([x[1] for x in sorted(rd_by_key[('16', k, m, sh, sd)])])
                        s4 = np.concatenate([[0.0], e4[:-1]])
                        s16 = np.concatenate([[0.0], e16[:-1]])
                        n4_st, n16_st = int((s4 < D).sum()), int((s16 < D).sum())
                        n4_co, n16_co = int((e4 <= D + 1e-6).sum()), int((e16 <= D + 1e-6).sum())
                        extras_st.append(n4_st - n16_st)
                        extras_co.append(n4_co - n16_co)
                        h4 = hz_by_key[('4', k, m, sh, sd)].get(float(D), float('nan'))
                        h16 = hz_by_key[('16', k, m, sh, sd)].get(float(D), float('nan'))
                        if n4_st == n16_st:
                            eq_st[(sh, sd)] = (h4, h16)
                        if n4_co == n16_co:
                            eq_co[(sh, sd)] = (h4, h16)
                for label, eq_map, ext in (('starts<D', eq_st, extras_st), ('compl<=D', eq_co, extras_co)):
                    n_total_eq = len(eq_map)
                    _, du, n_nan = paired_units({kk: vv[0] for kk, vv in eq_map.items()},
                                                {kk: vv[1] for kk, vv in eq_map.items()}, digits=12)
                    med, lo, hi = boot_ci(du, np.median, 10_000, seed=0)
                    print(f'  matched {label:8s} {k:3s} {m} H({D}): {n_total_eq}/75 (finite={n_total_eq-n_nan}, units={len(du)}), extra={np.mean(ext):+.2f}, dH={med:+.4f} [{lo:+.4f}; {hi:+.4f}] p={wx_p(du):.3g}', flush=True)

    # 9c. Contrasts vs igreedy, tsp_ucb, gpmi1 at steps=4, 16, 32
    print('\n--- Contrasts vs igreedy, tsp_ucb, gpmi1 (RMDT90 and H_60) ---', flush=True)
    for k in KERNELS:
        for net in ('dit630@0', 'old500@0'):
            for base in ('igreedy', 'tsp_ucb', 'gpmi1'):
                for metric in ('rmdt90', 'H_60'):
                    parts = []
                    for lv in ('4', '16', '32'):
                        _, du, n_nan = paired_units(metric_map(lv, k, net, metric),
                                                    metric_map('fixed', k, base, metric), digits=12)
                        med, lo, hi = boot_ci(du, np.median, 10_000, seed=0)
                        fmt = '{:+.2f}' if metric == 'rmdt90' else '{:+.4f}'
                        parts.append(f'{lv}: {fmt.format(med)} [{fmt.format(lo)}; {fmt.format(hi)}] p={wx_p(du):.3g} ({int((du<0).sum())}/{len(du)})')
                    print(f'  {k:3s} {net} vs {base:7s} {metric:6s} | ' + ' | '.join(parts), flush=True)

    # 9d. Check S4 plot numbers (mean over 24 densities for RMDT90 and H_60)
    print('\n--- Plot check (fig_s4_steps.png: 24-density means for igreedy & tsp_ucb) ---', flush=True)
    for k in KERNELS:
        for base in ('igreedy', 'tsp_ucb'):
            _, ut, _ = single_units(metric_map('fixed', k, base, 'rmdt90'))
            _, uh, _ = single_units(metric_map('fixed', k, base, 'H_60'))
            print(f'  {k:3s} {base:7s}: mean RMDT90={ut.mean():.2f}, mean H60={uh.mean():.4f}', flush=True)

    print(f'\n=== SUMMARY: {len(failures)} failures ===', flush=True)
    for f in failures:
        print('  FAILURE:', f, flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
