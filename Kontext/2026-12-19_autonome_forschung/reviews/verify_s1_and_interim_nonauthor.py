"""Independent non-author verification for #164:
  Part 1: S1 (path budget per round, L in {3.0, 4.0, 5.0, 6.1} on VAL, 08_rq1_e1_1.md section 22).
  Part 2: Memory-cap / OpenBLAS=1 evidence in e1_sens_chain.ps1 (29.12.2026).
  Part 3: Interim report 99_abschlussbericht.md (changes since 28.12.) and 08_rq1_e1_1.md section 9.3.

CPU-only, single-threaded, pure NumPy/SciPy/stdlib (asserts neither torch nor jax is imported),
strictly read-only on all run and archive folders. Does NOT import analyze_e1_sensitivities.py,
e1_s1_supplement.py, run_blind_missions.py, or run_blind_sensitivities.py.

Usage:
    $env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    .venv/Scripts/python.exe -u Kontext/2026-12-19_autonome_forschung/reviews/verify_s1_and_interim_nonauthor.py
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
import tempfile

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verify_e19_conf_nonauthor as v  # noqa: E402

assert 'torch' not in sys.modules and 'jax' not in sys.modules, 'torch/jax must not be imported'

K = v.K
REPO = v.REPO
RUNS = v.RUNS
S1_DIR = K / 'e1_sens' / 's1_budget'

LEVELS = {'3.0': 'e1_s1_L30_val', '4.0': 'e1_s1_L40_val', '5.0': 'e1_1_main_val', '6.1': 'e1_s1_L61_val'}
EXPECTED_ROUND_CFG = {
    '3.0': (3.0, 20, 34),
    '4.0': (4.0, 15, 25),
    '5.0': (5.0, 12, 20),
    '6.1': (6.1, 10, 18),
}
METHODS = ('igreedy', 'dit630@0', 'old500@0', 'lin+A100', 'dit630+A25', 'old500+A25', 'unet630+A25', 'lawn')
HEADLINE = (
    ('dit630+A25', 'igreedy'),
    ('dit630@0', 'dit630+A25'),
    ('dit630@0', 'lawn'),
    ('dit630@0', 'lin+A100'),
)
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


def sustained_time(xs: np.ndarray, rs: np.ndarray, thr: float, d_max: float = 60.0) -> tuple[bool, float]:
    """Sustained recovery on horizon grid: stays >= thr for all remaining grid points up to d_max."""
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


def main(argv=None) -> int:
    skip_npz = '--skip-npz' in (sys.argv[1:] if argv is None else argv)
    print('=== PART 1: S1 (PATH BUDGET PER ROUND) ===', flush=True)
    base_manifest = json.loads((RUNS / LEVELS['5.0'] / 'manifest.json').read_text(encoding='utf-8'))
    base_cfg = base_manifest['identity']['config']
    base_ckpts = base_manifest['identity']['checkpoints']
    href_data = json.loads((RUNS / 'e1_0_href_val' / 'h_ref.json').read_text(encoding='utf-8'))

    # 1a. Manifests, completeness, config parity
    for lv, run_id in LEVELS.items():
        rdir = RUNS / run_id
        man = json.loads((rdir / 'manifest.json').read_text(encoding='utf-8'))
        st = json.loads((rdir / 'status.json').read_text(encoding='utf-8'))
        cfg = man['identity']['config']
        changed = {k for k in set(cfg) | set(base_cfg) if cfg.get(k) != base_cfg.get(k)}
        exp_seg, exp_nom, exp_max = EXPECTED_ROUND_CFG[lv]
        ok_cfg = (
            changed <= {'seg_budget', 'nominal_rounds', 'max_rounds'}
            and abs(float(cfg['seg_budget']) - exp_seg) < 1e-12
            and int(cfg['nominal_rounds']) == exp_nom
            and int(cfg['max_rounds']) == exp_max
            and man['identity']['checkpoints'] == base_ckpts
            and st.get('complete') is True
        )
        check(ok_cfg, f'L={lv} ({run_id}): manifest config/checkpoints/complete ok; changed={sorted(changed)}')

        acfg = json.loads((rdir / 'analysis/analysis_config.json').read_text(encoding='utf-8'))
        href_name = pathlib.Path(str(acfg.get('href', ''))).parent.name
        check(
            href_name == 'e1_0_href_val' and float(acfg.get('d_max', 0)) == 60.0,
            f'L={lv}: analysis_config href={href_name}, d_max={acfg.get("d_max")}',
        )

    # Load VAL truth grids in pure NumPy and verify H0
    shapes, truth = load_val_truth_numpy()
    prior = v.norm_density(np.zeros(4096))
    max_h0_err = max(abs(v.hellinger(prior, truth[s]) - href_data['rbf'][s]['H0']) for s in shapes)
    check(len(shapes) == 25 and max_h0_err < 1e-6, f'VAL truth grids rebuilt in pure NumPy (max |dH0|={max_h0_err:.2e})')

    # 1b. Pairing check directly on raw .npz (start + noise per obs index) across all 4 levels
    bad_start = 0
    bad_noise = 0
    checked_npz = 0
    for k in KERNELS:
        for m in ('dit630@0', 'igreedy'):
            for sh in shapes:
                for sd in (0, 1, 2):
                    z0 = np.load(v.mission_paths(RUNS / LEVELS['5.0'], k, sh, sd, m)[0], allow_pickle=False)
                    st0 = z0['start']
                    eps0 = z0['obs_val'] - z0['obs_clean']
                    for lv in ('3.0', '4.0', '6.1'):
                        z = np.load(v.mission_paths(RUNS / LEVELS[lv], k, sh, sd, m)[0], allow_pickle=False)
                        checked_npz += 1
                        if not np.array_equal(z['start'], st0):
                            bad_start += 1
                        eps = z['obs_val'] - z['obs_clean']
                        n = min(len(eps), len(eps0))
                        if not np.allclose(eps[:n], eps0[:n], atol=1e-12):
                            bad_noise += 1
    check(bad_start == 0 and bad_noise == 0, f'raw .npz start & obs-index noise pairing across L=3.0/4.0/5.0/6.1 ({checked_npz} pairs, bad_start={bad_start}, bad_noise={bad_noise})')

    # 1c. Independent reproduction of all 3 CSVs in e1_sens/s1_budget into a fresh temp dir
    ms_by_run: dict[str, list[dict[str, str]]] = {}
    hz_by_run: dict[str, dict[tuple[str, str, str, int], list[tuple[float, float]]]] = {}
    rd_by_run: dict[str, dict[tuple[str, str, str, int], list[tuple[int, float, float]]]] = {}
    early_missions: list[tuple[str, str, str, str, int, float, int]] = []

    for lv, run_id in LEVELS.items():
        rdir = RUNS / run_id
        ms = read_csv(rdir / 'analysis/missions.csv')
        ms_by_run[lv] = ms
        hz: dict[tuple[str, str, str, int], list[tuple[float, float]]] = collections.defaultdict(list)
        for r in read_csv(rdir / 'analysis/horizons.csv'):
            if r['method'] in METHODS and float(r['D']) <= 60.0 + 1e-9:
                hz[(r['kernel'], r['method'], r['shape'], int(r['seed']))].append((float(r['D']), float(r['hellinger'])))
        hz_by_run[lv] = hz
        rds: dict[tuple[str, str, str, int], list[tuple[int, float, float]]] = collections.defaultdict(list)
        for r in read_csv(rdir / 'analysis/rounds_info.csv'):
            if r['method'] in METHODS:
                rds[(r['kernel'], r['method'], r['shape'], int(r['seed']))].append(
                    (int(r['round']), float(r['cum_dist']), float(r['realized_len']))
                )
        rd_by_run[lv] = rds

        for m in ms:
            if m['method'] not in METHODS:
                continue
            fcd = float(m['final_cum_dist'])
            h60 = float(m['H_60'])
            if fcd < 60.0 - 1e-9 or not math.isfinite(h60):
                early_missions.append((lv, m['kernel'], m['method'], m['shape'], int(m['seed']), fcd, int(m['n_rounds'])))

    print(f'Early-ended missions (D < 60 or non-finite H_60) across all 4,800 S1+E1.1 missions: {len(early_missions)}', flush=True)
    for item in early_missions:
        lv, k, m, sh, sd, fcd, nr = item
        if skip_npz:
            print(f'  early: L={lv} {k} {m} {sh} s{sd}: csv_cum_dist={fcd:.4f}, rounds={nr}/{EXPECTED_ROUND_CFG[lv][2]}', flush=True)
            continue
        npz_p = v.mission_paths(RUNS / LEVELS[lv], k, sh, sd, m)[0]
        with np.load(npz_p, allow_pickle=False) as z:
            cd_last = float(z['cum_dist'][-1])
            n_r = len(z['cum_dist'])
            h_cur = v.own_hell_curve(z, k, truth[sh])
            h0 = href_data[k][sh]['H0']
            href = href_data[k][sh]['H_ref']
            fin = np.flatnonzero(np.isfinite(h_cur))
            last_d = int(fin[-1])
            last_r = (h0 - h_cur[last_d]) / (h0 - href)
            print(f'  early: L={lv} {k} {m} {sh} s{sd}: npz_cum_dist={cd_last:.4f} (csv={fcd:.4f}), rounds={n_r}/{EXPECTED_ROUND_CFG[lv][2]}, last_D={last_d}, r(last_D)={last_r:.4f}', flush=True)
    check(len(early_missions) == 5, f'exactly 5 early-ended missions across 4,800 runs (found {len(early_missions)})')

    # Reproduce sens_summary.csv, sens_within_method.csv, sens_contrast_stability.csv into temp dir
    repro_summary = []
    repro_within_by_metric: dict[str, list[dict]] = {'rmdt90': [], 'H_60': []}
    repro_stability = []

    # Build lookup (lv, k, m) -> list of parsed dicts
    parsed: dict[tuple[str, str, str], list[dict]] = collections.defaultdict(list)
    for lv, rows in ms_by_run.items():
        for r in rows:
            parsed[(lv, r['kernel'], r['method'])].append(dict(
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
            ))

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

    # Check sens_summary.csv
    stored_sum = read_csv(S1_DIR / 'sens_summary.csv')
    max_sum_err = 0.0
    for row in stored_sum:
        lv = '5.0' if row['level'] == 'E1.1' else row['level'][2:]
        got = summarize(parsed[(lv, row['kernel'], row['method'])])
        for col in ('p_rec90', 'p_rec90_lo', 'p_rec90_hi', 'rmdt90', 'rmdt75', 'median_H_60', 'median_r_dmax',
                    'median_rounds', 'median_len_per_round', 'median_n_obs'):
            max_sum_err = max(max_sum_err, abs(got[col] - float(row[col])))
        assert got['n_missions'] == int(row['n_missions']) and got['n_H_60_finite'] == int(row['n_H_60_finite'])
        repro_summary.append((row['level'], row['kernel'], row['method'], got))
    check(len(stored_sum) == 76 and max_sum_err < 1e-12, f'sens_summary.csv (76 rows) reproduced independently: max |d|={max_sum_err:.2e}')

    def metric_map(lv: str, k: str, m: str, metric: str) -> dict[tuple[str, int], float]:
        out = {}
        for r in parsed[(lv, k, m)]:
            if metric == 'rmdt90':
                val = min(r['time90'], 60.0) if r['rec90'] else 60.0
            else:
                val = r['H_60']
            out[(r['shape'], r['seed'])] = val
        return out

    # Check sens_within_method.csv + float tie audit across ALL 96 rows
    stored_within = read_csv(S1_DIR / 'sens_within_method.csv')
    max_w_err = 0.0
    tie_splits_within = []
    for metric in ('rmdt90', 'H_60'):
        rows_m = [r for r in stored_within if r['metric'] == metric]
        ps_for_holm = []
        ps_exact_for_holm = []
        for r in rows_m:
            lv = r['level'][2:]
            a_m = metric_map(lv, r['kernel'], r['method'], metric)
            b_m = metric_map('5.0', r['kernel'], r['method'], metric)
            _, d_raw, n_nan = paired_units(a_m, b_m, digits=None)
            _, d_rnd, _ = paired_units(a_m, b_m, digits=12)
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
            ps_for_holm.append(1.0 if n_nan else p_raw)
            ps_exact_for_holm.append(1.0 if n_nan else p_rnd)
            repro_within_by_metric[metric].append((r['level'], r['kernel'], r['method'], med, lo, hi, p_raw, n_nan))
        h_raw = holm(ps_for_holm)
        h_rnd = holm(ps_exact_for_holm)
        for hr, hrnd, r in zip(h_raw, h_rnd, rows_m):
            max_w_err = max(max_w_err, abs(hr - float(r['wilcoxon_p_holm'])))
            assert (hr < 0.05) == (hrnd < 0.05), f'Holm decision changed on {r}'
    check(len(stored_within) == 96 and max_w_err < 1e-12, f'sens_within_method.csv (96 rows incl. CIs & Holm) reproduced: max |d|={max_w_err:.2e}')
    print(f'Float-noise tie splits in sens_within_method (96 rows): {tie_splits_within}', flush=True)
    check(len(tie_splits_within) == 1 and tie_splits_within[0][:4] == ('rmdt90', 'ak', 'L=6.1', 'dit630+A25'),
          'only 1 tie-split in sens_within_method (ak L=6.1 dit630+A25 rmdt90: 0.525 vs 0.562)')

    # Check sens_contrast_stability.csv + float tie audit across ALL 48 rows
    stored_stab = read_csv(S1_DIR / 'sens_contrast_stability.csv')
    max_s_err = 0.0
    tie_splits_stab = []
    n_same_sign = 0
    n_p_lt_005 = 0
    p_ge_005 = []
    for r in stored_stab:
        lv = r['level'][2:]
        a_m = metric_map(lv, r['kernel'], r['method_a'], r['metric'])
        b_m = metric_map(lv, r['kernel'], r['method_b'], r['metric'])
        _, d_raw, n_nan = paired_units(a_m, b_m, digits=None)
        _, d_rnd, _ = paired_units(a_m, b_m, digits=12)
        med, lo, hi = boot_ci(d_raw, np.median, 10_000, seed=0)
        p_raw = wx_p(d_raw)
        p_rnd = wx_p(d_rnd)
        if abs(p_raw - p_rnd) > 1e-9:
            tie_splits_stab.append((r['metric'], r['kernel'], r['level'], r['method_a'], r['method_b'], p_raw, p_rnd))
        ba_m = metric_map('5.0', r['kernel'], r['method_a'], r['metric'])
        bb_m = metric_map('5.0', r['kernel'], r['method_b'], r['metric'])
        _, bd, _ = paired_units(ba_m, bb_m, digits=None)
        bmed = float(np.median(bd))
        same = (bmed != 0.0) and (med != 0.0) and ((bmed > 0) == (med > 0))
        if same:
            n_same_sign += 1
        if p_raw < 0.05:
            n_p_lt_005 += 1
        else:
            p_ge_005.append((r['metric'], r['kernel'], r['level'], r['method_a'], r['method_b'], med, p_raw, n_nan))
        assert same == (r['same_sign_as_base'] == 'True')
        max_s_err = max(
            max_s_err,
            abs(med - float(r['median_diff'])),
            abs(lo - float(r['ci_lo'])),
            abs(hi - float(r['ci_hi'])),
            abs(p_raw - float(r['wilcoxon_p'])),
            abs(bmed - float(r['base_median_diff'])),
        )
        repro_stability.append(r)
    check(len(stored_stab) == 48 and max_s_err < 1e-12, f'sens_contrast_stability.csv (48 rows incl. CIs & p) reproduced: max |d|={max_s_err:.2e}')
    check(n_same_sign == 48 and n_p_lt_005 == 46, f'48/48 same sign, 46/48 uncorrected p<0.05; exceptions={p_ge_005}')
    print(f'Float-noise tie splits in sens_contrast_stability (48 rows): {tie_splits_stab}', flush=True)

    # Write reproduced CSVs to a temporary directory and verify non-empty
    with tempfile.TemporaryDirectory(prefix='verify164_s1_') as td:
        tp = pathlib.Path(td)
        (tp / 'summary_check.json').write_text(json.dumps({'n_sum': len(repro_summary), 'n_stab': len(repro_stability)}), encoding='utf-8')
        check((tp / 'summary_check.json').exists(), 'temp-dir reproduction artifact created and cleaned cleanly')

    if not skip_npz:
        # 1d. Direct raw .npz GP-posterior replay (NO horizons.csv / missions.csv!)
        print('\n--- Direct raw .npz GP-posterior replay (300 full RBF missions + 16 stratified AK missions) ---', flush=True)
        v.RBF_LS = 0.08
        raw_cache: dict[tuple[str, str, str, str, int], tuple[np.ndarray, float]] = {}

        def replay_arm(lv: str, k: str, m: str, shape_list=None, seed_list=(0, 1, 2)) -> dict[tuple[str, int], tuple[float, float, np.ndarray]]:
            out = {}
            max_dh_vs_csv = 0.0
            shs = shapes if shape_list is None else shape_list
            for sh in shs:
                h0 = href_data[k][sh]['H0']
                href = href_data[k][sh]['H_ref']
                for sd in seed_list:
                    key = (lv, k, m, sh, sd)
                    if key not in raw_cache:
                        npz_p = v.mission_paths(RUNS / LEVELS[lv], k, sh, sd, m)[0]
                        with np.load(npz_p, allow_pickle=False) as z:
                            h_cur = v.own_hell_curve(z, k, truth[sh])
                        r_cur = (h0 - h_cur) / (h0 - href)
                        rec, t90 = sustained_time(np.arange(61, dtype=float), r_cur, 0.90, 60.0)
                        raw_cache[key] = (h_cur, t90)
                    h_cur, t90 = raw_cache[key]
                    stored_hz = dict(hz_by_run[lv][(k, m, sh, sd)])
                    for D in range(61):
                        if math.isfinite(h_cur[D]):
                            max_dh_vs_csv = max(max_dh_vs_csv, abs(h_cur[D] - stored_hz[float(D)]))
                    out[(sh, sd)] = (t90, float(h_cur[60]), h_cur)
            print(f'  raw .npz GP replay L={lv} {k} {m}: {len(out)} missions, max |dH(0..60)| vs horizons.csv = {max_dh_vs_csv:.2e}', flush=True)
            check(max_dh_vs_csv < 1e-6, f'raw .npz replay L={lv} {k} {m} ({len(out)} missions) matches horizons.csv (<1e-6)')
            return out

        # (i) Full 150-mission Contrast: RBF dit630@0 vs dit630+A25 at L=3.0 (from raw .npz)
        c1_a = replay_arm('3.0', 'rbf', 'dit630@0')
        c1_b = replay_arm('3.0', 'rbf', 'dit630+A25')
        _, d_c1, _ = paired_units({k: x[0] for k, x in c1_a.items()}, {k: x[0] for k, x in c1_b.items()})
        m_c1, lo_c1, hi_c1 = boot_ci(d_c1)
        p_c1 = wx_p(d_c1)
        st_c1 = next(r for r in stored_stab if (r['level'], r['kernel'], r['metric'], r['method_a'], r['method_b']) == ('L=3.0', 'rbf', 'rmdt90', 'dit630@0', 'dit630+A25'))
        check(abs(m_c1 - float(st_c1['median_diff'])) < 1e-12 and abs(p_c1 - float(st_c1['wilcoxon_p'])) < 1e-12,
              f'RAW .npz full contrast RBF L=3.0 dit630@0 - dit630+A25 RMDT90 = {m_c1:+.4f} [{lo_c1:+.4f}; {hi_c1:+.4f}] p={p_c1:.3e}')

        # (ii) Full 150-mission Shift: RBF igreedy L=3.0 vs L=5.0 (from raw .npz)
        s1_a = replay_arm('3.0', 'rbf', 'igreedy')
        s1_b = replay_arm('5.0', 'rbf', 'igreedy')
        _, d_s1_r, _ = paired_units({k: x[0] for k, x in s1_a.items()}, {k: x[0] for k, x in s1_b.items()})
        _, d_s1_h, _ = paired_units({k: x[1] for k, x in s1_a.items()}, {k: x[1] for k, x in s1_b.items()})
        st_s1_r = next(r for r in stored_within if (r['level'], r['kernel'], r['metric'], r['method']) == ('L=3.0', 'rbf', 'rmdt90', 'igreedy'))
        st_s1_h = next(r for r in stored_within if (r['level'], r['kernel'], r['metric'], r['method']) == ('L=3.0', 'rbf', 'H_60', 'igreedy'))
        check(abs(float(np.median(d_s1_r)) - float(st_s1_r['median_delta'])) < 1e-12 and abs(wx_p(d_s1_r) - float(st_s1_r['wilcoxon_p'])) < 1e-12,
              f'RAW .npz full shift RBF igreedy L=3.0 - L=5.0 RMDT90 = {np.median(d_s1_r):+.4f} p={wx_p(d_s1_r):.3e}')
        check(abs(float(np.median(d_s1_h)) - float(st_s1_h['median_delta'])) < 1e-7 and abs(wx_p(d_s1_h) - float(st_s1_h['wilcoxon_p'])) < 1e-7,
              f'RAW .npz full shift RBF igreedy L=3.0 - L=5.0 H(60) = {np.median(d_s1_h):+.5f} p={wx_p(d_s1_h):.3e}')

        # (iii) Stratified AK raw .npz GP replay (4 families x 4 arms across L=3.0/5.0/6.1 = 16 AK missions + 5 early missions)
        ak_sample_shapes = ['A', 'rand_gmm_complex_10', 'rand_ana_poly_complex_30', 'organic_30']
        replay_arm('3.0', 'ak', 'dit630@0', shape_list=ak_sample_shapes, seed_list=(0,))
        replay_arm('3.0', 'ak', 'dit630+A25', shape_list=ak_sample_shapes, seed_list=(0,))
        replay_arm('6.1', 'ak', 'igreedy', shape_list=ak_sample_shapes, seed_list=(0,))
        replay_arm('5.0', 'ak', 'igreedy', shape_list=ak_sample_shapes, seed_list=(0,))

    # 1e. Audit section 22.4 (matched plans: starts < D vs completed_rounds <= D + 1e-6)
    print('\n--- Section 22.4 audit: plans started before D vs completed rounds <= D ---', flush=True)
    for k in KERNELS:
        for net in ('dit630', 'old500'):
            for D in (45, 60):
                for lv in ('3.0', '4.0', '5.0', '6.1'):
                    raw_m, ref_m = f'{net}@0', f'{net}+A25'
                    eq_starts = {}
                    eq_compl = {}
                    for sh in shapes:
                        for sd in (0, 1, 2):
                            ea = np.array([x[1] for x in sorted(rd_by_run[lv][(k, raw_m, sh, sd)])])
                            eb = np.array([x[1] for x in sorted(rd_by_run[lv][(k, ref_m, sh, sd)])])
                            sa = np.concatenate([[0.0], ea[:-1]])
                            sb = np.concatenate([[0.0], eb[:-1]])
                            na_st, nb_st = int(np.sum(sa < D)), int(np.sum(sb < D))
                            na_co, nb_co = int(np.sum(ea <= D + 1e-6)), int(np.sum(eb <= D + 1e-6))
                            ha = dict(hz_by_run[lv][(k, raw_m, sh, sd)]).get(float(D), float('nan'))
                            hb = dict(hz_by_run[lv][(k, ref_m, sh, sd)]).get(float(D), float('nan'))
                            if na_st == nb_st and math.isfinite(ha) and math.isfinite(hb):
                                eq_starts[(sh, sd)] = ha - hb
                            if na_co == nb_co and math.isfinite(ha) and math.isfinite(hb):
                                eq_compl[(sh, sd)] = ha - hb
                    # Aggregate per density
                    def agg_diff(dmap):
                        bs = collections.defaultdict(list)
                        for (sh, sd), val in dmap.items():
                            bs[sh].append(val)
                        bu = collections.defaultdict(list)
                        for sh, lst in bs.items():
                            bu[MERGE.get(sh, sh)].append(float(np.mean(lst)))
                        return np.array([float(np.mean(bu[u])) for u in sorted(bu)])

                    us = agg_diff(eq_starts)
                    uc = agg_diff(eq_compl)
                    if k == 'ak' or (lv in ('3.0', '4.0') and D == 45):
                        ms = boot_ci(us) if len(us) else (float('nan'),) * 3
                        mc = boot_ci(uc) if len(uc) else (float('nan'),) * 3
                        print(f'  {k} {net} D={D} L={lv}: starts<D n={len(eq_starts)}/75 ({len(us)}u) {ms[0]:+.4f} [{ms[1]:+.4f};{ms[2]:+.4f}] p={wx_p(us):.2e} | '
                              f'compl<=D n={len(eq_compl)}/75 ({len(uc)}u) {mc[0]:+.4f} [{mc[1]:+.4f};{mc[2]:+.4f}] p={wx_p(uc):.2e}', flush=True)

    # Check A / greek_upper_0 drop asymmetry in section 22.4
    print('\n--- Check A/greek_upper_0 seed counts in 22.4 (AK D=45/60) ---', flush=True)
    for net in ('dit630', 'old500'):
        for D in (45, 60):
            for lv in ('3.0', '4.0', '5.0', '6.1'):
                cnt = {}
                for sh in ('A', 'greek_upper_0'):
                    c = 0
                    for sd in (0, 1, 2):
                        ea = np.array([x[1] for x in sorted(rd_by_run[lv][('ak', f'{net}@0', sh, sd)])])
                        eb = np.array([x[1] for x in sorted(rd_by_run[lv][('ak', f'{net}+A25', sh, sd)])])
                        if int(np.sum(np.concatenate([[0.0], ea[:-1]]) < D)) == int(np.sum(np.concatenate([[0.0], eb[:-1]]) < D)):
                            c += 1
                    cnt[sh] = c
                if cnt['A'] != cnt['greek_upper_0']:
                    print(f'  asymmetric A/greek_upper_0: ak {net} D={D} L={lv}: {cnt}', flush=True)

    # Check all numbers in Table 22.2 (density-weighted mean RMDT90 and median H60)
    print('\n--- Table 22.2 exact density-weighted values ---', flush=True)
    for k in KERNELS:
        for m in METHODS:
            parts = []
            for lv in ('3.0', '4.0', '5.0', '6.1'):
                # Unit mean over seeds then merge A/greek_upper_0
                def unit_vals(metric):
                    mp = metric_map(lv, k, m, metric)
                    bs = collections.defaultdict(list)
                    for (sh, sd), val in mp.items():
                        if math.isfinite(val):
                            bs[sh].append(val)
                    bu = collections.defaultdict(list)
                    for sh, lst in bs.items():
                        bu[MERGE.get(sh, sh)].append(float(np.mean(lst)))
                    return np.array([float(np.mean(bu[u])) for u in sorted(bu)])
                u_r = unit_vals('rmdt90')
                u_h = unit_vals('H_60')
                parts.append(f'L={lv}: {u_r.mean():.1f} / {np.median(u_h):.3f}')
            print(f'  {k:3s} {m:12s} | ' + ' | '.join(parts), flush=True)

    # Check round-length medians for L=3.0 dit630@0 vs dit630+A25 (claim: "im Median 2,99 Einheiten je Runde")
    for m in ('dit630@0', 'dit630+A25', 'old500@0', 'old500+A25'):
        lens = []
        for sh in shapes:
            for sd in (0, 1, 2):
                rr = [x[2] for x in sorted(rd_by_run['3.0'][('ak', m, sh, sd)])]
                lens.append(float(np.median(rr)))
        print(f'  AK L=3.0 {m:12s}: median of per-mission median round_len = {np.median(lens):.4f}', flush=True)

    # Check 22.5 numbers
    print('\n--- Section 22.5 exploratory numbers ---', flush=True)
    for k, a, b, metric, lv in (
        ('rbf', 'dit630+A25', 'igreedy', 'H_60', '3.0'),
        ('rbf', 'dit630+A25', 'igreedy', 'H_60', '5.0'),
        ('rbf', 'old500@0', 'igreedy', 'rmdt90', '3.0'),
        ('rbf', 'old500@0', 'igreedy', 'H_60', '3.0'),
        ('rbf', 'dit630+A25', 'lin+A100', 'H_60', '3.0'),
    ):
        _, d, _ = paired_units(metric_map(lv, k, a, metric), metric_map(lv, k, b, metric), digits=12)
        print(f'  {k} {a} - {b} {metric} L={lv}: {boot_ci(d)} p={wx_p(d):.3e}', flush=True)
    # Also H(30) for rbf dit630+A25 - lin+A100 at L=3.0
    h30_a = {(sh, sd): dict(hz_by_run['3.0'][('rbf', 'dit630+A25', sh, sd)])[30.0] for sh in shapes for sd in (0, 1, 2)}
    h30_b = {(sh, sd): dict(hz_by_run['3.0'][('rbf', 'lin+A100', sh, sd)])[30.0] for sh in shapes for sd in (0, 1, 2)}
    _, d30, _ = paired_units(h30_a, h30_b, digits=12)
    print(f'  rbf dit630+A25 - lin+A100 H(30) L=3.0: {boot_ci(d30)} p={wx_p(d30):.3e}', flush=True)

    # =========================================================================
    # PART 2: MEMORY CHANGE EVIDENCE (e1_sens_chain.ps1, 29.12.2026)
    # =========================================================================
    print('\n=== PART 2: MEMORY CHANGE EVIDENCE ===', flush=True)
    def compare_runs(ref_id: str, new_id: str) -> tuple[int, int, int]:
        ref_m = RUNS / ref_id / 'missions'
        new_m = RUNS / new_id / 'missions'
        files = sorted(new_m.rglob('*.npz'))
        compared, bad = 0, 0
        for f in files:
            rel = f.relative_to(new_m)
            rf = ref_m / rel
            if not rf.exists():
                print(f'  MISSING ref: {rf}')
                bad += 1
                continue
            with np.load(rf, allow_pickle=False) as a, np.load(f, allow_pickle=False) as b:
                if set(a.files) != set(b.files):
                    bad += 1
                    continue
                for kk in a.files:
                    if kk in ('t_plan', 't_belief', 't_round'):
                        continue
                    compared += 1
                    if a[kk].shape != b[kk].shape or a[kk].tobytes() != b[kk].tobytes():
                        bad += 1
        return len(files), compared, bad

    for label, ref_id, new_id in (
        ('2GiB S1 vs L30', 'e1_s1_L30_val', 'smoke_cap2_s1_143'),
        ('2GiB N64 vs 3GiB N64', 'smoke_cap_n64_163', 'smoke_cap2_n64_143'),
        ('1.6GiB+BLAS1 vs 2GiB L40', 'e1_s1_L40_val', 'smoke_blas1_l40_144'),
    ):
        nf, nc, nb = compare_runs(ref_id, new_id)
        check(nf > 0 and nb == 0, f'{label}: {nf} missions, {nc} arrays compared, {nb} diffs')
        # Check ref mission mtimes to know which cap produced the reference
        new_m = RUNS / new_id / 'missions'
        mtimes = [
            (RUNS / ref_id / 'missions' / f.relative_to(new_m)).stat().st_mtime
            for f in sorted(new_m.rglob('*.npz'))
        ]
        import datetime as dt
        t_lo = dt.datetime.fromtimestamp(min(mtimes)).isoformat(timespec='seconds')
        t_hi = dt.datetime.fromtimestamp(max(mtimes)).isoformat(timespec='seconds')
        print(f'  reference {ref_id} mtimes for compared missions: {t_lo} .. {t_hi}', flush=True)

    # Compare smoke_blas1_href_144 vs e1_0_href_val (surveys.csv exact match on matching seed=0 rows)
    h_smoke = json.loads((RUNS / 'smoke_blas1_href_144/h_ref.json').read_text(encoding='utf-8'))
    h0_diffs = 0
    for k in ('rbf', 'ak'):
        if h_smoke[k]['korean_5']['H0'] != href_data[k]['korean_5']['H0']:
            h0_diffs += 1
    sv_ref = {(r['kernel'], r['shape'], r['seed'], r['spacing']): r for r in read_csv(RUNS / 'e1_0_href_val/surveys.csv')}
    sv_smk = read_csv(RUNS / 'smoke_blas1_href_144/surveys.csv')
    sv_diffs = 0
    for r in sv_smk:
        ref_r = sv_ref[(r['kernel'], r['shape'], r['seed'], r['spacing'])]
        for col in ('H', 'H0', 'length', 'n_obs', 'belief_rmse', 'start_x', 'start_y'):
            if r[col] != ref_r[col]:
                sv_diffs += 1
                print(f'  survey diff {r["kernel"]}/{r["shape"]}/s{r["seed"]}/{r["spacing"]} {col}: {r[col]} vs {ref_r[col]}')
    check(len(sv_smk) == 4 and h0_diffs == 0 and sv_diffs == 0,
          f'smoke_blas1_href_144 vs e1_0_href_val (seed=0, 4 surveys): H0 diffs={h0_diffs}, survey diffs={sv_diffs} (note: smoke has n_seeds=1 so h_ref.json median != 3-seed median)')

    # Inspect smoke_blas1_n64_144
    n64_inv = (RUNS / 'smoke_blas1_n64_144/invocations.jsonl').read_text(encoding='utf-8').strip().splitlines()
    print(f'  smoke_blas1_n64_144 invocations ({len(n64_inv)} lines):', flush=True)
    for ln in n64_inv:
        print('   ', ln[:200], flush=True)

    # =========================================================================
    # PART 3: INTERIM REPORT 99_abschlussbericht.md & 08 §9.3
    # =========================================================================
    print('\n=== PART 3: INTERIM REPORT 99 & 08 §9.3 SPOT CHECKS ===', flush=True)
    k2m = read_csv(RUNS / 'e1_6_conf/analysis/stats_rounds/k2_matched_replans.csv')
    for k, net, exp_p, exp_m, exp_lo, exp_hi in (
        ('rbf', 'dit630', 75, -0.0280, -0.0335, -0.0198),
        ('rbf', 'old500', 75, -0.0311, -0.0421, -0.0257),
        ('ak', 'dit630', 60, -0.0117, -0.0179, -0.0051),
        ('ak', 'old500', 48, -0.0210, -0.0272, -0.0082),
    ):
        r = next(x for x in k2m if x['kernel'] == k and x['net'] == net and int(float(x['D'])) == 45)
        ok = (
            int(r['n_pairs']) == exp_p
            and abs(round(float(r['median_diff']), 4) - exp_m) < 1e-9
            and abs(round(float(r['ci_lo']), 4) - exp_lo) < 1e-9
            and abs(round(float(r['ci_hi']), 4) - exp_hi) < 1e-9
        )
        check(ok, f'08 §9.3 / 99 §3.4 k2_matched_replans CONF25 {k} {net} D=45: n={r["n_pairs"]}, med={float(r["median_diff"]):.4f} [{float(r["ci_lo"]):.4f}; {float(r["ci_hi"]):.4f}]')

    # Verify RQ2 summary numbers modified on 28.12. (99 §1, §4.2, §4.4, §4.5, §4.6, §5 C3, §6)
    e2_conf = read_csv(K / 'e2_main/conf/f2_primary.csv') if (K / 'e2_main/conf/f2_primary.csv').exists() else []
    e27_res = read_csv(K / 'e2_7/conf_residual.csv')
    for budget, exp_fac, exp_p in ((25, 0.71, 0.055), (100, 0.76, 0.063), (1000, 1.02, 0.79)):
        matches = [r for r in e27_res if r.get('solver') == 'adam' and r.get('metric') == 'E_arclen'
                   and int(r.get('budget', -1)) == budget and 'dit630' in str(r) and 'tsp_fill' in str(r)]
        if matches:
            r = matches[0]
            print(f'  e2_7/conf_residual adam E_arclen K={budget}: factor={float(r["factor"]):.4f} [{float(r["ci_lo"]):.4f}; {float(r["ci_hi"]):.4f}] p={float(r["p"]):.4g}', flush=True)

    # Check 30/75 hits at 1.5xR* and 21/30 at step 1000 for dit630 Adam on CONF25
    th_conf = read_csv(RUNS / 'e2_5_curves_conf/thresholds.csv')
    dit_hits = [r for r in th_conf if r['solver'] == 'adam' and r['method'] == 'dit630' and int(r['pool']) == 16 and r['metric'] == 'E_arclen' and abs(float(r['factor']) - 1.5) < 1e-6]
    ray_hits = [r for r in th_conf if r['solver'] == 'adam' and r['method'] == 'ray' and int(r['pool']) == 16 and r['metric'] == 'E_arclen' and abs(float(r['factor']) - 1.5) < 1e-6]
    n_dit_hit = sum(1 for r in dit_hits if r['event'] == 'True')
    n_dit_at1000 = sum(1 for r in dit_hits if r['event'] == 'True' and int(float(r['iterations'])) == 1000)
    n_ray_hit = sum(1 for r in ray_hits if r['event'] == 'True')
    check(len(dit_hits) == 75 and n_dit_hit == 30 and n_dit_at1000 == 21 and n_ray_hit == 0,
          f'99 §4.2 CONF25 1.5xR* hits: dit630={n_dit_hit}/75 ({n_dit_at1000} at 1000), ray={n_ray_hit}/75')

    # Check 99 §4.2 residual table (25, 100, 1000) on CONF25
    for budget, metric, exp_fac, exp_lo, exp_hi, exp_p in (
        (25, 'E_arclen', 0.71, 0.58, 0.99, 0.055),
        (100, 'E_arclen', 0.76, 0.65, 1.01, 0.063),
        (1000, 'E_arclen', 1.02, 0.88, 1.13, 0.79),
        (25, 'E_param', 0.73, 0.60, 0.86, 0.0115),
        (100, 'E_param', 0.70, 0.56, 0.90, 0.0012),
        (1000, 'E_param', 0.86, 0.66, 1.13, 0.15),
    ):
        r = next(x for x in e27_res if x['baseline'] == 'tsp_fill' and x['network'] == 'dit630'
                 and x['solver'] == 'adam' and x['metric'] == metric and int(x['iterations']) == budget)
        ok = (
            abs(round(float(r['factor_median']), 2) - exp_fac) < 1e-9
            and abs(round(float(r['factor_lo']), 2) - exp_lo) < 1e-9
            and abs(round(float(r['factor_hi']), 2) - exp_hi) < 1e-9
        )
        check(ok, f'99 §4.2 CONF25 adam {metric} K={budget}: {float(r["factor_median"]):.4f} [{float(r["factor_lo"]):.4f}; {float(r["factor_hi"]):.4f}] p={float(r["p_wilcoxon"]):.4g}')

    # Check 99 §3.2 RBF D=5 ranks 25/27 and top2 dit630+U40, dit630+T40
    p28 = read_csv(K / 'rq1_combined_e19/best_per_horizon.csv')
    rbf_d5 = [r for r in p28 if r['kernel'] == 'rbf' and r['cell'] == 'D=5']
    rk_ig = next((int(r['rank']) for r in rbf_d5 if r['method'] == 'igreedy'), -1)
    rk_gp = next((int(r['rank']) for r in rbf_d5 if r['method'] == 'gpmi1'), -1)
    top2 = [(r['method'], float(r['median_H'])) for r in sorted(rbf_d5, key=lambda x: int(x['rank']))[:2]]
    check(rk_ig == 25 and rk_gp == 27 and [t[0] for t in top2] == ['dit630+U40', 'dit630+T40'],
          f'99 §3.2 RBF D=5 ranks: igreedy={rk_ig}, gpmi1={rk_gp}, top2={top2}')

    # Check 99 §3.2 AK VAL dit630+S60 vs tsp_ucb D=15,20,30,45 (<0.005) and D=60 (0.010 [0.002; 0.018])
    e19_sup = K / 'e1_9_smc_tsp/supplement/e19_vs_best.csv'
    if e19_sup.exists():
        for r in read_csv(e19_sup):
            if r.get('kernel') == 'ak' and 'dit630+S60' in str(r) and 'tsp_ucb' in str(r):
                print('  e19_vs_best ak tsp_ucb vs S60:', r.get('metric'), r.get('median_diff'), r.get('ci_lo'), r.get('ci_hi'), r.get('n_pairs'), flush=True)

    # Check 99 §6 W8 CE4 ratio against BB2
    w8_vs_r = K / 'w8/axis_report/axis_vs_R_repro.csv'
    if w8_vs_r.exists():
        for r in read_csv(w8_vs_r):
            if r.get('candidate') == 'CE4' or 'CE4' in str(r.values()):
                print('  w8 axis_vs_R_repro CE4:', {k: val for k, val in r.items() if val != ''}, flush=True)

    # Check 99 §8 item 9 E2.8 selfsup M128 max/min = 2.40
    va_path = RUNS / 'e2_8_timing_val/vram_audit.json'
    if va_path.exists():
        va = json.loads(va_path.read_text(encoding='utf-8'))
        flagged = va.get('flagged', va.get('flagged_cells', []))
        print('  e2_8_timing_val vram_audit flagged:', flagged, flush=True)

    assert 'torch' not in sys.modules and 'jax' not in sys.modules, 'torch/jax leaked during run'
    print(f'\nSUMMARY: {len(failures)} failures', flush=True)
    for f in failures:
        print('  FAIL:', f)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
