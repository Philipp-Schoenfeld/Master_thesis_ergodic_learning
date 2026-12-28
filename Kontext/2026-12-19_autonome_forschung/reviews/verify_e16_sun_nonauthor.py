"""Independent non-author result verification of E1.6-Sun (Sun FM-Stein on CONF25, #143).

CPU-only, single-threaded, strictly read-only on all run/archive folders.
Does NOT import analyze_e16_sun.py, e1_6_sun_supplement.py, analyze_e1_truth.py,
analyze_e1_info.py, or analyze_rq1_combined.py.

Verifies directly from raw mission files (.npz / .json), manifest.json, rounds.csv,
h_ref.json, logs, and the committed CSVs under e1_6_sun_conf/:
  1. Manifest & config parity with e1_6_conf and e1_8_gpmi_conf; 450/450 mission
     completeness, start/ds/noise pairing; short-window missions audit; 0 s GPU overlap.
  2. Independent NumPy/SciPy GP posterior H(D) (D=0..60) on a stratified sample of RBF
     and AK missions (including all short-window and unrecovered AK missions).
  3. Independent sustained recovery (RMDT90, RMDT95, mean RMDT90, H_mean) from
     horizons.csv + h_ref.json, and round-end recovery (RMRT90 at K=12) directly from
     raw .npz mu grids.
  4. Independent E_truth(60) directly from raw .npz path_xy (96x96 cosine midpoint
     quadrature, scale 300, arc-length weighted, truncated at D=60) for all 8 methods
     on CONF25 (450 E1.6-Sun + 900 E1.6-CONF compared arms = 1,350 missions), plus
     full-path E_truth on the early-ended mission(s) and exact worst-case vs DP bound.
  5. All 15 registered confirmatory tests (F-E16-SUN-RMDT, F-E16-SUN-ETRUTH,
     F-E16-SUN-S20), acceptance verdict, 27 secondary contrasts, 16 method summary rows,
     and 32 family rows.
  6. All post-hoc / exploratory claims in 08_rq1_e1_1.md §21.3 and 99_abschlussbericht.md
     (vs gpmi1, horizon rankings D in {5,10,15,20,30,45,60}, H@round12, S20 vs S60,
     lin+S60 vs dit630@0, planning time reductions).

Usage:
    $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:CUDA_VISIBLE_DEVICES='-1'; $env:PYTORCH_NVML_BASED_CUDA_CHECK='1'
    .venv/Scripts/python.exe -u Kontext/2026-12-19_autonome_forschung/reviews/verify_e16_sun_nonauthor.py
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import json
import math
import pathlib
import re
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import wilcoxon

K = pathlib.Path(__file__).resolve().parents[1]
REPO = K.parents[1]
BASE = K / 'runs/e1_6_conf'
EXT = K / 'runs/e1_6_sun_conf'
GPMI = K / 'runs/e1_8_gpmi_conf'
HREF_PATH = K / 'runs/e1_0_href_conf/h_ref.json'
OUT_DIR = K / 'e1_6_sun_conf'

sys.path.insert(0, str(REPO / 'thesis_architecture'))
sys.path.insert(0, str(REPO / 'thesis_architecture' / 'evaluation_full_matrix'))

G64 = np.linspace(0.0, 1.0, 64)
GRID64 = np.stack(np.meshgrid(G64, G64, indexing='xy'), -1).reshape(-1, 2)
NOISE_STD = 0.05
RBF_LS = 0.08
SUN_METHODS = ('dit630+S60', 'dit630+S20', 'lin+S60')
BASE_METHODS = ('dit630@0', 'dit630+A25', 'igreedy', 'lawn', 'lin+A100')
ALL_8 = SUN_METHODS + BASE_METHODS
SHOW_RMRT = ('dit630+S60', 'dit630+S20', 'lin+S60', 'dit630@0', 'igreedy', 'gpmi1')


def rd(path: pathlib.Path) -> list[dict[str, str]]:
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def iter_csv(path: pathlib.Path):
    with open(path, encoding='utf-8', newline='') as f:
        yield from csv.DictReader(f)


def mission_paths(run_dir: pathlib.Path, kernel: str, shape: str, seed: int, method: str):
    safe = lambda s: ''.join(c if (c.isalnum() or c in '-_') else '_' for c in str(s))  # noqa: E731
    d = run_dir / 'missions' / kernel / safe(shape)
    stem = f's{seed}__{safe(method)}'
    return d / f'{stem}.npz', d / f'{stem}.json'


def resample_96_to_64(grid96: np.ndarray) -> np.ndarray:
    from scipy.interpolate import RegularGridInterpolator
    ax = np.linspace(0.0, 1.0, grid96.shape[0])
    interp = RegularGridInterpolator((ax, ax), np.asarray(grid96, dtype=np.float64), bounds_error=False, fill_value=0.0)
    # GRID64 is (x, y) in [0,1]^2; grid96 is indexed [y, x]
    return interp(np.stack([GRID64[:, 1], GRID64[:, 0]], axis=1)).reshape(64, 64)


def norm_density(m: np.ndarray) -> np.ndarray:
    m = np.clip(np.asarray(m, dtype=np.float64), 0.0, None).ravel()
    s = float(m.sum())
    q = m / s if s > 0.0 else np.full(m.size, 1.0 / m.size)
    return 0.999 * q + 0.001 / m.size


def hellinger(p: np.ndarray, q: np.ndarray) -> float:
    return math.sqrt(max(0.0, 0.5 * float(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2))))


def sqd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.clip((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2.0 * (a @ b.T), 0.0, None)


def k_rbf(a: np.ndarray, b: np.ndarray, _st=None) -> np.ndarray:
    return np.exp(-0.5 * sqd(a, b) / (RBF_LS ** 2))


def k_ak(a: np.ndarray, b: np.ndarray, st: dict[str, np.ndarray]) -> np.ndarray:
    a = 2.0 * a - 1.0
    b = 2.0 * b - 1.0

    def z(x: np.ndarray) -> np.ndarray:
        h = np.tanh(x @ st['nn_w1'][0] + st['nn_b1'][0])
        h = np.tanh(h @ st['nn_w2'][0] + st['nn_b2'][0])
        o = h @ st['nn_w3'][0] + st['nn_b3'][0]
        e = np.exp(o - o.max(1, keepdims=True))
        e /= e.sum(1, keepdims=True)
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    za, zb = z(a), z(b)
    d2 = sqd(a, b)
    mix = np.zeros_like(d2)
    for p, ls in enumerate(st['lengthscales']):
        mix = mix + (za[:, p:p + 1] * zb[:, p][None]) * np.exp(-0.5 * d2 / (float(ls) ** 2))
    amp = math.log1p(math.exp(float(st['raw_amplitude'][0])))
    return amp * (za @ zb.T) * mix


def own_hell_curve(z, kernel: str, pt: np.ndarray) -> np.ndarray:
    X, y, cum, end = z['obs_xy'], z['obs_val'], z['obs_cum_dist'], z['cum_dist']
    H = np.full(61, np.nan)
    if kernel == 'rbf':
        nmax = int((cum <= 60.0 + 2e-9).sum())
        if nmax > 0:
            Xn, yn = X[:nmax], y[:nmax]
            L = np.linalg.cholesky(k_rbf(Xn, Xn) + (NOISE_STD ** 2) * np.eye(nmax))
            b = solve_triangular(L, yn, lower=True)
            # Chunk grid columns (512 at a time) to keep peak RAM tiny
            A = np.empty((nmax, len(GRID64)), dtype=np.float64)
            for j0 in range(0, len(GRID64), 512):
                j1 = min(j0 + 512, len(GRID64))
                A[:, j0:j1] = solve_triangular(L, k_rbf(Xn, GRID64[j0:j1]), lower=True)
        for D in range(61):
            if D > float(end[-1]) + 1e-9:
                break
            n = int((cum <= D + 2e-9).sum())
            mean = np.zeros(len(GRID64)) if n == 0 else (b[:n] @ A[:n])
            H[D] = hellinger(norm_density(mean), pt)
    else:
        groups: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
        for D in range(61):
            if D > float(end[-1]) + 1e-9:
                break
            n = int((cum <= D + 2e-9).sum())
            done = int((end <= D + 1e-9).sum())
            groups[done].append((D, n))
        for g, items in groups.items():
            pre = 'ak_rinit__' if g == 0 else f'ak_r{g - 1}__'
            st = {kk[len(pre):]: z[kk] for kk in z.files if kk.startswith(pre)}
            ns = sorted({n for _, n in items})
            nmax = max(ns)
            if nmax == 0:
                means = {0: np.zeros(len(GRID64))}
            else:
                Xn, yn = X[:nmax], y[:nmax]
                L = np.linalg.cholesky(k_ak(Xn, Xn, st) + (NOISE_STD ** 2) * np.eye(nmax))
                b = solve_triangular(L, yn, lower=True)
                A = np.empty((nmax, len(GRID64)), dtype=np.float64)
                for j0 in range(0, len(GRID64), 512):
                    j1 = min(j0 + 512, len(GRID64))
                    A[:, j0:j1] = solve_triangular(L, k_ak(Xn, GRID64[j0:j1], st), lower=True)
                means = {m: (np.zeros(len(GRID64)) if m == 0 else b[:m] @ A[:m]) for m in ns}
            for D, n in items:
                H[D] = hellinger(norm_density(means[n]), pt)
    return H


def truncate_path(path: np.ndarray, dmax: float) -> np.ndarray:
    p = np.asarray(path, dtype=np.float64)
    if len(p) < 2:
        return p
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= dmax + 1e-12:
        return p
    k = int(np.searchsorted(cum, dmax, side='right')) - 1
    rem = dmax - cum[k]
    t = rem / max(seg[k], 1e-15)
    last = p[k] + t * (p[k + 1] - p[k])
    return np.vstack([p[:k + 1], last[None]])


def own_phi_k(truth_96: np.ndarray) -> np.ndarray:
    g = np.linspace(0.0, 1.0, truth_96.shape[0])
    ks = np.arange(10, dtype=np.float64)
    w = np.asarray(truth_96, dtype=np.float64)
    w = w / w.sum()
    cx = np.cos(math.pi * g[:, None] * ks[None, :])
    cy = np.cos(math.pi * g[:, None] * ks[None, :])
    return (cx.T @ w.T) @ cy


def earc_from_path(path: np.ndarray, phi_k: np.ndarray) -> float:
    p = np.asarray(path, dtype=np.float64)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 1e-12:
        return float('nan')
    mid = 0.5 * (p[:-1] + p[1:])
    w = seg / total
    ks = np.arange(10, dtype=np.float64)
    cx = np.cos(math.pi * mid[:, 0:1] * ks[None, :])
    cy = np.cos(math.pi * mid[:, 1:2] * ks[None, :])
    ck = (cx * w[:, None]).T @ cy
    k1, k2 = np.meshgrid(ks, ks, indexing='ij')
    lam = (1.0 + k1 ** 2 + k2 ** 2) ** (-1.5)
    return float(300.0 * np.sum(lam * ((ck - phi_k) ** 2)))


def cluster_boot_ci(vals: np.ndarray, stat='median', n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    fn = np.median if stat == 'median' else np.mean
    est = float(fn(v))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    bs = fn(v[idx], axis=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return est, float(lo), float(hi)


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def exact_wilcoxon_tail_dp(n: int, w_max: int) -> float:
    c = np.zeros(n * (n + 1) // 2 + 1, dtype=np.float64)
    c[0] = 1.0
    for i in range(1, n + 1):
        c[i:] += c[:-i]
    return float(c[:w_max + 1].sum() / (2 ** n))


def family_of(shape: str) -> str:
    if 'glyph' in shape or shape.startswith('conf_U'):
        return 'glyph'
    if 'gmm' in shape:
        return 'gmm'
    if 'ana_poly' in shape:
        return 'ana_poly'
    if 'organic' in shape:
        return 'organic'
    raise ValueError(shape)


def check_gpu_overlap():
    print('=== 1. GPU OVERLAP & TIMELINE AUDIT ===')
    sun_log = (K / 'runs/logs/e1_6_sun_chain.log').read_text(encoding='utf-8', errors='replace')
    w8_log = (K / 'runs/logs/w8_full_chain.log').read_text(encoding='utf-8', errors='replace')
    ext_log = (K / 'runs/logs/ext_sequence.log').read_text(encoding='utf-8', errors='replace')
    e19c_log = (K / 'runs/logs/e1_9_conf_chain.log').read_text(encoding='utf-8', errors='replace')

    for name, txt in [('e1_6_sun_chain.log', sun_log), ('w8_full_chain.log', w8_log),
                      ('ext_sequence.log', ext_log), ('e1_9_conf_chain.log', e19c_log)]:
        lines = [ln for ln in txt.splitlines() if any(k in ln for k in ('[e16sun]', '[w8full]', '[ext]', '[e19conf]', '[relay_detach]'))]
        print(f'  [{name}] key lines ({len(lines)}):')
        for ln in lines[-12:]:
            print('   ', ln)

    # Check mission file mtime span for e1_6_sun_conf
    npzs = sorted((EXT / 'missions').rglob('*.npz'))
    mtimes = [dt.datetime.fromtimestamp(p.stat().st_mtime) for p in npzs]
    print(f'  e1_6_sun_conf .npz count = {len(npzs)}, mtime span: {min(mtimes).isoformat(timespec="seconds")} .. {max(mtimes).isoformat(timespec="seconds")}')


def main():
    check_gpu_overlap()

    print('\n=== 2. MANIFEST, COMPLETENESS, PAIRING & SHORT-WINDOW AUDIT ===')
    m_base = json.loads((BASE / 'manifest.json').read_text(encoding='utf-8'))
    m_ext = json.loads((EXT / 'manifest.json').read_text(encoding='utf-8'))
    cb, ce = m_base['identity']['config'], m_ext['identity']['config']
    shared_cfg = ('belief', 'd_max', 'ds', 'kappa0', 'kappa1', 'max_rounds', 'nominal_rounds',
                  'obstacles', 'planner', 'protocol', 'seg_budget', 'sensor', 'shape_set',
                  'solver', 'start_box', 'truth_sha256', 'w_obstacle')
    for k in shared_cfg:
        assert cb.get(k) == ce.get(k), f'Config mismatch on {k}: {cb.get(k)} vs {ce.get(k)}'
    assert m_base['identity']['checkpoints'] == m_ext['identity']['checkpoints'], 'Checkpoint hash mismatch'
    shared_code = sorted(set(m_base['identity']['code']) & set(m_ext['identity']['code']))
    code_diffs = [c for c in shared_code if m_base['identity']['code'][c] != m_ext['identity']['code'][c]]
    assert not code_diffs, f'Shared code hash mismatch: {code_diffs}'
    shapes_list = sorted(ce['truth_sha256'])
    print(f'  Config, checkpoint & shared code ({len(shared_code)} files) parity with e1_6_conf: EXACT (0 diffs); shapes={len(shapes_list)}')
    print(f'  git={m_ext["git"]}, status.json={json.loads((EXT / "status.json").read_text(encoding="utf-8"))}')

    from research_2026_12 import confirm_shapes
    truth_grids_96 = dict(confirm_shapes.load_conf25(96))
    assert sorted(truth_grids_96) == shapes_list
    pt_map = {s: norm_density(resample_96_to_64(g)) for s, g in truth_grids_96.items()}

    # Pair check across all 450 missions
    max_start_diff = 0.0
    max_ds_err = 0.0
    max_noise_diff = 0.0
    short_missions = []
    contended_rounds = 0
    total_rounds = 0

    for k in ('rbf', 'ak'):
        for s in shapes_list:
            for seed in (0, 1, 2):
                b_npzp, b_jp = mission_paths(BASE, k, s, seed, 'dit630@0')
                b_json = json.loads(b_jp.read_text(encoding='utf-8'))
                b_start = np.asarray(b_json['start'], dtype=np.float64)
                with np.load(b_npzp) as b_npz:
                    b_y0 = float(b_npz['obs_val'][0])
                    b_x0 = np.asarray(b_npz['obs_xy'][0], dtype=np.float64)
                for meth in SUN_METHODS:
                    npzp, jp = mission_paths(EXT, k, s, seed, meth)
                    assert jp.exists() and npzp.exists(), f'Missing {jp}'
                    ej = json.loads(jp.read_text(encoding='utf-8'))
                    max_start_diff = max(max_start_diff, float(np.max(np.abs(np.asarray(ej['start']) - b_start))))
                    with np.load(npzp) as ez:
                        # First obs is at start -> identical x0 and identical noise -> identical y0
                        if np.max(np.abs(ez['obs_xy'][0] - b_x0)) < 1e-12:
                            max_noise_diff = max(max_noise_diff, abs(float(ez['obs_val'][0]) - b_y0))
                        # Check obs spacing ds = 5/64
                        ocum = np.asarray(ez['obs_cum_dist'], dtype=np.float64)
                        if len(ocum) > 2:
                            diffs = np.diff(ocum)
                            max_ds_err = max(max_ds_err, float(np.max(np.abs(diffs - (5.0 / 64.0)))))
                        if float(ez['cum_dist'][-1]) < 60.0 - 1e-9:
                            short_missions.append((k, meth, s, seed, float(ez['cum_dist'][-1]), int(len(ez['cum_dist'])), ej.get('stop_reason')))
                    for r in ej.get('rounds', []):
                        total_rounds += 1
                        if r.get('contended'):
                            contended_rounds += 1

    print(f'  450/450 missions complete; max |start diff| = {max_start_diff:.3e}; max |obs0 noise diff| = {max_noise_diff:.3e}; max |ds diff| = {max_ds_err:.3e}')
    print(f'  contended rounds = {contended_rounds}/{total_rounds}')
    print(f'  short missions (final_cum_dist < 60): {len(short_missions)}')
    for sm in short_missions:
        print('   ', sm)

    print('\n=== 3. INDEPENDENT GP POSTERIOR H(D) CHECK ===')
    if '--skip-gp' not in sys.argv:
        m_ext_rows = rd(EXT / 'analysis/missions.csv')
        unrec_ak = [(r['kernel'], r['method'], r['shape'], int(r['seed'])) for r in m_ext_rows if r['kernel'] == 'ak' and r['rec90'] != 'True']
        rep_shapes = ['conf_U0411', 'conf_gmm_900000', 'conf_ana_poly_complex_900011', 'conf_organic_900015']
        rbf_sample = [('rbf', m, s, 0) for s in rep_shapes for m in SUN_METHODS]
        # 10 AK missions: all 4 families, all 3 methods, all 3 short-window missions + 3 non-short unrecovered
        ak_unrec_nonshort = [x for x in unrec_ak if (x[0], x[1], x[2], x[3]) not in {(k, m, s, sd) for (k, m, s, sd, *_r) in short_missions}]
        ak_sample = list(dict.fromkeys(
            [('ak', 'dit630+S60', 'conf_U0411', 0), ('ak', 'dit630+S20', 'conf_gmm_900000', 0),
             ('ak', 'lin+S60', 'conf_ana_poly_complex_900011', 0), ('ak', 'dit630+S60', 'conf_organic_900015', 0)] +
            [(k, m, s, sd) for (k, m, s, sd, *_r) in short_missions] +
            ak_unrec_nonshort[:3]
        ))
        sample_set = set(rbf_sample + ak_sample)
        horiz_ext = collections.defaultdict(dict)
        for row in iter_csv(EXT / 'analysis/horizons.csv'):
            key = (row['kernel'], row['method'], row['shape'], int(row['seed']))
            if key in sample_set:
                horiz_ext[key][int(round(float(row['D'])))] = float(row['hellinger'])
        rinfo_ext = collections.defaultdict(dict)
        for row in iter_csv(EXT / 'analysis/rounds_info.csv'):
            key = (row['kernel'], row['method'], row['shape'], int(row['seed']))
            if key in sample_set:
                rinfo_ext[key][int(row['round'])] = float(row['hellinger_end'])

        max_h_rbf = 0.0
        max_h_ak = 0.0
        max_mu_err = 0.0
        for k, m, s, sd in rbf_sample + ak_sample:
            npzp, _ = mission_paths(EXT, k, s, sd, m)
            with np.load(npzp) as z:
                H_own = own_hell_curve(z, k, pt_map[s])
                h_csv = horiz_ext[k, m, s, sd]
                for D, v in h_csv.items():
                    if np.isfinite(v):
                        err = abs(H_own[D] - v)
                        if k == 'rbf':
                            max_h_rbf = max(max_h_rbf, err)
                        else:
                            max_h_ak = max(max_h_ak, err)
                mus = z['mu']
                for r_idx in range(len(mus) - 1):
                    hr = hellinger(norm_density(mus[r_idx + 1]), pt_map[s])
                    max_mu_err = max(max_mu_err, abs(hr - rinfo_ext[k, m, s, sd][r_idx]))
        del horiz_ext, rinfo_ext
        print(f'  RBF GP posterior check ({len(rbf_sample)} missions): max |H_own - horizons.csv| = {max_h_rbf:.3e}')
        print(f'  AK  GP posterior check ({len(ak_sample)} missions, incl. all {len(short_missions)} short & 3 non-short unrec): max |H_own - horizons.csv| = {max_h_ak:.3e}')
        print(f'  Raw .npz mu vs rounds_info.csv hellinger_end: max |err| = {max_mu_err:.3e}')
    else:
        print('  [skipped via --skip-gp]')

    print('\n=== 4. SUSTAINED RECOVERY (RMDT90/95, H_mean, RMRT90) ===')
    href = json.loads(HREF_PATH.read_text(encoding='utf-8'))
    # Build per-mission metrics for all three runs
    runs_map = {'e1_6_conf': BASE, 'e1_8_gpmi_conf': GPMI, 'e1_6_sun_conf': EXT}
    rec90_map = {}
    rec95_map = {}
    rmdt90_map = {}
    hmean_map = {}
    h_by_d = collections.defaultdict(dict)  # (D, k, m) -> (s, sd) -> H
    h_r12 = collections.defaultdict(dict)   # (k, m) -> (s, sd) -> H_end(round 11)
    tplan_clean = collections.defaultdict(list)
    tplan_all = collections.defaultdict(list)
    nrounds_map = collections.defaultdict(list)
    fdist_map = collections.defaultdict(list)
    last_obs_map = {}
    rmrt90_raw = collections.defaultdict(list)  # (k, m) -> list of (s, sd, rmrt, rec)

    max_rmdt_csv_err = 0.0
    for rname, rdir in runs_map.items():
        h_grp = collections.defaultdict(dict)
        for row in iter_csv(rdir / 'analysis/horizons.csv'):
            key = (row['kernel'], row['method'], row['shape'], int(row['seed']))
            h_grp[key][int(round(float(row['D'])))] = float(row['hellinger'])
        for row in iter_csv(rdir / 'analysis/rounds_info.csv'):
            if int(row['round']) == 11:
                h_r12[row['kernel'], row['method']][row['shape'], int(row['seed'])] = float(row['hellinger_end'])
        for row in iter_csv(rdir / 'analysis/missions.csv'):
            k, m, s, sd = row['kernel'], row['method'], row['shape'], int(row['seed'])
            key = (k, m, s, sd)
            h0 = h_grp[key][0]
            hr = float(href[k][s]['H_ref'])
            denom = h0 - hr
            ds = sorted(d for d in h_grp[key] if 0 <= d <= 60 and np.isfinite(h_grp[key][d]))
            rs = [(h0 - h_grp[key][d]) / denom for d in ds]
            # Sustained recovery at 0.90 and 0.95 (administratively censored if last_observed < 60)
            adm_cens = float(row['last_observed']) < 60.0 - 1e-9
            for thr, rec_d, t_d in [(0.90, rec90_map, rmdt90_map), (0.95, rec95_map, None)]:
                hit = None
                if not adm_cens:
                    for i in range(len(ds)):
                        if all(r >= thr for r in rs[i:]):
                            hit = float(ds[i])
                            break
                rec = (not adm_cens) and (hit is not None)
                rec_d[key] = rec
                if t_d is not None:
                    t_d[key] = hit if rec else 60.0
                    csv_rec = (row['rec90'] == 'True')
                    csv_t = min(float(row['time90']), 60.0) if csv_rec else 60.0
                    assert rec == csv_rec, f'rec90 mismatch on {key}: own={rec} csv={csv_rec}'
                    max_rmdt_csv_err = max(max_rmdt_csv_err, abs(t_d[key] - csv_t))
                    if rname == 'e1_6_sun_conf' and adm_cens:
                        r_last = rs[-1] if rs else float('nan')
                        hit_pre = next((float(ds[i]) for i in range(len(ds)) if all(r >= 0.90 for r in rs[i:])), None)
                        print(f'    [short-window r-curve] {k} {m} {s} s{sd}: last_D={ds[-1]} r_last={r_last:.4f} pre_sustained_90={hit_pre}')
            h160 = [h_grp[key][d] for d in range(1, 61) if d in h_grp[key] and np.isfinite(h_grp[key][d])]
            hmean_map[key] = float(np.mean(h160))
            for D in (5, 10, 15, 20, 30, 45, 60):
                if D in h_grp[key] and np.isfinite(h_grp[key][D]):
                    h_by_d[D, k, m][s, sd] = h_grp[key][D]
            last_obs_map[key] = float(row['last_observed'])
            nrounds_map[k, m].append(int(row['n_rounds']))
            fdist_map[k, m].append(float(row['final_cum_dist']))
            # Planning times & raw RMRT90 from .npz/.json for SHOW_RMRT + ALL_8
            if m in ALL_8 or m == 'gpmi1':
                npzp_m, jp_m = mission_paths(rdir, k, s, sd, m)
                ej = json.loads(jp_m.read_text(encoding='utf-8'))
                m_cont = (row.get('contended', 'False') == 'True')
                for rr in ej.get('rounds', []):
                    pt_s = float(rr['t_plan'])
                    tplan_all[k, m].append(pt_s)
                    if (not m_cont) and (not rr.get('contended')):
                        tplan_clean[k, m].append(pt_s)
                if m in SHOW_RMRT:
                    with np.load(npzp_m) as ez:
                        mus = ez['mu'][1:13]
                        assert len(mus) == 12, f'Expected >=12 rounds on {key}'
                        h_ends = [hellinger(norm_density(mus[i]), pt_map[s]) for i in range(12)]
                    r_ends = [(h0 - hv) / denom for hv in h_ends]
                    hit_r = None
                    for i in range(12):
                        if all(rv >= 0.90 for rv in r_ends[i:]):
                            hit_r = i + 1
                            break
                    rmrt90_raw[k, m].append((s, sd, float(hit_r) if hit_r is not None else 12.0, hit_r is not None))

    print(f'  rec90/RMDT90 direct check across 1,800 missions: max |err vs missions.csv| = {max_rmdt_csv_err:.3e}')
    print('  RMRT90 (directly from raw .npz mu grids, K=12):')
    for k in ('rbf', 'ak'):
        for m in SHOW_RMRT:
            by_s = collections.defaultdict(list)
            n_rec = 0
            for s, sd, val_r, rec in rmrt90_raw[k, m]:
                by_s[s].append(val_r)
                n_rec += int(rec)
            unit_means = np.array([np.mean(by_s[s]) for s in sorted(by_s)])
            est, lo, hi = cluster_boot_ci(unit_means, stat='mean', n_boot=10_000, seed=0)
            rmdt_mean = float(np.mean([rmdt90_map[k, m, s, sd] for s in shapes_list for sd in (0, 1, 2)]))
            print(f'    {k:3s} {m:10s}: RMRT90={est:.3f} [{lo:.3f}; {hi:.3f}] rec={n_rec}/75 | mean RMDT90={rmdt_mean:.3f}')

    print('\n=== 5. INDEPENDENT E_TRUTH(60) FROM RAW .NPZ PATH_XY ===')
    phik_map = {s: own_phi_k(truth_grids_96[s]) for s in shapes_list}
    earc60_map = {}
    for rname, rdir, mlist in [('e1_6_sun_conf', EXT, SUN_METHODS), ('e1_6_conf', BASE, BASE_METHODS)]:
        for k in ('rbf', 'ak'):
            for m in mlist:
                for s in shapes_list:
                    for sd in (0, 1, 2):
                        key = (k, m, s, sd)
                        if last_obs_map[key] < 60.0 - 1e-9:
                            earc60_map[key] = float('nan')
                            continue
                        npzp_e, _ = mission_paths(rdir, k, s, sd, m)
                        with np.load(npzp_e) as z:
                            p60 = truncate_path(z['path_xy'], 60.0)
                        earc60_map[key] = earc_from_path(p60, phik_map[s])
    print(f'  Computed E_truth(60) directly for {len(earc60_map)} missions (nan count = {sum(not np.isfinite(v) for v in earc60_map.values())})')

    # Full-path E_truth for short missions
    print('  Short missions full-path E_truth audit:')
    for k, m, s, sd, fdist, nr, reason in short_missions:
        npzp_s, _ = mission_paths(EXT, k, s, sd, m)
        with np.load(npzp_s) as z:
            p = np.asarray(z['path_xy'], dtype=np.float64)
        plen = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        e_full = earc_from_path(p, phik_map[s])
        # Opponent E_truth(60) on same (k, s, sd)
        e_raw = earc60_map[k, 'dit630@0', s, sd]
        e_ig = earc60_map[k, 'igreedy', s, sd]
        print(f'    {k} {m} {s} s{sd}: cum_dist={fdist:.3f} path_len={plen:.3f} rounds={nr} reason={reason} '
              f'rec90={rec90_map[k,m,s,sd]} time90={rmdt90_map[k,m,s,sd]} E_full={e_full:.4f} (dit630@0={e_raw:.4f}, igreedy={e_ig:.4f})')

    print('\n=== 6. VERIFY ALL COMMITTED CSVs (method_summary, f_sun_*, secondary, by_family, diagnostics) ===')
    # 6a. method_summary.csv
    ms_csv = rd(OUT_DIR / 'method_summary.csv')
    max_ms_err = 0.0
    for row in ms_csv:
        k, m = row['kernel'], row['method']
        rec90_r = float(np.mean([rec90_map[k, m, s, sd] for s in shapes_list for sd in (0, 1, 2)]))
        rec95_r = float(np.mean([rec95_map[k, m, s, sd] for s in shapes_list for sd in (0, 1, 2)]))
        sw_n = sum(last_obs_map[k, m, s, sd] < 60.0 - 1e-9 for s in shapes_list for sd in (0, 1, 2))
        u_rmdt = np.array([np.mean([rmdt90_map[k, m, s, sd] for sd in (0, 1, 2)]) for s in shapes_list])
        u_hm = np.array([np.mean([hmean_map[k, m, s, sd] for sd in (0, 1, 2)]) for s in shapes_list])
        u_ea = np.array([np.nanmean([earc60_map[k, m, s, sd] for sd in (0, 1, 2)]) for s in shapes_list])
        rm_m, rm_lo, rm_hi = cluster_boot_ci(u_rmdt, 'median', 10_000, 0)
        hm_m, hm_lo, hm_hi = cluster_boot_ci(u_hm, 'median', 10_000, 0)
        ea_m, ea_lo, ea_hi = cluster_boot_ci(u_ea, 'median', 10_000, 0)
        tp_c = float(np.median(tplan_clean[k, m]))
        tp_a = float(np.median(tplan_all[k, m]))
        checks = [
            ('rec90_rate', rec90_r), ('rec95_rate', rec95_r), ('short_window_n', float(sw_n)),
            ('rmdt90_med', rm_m), ('rmdt90_lo', rm_lo), ('rmdt90_hi', rm_hi),
            ('h_mean_med', hm_m), ('h_mean_lo', hm_lo), ('h_mean_hi', hm_hi),
            ('earc60_med', ea_m), ('earc60_lo', ea_lo), ('earc60_hi', ea_hi),
            ('n_rounds_med', float(np.median(nrounds_map[k, m]))),
            ('final_dist_med', float(np.median(fdist_map[k, m]))),
            ('t_plan_med_all', tp_a), ('t_plan_med_clean', tp_c),
            ('n_rounds_clean', float(len(tplan_clean[k, m]))), ('n_rounds_all', float(len(tplan_all[k, m]))),
        ]
        for col, own_v in checks:
            err = abs(own_v - float(row[col]))
            max_ms_err = max(max_ms_err, err)
            if err > 1e-6:
                print(f'    DIFF method_summary {k} {m} {col}: own={own_v} csv={row[col]} err={err:.3e}')
    print(f'  method_summary.csv (16 rows x 18 cols): max |err| = {max_ms_err:.3e}')

    # Helper for paired contrast
    def paired_contrast(k: str, a: str, b: str, endpoint: str, alternative: str = 'less'):
        unit_d = []
        n_pairs = 0
        inc_units = 0
        for s in sorted(shapes_list):
            diffs = []
            for sd in (0, 1, 2):
                if endpoint == 'RMDT90':
                    va, vb = rmdt90_map[k, a, s, sd], rmdt90_map[k, b, s, sd]
                elif endpoint == 'H_mean':
                    va, vb = hmean_map[k, a, s, sd], hmean_map[k, b, s, sd]
                elif endpoint == 'log_Earc_60':
                    ea, eb = earc60_map[k, a, s, sd], earc60_map[k, b, s, sd]
                    va = math.log(ea) if np.isfinite(ea) else float('nan')
                    vb = math.log(eb) if np.isfinite(eb) else float('nan')
                else:
                    raise ValueError(endpoint)
                if np.isfinite(va) and np.isfinite(vb):
                    diffs.append(va - vb)
            n_pairs += len(diffs)
            if len(diffs) < 3:
                inc_units += 1
            unit_d.append(float(np.mean(diffs)))
        d = np.round(np.asarray(unit_d, dtype=np.float64), 12)
        nz = d[d != 0.0]
        med, lo, hi = cluster_boot_ci(d, 'median', 10_000, 0)
        res_alt = wilcoxon(nz, alternative=alternative) if len(nz) > 0 else None
        res_two = wilcoxon(nz, alternative='two-sided') if len(nz) > 0 else None
        w_stat = float(res_alt.statistic) if res_alt is not None else 0.0
        p_obs = float(res_alt.pvalue) if res_alt is not None else 1.0
        p_two = float(res_two.pvalue) if res_two is not None else 1.0
        p_cons = 1.0 if inc_units > 0 else p_obs
        return {
            'd': d, 'n_pairs': n_pairs, 'inc': inc_units, 'n_nz': len(nz),
            'med': med, 'lo': lo, 'hi': hi, 'mean': float(np.mean(d)),
            'f_lo': float(np.mean(d < 0)), 'f_hi': float(np.mean(d > 0)),
            'w': w_stat, 'p_obs': p_obs, 'p_cons': p_cons, 'p_two': p_two,
        }

    # 6b. Confirmatory families + secondary
    for fname, alt in [('f_sun_rmdt', 'less'), ('f_sun_etruth', 'less'), ('f_sun_s20', 'less'), ('secondary_contrasts', 'two-sided')]:
        rows = rd(OUT_DIR / f'{fname}.csv')
        own_list = [paired_contrast(r['kernel'], r['method_a'], r['method_b'], r['endpoint'], alt) for r in rows]
        p_holms = holm_adjust([o['p_cons'] for o in own_list]) if fname != 'secondary_contrasts' else [float('nan')] * len(rows)
        max_e = 0.0
        for r, o, ph in zip(rows, own_list, p_holms):
            pairs_chk = [
                ('n_pairs', o['n_pairs']), ('incomplete_units', o['inc']), ('n_nonzero', o['n_nz']),
                ('median_diff', o['med']), ('ci_lo', o['lo']), ('ci_hi', o['hi']), ('mean_diff', o['mean']),
                ('frac_a_lower', o['f_lo']), ('frac_a_higher', o['f_hi']), ('wilcoxon_stat', o['w']),
                ('p_observed', o['p_obs']), ('p_conservative', o['p_cons']), ('p_two_sided', o['p_two']),
            ]
            if fname != 'secondary_contrasts':
                pairs_chk.append(('p_holm', ph))
            if r['endpoint'] == 'log_Earc_60':
                pairs_chk.extend([('factor', math.exp(o['med'])), ('factor_lo', math.exp(o['lo'])), ('factor_hi', math.exp(o['hi']))])
            for col, ov in pairs_chk:
                err = abs(float(ov) - float(r[col]))
                max_e = max(max_e, err)
                if err > 1e-9:
                    print(f'    DIFF {fname} {r["kernel"]} {r["method_a"]} vs {r["method_b"]} {r["endpoint"]} {col}: own={ov} csv={r[col]} err={err:.3e}')
        print(f'  {fname}.csv ({len(rows)} rows): max |err| = {max_e:.3e}')

    # Exact Wilcoxon check when ties exist in f_sun_rmdt and f_sun_s20
    print('\n  Exact vs SciPy-auto Wilcoxon check on F-E16-SUN-RMDT and F-E16-SUN-S20:')
    for fname in ('f_sun_rmdt', 'f_sun_s20'):
        for r in rd(OUT_DIR / f'{fname}.csv'):
            o = paired_contrast(r['kernel'], r['method_a'], r['method_b'], r['endpoint'], 'less')
            nz = o['d'][o['d'] != 0.0]
            has_ties = len(np.unique(np.abs(nz))) < len(nz)
            p_ex = float(wilcoxon(nz, alternative='less', method='exact').pvalue) if not has_ties else float('nan')
            print(f'    {fname} {r["kernel"]:3s} {r["method_a"]} vs {r["method_b"]:10s}: n_nz={len(nz)} W={o["w"]:4.1f} '
                  f'ties={str(has_ties):5s} p_auto={o["p_obs"]:.3e} p_exact_if_noties={p_ex:.3e}')

    # 6c. Exact worst-case vs DP bound vs full-path sensitivity for AK E_truth
    print('\n=== 7. AK E_TRUTH SENSITIVITY (EXACT WORST-CASE vs DP BOUND vs FULL-PATH) ===')
    for opp in ('dit630@0', 'igreedy'):
        o = paired_contrast('ak', 'dit630+S60', opp, 'log_Earc_60', 'less')
        d = o['d'].copy()
        idx_short = sorted(shapes_list).index('conf_ana_poly_complex_900011')
        d_orig_unit = d[idx_short]
        # Exact worst case: set conf_ana_poly_complex_900011 to +1e6 (largest positive loss)
        d_wc = d.copy()
        d_wc[idx_short] = 1e6
        res_wc = wilcoxon(d_wc, alternative='less', method='exact')
        p_dp_bound = exact_wilcoxon_tail_dp(25, int(o['w']) + 25)
        # Full-path: replace missing seed 0 with actual full driven path D=58.93
        npzp0, _ = mission_paths(EXT, 'ak', 'conf_ana_poly_complex_900011', 0, 'dit630+S60')
        with np.load(npzp0) as z0:
            e_full0 = earc_from_path(z0['path_xy'], phik_map['conf_ana_poly_complex_900011'])
        e_opp0 = earc60_map['ak', opp, 'conf_ana_poly_complex_900011', 0]
        d_full = d.copy()
        s_diffs = [math.log(e_full0) - math.log(e_opp0)] + [
            math.log(earc60_map['ak', 'dit630+S60', 'conf_ana_poly_complex_900011', sd]) -
            math.log(earc60_map['ak', opp, 'conf_ana_poly_complex_900011', sd])
            for sd in (1, 2)
        ]
        d_full[idx_short] = round(float(np.mean(s_diffs)), 12)
        res_full = wilcoxon(d_full, alternative='less', method='exact')
        print(f'  ak dit630+S60 vs {opp:8s}: unit_900011_2seed={d_orig_unit:+.4f}, full_3seed={d_full[idx_short]:+.4f}')
        print(f'    obs_2seed: W+={o["w"]:.1f} p={o["p_obs"]:.3e}')
        print(f'    full_path: W+={res_full.statistic:.1f} p={res_full.pvalue:.3e}')
        print(f'    exact_wc : W+={res_wc.statistic:.1f} p_one={res_wc.pvalue:.3e} (Holm x2={min(1.0, 2*res_wc.pvalue):.3e})')
        print(f'    dp_bound : W+={int(o["w"])+25} p_one={p_dp_bound:.3e} (Holm x2={min(1.0, 2*p_dp_bound):.3e})')

    # 6d. by_family.csv
    bf_csv = rd(OUT_DIR / 'by_family.csv')
    max_bf_med = 0.0
    max_bf_frac = 0.0
    for r in bf_csv:
        k, fam, a, b = r['kernel'], r['family'], r['method_a'], r['method_b']
        fshapes = sorted(s for s in shapes_list if family_of(s) == fam)
        d = np.round(np.array([np.mean([rmdt90_map[k, a, s, sd] - rmdt90_map[k, b, s, sd] for sd in (0, 1, 2)]) for s in fshapes]), 12)
        max_bf_med = max(max_bf_med, abs(float(np.median(d)) - float(r['median_diff'])))
        max_bf_frac = max(max_bf_frac, abs(float(np.mean(d < 0)) - float(r['frac_a_lower'])))
    print(f'\n  by_family.csv (32 rows): max |med err| = {max_bf_med:.3e}, max |frac err| = {max_bf_frac:.3e}')

    # 6e. Acceptance verdict & S20 time reduction
    diag = json.loads((OUT_DIR / 'e16_sun_diagnostics.json').read_text(encoding='utf-8'))
    for k in ('rbf', 'ak'):
        t60 = float(np.median(tplan_clean[k, 'dit630+S60']))
        t20 = float(np.median(tplan_clean[k, 'dit630+S20']))
        red = 1.0 - t20 / t60
        err = abs(red - diag['verdict']['s20_time_reduction_frac'][k])
        print(f'  S20 time reduction {k}: t60={t60:.4f}s, t20={t20:.4f}s, red={red*100:.2f}% (|err vs json|={err:.3e})')

    print('\n=== 8. POST-HOC / EXPLORATORY CLAIMS IN 08 §21.3 & 99 ===')
    def expl(ep: str, k: str, a: str, b: str):
        ds = []
        n_p = 0
        for s in sorted(shapes_list):
            sd_vals = []
            for sd in (0, 1, 2):
                if ep == 'RMDT90':
                    va, vb = rmdt90_map[k, a, s, sd], rmdt90_map[k, b, s, sd]
                elif ep == 'H_mean':
                    va, vb = hmean_map[k, a, s, sd], hmean_map[k, b, s, sd]
                elif ep == 'H@r12':
                    va, vb = h_r12[k, a][s, sd], h_r12[k, b][s, sd]
                elif ep.startswith('H'):
                    D = int(ep[1:])
                    va = h_by_d[D, k, a].get((s, sd), float('nan'))
                    vb = h_by_d[D, k, b].get((s, sd), float('nan'))
                if np.isfinite(va) and np.isfinite(vb):
                    sd_vals.append(va - vb)
            n_p += len(sd_vals)
            ds.append(float(np.mean(sd_vals)))
        d = np.round(np.asarray(ds), 12)
        med, lo, hi = cluster_boot_ci(d, 'median', 10_000, 0)
        nz = d[d != 0]
        p2 = float(wilcoxon(nz).pvalue) if len(nz) else 1.0
        print(f'  {ep:7s} {k:3s} {a:10s} vs {b:8s}: {med:+.4f} [{lo:+.4f}; {hi:+.4f}] better {int(np.sum(d<0))}/25 worse {int(np.sum(d>0))}/25 pairs={n_p} p2={p2:.4g}')

    for ep in ('RMDT90', 'H_mean', 'H10', 'H15', 'H20', 'H30', 'H60', 'H@r12'):
        for k in ('rbf', 'ak'):
            expl(ep, k, 'dit630+S60', 'gpmi1')
    for ep in ('RMDT90', 'H20', 'H30'):
        for k in ('rbf', 'ak'):
            expl(ep, k, 'dit630+S20', 'dit630+S60')
    for k in ('rbf', 'ak'):
        expl('RMDT90', k, 'lin+S60', 'dit630@0')
        expl('H@r12', k, 'dit630+S60', 'dit630@0')
        expl('H@r12', k, 'dit630+S60', 'lin+S60')

    # Top-3 per horizon across all 12 methods on CONF25 (8 in E1.6 + 1 gpmi1 + 3 sun)
    all_12 = sorted({m for (_d, _k, m) in h_by_d})
    print(f'\n  Top-3 median H(D) across all {len(all_12)} CONF25 methods:')
    for k in ('rbf', 'ak'):
        for D in (5, 10, 15, 20, 30, 45, 60):
            ranked = []
            for m in all_12:
                uvals = []
                for s in shapes_list:
                    vals = [h_by_d[D, k, m][s, sd] for sd in (0, 1, 2) if (s, sd) in h_by_d[D, k, m]]
                    if vals:
                        uvals.append(float(np.mean(vals)))
                ranked.append((float(np.median(uvals)), m, len(uvals)))
            ranked.sort()
            print(f'    {k:3s} D={D:2d}: ' + ', '.join(f'{m}={v:.4f}(n={n})' for v, m, n in ranked[:4]))


if __name__ == '__main__':
    main()
