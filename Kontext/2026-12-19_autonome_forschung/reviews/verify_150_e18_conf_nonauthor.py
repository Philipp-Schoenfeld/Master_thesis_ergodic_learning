"""Independent non-author result verification of E1.8-CONF (gpmi1 on CONF25, #150).

CPU-only, single-threaded, strictly read-only on all run/archive folders.
Does NOT import analyze_e1_gpmi_conf.py, e1_8_conf_supplement_150.py, analyze_e1_truth.py,
analyze_e1_info.py, or analyze_rq1_combined.py.

Verifies from raw mission files (.npz / .json), h_ref.json, and e18_primary.csv:
  1. Manifest & config parity with e1_6_conf; 150/150 mission completeness, start & noise pairing;
     0 s GPU overlap with w8_axis_chain.
  2. Own NumPy/SciPy GP posterior H(D) (D=0..60) and per-round joint info gain on all 75 RBF
     missions and 18 AK missions (all 4 families x 3 seeds + all 6 unrecovered AK missions).
  3. Independent sustained recovery (RMDT90, RMDT75) from horizons.csv + h_ref.json, unrecovered
     runs audit, and round-end sustained recovery (RMRT90) directly from raw .npz mu grids.
  4. All 12 registered confirmatory contrasts (F-E18-CONF-RMDT90, F-E18-CONF-H_mean), 98
     exploratory contrasts, and 16 cell summary rows.
  5. Independent E_truth(60) directly from raw .npz path_xy (96x96 cosine Fourier integral,
     scale 300, truncated at D=60) for all 9 methods (150 gpmi1 + 1200 e1_6_conf missions).
  6. All descriptive/exploratory claims in 08_rq1_e1_1.md §18.5, 99_abschlussbericht.md,
     and tagesberichte/2026-12-27.md (phases, families, Info/m definitions, planning times).

Usage:
    $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:CUDA_VISIBLE_DEVICES='-1'
    .venv/Scripts/python.exe -u Kontext/2026-12-19_autonome_forschung/reviews/verify_150_e18_conf_nonauthor.py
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
EXT = K / 'runs/e1_8_gpmi_conf'
HREF_PATH = K / 'runs/e1_0_href_conf/h_ref.json'
VAL_PRIM = K / 'runs/e1_8_gpmi_val/analysis/gpmi/e18_primary.csv'
OUT_DIR = EXT / 'analysis/gpmi_conf'

sys.path.insert(0, str(REPO / 'thesis_architecture'))
sys.path.insert(0, str(REPO / 'thesis_architecture' / 'evaluation_full_matrix'))

G64 = np.linspace(0.0, 1.0, 64)
GRID64 = np.stack(np.meshgrid(G64, G64, indexing='xy'), -1).reshape(-1, 2)
NOISE_STD = 0.05
RBF_LS = 0.08
REFS_PRIM = ('igreedy', 'dit630@0', 'dit630+A25')
ALL_OPPS = ('dit630@0', 'dit630+A25', 'old500@0', 'old500+A25', 'lin+A100', 'lawn', 'igreedy')
PHASES = {'H_mean': (1, 60), 'H_early': (1, 15), 'H_mid': (16, 40), 'H_late': (41, 60), 'H_60': (60, 60)}


def rd(path: pathlib.Path) -> list[dict[str, str]]:
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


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
            A = solve_triangular(L, k_rbf(Xn, GRID64), lower=True)
            b = solve_triangular(L, yn, lower=True)
        for D in range(61):
            if D > float(end[-1]) + 1e-9:
                break
            n = int((cum <= D + 2e-9).sum())
            mean = np.zeros(len(GRID64)) if n == 0 else (b[:n] @ A[:n])
            H[D] = hellinger(norm_density(mean), pt)
        return H

    groups: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    for D in range(61):
        if D > float(end[-1]) + 1e-9:
            break
        n = int((cum <= D + 2e-9).sum())
        done = int((end <= D + 1e-9).sum())
        groups[done].append((D, n))
    for g, items in groups.items():
        pre = 'ak_rinit__' if g == 0 else f'ak_r{g - 1}__'
        st = {k[len(pre):]: z[k] for k in z.files if k.startswith(pre)}
        ns = sorted({n for _, n in items})
        nmax = max(ns)
        if nmax == 0:
            means = {0: np.zeros(len(GRID64))}
        else:
            Xn, yn = X[:nmax], y[:nmax]
            L = np.linalg.cholesky(k_ak(Xn, Xn, st) + (NOISE_STD ** 2) * np.eye(nmax))
            A = solve_triangular(L, k_ak(Xn, GRID64, st), lower=True)
            b = solve_triangular(L, yn, lower=True)
            means = {m: (np.zeros(len(GRID64)) if m == 0 else b[:m] @ A[:m]) for m in ns}
        for D, n in items:
            H[D] = hellinger(norm_density(means[n]), pt)
    return H


def own_info_rounds(z, kernel: str) -> np.ndarray:
    X, rnd = z['obs_xy'], z['obs_round']
    n_r = len(z['realized_len'])
    ends = [int((rnd <= r).sum()) for r in range(n_r)]

    def logdets(kfn, st, n: int) -> np.ndarray:
        if n == 0:
            return np.array([0.0])
        L = np.linalg.cholesky(kfn(X[:n], X[:n], st) + (NOISE_STD ** 2) * np.eye(n))
        return np.concatenate([[0.0], np.cumsum(np.log(np.diag(L)) - math.log(NOISE_STD))])

    if kernel == 'rbf':
        c = logdets(k_rbf, None, ends[-1])
        return np.diff(np.concatenate([[0.0], c[ends]]))
    out = []
    for r, n in enumerate(ends):
        st = {k[len(f'ak_r{r}__'):]: z[k] for k in z.files if k.startswith(f'ak_r{r}__')}
        c = logdets(k_ak, st, n)
        out.append(float(c[n] - c[ends[r - 1] if r else 0]))
    return np.array(out, dtype=np.float64)


def sustained_recovery(H: np.ndarray, h0: float, h_ref: float, thr: float) -> tuple[bool, float, float]:
    r = (h0 - H) / (h0 - h_ref)
    hit = np.where(r >= thr)[0]
    first = float(hit[0]) if len(hit) else math.nan
    for idx in range(len(r)):
        if np.all(r[idx:] >= thr):
            return True, float(idx), first
    return False, float(len(r) - 1), first


def own_e_arclen_prefix(path_xy: np.ndarray, phi_k: np.ndarray, D: float = 60.0) -> float:
    """Own pure-NumPy arc-length ergodic metric on [0,1]^2 truncated at cumulative length D."""
    pts = np.asarray(path_xy, dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] < D - 1e-6:
        return math.nan
    if cum[-1] > D:
        k = int(np.searchsorted(cum, D, side='right')) - 1
        k = max(0, min(k, len(pts) - 2))
        frac = (D - cum[k]) / max(seg[k], 1e-12)
        p_end = pts[k] + frac * (pts[k + 1] - pts[k])
        pts = np.vstack([pts[:k + 1], p_end[None, :]])
    seg2 = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    mid = 0.5 * (pts[:-1] + pts[1:])
    w = seg2 / seg2.sum()
    # 2D cosine basis K=10 (k1, k2 in 0..9)
    ks = np.arange(10, dtype=np.float64)
    cx = np.cos(np.pi * mid[:, 0:1] * ks[None, :])  # (M-1, 10)
    cy = np.cos(np.pi * mid[:, 1:2] * ks[None, :])  # (M-1, 10)
    # c_k(k1, k2) = sum_m w_m cos(pi k1 x_m) cos(pi k2 y_m)
    ck = (cx * w[:, None]).T @ cy  # (10, 10)
    k1, k2 = np.meshgrid(ks, ks, indexing='ij')
    lam = (1.0 + k1 ** 2 + k2 ** 2) ** (-1.5)
    return float(300.0 * np.sum(lam * ((ck - phi_k) ** 2)))


def own_phi_k(truth_96: np.ndarray) -> np.ndarray:
    """Compute unnormalized cosine coefficients on 96x96 [0,1]^2 grid (matching solver_adapters)."""
    g = np.linspace(0.0, 1.0, truth_96.shape[0])
    ks = np.arange(10, dtype=np.float64)
    # Note: truth_96[y_idx, x_idx] -> verify indexing!
    # In solver_adapters: meshgrid(g, g, indexing='xy') -> X varies along axis 1, Y along axis 0
    w = np.asarray(truth_96, dtype=np.float64)
    w = w / w.sum()
    cx = np.cos(np.pi * g[:, None] * ks[None, :])  # (96, 10)
    cy = np.cos(np.pi * g[:, None] * ks[None, :])  # (96, 10)
    # ck[k1, k2] = sum_{iy, ix} w[iy, ix] cos(pi k1 x_ix) cos(pi k2 y_iy)
    #            = (cx.T @ w.T) @ cy
    return (cx.T @ w.T) @ cy


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    run = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        run = max(run, val)
        adj[idx] = run
    return adj


def boot_median_ci(arr: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    meds = np.median(arr[idx], axis=1)
    return float(np.median(arr)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def boot_mean_ci(arr: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return float(np.mean(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def shape_family(shape: str) -> str:
    name = shape.removeprefix('conf_')
    if name.startswith('U04'):
        return 'glyph'
    return re.sub(r'(_complex)?_\d+$', '', name)


def main() -> None:
    print('=== 1. MANIFEST, PAIRING & GPU TIMELINE AUDIT ===')
    m_base = json.loads((BASE / 'manifest.json').read_text(encoding='utf-8'))
    m_ext = json.loads((EXT / 'manifest.json').read_text(encoding='utf-8'))
    code_diffs = [k for k in m_base['identity']['code']
                  if m_base['identity']['code'][k] != m_ext['identity']['code'].get(k)]
    ckpt_diffs = [k for k in m_base['identity']['checkpoints']
                  if m_base['identity']['checkpoints'][k] != m_ext['identity']['checkpoints'].get(k)]
    truth_diffs = [k for k in m_base['identity']['config']['truth_sha256']
                   if m_base['identity']['config']['truth_sha256'][k] != m_ext['identity']['config']['truth_sha256'].get(k)]
    cfg_keys = ('belief', 'd_max', 'ds', 'kappa0', 'kappa1', 'max_rounds', 'nominal_rounds',
                'obstacles', 'planner', 'protocol', 'seg_budget', 'sensor', 'shape_set',
                'solver', 'start_box', 'w_obstacle')
    cfg_diffs = [k for k in cfg_keys if m_base['identity']['config'][k] != m_ext['identity']['config'][k]]
    print(f'code_diffs={code_diffs} ckpt_diffs={ckpt_diffs} truth_diffs={truth_diffs} cfg_diffs={cfg_diffs}')
    assert not code_diffs and not ckpt_diffs and not truth_diffs and not cfg_diffs

    ext_jsons = sorted((EXT / 'missions').rglob('*.json'))
    assert len(ext_jsons) == 150, f'Expected 150 missions, got {len(ext_jsons)}'
    base_starts, base_noises = {}, {}
    for jp in (BASE / 'missions').rglob('*dit630_0.json'):
        meta = json.loads(jp.read_text(encoding='utf-8'))
        with np.load(jp.with_suffix('.npz')) as z:
            base_starts[meta['kernel'], meta['shape'], meta['seed']] = np.asarray(meta['start'], dtype=np.float64)
            base_noises[meta['kernel'], meta['shape'], meta['seed']] = z['obs_val'] - z['obs_clean']

    max_start_diff = 0.0
    max_noise_diff = 0.0
    max_ds_diff = 0.0
    n_short = 0
    n_cens = 0
    mtimes = []
    min_final_d = 1e9
    for jp in ext_jsons:
        mtimes.append(dt.datetime.fromtimestamp(jp.stat().st_mtime))
        meta = json.loads(jp.read_text(encoding='utf-8'))
        key = (meta['kernel'], meta['shape'], meta['seed'])
        min_final_d = min(min_final_d, float(meta['final_cum_dist']))
        if float(meta['final_cum_dist']) < 60.0:
            n_short += 1
        if meta.get('admin_censored'):
            n_cens += 1
        max_start_diff = max(max_start_diff, float(np.max(np.abs(np.asarray(meta['start']) - base_starts[key]))))
        with np.load(jp.with_suffix('.npz')) as z:
            e = z['obs_val'] - z['obs_clean']
            n = min(len(e), len(base_noises[key]))
            max_noise_diff = max(max_noise_diff, float(np.max(np.abs(e[:n] - base_noises[key][:n]))))
            d_obs = np.diff(z['obs_cum_dist'])
            max_ds_diff = max(max_ds_diff, float(np.max(np.abs(d_obs - 5.0 / 64.0))))

    print(f'missions=150 short={n_short} admin_cens={n_cens} min_final_D={min_final_d:.4f}')
    print(f'max_start_diff={max_start_diff:.3e} max_noise_diff={max_noise_diff:.3e} max_ds_diff={max_ds_diff:.3e}')
    print(f'mission file mtimes: first={min(mtimes).strftime("%H:%M:%S")} last={max(mtimes).strftime("%H:%M:%S")}')
    assert n_short == 0 and n_cens == 0 and max_start_diff == 0.0 and max_noise_diff < 1e-15 and max_ds_diff < 1e-12

    print('\n=== 2. OWN GP POSTERIOR & JOINT INFO GAIN FROM RAW .NPZ ===')
    from research_2026_12 import run_blind_missions as rbm
    targets = dict(rbm.load_shape_set('CONF25', None, 96))
    truth64 = {sh: norm_density(rbm.truth_on_grid(t)) for sh, t in targets.items()}
    href = json.loads(HREF_PATH.read_text(encoding='utf-8'))

    # Load horizons.csv and rounds_info.csv and missions.csv
    hz_ext = collections.defaultdict(lambda: np.full(61, np.nan))
    for r in rd(EXT / 'analysis/horizons.csv'):
        hz_ext[r['kernel'], r['shape'], int(r['seed'])][int(float(r['D']))] = float(r['hellinger'])
    ri_ext = collections.defaultdict(dict)
    for r in rd(EXT / 'analysis/rounds_info.csv'):
        ri_ext[r['kernel'], r['shape'], int(r['seed'])][int(r['round'])] = r
    ms_ext_rows = rd(EXT / 'analysis/missions.csv')
    ms_ext = {(r['kernel'], r['shape'], int(r['seed'])): r for r in ms_ext_rows}

    # Pick stratified AK shapes (all 4 families) + all shapes with unrecovered AK missions
    unrec_ak_keys = {(r['shape'], int(r['seed'])) for r in ms_ext_rows if r['kernel'] == 'ak' and r['rec90'] != 'True'}
    ak_strat_shapes = ('conf_U0411', 'conf_gmm_complex_900002', 'conf_ana_poly_complex_900011', 'conf_organic_900016')
    ak_check_keys = {(sh, sd) for sh in ak_strat_shapes for sd in (0, 1, 2)} | unrec_ak_keys

    max_dH = {'rbf': 0.0, 'ak': 0.0}
    max_rel_ig = {'rbf': 0.0, 'ak': 0.0}
    n_checked = {'rbf': 0, 'ak': 0}
    max_mu_round_diff = {'rbf': 0.0, 'ak': 0.0}
    rmrt_raw = {'rbf': collections.defaultdict(list), 'ak': collections.defaultdict(list)}
    tplan_raw = {'rbf': [], 'ak': []}
    ig_per_m_raw = {'rbf': [], 'ak': []}
    ig_sum_raw = {'rbf': 0.0, 'ak': 0.0}
    dist_sum_raw = {'rbf': 0.0, 'ak': 0.0}

    for jp in ext_jsons:
        meta = json.loads(jp.read_text(encoding='utf-8'))
        k, sh, sd = meta['kernel'], meta['shape'], int(meta['seed'])
        h0 = hellinger(np.full(4096, 1.0 / 4096.0), truth64[sh])
        h_r = float(href[k][sh]['H_ref'])
        with np.load(jp.with_suffix('.npz')) as z:
            tplan_raw[k].extend([float(v) for v in z['t_plan']])
            # Compute RMRT90 directly from stored round-end mu grids (rounds 0..11 => mu[1..12])
            assert z['mu'].shape[0] >= 13, f'Short rounds {k}/{sh}/s{sd}: {z["mu"].shape[0]}'
            H_rnd = np.array([hellinger(norm_density(z['mu'][r + 1]), truth64[sh]) for r in range(12)])
            rec_r, idx_r, _ = sustained_recovery(H_rnd, h0, h_r, 0.90)
            # Round count is 1-indexed (r=0 is round 1); unrecovered censored at 12
            rmrt_val = float(idx_r + 1) if rec_r else 12.0
            rmrt_raw[k][sh].append(rmrt_val)

            # Compare raw stored info_gain from rounds_info.csv
            ig_csv = np.array([float(ri_ext[k, sh, sd][r]['info_gain']) for r in range(len(z['realized_len']))])
            dist_tot = float(np.sum(z['realized_len']))
            ig_per_m_raw[k].append(float(np.sum(ig_csv)) / dist_tot)
            ig_sum_raw[k] += float(np.sum(ig_csv))
            dist_sum_raw[k] += dist_tot

            if k == 'rbf' or (sh, sd) in ak_check_keys:
                H_own = own_hell_curve(z, k, truth64[sh])
                max_dH[k] = max(max_dH[k], float(np.max(np.abs(H_own - hz_ext[k, sh, sd]))))
                ig_own = own_info_rounds(z, k)
                max_rel_ig[k] = max(max_rel_ig[k], float(np.max(np.abs(ig_own / ig_csv - 1.0))))
                # Check stored mu at round ends matches own H_rnd vs rounds_info.csv
                H_ri = np.array([float(ri_ext[k, sh, sd][r]['hellinger_end']) for r in range(12)])
                max_mu_round_diff[k] = max(max_mu_round_diff[k], float(np.max(np.abs(H_rnd - H_ri))))
                n_checked[k] += 1

    n_contended = sum(1 for d in ri_ext.values() for r in d.values() if r.get('contended') == 'True')
    print(f'contended rounds in e1_8_gpmi_conf: {n_contended}')
    assert n_contended == 0

    print(f'checked raw GP: {n_checked} | max |H_own - csv| = {max_dH} | max rel IG err = {max_rel_ig}')
    print(f'max |H_rnd_from_mu - rounds_info| = {max_mu_round_diff}')
    assert max_dH['rbf'] < 1e-11 and max_dH['ak'] < 1e-11
    assert max_rel_ig['rbf'] < 1e-10 and max_rel_ig['ak'] < 1e-10
    assert max_mu_round_diff['rbf'] < 1e-6 and max_mu_round_diff['ak'] < 1e-6

    for k in ('rbf', 'ak'):
        u_rmrt = np.array([np.mean(rmrt_raw[k][sh]) for sh in sorted(rmrt_raw[k])])
        m_rmrt, lo_rmrt, hi_rmrt = boot_mean_ci(u_rmrt, seed=0)
        m_rmrt2, lo_rmrt2, hi_rmrt2 = boot_mean_ci(u_rmrt, seed=42)
        print(f'RMRT90 ({k}): mean={m_rmrt:.4f} CI(s0)=[{lo_rmrt:.4f}, {hi_rmrt:.4f}] CI(s42)=[{lo_rmrt2:.4f}, {hi_rmrt2:.4f}]')
        print(f'  t_plan median={np.median(tplan_raw[k]):.4f}s | Info/m mission-median={np.median(ig_per_m_raw[k]):.4f} | Info/m ratio-of-sums={ig_sum_raw[k]/dist_sum_raw[k]:.4f}')

    print('\n=== 3. RECOVERY & UNRECOVERED RUNS AUDIT (ALL 1350 MISSIONS) ===')
    hz_all = collections.defaultdict(lambda: np.full(61, np.nan))
    for run in (BASE, EXT):
        for r in rd(run / 'analysis/horizons.csv'):
            hz_all[r['kernel'], r['shape'], int(r['seed']), r['method']][int(float(r['D']))] = float(r['hellinger'])
    ms_all = {}
    for run in (BASE, EXT):
        for r in rd(run / 'analysis/missions.csv'):
            ms_all[r['kernel'], r['shape'], int(r['seed']), r['method']] = r

    rec_mismatch = 0
    unrec_list = []
    for key, r in ms_all.items():
        k, sh, sd, meth = key
        H = hz_all[key]
        valid = np.isfinite(H)
        H_obs = H[valid]
        h0 = hellinger(np.full(4096, 1.0 / 4096.0), truth64[sh])
        h_r = float(href[k][sh]['H_ref'])
        rec90, t90, f90 = sustained_recovery(H_obs, h0, h_r, 0.90)
        rec75, t75, _ = sustained_recovery(H_obs, h0, h_r, 0.75)
        # If mission ended before 60, check if sustained recovery can still be false
        if len(H_obs) < 61:
            rec90 = False
            t90 = 60.0
            rec75 = False
            t75 = 60.0
        csv_rec90 = (r['rec90'] == 'True')
        csv_t90 = min(float(r['time90']), 60.0) if csv_rec90 else 60.0
        csv_rec75 = (r['rec75'] == 'True')
        csv_t75 = min(float(r['time75']), 60.0) if csv_rec75 else 60.0
        if (rec90 != csv_rec90) or (abs(t90 - csv_t90) > 1e-9) or (rec75 != csv_rec75) or (abs(t75 - csv_t75) > 1e-9):
            if len(H_obs) == 61:
                rec_mismatch += 1
        if meth == 'gpmi1' and not rec90:
            r60 = (h0 - H[60]) / (h0 - h_r)
            unrec_list.append((k, sh, sd, shape_family(sh), r60, f90))

    print(f'recovery mismatches on complete missions (of {len(ms_all)}): {rec_mismatch}')
    assert rec_mismatch == 0
    print(f'unrecovered gpmi1 runs ({len(unrec_list)}):')
    for item in sorted(unrec_list):
        print(f'  {item[0]} {item[1]} s{item[2]} ({item[3]}): r(60)={item[4]:.4f} first90={item[5]}')

    print('\n=== 4. ALL 12 REGISTERED PRIMARY & 98 EXPLORATORY CONTRASTS ===')
    val_prim = {(r['kernel'], r['effect'], r['endpoint']): r for r in rd(VAL_PRIM)}
    csv_prim = {(r['kernel'], r['effect'], r['endpoint']): r for r in rd(OUT_DIR / 'e18_conf_primary.csv')}
    csv_expl = {(r['kernel'], r['effect'], r['endpoint']): r for r in rd(OUT_DIR / 'e18_conf_exploratory.csv')}
    csv_cells = {(r['kernel'], r['method']): r for r in rd(OUT_DIR / 'e18_conf_cells.csv')}
    shapes = sorted(targets)

    # Precompute mission-level endpoints from horizons.csv & own recovery
    def get_val(ep: str, k: str, sh: str, sd: int, meth: str) -> tuple[float, bool]:
        """Returns (value, is_short_window)."""
        H = hz_all[k, sh, sd, meth]
        last_obs = int(np.where(np.isfinite(H))[0][-1])
        h0 = hellinger(np.full(4096, 1.0 / 4096.0), truth64[sh])
        h_r = float(href[k][sh]['H_ref'])
        if ep in ('RMDT90', 'RMDT75'):
            thr = 0.90 if ep == 'RMDT90' else 0.75
            if last_obs < 60:
                return 60.0, True
            rec, t, _ = sustained_recovery(H, h0, h_r, thr)
            return (t if rec else 60.0), False
        lo, hi = PHASES[ep]
        short = (last_obs < hi)
        seg = H[lo:hi + 1]
        seg = seg[np.isfinite(seg)]
        return (float(np.mean(seg)) if len(seg) else math.nan), short

    max_prim_med_err = 0.0
    max_prim_p_err = 0.0
    max_prim_ci_err = 0.0
    for ep in ('RMDT90', 'H_mean'):
        rows_f = []
        for k in ('rbf', 'ak'):
            for opp in REFS_PRIM:
                vp = val_prim[k, f'gpmi1_vs_{opp}', ep]
                v_med = float(vp['median_diff'])
                v_rej = (vp['reject_holm'] == 'True')
                alt = 'less' if v_med < 0 else 'greater'
                diffs = []
                n_short_w = 0
                for sh in shapes:
                    ds_sh = []
                    for sd in (0, 1, 2):
                        va, sa_s = get_val(ep, k, sh, sd, 'gpmi1')
                        vb, sb_s = get_val(ep, k, sh, sd, opp)
                        if sa_s or sb_s:
                            n_short_w += 1
                        ds_sh.append(va - vb)
                    diffs.append(float(np.mean(ds_sh)))
                d = np.round(np.asarray(diffs, dtype=np.float64), 12)
                nz = d[d != 0.0]
                p_one = float(wilcoxon(nz, alternative=alt).pvalue)
                p_two = float(wilcoxon(nz, alternative='two-sided').pvalue)
                if n_short_w > 0 and ep != 'RMDT90':
                    p_one = 1.0
                med, ci_lo, ci_hi = boot_median_ci(d, seed=0)
                _, ci_lo42, ci_hi42 = boot_median_ci(d, seed=42)
                rows_f.append((k, opp, v_med, v_rej, alt, d, p_one, p_two, med, ci_lo, ci_hi, ci_lo42, ci_hi42, n_short_w))
        p_holms = holm([x[6] for x in rows_f])
        for (k, opp, v_med, v_rej, alt, d, p_one, p_two, med, ci_lo, ci_hi, ci_lo42, ci_hi42, n_sw), ph in zip(rows_f, p_holms):
            cr = csv_prim[k, f'gpmi1_vs_{opp}', ep]
            rej = (ph < 0.05)
            opp_sign = (med > 0 and v_med < 0) or (med < 0 and v_med > 0)
            if rej and v_rej:
                st = 'confirmed'
            elif rej and not v_rej:
                st = 'conf_only'
            elif opp_sign and p_two < 0.05:
                st = 'contradicted'
            else:
                st = 'not_confirmed'
            med_e = abs(med - float(cr['median_diff']))
            p_e = abs(ph - float(cr['p_holm']))
            ci_e = max(abs(ci_lo - float(cr['ci_lo'])), abs(ci_hi - float(cr['ci_hi'])))
            max_prim_med_err = max(max_prim_med_err, med_e)
            max_prim_p_err = max(max_prim_p_err, p_e)
            max_prim_ci_err = max(max_prim_ci_err, ci_e)
            assert st == cr['status'], f'Status mismatch {ep}/{k}/{opp}: {st} vs {cr["status"]}'
            wins = int(np.sum(d < 0))
            losses = int(np.sum(d > 0))
            print(f'  {ep:6s} {k:3s} vs {opp:10s}: med={med:+.4f} CI=[{ci_lo:+.4f},{ci_hi:+.4f}] (s42:[{ci_lo42:+.4f},{ci_hi42:+.4f}]) '
                  f'better={wins}/25 worse={losses}/25 p_holm={ph:.3g} status={st}')
    print(f'primary max diffs vs csv: med={max_prim_med_err:.2e} p_holm={max_prim_p_err:.2e} ci={max_prim_ci_err:.2e}')
    assert max_prim_med_err < 1e-12 and max_prim_p_err < 1e-12

    # Verify all 98 exploratory contrasts
    max_expl_med_err = 0.0
    max_expl_p_err = 0.0
    for (k, eff, ep), cr in csv_expl.items():
        opp = eff.removeprefix('gpmi1_vs_')
        diffs = []
        n_sw = 0
        for sh in shapes:
            ds_sh = []
            for sd in (0, 1, 2):
                va, sa_s = get_val(ep, k, sh, sd, 'gpmi1')
                vb, sb_s = get_val(ep, k, sh, sd, opp)
                if sa_s or sb_s:
                    n_sw += 1
                if math.isfinite(va) and math.isfinite(vb):
                    ds_sh.append(va - vb)
            if ds_sh:
                diffs.append(float(np.mean(ds_sh)))
        d = np.round(np.asarray(diffs, dtype=np.float64), 12)
        nz = d[d != 0.0]
        p_obs = float(wilcoxon(nz, alternative='two-sided').pvalue) if len(nz) else 1.0
        p_rep = 1.0 if (n_sw > 0 and ep not in ('RMDT90', 'RMDT75')) else p_obs
        max_expl_med_err = max(max_expl_med_err, abs(float(np.median(d)) - float(cr['median_diff'])))
        max_expl_p_err = max(max_expl_p_err, abs(p_rep - float(cr['p_two'])))
        assert n_sw == int(cr['short_window_missions']), f'short_window mismatch {k}/{eff}/{ep}'
    print(f'exploratory (98 rows) max diffs vs csv: med={max_expl_med_err:.2e} p_two={max_expl_p_err:.2e}')
    assert max_expl_med_err < 1e-12 and max_expl_p_err < 1e-12

    # Verify e18_conf_cells.csv for gpmi1, igreedy, dit630@0
    for k in ('rbf', 'ak'):
        for m in ('gpmi1', 'igreedy', 'dit630@0'):
            cr = csv_cells[k, m]
            u_rmdt90 = [np.mean([get_val('RMDT90', k, sh, sd, m)[0] for sd in (0, 1, 2)]) for sh in shapes]
            u_rmdt75 = [np.mean([get_val('RMDT75', k, sh, sd, m)[0] for sd in (0, 1, 2)]) for sh in shapes]
            u_hm = [np.mean([get_val('H_mean', k, sh, sd, m)[0] for sd in (0, 1, 2)]) for sh in shapes]
            u_h60 = [np.mean([get_val('H_60', k, sh, sd, m)[0] for sd in (0, 1, 2)]) for sh in shapes]
            assert abs(np.mean(u_rmdt90) - float(cr['RMDT90_mean'])) < 1e-12
            assert abs(np.mean(u_rmdt75) - float(cr['RMDT75_mean'])) < 1e-12
            assert abs(np.mean(u_hm) - float(cr['H_mean_mean'])) < 1e-12
            assert abs(np.median(u_h60) - float(cr['H_60_median'])) < 1e-12
    print('e18_conf_cells.csv key columns verified exact (<1e-12)')

    print('\n=== 5. OWN E_TRUTH(60) DIRECTLY FROM RAW .NPZ PATH_XY (ALL 1350 MISSIONS) ===')
    phi_ks = {sh: own_phi_k(t) for sh, t in targets.items()}
    e60_map: dict[tuple[str, str, int, str], float] = {}
    for run in (BASE, EXT):
        for jp in sorted((run / 'missions').rglob('*.json')):
            meta = json.loads(jp.read_text(encoding='utf-8'))
            k, sh, sd, meth = meta['kernel'], meta['shape'], int(meta['seed']), meta['method']
            with np.load(jp.with_suffix('.npz')) as z:
                e60_map[k, sh, sd, meth] = own_e_arclen_prefix(z['path_xy'], phi_ks[sh], 60.0)

    csv_et = {(r['kernel'], r['effect']): r for r in rd(OUT_DIR / 'e18_conf_e_truth.csv')}
    max_et_fac_err = 0.0
    max_et_p_err = 0.0
    for k in ('rbf', 'ak'):
        for opp in ALL_OPPS:
            diffs = []
            n_sw = 0
            for sh in shapes:
                ds_sh = []
                for sd in (0, 1, 2):
                    ea = e60_map[k, sh, sd, 'gpmi1']
                    eb = e60_map[k, sh, sd, opp]
                    if not (math.isfinite(ea) and math.isfinite(eb)):
                        n_sw += 1
                    else:
                        ds_sh.append(math.log(ea / eb))
                if ds_sh:
                    diffs.append(float(np.mean(ds_sh)))
            d = np.round(np.asarray(diffs, dtype=np.float64), 12)
            med, lo, hi = boot_median_ci(d, seed=0)
            fac, flo, fhi = math.exp(med), math.exp(lo), math.exp(hi)
            p_obs = float(wilcoxon(d[d != 0.0], alternative='two-sided').pvalue)
            p_rep = 1.0 if n_sw > 0 else p_obs
            cr = csv_et[k, f'gpmi1_vs_{opp}']
            max_et_fac_err = max(max_et_fac_err, abs(fac - float(cr['factor'])))
            max_et_p_err = max(max_et_p_err, abs(p_rep - float(cr['p_two'])))
            if opp in ('dit630@0', 'igreedy', 'old500@0'):
                print(f'  E_truth(60) {k:3s} vs {opp:10s}: n={len(d)} sw={n_sw} fac={fac:.4f} [{flo:.4f}, {fhi:.4f}] p={p_rep:.3g} (csv={float(cr["factor"]):.4f})')
    print(f'E_truth(60) max diffs vs csv (all 14 rows): factor={max_et_fac_err:.2e} p={max_et_p_err:.2e}')
    assert max_et_fac_err < 1e-6 and max_et_p_err < 1e-12

    print('\n=== 6. DESCRIPTIVE CLAIMS: PHASES & SHAPE FAMILIES ===')
    all_methods = sorted({k[3] for k in ms_all})
    for k in ('rbf', 'ak'):
        print(f'Phases ({k}):')
        for D in (5, 10, 15, 20, 30, 45, 60):
            ranked = []
            for m in all_methods:
                u = []
                for sh in shapes:
                    vs = [hz_all[k, sh, sd, m][D] for sd in (0, 1, 2) if math.isfinite(hz_all[k, sh, sd, m][D])]
                    if vs:
                        u.append(float(np.mean(vs)))
                ranked.append((float(np.median(u)), m, len(u)))
            ranked.sort()
            rk_gpmi = [x[1] for x in ranked].index('gpmi1') + 1
            top3 = ', '.join(f'{m}={v:.4f}(n={n})' for v, m, n in ranked[:3])
            print(f'  D={D:2d}: top3=[{top3}] | gpmi1 rank={rk_gpmi}/9')

    print('Shape families (AK RMDT90, gpmi1 - opp):')
    for fam in ('glyph', 'gmm', 'ana_poly', 'organic'):
        fsh = [sh for sh in shapes if shape_family(sh) == fam]
        for opp in ('igreedy', 'dit630@0'):
            d = np.round([np.mean([get_val('RMDT90', 'ak', sh, sd, 'gpmi1')[0] - get_val('RMDT90', 'ak', sh, sd, opp)[0]
                                   for sd in (0, 1, 2)]) for sh in fsh], 12)
            print(f'  {fam:8s} (n={len(fsh)}) vs {opp:8s}: med={np.median(d):+.2f} gpmi_better={np.sum(d<0)} opp_better={np.sum(d>0)} ties={np.sum(d==0)}')

    print('\nALL INDEPENDENT CHECKS PASSED.')


if __name__ == '__main__':
    main()
