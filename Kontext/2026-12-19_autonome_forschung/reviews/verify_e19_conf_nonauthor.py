"""Independent non-author result verification of E1.9-CONF (tsp_ucb and smc on CONF25, #155).

CPU-only, single-threaded, NumPy/SciPy by default, strictly read-only on all run/archive folders.
Only --exact_grid imports JAX via confirm_shapes. Use it only when no GPU job is running.
Does NOT import analyze_e1_smc_tsp_conf.py, e1_9_conf_supplement.py, analyze_e1_gpmi_conf.py,
analyze_e1_truth.py, analyze_e1_info.py, or e19_supplement.py.

Verifies directly from raw mission files (.npz / .json), manifest.json, status.json, rounds.csv,
h_ref.json, logs, and committed CSVs under runs/e1_9_smc_tsp_conf/analysis/smc_tsp_conf/:
  1. Manifest & config parity with e1_6_conf, e1_8_gpmi_conf, e1_6_sun_conf; exact extension smc_tsp_v1;
     300/300 mission completeness; exact start & initial observation/noise pairing against e1_6_conf;
     0 short-window missions; 0 s GPU overlap against w8_full_chain and e1_sens_s2.
  2. Independent pure-NumPy/SciPy GP posterior H(D) (D=0..60) on a stratified sample of raw .npz missions
     (all 11 unrecovered tsp_ucb missions + 16 recovered tsp_ucb/smc missions across both kernels and
     all 4 shape families) plus the entire RBF tsp_ucb vs dit630@0 comparison.
  3. Independent sustained recovery (RMDT90, RMDT75, RMDT95, RMDT90_observed), H_mean, H_early/mid/late,
     H(D), RMRT90 (K=12), H@round12, realized_len, and budget_conforming against missions.csv, summary.csv,
     e19_conf_cells.csv, and e19_conf_rates.csv.
  4. Independent E_truth(60) directly from raw .npz path_xy (96x96 cosine midpoint quadrature, scale 300,
     arc-length weighted, truncated at D=60) for all 300 e1_9_smc_tsp_conf missions, gpmi1 and S60
     where D=60 is reached, plus eight spot checks against stored E1.6 values,
     including arithmetic vs geometric seed-averaging comparison for Footnote 3 (08 §20.5) & Footnote 1 (99 §3.6).
  5. All 28 registered confirmatory tests (tsp: 12, smc: 12, sun: 4) against e19_conf_families.csv and
     e1_9_conf/val_directions.csv, including exact audit of Footnote 1 (early-ended ak dit630+S60 mission).
  6. All 304 exploratory contrasts against e19_conf_exploratory.csv, 22 cell rows, 22 rate rows.
  7. Every post-hoc / exploratory claim and table value in 08_rq1_e1_1.md §20.5, §21.4 and
     99_abschlussbericht.md (§1, §3.1, §3.2, §3.3, §3.5, §3.6, §3.8), including CPU contention window
     audit (124 excluded missions) and 14-method horizon rankings D in {5,10,15,20,30,45,60}.

Usage:
    $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:CUDA_VISIBLE_DEVICES='-1'; $env:PYTORCH_NVML_BASED_CUDA_CHECK='1'
    .venv/Scripts/python.exe -u Kontext/2026-12-19_autonome_forschung/reviews/verify_e19_conf_nonauthor.py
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
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import solve_triangular
from scipy.stats import wilcoxon

K = pathlib.Path(__file__).resolve().parents[1]
REPO = K.parents[1]
sys.path.insert(0, str(REPO / 'thesis_architecture'))
RUNS = K / 'runs'
BASE = RUNS / 'e1_6_conf'
GPMI = RUNS / 'e1_8_gpmi_conf'
SUN = RUNS / 'e1_6_sun_conf'
EXT = RUNS / 'e1_9_smc_tsp_conf'
OUT = EXT / 'analysis' / 'smc_tsp_conf'
HREF_PATH = RUNS / 'e1_0_href_conf' / 'h_ref.json'
DIRS_PATH = K / 'e1_9_conf' / 'val_directions.csv'

G64 = np.linspace(0.0, 1.0, 64)
GRID64 = np.stack(np.meshgrid(G64, G64, indexing='xy'), -1).reshape(-1, 2)
NOISE_STD = 0.05
RBF_LS = 0.08
KERNELS = ('rbf', 'ak')
EXT_METHODS = ('smc', 'tsp_ucb')
BASE_METHODS = ('dit630@0', 'dit630+A25', 'old500@0', 'old500+A25', 'lin+A100', 'lawn', 'igreedy')
EXTRA_14_METHODS = ('unet630+A25',)
SUN_METHODS_ALL = ('dit630+S60', 'dit630+S20', 'lin+S60')
WINDOWS = [('05:20:00', '05:27:00'), ('05:33:00', '05:45:00'), ('05:50:37', '05:51:12')]
FAMILIES_DEF = (
    ('tsp', 'tsp_ucb', ('dit630@0', 'igreedy', 'gpmi1')),
    ('smc', 'smc', ('dit630@0', 'igreedy', 'lin+A100')),
    ('sun', 'tsp_ucb', ('dit630+S60',)),
)
SHAPE_FAMILIES = (('conf_gmm', 'gmm'), ('conf_ana_poly', 'polygon'), ('conf_organic', 'organic'), ('conf_U', 'glyph'))


def rd(path: pathlib.Path) -> list[dict[str, str]]:
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def mission_paths(run_dir: pathlib.Path, kernel: str, shape: str, seed: int, method: str):
    safe = lambda s: ''.join(c if (c.isalnum() or c in '-_') else '_' for c in str(s))  # noqa: E731
    d = run_dir / 'missions' / kernel / safe(shape)
    stem = f's{seed}__{safe(method)}'
    return d / f'{stem}.npz', d / f'{stem}.json'


def shape_family(shape: str) -> str:
    return next((f for pref, f in SHAPE_FAMILIES if shape.startswith(pref)), 'glyph')


def resample_96_to_64(grid96: np.ndarray) -> np.ndarray:
    ax = np.linspace(0.0, 1.0, grid96.shape[0])
    interp = RegularGridInterpolator((ax, ax), np.asarray(grid96, dtype=np.float64), bounds_error=False, fill_value=0.0)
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


def k_rbf(a: np.ndarray, b: np.ndarray) -> np.ndarray:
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


def sustained(x: np.ndarray, r: np.ndarray, thr: float, end: float) -> tuple[float, bool]:
    below = np.flatnonzero(~(r >= thr))
    i = int(below[-1]) + 1 if below.size else 0
    return (float(x[i]), True) if i < len(x) else (float(end), False)


def boot_ci(v: np.ndarray, stat='median', n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    fn = np.median if stat == 'median' else np.mean
    est = float(fn(v))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    lo, hi = np.quantile(fn(v[idx], axis=1), [0.025, 0.975])
    return est, float(lo), float(hi)


def holm_adj(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run = 0.0
    for r, idx in enumerate(order):
        run = max(run, min(1.0, (m - r) * pvals[idx]))
        adj[idx] = run
    return adj


def wilcoxon_both(u: np.ndarray, side: str) -> tuple[float, float]:
    nz = u[u != 0.0]
    if nz.size == 0:
        return 1.0, 1.0
    p_one = 1.0 if side == 'none' else float(wilcoxon(nz, alternative=side).pvalue)
    p_two = float(wilcoxon(nz, alternative='two-sided').pvalue)
    return p_one, p_two


def classify(val_med: float, val_rej: bool, conf_med: float, conf_rej: bool, p_two: float) -> str:
    if val_med == 0.0:
        return 'not_confirmed'
    if conf_rej:
        return 'confirmed' if val_rej else 'conf_only'
    if (conf_med * val_med < 0.0) and (p_two < 0.05):
        return 'contradicted'
    return 'not_confirmed'


def section(title: str) -> None:
    print(f'\n================ {title} ================')


def numpy_grids():
    """Reuse the pure generator functions without loading their modules' JAX and torch imports."""
    import ast
    import types
    from ergodic_dataset_generator.shape_rasterizer import render_text, points_to_gmm

    def selected(path, names, **context):
        body = ast.parse(path.read_text(encoding='utf-8-sig')).body
        ns = dict(np=np, math=math, **context)
        for node in body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                exec(compile(ast.Module([node], type_ignores=[]), str(path), 'exec'), ns)
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                name = getattr(node.targets[0], 'id', None)
                if name in names:
                    ns[name] = ast.literal_eval(node.value)
        return types.SimpleNamespace(**{key: ns[key] for key in names})

    arch = REPO / 'thesis_architecture'
    src = arch / 'research_2026_12'
    lib = selected(arch / 'ergodic_dataset_generator/shape_library.py',
                   {'_letter', '_SIGMA_FILL', '_SIGMA_STROKE', '_rand_gmm', '_rand_gmm_complex',
                    '_rand_ana_poly', '_rand_ana_poly_complex', '_rand_organic'},
                   render_text=render_text, points_to_gmm=points_to_gmm)
    conf = selected(src / 'confirm_shapes.py', {'definitions', 'GLYPHS', 'FAMILIES'}, lib=lib)
    grid = selected(src / 'analyze_teachers_c18_c30.py', {'pdf_on_grid_fast'}).pdf_on_grid_fast
    return {s: grid(params, 96) for s, _, _, params in conf.definitions()}


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Manifest, protocol, extension, completeness, pairing, GPU overlap
    # ------------------------------------------------------------------
    section('1. MANIFEST, PAIRING & GPU OVERLAP')
    mans = {name: json.loads((RUNS / name / 'manifest.json').read_text(encoding='utf-8'))
            for name in ('e1_6_conf', 'e1_8_gpmi_conf', 'e1_6_sun_conf', 'e1_9_smc_tsp_conf')}
    cfgs = {name: json.loads((RUNS / name / 'analysis/analysis_config.json').read_text(encoding='utf-8'))
            for name in ('e1_6_conf', 'e1_8_gpmi_conf', 'e1_6_sun_conf', 'e1_9_smc_tsp_conf')}

    base_id = mans['e1_6_conf']['identity']
    ext_id = mans['e1_9_smc_tsp_conf']['identity']
    assert ext_id['checkpoints'] == base_id['checkpoints'], 'checkpoint hash mismatch'
    shared_code = set(base_id['code']) & set(ext_id['code'])
    code_diffs = {k: (base_id['code'][k], ext_id['code'][k])
                  for k in shared_code if base_id['code'][k] != ext_id['code'][k]}
    assert not code_diffs, f'shared code mismatch: {code_diffs}'
    bconf = dict(base_id['config'])
    econf = dict(ext_id['config'])
    ext_block = econf.pop('extension')
    bconf.pop('extension', None)
    assert econf == bconf, f'config mismatch: {set(econf) ^ set(bconf)}'
    want_ext = dict(version='smc_tsp_v1', methods=['smc', 'tsp_ucb'], smc_step=0.025, smc_headings=32,
                    tsp_n_points=12, tsp_min_dist=0.10, tsp_source='phi', tsp_fill=True)
    assert ext_block == want_ext, f'unexpected extension: {ext_block}'
    for k in ('d_max', 'step', 'ak_rule', 'gp_noise', 'lengthscale', 'href_sha'):
        for name in ('e1_8_gpmi_conf', 'e1_6_sun_conf', 'e1_9_smc_tsp_conf'):
            assert cfgs[name][k] == cfgs['e1_6_conf'][k], f'analysis_config mismatch {name}.{k}'
    status = json.loads((EXT / 'status.json').read_text(encoding='utf-8'))
    assert status['complete'] is True and status['total'] == 300 and status['budget_hit'] is False
    print(f'Manifest parity OK ({len(shared_code)} shared code hashes, 4 checkpoints, 25 truth_sha256, smc_tsp_v1 exact).')

    shapes = sorted(bconf['truth_sha256'].keys())
    assert len(shapes) == 25

    for name, man in mans.items():
        ident = man['identity']
        assert ident['checkpoints'] == base_id['checkpoints'], name
        assert all(ident['code'].get(key) == value for key, value in base_id['code'].items()), name
        assert {k: v for k, v in ident['config'].items() if k != 'extension'} == bconf, name
    exact = '--exact_grid' in sys.argv
    if exact:
        from research_2026_12 import confirm_shapes
        truth_96 = dict(confirm_shapes.load_conf25(96))
        assert confirm_shapes.hashes(truth_96.items()) == bconf['truth_sha256']
    else:
        truth_96 = numpy_grids()
        assert not {'jax', 'torch'}.intersection(sys.modules)
    grid_tol = 1e-11 if exact else 1e-5
    assert sorted(truth_96) == shapes
    pt_map = {s: norm_density(resample_96_to_64(g96)) for s, g96 in truth_96.items()}

    # Check all 300 missions exist and pair start + per-index noise + ds against e1_6_conf dit630@0
    max_start_diff = 0.0
    max_path0_diff = 0.0
    max_noise_diff = 0.0
    max_ds_diff = 0.0
    min_d_end = float('inf')
    min_rounds = 999
    max_rounds = 0
    for k in KERNELS:
        for s in shapes:
            for seed in (0, 1, 2):
                b_npz, b_js = mission_paths(BASE, k, s, seed, 'dit630@0')
                b_start = np.array(json.loads(b_js.read_text(encoding='utf-8'))['start'], dtype=np.float64)
                with np.load(b_npz) as zb:
                    b_noise = (zb['obs_val'] - zb['obs_clean']).copy()
                for m in EXT_METHODS:
                    e_npz, e_js = mission_paths(EXT, k, s, seed, m)
                    assert e_npz.is_file() and e_js.is_file(), f'missing {e_npz}'
                    e_meta = json.loads(e_js.read_text(encoding='utf-8'))
                    e_start = np.array(e_meta['start'], dtype=np.float64)
                    max_start_diff = max(max_start_diff, float(np.max(np.abs(e_start - b_start))))
                    with np.load(e_npz) as ze:
                        max_path0_diff = max(max_path0_diff, float(np.max(np.abs(ze['path_xy'][0] - e_start))))
                        e_noise = ze['obs_val'] - ze['obs_clean']
                        n_cmp = min(len(e_noise), len(b_noise))
                        if n_cmp > 0:
                            max_noise_diff = max(max_noise_diff, float(np.max(np.abs(e_noise[:n_cmp] - b_noise[:n_cmp]))))
                        dc = np.diff(ze['obs_cum_dist'])
                        if dc.size:
                            max_ds_diff = max(max_ds_diff, float(np.max(np.abs(dc - 5.0 / 64.0))))
                        min_d_end = min(min_d_end, float(ze['cum_dist'][-1]))
                        n_r = int(len(ze['cum_dist']))
                        min_rounds = min(min_rounds, n_r)
                        max_rounds = max(max_rounds, n_r)
    print(f'300/300 raw .npz/.json present; exact_grid={exact}; pairing vs e1_6_conf dit630@0: '
          f'max|d_start|={max_start_diff:.1e}, max|d_path0|={max_path0_diff:.1e}, '
          f'max|d_noise_all_idx|={max_noise_diff:.1e}, max|d_ds|={max_ds_diff:.1e}')
    assert max_start_diff == 0.0 and max_path0_diff < 1e-6 and max_noise_diff < 1e-12 and max_ds_diff < 1e-12
    print(f'min D_end={min_d_end:.3f} (>=60 -> 0 short-window missions), rounds range=[{min_rounds}, {max_rounds}]')

    # GPU overlap audit from logs
    w8_log = (RUNS / 'logs/w8_full_chain.log').read_text(encoding='utf-8')
    e19_log = (RUNS / 'logs/e1_9_conf_chain.log').read_text(encoding='utf-8')
    s2_log = (RUNS / 'logs/e1_sens_s2.log').read_text(encoding='utf-8')
    t_w8_end = dt.datetime.fromisoformat(re.findall(r'BB0-s42-full train invocation 2 exit 75 at (\S+)', w8_log)[-1])
    t_e19_start = dt.datetime.fromisoformat(re.findall(r'e1_9_smc_tsp_conf invocation 1 start (\S+)', e19_log)[0])
    t_e19_end = dt.datetime.fromisoformat(re.findall(r'e1_9_smc_tsp_conf invocation 1 exit 0 at (\S+)', e19_log)[0])
    t_s2_start = dt.datetime.fromisoformat(re.findall(r'e1_0_href_val_ls004 invocation 1 start (\S+)', s2_log)[0])
    gap_before = (t_e19_start - t_w8_end).total_seconds()
    gap_after = (t_s2_start - t_e19_end).total_seconds()
    print(f'GPU intervals: w8_end={t_w8_end.isoformat()}, e19_gpu=[{t_e19_start.isoformat()} .. {t_e19_end.isoformat()}], '
          f's2_start={t_s2_start.isoformat()}')
    print(f'GPU gaps: before=+{gap_before:.1f}s, after=+{gap_after:.1f}s -> overlap=0.0s')
    assert gap_before > 0 and gap_after > 0

    # ------------------------------------------------------------------
    # 2. Load H_ref, missions, horizons, rounds_info across all 4 CONF25 runs
    # ------------------------------------------------------------------
    section('2. HORIZON / RECOVERY / CELL / RATE RECOMPUTATION')
    href_data = json.loads(HREF_PATH.read_text(encoding='utf-8'))
    href_map = {}
    for k in KERNELS:
        for s, info in href_data[k].items():
            href_map[k, s] = float(info['H_ref'])

    run_methods = {
        'e1_6_conf': BASE_METHODS + EXTRA_14_METHODS,
        'e1_8_gpmi_conf': ('gpmi1',),
        'e1_6_sun_conf': SUN_METHODS_ALL,
        'e1_9_smc_tsp_conf': EXT_METHODS,
    }
    missions_raw = {}
    horizons_raw = collections.defaultdict(list)
    rounds_raw = collections.defaultdict(list)

    for run_id, keep_methods in run_methods.items():
        keep = set(keep_methods)
        for r in rd(RUNS / run_id / 'analysis/missions.csv'):
            if r['method'] in keep:
                missions_raw[r['kernel'], r['method'], r['shape'], int(r['seed'])] = r
        for r in rd(RUNS / run_id / 'analysis/horizons.csv'):
            if r['method'] in keep:
                horizons_raw[r['kernel'], r['method'], r['shape'], int(r['seed'])].append(
                    (float(r['D']), float(r['hellinger'])))
        for r in rd(RUNS / run_id / 'analysis/rounds_info.csv'):
            if r['method'] in keep:
                rounds_raw[r['kernel'], r['method'], r['shape'], int(r['seed'])].append(r)

    # Recompute endpoints for every mission directly from horizons.csv + rounds_info.csv + h_ref.json
    ep = collections.defaultdict(lambda: collections.defaultdict(dict))  # (ep, k, m)[shape][seed]
    rec90_info = collections.defaultdict(dict)
    max_rmdt90_diff = 0.0
    max_rmdt75_diff = 0.0
    max_rmdt95_diff = 0.0
    max_h0_diff = 0.0

    for key, mrow in missions_raw.items():
        k, m, s, seed = key
        href = href_map[k, s]
        assert abs(href - float(mrow['H_ref'])) < 1e-15
        pts = sorted((d, h) for d, h in horizons_raw[key] if d <= 60.0 and math.isfinite(h))
        arr = np.array(pts, dtype=np.float64)
        h0 = float(arr[0, 1])
        assert arr[0, 0] == 0.0
        max_h0_diff = max(max_h0_diff, abs(h0 - float(mrow['H0'])))
        r_curve = (h0 - arr[:, 1]) / (h0 - href)
        last_d = float(arr[-1, 0])
        ep['last', k, m][s][seed] = last_d

        for thr, tag, rec_col, time_col in (
            (0.75, 'RMDT75', 'rec75', 'time75'),
            (0.90, 'RMDT90', 'rec90', 'time90'),
            (0.95, 'RMDT95', 'rec95', 'time95'),
        ):
            t_obs, ok_obs = sustained(arr[:, 0], r_curve, thr, 60.0)
            if tag == 'RMDT90':
                ep['RMDT90_observed', k, m][s][seed] = t_obs
            if last_d < 60.0:
                t_val, ok_val = 60.0, False
            else:
                t_val, ok_val = t_obs, ok_obs
            ep[tag, k, m][s][seed] = t_val
            if tag == 'RMDT90':
                rec90_info[k, m][s, seed] = (ok_val, float(r_curve[-1]), last_d, t_obs)
            stored_ok = (mrow[rec_col] == 'True')
            stored_t = min(float(mrow[time_col]), 60.0) if stored_ok else 60.0
            assert ok_val == stored_ok, f'rec mismatch {key} {tag}: {ok_val} vs {stored_ok}'
            diff_t = abs(t_val - stored_t)
            if tag == 'RMDT90':
                max_rmdt90_diff = max(max_rmdt90_diff, diff_t)
            elif tag == 'RMDT75':
                max_rmdt75_diff = max(max_rmdt75_diff, diff_t)
            else:
                max_rmdt95_diff = max(max_rmdt95_diff, diff_t)

        # H window means (D in 1..60, early 1..15, mid 16..40, late 41..60)
        d_col, h_col = arr[:, 0], arr[:, 1]
        ep['H_mean', k, m][s][seed] = float(np.mean(h_col[(d_col >= 1) & (d_col <= 60)]))
        ep['H_early', k, m][s][seed] = float(np.mean(h_col[(d_col >= 1) & (d_col <= 15)]))
        ep['H_mid', k, m][s][seed] = float(np.mean(h_col[(d_col >= 16) & (d_col <= 40)]))
        ep['H_late', k, m][s][seed] = float(np.mean(h_col[(d_col >= 41) & (d_col <= 60)]))
        for D_val, h_val in pts:
            ep[f'H_{int(D_val)}', k, m][s][seed] = h_val

        # Round-end metrics
        rrows = sorted(rounds_raw[key], key=lambda x: int(x['round']))
        r12 = rrows[:12]
        assert len(r12) == 12, f'fewer than 12 rounds: {key}'
        r_end_curve = np.array([(h0 - float(rr['hellinger_end'])) / (h0 - href) for rr in r12], dtype=np.float64)
        kr, _ = sustained(np.arange(1, 13, dtype=np.float64), r_end_curve, 0.90, 12.0)
        ep['RMRT90', k, m][s][seed] = kr
        ep['H_round12', k, m][s][seed] = float(r12[-1]['hellinger_end'])
        ep['len12', k, m][s][seed] = float(np.mean([float(rr['realized_len']) for rr in r12]))
        ep['t_plan_mission_med', k, m][s][seed] = float(np.median([float(rr['t_plan']) for rr in rrows]))

    assert len(missions_raw) == 14 * 2 * 25 * 3 and min_d_end >= 60
    assert max(max_h0_diff, max_rmdt75_diff, max_rmdt90_diff, max_rmdt95_diff) < 1e-12
    print(f'{len(missions_raw)} CONF25 missions (all 14 methods) recomputed: max|dH0|={max_h0_diff:.1e}, '
          f'max|dRMDT75|={max_rmdt75_diff:.1e}, max|dRMDT90|={max_rmdt90_diff:.1e}, max|dRMDT95|={max_rmdt95_diff:.1e}')

    # ------------------------------------------------------------------
    # 3. Independent GP posterior replay on 27 raw .npz missions
    # ------------------------------------------------------------------
    if '--skip_gp' in sys.argv:
        section('3. INDEPENDENT GP POSTERIOR REPLAY (SKIPPED VIA --skip_gp)')
    else:
        section('3. INDEPENDENT GP POSTERIOR REPLAY')
        # Collect all unrecovered tsp_ucb missions + stratified recovered tsp_ucb & smc
        unrec_tsp = sorted((k, 'tsp_ucb', s, seed)
                           for k in KERNELS for (s, seed), (ok, _, _, _) in rec90_info[k, 'tsp_ucb'].items() if not ok)
        sample_keys = list(unrec_tsp)
        strat_shapes = ('conf_U0411', 'conf_gmm_complex_900002', 'conf_ana_poly_complex_900011', 'conf_organic_900013')
        for k in KERNELS:
            for idx, s in enumerate(strat_shapes):
                for m in EXT_METHODS:
                    cand = (k, m, s, idx % 3)
                    if cand not in sample_keys:
                        sample_keys.append(cand)

        sample_keys = sorted(set(sample_keys) | {
            ('rbf', m, s, i) for m in ('tsp_ucb', 'dit630@0') for s in shapes for i in range(3)})
        raw_times = {}
        max_gp_h_diff = 0.0
        max_round_end_diff = 0.0
        n_horizons_checked = 0
        for k, m, s, seed in sample_keys:
            npz_p, _ = mission_paths(BASE if m == 'dit630@0' else EXT, k, s, seed, m)
            pt = pt_map[s]
            with np.load(npz_p) as z:
                H_own = own_hell_curve(z, k, pt)
                assert np.isfinite(H_own).all()
                r = (H_own[0] - H_own) / (H_own[0] - href_map[k, s])
                raw_times[k, m, s, seed] = sustained(np.arange(61), r, 0.90, 60)[0]
                assert raw_times[k, m, s, seed] == ep['RMDT90', k, m][s][seed]
                # Also check round-end H from saved mu grids in .npz (mu[0] is prior, mu[r+1] is round r) vs rounds_info.csv
                mu_all = z['mu']
                rrows = sorted(rounds_raw[k, m, s, seed], key=lambda x: int(x['round']))
                assert mu_all.shape[0] == len(rrows) + 1
                for r_idx, rr in enumerate(rrows):
                    h_mu = hellinger(norm_density(mu_all[r_idx + 1]), pt)
                    max_round_end_diff = max(max_round_end_diff, abs(h_mu - float(rr['hellinger_end'])))
            h_csv = dict(horizons_raw[k, m, s, seed])
            for D in range(61):
                if np.isfinite(H_own[D]):
                    diff = abs(float(H_own[D]) - h_csv[float(D)])
                    max_gp_h_diff = max(max_gp_h_diff, diff)
                    n_horizons_checked += 1
        print(f'Checked {len(sample_keys)} raw missions ({len(unrec_tsp)} all unrecovered tsp_ucb + '
              f'{len(sample_keys) - len(unrec_tsp)} other), {n_horizons_checked} horizons: '
              f'max|H_own - horizons.csv|={max_gp_h_diff:.3e}, max|H_mu - rounds_info.csv|={max_round_end_diff:.3e}')
        assert max_gp_h_diff < grid_tol and max_round_end_diff < 1e-5
        raw_diff = np.round([np.mean([raw_times['rbf', 'tsp_ucb', s, i] - raw_times['rbf', 'dit630@0', s, i]
                                     for i in range(3)]) for s in shapes], 12)
        print('Raw RBF RMDT90 tsp_ucb vs dit630@0:', boot_ci(raw_diff), wilcoxon_both(raw_diff, 'less'))

    # ------------------------------------------------------------------
    # 4. Independent E_truth(60) directly from raw .npz path_xy
    # ------------------------------------------------------------------
    section('4. INDEPENDENT E_TRUTH(60) FROM RAW .NPZ PATHS')
    # Compute phi_k once per CONF25 shape directly from CONF25 truth (96x96)
    phi_k_map = {s: own_phi_k(g96) for s, g96 in truth_96.items()}

    # Recompute E_truth(60) for ALL 300 e1_9_smc_tsp_conf, 150 e1_8_gpmi_conf, 150 e1_6_sun_conf dit630+S60,
    # and check e1_6_conf against stored e_truth.csv + spot-check raw .npz of e1_6_conf
    etruth_raw = collections.defaultdict(lambda: collections.defaultdict(dict))
    for run_id, methods in (
        ('e1_9_smc_tsp_conf', EXT_METHODS),
        ('e1_8_gpmi_conf', ('gpmi1',)),
        ('e1_6_sun_conf', ('dit630+S60',)),
    ):
        for k in KERNELS:
            for m in methods:
                for s in shapes:
                    for seed in (0, 1, 2):
                        npz_p, _ = mission_paths(RUNS / run_id, k, s, seed, m)
                        with np.load(npz_p) as z:
                            if float(z['cum_dist'][-1]) < 60.0 - 1e-9:
                                continue
                            path60 = truncate_path(z['path_xy'], 60.0)
                        val = earc_from_path(path60, phi_k_map[s])
                        etruth_raw[k, m][s][seed] = val
                        ep['log_E_truth_60', k, m][s][seed] = math.log(val)

    n_valid = sum(len(v) for group in etruth_raw.values() for v in group.values())
    assert n_valid == 599
    # Load e1_6_conf e_truth.csv and spot-check eight raw .npz paths from e1_6_conf
    e16_etruth_csv = rd(BASE / 'analysis/stats_truth/e_truth.csv')
    for r in e16_etruth_csv:
        if r['method'] in BASE_METHODS:
            v = float(r['Earc_60'])
            if math.isfinite(v) and v > 0.0:
                etruth_raw[r['kernel'], r['method']][r['shape']][int(r['seed'])] = v
                ep['log_E_truth_60', r['kernel'], r['method']][r['shape']][int(r['seed'])] = math.log(v)

    max_e16_spot = 0.0
    for k in KERNELS:
        for m in ('dit630@0', 'igreedy'):
            for s in ('conf_U0411', 'conf_gmm_complex_900002'):
                npz_p, _ = mission_paths(BASE, k, s, 0, m)
                with np.load(npz_p) as z:
                    val = earc_from_path(truncate_path(z['path_xy'], 60.0), phi_k_map[s])
                max_e16_spot = max(max_e16_spot, abs(val - etruth_raw[k, m][s][0]))
    print(f'Computed E_truth(60) from {n_valid}/600 raw .npz (E1.9-CONF + GPMI + S60); '
          f'8-mission E1.6 raw spot-check max|d|={max_e16_spot:.3e}')
    assert max_e16_spot < (1e-11 if exact else 1e-4)

    # Check arithmetic vs geometric seed-averaging for E_truth(60) across all 11 compared methods
    print('E_truth(60) geometric (exp(median of mean log)) vs arithmetic (median of mean E):')
    max_pct_other = 0.0
    for k in KERNELS:
        for m in ('old500@0', 'dit630@0', 'lin+A100', 'dit630+A25', 'dit630+S60', 'igreedy', 'gpmi1', 'tsp_ucb', 'smc', 'lawn'):
            geom = math.exp(float(np.median([np.mean([math.log(x) for x in etruth_raw[k, m][s].values()])
                                             for s in shapes if etruth_raw[k, m].get(s)])))
            arith = float(np.median([np.mean(list(etruth_raw[k, m][s].values()))
                                     for s in shapes if etruth_raw[k, m].get(s)]))
            pct = 100.0 * abs(geom - arith) / arith
            if m not in ('tsp_ucb', 'smc'):
                max_pct_other = max(max_pct_other, pct)
            print(f'  {k:3s} {m:10s}: geom={geom:6.3f}, arith={arith:6.3f}, |diff|={pct:4.2f}%')
    print(f'Max |geom - arith| among non-(tsp_ucb,smc) methods: {max_pct_other:.2f}%')

    # ------------------------------------------------------------------
    # 5. Verify ALL 28 registered rows in e19_conf_families.csv
    # ------------------------------------------------------------------
    section('5. ALL 28 REGISTERED TESTS (e19_conf_families.csv)')
    dirs = {(r['family'], r['kernel'], r['reference'], r['endpoint']):
            (float(r['median_diff']), str(r['reject_holm']) == 'True')
            for r in rd(DIRS_PATH)}
    fam_csv = rd(OUT / 'e19_conf_families.csv')
    assert len(fam_csv) == 28

    def unit_diffs(e: str, k: str, a: str, b: str, keep_fn=None) -> tuple[np.ndarray, int, int]:
        la, lb = ep['last', k, a], ep['last', k, b]
        va, vb = ep[e, k, a], ep[e, k, b]
        us = []
        n_pairs = 0
        for s in shapes:
            if keep_fn and not keep_fn(s):
                continue
            ds = [va[s][i] - vb[s][i] for i in (0, 1, 2)
                  if i in va.get(s, {}) and i in vb.get(s, {}) and math.isfinite(va[s][i] - vb[s][i])]
            if ds:
                us.append(float(np.mean(ds)))
                n_pairs += len(ds)
        u = np.round(np.array(us, dtype=np.float64), 12)
        end = 60 if e in ('H_mean', 'H_late', 'H_60', 'log_E_truth_60') else (15 if e == 'H_early' else (40 if e == 'H_mid' else 0))
        short = sum(min(la[s][i], lb[s][i]) < end for s in shapes for i in (0, 1, 2))
        return u, n_pairs, short

    own_fam = {}
    for fname, method, refs in FAMILIES_DEF:
        for e in ('RMDT90', 'H_mean'):
            rows_f = []
            for k in KERNELS:
                for b in refs:
                    u, n_pairs, short = unit_diffs(e, k, method, b)
                    vmed, vrej = dirs[fname, k, b, e]
                    side = 'none' if vmed == 0.0 else ('greater' if vmed > 0.0 else 'less')
                    p_one, p_two = wilcoxon_both(u, side)
                    blocked = short > 0
                    p_use = 1.0 if blocked else p_one
                    p_two_use = 1.0 if blocked else p_two
                    est, lo, hi = boot_ci(u, 'median')
                    rows_f.append(dict(
                        family=fname, endpoint=e, kernel=k, method=method, reference=b,
                        n_units=len(u), n_pairs=n_pairs, n_nonzero=int(np.count_nonzero(u)),
                        n_better=int(np.sum(u < 0)), short=short, median_diff=est, ci_lo=lo, ci_hi=hi,
                        mean_diff=float(np.mean(u)), p_observed=p_one, p_two_raw=p_two,
                        p=p_use, p_two=p_two_use, direction=side, val_median=vmed, val_reject=vrej,
                    ))
            padj = holm_adj([r['p'] for r in rows_f])
            for r, ph in zip(rows_f, padj):
                r['p_holm'] = ph
                r['reject_holm'] = ph < 0.05
                r['status'] = classify(r['val_median'], r['val_reject'], r['median_diff'], r['reject_holm'], r['p_two'])
                own_fam[fname, e, r['kernel'], r['method'], r['reference']] = r

    max_fam_d = collections.defaultdict(float)
    for r in fam_csv:
        key = (r['family'], r['endpoint'], r['kernel'], r['method'], r['reference'])
        o = own_fam[key]
        for col in ('median_diff', 'ci_lo', 'ci_hi', 'mean_diff', 'p_observed', 'p', 'p_two', 'p_holm'):
            max_fam_d[col] = max(max_fam_d[col], abs(float(r[col]) - o[col]))
        assert int(r['n_units']) == o['n_units'] and int(r['n_pairs']) == o['n_pairs']
        assert int(r['n_better']) == o['n_better'] and int(r['short_window_missions']) == o['short']
        assert r['direction'] == o['direction'] and r['status'] == o['status']
        assert float(r['val_median']) == o['val_median'] and (r['val_reject'] == 'True') == o['val_reject']
        assert int(r['family_size']) == (2 if r['family'] == 'sun' else 6)
        assert (r['reject_holm'] == 'True') == o['reject_holm']
    print('All 28 e19_conf_families.csv rows verified:')
    for col, val in max_fam_d.items():
        print(f'  max|d_{col}| = {val:.3e}')
    assert max(max_fam_d.values()) < 1e-12

    # Audit Footnote 1 of 08 §20.5 specifically!
    fn1_h = own_fam['sun', 'H_mean', 'ak', 'tsp_ucb', 'dit630+S60']
    u_obs, _, _ = unit_diffs('RMDT90_observed', 'ak', 'tsp_ucb', 'dit630+S60')
    est_o, lo_o, hi_o = boot_ci(u_obs, 'median')
    p_obs_one, p_obs_two = wilcoxon_both(u_obs, 'less')
    print(f'Footnote 1 audit (ak tsp_ucb vs dit630+S60):')
    print(f'  H_mean: p_observed(one-sided greater)={fn1_h["p_observed"]:.6f}, p_two_raw(two-sided)={fn1_h["p_two_raw"]:.6f}')
    print(f'  RMDT90_observed: median={est_o:+.4f} [{lo_o:+.4f}; {hi_o:+.4f}], p_one={p_obs_one:.6f}, p_two={p_obs_two:.6f}')

    # ------------------------------------------------------------------
    # 6. Verify ALL 304 exploratory rows, 22 cell rows, 22 rate rows
    # ------------------------------------------------------------------
    section('6. EXPLORATORY (304), CELLS (22), RATES (22) & SUMMARY (4)')
    exp_csv = rd(OUT / 'e19_conf_exploratory.csv')
    assert len(exp_csv) == 304
    max_exp_med = max_exp_ci = max_exp_p = max_exp_fac = 0.0
    for r in exp_csv:
        u, n_pairs, short = unit_diffs(r['endpoint'], r['kernel'], r['method'], r['reference'])
        est, lo, hi = boot_ci(u, 'median')
        _, p_two = wilcoxon_both(u, 'less')
        p_exp = 1.0 if short > 0 else p_two
        max_exp_med = max(max_exp_med, abs(float(r['median_diff']) - est))
        max_exp_ci = max(max_exp_ci, abs(float(r['ci_lo']) - lo), abs(float(r['ci_hi']) - hi))
        max_exp_p = max(max_exp_p, abs(float(r['p_uncorrected']) - p_exp))
        assert int(r['n_pairs']) == n_pairs and int(r['short_window_missions']) == short
        if r['endpoint'].startswith('log_'):
            max_exp_fac = max(max_exp_fac, abs(float(r['factor_median']) - math.exp(est)),
                              abs(float(r['factor_lo']) - math.exp(lo)), abs(float(r['factor_hi']) - math.exp(hi)))
    print(f'All 304 e19_conf_exploratory.csv rows verified: max|d_med|={max_exp_med:.3e}, '
          f'max|d_ci|={max_exp_ci:.3e}, max|d_p|={max_exp_p:.3e}, max|d_fac|={max_exp_fac:.3e}')

    cells_csv = rd(OUT / 'e19_conf_cells.csv')
    assert len(cells_csv) == 22
    max_cell_diff = 0.0
    for r in cells_csv:
        k, m = r['kernel'], r['method']
        share = float(np.mean([ok for ok, _, _, _ in rec90_info[k, m].values()]))
        n_short = sum(v < 60.0 for d in ep['last', k, m].values() for v in d.values())
        max_cell_diff = max(max_cell_diff, abs(float(r['share_rec90']) - share))
        assert int(r['n_short']) == n_short
        for e in ('RMDT90', 'RMDT75', 'H_mean', 'H_early', 'H_mid', 'H_late', 'H_60', 'log_E_truth_60'):
            u = np.array([np.mean(list(ep[e, k, m][s].values())) for s in shapes if ep[e, k, m].get(s)])
            med = float(np.median(u))
            max_cell_diff = max(max_cell_diff, abs(float(r[f'{e}_median']) - med))
    print(f'All 22 e19_conf_cells.csv rows verified: max|d|={max_cell_diff:.3e}')

    # Rates (t_plan_median, round_len_median, gain_per_m_rounds, gain_per_m_mission)
    rates_csv = rd(OUT / 'e19_conf_rates.csv')
    assert len(rates_csv) == 22
    max_rate_diff = 0.0
    for r in rates_csv:
        k, m = r['kernel'], r['method']
        t_all = [float(rr['t_plan']) for s in shapes for i in (0, 1, 2) for rr in rounds_raw[k, m, s, i]]
        l_all = [float(rr['realized_len']) for s in shapes for i in (0, 1, 2) for rr in rounds_raw[k, m, s, i]]
        g_rounds = [float(rr['info_gain_per_m'])
                    for s in shapes for i in (0, 1, 2) for rr in rounds_raw[k, m, s, i]
                    if math.isfinite(float(rr['info_gain_per_m']))]
        g_miss = []
        for s in shapes:
            u_vals = []
            for i in (0, 1, 2):
                rrows = rounds_raw[k, m, s, i]
                tot_g = sum(float(rr['info_gain']) for rr in rrows)
                tot_l = sum(float(rr['realized_len']) for rr in rrows)
                if math.isfinite(tot_g) and tot_l > 0:
                    u_vals.append(tot_g / tot_l)
            if u_vals:
                g_miss.append(float(np.mean(u_vals)))
        max_rate_diff = max(max_rate_diff,
                            abs(float(r['t_plan_median']) - float(np.median(t_all))),
                            abs(float(r['round_len_median']) - float(np.median(l_all))),
                            abs(float(r['gain_per_m_rounds']) - float(np.median(g_rounds))),
                            abs(float(r['gain_per_m_mission']) - float(np.median(g_miss))))
    print(f'All 22 e19_conf_rates.csv rows verified: max|d|={max_rate_diff:.3e}')

    # Summary.csv (4 rows of e1_9_smc_tsp_conf/analysis/summary.csv)
    sum_csv = rd(EXT / 'analysis/summary.csv')
    assert len(sum_csv) == 4
    max_sum_diff = 0.0
    for r in sum_csv:
        k, m = r['kernel'], r['method']
        p90 = float(np.mean([ok for ok, _, _, _ in rec90_info[k, m].values()]))
        rmdt90 = float(np.mean([ep['RMDT90', k, m][s][i] for s in shapes for i in (0, 1, 2)]))
        rmdt75 = float(np.mean([ep['RMDT75', k, m][s][i] for s in shapes for i in (0, 1, 2)]))
        rmdt95 = float(np.mean([ep['RMDT95', k, m][s][i] for s in shapes for i in (0, 1, 2)]))
        h60_m = float(np.median([ep['H_60', k, m][s][i] for s in shapes for i in (0, 1, 2)]))
        max_sum_diff = max(max_sum_diff, abs(float(r['p_rec90']) - p90), abs(float(r['rmdt90']) - rmdt90),
                           abs(float(r['rmdt75']) - rmdt75), abs(float(r['rmdt95']) - rmdt95),
                           abs(float(r['median_H_60']) - h60_m))
    print(f'All 4 summary.csv rows verified: max|d|={max_sum_diff:.3e}')

    # ------------------------------------------------------------------
    # 7. Audit CPU contention windows & planning time table in 08 §20.5
    # ------------------------------------------------------------------
    section('7. CPU CONTENTION WINDOWS & PLANNING TIMES (08 §20.5 TABLE 3)')
    day = dt.date(2026, 12, 28)
    win = [tuple(dt.datetime.combine(day, dt.time.fromisoformat(t)).timestamp() for t in w) for w in WINDOWS]
    busy = set()
    for k in KERNELS:
        for m in EXT_METHODS:
            for s in shapes:
                for seed in (0, 1, 2):
                    npz_p, _ = mission_paths(EXT, k, s, seed, m)
                    end = npz_p.stat().st_mtime
                    wall_s = float(missions_raw[k, m, s, seed]['wall_s'])
                    if any(end >= lo and end - wall_s - 5.0 <= hi for lo, hi in win):
                        busy.add((k, m, s, seed))
    print(f'Contended missions in E1.9-CONF: {len(busy)} -> {collections.Counter((b[0], b[1]) for b in busy)}')
    assert len(busy) == 124
    assert max(max_exp_med, max_exp_ci, max_exp_fac, max_cell_diff) < (1e-10 if exact else 1e-4)
    assert max(max_exp_p, max_rate_diff, max_sum_diff) < 1e-12
    for k in KERNELS:
        for m in ('gpmi1', 'tsp_ucb', 'dit630+S60', 'dit630@0', 'smc', 'igreedy'):
            # Compare (a) median of mission medians (all vs clean) and (b) median of all rounds (rates.csv)
            m_all = [ep['t_plan_mission_med', k, m][s][i] for s in shapes for i in (0, 1, 2)]
            m_clean = [ep['t_plan_mission_med', k, m][s][i] for s in shapes for i in (0, 1, 2) if (k, m, s, i) not in busy]
            r_all = [float(rr['t_plan']) for s in shapes for i in (0, 1, 2) for rr in rounds_raw[k, m, s, i]]
            r_clean = [float(rr['t_plan']) for s in shapes for i in (0, 1, 2) if (k, m, s, i) not in busy for rr in rounds_raw[k, m, s, i]]
            print(f'  {k:3s} {m:10s}: mission_med(all)={np.median(m_all):.4f} clean={np.median(m_clean):.4f} (n={len(m_clean)}) '
                  f'| round_med(all)={np.median(r_all):.4f} clean={np.median(r_clean):.4f}')

    # ------------------------------------------------------------------
    # 8. Audit EVERY number in 08 §20.5 Table 3, Explorativ bullets & 99
    # ------------------------------------------------------------------
    section('8. REPORT CLAIMS AUDIT (08 §20.5 & 99)')
    print('--- Table 3 (Kennzahlen): share_rec90, mean RMDT90, mean RMRT90 [CI], mean H_mean, med H(60), geom E_truth(60) ---')
    for k in KERNELS:
        for m in ('gpmi1', 'tsp_ucb', 'dit630+S60', 'igreedy', 'dit630@0', 'smc'):
            share = float(np.mean([ok for ok, _, _, _ in rec90_info[k, m].values()]))
            u_rmdt = np.array([np.mean(list(ep['RMDT90', k, m][s].values())) for s in shapes])
            u_rmrt = np.array([np.mean(list(ep['RMRT90', k, m][s].values())) for s in shapes])
            r_est, r_lo, r_hi = boot_ci(u_rmrt, 'mean')
            u_hm = np.array([np.mean(list(ep['H_mean', k, m][s].values())) for s in shapes])
            u_h60 = np.array([np.mean(list(ep['H_60', k, m][s].values())) for s in shapes if ep['H_60', k, m].get(s)])
            u_et = np.array([np.mean(list(ep['log_E_truth_60', k, m][s].values())) for s in shapes if ep['log_E_truth_60', k, m].get(s)])
            print(f'  {k:3s} {m:10s}: rec={share:.4f} RMDT90_mean={u_rmdt.mean():.2f} '
                  f'RMRT90={r_est:.2f} [{r_lo:.2f}; {r_hi:.2f}] H_mean_mean={u_hm.mean():.4f} '
                  f'H60_med={np.median(u_h60):.4f} E_truth_geom={math.exp(np.median(u_et)):.3f}')

    print('--- Explorativ bullets: D=10, D=20..60, D=60, equal rounds, E_truth factors ---')
    for label, e, k, a, b in (
        ('D10 RBF tsp vs S60', 'H_10', 'rbf', 'tsp_ucb', 'dit630+S60'),
        ('D10 AK tsp vs S60', 'H_10', 'ak', 'tsp_ucb', 'dit630+S60'),
        ('D60 RBF tsp vs S60', 'H_60', 'rbf', 'tsp_ucb', 'dit630+S60'),
        ('D60 AK tsp vs S60', 'H_60', 'ak', 'tsp_ucb', 'dit630+S60'),
        ('D10 RBF tsp vs dit@0', 'H_10', 'rbf', 'tsp_ucb', 'dit630@0'),
        ('D10 AK tsp vs dit@0', 'H_10', 'ak', 'tsp_ucb', 'dit630@0'),
        ('D20 RBF tsp vs dit@0', 'H_20', 'rbf', 'tsp_ucb', 'dit630@0'),
        ('D20 AK tsp vs dit@0', 'H_20', 'ak', 'tsp_ucb', 'dit630@0'),
        ('D30 RBF tsp vs dit@0', 'H_30', 'rbf', 'tsp_ucb', 'dit630@0'),
        ('D30 AK tsp vs dit@0', 'H_30', 'ak', 'tsp_ucb', 'dit630@0'),
        ('D45 RBF tsp vs dit@0', 'H_45', 'rbf', 'tsp_ucb', 'dit630@0'),
        ('D45 AK tsp vs dit@0', 'H_45', 'ak', 'tsp_ucb', 'dit630@0'),
        ('D60 RBF tsp vs dit@0', 'H_60', 'rbf', 'tsp_ucb', 'dit630@0'),
        ('D60 AK tsp vs dit@0', 'H_60', 'ak', 'tsp_ucb', 'dit630@0'),
        ('RMRT90 RBF tsp vs dit@0', 'RMRT90', 'rbf', 'tsp_ucb', 'dit630@0'),
        ('RMRT90 AK tsp vs dit@0', 'RMRT90', 'ak', 'tsp_ucb', 'dit630@0'),
        ('H@r12 RBF tsp vs dit@0', 'H_round12', 'rbf', 'tsp_ucb', 'dit630@0'),
        ('H@r12 AK tsp vs dit@0', 'H_round12', 'ak', 'tsp_ucb', 'dit630@0'),
        ('E_truth RBF tsp/dit@0', 'log_E_truth_60', 'rbf', 'tsp_ucb', 'dit630@0'),
        ('E_truth AK tsp/dit@0', 'log_E_truth_60', 'ak', 'tsp_ucb', 'dit630@0'),
        ('E_truth RBF tsp/igreedy', 'log_E_truth_60', 'rbf', 'tsp_ucb', 'igreedy'),
        ('E_truth AK tsp/igreedy', 'log_E_truth_60', 'ak', 'tsp_ucb', 'igreedy'),
        ('E_truth RBF tsp/S60', 'log_E_truth_60', 'rbf', 'tsp_ucb', 'dit630+S60'),
        ('E_truth AK tsp/S60', 'log_E_truth_60', 'ak', 'tsp_ucb', 'dit630+S60'),
        ('E_truth RBF smc/dit@0', 'log_E_truth_60', 'rbf', 'smc', 'dit630@0'),
        ('E_truth AK smc/dit@0', 'log_E_truth_60', 'ak', 'smc', 'dit630@0'),
    ):
        u, npairs, _ = unit_diffs(e, k, a, b)
        est, lo, hi = boot_ci(u, 'median')
        _, p2 = wilcoxon_both(u, 'less')
        if e.startswith('log_'):
            print(f'  {label:24s}: fac={math.exp(est):.3f} [{math.exp(lo):.3f}; {math.exp(hi):.3f}] '
                  f'better={int(np.sum(u < 0))}/{len(u)} n_pairs={npairs} p2={p2:.3g}')
        else:
            print(f'  {label:24s}: med={est:+.4f} [{lo:+.4f}; {hi:+.4f}] '
                  f'better={int(np.sum(u < 0))}/{len(u)} n_pairs={npairs} p2={p2:.3g}')

    # Round lengths (first 12 rounds) for tsp_ucb
    for k in KERNELS:
        u_l = np.array([np.mean(list(ep['len12', k, 'tsp_ucb'][s].values())) for s in shapes])
        print(f'  tsp_ucb len12 {k}: median={np.median(u_l):.3f}, mean={np.mean(u_l):.3f}')

    # 14-method horizon ranking!
    print('--- 14-method horizon ranking (CONF25) ---')
    all_14 = sorted({m for k2, m in rec90_info if k2 == 'rbf'})
    print(f'  count of methods = {len(all_14)}: {all_14}')
    for k in KERNELS:
        for D in (5, 10, 15, 20, 30, 45, 60):
            ranked = []
            for m in all_14:
                u = np.array([np.mean(list(ep[f'H_{D}', k, m][s].values())) for s in shapes if ep[f'H_{D}', k, m].get(s)])
                ranked.append((float(np.median(u)), m))
            ranked.sort()
            u_gap, _, _ = unit_diffs(f'H_{D}', k, ranked[0][1], ranked[1][1])
            g_est, g_lo, g_hi = boot_ci(u_gap, 'median')
            _, g_p2 = wilcoxon_both(u_gap, 'less')
            print(f'  {k:3s} D={D:2d}: 1={ranked[0][1]}({ranked[0][0]:.4f}) 2={ranked[1][1]}({ranked[1][0]:.4f}) '
                  f'3={ranked[2][1]}({ranked[2][0]:.4f}) | 1-2={g_est:+.4f} [{g_lo:+.4f}; {g_hi:+.4f}] p2={g_p2:.3g}')

    # Check RBF D=15 gpmi1 vs tsp_ucb (since 14 methods include tsp_ucb)
    for k, D, a, b in (('rbf', 15, 'gpmi1', 'tsp_ucb'), ('rbf', 15, 'gpmi1', 'dit630+S60'), ('rbf', 60, 'gpmi1', 'tsp_ucb')):
        u_gap, _, _ = unit_diffs(f'H_{D}', k, a, b)
        g_est, g_lo, g_hi = boot_ci(u_gap, 'median')
        _, g_p2 = wilcoxon_both(u_gap, 'less')
        print(f'  check {k} D={D} {a}-{b}: {g_est:+.4f} [{g_lo:+.4f}; {g_hi:+.4f}] better={int(np.sum(u_gap<0))}/25 p2={g_p2:.3g}')

    # Shape families for AK tsp_ucb vs igreedy, gpmi1
    print('--- Shape families (AK tsp_ucb RMDT90) ---')
    for b in ('dit630@0', 'igreedy', 'gpmi1', 'dit630+S60'):
        for f in ('glyph', 'gmm', 'polygon', 'organic'):
            u, _, _ = unit_diffs('RMDT90', 'ak', 'tsp_ucb', b, lambda s, ff=f: shape_family(s) == ff)
            print(f'  ak tsp_ucb vs {b:10s} [{f:7s}]: med={np.median(u):+.2f} better={int(np.sum(u<0))}/{len(u)} worse={int(np.sum(u>0))}')

    # Unrecovered runs for tsp_ucb
    print('--- Unrecovered tsp_ucb runs ---')
    for k in KERNELS:
        bad = sorted((s, i, r_end, last_d)
                     for (s, i), (ok, r_end, last_d, _) in rec90_info[k, 'tsp_ucb'].items() if not ok)
        r_vals = [x[2] for x in bad]
        print(f'  {k}: n={len(bad)}, min_r={min(r_vals):.4f}, max_r={max(r_vals):.4f}, details={[(s,i,round(r,3)) for s,i,r,_ in bad]}')

    print('\nALL CHECKS COMPLETED SUCCESSFULLY.')


if __name__ == '__main__':
    main()
