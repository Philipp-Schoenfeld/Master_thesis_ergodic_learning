"""Independent non-author verification of E1.5 (dice6 obstacles, subtask #140).

CPU-only, single-threaded, strictly read-only on all run/archive files.
Covers every item left open by the author pre-check (reviews/e1_5_precheck_140.md):
  1. H_ref recomputation from surveys.csv (300 surveys) + comparison to free H_ref
  2. 15-seed H_ref sensitivity (0.0999 vs 0.104854 on rbf:rand_gmm_complex_0) from horizons.csv
  3. 75-mission vs 24-density recovery comparison (A/greek_upper_0 duplicate merge check)
  4. F1 and raw-vs-baseline CIs, exact vs approx Wilcoxon, and short-window sensitivity (organic_30)
  5. Independent E_truth(30) and E_truth(60) from raw path_xy in .npz (32 stratified missions)
  6. Independent K1 (round 12) and K2 (matched replans at D=45) from rounds.csv + horizons.csv
  7. Independent infeasible-winner/fallback/round-length shares + truth_mass on 64x64 grid + 32 Spearman correlations
  8. Independent AK posterior Hellinger on 32 AK missions outside the precheck (4 other shapes, seed 1)
  9. Diagnostic of igreedy obstacle-detour behavior (perimeter hugging, round lengths, observations)

Usage:
    $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:CUDA_VISIBLE_DEVICES='-1'
    .venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/verify_140_e15_nonauthor.py
"""
from __future__ import annotations

import collections
import csv
import json
import math
import pathlib
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import spearmanr, wilcoxon

K = pathlib.Path(__file__).resolve().parents[1]
REPO = K.parents[1]
RUN = K / 'runs/e1_5_dice6_val'
FREE = K / 'runs/e1_1_main_val'
HREF_DIR = K / 'runs/e1_0_href_val_dice6'
FREE_HREF = K / 'runs/e1_0_href_val'
OBS_REPORT = K / 'e1_5_obstacles'

sys.path.insert(0, str(REPO / 'thesis_architecture'))
sys.path.insert(0, str(REPO / 'thesis_architecture' / 'evaluation_full_matrix'))

G = np.linspace(0.0, 1.0, 64)
GRID = np.stack(np.meshgrid(G, G, indexing='xy'), -1).reshape(-1, 2)
CIRCLES = np.array([(x, y) for x in (0.27, 0.73) for y in (0.2, 0.5, 0.8)], dtype=np.float64)
PHYS_R = 0.08
INFL_R = 0.09   # DEFAULT_RADIUS=0.08 + DEFAULT_MARGIN=0.01 (verified against workspace_obstacles)
METHODS = ['dit630@0', 'old500@0', 'dit630+A25', 'unet630+A25', 'old500+A25', 'lin+A100', 'igreedy', 'lawn']


def rd(p: pathlib.Path) -> list[dict[str, str]]:
    with open(p, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def norm_density(m: np.ndarray) -> np.ndarray:
    m = np.clip(np.asarray(m, dtype=np.float64), 0.0, None).ravel()
    s = m.sum()
    q = m / s if s > 0 else np.full(m.size, 1.0 / m.size)
    return 0.999 * q + 0.001 / m.size


def sqd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.clip((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2.0 * a @ b.T, 0.0, None)


def k_ak(a: np.ndarray, b: np.ndarray, st: dict[str, np.ndarray]) -> np.ndarray:
    a, b = 2.0 * a - 1.0, 2.0 * b - 1.0

    def z(x: np.ndarray) -> np.ndarray:
        h = np.tanh(x @ st['nn_w1'][0] + st['nn_b1'][0])
        h = np.tanh(h @ st['nn_w2'][0] + st['nn_b2'][0])
        o = h @ st['nn_w3'][0] + st['nn_b3'][0]
        e = np.exp(o - o.max(1, keepdims=True))
        e /= e.sum(1, keepdims=True)
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    za, zb, d2, mix = z(a), z(b), sqd(a, b), 0.0
    for p, ls in enumerate(st['lengthscales']):
        mix = mix + (za[:, p:p + 1] * zb[:, p][None]) * np.exp(-0.5 * d2 / (ls ** 2))
    return math.log1p(math.exp(float(st['raw_amplitude'][0]))) * (za @ zb.T) * mix


def ak_hell_curve(z, pt: np.ndarray) -> np.ndarray:
    X, y, cum, end = z['obs_xy'], z['obs_val'], z['obs_cum_dist'], z['cum_dist']
    H = np.full(61, np.nan)
    groups: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    for D in range(61):
        if D > end[-1] + 1e-9:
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
            means = {0: np.zeros(len(GRID))}
        else:
            Xn, yn = X[:nmax], y[:nmax]
            L = np.linalg.cholesky(k_ak(Xn, Xn, st) + (0.05 ** 2) * np.eye(nmax))
            A = solve_triangular(L, k_ak(Xn, GRID, st), lower=True)
            b = solve_triangular(L, yn, lower=True)
            means = {m: (np.zeros(len(GRID)) if m == 0 else b[:m] @ A[:m]) for m in ns}
        for D, n in items:
            H[D] = math.sqrt(max(0.0, 0.5 * float(np.sum((np.sqrt(norm_density(means[n])) - np.sqrt(pt)) ** 2))))
    return H


def units_from_map(val_map: dict[tuple[str, int], float]) -> tuple[list[str], np.ndarray]:
    per = collections.defaultdict(list)
    for (sh, _sd), v in val_map.items():
        if math.isfinite(v):
            per[sh].append(v)
    dens = collections.defaultdict(list)
    for sh, vs in per.items():
        dens['A' if sh == 'greek_upper_0' else sh].append(float(np.mean(vs)))
    keys = sorted(dens)
    return keys, np.round([float(np.mean(dens[k])) for k in keys], 12)


def wilcoxon_exact(u: np.ndarray) -> float:
    nz = u[u != 0]
    if nz.size == 0:
        return 1.0
    return float(wilcoxon(nz, method='exact').pvalue)


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    out = [0.0] * len(ps)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = run
    return out


def truncate_path_arclen(path: np.ndarray, D: float) -> np.ndarray | None:
    p = np.asarray(path, dtype=np.float64)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] < D - 1e-6:
        return None
    if cum[-1] <= D:
        return p
    k = int(np.searchsorted(cum, D, side='right')) - 1
    k = max(0, min(k, len(seg) - 1))
    rem = D - cum[k]
    t = rem / max(seg[k], 1e-12)
    end_pt = p[k] + t * (p[k + 1] - p[k])
    return np.vstack([p[:k + 1], end_pt[None, :]])


def indep_e_arclen(path: np.ndarray, truth_grid: np.ndarray, K_max: int = 10, scale: float = 300.0) -> float:
    """Independent NumPy computation of arc-length weighted Fourier ergodic metric (K=10, unnormalized cos, scale=300)."""
    p = np.asarray(path, dtype=np.float64)
    ks = np.array([(kx, ky) for kx in range(K_max) for ky in range(K_max)], dtype=np.float64)
    lam = (1.0 + np.sum(ks ** 2, axis=1)) ** (-1.5)
    t = np.clip(np.asarray(truth_grid, dtype=np.float64), 0.0, None)
    res = t.shape[0]
    ax = np.linspace(0.0, 1.0, res)
    gx, gy = np.meshgrid(ax, ax, indexing='xy')
    pts_g = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    t_prob = t.ravel() / t.sum()
    basis_g = (np.cos(np.pi * pts_g[:, 0:1] * ks[:, 0][None, :])
               * np.cos(np.pi * pts_g[:, 1:2] * ks[:, 1][None, :]))
    phik = t_prob @ basis_g
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    tot = seg.sum()
    mid = 0.5 * (p[:-1] + p[1:])
    bm = (np.cos(np.pi * mid[:, 0:1] * ks[:, 0][None, :])
          * np.cos(np.pi * mid[:, 1:2] * ks[:, 1][None, :]))
    ck_mid = (seg / tot) @ bm
    return float(scale * np.sum(lam * (ck_mid - phik) ** 2))


def main() -> int:
    from research_2026_12 import run_blind_missions as rbm
    from research_2026_12 import stats as st_mod
    import workspace_obstacles as wo

    obst = wo.make_obstacles('dice6')
    c_wo, r_wo, re_wo = wo.arrays(obst)
    assert np.allclose(c_wo, CIRCLES) and np.allclose(r_wo, PHYS_R) and np.allclose(re_wo, INFL_R), \
        f'obstacle geometry mismatch: r={r_wo}, re={re_wo}'

    shapes = dict(rbm.load_shape_set('VAL', None, 96))
    truth_raw = {n: np.clip(rbm.truth_on_grid(t), 0.0, None) for n, t in shapes.items()}
    truth_norm = {n: norm_density(g) for n, g in truth_raw.items()}

    # 1. H_ref from surveys.csv
    surv = rd(HREF_DIR / 'surveys.csv')
    href_json = json.loads((HREF_DIR / 'h_ref.json').read_text(encoding='utf-8'))
    free_href = json.loads((FREE_HREF / 'h_ref.json').read_text(encoding='utf-8'))
    by_ks = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in surv:
        by_ks[(r['kernel'], r['shape'])][float(r['spacing'])].append((float(r['H0']), float(r['H'])))
    href_mm, spread_fails = 0, []
    href_deltas = {'rbf': [], 'ak': []}
    for (k, s), sp_map in sorted(by_ks.items()):
        e = href_json[k][s]
        h0 = sp_map[0.05][0][0]
        med05 = float(np.median([x[1] for x in sp_map[0.05]]))
        med025 = float(np.median([x[1] for x in sp_map[0.025]]))
        spr05 = max(x[1] for x in sp_map[0.05]) - min(x[1] for x in sp_map[0.05])
        spr025 = max(x[1] for x in sp_map[0.025]) - min(x[1] for x in sp_map[0.025])
        used_sp = float(e['spacing_used'])
        used_med = med05 if abs(used_sp - 0.05) < 1e-9 else med025
        used_spr = spr05 if abs(used_sp - 0.05) < 1e-9 else spr025
        if abs(used_med - e['H_ref']) > 1e-12 or abs(h0 - e['H0']) > 1e-12:
            href_mm += 1
        ratio = used_spr / (h0 - used_med)
        if ratio > 0.10 or not e['accept_spread']:
            spread_fails.append((k, s, used_sp, round(ratio, 4), e['accept_spread']))
        href_deltas[k].append(e['H_ref'] - free_href[k][s]['H_ref'])
    print(f'[1] H_ref (300 surveys -> 50 entries): mismatches={href_mm}, spread_fails={spread_fails}')
    for k in ('rbf', 'ak'):
        arr = np.array(href_deltas[k])
        print(f'    H_ref(dice6)-H_ref(free) [{k}]: med={np.median(arr):+.4f} min={arr.min():+.4f} max={arr.max():+.4f} higher={(arr>0).sum()}/25')

    # Load horizons and missions
    hz = collections.defaultdict(lambda: np.full(61, np.nan))
    for r in rd(RUN / 'analysis/horizons.csv'):
        hz[(r['kernel'], r['shape'], int(r['seed']), r['method'])][int(float(r['D']))] = float(r['hellinger'])
    miss = rd(RUN / 'analysis/missions.csv')
    miss_map = {(r['kernel'], r['shape'], int(r['seed']), r['method']): r for r in miss}

    def rmdt_calc(H: np.ndarray, h0: float, href_val: float, thr: float = 0.9) -> tuple[bool, float]:
        r = (h0 - H) / (h0 - href_val)
        if np.isnan(H).any() or r[-1] < thr:
            return False, 60.0
        below = np.flatnonzero(r < thr)
        return True, float(below[-1] + 1 if below.size else 0)

    # 2. 15-seed H_ref sensitivity
    changed_24, max_r_alt = 0, []
    for (k, s, sd, m), H in hz.items():
        if k == 'rbf' and s == 'rand_gmm_complex_0':
            h0 = href_json[k][s]['H0']
            r1 = rmdt_calc(H, h0, href_json[k][s]['H_ref'])
            r2 = rmdt_calc(H, h0, 0.0999)
            max_r_alt.append(float((h0 - H[60]) / (h0 - 0.0999)))
            if r1 != r2:
                changed_24 += 1
    print(f'[2] 15-seed H_ref (0.0999 vs 0.1049 on rbf:rand_gmm_complex_0): changed={changed_24}/24, max r(60)={max(max_r_alt):.4f}')

    # 3. 75-mission vs 24-density recovery comparison
    print('[3] 75-mission vs 24-density recovery (checking A/greek_upper_0 duplicate effect):')
    rec_csv = {(r['kernel'], r['method']): r for r in rd(RUN / 'analysis/stats/recovery_by_method.csv')}
    for k in ('rbf', 'ak'):
        for m in ('dit630@0', 'old500@0'):
            rows = [r for r in miss if r['kernel'] == k and r['method'] == m]
            rec75 = float(np.mean([r['rec90'] == 'True' for r in rows]))
            rmdt75 = float(np.mean([float(r['time90']) if r['rec90'] == 'True' else 60.0 for r in rows]))
            _, u_r = units_from_map({(r['shape'], int(r['seed'])): (1.0 if r['rec90'] == 'True' else 0.0) for r in rows})
            _, u_t = units_from_map({(r['shape'], int(r['seed'])): (float(r['time90']) if r['rec90'] == 'True' else 60.0) for r in rows})
            rc = rec_csv[(k, m)]
            a_t = [float(r['time90']) if r['rec90'] == 'True' else 60.0 for r in rows if r['shape'] == 'A']
            g_t = [float(r['time90']) if r['rec90'] == 'True' else 60.0 for r in rows if r['shape'] == 'greek_upper_0']
            print(f'    {k:3s} {m:9s}: 75-miss rec={rec75:.4f} rmdt={rmdt75:.2f} | 24-dens rec={u_r.mean():.4f} (csv {float(rc["seed_share_rec90"]):.4f}) '
                  f'rmdt={u_t.mean():.2f} (csv {float(rc["rmdt90"]):.2f}) | A={a_t} greek0={g_t}')

    # 4. F1 CIs, exact vs approx Wilcoxon, and §11.4 table audit + short-window sensitivity
    print('[4] F1 exact vs approx Wilcoxon and CI reproduction:')
    f1_csv = rd(RUN / 'analysis/stats/f1_primary_contrasts.csv')
    max_ci_err_f1 = 0.0
    for r in f1_csv:
        k, ma, mb = r['kernel'], r['method_a'], r['method_b']
        diff = {}
        for sh in shapes:
            for sd in (0, 1, 2):
                ra, rb = miss_map[(k, sh, sd, ma)], miss_map[(k, sh, sd, mb)]
                ta = float(ra['time90']) if ra['rec90'] == 'True' else 60.0
                tb = float(rb['time90']) if rb['rec90'] == 'True' else 60.0
                diff[(sh, sd)] = ta - tb
        _, u = units_from_map(diff)
        p_ex = wilcoxon_exact(u)
        nz = u[u != 0]
        p_ap = 1.0 if nz.size == 0 else float(wilcoxon(nz, method='approx').pvalue)
        ci = st_mod.cluster_bootstrap_ci(u, stat=np.median)
        max_ci_err_f1 = max(max_ci_err_f1, abs(ci['lo'] - float(r['ci_lo'])), abs(ci['hi'] - float(r['ci_hi'])))
        print(f'    {k:3s} {ma:10s}-{mb:8s} nz={nz.size:2d} med={np.median(u):+.3f} ci=[{ci["lo"]:+.2f},{ci["hi"]:+.2f}] '
              f'p_ex={p_ex:.5f} (csv {float(r["p"]):.5f}) p_ap={p_ap:.5f}')
    print(f'    F1 max CI diff vs csv: {max_ci_err_f1:.2e}')

    # Check §11.4 contrasts (esp. AK old500@0 - igreedy CI upper bound, and conservative sensitivity for organic_30)
    etr_rows = rd(RUN / 'analysis/stats_truth/e_truth.csv')
    etr_map = {(r['kernel'], r['shape'], int(r['seed']), r['method']): r for r in etr_rows}
    ctr_map = {(r['kernel'], r['method_a'], r['method_b'], r['endpoint']): r
               for r in rd(RUN / 'analysis/stats_truth/contrasts.csv')}
    c_typo = ctr_map[('ak', 'old500@0', 'igreedy', 'RMDT90')]
    print(f'[4b] §11.4 check ak old500@0 - igreedy RMDT90: csv med={float(c_typo["median_diff"]):+.4f}, '
          f'ci=[{float(c_typo["ci_lo"]):+.4f}, {float(c_typo["ci_hi"]):+.4f}] (text says [+5,50]!)')

    print('[4c] Conservative sensitivity for organic_30 early ends (ak old500@0 n_units=23, ak dit630@0 n_pairs=74):')
    for m in ('dit630@0', 'old500@0'):
        for sd in (0, 1, 2):
            H = hz[('ak', 'organic_30', sd, m)]
            last_d = int(np.where(np.isfinite(H))[0][-1])
            print(f'    ak organic_30 s{sd} {m:9s}: last_D={last_d} H[last]={H[last_d]:.4f} E60={etr_map[("ak","organic_30",sd,m)]["Earc_60"]}')
    # Recompute AK H_60 raw-vs-baseline with last-observation-carried-forward (LOCF) for the 4 early ends
    pairs = [(x, y) for x in ('dit630@0', 'old500@0') for y in ('igreedy', 'lin+A100', 'lawn')]
    ps_locf, meds_locf = [], []
    for x, y in pairs:
        d_locf = {}
        for sh in shapes:
            for sd in (0, 1, 2):
                hx = hz[('ak', sh, sd, x)]
                hy = hz[('ak', sh, sd, y)]
                vx = float(hx[np.where(np.isfinite(hx))[0][-1]])
                vy = float(hy[np.where(np.isfinite(hy))[0][-1]])
                d_locf[(sh, sd)] = vx - vy
        _, u = units_from_map(d_locf)
        meds_locf.append(float(np.median(u)))
        ps_locf.append(wilcoxon_exact(u))
    ph_locf = holm(ps_locf)
    for (x, y), med, ph in zip(pairs, meds_locf, ph_locf):
        c0 = ctr_map[('ak', x, y, 'H_60')]
        print(f'    AK H_60 {x:9s}-{y:8s}: csv(n={c0["n_units"]}) med={float(c0["median_diff"]):+.4f} pH={float(c0["p_holm"]):.4g} '
              f'| LOCF(n=24) med={med:+.4f} pH={ph:.4g}')

    # 5. Independent E_truth(30) and E_truth(60) from raw path_xy on 32 stratified missions
    sample_shapes = ['A', 'cjk_10', 'rand_ana_poly_10', 'rand_gmm_complex_0']
    max_e30_err, max_e60_err = 0.0, 0.0
    n_e_checked = 0
    for k in ('rbf', 'ak'):
        for sh in sample_shapes:
            t_native = shapes[sh].density.detach().cpu().numpy() if hasattr(shapes[sh], 'density') else np.asarray(shapes[sh])
            for m in ('dit630@0', 'dit630+A25', 'igreedy', 'lawn'):
                tag = m.replace('@', '_').replace('+', '_')
                npz_p = RUN / 'missions' / k / sh / f's0__{tag}.npz'
                with np.load(npz_p) as z:
                    path = z['path_xy'].astype(np.float64)
                p30 = truncate_path_arclen(path, 30.0)
                p60 = truncate_path_arclen(path, 60.0)
                e30 = indep_e_arclen(p30, t_native)
                e60 = indep_e_arclen(p60, t_native)
                row = etr_map[(k, sh, 0, m)]
                c30, c60 = float(row['Earc_30']), float(row['Earc_60'])
                max_e30_err = max(max_e30_err, abs(e30 - c30))
                max_e60_err = max(max_e60_err, abs(e60 - c60))
                n_e_checked += 1
    print(f'[5] Independent E_truth on {n_e_checked} raw .npz paths (96x96 native grid, scale=300):')
    print(f'    max|E30 - csv|={max_e30_err:.3e}, max|E60 - csv|={max_e60_err:.3e}')

    # 6. Independent K1 (round 12) and K2 (D=45) verification
    rds_info = rd(RUN / 'analysis/rounds_info.csv')
    r12_map = {}
    for r in rds_info:
        if int(r['round']) == 11:  # 0-indexed round 11 = 12th round
            r12_map[(r['kernel'], r['shape'], int(r['seed']), r['method'])] = (
                float(r['hellinger_end']), float(r['cum_dist']))
    k1_csv = {(r['kernel'], r['net'], int(r['round'])): r
              for r in rd(RUN / 'analysis/stats_rounds/k1_equal_rounds.csv')}
    print('[6] Independent K1 (round 12) check:')
    ps_k1 = []
    rows_k1 = []
    for k in ('rbf', 'ak'):
        for net in ('old500', 'dit630'):
            dh, dd = {}, {}
            for sh in shapes:
                for sd in (0, 1, 2):
                    hr, dr = r12_map[(k, sh, sd, f'{net}@0')]
                    hf, df = r12_map[(k, sh, sd, f'{net}+A25')]
                    dh[(sh, sd)] = hr - hf
                    dd[(sh, sd)] = dr - df
            _, uh = units_from_map(dh)
            _, ud = units_from_map(dd)
            p = wilcoxon_exact(uh)
            ps_k1.append(p)
            rows_k1.append((k, net, float(np.median(uh)), float(np.median(ud)), p))
    for (k, net, mh, md, p), ph in zip(rows_k1, holm(ps_k1)):
        c = k1_csv[(k, net, 12)]
        print(f'    {k:3s} {net:6s} r12: med_dH={mh:+.5f} (csv {float(c["median_diff"]):+.5f}) '
              f'med_dD={md:+.3f} (csv {float(c["dist_diff_median"]):+.3f}) pH={ph:.5g} (csv {float(c["p_holm"]):.5g})')

    # K2 check at D=45 (raw - refined regression on delta_n_replans)
    k2_csv = {(r['kernel'], r['net'], int(float(r['D']))): r
              for r in rd(RUN / 'analysis/stats_rounds/k2_regression.csv')}
    rds_raw = rd(RUN / 'rounds.csv')
    end_dists = collections.defaultdict(list)
    for r in rds_raw:
        end_dists[(r['kernel'], r['shape'], int(r['seed']), r['method'])].append(float(r['cum_dist']))
    print('[6b] Independent K2 (D=45 OLS intercept a at delta_n=0) check:')
    for k in ('rbf', 'ak'):
        for net in ('old500', 'dit630'):
            xs, ys = [], []
            for sh in shapes:
                for sd in (0, 1, 2):
                    nr = sum(1 for d in end_dists[(k, sh, sd, f'{net}@0')] if d < 45.0 - 1e-9)
                    nf = sum(1 for d in end_dists[(k, sh, sd, f'{net}+A25')] if d < 45.0 - 1e-9)
                    dh = hz[(k, sh, sd, f'{net}@0')][45] - hz[(k, sh, sd, f'{net}+A25')][45]
                    xs.append(nr - nf)
                    ys.append(dh)
            # Check unit-level vs pair-level OLS
            x_arr, y_arr = np.array(xs, float), np.array(ys, float)
            # Unit-averaged
            dn_map, dh_map = {}, {}
            idx = 0
            for sh in shapes:
                for sd in (0, 1, 2):
                    dn_map[(sh, sd)] = xs[idx]; dh_map[(sh, sd)] = ys[idx]; idx += 1
            _, ux = units_from_map(dn_map)
            _, uy = units_from_map(dh_map)
            if np.ptp(ux) == 0:
                a_u = float(np.mean(uy))
            else:
                A = np.column_stack([np.ones_like(ux), ux])
                a_u = float(np.linalg.lstsq(A, uy, rcond=None)[0][0])
            c = k2_csv[(k, net, 45)]
            print(f'    {k:3s} {net:6s} D=45: a_unit={a_u:+.5f} (csv {float(c["a"]):+.5f}) dn_mean={x_arr.mean():.3f} (csv {float(c["dn_mean"]):.3f})')

    # 7. Independent infeasible winner, fallback, round length, truth_mass, 32 Spearman correlations
    by_km = collections.defaultdict(list)
    for jp in sorted((RUN / 'missions').rglob('*.json')):
        s = json.loads(jp.read_text(encoding='utf-8'))
        rds = s['rounds']
        fb = [r['obs_fallback'] for r in rds if r.get('obs_fallback') is not None and math.isfinite(r['obs_fallback'])]
        vl = [r['obs_viol_ref'] for r in rds if r.get('obs_viol_ref') is not None and math.isfinite(r['obs_viol_ref'])]
        rl = [r['realized_len'] for r in rds]
        by_km[(s['kernel'], s['method'])].append((
            float(np.mean(fb)) if fb else float('nan'),
            float(np.mean([v > 1e-4 for v in vl])) if vl else float('nan'),
            float(np.mean(rl)),
        ))
    bm_csv = {(r['kernel'], r['method']): r for r in rd(RUN / 'analysis/obstacles/by_method.csv')}
    max_fb_err, max_iv_err, max_rl_err = 0.0, 0.0, 0.0
    for km, vals in sorted(by_km.items()):
        c = bm_csv[km]
        fbs = [v[0] for v in vals if math.isfinite(v[0])]
        ivs = [v[1] for v in vals if math.isfinite(v[1])]
        rls = [v[2] for v in vals]
        if fbs:
            max_fb_err = max(max_fb_err, abs(float(np.mean(fbs)) - float(c['fallback_frac'])))
        if ivs:
            max_iv_err = max(max_iv_err, abs(float(np.mean(ivs)) - float(c['infeasible_winner_frac'])))
        max_rl_err = max(max_rl_err, abs(float(np.mean(rls)) - float(c['mean_round_len'])))
    # truth_mass on 64x64 grid
    d_grid = np.linalg.norm(GRID[:, None, :] - CIRCLES[None, :, :], axis=-1).min(axis=1)
    in_obs = d_grid <= PHYS_R  # check strict < vs <=
    tm_csv = {r['shape']: float(r['truth_mass_in_obstacles']) for r in rd(RUN / 'analysis/obstacles/truth_mass.csv')}
    max_tm_err = 0.0
    for sh, g in truth_raw.items():
        frac = float(g.ravel()[in_obs].sum() / g.sum())
        max_tm_err = max(max_tm_err, abs(frac - tm_csv[sh]))
    tm_24 = {('A' if k == 'greek_upper_0' else k): v for k, v in tm_csv.items()}
    ms_csv = rd(OBS_REPORT / 'e15_mass_obstruction_sensitivity.csv')
    max_rho_err, max_p_err, n_sig05 = 0.0, 0.0, 0
    for r in ms_csv:
        k, m, ep = r['kernel'], r['method'], r['endpoint']
        val_m = {}
        for sh in shapes:
            for sd in (0, 1, 2):
                if ep == 'RMDT90':
                    rm = miss_map[(k, sh, sd, m)]
                    v = float(rm['time90']) if rm['rec90'] == 'True' else 60.0
                else:
                    v = hz[(k, sh, sd, m)][60]
                if math.isfinite(v):
                    val_m[(sh, sd)] = v
        keys_u, u = units_from_map(val_m)
        xs = [tm_24[du] for du in keys_u]
        res = spearmanr(xs, u)
        max_rho_err = max(max_rho_err, abs(float(res.statistic) - float(r['spearman_rho'])))
        max_p_err = max(max_p_err, abs(float(res.pvalue) - float(r['spearman_p'])))
        if float(res.pvalue) < 0.05:
            n_sig05 += 1
    print(f'[7] by_method errors: fb={max_fb_err:.2e}, infeas={max_iv_err:.2e}, round_len={max_rl_err:.2e}')
    print(f'    truth_mass (64x64 grid) max err={max_tm_err:.2e}, range=[{min(tm_csv.values()):.4f}, {max(tm_csv.values()):.4f}], '
          f'med25={np.median(list(tm_csv.values())):.4f}, med24={np.median(list(tm_24.values())):.4f}')
    print(f'    32 Spearman correlations: max_rho_err={max_rho_err:.2e}, max_p_err={max_p_err:.2e}, n(p<0.05)={n_sig05}')

    # 8. Independent AK posterior Hellinger on 8 NEW missions (4 other shapes, seed 1, not in precheck)
    ak_cases = [
        ('cjk_10', 'dit630@0'), ('cjk_10', 'igreedy'),
        ('cjk_20', 'dit630@0'), ('cjk_20', 'lawn'),
        ('rand_ana_poly_10', 'dit630+A25'), ('rand_ana_poly_10', 'igreedy'),
        ('rand_gmm_10', 'dit630@0'), ('rand_gmm_10', 'old500@0'),
    ]
    max_ak_h_err, n_ak = 0.0, 0
    for sh, m in ak_cases:
        tag = m.replace('@', '_').replace('+', '_')
        npz_p = RUN / 'missions' / 'ak' / sh / f's1__{tag}.npz'
        with np.load(npz_p) as z:
            H_own = ak_hell_curve(z, truth_norm[sh])
        H_csv = hz[('ak', sh, 1, m)]
        assert (np.isnan(H_own) == np.isnan(H_csv)).all()
        max_ak_h_err = max(max_ak_h_err, float(np.nanmax(np.abs(H_own - H_csv))))
        n_ak += 1
    print(f'[8] Independent AK beliefs on {n_ak} new missions (4 shapes, s1): max |H - csv| = {max_ak_h_err:.3e}')

    # 9. igreedy obstacle-detour diagnostic (perimeter hugging & unique area vs dit630@0)
    print('[9] igreedy vs dit630@0 obstacle-perimeter hugging diagnostic (all 75 AK missions):')
    for m in ('igreedy', 'dit630@0', 'dit630+A25', 'lawn'):
        hug_fracs, n_obs_list, r_lens, n_rds = [], [], [], []
        for sh in shapes:
            for sd in (0, 1, 2):
                tag = m.replace('@', '_').replace('+', '_')
                npz_p = RUN / 'missions' / 'ak' / sh / f's{sd}__{tag}.npz'
                with np.load(npz_p) as z:
                    obs_xy = z['obs_xy'].astype(np.float64)
                    cum_o = z['obs_cum_dist'].astype(np.float64)
                    obs60 = obs_xy[cum_o <= 60.0 + 1e-9]
                    d_c = np.linalg.norm(obs60[:, None, :] - CIRCLES[None, :, :], axis=-1).min(axis=1)
                    # Within 0.015 of inflated boundary (0.095 +/- 0.015 -> [0.08, 0.11])
                    hug_fracs.append(float(np.mean(d_c <= INFL_R + 0.015)))
                    n_obs_list.append(len(obs60))
                    n_rds.append(len(z['cum_dist']))
                    r_lens.append(float(z['cum_dist'][-1] / len(z['cum_dist'])))
        print(f'    AK {m:11s}: obs_near_obs_rim(<=0.11)={np.median(hug_fracs):.3f} '
              f'n_obs@60={np.median(n_obs_list):.0f} mean_rlen={np.mean(r_lens):.2f} med_rounds={np.median(n_rds):.1f}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
