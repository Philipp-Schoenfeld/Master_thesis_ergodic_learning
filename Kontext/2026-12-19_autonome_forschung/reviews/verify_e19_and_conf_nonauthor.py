"""Independent non-author verification for E1.9 (commit e52b6c8a6) and E1.9-CONF (commit ad5d824b9).

Reads raw run outputs and committed CSVs strictly read-only on CPU (single thread) without importing
Claude Code's analysis modules (`e19_supplement`, `analyze_e1_smc_tsp`, `analyze_rq1_combined`,
`analyze_e1_smc_tsp_conf`) for the numerical recomputations.
"""
from __future__ import annotations

import collections
import csv
import json
import math
import pathlib
import re
import sys

import numpy as np
from scipy.stats import wilcoxon

REPO = pathlib.Path(__file__).resolve().parents[3]
KDIR = REPO / 'Kontext' / '2026-12-19_autonome_forschung'
RUNS = KDIR / 'runs'
ARCH = REPO / 'thesis_architecture'
if str(ARCH) not in sys.path:
    sys.path.insert(0, str(ARCH))


def read_csv(path: pathlib.Path) -> list[dict]:
    with path.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def family_of(shape: str) -> str:
    s = re.sub(r'^rand_|(_complex)?_\d+$', '', shape)
    return {'gmm': 'gmm', 'ana_poly': 'analytic', 'organic': 'organic'}.get(s, 'glyph')


def unit_means_val(pair_dict: dict[tuple[str, int], float]) -> tuple[list[str], np.ndarray]:
    """Per-shape seed mean, then merge A and greek_upper_0 into one density unit (24 units)."""
    by_shape: dict[str, list[float]] = collections.defaultdict(list)
    for (s, _seed), v in pair_dict.items():
        if math.isfinite(v):
            by_shape[s].append(float(v))
    means = {s: float(np.mean(vs)) for s, vs in by_shape.items()}
    if 'A' in means and 'greek_upper_0' in means:
        means['A'] = 0.5 * (means['A'] + means.pop('greek_upper_0'))
    units = sorted(means)
    return units, np.array([means[u] for u in units], dtype=float)


def wilcoxon_two(u: np.ndarray) -> float:
    x = np.round(np.asarray(u, dtype=float), 12)
    nz = x[x != 0.0]
    if nz.size == 0:
        return 1.0
    return float(wilcoxon(nz, alternative='two-sided', zero_method='wilcox', method='auto').pvalue)


def holm_adj(ps: list[float]) -> list[float]:
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    out = [0.0] * m
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, min(1.0, ps[idx] * (m - rank)))
        out[idx] = run
    return out


def check_protocol_and_overlap() -> dict:
    m1 = json.loads((RUNS / 'e1_1_main_val' / 'manifest.json').read_text(encoding='utf-8'))
    m9 = json.loads((RUNS / 'e1_9_smc_tsp_val' / 'manifest.json').read_text(encoding='utf-8'))
    c1 = json.loads((RUNS / 'e1_1_main_val' / 'analysis' / 'analysis_config.json').read_text(encoding='utf-8'))
    c9 = json.loads((RUNS / 'e1_9_smc_tsp_val' / 'analysis' / 'analysis_config.json').read_text(encoding='utf-8'))
    st = json.loads((RUNS / 'e1_9_smc_tsp_val' / 'status.json').read_text(encoding='utf-8'))

    cfg9_no_ext = {k: v for k, v in m9['identity']['config'].items() if k != 'extension'}
    cfg_match = (m1['identity']['config'] == cfg9_no_ext)
    ckpt_match = (m1['identity']['checkpoints'] == m9['identity']['checkpoints'])
    code_diff = [k for k, v in m1['identity']['code'].items() if m9['identity']['code'].get(k) != v]
    an_diff = [k for k in ('version', 'd_max', 'step', 'ak_rule', 'gp_noise', 'lengthscale', 'href_sha')
               if c1[k] != c9[k]]
    fp_ok = (c9['fingerprint'] == m9['fingerprint'])
    return dict(
        cfg_match=cfg_match, ckpt_match=ckpt_match, code_diff=code_diff,
        an_diff=an_diff, fp_ok=fp_ok, status=st,
        extension=m9['identity']['config'].get('extension'),
    )


def main() -> int:
    print('=== 1. Protocol & Completeness ===')
    proto = check_protocol_and_overlap()
    print(json.dumps(proto, indent=2))
    assert proto['cfg_match'] and proto['ckpt_match'] and not proto['code_diff']
    assert not proto['an_diff'] and proto['fp_ok']
    assert proto['status']['total'] == 300 and proto['status']['complete'] is True

    # Load raw analyzed CSVs
    m1 = read_csv(RUNS / 'e1_1_main_val' / 'analysis' / 'missions.csv')
    h1 = read_csv(RUNS / 'e1_1_main_val' / 'analysis' / 'horizons.csv')
    i1 = read_csv(RUNS / 'e1_1_main_val' / 'analysis' / 'rounds_info.csv')
    m9 = read_csv(RUNS / 'e1_9_smc_tsp_val' / 'analysis' / 'missions.csv')
    h9 = read_csv(RUNS / 'e1_9_smc_tsp_val' / 'analysis' / 'horizons.csv')
    i9 = read_csv(RUNS / 'e1_9_smc_tsp_val' / 'analysis' / 'rounds_info.csv')
    m4 = read_csv(RUNS / 'e1_4_factorial_val' / 'analysis' / 'missions.csv')
    h4 = read_csv(RUNS / 'e1_4_factorial_val' / 'analysis' / 'horizons.csv')
    m8 = read_csv(RUNS / 'e1_8_gpmi_val' / 'analysis' / 'missions.csv')
    h8 = read_csv(RUNS / 'e1_8_gpmi_val' / 'analysis' / 'horizons.csv')

    assert len(m9) == 300
    n_short_9 = sum(float(r['last_observed']) < 60.0 for r in m9)
    n_cont_9 = sum(r['contended'] == 'True' for r in m9)
    print(f'E1.9 missions: n={len(m9)}, short(<60)={n_short_9}, contended={n_cont_9}')
    assert n_short_9 == 0 and n_cont_9 == 0

    # Check AK tsp_ucb non-recovered runs
    ak_tsp_unrec = [r for r in m9 if r['kernel'] == 'ak' and r['method'] == 'tsp_ucb' and r['rec90'] != 'True']
    ak_tsp_unrec_fams = collections.Counter(family_of(r['shape']) for r in ak_tsp_unrec)
    print(f'AK tsp_ucb unrecovered runs: {len(ak_tsp_unrec)}, families={dict(ak_tsp_unrec_fams)}')
    print('  shapes/seeds:', [(r['shape'], int(r['seed'])) for r in ak_tsp_unrec])

    # Build lookup tables from raw CSVs
    all_m = m1 + m9 + m4 + m8
    all_h = h1 + h9 + h4 + h8

    rmdt90 = {}
    last_obs = {}
    rec90_map = {}
    for r in all_m:
        k, m, s, sd = r['kernel'], r['method'], r['shape'], int(r['seed'])
        rec = (r['rec90'] == 'True')
        val = min(float(r['time90']), 60.0) if rec else 60.0
        rmdt90[(k, m, s, sd)] = val
        last_obs[(k, m, s, sd)] = float(r['last_observed'])
        rec90_map[(k, m, s, sd)] = 1.0 if rec else 0.0

    h_by_d = {}
    h_mean_acc = collections.defaultdict(list)
    for r in all_h:
        k, m, s, sd = r['kernel'], r['method'], r['shape'], int(r['seed'])
        d = int(float(r['D']))
        hv = float(r['hellinger'])
        if math.isfinite(hv):
            h_by_d[(k, m, d, s, sd)] = hv
            if 1 <= d <= 60:
                h_mean_acc[(k, m, s, sd)].append(hv)
    h_mean = {key: float(np.mean(vs)) for key, vs in h_mean_acc.items()}

    # 2. Verify all 12 registered E1.9 smc contrasts vs e19_primary.csv & recheck.csv
    print('\n=== 2. Registered E1.9 smc contrasts (12 tests) ===')
    e19_prim = {(r['endpoint'], r['kernel'], r['effect']): r
                for r in read_csv(RUNS / 'e1_9_smc_tsp_val' / 'analysis' / 'smc_tsp' / 'e19_primary.csv')}
    recheck_csv = {(r['endpoint'], r['kernel'], r['reference']): r
                   for r in read_csv(KDIR / 'e1_9_smc_tsp' / 'supplement' / 'recheck.csv')}
    max_err_prim = 0.0
    for ep_name, src, rc_name in (('RMDT90', rmdt90, 'RMDT90'), ('H_mean', h_mean, 'mean_H')):
        ps = []
        rows_tmp = []
        for k in ('rbf', 'ak'):
            for ref in ('dit630@0', 'lin+A100', 'igreedy'):
                diffs = {(s, sd): src[(k, 'smc', s, sd)] - src[(k, ref, s, sd)]
                         for (_k, _m, s, sd) in src if (_k, _m) == (k, 'smc')}
                _, u = unit_means_val(diffs)
                p = wilcoxon_two(u)
                med = float(np.median(np.round(u, 12)))
                n_bet = int(np.sum(np.round(u, 12) < 0))
                ps.append(p)
                rows_tmp.append((k, ref, med, n_bet, p))
        ph = holm_adj(ps)
        for (k, ref, med, n_bet, p), p_h in zip(rows_tmp, ph):
            pr = e19_prim[(ep_name, k, f'smc_vs_{ref}')]
            rc = recheck_csv[(rc_name, k, ref)]
            for got, want in (
                (med, float(pr['median_diff'])),
                (p, float(pr['p'])),
                (p_h, float(pr['p_holm'])),
                (med, float(rc['median_diff'])),
                (p, float(rc['p'])),
                (p_h, float(rc['p_holm'])),
            ):
                max_err_prim = max(max_err_prim, abs(got - want))
            assert n_bet == int(rc['n_smc_better'])
    print(f'max |own - e19_primary/recheck| = {max_err_prim:.3e}')
    assert max_err_prim < 1e-11

    # 3. Verify ALL 28 rows of e1_9_conf/val_directions.csv
    print('\n=== 3. E1.9-CONF val_directions.csv (28 rows) ===')
    val_dirs = read_csv(KDIR / 'e1_9_conf' / 'val_directions.csv')
    assert len(val_dirs) == 28
    fams = {
        'tsp': ('tsp_ucb', ('dit630@0', 'igreedy', 'gpmi1')),
        'smc': ('smc', ('dit630@0', 'igreedy', 'lin+A100')),
        'sun': ('tsp_ucb', ('dit630+S60',)),
    }
    vd_map = {(r['family'], r['kernel'], r['reference'], r['endpoint']): r for r in val_dirs}
    max_err_vd = 0.0
    for fname, (a, refs) in fams.items():
        for ep_name, src in (('RMDT90', rmdt90), ('H_mean', h_mean)):
            ps = []
            tmp = []
            for k in ('rbf', 'ak'):
                for b in refs:
                    keys = [(s, sd) for (_k, _m, s, sd) in last_obs if (_k, _m) == (k, a)]
                    diffs = {key: src[(k, a, *key)] - src[(k, b, *key)] for key in keys}
                    _, u = unit_means_val(diffs)
                    u_r = np.round(u, 12)
                    p_obs = wilcoxon_two(u_r)
                    short = sum(min(last_obs[(k, a, *key)], last_obs[(k, b, *key)]) < 60.0 for key in keys) if ep_name == 'H_mean' else 0
                    p_use = 1.0 if short > 0 else p_obs
                    med = float(np.median(u_r))
                    mean = float(np.mean(u_r))
                    n_bet = int(np.sum(u_r < 0))
                    n_nz = int(np.count_nonzero(u_r))
                    ps.append(p_use)
                    tmp.append((k, b, med, mean, n_bet, n_nz, short, p_obs, p_use))
            ph = holm_adj(ps)
            for (k, b, med, mean, n_bet, n_nz, short, p_obs, p_use), p_h in zip(tmp, ph):
                row = vd_map[(fname, k, b, ep_name)]
                assert int(row['n_better']) == n_bet
                assert int(row['n_nonzero']) == n_nz
                assert int(row['short_window_missions']) == short
                assert (row['reject_holm'] == 'True') == (p_h < 0.05)
                for got, want in (
                    (med, float(row['median_diff'])),
                    (mean, float(row['mean_diff'])),
                    (p_obs, float(row['p_observed'])),
                    (p_use, float(row['p'])),
                    (p_h, float(row['p_holm'])),
                ):
                    max_err_vd = max(max_err_vd, abs(got - want))
    print(f'max |own - val_directions.csv| = {max_err_vd:.3e}')
    assert max_err_vd < 1e-11

    # 4. Verify vs_best.csv (120 rows)
    print('\n=== 4. supplement/vs_best.csv (120 rows) ===')
    vb_rows = read_csv(KDIR / 'e1_9_smc_tsp' / 'supplement' / 'vs_best.csv')
    assert len(vb_rows) == 120
    max_err_vb = 0.0
    for r in vb_rows:
        k, a, b, ep = r['kernel'], r['method'], r['reference'], r['endpoint']
        if ep == 'RMDT90':
            diffs = {(s, sd): rmdt90[(k, a, s, sd)] - rmdt90[(k, b, s, sd)]
                     for (_k, _m, s, sd) in rmdt90 if (_k, _m) == (k, a)}
        else:
            d_val = int(ep.split('_')[1])
            diffs = {(s, sd): h_by_d[(k, a, d_val, s, sd)] - h_by_d[(k, b, d_val, s, sd)]
                     for (_k, _m, s, sd) in last_obs
                     if (_k, _m) == (k, a) and (k, a, d_val, s, sd) in h_by_d and (k, b, d_val, s, sd) in h_by_d}
        _, u = unit_means_val(diffs)
        med = float(np.median(u))
        p = wilcoxon_two(u)
        max_err_vb = max(max_err_vb, abs(med - float(r['median'])), abs(p - float(r['p_uncorrected'])))
        assert int(r['n_pairs']) == len(diffs) and int(r['n_negative']) == int(np.sum(u < 0))
    print(f'max |own - vs_best.csv| = {max_err_vb:.3e}')
    assert max_err_vb < 1e-11

    # 5. Verify families.csv (48 rows)
    print('\n=== 5. supplement/families.csv (48 rows) ===')
    fam_rows = read_csv(KDIR / 'e1_9_smc_tsp' / 'supplement' / 'families.csv')
    assert len(fam_rows) == 48
    max_err_fam = 0.0
    for r in fam_rows:
        k, a, b, fam = r['kernel'], r['method'], r['reference'], r['family']
        diffs = {(s, sd): rmdt90[(k, a, s, sd)] - rmdt90[(k, b, s, sd)]
                 for (_k, _m, s, sd) in rmdt90 if (_k, _m) == (k, a) and family_of(s) == fam}
        units, u = unit_means_val(diffs)
        max_err_fam = max(max_err_fam, abs(float(np.median(u)) - float(r['median'])))
        assert len(units) == int(r['n_units']) and len(diffs) == int(r['n_pairs'])
        assert int(np.sum(u < 0)) == int(r['n_negative'])
    print(f'max |own - families.csv| = {max_err_fam:.3e}')
    assert max_err_fam < 1e-12

    # 6. Verify rates.csv (14 rows)
    print('\n=== 6. supplement/rates.csv (14 rows) ===')
    all_info = i1 + i9
    contended_set = {(r['kernel'], r['shape'], int(r['seed']), r['method']) for r in m1 + m9 if r['contended'] == 'True'}
    rates_rows = read_csv(KDIR / 'e1_9_smc_tsp' / 'supplement' / 'rates.csv')
    assert len(rates_rows) == 14
    max_err_rates = 0.0
    for r in rates_rows:
        k, meth = r['kernel'], r['method']
        rs = [x for x in all_info if x['kernel'] == k and x['method'] == meth]
        clean = [x for x in rs if (k, x['shape'], int(x['seed']), meth) not in contended_set]
        gain = collections.defaultdict(float)
        dist = collections.defaultdict(float)
        for x in rs:
            gain[(x['shape'], int(x['seed']))] += float(x['info_gain'])
            dist[(x['shape'], int(x['seed']))] += float(x['realized_len'])
        _, u = unit_means_val({key: gain[key] / dist[key] for key in gain})
        assert len({(x['shape'], int(x['seed'])) for x in clean}) == int(r['n_clean'])
        for got, want in (
            (float(np.median([float(x['t_plan']) for x in clean])), float(r['t_plan_median'])),
            (float(np.median([float(x['realized_len']) for x in rs])), float(r['round_len_median'])),
            (float(np.median([float(x['info_gain_per_m']) for x in rs])), float(r['gain_per_m_rounds'])),
            (float(np.median(u)), float(r['gain_per_m_mission'])),
        ):
            max_err_rates = max(max_err_rates, abs(got - want))
    print(f'max |own - rates.csv| = {max_err_rates:.3e}')
    assert max_err_rates < 1e-12

    # 7. Independent E_truth(60) recomputation directly from raw .npz path_xy (all 300 E1.9 missions)
    print('\n=== 7. E_truth(60) directly from raw .npz (all 300 E1.9 missions) ===')
    from research_2026_12 import run_blind_missions as rbm
    import solver_adapters as sa
    cfg9 = json.loads((RUNS / 'e1_9_smc_tsp_val' / 'manifest.json').read_text(encoding='utf-8'))['identity']['config']
    coeffs = {name: sa.compute_phi_k(phi) for name, phi in
              rbm.load_shape_set('VAL', None, cfg9['sensor']['truth_res'])}

    def prefix_xy(pts: np.ndarray, horizon: float) -> np.ndarray | None:
        pts = np.asarray(pts, dtype=np.float64)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        if cum[-1] < horizon - 1e-9:
            return None
        idx = int(np.searchsorted(cum, horizon, side='left'))
        if idx == 0:
            return pts[:1]
        if idx >= len(pts):
            return pts
        if abs(cum[idx] - horizon) < 1e-12:
            return pts[:idx + 1]
        t = (horizon - cum[idx - 1]) / max(cum[idx] - cum[idx - 1], 1e-15)
        p_end = pts[idx - 1] + t * (pts[idx] - pts[idx - 1])
        return np.vstack([pts[:idx], p_end[None, :]])

    et_csv = read_csv(KDIR / 'e1_9_smc_tsp' / 'supplement' / 'e_truth.csv')
    assert len(et_csv) == 300
    max_err_et = 0.0
    et_new = {}
    for row in et_csv:
        k, s, sd, m = row['kernel'], row['shape'], int(row['seed']), row['method']
        npz, _ = rbm.mission_paths(RUNS / 'e1_9_smc_tsp_val', k, s, sd, m)
        with np.load(npz) as rec:
            px = prefix_xy(rec['path_xy'], 60.0)
        assert px is not None
        val = float(sa.ergodic_arclen_batch(px[None], *coeffs[s])[0])
        et_new[(k, m, s, sd)] = val
        max_err_et = max(max_err_et, abs(val - float(row['Earc_60'])))
    print(f'max |own_Earc_60 - e_truth.csv| over 300 raw .npz = {max_err_et:.3e}')
    assert max_err_et < 1e-10

    # Verify e_truth_contrasts.csv (28 rows)
    et_base = read_csv(RUNS / 'e1_1_main_val' / 'analysis' / 'stats_truth' / 'e_truth.csv')
    et_all = dict(et_new)
    for row in et_base:
        v = float(row['Earc_60'])
        if math.isfinite(v):
            et_all[(row['kernel'], row['method'], row['shape'], int(row['seed']))] = v
    etc_rows = read_csv(KDIR / 'e1_9_smc_tsp' / 'supplement' / 'e_truth_contrasts.csv')
    assert len(etc_rows) == 28
    max_err_etc = 0.0
    for r in etc_rows:
        k, a, b, scale = r['kernel'], r['method'], r['reference'], r['scale']
        if scale == 'value':
            vals = {(s, sd): v for (_k, _m, s, sd), v in et_all.items() if (_k, _m) == (k, a)}
            _, u = unit_means_val(vals)
            med = float(np.median(u))
        else:
            diffs = {(s, sd): math.log(et_all[(k, a, s, sd)]) - math.log(et_all[(k, b, s, sd)])
                     for (_k, _m, s, sd) in et_all
                     if (_k, _m) == (k, a) and (k, b, s, sd) in et_all}
            _, u = unit_means_val(diffs)
            med = math.exp(float(np.median(u)))
            assert int(r['n_negative']) == int(np.sum(u < 0))
        max_err_etc = max(max_err_etc, abs(med - float(r['median'])))
    print(f'max |own - e_truth_contrasts.csv| = {max_err_etc:.3e}')
    assert max_err_etc < 1e-11

    # 8. Verify rq1_combined_e19 key tables (28 methods, best_per_horizon at D=5,10,15,20,30,45,60, recovery_distance)
    print('\n=== 8. rq1_combined_e19 spot & full checks ===')
    rec_dist = read_csv(KDIR / 'rq1_combined_e19' / 'recovery_distance.csv')
    assert len(rec_dist) == 56  # 28 methods x 2 kernels
    max_err_rd = 0.0
    for r in rec_dist:
        k, m = r['kernel'], r['method']
        if m in ('smc', 'tsp_ucb', 'dit630@0', 'dit630+S60', 'gpmi1', 'igreedy'):
            _, u_rec = unit_means_val({(s, sd): rec90_map[(k, m, s, sd)] for (_k, _m, s, sd) in rec90_map if (_k, _m) == (k, m)})
            _, u_rmdt = unit_means_val({(s, sd): rmdt90[(k, m, s, sd)] for (_k, _m, s, sd) in rmdt90 if (_k, _m) == (k, m)})
            max_err_rd = max(max_err_rd, abs(float(np.mean(u_rec)) - float(r['seed_share_rec90'])),
                             abs(float(np.mean(u_rmdt)) - float(r['rmdt90'])))
    print(f'max |own - rq1_combined_e19/recovery_distance.csv| = {max_err_rd:.3e}')
    assert max_err_rd < 1e-12

    # Check top-2 at each table horizon in best_per_horizon.csv
    bph = read_csv(KDIR / 'rq1_combined_e19' / 'best_per_horizon.csv')
    for k in ('rbf', 'ak'):
        print(f'  best_per_horizon ({k}):')
        for D in (5, 10, 15, 20, 30, 45, 60):
            top = [r for r in bph if r['kernel'] == k and r['cell'] == f'D={D}' and int(r['rank']) in (1, 2)]
            top.sort(key=lambda r: int(r['rank']))
            r1, r2 = top[0], top[1]
            # Independently verify r1 median H(D) and paired gap r1 - r2
            _, u1 = unit_means_val({(s, sd): h_by_d[(k, r1['method'], D, s, sd)]
                                    for (_k, _m, s, sd) in last_obs if (_k, _m) == (k, r1['method']) and (k, r1['method'], D, s, sd) in h_by_d})
            assert abs(float(np.median(u1)) - float(r1['median_H'])) < 1e-12
            diffs12 = {(s, sd): h_by_d[(k, r1['method'], D, s, sd)] - h_by_d[(k, r2['method'], D, s, sd)]
                       for (_k, _m, s, sd) in last_obs
                       if (_k, _m) == (k, r1['method']) and (k, r1['method'], D, s, sd) in h_by_d and (k, r2['method'], D, s, sd) in h_by_d}
            _, u12 = unit_means_val(diffs12)
            assert abs(float(np.median(u12)) - float(r1['gap_to_runner_up'])) < 1e-12
            print(f"    D={D:2d}: #1={r1['method']:10s} ({float(r1['median_H']):.4f}) "
                  f"#2={r2['method']:10s} ({float(r2['median_H']):.4f}) "
                  f"gap={float(r1['gap_to_runner_up']):+.4f} [{float(r1['gap_lo']):+.4f}, {float(r1['gap_hi']):+.4f}]")

    # 9. Verify recovery_rounds.csv for smc and tsp_ucb directly from rounds_info.csv + h_ref.json
    print('\n=== 9. Recovery in rounds (K=12) for smc & tsp_ucb ===')
    href = json.loads((RUNS / 'e1_0_href_val' / 'h_ref.json').read_text(encoding='utf-8'))
    rr_rows = {(r['kernel'], r['method'], float(r['threshold'])): r
               for r in read_csv(KDIR / 'rq1_combined_e19' / 'recovery_rounds.csv')}
    for k in ('rbf', 'ak'):
        for meth in ('smc', 'tsp_ucb'):
            rmrt_vals = {}
            rec_vals = {}
            for s in sorted({r['shape'] for r in m9}):
                for sd in (0, 1, 2):
                    h0 = h_by_d[(k, meth, 0, s, sd)]
                    hr = float(href[k][s]['H_ref'])
                    rs_m = sorted([x for x in i9 if x['kernel'] == k and x['method'] == meth and x['shape'] == s and int(x['seed']) == sd],
                                  key=lambda x: int(x['round']))
                    assert len(rs_m) >= 12
                    rs_k12 = [(h0 - float(x['hellinger_end'])) / (h0 - hr) for x in rs_m[:12]]
                    # sustained recovery at threshold 0.90: smallest r in 1..12 such that all j>=r have rs>=0.90
                    hit = None
                    for idx in range(12):
                        if all(v >= 0.90 for v in rs_k12[idx:]):
                            hit = idx + 1
                            break
                    rmrt_vals[(s, sd)] = float(hit) if hit is not None else 12.0
                    rec_vals[(s, sd)] = 1.0 if hit is not None else 0.0
            _, u_rmrt = unit_means_val(rmrt_vals)
            _, u_rec = unit_means_val(rec_vals)
            row = rr_rows[(k, meth, 0.9)]
            err_rmrt = abs(float(np.mean(u_rmrt)) - float(row['rmrt']))
            err_rec = abs(float(np.mean(u_rec)) - float(row['p_recovered']))
            print(f'  {k} {meth:8s}: RMRT90={np.mean(u_rmrt):.4f} (csv={float(row["rmrt"]):.4f}, err={err_rmrt:.2e}) '
                  f'p_rec={np.mean(u_rec):.4f} (csv={float(row["p_recovered"]):.4f}, err={err_rec:.2e})')
            assert err_rmrt < 1e-12 and err_rec < 1e-12

    print('\nALL INDEPENDENT VERIFICATION CHECKS PASSED.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
