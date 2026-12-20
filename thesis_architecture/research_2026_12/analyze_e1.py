"""E1 horizon analysis (plan 02 P6/P7, RQ1 primary and secondary endpoints, E1.1-E1.3 inputs).

For every complete mission of a `run_blind_missions.py` run directory:

1. horizon replay: belief at D = 0, step, ..., d_max from exactly the observations with
   cum_dist <= D (`run_blind_missions.replay_belief`, RBF exact, AK causal) and the P7 metrics
   (`belief_metrics.belief_row`; belief_change = KL(p_D || p_{D-step}) between horizons);
2. recovery ratio r(D) = (H0 - H(D)) / (H0 - H_ref) with the frozen H_ref of E1.0 (`h_ref.json`),
   sustained recovery at the registered thresholds 0.75 / 0.90 (primary) / 0.95 with
   right-censoring at d_max (`recovery.sustained_recovery`, primary rule require_full_followup);
3. per round: realized length, budget conformity, joint GP information gain
   1/2 log det(I + s^-2 K_new|old) with the round-t hyperparameters for both sets (P7 d, R1-m2),
   belief change and Hellinger drop of the stored round-end beliefs, each per metre and per second
   of measured planning time (P10). Missions whose run interval overlaps a recorded contention
   window (`contended_missions.json`, `cpu_contention_windows.json`) are flagged `contended`;
   their per-second values must not enter compute-time claims.

Per-mission results are cached under <run>/analysis/cache/ (keyed by the npz size/mtime and the
analysis settings), so the script can be re-run on a growing run. Outputs in <run>/analysis/:
horizons.csv, missions.csv, rounds_info.csv, summary.csv (per kernel x method, descriptive; paired
contrasts and Holm families are a separate step), analysis_config.json.

    python research_2026_12/analyze_e1.py --run e1_pilot --href e1_0_href_val --threads 1
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import pathlib
import statistics as st
import sys
import time

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import belief_metrics, recovery, stats  # noqa: E402
from research_2026_12 import run_blind_missions as rbm       # noqa: E402  (sets sys.path)

ANALYSIS_VERSION = 'analyze_e1_v1'
THRESHOLDS = (0.75, 0.90, 0.95)
TABLE_HORIZONS = (10, 20, 30, 45, 60)
WINDOW_FILES = ('contended_missions.json', 'cpu_contention_windows.json')


# ---------------------------------------------------------------------------------------------
# Per-mission analysis
# ---------------------------------------------------------------------------------------------

def horizon_rows(rec, kernel: str, truth64: np.ndarray, grid: np.ndarray, gp_noise: float,
                 lengthscale: float, device='cpu', ak_rule: str = 'causal') -> list[dict]:
    """P7 metrics of the replayed belief at every horizon; NaN rows beyond the realized distance."""
    rows, mu_prev = [], None
    keys = ('hellinger', 'kl_truth_belief', 'belief_rmse', 'captured_mass', 'uncertainty_proxy',
            'neg_mass_frac', 'belief_change')
    obs_cum = np.asarray(rec['obs_cum_dist'])
    for D in grid:
        out = rbm.replay_belief(rec, float(D), kernel, gp_noise, lengthscale, device, ak_rule)
        if out is None:
            rows.append(dict(D=float(D), n_obs=int(np.sum(obs_cum <= D + 1e-9)),
                             **{k: float('nan') for k in keys}))
            mu_prev = None
            continue
        mu, sd = (np.asarray(x, dtype=np.float64) for x in out)
        row = belief_metrics.belief_row(mu, sd, truth64, mu_prev=mu_prev)
        rows.append(dict(D=float(D), n_obs=int(np.sum(obs_cum <= D + 1e-9)), **row))
        mu_prev = mu
    return rows


def round_info_rows(rec, kernel: str, truth64: np.ndarray, gp_noise: float, lengthscale: float,
                    device='cpu') -> list[dict]:
    """Per round: joint info gain (round-t hyperparameters for old and new sets), belief change
    and Hellinger drop of the stored round-end beliefs, each also per metre and per second."""
    obs_xy, obs_round = np.asarray(rec['obs_xy']), np.asarray(rec['obs_round'])
    lens, cum, t_plan = (np.asarray(rec[k], dtype=np.float64) for k in ('realized_len', 'cum_dist', 't_plan'))
    mus = np.asarray(rec['mu'], dtype=np.float64)            # (n_rounds + 1, 64, 64), index 0 = prior
    h_prev = belief_metrics.belief_row(mus[0], np.ones_like(mus[0]), truth64)['hellinger']
    rows = []
    for t in range(lens.size):
        state = rbm.ak_state_of_round(rec, t) if kernel == 'ak' else None
        b = rbm.make_belief(kernel, gp_noise, lengthscale, device, state)
        x_old, x_new = obs_xy[obs_round < t], obs_xy[obs_round == t]
        with torch.no_grad():
            ig = belief_metrics.joint_info_gain(lambda a, c: b._k(a.to(b.device), c.to(b.device)).cpu(),
                                                x_old, x_new, gp_noise)
        bc = belief_metrics.belief_change(mus[t + 1], mus[t])
        h = belief_metrics.belief_row(mus[t + 1], np.ones_like(mus[t + 1]), truth64)['hellinger']
        per_m = lambda v: v / lens[t] if lens[t] > 0 else float('nan')       # noqa: E731
        per_s = lambda v: v / t_plan[t] if t_plan[t] > 0 else float('nan')   # noqa: E731
        rows.append(dict(round=t, realized_len=lens[t], cum_dist=cum[t], n_new=int(len(x_new)),
                         t_plan=t_plan[t], info_gain=ig, info_gain_per_m=per_m(ig),
                         info_gain_per_s=per_s(ig), belief_change=bc, belief_change_per_m=per_m(bc),
                         hellinger_end=h, hellinger_drop=h_prev - h,
                         hellinger_drop_per_m=per_m(h_prev - h), hellinger_drop_per_s=per_s(h_prev - h)))
        h_prev = h
    return rows


def mission_summary(hrows: list[dict], href: dict, d_max: float, summary_json: dict) -> dict:
    grid = np.array([r['D'] for r in hrows])
    H = np.array([r['hellinger'] for r in hrows])
    r = recovery.recovery_ratio(H, href['H0'], href['H_ref'])
    out = dict(H0=href['H0'], H_ref=href['H_ref'], H_at_0=float(H[0]),
               r_dmax=float(r[grid <= d_max + 1e-9][-1]),
               r_max=float(np.nanmax(r)), r_gt1=bool(np.nanmax(r) > 1.0))
    for thr in THRESHOLDS:
        tag = f'{int(round(thr * 100))}'
        res = recovery.sustained_recovery(grid, r, thr, d_max, require_full_followup=True)
        sens = recovery.sustained_recovery(grid, r, thr, d_max, require_full_followup=False)
        out.update({f'rec{tag}': res.recovered, f'time{tag}': res.time, f'first{tag}': res.first_hit,
                    f'rec{tag}_sens': sens.recovered})
    out['admin_censored'] = bool(summary_json['admin_censored'])
    out['last_observed'] = float(grid[np.isfinite(H)][-1])
    for D in TABLE_HORIZONS:
        i = np.flatnonzero(np.isclose(grid, D))
        out[f'H_{D}'] = float(H[i[0]]) if i.size else float('nan')
        out[f'rmse_{D}'] = float(hrows[i[0]]['belief_rmse']) if i.size else float('nan')
    for k in ('n_rounds', 'final_cum_dist', 'n_obs', 'budget_conforming_frac', 'wall_s', 'stop_reason'):
        out[k] = summary_json[k]
    return out


# ---------------------------------------------------------------------------------------------
# Contention windows, caching, driver
# ---------------------------------------------------------------------------------------------

def load_windows(run_dir: pathlib.Path) -> list[tuple[float, float]]:
    wins = []
    for name in WINDOW_FILES:
        p = run_dir / name
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding='utf-8'))
        for w in (d.get('windows') or [d]):
            if 'window_start' in w and 'window_end' in w:
                wins.append((dt.datetime.fromisoformat(w['window_start']).timestamp(),
                             dt.datetime.fromisoformat(w['window_end']).timestamp()))
    return wins


def is_contended(json_path: pathlib.Path, wall_s: float, windows) -> bool:
    """Mission interval [mtime - wall_s, mtime] overlaps any contention window."""
    end = json_path.stat().st_mtime
    start = end - float(wall_s)
    return any(start <= w1 and end >= w0 for w0, w1 in windows)


def settings_key(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def analyze_mission(npz_path, json_path, truth64, href, cfg, device) -> dict:
    s = json.loads(pathlib.Path(json_path).read_text(encoding='utf-8'))
    with np.load(npz_path) as z:
        rec = {k: z[k] for k in z.files}
    grid = np.arange(0.0, cfg['d_max'] + 1e-9, cfg['step'])
    hrows = horizon_rows(rec, s['kernel'], truth64, grid, cfg['gp_noise'], cfg['lengthscale'],
                         device, cfg['ak_rule'])
    rrows = round_info_rows(rec, s['kernel'], truth64, cfg['gp_noise'], cfg['lengthscale'], device)
    msum = mission_summary(hrows, href, cfg['d_max'], s)
    r = recovery.recovery_ratio([x['hellinger'] for x in hrows], href['H0'], href['H_ref'])
    for x, rv in zip(hrows, r):
        x['r'] = float(rv)
    return dict(key=dict(kernel=s['kernel'], shape=s['shape'], seed=s['seed'], method=s['method']),
                horizons=hrows, rounds=rrows, mission=msum)


def summarize(missions: list[dict], d_max: float) -> list[dict]:
    """Descriptive table per (kernel, method); never averages over recovered runs only."""
    groups: dict = {}
    for m in missions:
        groups.setdefault((m['kernel'], m['method']), []).append(m)
    out = []
    for (k, meth), ms in sorted(groups.items()):
        row = dict(kernel=k, method=meth, n=len(ms), n_shapes=len({m['shape'] for m in ms}),
                   n_admin_censored=sum(m['admin_censored'] for m in ms),
                   n_contended=sum(m['contended'] for m in ms))
        for thr in THRESHOLDS:
            tag = f'{int(round(thr * 100))}'
            ev = np.array([m[f'rec{tag}'] for m in ms], bool)
            tt = np.array([m[f'time{tag}'] for m in ms], float)
            lo, hi = stats.wilson_ci(int(ev.sum()), ev.size)
            row.update({f'p_rec{tag}': ev.mean(), f'p_rec{tag}_lo': lo, f'p_rec{tag}_hi': hi,
                        f'rmdt{tag}': recovery.rmdt_conservative(tt, ev, d_max),
                        f'rmst_km{tag}': recovery.rmst_km(tt, ev, d_max)})
        row['median_r_dmax'] = st.median(m['r_dmax'] for m in ms)
        row['frac_r_gt1'] = float(np.mean([m['r_gt1'] for m in ms]))
        for D in TABLE_HORIZONS:
            vals = [m[f'H_{D}'] for m in ms if math.isfinite(m[f'H_{D}'])]
            row[f'median_H_{D}'] = st.median(vals) if vals else float('nan')
        row['mean_budget_conforming'] = float(np.mean([m['budget_conforming_frac'] for m in ms]))
        row['median_rounds'] = st.median(m['n_rounds'] for m in ms)
        out.append(row)
    return out


def write_csv(path: pathlib.Path, rows: list[dict]):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def build_parser():
    p = argparse.ArgumentParser(description='E1 horizon analysis: replay beliefs at cumulative-distance '
                                            'horizons, recovery endpoints, per-round information gain.')
    p.add_argument('--run', required=True, help='Run directory name (or path) of run_blind_missions.py.')
    p.add_argument('--href', default='e1_0_href_val', help='E1.0 run directory with h_ref.json.')
    p.add_argument('--out_root', default=str(rbm.DEFAULT_OUT_ROOT))
    p.add_argument('--d_max', type=float, default=None, help='Default: d_max of the run manifest.')
    p.add_argument('--step', type=float, default=1.0, help='Horizon spacing (plan P6: 1.0).')
    p.add_argument('--ak_rule', choices=('causal', 'next_end'), default='causal')
    p.add_argument('--kernels', default='rbf,ak')
    p.add_argument('--methods', default='', help='Comma list; empty = all.')
    p.add_argument('--limit', type=int, default=0, help='Analyze at most N missions (smoke).')
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=1, help='torch CPU threads (keep low while a '
                                                          'timed run shares the machine).')
    p.add_argument('--max_minutes', type=float, default=0.0, help='Stop after this time (0 = no limit).')
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    torch.set_num_threads(max(1, a.threads))
    root = pathlib.Path(a.out_root)
    run_dir = pathlib.Path(a.run) if pathlib.Path(a.run).is_dir() else root / a.run
    href_path = (pathlib.Path(a.href) if pathlib.Path(a.href).is_dir() else root / a.href) / 'h_ref.json'
    man = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
    pc = man['identity']['config']
    href_all = json.loads(href_path.read_text(encoding='utf-8'))
    cfg = dict(version=ANALYSIS_VERSION, d_max=float(a.d_max or pc['d_max']), step=a.step,
               ak_rule=a.ak_rule, gp_noise=pc['belief']['gp_noise'],
               lengthscale=pc['belief']['lengthscale'], href_sha=hashlib.sha256(
                   href_path.read_bytes()).hexdigest()[:16], fingerprint=man['fingerprint'])
    skey = settings_key(cfg)
    out_dir = run_dir / 'analysis'
    cache = out_dir / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    (out_dir / 'analysis_config.json').write_text(json.dumps(dict(cfg, settings_key=skey,
                                                                  href=str(href_path)), indent=1),
                                                  encoding='utf-8')
    kernels = set(a.kernels.split(','))
    methods = {m for m in a.methods.split(',') if m}
    shapes = dict(rbm.load_shape_set(pc['shape_set'], None, pc['sensor']['truth_res']))
    truth64 = {}
    windows = load_windows(run_dir)
    t0 = time.perf_counter()
    results, n_new = [], 0
    for jp in sorted((run_dir / 'missions').rglob('*.json')):
        if '.tmp' in jp.name:
            continue
        s = json.loads(jp.read_text(encoding='utf-8'))
        if s['kernel'] not in kernels or (methods and s['method'] not in methods):
            continue
        npz = jp.with_suffix('.npz')
        st_ = npz.stat()
        cp = cache / jp.relative_to(run_dir / 'missions').with_suffix('.json')
        tag = f'{skey}:{st_.st_size}:{int(st_.st_mtime)}'
        res = None
        if cp.is_file():
            c = json.loads(cp.read_text(encoding='utf-8'))
            res = c if c.get('tag') == tag else None
        if res is None:
            if a.limit and n_new >= a.limit:
                continue
            if a.max_minutes and time.perf_counter() - t0 > 60 * a.max_minutes:
                print('[analyze_e1] time budget reached; re-run to continue')
                break
            if s['shape'] not in truth64:
                truth64[s['shape']] = rbm.truth_on_grid(shapes[s['shape']])
            res = analyze_mission(npz, jp, truth64[s['shape']], href_all[s['kernel']][s['shape']], cfg,
                                  a.device)
            res['tag'] = tag
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(res), encoding='utf-8')
            n_new += 1
        res['mission']['contended'] = is_contended(jp, res['mission']['wall_s'], windows)
        results.append(res)
    hz, rd, ms = [], [], []
    for res in results:
        k = res['key']
        hz += [dict(k, **x) for x in res['horizons']]
        rd += [dict(k, **x, contended=res['mission']['contended']) for x in res['rounds']]
        ms.append(dict(k, **res['mission']))
    write_csv(out_dir / 'horizons.csv', hz)
    write_csv(out_dir / 'rounds_info.csv', rd)
    write_csv(out_dir / 'missions.csv', ms)
    write_csv(out_dir / 'summary.csv', summarize(ms, cfg['d_max']))
    h0_dev = max((abs(m['H_at_0'] - m['H0']) for m in ms), default=float('nan'))
    print(f'[analyze_e1] {len(ms)} missions ({n_new} new) in {time.perf_counter() - t0:.0f} s; '
          f'max |H(D=0) - H0| = {h0_dev:.2e}; wrote {out_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
