r"""Control of the causal AK horizon replay against a causal refit (plan 02 P6, R1-m1; task #95).

Between round ends, `run_blind_missions.replay_belief(..., ak_rule='causal')` uses the kernel network of
the last completed round. This script measures how far the belief at a horizon D is from the one the
mission would have had if the round had ended at D: warm start from the last round end (parameters and
Adam moments), then `ak_fit_iters` steps on exactly the observations with cum_dist <= D.

Adam moments are not stored in the mission files. They are recomputed by replaying the fit chain from the
stored initial state; after each round the parameters are reset to the stored ones, and the deviation of
the chain from the stored round-end belief is reported as the numerical floor (`round_ends.csv`).

Missions are only read. Design, primary statistic and tolerance: decisions.md 22.12.2026 17:20.

    python research_2026_12/ak_refit_control.py run --out ak_refit_control --seeds 0,1,2 --resume
    python research_2026_12/ak_refit_control.py summarize --out ak_refit_control
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import belief_metrics, fingerprint, recovery  # noqa: E402
from research_2026_12 import run_blind_missions as rbm              # noqa: E402  (sets sys.path)

SHAPES = 'digit_5,rand_ana_poly_complex_30,rand_gmm_complex_30'
METHODS = 'dit630+A25,dit630@0,lin+A100,lawn,igreedy'
TOLERANCE = 0.05
EPS = 1e-9


def live_belief(rec, gp_noise, lengthscale, fit_iters, device='cpu'):
    """Unfitted belief in the mission's stored initial state, fitting on every `observe`."""
    b = rbm.make_belief('ak', gp_noise, lengthscale, device, rbm.ak_state_of_round(rec, 'init'))
    b.fit_iters = int(fit_iters)
    return b


def set_state(b, state: dict):
    """Overwrite the kernel parameters in place (the optimiser keeps its references and moments)."""
    b.ak.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})
    b._cache = None


def observe_mask(b, rec, mask):
    b.observe(torch.as_tensor(rec['obs_xy'][mask]), torch.as_tensor(rec['obs_val'][mask]))


def refit_beliefs(rec, grid, gp_noise, lengthscale, fit_iters, device='cpu'):
    """-> ({D: (mu, sd)} refitted at every D of `grid`, {round: (mu, sd)} of the replayed chain).

    A horizon that coincides with a round end belongs to that completed round (as in
    `rbm.ak_state_round_for`) and gets the stored state without a second fit."""
    cum_end = np.asarray(rec['cum_dist'], dtype=np.float64)
    obs_cum, obs_round = np.asarray(rec['obs_cum_dist']), np.asarray(rec['obs_round'])
    np_grid = lambda b: tuple(x.cpu().numpy() for x in b.posterior_grid())  # noqa: E731
    b = live_belief(rec, gp_noise, lengthscale, fit_iters, device)
    out, ends = {}, {}
    for r in range(cum_end.size + 1):
        lo = cum_end[r - 1] if r else 0.0
        hi = cum_end[r] if r < cum_end.size else np.inf
        for D in grid:
            if not (lo - EPS <= D < hi - EPS) or D > cum_end[-1] + EPS:
                continue
            if r and abs(D - lo) <= EPS:
                out[float(D)] = np_grid(b)
                continue
            c = copy.deepcopy(b)
            # observations of the current round only; earlier rounds are already in the belief
            m = (obs_round == r) & (obs_cum <= D + EPS)
            if m.any():
                observe_mask(c, rec, m)
            elif b.n_obs:
                c._fit()
            out[float(D)] = np_grid(c)
        if r < cum_end.size:
            m = obs_round == r
            observe_mask(b, rec, m)                      # one observe per round, as in run_mission
            ends[r] = np_grid(b)
            set_state(b, rbm.ak_state_of_round(rec, r))
    return out, ends


def analyze(rec, truth64, href: dict, grid, gp_noise, lengthscale, fit_iters, device='cpu'):
    """-> (rows per horizon, rows per round end). H = Hellinger distance to the truth."""
    span = href['H0'] - href['H_ref']
    hell = lambda mu, sd: belief_metrics.belief_row(  # noqa: E731
        np.asarray(mu, np.float64), np.asarray(sd, np.float64), truth64)['hellinger']
    refit, ends = refit_beliefs(rec, grid, gp_noise, lengthscale, fit_iters, device)
    cum_end = np.asarray(rec['cum_dist'], dtype=np.float64)
    rows = []
    for D in grid:
        rep = rbm.replay_belief(rec, float(D), 'ak', gp_noise, lengthscale, device, 'causal')
        if rep is None:
            continue
        r = rbm.ak_state_round_for(cum_end, D, 'causal')
        h0, h1 = hell(*rep), hell(*refit[float(D)])
        rows.append(dict(D=float(D), state_round=-1 if r == 'init' else r,
                         since_fit=float(D - (0.0 if r == 'init' else cum_end[r])),
                         H_causal=h0, H_refit=h1, dH=h1 - h0, rel=abs(h1 - h0) / span,
                         r_causal=(href['H0'] - h0) / span, r_refit=(href['H0'] - h1) / span))
    mu_st, sd_st = np.asarray(rec['mu']), np.asarray(rec['sd'])
    erows = []
    for r, (mu, sd) in ends.items():
        hs, hc = hell(mu_st[r + 1], sd_st[r + 1]), hell(mu, sd)
        erows.append(dict(round=r, cum_dist=float(cum_end[r]), H_stored=hs, H_chain=hc,
                          rel=abs(hc - hs) / span,
                          max_dmu=float(np.max(np.abs(mu - mu_st[r + 1])))))
    return rows, erows


def recovery_pair(rows, d_max=60.0, threshold=0.90) -> dict:
    """Primary recovery endpoint under both beliefs; D = 0 counts as not recovered (r = 0)."""
    D = np.array([0.0] + [x['D'] for x in rows])
    out = {}
    for tag in ('causal', 'refit'):
        res = recovery.sustained_recovery(D, np.array([0.0] + [x[f'r_{tag}'] for x in rows]),
                                          threshold, d_max, require_full_followup=True)
        out[f'rec90_{tag}'] = bool(res.recovered)
        out[f'time90_{tag}'] = float(res.time) if res.recovered else float(d_max)
    return out


def write_csv(path, rows):
    if rows:
        with open(path, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def cmd_run(a) -> int:
    root = pathlib.Path(a.out_root)
    src, out = root / a.run, root / a.out
    man = json.loads((src / 'manifest.json').read_text(encoding='utf-8'))
    pc = man['identity']['config']
    bel = pc['belief']
    href_path = root / a.href / 'h_ref.json'
    href = json.loads(href_path.read_text(encoding='utf-8'))['ak']
    cfg = dict(kind='ak_refit_control_v1', source=man['fingerprint'], step=a.step, d_max=pc['d_max'],
               ak_fit_iters=bel['ak_fit_iters'], device=a.device)
    code = [_HERE / 'ak_refit_control.py', _HERE / 'run_blind_missions.py', _HERE / 'belief_metrics.py',
            rbm._ARCH / 'exploration' / 'common' / 'ak_belief.py', href_path]
    fingerprint.prepare_run_dir(out, cfg, code_files=code, resume=a.resume)
    truth = {n: rbm.truth_on_grid(t) for n, t in
             rbm.load_shape_set(pc['shape_set'], a.shapes.split(','), pc['sensor']['truth_res'])}
    grid = np.arange(a.step, pc['d_max'] + EPS, a.step)
    (out / 'cells').mkdir(exist_ok=True)
    t0 = time.perf_counter()
    for seed in (int(s) for s in a.seeds.split(',')):
        for shape in a.shapes.split(','):
            for method in a.methods.split(','):
                npz, _ = rbm.mission_paths(src, 'ak', shape, seed, method)
                cell = out / 'cells' / f'{shape}__{npz.stem}.json'
                if cell.is_file():
                    continue
                if a.max_minutes and time.perf_counter() - t0 > 60 * a.max_minutes:
                    print('[ak_refit] time budget reached; re-run with --resume', flush=True)
                    return 75
                t1 = time.perf_counter()
                with np.load(npz) as z:
                    rec = {k: z[k] for k in z.files}
                rows, erows = analyze(rec, truth[shape], href[shape], grid, bel['gp_noise'],
                                      bel['lengthscale'], bel['ak_fit_iters'], a.device)
                key = dict(shape=shape, seed=seed, method=method)
                tmp = cell.with_suffix(f'.{os.getpid()}.tmp')
                tmp.write_text(json.dumps(dict(key=key, horizons=rows, round_ends=erows,
                                               wall_s=time.perf_counter() - t1)), encoding='utf-8')
                os.replace(tmp, cell)
                print(f'[ak_refit] {shape} s{seed} {method}: {len(rows)} horizons, '
                      f'{time.perf_counter() - t1:.0f} s', flush=True)
    return 0


def group_rows(hz, by):
    groups = {}
    for x in hz:
        groups.setdefault(by(x), []).append(x)
    out = []
    for g, xs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        rel = np.array([x['rel'] for x in xs])
        out.append(dict(group=g, n=len(xs), median_rel=float(np.median(rel)),
                        p90_rel=float(np.quantile(rel, 0.9)), max_rel=float(rel.max()),
                        median_dH=float(np.median([x['dH'] for x in xs]))))
    return out


def cmd_summarize(a) -> int:
    out = pathlib.Path(a.out_root) / a.out
    cells = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((out / 'cells').glob('*.json'))]
    expected = {(s, int(k), m) for s in a.shapes.split(',') for k in a.seeds.split(',')
                for m in a.methods.split(',')}
    have = {(c['key']['shape'], c['key']['seed'], c['key']['method']) for c in cells}
    if have != expected:
        print(f'[ak_refit] incomplete panel: missing {sorted(expected - have)}, '
              f'unexpected {sorted(have - expected)}')
        return 2
    hz = [dict(c['key'], **x) for c in cells for x in c['horizons']]
    ends = [dict(c['key'], **x) for c in cells for x in c['round_ends']]
    rec = [dict(c['key'], **recovery_pair(c['horizons'])) for c in cells]
    summary = group_rows(hz, lambda x: 'all')
    summary += group_rows(hz, lambda x: f"shape={x['shape']}")
    summary += group_rows(hz, lambda x: f"method={x['method']}")
    summary += group_rows(hz, lambda x: 'phase=before_first_fit' if x['state_round'] < 0
                          else 'phase=after_first_fit')
    summary += group_rows([x for x in hz if x['D'] in (10, 20, 30, 45, 60)],
                          lambda x: f"D={int(x['D'])}")
    write_csv(out / 'horizons.csv', hz)
    write_csv(out / 'round_ends.csv', ends)
    write_csv(out / 'recovery.csv', rec)
    write_csv(out / 'summary.csv', summary)
    verdict = dict(tolerance=TOLERANCE, median_rel=summary[0]['median_rel'], n=summary[0]['n'],
                   n_missions=len(cells), passed=bool(summary[0]['median_rel'] <= TOLERANCE),
                   round_end_floor_median=float(np.median([x['rel'] for x in ends])),
                   round_end_floor_max=float(np.max([x['rel'] for x in ends])),
                   rmdt90_causal=float(np.mean([x['time90_causal'] for x in rec])),
                   rmdt90_refit=float(np.mean([x['time90_refit'] for x in rec])),
                   n_rec90_causal=sum(x['rec90_causal'] for x in rec),
                   n_rec90_refit=sum(x['rec90_refit'] for x in rec))
    (out / 'verdict.json').write_text(json.dumps(verdict, indent=1), encoding='utf-8')
    print(json.dumps(verdict, indent=1))
    return 0


def build_parser():
    p = argparse.ArgumentParser(description='AK horizon replay vs. causal refit (plan P6).')
    p.add_argument('command', choices=('run', 'summarize'))
    p.add_argument('--run', default='e1_1_main_val', help='Source run directory (read only).')
    p.add_argument('--href', default='e1_0_href_val')
    p.add_argument('--out', required=True, help='Output directory name below --out_root.')
    p.add_argument('--out_root', default=str(rbm.DEFAULT_OUT_ROOT))
    p.add_argument('--shapes', default=SHAPES)
    p.add_argument('--methods', default=METHODS)
    p.add_argument('--seeds', default='0,1,2')
    p.add_argument('--step', type=float, default=1.0)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--max_minutes', type=float, default=0.0)
    p.add_argument('--resume', action='store_true')
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    torch.set_num_threads(max(1, a.threads))
    return cmd_run(a) if a.command == 'run' else cmd_summarize(a)


if __name__ == '__main__':
    raise SystemExit(main())
