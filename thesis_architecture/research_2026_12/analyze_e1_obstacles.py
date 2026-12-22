"""E1.5 feasibility check: driven paths of an obstacle run against the physical obstacles.

Recovery endpoints come from analyze_e1.py / analyze_e1_stats.py with the obstacle-aware H_ref. This
script adds what those do not measure: penetration of the driven path (dense check on its segments),
use of the geometric detour fallback, violation before the clearance step, realized length and how much
truth mass lies inside the obstacles (it cannot be measured directly by any method).

    python research_2026_12/analyze_e1_obstacles.py --run e1_5_dice6_val
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import run_blind_missions as rbm  # noqa: E402  (also sets sys.path)
from research_2026_12 import stats  # noqa: E402
from research_2026_12.analyze_e1_stats import write_csv  # noqa: E402

PEN_TOL = 1e-6


def feasibility(path, rounds, obst):
    import workspace_obstacles as wo
    s = wo.path_stats(path, obst)
    fb = np.array([r['obs_fallback'] for r in rounds], float)
    viol = np.array([r['obs_viol_ref'] for r in rounds], float)
    known = np.isfinite(fb)
    return dict(pen_max=s['pen_max'], len_in_frac=s['len_in_frac'], collision=bool(s['pen_max'] > PEN_TOL),
                n_rounds=len(rounds), fallback_frac=float(fb[known].mean()) if known.any() else float('nan'),
                infeasible_winner_frac=(float((viol[np.isfinite(viol)] > 1e-4).mean())
                                        if np.isfinite(viol).any() else float('nan')),
                mean_round_len=float(np.mean([r['realized_len'] for r in rounds])))


def summarize(rows):
    out = []
    for key in sorted({(r['kernel'], r['method']) for r in rows}):
        g = [r for r in rows if (r['kernel'], r['method']) == key]
        bad = sum(r['collision'] for r in g)
        lo, hi = stats.wilson_ci(bad, len(g))
        col = lambda k: np.array([r[k] for r in g], float)      # noqa: E731
        mean = lambda v: float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else float('nan')  # noqa: E731
        out.append(dict(kernel=key[0], method=key[1], n=len(g), n_collision=bad, collision_lo=lo, collision_hi=hi,
                        pen_max=float(col('pen_max').max()), fallback_frac=mean(col('fallback_frac')),
                        infeasible_winner_frac=mean(col('infeasible_winner_frac')),
                        mean_round_len=mean(col('mean_round_len'))))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', required=True)
    p.add_argument('--out_root', default=str(rbm.DEFAULT_OUT_ROOT))
    a = p.parse_args(argv)
    run = pathlib.Path(a.out_root) / a.run
    cfg = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))['identity']['config']
    if cfg['obstacles'] == 'none':
        raise SystemExit('this run has no obstacles')
    import workspace_obstacles as wo
    obst = wo.make_obstacles(cfg['obstacles'])
    rows = []
    for jp in sorted((run / 'missions').rglob('*.json')):
        s = json.loads(jp.read_text(encoding='utf-8'))
        with np.load(jp.with_suffix('.npz')) as z:
            f = feasibility(z['path_xy'], s['rounds'], obst)
        rows.append(dict(kernel=s['kernel'], shape=s['shape'], seed=s['seed'], method=s['method'], **f))
    if not rows:
        raise SystemExit('no missions found')
    free = wo.free_mask(obst, rbm.GRID, inflated=False).numpy()
    mass = []
    for name, truth in rbm.load_shape_set(cfg['shape_set'], None, cfg['sensor']['truth_res']):
        t = np.clip(rbm.truth_on_grid(truth), 0, None)
        mass.append(dict(shape=name, truth_mass_in_obstacles=float(t[~free].sum() / t.sum())))
    out = run / 'analysis' / 'obstacles'
    out.mkdir(parents=True, exist_ok=True)
    table = summarize(rows)
    write_csv(out / 'missions.csv', rows)
    write_csv(out / 'by_method.csv', table)
    write_csv(out / 'truth_mass.csv', mass)
    for r in table:
        print(f"[E1.5] {r['kernel']} {r['method']}: {r['n_collision']}/{r['n']} collisions, "
              f"max penetration {r['pen_max']:.2g}, fallback {r['fallback_frac']:.3f}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
