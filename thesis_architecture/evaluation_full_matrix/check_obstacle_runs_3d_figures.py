#!/usr/bin/env python3
r"""
check_obstacle_runs_3d_figures.py
=================================
Independent check of a figure-comparison DB (`run_exploration_comparison_3d_figures.py`): every stored
driven segment (n, 3) is re-checked in 3D WORLD coordinates against the six spheres of its figure
(`meta` table, keys `spheres_<figure>`; physical radius; segments densified to 0.002 plane units) and
against the surface (distance to 40000 stored samples of the figure's mesh, plane units), next to the
per-method timing, path length and final errors. Exit code 1 if any driven path enters a physical sphere.
With a DB of the test WITHOUT obstacles only the surface distance is reported.

    python check_obstacle_runs_3d_figures.py --db plots/exploration_comparison_3d_figures_obstacles_fps6_r0.08/exploration_comparison.db
"""
import argparse
import json
import sqlite3
import sys

import numpy as np
from scipy.spatial import cKDTree

import figure_obstacles3d as fo
import figures_cache3d as fc

S = fo.S_UNIT


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--db', required=True)
    ap.add_argument('--fig_dir', default=fc.FIG_DIR)
    a = ap.parse_args()
    conn = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    meta = dict(conn.execute('SELECT key, value FROM meta').fetchall())
    spheres, trees = {}, {}
    for name in [r[0] for r in conn.execute('SELECT DISTINCT shape FROM runs')]:
        raw = meta.get(f'spheres_{name}')
        spheres[name] = fo.Spheres.from_meta(json.loads(raw)) if raw and raw != 'null' else None
        fig = fc.load_figure(name, a.fig_dir)
        trees[name] = cKDTree(fig.surf_pts)
    n_sph = [len(s) for s in spheres.values() if s is not None]
    print(f'{len(spheres)} figures, spheres per figure: {sorted(set(n_sph)) if n_sph else "none (no-obstacle test)"}')
    stats = {}
    q = 'SELECT u.method, u.kernel, u.id, u.shape, u.seconds FROM runs u ORDER BY u.method, u.kernel'
    for method, kernel, rid, name, sec in conn.execute(q).fetchall():
        rows = conn.execute('SELECT segment, seg_len, obs_viol_ref, obs_fallback, E_truth, E_truth_free '
                            'FROM rounds WHERE run_id=? ORDER BY round', (rid,)).fetchall()
        pen, off = 0.0, 0.0
        for blob, *_ in rows:
            seg = np.frombuffer(blob, dtype=np.float32).reshape(-1, 3).astype(np.float64)
            if spheres[name] is not None:
                pen = max(pen, float(spheres[name].depth(fo.densify(seg, 0.002 * S)).max()) / S)
            off = max(off, float(trees[name].query(seg)[0].max()) / S)
        s = stats.setdefault((method, kernel), dict(n=0, pen=[], off=[], sec=[], len=[], vref=[], fb=[], E=[], Ef=[]))
        s['n'] += 1
        s['pen'].append(pen)
        s['off'].append(off)
        s['sec'].append(sec or np.nan)
        s['len'].append(np.mean([r[1] or 0.0 for r in rows]))
        s['vref'] += [r[2] for r in rows if r[2] is not None and r[2] == r[2]]
        s['fb'] += [r[3] for r in rows if r[3] is not None and r[3] == r[3]]
        s['E'].append(rows[-1][4])
        s['Ef'].append(rows[-1][5] if rows[-1][5] is not None else np.nan)
    print(f'{"method":14}{"kern":5}{"runs":>5}{"max pen":>9}{"runs hit":>9}{"max off-surf":>13}{"s/mission":>10}'
          f'{"len/round":>10}{"viol pre-snap":>15}{"detour":>7}{"E_truth":>9}{"E_free":>8}')
    bad = False
    for (m, k), s in sorted(stats.items()):
        pen = np.array(s['pen'])
        hit = int((pen > 0).sum())
        bad |= hit > 0
        vref = np.array(s['vref']) if s['vref'] else np.array([np.nan])
        fb = np.array(s['fb']) if s['fb'] else np.array([np.nan])
        print(f'{m:14}{k:5}{s["n"]:5}{pen.max():9.4f}{hit:9}{max(s["off"]):13.3f}{np.nanmean(s["sec"]):10.1f}'
              f'{np.mean(s["len"]):10.2f}{np.nanmean(vref):9.4f}/{np.nanmax(vref):.3f}{np.nanmean(fb):7.2f}'
              f'{np.nanmean(s["E"]):9.2f}{np.nanmean(s["Ef"]):8.2f}')
    print('\nCOLLISION: at least one driven path enters a physical obstacle' if bad
          else '\nOK: no driven path enters a physical obstacle (3D world check)')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
