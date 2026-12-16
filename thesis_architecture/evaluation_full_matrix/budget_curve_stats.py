r"""Aggregate exec-to-threshold medians per method, pooled over all 9
(condition, strategy) groups, for one mission_eval_budget_sweep_* run."""
import glob
import os
import sys

import numpy as np
import sqlite3

ROOT = sys.argv[1]
UNREACHED = 41

methods = ('cfm', 'random_walk', 'linear')
by_method = {m: [] for m in methods}
for f in sorted(glob.glob(os.path.join(ROOT, 'shards', '*.db'))):
    name = os.path.basename(f)[:-3]
    cond, strat, method = name.split('__')
    if method not in methods:
        continue
    conn = sqlite3.connect(f'file:{f}?mode=ro', uri=True)
    rows = conn.execute("SELECT shape, round, swept_mass, reached99 FROM rounds ORDER BY shape, round").fetchall()
    conn.close()
    per_shape = {}
    for shape, r, sw, reached in rows:
        per_shape.setdefault(shape, []).append((r, sw, reached))
    for shape, v in per_shape.items():
        v.sort()
        sw = np.array([x[1] for x in v])
        hit99 = [x[0] + 1 for x in v if x[2]]
        hit95 = np.nonzero(sw >= 0.95)[0]
        e99 = hit99[0] if hit99 else UNREACHED
        e95 = int(hit95[0]) + 1 if len(hit95) else UNREACHED
        by_method[method].append((e95, e99))

print(f"{'method':12s} {'n':>5s} {'median_e95':>11s} {'median_e99':>11s} {'unreached95':>12s}")
for m in methods:
    vals = by_method[m]
    if not vals:
        print(f"{m:12s}  (no data)")
        continue
    e95 = np.array([v[0] for v in vals], dtype=float)
    e99 = np.array([v[1] for v in vals], dtype=float)
    print(f"{m:12s} {len(vals):5d} {np.median(e95):11.1f} {np.median(e99):11.1f} "
          f"{(e95 >= UNREACHED).mean() * 100:11.1f}%")
