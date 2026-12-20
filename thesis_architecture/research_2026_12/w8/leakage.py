"""Leakage check: no LM training density may be (numerically) a VAL or CONF25 density.

Plan 06_w8_plan.md section 2: Hellinger distance on a 64x64 grid below 1e-3 counts as leakage.
Reuses the CONF25 helpers (``confirm_shapes.grid``/``nearest``, which use
``belief_metrics.normalize_density``). All databases are opened read-only.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib

from . import data as w8data

__all__ = ['LEAK_THRESHOLD', 'nearest_train', 'leakage_report']

LEAK_THRESHOLD = 1e-3
VAL_DB = w8data._THESIS / 'ergodic_dataset_generator' / 'ergodic_dataset_775.db'


def _distinct_params(db, split):
    from ro_db import open_ro
    con = open_ro(db)
    try:
        return con.execute("SELECT shape_name, density_params FROM ergodic_pairs WHERE split = ? "
                           "GROUP BY density_params ORDER BY MIN(id)", (split,)).fetchall()
    finally:
        con.close()


def nearest_train(targets, train, resolution=64):
    """targets/train: lists of (name, density_params dict). Returns [(target, nearest, H)]."""
    from research_2026_12 import confirm_shapes as cs
    tg = [(n, cs.grid(p, resolution)) for n, p in targets]
    tr = [(n, cs.grid(p, resolution)) for n, p in train]
    return [(name, near, h) for (name, _), (near, h) in zip(tg, cs.nearest(tg, tr))]


def leakage_report(lm_db=w8data.DEFAULT_DB, val_db=VAL_DB, resolution=64):
    from research_2026_12 import confirm_shapes as cs
    train = [(n, json.loads(p)) for n, p in _distinct_params(lm_db, 'train')]
    targets = [('VAL:' + n, json.loads(p)) for n, p in _distinct_params(val_db, 'val')]
    targets += [('CONF25:' + n, p) for n, _, _, p in cs.definitions()]
    rows = nearest_train(targets, train, resolution)
    return dict(n_train_densities=len(train), n_targets=len(targets), rows=rows,
                leaks=[r for r in rows if r[2] < LEAK_THRESHOLD])


def main(argv=None):
    ap = argparse.ArgumentParser(description='Nearest LM-train density (Hellinger, 64x64) for every '
                                             'VAL and CONF25 target; fails on leakage (H < 1e-3).')
    ap.add_argument('--out', type=pathlib.Path, required=True, help='CSV output path (must not exist)')
    args = ap.parse_args(argv)
    rep = leakage_report()
    with args.out.open('x', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['target', 'nearest_lm_train', 'hellinger'])
        w.writerows((t, n, f'{h:.6f}') for t, n, h in rep['rows'])
    print(f"{rep['n_targets']} targets vs {rep['n_train_densities']} LM train densities; "
          f"min H = {min(r[2] for r in rep['rows']):.4f}; leaks: {len(rep['leaks'])}")
    return 1 if rep['leaks'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
