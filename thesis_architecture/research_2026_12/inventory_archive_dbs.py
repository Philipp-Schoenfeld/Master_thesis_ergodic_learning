"""Read-only inventory of archived SQLite result databases.

Opens every database with an explicit read-only URI (``file:...?mode=ro``), so neither
WAL files nor schema migrations can be written. Reports per database: tables, row counts,
columns, and whether per-round belief grids, observations or GP hyperparameters are stored.

Usage:
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/inventory_archive_dbs.py \
        --root transfer/15_12_26 --out Kontext/2026-12-19_autonome_forschung/data_inventory.csv
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sqlite3

# Column-name hints used to classify what a database stores.
BELIEF_HINTS = ('mu', 'sd', 'belief', 'phi', 'var')
OBS_HINTS = ('obs', 'meas', 'samples', 'xy', 'segment', 'path', 'cps')
HYPER_HINTS = ('lengthscale', 'length_scale', 'noise', 'hyper', 'kernel_params', 'ak_')


def open_ro(path: pathlib.Path) -> sqlite3.Connection:
    """Open a SQLite file strictly read-only.

    Delegates to ``ro_db.open_ro``: a plain ``mode=ro`` URI (the original implementation)
    still creates ``-shm``/``-wal`` side files next to WAL-mode databases.
    """
    import sys
    here = str(pathlib.Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from ro_db import open_ro as _open_ro
    return _open_ro(path)


def describe(path: pathlib.Path) -> dict:
    con = open_ro(path)
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        info, all_cols = [], []
        for t in tables:
            cols = [r[1] for r in con.execute(f'PRAGMA table_info("{t}")')]
            n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            info.append(f'{t}({n})')
            all_cols += [f'{t}.{c}' for c in cols]
        low = [c.lower() for c in all_cols]

        def hits(hints):
            return sorted({c for c, lc in zip(all_cols, low) if any(h in lc.split('.')[-1] for h in hints)})

        return {
            'db': str(path).replace('\\', '/'),
            'mb': round(path.stat().st_size / 1e6, 1),
            'tables': ' '.join(info),
            'belief_cols': ' '.join(hits(BELIEF_HINTS)),
            'obs_cols': ' '.join(hits(OBS_HINTS)),
            'hyper_cols': ' '.join(hits(HYPER_HINTS)),
            'all_cols': ' '.join(all_cols),
        }
    finally:
        con.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--root', action='append', required=True, help='Folder to scan recursively (repeatable).')
    ap.add_argument('--out', required=True, help='Output CSV path.')
    ap.add_argument('--skip', default='shards', help='Comma-separated folder names to skip.')
    args = ap.parse_args()
    skip = set(filter(None, args.skip.split(',')))
    rows = []
    for root in args.root:
        for p in sorted(pathlib.Path(root).rglob('*.db')):
            if skip & set(p.parts):
                continue
            try:
                rows.append(describe(p))
            except sqlite3.DatabaseError as exc:
                rows.append({'db': str(p), 'tables': f'ERROR {exc}'})
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = ['db', 'mb', 'tables', 'belief_cols', 'obs_cols', 'hyper_cols', 'all_cols']
    with out.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in keys})
    print(f'{len(rows)} databases -> {out}')


if __name__ == '__main__':
    main()
