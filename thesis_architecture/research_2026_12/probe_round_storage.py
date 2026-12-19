"""Read-only probe of what the `rounds` table of exploration-comparison DBs stores.

For each DB: the `rounds` columns, meta keys (GP / kernel settings), the fraction of rows with
non-null mu/sd/phi/segment blobs, the blob sizes, and the number of rounds per run.

Usage:
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/probe_round_storage.py DB [DB ...]
"""
from __future__ import annotations

import sys
import pathlib

from inventory_archive_dbs import open_ro


def probe(path: str) -> None:
    con = open_ro(pathlib.Path(path))
    print(f'== {path}')
    cols = [r[1] for r in con.execute('PRAGMA table_info(rounds)')]
    print('rounds columns:', cols)
    meta = dict(con.execute('SELECT key, value FROM meta').fetchall())
    print('meta:', {k: (v[:80] if isinstance(v, str) else v) for k, v in meta.items()})
    n = con.execute('SELECT COUNT(*) FROM rounds').fetchone()[0]
    for c in ('mu', 'sd', 'phi', 'segment'):
        if c in cols:
            nn, avg = con.execute(f'SELECT COUNT({c}), AVG(LENGTH({c})) FROM rounds').fetchone()
            print(f'  {c}: non-null {nn}/{n}, mean bytes {avg}')
    rcols = [r[1] for r in con.execute('PRAGMA table_info(runs)')]
    print('runs columns:', rcols)
    con.close()


if __name__ == '__main__':
    for p in sys.argv[1:]:
        probe(p)
