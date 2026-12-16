"""Thin the per-iteration SVGD states stored in mission shard DBs (table `candidates`).

Keeps every k-th stored state (plus the last one), losslessly: the 16-bit quantised
integer states of `state_codec.pack_states` are re-differenced and re-compressed
without re-quantising. `n_states` and `state_stride` are updated so that the result
matches `run_mission_eval.eval_indices(n_iters, state_stride * k)`.
`E_series`, `init_curve`, `rounds` and all other tables stay untouched.

k is chosen per row so that at most `--max_states` states remain; rows that already
have fewer are left alone. Afterwards the DB is VACUUMed (needs free disk space of
about one DB size next to the file).

Usage:  python thin_mission_states.py [--max_states 51] [--dry_run] DB [DB ...]
"""
import argparse
import os
import sqlite3
import zlib

import numpy as np


def thin_blob(blob, n_states, nxi, keep):
    """Re-encode a packed state blob keeping only the state positions `keep`."""
    raw = zlib.decompress(blob[1:])
    head = blob[0]
    wide_diff = bool(head & 1)
    n0 = nxi * 2 * 2
    q0 = np.frombuffer(raw[:n0], dtype=np.uint16).astype(np.int32).reshape(nxi, 2)
    d = np.frombuffer(raw[n0:], dtype=np.int32 if wide_diff else np.int16).astype(np.int32)
    d = d.reshape(n_states - 1, nxi, 2)
    q = np.concatenate([q0[None], q0[None] + np.cumsum(d, axis=0)], axis=0)[keep]
    dd = np.diff(q, axis=0)
    new_wide = bool(dd.size and (dd.min() < -32768 or dd.max() > 32767))
    dd = dd.astype(np.int32 if new_wide else np.int16)
    new_head = bytes([(head & 2) + (1 if new_wide else 0)])
    return new_head + zlib.compress(q[0].astype(np.uint16).tobytes() + dd.tobytes(), 6)


def thin_db(path, max_states, dry_run):
    size0 = os.path.getsize(path)
    conn = sqlite3.connect(path)
    rows = conn.execute("SELECT id, n_states, nxi, state_stride, states FROM candidates").fetchall()
    n_done = 0
    for rid, n_states, nxi, stride, blob in rows:
        if n_states <= max_states:
            continue
        k = int(np.ceil((n_states - 1) / (max_states - 1)))
        keep = sorted(set(range(0, n_states, k)) | {n_states - 1})
        new_blob = thin_blob(blob, n_states, nxi, np.array(keep))
        if not dry_run:
            conn.execute("UPDATE candidates SET states=?, n_states=?, state_stride=? WHERE id=?",
                         (new_blob, len(keep), stride * k, rid))
        n_done += 1
    if dry_run:
        print(f"{path}: would thin {n_done}/{len(rows)} rows")
        conn.close()
        return
    conn.commit()
    if n_done:
        conn.execute("VACUUM")
    conn.close()
    print(f"{path}: thinned {n_done}/{len(rows)} rows, {size0 / 1e6:.0f} -> "
          f"{os.path.getsize(path) / 1e6:.0f} MB")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dbs', nargs='+')
    ap.add_argument('--max_states', type=int, default=51)
    ap.add_argument('--dry_run', action='store_true')
    a = ap.parse_args()
    for p in a.dbs:
        thin_db(p, a.max_states, a.dry_run)
