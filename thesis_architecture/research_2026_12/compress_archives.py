"""Compress finished SQLite archives in place with transparent NTFS (LZX) compression (#118).

The files stay where they are and read back bit-identically, so no reader has to change.
Each file is hashed before and after; a mismatch stops the run. A file with a non-empty
-wal/-journal sidecar, or one modified recently, is skipped because it may still be in use.
Nothing is deleted or moved. Undo for one file: compact /u /exe:lzx <file>
"""
from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import time
from pathlib import Path

from research_2026_12.archive_to_g import sha256


def disk_size(path: Path) -> int:
    """Allocated bytes on disk (differs from st_size for compressed files)."""
    fn = ctypes.WinDLL('kernel32', use_last_error=True).GetCompressedFileSizeW
    fn.argtypes, fn.restype = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_ulong)], ctypes.c_ulong
    high = ctypes.c_ulong(0)
    ctypes.set_last_error(0)
    low = fn(str(path), ctypes.byref(high))
    if low == 0xFFFFFFFF and ctypes.get_last_error():
        raise ctypes.WinError(ctypes.get_last_error())
    return (high.value << 32) + low


def skip_reason(path: Path, min_bytes: int, min_age_days: float) -> str | None:
    st = path.stat()
    if st.st_size < min_bytes:
        return 'small'
    if time.time() - st.st_mtime < min_age_days * 86400:
        return 'recent'
    for suffix in ('-wal', '-journal'):
        side = path.with_name(path.name + suffix)
        if side.exists() and side.stat().st_size:
            return 'sidecar'
    if disk_size(path) < 0.98 * st.st_size:
        return 'already_compressed'
    return None


def compress_one(path: Path) -> dict:
    before, st, digest = disk_size(path), path.stat(), sha256(path)
    proc = subprocess.run(['compact', '/c', '/exe:lzx', str(path)], capture_output=True)
    if sha256(path) != digest or path.stat().st_size != st.st_size:
        raise RuntimeError(f'content changed while compressing {path}')
    return dict(path=path.as_posix(), status='ok' if proc.returncode == 0 else 'failed',
                bytes=st.st_size, disk_before=before, disk_after=disk_size(path), sha256=digest,
                mtime_kept=path.stat().st_mtime_ns == st.st_mtime_ns)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('roots', nargs='+', help='directories searched recursively')
    ap.add_argument('--pattern', default='*.db')
    ap.add_argument('--min_mb', type=float, default=5.0)
    ap.add_argument('--min_age_days', type=float, default=3.0)
    ap.add_argument('--max_minutes', type=float, default=60.0, help='no new file starts after this')
    ap.add_argument('--report', required=True, help='JSON lines, one per handled file')
    ap.add_argument('--dry_run', action='store_true')
    a = ap.parse_args(argv)
    start, saved, failed = time.time(), 0, 0
    files = sorted({p for r in a.roots for p in Path(r).rglob(a.pattern) if p.is_file()},
                   key=lambda p: -p.stat().st_size)
    for p in files:
        reason = skip_reason(p, int(a.min_mb * 1e6), a.min_age_days)
        if reason == 'small':
            continue
        if reason or a.dry_run:
            print(f'[compress] {reason or "would compress"} {p} {p.stat().st_size / 1e9:.2f} GB', flush=True)
            continue
        if time.time() - start > 60 * a.max_minutes:
            print('[compress] time budget reached', flush=True)
            return 75
        rec = compress_one(p)
        with open(a.report, 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(rec) + '\n')
        saved += rec['disk_before'] - rec['disk_after']
        failed += rec['status'] != 'ok'
        print(f"[compress] {rec['status']} {p} {rec['disk_before'] / 1e9:.2f} -> "
              f"{rec['disk_after'] / 1e9:.2f} GB, saved so far {saved / 1e9:.1f} GB", flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
