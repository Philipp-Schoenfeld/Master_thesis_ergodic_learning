"""Archive obsolete project data to another drive with per-file SHA-256 verification (#38).

For every source path (file or directory, relative to the project root) each file is copied to
<dest_root>/<same relative path>, both copies are hashed, and only when every file of that
source path verified are the project copies removed and a MOVED_TO_G.txt pointer (with the
manifest: relative path, size, sha256) is left at the source location. Nothing on the
destination is ever overwritten or deleted: an existing destination file with a different hash
aborts that source path. A free-space reserve on the destination is enforced before copying.
Between files the job pauses while a timing-critical run may be active (--pause_while).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

POINTER = 'MOVED_TO_G.txt'


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def list_files(src: Path) -> list[Path]:
    if src.is_file():
        return [src]
    return sorted(p for p in src.rglob('*') if p.is_file() and p.name != POINTER)


def busy(pause_while: list[tuple[Path, Path]]) -> bool:
    """True while any (started_marker exists and finished_marker missing) pair holds."""
    return any(a.exists() and not b.exists() for a, b in pause_while)


def archive_one(rel: str, root: Path, dest_root: Path, reserve_gb: float, dry_run: bool,
                pause_while: list[tuple[Path, Path]], log=print) -> dict:
    src = root / rel
    if not src.exists():
        return {'path': rel, 'status': 'missing'}
    files = list_files(src)
    total = sum(f.stat().st_size for f in files)
    free = shutil.disk_usage(dest_root.anchor or dest_root).free
    if free - total < reserve_gb * 1e9:
        log(f'[archive] skip {rel}: needs {total / 1e9:.2f} GB, dest free {free / 1e9:.2f} GB, '
            f'reserve {reserve_gb} GB')
        return {'path': rel, 'status': 'skipped_space', 'bytes': total}
    if dry_run:
        log(f'[archive] dry-run {rel}: {len(files)} files, {total / 1e9:.2f} GB')
        return {'path': rel, 'status': 'dry_run', 'bytes': total, 'files': len(files)}
    manifest = []
    for f in files:
        while busy(pause_while):
            time.sleep(60)
        r = f.relative_to(root)
        d = dest_root / r
        h_src = sha256(f)
        if d.exists():
            if d.stat().st_size != f.stat().st_size or sha256(d) != h_src:
                log(f'[archive] ABORT {rel}: destination {d} exists with different content')
                return {'path': rel, 'status': 'conflict', 'file': str(r)}
        else:
            d.parent.mkdir(parents=True, exist_ok=True)
            tmp = d.with_name(d.name + '.partial')
            if tmp.exists():
                raise RuntimeError(f'leftover partial file {tmp}; inspect manually')
            shutil.copy2(f, tmp)
            if sha256(tmp) != h_src:
                log(f'[archive] ABORT {rel}: hash mismatch after copying {r}')
                return {'path': rel, 'status': 'hash_mismatch', 'file': str(r)}
            tmp.rename(d)
        manifest.append({'file': r.as_posix(), 'bytes': f.stat().st_size, 'sha256': h_src})
    # Every file verified: remove project copies, leave the pointer.
    for f in files:
        f.unlink()
    pointer_dir = src if src.is_dir() else src.parent
    if src.is_dir():
        for p in sorted((q for q in src.rglob('*') if q.is_dir()), reverse=True):
            if not any(p.iterdir()):
                p.rmdir()
    pointer = pointer_dir / POINTER
    old = json.loads(pointer.read_text(encoding='utf-8')) if pointer.exists() else {'moved': []}
    old['moved'].append({'source': rel, 'destination': str(dest_root / rel),
                         'date': time.strftime('%Y-%m-%d %H:%M'), 'files': manifest})
    pointer.write_text(json.dumps(old, indent=1), encoding='utf-8')
    log(f'[archive] moved {rel}: {len(files)} files, {total / 1e9:.2f} GB')
    return {'path': rel, 'status': 'moved', 'bytes': total, 'files': len(files)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('paths', nargs='+', help='source paths relative to --root')
    ap.add_argument('--root', default='.', help='project root')
    ap.add_argument('--dest_root', required=True, help='archive root, e.g. G:/Master_thesis_archive')
    ap.add_argument('--reserve_gb', type=float, default=10.0, help='free space kept on the destination')
    ap.add_argument('--dry_run', action='store_true')
    ap.add_argument('--pause_while', nargs=2, action='append', default=[], metavar=('STARTED', 'FINISHED'),
                    help='pause between files while STARTED exists and FINISHED does not (repeatable)')
    ap.add_argument('--report', help='append one JSON line per source path to this file')
    a = ap.parse_args(argv)
    root, dest = Path(a.root).resolve(), Path(a.dest_root)
    pw = [(Path(s), Path(e)) for s, e in a.pause_while]
    bad = 0
    for rel in a.paths:
        res = archive_one(rel, root, dest, a.reserve_gb, a.dry_run, pw)
        if a.report:
            with open(a.report, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(res) + '\n')
        bad += res['status'] in ('conflict', 'hash_mismatch')
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
