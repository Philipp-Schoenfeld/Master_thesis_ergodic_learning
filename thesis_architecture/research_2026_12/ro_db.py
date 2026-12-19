"""Strictly read-only access to archived SQLite databases (plan P11, spec 3a.12).

Archived result databases (``transfer/``, ``evaluation_full_matrix/results/``) must never be
written, not even implicitly (WAL files, schema migrations). Protection layers:

1. The file is opened through the ``file:...?mode=ro`` URI, so SQLite refuses every write.
2. ``PRAGMA query_only = ON`` additionally rejects write statements on the connection.
3. **WAL-mode databases** (header bytes 18/19 == 2): ``mode=ro`` alone still *creates*
   ``-shm`` and ``-wal`` files next to the database and leaves them there (measured with
   SQLite 3.45.3 on 2026-12-19; the W0a inventory left 123 such pairs in ``transfer/``).
   Therefore:
   - WAL database without a non-empty ``-wal`` file: opened with ``mode=ro&immutable=1``
     (no locking, no side files; correct for static archives);
   - WAL database with a non-empty ``-wal`` file (uncommitted pages, e.g. 6 cluster shards
     in ``transfer/15_12_26``): ``immutable`` would ignore those pages, so the database and
     its ``-wal`` are copied into a fresh temporary directory, checkpointed there and the
     copy is opened read-only.
4. If an in-place open fails for any other reason (hot journal, lock), the same copy
   fallback is used; a ``-journal`` file is copied along so that SQLite rolls the copy back
   to its last committed state. The archive itself is never touched. ``connection_info``
   tells which path was used.

Scope: this module is for **static** archives. ``immutable=1`` disables locking, so it must
not be used on a database that another process is still writing (a running experiment);
open live databases of your own runs normally.

Usage:
    from research_2026_12.ro_db import ro_connect
    with ro_connect(path) as con:
        rows = con.execute('SELECT ...').fetchall()
"""
from __future__ import annotations

import contextlib
import pathlib
import shutil
import sqlite3
import tempfile
import weakref

__all__ = ['open_ro', 'ro_connect', 'connection_info', 'is_wal_database', 'ReadOnlyOpenError']


class ReadOnlyOpenError(RuntimeError):
    """Raised when a database can neither be opened read-only in place nor via a copy."""


# Connection -> dict(path=..., copied=bool, tmpdir=...). Weak keys: entries vanish with
# the connection object.
_INFO: 'weakref.WeakKeyDictionary[sqlite3.Connection, dict]' = weakref.WeakKeyDictionary()


class _RoConnection(sqlite3.Connection):
    """sqlite3.Connection subclass so it can be weakly referenced and carry cleanup."""

    _tmpdir: str | None = None

    def close(self) -> None:  # noqa: D401
        try:
            super().close()
        finally:
            if self._tmpdir:
                shutil.rmtree(self._tmpdir, ignore_errors=True)
                self._tmpdir = None


def _ro_uri(path: pathlib.Path, immutable: bool = False) -> str:
    return path.resolve().as_uri() + ('?mode=ro&immutable=1' if immutable else '?mode=ro')


def is_wal_database(path) -> bool:
    """True if the SQLite header marks the file as WAL mode (read/write versions == 2)."""
    with open(path, 'rb') as f:
        head = f.read(20)
    return len(head) == 20 and head[:16] == b'SQLite format 3\x00' and head[18] == 2 and head[19] == 2


def _connect_uri(path: pathlib.Path, immutable: bool = False) -> _RoConnection:
    con = sqlite3.connect(_ro_uri(path, immutable), uri=True, factory=_RoConnection)
    try:
        con.execute('PRAGMA query_only = ON')
        # Touch the schema: some failures only show up on the first read, not at connect().
        con.execute('SELECT count(*) FROM sqlite_master').fetchone()
    except Exception:
        con.close()
        raise
    return con


def open_ro(path, allow_copy: bool = True) -> sqlite3.Connection:
    """Open ``path`` read-only. Falls back to a temporary copy if in-place opening fails.

    Raises FileNotFoundError if the file does not exist (sqlite would otherwise create it
    in rw modes; in ro mode it raises a less helpful error).
    """
    path = pathlib.Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    wal = path.with_name(path.name + '-wal')
    wal_mode = is_wal_database(path)
    pending_wal = wal_mode and wal.is_file() and wal.stat().st_size > 0
    first_error: Exception | str
    if pending_wal:
        first_error = 'non-empty -wal file (uncommitted pages)'
        if not allow_copy:
            raise ReadOnlyOpenError(f'{path}: {first_error}; copy needed')
    else:
        try:
            con = _connect_uri(path, immutable=wal_mode)
            _INFO[con] = dict(path=str(path), copied=False, tmpdir=None, immutable=wal_mode)
            return con
        except sqlite3.OperationalError as exc:
            if not allow_copy:
                raise ReadOnlyOpenError(f'{path}: {exc}') from exc
            first_error = exc
    tmpdir = tempfile.mkdtemp(prefix='ro_db_')
    try:
        dst = pathlib.Path(tmpdir) / path.name
        shutil.copy2(path, dst)
        for suffix in ('-wal', '-journal'):
            side = path.with_name(path.name + suffix)
            if side.is_file():
                shutil.copy2(side, dst.with_name(dst.name + suffix))
        # The copy may be in WAL mode: open it rw once (it is our private copy) to
        # checkpoint, then reopen read-only.
        tmp = sqlite3.connect(str(dst))
        try:
            tmp.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            tmp.execute('PRAGMA journal_mode = DELETE')
        finally:
            tmp.close()
        con = _connect_uri(dst)
    except Exception as exc:  # pragma: no cover - only on broken files
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise ReadOnlyOpenError(f'{path}: in-place failed ({first_error}); copy failed ({exc})') from exc
    con._tmpdir = tmpdir
    _INFO[con] = dict(path=str(path), copied=True, tmpdir=tmpdir, immutable=False)
    return con


def connection_info(con: sqlite3.Connection) -> dict:
    """Which file a connection reads and whether it is a temporary copy."""
    return dict(_INFO.get(con, {}))


@contextlib.contextmanager
def ro_connect(path, allow_copy: bool = True):
    """Context manager around ``open_ro`` that always closes (and removes a temp copy)."""
    con = open_ro(path, allow_copy=allow_copy)
    try:
        yield con
    finally:
        con.close()
