"""compress_archives: content stays identical, files possibly in use are left alone."""
import json
import os
import sqlite3
import sys
import time

import pytest

from research_2026_12 import compress_archives as ca

pytestmark = pytest.mark.skipif(sys.platform != 'win32', reason='NTFS compression')


def make_db(path, age_days=10):
    con = sqlite3.connect(path)
    con.execute('create table t (x text)')
    con.executemany('insert into t values (?)', [('abc' * 300,)] * 4000)
    con.commit()
    con.close()
    old = time.time() - age_days * 86400
    os.utime(path, (old, old))


def test_compress_keeps_content_and_is_idempotent(tmp_path):
    db, rep = tmp_path / 'a.db', tmp_path / 'r.jsonl'
    make_db(db)
    digest = ca.sha256(db)
    args = [str(tmp_path), '--min_mb', '1', '--report', str(rep)]
    assert ca.main(args) == 0 and ca.main(args) == 0
    rows = [json.loads(x) for x in rep.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]['disk_after'] < rows[0]['disk_before'] / 2
    assert ca.sha256(db) == digest == rows[0]['sha256']
    con = sqlite3.connect(f'file:{db.as_posix()}?mode=ro', uri=True)
    assert con.execute('select count(*) from t').fetchone() == (4000,)
    con.close()


def test_skips_files_that_may_be_in_use(tmp_path):
    make_db(tmp_path / 'new.db', age_days=0)
    make_db(tmp_path / 'wal.db')
    (tmp_path / 'wal.db-wal').write_bytes(b'x')
    assert ca.skip_reason(tmp_path / 'new.db', 1, 3) == 'recent'
    assert ca.skip_reason(tmp_path / 'wal.db', 1, 3) == 'sidecar'
