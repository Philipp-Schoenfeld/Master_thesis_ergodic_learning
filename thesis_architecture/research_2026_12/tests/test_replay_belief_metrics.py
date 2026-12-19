"""Tests for the read-only belief replay (W3-0r) and the ro_db journal-copy fallback."""
import csv
import os
import pathlib
import shutil
import sqlite3
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from research_2026_12 import belief_metrics as bm  # noqa: E402
from research_2026_12 import replay_belief_metrics as rbm  # noqa: E402
from research_2026_12 import ro_db  # noqa: E402


def _make_archive(path, g=8, res=12, n_rounds=3):
    """Minimal exploration_comparison-like DB: truths, runs, rounds with float16 mu/sd blobs."""
    rng = np.random.default_rng(0)
    truth = rng.random((res, res)).astype(np.float32)
    con = sqlite3.connect(str(path))
    con.execute('CREATE TABLE truths (shape TEXT PRIMARY KEY, res INTEGER, truth BLOB)')
    con.execute('CREATE TABLE runs (id INTEGER PRIMARY KEY, shape TEXT, kernel TEXT, method TEXT, '
                'variant INTEGER, seed INTEGER)')
    con.execute('CREATE TABLE rounds (run_id INTEGER, round INTEGER, mu BLOB, sd BLOB, segment BLOB, '
                'belief_rmse REAL, path_len REAL)')
    con.execute('INSERT INTO truths VALUES (?,?,?)', ('S', res, truth.tobytes()))
    con.execute("INSERT INTO runs VALUES (1, 'S', 'rbf', 'm', 0, 0)")
    t_g = rbm.resample_bilinear(truth.astype(np.float64), g)
    mus = []
    for r in range(n_rounds):
        mu = (t_g + rng.normal(0, 0.2, (g, g))).astype(np.float16)
        sd = np.full((g, g), 0.5 / (r + 1), dtype=np.float16)
        seg = np.array([[0.1 * r, 0.0], [0.1 * r + 0.3, 0.4]], dtype=np.float32)   # length 0.5
        con.execute('INSERT INTO rounds VALUES (1,?,?,?,?,?,?)',
                    (r, mu.tobytes(), sd.tobytes(), seg.tobytes(),
                     bm.belief_rmse(mu.astype(np.float64), t_g), 0.5 * (r + 1)))
        mus.append(mu.astype(np.float64))
    con.commit()
    con.close()
    return t_g, mus


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='replay_test_')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_replay_matches_direct_metrics_and_leaves_archive_untouched(self):
        db = pathlib.Path(self.tmp) / 'arch.db'
        t_g, mus = _make_archive(db)
        before = sorted(os.listdir(self.tmp)), db.stat().st_mtime_ns
        rows = rbm.replay(str(db), 'S')
        self.assertEqual(sorted(os.listdir(self.tmp)), before[0])
        self.assertEqual(db.stat().st_mtime_ns, before[1])
        self.assertEqual([r['round'] for r in rows], [0, 1, 2, 3])
        # Round 0 = zero-mean prior -> uniform belief; variance proxy = n_cells * prior_var.
        self.assertAlmostEqual(rows[0]['uncertainty_proxy'], 64.0)
        self.assertAlmostEqual(rows[0]['hellinger'], bm.hellinger(bm.normalize_density(t_g),
                                                                    bm.normalize_density(np.zeros((8, 8)))))
        for k, row in enumerate(rows[1:]):
            self.assertAlmostEqual(row['belief_rmse'], row['stored_belief_rmse'], places=6)
            self.assertAlmostEqual(row['hellinger'], bm.hellinger(bm.normalize_density(t_g),
                                                                    bm.normalize_density(mus[k])))
            prev = mus[k - 1] if k else np.zeros((8, 8))
            self.assertAlmostEqual(row['belief_change'], bm.belief_change(mus[k], prev))
            self.assertAlmostEqual(row['cum_len'], 0.5 * (k + 1), places=6)

    def test_cli_writes_csv(self):
        db = pathlib.Path(self.tmp) / 'arch.db'
        _make_archive(db)
        out = pathlib.Path(self.tmp) / 'out' / 'r.csv'
        self.assertEqual(rbm.main(['--db', str(db), '--out_csv', str(out)]), 0)
        with open(out, encoding='utf-8') as f:
            self.assertEqual(len(list(csv.DictReader(f))), 4)


class RoDbJournalTests(unittest.TestCase):
    def test_copy_fallback_takes_journal_along(self):
        tmp = tempfile.mkdtemp(prefix='ro_db_journal_')
        try:
            db = pathlib.Path(tmp) / 'a.db'
            con = sqlite3.connect(str(db))
            con.execute('CREATE TABLE t (x INTEGER)')
            con.execute('INSERT INTO t VALUES (1)')
            con.commit()
            con.close()
            journal = db.with_name(db.name + '-journal')
            journal.write_bytes(b'')   # stale, empty journal: must be copied along, never touched
            copied = []
            orig_connect, orig_copy = ro_db._connect_uri, ro_db.shutil.copy2

            def failing_in_place(p, immutable=False):
                if pathlib.Path(p).resolve() == db.resolve():
                    raise sqlite3.OperationalError('simulated in-place failure (hot journal)')
                return orig_connect(p, immutable)

            def recording_copy(src, dst):
                copied.append(pathlib.Path(src).name)
                return orig_copy(src, dst)

            ro_db._connect_uri, ro_db.shutil.copy2 = failing_in_place, recording_copy
            try:
                with ro_db.ro_connect(db) as c:
                    self.assertTrue(ro_db.connection_info(c)['copied'])
                    self.assertEqual(c.execute('SELECT x FROM t').fetchone()[0], 1)
            finally:
                ro_db._connect_uri, ro_db.shutil.copy2 = orig_connect, orig_copy
            self.assertIn('a.db-journal', copied)
            self.assertTrue(journal.is_file())
            self.assertEqual(journal.stat().st_size, 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
