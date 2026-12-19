"""Tests for ro_db, fingerprint and rng_streams (W3-0)."""
import json
import os
import pathlib
import shutil
import sqlite3
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from research_2026_12 import fingerprint as fpm  # noqa: E402
from research_2026_12 import rng_streams as rs  # noqa: E402
from research_2026_12 import ro_db  # noqa: E402


def _make_db(path, wal=False):
    con = sqlite3.connect(path)
    if wal:
        con.execute('PRAGMA journal_mode=WAL')
    con.execute('CREATE TABLE t (x INT)')
    con.execute('INSERT INTO t VALUES (1)')
    con.commit()
    con.close()


class RoDbTests(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def _check_untouched(self, db, wal):
        _make_db(db, wal=wal)
        before_bytes, before_files = db.read_bytes(), sorted(os.listdir(self.dir))
        with ro_db.ro_connect(db) as con:
            self.assertEqual(con.execute('SELECT count(*) FROM t').fetchone()[0], 1)
            with self.assertRaises(sqlite3.OperationalError):
                con.execute('INSERT INTO t VALUES (2)')
            with self.assertRaises(sqlite3.OperationalError):
                con.execute('CREATE TABLE u (y INT)')
            self.assertEqual(sorted(os.listdir(self.dir)), before_files, 'side files created')
        self.assertEqual(db.read_bytes(), before_bytes)
        self.assertEqual(sorted(os.listdir(self.dir)), before_files)

    def test_rollback_journal_db_write_raises_and_no_side_files(self):
        self._check_untouched(self.dir / 'a.db', wal=False)

    def test_wal_db_write_raises_and_no_side_files(self):
        # Plain mode=ro would leave a.db-shm and a.db-wal here.
        self._check_untouched(self.dir / 'a.db', wal=True)

    def test_wal_db_with_pending_pages_is_read_via_copy(self):
        src_dir = self.dir / 'src'
        src_dir.mkdir()
        arch = self.dir / 'archive'
        arch.mkdir()
        db = src_dir / 'a.db'
        con = sqlite3.connect(db)
        con.execute('PRAGMA journal_mode=WAL')
        con.execute('PRAGMA wal_autocheckpoint=0')
        con.execute('CREATE TABLE t (x INT)')
        con.executemany('INSERT INTO t VALUES (?)', [(i,) for i in range(5)])
        con.commit()
        # Snapshot db + non-empty wal while the writer is open (as in the cluster shards).
        shutil.copy2(db, arch / 'a.db')
        shutil.copy2(src_dir / 'a.db-wal', arch / 'a.db-wal')
        con.close()
        target = arch / 'a.db'
        self.assertGreater((arch / 'a.db-wal').stat().st_size, 0)
        before = {p: (arch / p).read_bytes() for p in os.listdir(arch)}
        c = ro_db.open_ro(target)
        try:
            info = ro_db.connection_info(c)
            self.assertTrue(info['copied'])
            self.assertEqual(c.execute('SELECT count(*) FROM t').fetchone()[0], 5)
            with self.assertRaises(sqlite3.OperationalError):
                c.execute('INSERT INTO t VALUES (9)')
            tmpdir = info['tmpdir']
        finally:
            c.close()
        self.assertFalse(os.path.exists(tmpdir), 'temp copy not removed')
        self.assertEqual({p: (arch / p).read_bytes() for p in os.listdir(arch)}, before)
        with self.assertRaises(ro_db.ReadOnlyOpenError):
            ro_db.open_ro(target, allow_copy=False)

    def test_missing_file_is_not_created(self):
        with self.assertRaises(FileNotFoundError):
            ro_db.open_ro(self.dir / 'nope.db')
        self.assertFalse((self.dir / 'nope.db').exists())


class FingerprintTests(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp())
        self.ckpt = self.dir / 'model.pt'
        self.ckpt.write_bytes(b'weights-v1')
        self.cfg = dict(methods=['dit630+A25', 'lawn'], kernel='rbf', seeds=(0, 1, 2),
                        obs=dict(ds=5 / 64, sigma=0.05), d_max=60.0, n=np.int64(16))

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_canonical_json_is_order_independent(self):
        a = fpm.canonical_json(dict(b=1, a=[1, 2.5]))
        b = fpm.canonical_json(dict(a=(1, 2.5), b=1))
        self.assertEqual(a, b)

    def test_create_then_resume_same_config(self):
        run = self.dir / 'run'
        m1 = fpm.prepare_run_dir(run, self.cfg, checkpoints=[self.ckpt])
        m2 = fpm.prepare_run_dir(run, dict(self.cfg), checkpoints=[self.ckpt], resume=True)
        self.assertEqual(m1['fingerprint'], m2['fingerprint'])
        self.assertEqual(len(m2['resumes']), 1)
        self.assertIn('commit', m2['git'])

    def test_incompatible_resume_refused_before_any_write(self):
        run = self.dir / 'run'
        fpm.prepare_run_dir(run, self.cfg, checkpoints=[self.ckpt])
        before = (run / fpm.MANIFEST_NAME).read_bytes()
        changed = dict(self.cfg, obs=dict(ds=5 / 64, sigma=0.10))
        with self.assertRaises(fpm.IncompatibleResumeError) as ctx:
            fpm.prepare_run_dir(run, changed, checkpoints=[self.ckpt], resume=True)
        self.assertIn('config.obs.sigma', str(ctx.exception))
        self.assertEqual((run / fpm.MANIFEST_NAME).read_bytes(), before)
        self.assertEqual(os.listdir(run), [fpm.MANIFEST_NAME])

    def test_changed_checkpoint_content_refused(self):
        run = self.dir / 'run'
        fpm.prepare_run_dir(run, self.cfg, checkpoints=[self.ckpt])
        os.utime(self.ckpt, None)
        self.ckpt.write_bytes(b'weights-v2')
        with self.assertRaises(fpm.IncompatibleResumeError) as ctx:
            fpm.prepare_run_dir(run, self.cfg, checkpoints=[self.ckpt], resume=True)
        self.assertIn('checkpoints.model.pt', str(ctx.exception))

    def test_existing_run_without_resume_and_foreign_dir_refused(self):
        run = self.dir / 'run'
        fpm.prepare_run_dir(run, self.cfg)
        with self.assertRaises(fpm.RunDirExistsError):
            fpm.prepare_run_dir(run, self.cfg)
        foreign = self.dir / 'foreign'
        foreign.mkdir()
        (foreign / 'old.csv').write_text('x')
        with self.assertRaises(fpm.RunDirExistsError):
            fpm.prepare_run_dir(foreign, self.cfg)
        self.assertEqual(os.listdir(foreign), ['old.csv'])

    def test_manifest_contents(self):
        run = self.dir / 'run'
        fpm.prepare_run_dir(run, self.cfg, checkpoints={'dit630': self.ckpt},
                            code_files=[pathlib.Path(fpm.__file__)])
        man = json.loads((run / fpm.MANIFEST_NAME).read_text())
        self.assertEqual(man['identity']['config']['seeds'], [0, 1, 2])
        self.assertEqual(len(man['identity']['checkpoints']['dit630']), 64)
        self.assertIn('fingerprint.py', man['identity']['code'])
        self.assertEqual(man['fingerprint'], fpm.fingerprint_of(man['identity']))


def _planner_a(rng):
    """Toy planner: 30 points on a line (draws a few planner numbers)."""
    rng.normal(size=3)
    return np.stack([np.linspace(0.1, 0.9, 30), np.full(30, 0.5)], axis=1)


def _planner_b(rng):
    """Different planner, consumes many more planner draws, same layout."""
    rng.normal(size=10_000)
    return np.stack([np.linspace(0.1, 0.9, 30), np.full(30, 0.5)], axis=1)


class RngStreamTests(unittest.TestCase):
    def test_streams_are_distinct_and_deterministic(self):
        seeds = {s: rs.stream_seed('E1', 'A', 0, s) for s in rs.STREAMS}
        self.assertEqual(len(set(seeds.values())), len(rs.STREAMS))
        self.assertEqual(seeds['noise'], rs.stream_seed('E1', 'A', 0, 'noise'))
        self.assertNotEqual(seeds['noise'], rs.stream_seed('E1', 'A', 1, 'noise'))
        self.assertNotEqual(seeds['noise'], rs.stream_seed('E1', 'B', 0, 'noise'))
        with self.assertRaises(ValueError):
            rs.stream_seed('E1', 'A', 0, 'global')

    def test_identical_layouts_get_identical_noise_across_planners(self):
        truth = lambda xy: np.sin(3 * xy[:, 0]) * np.cos(2 * xy[:, 1])  # noqa: E731
        results = []
        for planner in (_planner_a, _planner_b):
            st = rs.RngStreams('E1', 'A', 0)
            noise = st.noise(sigma=0.05)
            obs_index = 0
            vals = []
            for _ in range(3):  # three rounds
                pts = planner(st.numpy('planner'))
                st.numpy('solver').normal(size=7 if planner is _planner_a else 500)
                vals.append(noise.measure(truth(pts), obs_index))
                obs_index += pts.shape[0]
            results.append(np.concatenate(vals))
        np.testing.assert_array_equal(results[0], results[1])

    def test_noise_is_order_and_batch_independent(self):
        a = rs.IndexedNoise(123, sigma=0.05)
        b = rs.IndexedNoise(123, sigma=0.05)
        full = a.values(0, 3000)
        parts = np.concatenate([b.values(2000, 1000), b.values(0, 1500), b.values(1500, 500)])
        np.testing.assert_array_equal(full, np.concatenate([parts[1000:2500], parts[2500:], parts[:1000]]))
        self.assertAlmostEqual(float(np.std(a.values(0, 20000) / 0.05)), 1.0, delta=0.03)

    def test_common_start_truth_independent_and_in_box(self):
        s1 = rs.common_start('E1', 'A', 0)
        s2 = rs.RngStreams('E1', 'A', 0).start()
        np.testing.assert_array_equal(s1, s2)
        pts = np.array([rs.common_start('E1', f'shape{i}', 0) for i in range(200)])
        self.assertTrue(np.all((pts >= 0.1) & (pts <= 0.9)))

    def test_torch_generator_matches_stream(self):
        import torch
        st = rs.RngStreams('E1', 'A', 0)
        x1 = torch.randn(4, generator=st.torch('planner'))
        x2 = torch.randn(4, generator=st.torch('planner'))
        self.assertTrue(torch.equal(x1, x2))


if __name__ == '__main__':
    unittest.main()
