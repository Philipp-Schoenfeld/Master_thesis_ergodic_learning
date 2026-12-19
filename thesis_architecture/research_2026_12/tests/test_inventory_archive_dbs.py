"""Tests for the read-only archive inventory helpers.

Written with unittest so they run both under pytest and with plain
``python -m unittest`` (the repo venv currently has no pytest installed).
"""
import pathlib
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from inventory_archive_dbs import describe, open_ro  # noqa: E402


def _make_db(path: pathlib.Path) -> None:
    con = sqlite3.connect(path)
    con.execute('CREATE TABLE rounds (run_id INT, mu BLOB, sd BLOB, segment BLOB)')
    con.execute("INSERT INTO rounds VALUES (1, x'00', x'00', x'00')")
    con.commit()
    con.close()


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = pathlib.Path(self._tmp.name) / 'archive.db'
        _make_db(self.db)

    def tearDown(self):
        self._tmp.cleanup()

    def test_open_ro_rejects_writes_and_leaves_file_unchanged(self):
        before = self.db.read_bytes()
        con = open_ro(self.db)
        with self.assertRaises(sqlite3.OperationalError):
            con.execute('INSERT INTO rounds VALUES (2, NULL, NULL, NULL)')
        con.close()
        self.assertEqual(self.db.read_bytes(), before)
        self.assertFalse(self.db.with_name('archive.db-wal').exists())

    def test_describe_flags_belief_and_observation_columns(self):
        row = describe(self.db)
        self.assertIn('rounds(1)', row['tables'])
        self.assertIn('rounds.mu', row['belief_cols'])
        self.assertIn('rounds.sd', row['belief_cols'])
        self.assertIn('rounds.segment', row['obs_cols'])


if __name__ == '__main__':
    unittest.main()
