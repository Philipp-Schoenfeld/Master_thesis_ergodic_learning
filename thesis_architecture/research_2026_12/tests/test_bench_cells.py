"""CPU checks for benchmark reporting and failed-run isolation."""

import csv
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_cells as bench


class BenchmarkTests(unittest.TestCase):
    def test_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cell.csv"
            writer = bench._RowWriter(path, "cpu")
            try:
                writer.add("test", "variant", [3, 1, 2], 0)
            finally:
                writer.close()
            with path.open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(float(row["seconds"]), 2)
            self.assertEqual(int(row["n_repeats"]), 3)

    def test_timeout_preserves_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp) / "bench_cells.csv"
            summary.write_text("existing")
            args = Namespace(out_root=tmp, device="cpu", cells=list(bench.CELL_LIMITS),
                             models=["dit630"], n_rounds=4, quick=False)
            with patch.object(bench, "_environment", return_value={"disk_free_gb": {}}), \
                 patch.object(bench.subprocess, "run",
                              side_effect=bench.subprocess.TimeoutExpired("child", 1)):
                self.assertEqual(bench.run_parent(args), 1)
            self.assertEqual(summary.read_text(), "existing")
            report, = Path(tmp).glob("run_*/bench_cells.csv")
            with report.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), len(args.cells))
            self.assertTrue(all(r["status"].startswith("timeout") for r in rows))
