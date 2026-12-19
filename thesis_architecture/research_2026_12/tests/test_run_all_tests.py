"""Checks for the per-file test runner (manifest validity, commands, summary parsing)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_all_tests as rat


class RunAllTestsTests(unittest.TestCase):
    def test_manifest_files_exist_and_are_unique(self):
        paths = [m[0] for m in rat.MANIFEST]
        self.assertEqual(len(paths), len(set(paths)))
        for path, mode, group, _ in rat.MANIFEST:
            self.assertTrue((rat.TA / path).is_file(), path)
            self.assertIn(mode, ("pytest", "native", "functions"))
            self.assertIn(group, ("fast", "slow"))

    def test_archived_debug_scripts_not_in_manifest(self):
        self.assertFalse(any("ergodic_dataset_generator" in m[0] for m in rat.MANIFEST))

    def test_build_command_runs_from_file_directory(self):
        argv, cwd = rat.build_command("test_dichte_dedup.py", "pytest", "py")
        self.assertEqual(cwd, rat.TA)
        self.assertEqual(argv[:3], ["py", "-m", "pytest"])
        self.assertIn("no:cacheprovider", argv)
        self.assertEqual(argv[-1], "test_dichte_dedup.py")
        argv, cwd = rat.build_command("exploration_3d/test_obstacle3d.py", "native", "py")
        self.assertEqual(argv, ["py", "test_obstacle3d.py"])
        self.assertEqual(cwd, rat.TA / "exploration_3d")
        with self.assertRaises(ValueError):
            rat.build_command("test_dichte_dedup.py", "bogus", "py")

    def test_last_summary_line(self):
        out = "collected 3 items\n...\n3 passed in 0.1s\n\nwarning tail\n"
        self.assertEqual(rat.last_summary_line(out), "3 passed in 0.1s")
        self.assertEqual(rat.last_summary_line("a\nALL OK\n"), "ALL OK")
        self.assertEqual(rat.last_summary_line(""), "")

    def test_functions_mode_runs_every_function(self):
        import subprocess
        import tempfile
        src = ("def test_a():\n    pass\n"
               "def test_b(tmp):\n    raise AssertionError('boom')\n"
               "def test_c(tmp):\n    open(tmp + '/x', 'w').close()\n"
               "def test_d(a, b):\n    pass\n")
        with tempfile.TemporaryDirectory() as d:
            Path(d, "test_dummy.py").write_text(src)
            argv, _ = rat.build_command("test_dichte_dedup.py", "functions", sys.executable)
            argv[-1] = "test_dummy"
            proc = subprocess.run(argv, cwd=d, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(rat.failed_functions(proc.stdout), {"test_b"})
        self.assertIn("2 passed, 1 failed", proc.stdout)
        self.assertIn("SKIPPED test_d", proc.stdout)

    def test_classify_requires_exact_known_failures(self):
        path = "evaluation_full_matrix/test_mission_eval.py"
        known = "".join(f"FAILED {n} X\n" for n in sorted(rat.KNOWN_FAILS[path]))
        self.assertEqual(rat.classify(path, 0, "", "note"), "ok")
        self.assertEqual(rat.classify(path, 1, known, "note"), "known-fail")
        self.assertEqual(rat.classify(path, 1, known + "FAILED test_db X\n", "note"), "FAIL")
        self.assertEqual(rat.classify("other.py", 1, "", ""), "FAIL")

    def test_list_mode_returns_zero(self):
        self.assertEqual(rat.main(["--list", "--match", "research_2026_12"]), 0)


if __name__ == "__main__":
    unittest.main()
