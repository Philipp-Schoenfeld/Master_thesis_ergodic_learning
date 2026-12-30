"""Non-author verification of commit 178130ae3 (#144 test-run additions and final_tests_retry.py).

Pure standard library (zero PyTorch/JAX imports) so it runs safely while commit memory is tight.
Checks:
1. Forensic reconciliation of all 94 test files across final_tests_summary.txt, final_tests.log,
   and reviews/final_tests_retry.csv.
2. CLI --help and live memory-guard refusal (< 5 GiB) of reviews/final_tests_retry.py.
3. Mocked unit tests for the fixed reviews/final_tests_retry.py covering:
   - B1a: ordinary test failure logs stdout+stderr to --log and is never retried,
   - B1b: exit code 1 with no parsed node result logs output and breaks immediately,
   - B2: mid-run commit-memory drop stops before the next subprocess with exit code 3,
   - B3: expired time budget skips --collect-only on later files,
   - native crash (-1073741819) retries only uncompleted nodes and records crash counts.

Usage (repo root):
  .venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/verify_final_tests_144_nonauthor.py
"""
import csv
import importlib.util
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
TESTS_DIR = REPO / "thesis_architecture" / "research_2026_12" / "tests"
LOGS_DIR = ROOT / "runs" / "logs"
RETRY_SCRIPT = ROOT / "reviews" / "final_tests_retry.py"
RETRY_CSV = ROOT / "reviews" / "final_tests_retry.csv"


def load_retry_module():
    spec = importlib.util.spec_from_file_location("final_tests_retry", RETRY_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def audit_logs_and_csv():
    all_files = sorted(p.name for p in TESTS_DIR.glob("test_*.py"))
    assert len(all_files) == 94, f"expected 94 test files, got {len(all_files)}"

    summary_lines = (LOGS_DIR / "final_tests_summary.txt").read_text(encoding="utf-8-sig").splitlines()
    done30 = [line.split()[0] for line in summary_lines[:30] if " exit=0 " in line]
    assert len(done30) == 30, f"expected 30 initial exit=0 lines, got {len(done30)}"
    followup_lines = summary_lines[30:]
    assert any(l.startswith("test_w8_full_budget.py exit=0 31 passed") for l in followup_lines)
    bb_summary_dots = [l.split()[-1].count(".") for l in followup_lines if l.startswith("test_w8_backbones.py ")]
    assert bb_summary_dots == [24], f"unexpected summary dots for test_w8_backbones.py: {bb_summary_dots}"

    remaining = [f for f in all_files if f not in done30]
    assert len(remaining) == 64

    log_lines = (LOGS_DIR / "final_tests.log").read_text(encoding="utf-8", errors="replace").splitlines()
    blocks = []
    cur = []
    skip_tokens = ("In C:", "+ ", "CategoryInfo", "FullyQualifiedErrorId", "Zeichen:", "wurde verweigert")
    for lineno, line in enumerate(log_lines, 1):
        if line.startswith("Out-File :"):
            blocks.append((lineno, cur))
            cur = []
        elif any(tok in line for tok in skip_tokens):
            continue
        elif line.strip():
            cur.append((lineno, line))
    assert len(blocks) == 65, f"expected 65 Out-File denials (64 files + 1 footer), got {len(blocks)}"
    assert cur[-1][1].endswith("exit=1"), cur[-1]

    # Map the 4 native crashes in final_tests.log to the exact test files.
    crash_indices = [idx for idx, (_, pre) in enumerate(blocks, 1)
                     if any("Windows fatal exception: access violation" in l for _, l in pre)]
    assert crash_indices == [46, 50, 51, 56], f"unexpected crash block indices: {crash_indices}"
    crash_files = [remaining[i - 1] for i in crash_indices]
    assert crash_files == [
        "test_w6.py",
        "test_w8_backbones.py",
        "test_w8_cli.py",
        "test_w8_full_budget.py",
    ], crash_files

    # Verify the dot counts printed by final_tests.ps1 for each crashed file.
    dot_counts = {}
    for block_idx, fname in zip(crash_indices, crash_files):
        # Dots are written after the Out-File error of that file, so they appear before the next Out-File error.
        next_pre = blocks[block_idx][1]
        dot_lines = [l for _, l in next_pre if set(l) == {"."}]
        assert len(dot_lines) == 1, (fname, dot_lines)
        dot_counts[fname] = len(dot_lines[0])
    assert dot_counts == {
        "test_w6.py": 2,
        "test_w8_backbones.py": 26,
        "test_w8_cli.py": 14,
        "test_w8_full_budget.py": 14,
    }, dot_counts

    # Audit committed reviews/final_tests_retry.csv.
    with RETRY_CSV.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_file = {}
    for row in rows:
        fname = Path(row["test"].split("::")[0]).name
        by_file.setdefault(fname, Counter())[row["result"]] += 1
    assert by_file == {
        "test_w6.py": Counter({"PASSED": 14}),
        "test_w8_cli.py": Counter({"PASSED": 14, "NO_RESULT": 1}),
        "test_w8_backbones.py": Counter({"NO_RESULT": 29}),
    }, by_file

    print("AUDIT_OK:",
          "94 files = 30 initial summary + 60 clean in log + 4 crashed;",
          "recovered: test_w8_full_budget (31/31), test_w6 (14/14);",
          "open: 1 in test_w8_cli + 3 in test_w8_backbones (26/29 passed in log, 29 NO_RESULT in retry CSV)")


def test_retry_script():
    # 1. CLI --help check.
    r = subprocess.run([sys.executable, str(RETRY_SCRIPT), "--help"], capture_output=True, text=True, check=True)
    assert "--min_free_gib" in r.stdout and "--log" in r.stdout

    # 2. Live memory guard refuses when min_free_gib is higher than system memory.
    with tempfile.TemporaryDirectory() as tmp:
        out_csv = Path(tmp) / "refused.csv"
        r = subprocess.run(
            [sys.executable, str(RETRY_SCRIPT), "--out", str(out_csv), "--min_free_gib", "9999", "test_w8_cli.py"],
            capture_output=True, text=True,
        )
        assert r.returncode == 3, (r.returncode, r.stdout, r.stderr)
        assert not out_csv.exists()

    mod = load_retry_module()

    # 3. B1a + native crash recovery: crash on t2 is retried, ordinary FAILED on t3 is logged and never retried.
    with tempfile.TemporaryDirectory() as tmp:
        out_csv = Path(tmp) / "out.csv"
        log_path = Path(tmp) / "fail.log"
        calls = []

        def fake_pytest(args, _tmp, _env, _timeout):
            calls.append(args)
            if args[0] == "--collect-only":
                return 0, "t.py::t1\nt.py::t2\nt.py::t3\n", ""
            if len(calls) == 2:
                return -1073741819, "t.py::t1 PASSED [ 33%]\n", "Windows fatal exception: access violation\n"
            return 1, "t.py::t2 PASSED [ 50%]\nt.py::t3 FAILED [100%]\nAssertionError: boom\n", ""

        with mock.patch.object(mod, "free_commit_gib", return_value=10.0), \
             mock.patch.object(mod, "pytest_run", side_effect=fake_pytest):
            rc = mod.main(["--out", str(out_csv), "--log", str(log_path), "t.py"])
        assert rc == 1
        assert len(calls) == 3  # collect + crash round + final round (no retry of FAILED t3)
        with out_csv.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert rows == [
            {"test": "t.py::t1", "result": "PASSED", "native_crashes_before_result": "0"},
            {"test": "t.py::t2", "result": "PASSED", "native_crashes_before_result": "1"},
            {"test": "t.py::t3", "result": "FAILED", "native_crashes_before_result": "0"},
        ], rows
        log_text = log_path.read_text(encoding="utf-8")
        assert "AssertionError: boom" in log_text and "access violation" in log_text

    # 4. B1b: exit code 1 with zero parsed test results breaks instead of looping max_rounds.
    with tempfile.TemporaryDirectory() as tmp:
        out_csv = Path(tmp) / "out.csv"
        log_path = Path(tmp) / "fail.log"
        n_run = 0

        def fake_pytest(args, _tmp, _env, _timeout):
            nonlocal n_run
            if args[0] == "--collect-only":
                return 0, "t.py::t1\n", ""
            n_run += 1
            return 1, "INTERNALERROR or fixture crash without node line\n", "trace\n"

        with mock.patch.object(mod, "free_commit_gib", return_value=10.0), \
             mock.patch.object(mod, "pytest_run", side_effect=fake_pytest):
            rc = mod.main(["--out", str(out_csv), "--log", str(log_path), "--max_rounds", "5", "t.py"])
        assert rc == 1 and n_run == 1, (rc, n_run)
        assert "fixture crash without node line" in log_path.read_text(encoding="utf-8")

    # 5. B2: mid-run commit-memory drop stops before next round and exits with code 3.
    with tempfile.TemporaryDirectory() as tmp:
        out_csv = Path(tmp) / "out.csv"
        mem_seq = iter([8.0, 8.0, 8.0, 2.5])  # startup, collect, round 1 ok, round 2 low

        def fake_pytest(args, _tmp, _env, _timeout):
            if args[0] == "--collect-only":
                return 0, "t.py::t1\nt.py::t2\n", ""
            return -1073741819, "t.py::t1 PASSED [ 50%]\n", ""

        with mock.patch.object(mod, "free_commit_gib", side_effect=lambda: next(mem_seq)), \
             mock.patch.object(mod, "pytest_run", side_effect=fake_pytest):
            rc = mod.main(["--out", str(out_csv), "t.py"])
        assert rc == 3, rc
        with out_csv.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert rows[0]["result"] == "PASSED" and rows[1]["result"] == "NO_RESULT"

    # 6. B3: expired time budget skips --collect-only on later files.
    with tempfile.TemporaryDirectory() as tmp:
        out_csv = Path(tmp) / "out.csv"
        collected = []
        t_vals = iter([100.0, 100.0, 100.0, 100.0, 200.0, 200.0])  # end = 160.0

        def fake_pytest(args, _tmp, _env, _timeout):
            if args[0] == "--collect-only":
                collected.append(args[-1])
                return 0, "a.py::t1\n", ""
            return 0, "a.py::t1 PASSED [100%]\n", ""

        with mock.patch.object(mod, "free_commit_gib", return_value=10.0), \
             mock.patch.object(mod, "pytest_run", side_effect=fake_pytest), \
             mock.patch.object(mod.time, "time", side_effect=lambda: next(t_vals)):
            rc = mod.main(["--out", str(out_csv), "--max_minutes", "1", "a.py", "b.py"])
        assert rc == 1 and len(collected) == 1, (rc, collected)

    print("RETRY_TESTS_OK: all 6 stdlib checks passed")


if __name__ == "__main__":
    audit_logs_and_csv()
    test_retry_script()
