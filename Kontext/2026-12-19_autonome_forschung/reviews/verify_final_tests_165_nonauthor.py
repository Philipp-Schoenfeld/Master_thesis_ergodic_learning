"""Non-author verification of commit 5a0a1714f (#165 final W8 tests and crash root-cause).

Pure standard library (zero PyTorch/JAX imports) so it runs safely alongside E1.7.
Checks:
1. Exact row counts, node completeness, and crash counts in final_tests_165_cli.csv (15/15),
   final_tests_165_backbones.csv (29/29), final_tests_165_cli_masked.csv (14 passed, 1 NO_RESULT
   with 5 native crashes), and final_tests_165_cli_masked.failures.log (5 x 0xC0000005 + 1 timeout).
2. Exact 1:1 node-set agreement with reviews/final_tests_retry.csv for both test files.
3. Static source check that test_w8_cli.py and test_w8_backbones.py never request CUDA (so
   --visible_gpu still executes purely on CPU without allocating VRAM).
4. Mocked unit tests for --visible_gpu in reviews/final_tests_retry.py (default masks GPU with
   CUDA_VISIBLE_DEVICES=-1; --visible_gpu removes CUDA_VISIBLE_DEVICES even if inherited from
   os.environ, while preserving single-thread OpenBLAS/OMP and NVML check variables).

Usage (repo root):
  .venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/verify_final_tests_165_nonauthor.py
"""
import csv
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
REVIEWS = ROOT / "reviews"
TESTS_DIR = REPO / "thesis_architecture" / "research_2026_12" / "tests"
RETRY_SCRIPT = REVIEWS / "final_tests_retry.py"


def _load_retry_module():
    spec = importlib.util.spec_from_file_location("final_tests_retry_165", RETRY_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def audit_csvs_and_log():
    cli_rows = _read_csv(REVIEWS / "final_tests_165_cli.csv")
    bb_rows = _read_csv(REVIEWS / "final_tests_165_backbones.csv")
    masked_rows = _read_csv(REVIEWS / "final_tests_165_cli_masked.csv")
    retry_rows = _read_csv(REVIEWS / "final_tests_retry.csv")

    assert len(cli_rows) == 15, f"expected 15 CLI tests, got {len(cli_rows)}"
    assert all(r["result"] == "PASSED" and r["native_crashes_before_result"] == "0" for r in cli_rows), cli_rows

    assert len(bb_rows) == 29, f"expected 29 backbone tests, got {len(bb_rows)}"
    assert all(r["result"] == "PASSED" and r["native_crashes_before_result"] == "0" for r in bb_rows), bb_rows

    assert len(masked_rows) == 15, f"expected 15 masked CLI rows, got {len(masked_rows)}"
    assert [r["test"] for r in masked_rows] == [r["test"] for r in cli_rows]
    masked_counts = Counter(r["result"] for r in masked_rows)
    assert masked_counts == Counter({"PASSED": 14, "NO_RESULT": 1}), masked_counts
    failed_row = [r for r in masked_rows if r["result"] != "PASSED"][0]
    assert failed_row["test"].endswith("::test_cli_resume_equals_uninterrupted_and_refuses_changed_config")
    assert failed_row["native_crashes_before_result"] == "5", failed_row

    # Cross-check node lists against earlier final_tests_retry.csv.
    retry_cli = [r["test"] for r in retry_rows if "test_w8_cli.py::" in r["test"]]
    retry_bb = [r["test"] for r in retry_rows if "test_w8_backbones.py::" in r["test"]]
    assert retry_cli == [r["test"] for r in cli_rows], "CLI test node mismatch vs final_tests_retry.csv"
    assert retry_bb == [r["test"] for r in bb_rows], "Backbone test node mismatch vs final_tests_retry.csv"

    # Audit the failure log for the masked run: 5 x 0xC0000005 (3221225477) + 1 x timeout (None).
    log_text = (REVIEWS / "final_tests_165_cli_masked.failures.log").read_text(encoding="utf-8")
    headers = re.findall(r"^=== test_w8_cli\.py round=(\d+) exit=(\S+) ===$", log_text, flags=re.M)
    assert headers == [
        ("1", "3221225477"),
        ("2", "3221225477"),
        ("3", "3221225477"),
        ("4", "3221225477"),
        ("5", "3221225477"),
        ("6", "None"),
    ], headers
    assert int("3221225477") == 0xC0000005

    print("CSV_LOG_AUDIT_OK: cli=15/15 (0 crashes), backbones=29/29 (0 crashes), "
          "masked=14/15 + 1 NO_RESULT (5 x 0xC0000005 + round 6 timeout)")


def audit_cpu_only_tests():
    for fname in ("test_w8_cli.py", "test_w8_backbones.py"):
        src = (TESTS_DIR / fname).read_text(encoding="utf-8")
        assert not re.search(r"""['"]cuda['"]""", src, flags=re.I), f"{fname} references 'cuda'"
        assert "torch.cuda" not in src, f"{fname} calls torch.cuda directly"
    print("CPU_ONLY_STATIC_OK: test_w8_cli.py and test_w8_backbones.py contain no CUDA device calls")


def test_visible_gpu_flag():
    # 1. --help exposes --visible_gpu.
    r = subprocess.run([sys.executable, str(RETRY_SCRIPT), "--help"], capture_output=True, text=True, check=True)
    assert "--visible_gpu" in r.stdout, r.stdout

    mod = _load_retry_module()

    # 2. Default keeps CUDA_VISIBLE_DEVICES=-1; --visible_gpu removes it even if inherited.
    for visible, inherited, expected_cuda in (
        (False, None, "-1"),
        (False, "0", "-1"),
        (True, "-1", None),
        (True, "0", None),
    ):
        seen_envs = []

        def fake_pytest(args, _tmp, env, _timeout):
            seen_envs.append(dict(env))
            if args[0] == "--collect-only":
                return 0, "t.py::t1\n", ""
            return 0, "t.py::t1 PASSED [100%]\n", ""

        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "out.csv"
            base_env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
            if inherited is not None:
                base_env["CUDA_VISIBLE_DEVICES"] = inherited
            argv = ["--out", str(out_csv), "t.py"]
            if visible:
                argv.insert(0, "--visible_gpu")
            with mock.patch.dict(os.environ, base_env, clear=True), \
                 mock.patch.object(mod, "free_commit_gib", return_value=10.0), \
                 mock.patch.object(mod, "pytest_run", side_effect=fake_pytest):
                rc = mod.main(argv)
            assert rc == 0, rc
            assert len(seen_envs) == 2
            for e in seen_envs:
                assert e.get("CUDA_VISIBLE_DEVICES") == expected_cuda, (visible, inherited, e.get("CUDA_VISIBLE_DEVICES"))
                assert e.get("PYTORCH_NVML_BASED_CUDA_CHECK") == "1"
                assert e.get("OPENBLAS_NUM_THREADS") == "1"
                assert e.get("OMP_NUM_THREADS") == "1"

    print("VISIBLE_GPU_TESTS_OK: default and --visible_gpu env handling verified across 4 cases")


if __name__ == "__main__":
    audit_csvs_and_log()
    audit_cpu_only_tests()
    test_visible_gpu_flag()
