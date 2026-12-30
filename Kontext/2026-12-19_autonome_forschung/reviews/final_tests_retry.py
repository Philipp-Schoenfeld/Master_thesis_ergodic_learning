"""Rerun test files that die with a native Windows crash until every single test has a result.

Each round runs the tests without a result in a fresh CPU process. A test that was running when the
process crashed is noted as a crash and tried again; an ordinary test failure is final and never retried.
Usage (repo root): .venv/Scripts/python.exe <this file> --out <csv> --max_minutes 9 test_w6.py [...]
"""
import argparse
import csv
import ctypes
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

TESTS = Path("thesis_architecture/research_2026_12/tests")
LINE = re.compile(r"^(\S+::.+?) (PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b")


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong) for n in ("phys", "free_phys", "commit", "free_commit", "virt", "free_virt", "ext")]


def free_commit_gib():
    s = MemoryStatus()
    s.length = ctypes.sizeof(s)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.free_commit / 2**30


def pytest_run(args, tmp, env, timeout):
    cmd = [sys.executable, "-X", "faulthandler=0", "-u", "-m", "pytest", "--no-header", "-p", "no:cacheprovider",
           "-p", "no:faulthandler", "--basetemp", str(Path(tmp) / "bt"), *args]
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", timeout=timeout)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as e:
        out = e.stdout or b""
        return None, out.decode(errors="replace") if isinstance(out, bytes) else out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_rounds", type=int, default=12)
    ap.add_argument("--max_minutes", type=float, default=9)
    ap.add_argument("--min_free_gib", type=float, default=5,
                    help="refuse to start below this free commit memory; exhausting it crashes other programs too")
    a = ap.parse_args()
    if free_commit_gib() < a.min_free_gib:
        print(f"only {free_commit_gib():.2f} GiB commit memory free, need {a.min_free_gib}; nothing run")
        return 3
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTORCH_NVML_BASED_CUDA_CHECK="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    end = time.time() + 60 * a.max_minutes
    rows, bad = [], 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for name in a.files:
            code, out = pytest_run(["--collect-only", "-q", (TESTS / name).as_posix()], tmp, env, 120)
            nodes = [s.strip() for s in out.splitlines() if "::" in s]
            result, crashes, rounds, codes = {}, Counter(), 0, []
            while len(result) < len(nodes) and rounds < a.max_rounds and time.time() < end:
                todo = [n for n in nodes if n not in result]
                code, out = pytest_run(["-v", *todo], tmp, env, max(10, end - time.time()))
                rounds += 1
                codes.append(code)
                for s in out.splitlines():
                    m = LINE.match(s)
                    if m and m.group(1) in nodes:
                        result[m.group(1)] = m.group(2)
                left = [n for n in todo if n not in result]
                if left and code not in (0, 1, None):
                    crashes[left[0]] += 1
            counts = Counter(result.get(n, "NO_RESULT") for n in nodes)
            ok = bool(nodes) and set(counts) <= {"PASSED", "SKIPPED"}
            bad += not ok
            print(f"{name}: {dict(counts)} rounds={rounds} exit_codes={codes} crashes={dict(crashes)}", flush=True)
            rows += [(n, result.get(n, "NO_RESULT"), crashes[n]) for n in nodes]
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows([("test", "result", "native_crashes_before_result"), *rows])
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
