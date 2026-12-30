"""Rerun test files that die with a native Windows crash until every single test has a result.

Each round runs the tests without a result in a fresh CPU process. A test that was running when the
process crashed is noted as a crash and tried again; an ordinary test failure is final, logged to
``--log`` (default: ``<out>.failures.log``), and never retried. Commit memory is checked before
every subprocess so an exhausted pagefile cannot crash unrelated programs.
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
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        out = e.stdout or b""
        err = e.stderr or b""
        out_s = out.decode(errors="replace") if isinstance(out, bytes) else out
        err_s = err.decode(errors="replace") if isinstance(err, bytes) else err
        return None, out_s, err_s


def _append_failure_log(log_path, header, stdout, stderr, max_lines=120):
    parts = [f"=== {header} ==="]
    if stdout:
        parts.append("\n".join(stdout.splitlines()[-max_lines:]))
    if stderr:
        parts.append("[stderr]\n" + "\n".join(stderr.splitlines()[-max_lines:]))
    with open(log_path, "a", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(parts) + "\n\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", default=None,
                    help="path for non-passing pytest output (default: <out>.failures.log)")
    ap.add_argument("--max_rounds", type=int, default=12)
    ap.add_argument("--max_minutes", type=float, default=9)
    ap.add_argument("--min_free_gib", type=float, default=5,
                    help="refuse to start or continue below this free commit memory")
    ap.add_argument("--visible_gpu", action="store_true",
                    help="do not set CUDA_VISIBLE_DEVICES=-1; on this Windows machine hiding the GPU triggers "
                         "0xC0000005 crashes in unloaded driver DLL nvdxgdmal64.dll (use only with explicit CPU tests)")
    a = ap.parse_args(argv)
    cur_free = free_commit_gib()
    if cur_free < a.min_free_gib:
        print(f"only {cur_free:.2f} GiB commit memory free, need {a.min_free_gib}; nothing run")
        return 3
    log_path = Path(a.log) if a.log else Path(f"{a.out}.failures.log")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTORCH_NVML_BASED_CUDA_CHECK="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if a.visible_gpu:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    end = time.time() + 60 * a.max_minutes
    rows, bad, low_mem = [], 0, False
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for name in a.files:
            if time.time() >= end:
                print(f"{name}: skipped (time budget exhausted)", flush=True)
                bad += 1
                continue
            cur_free = free_commit_gib()
            if cur_free < a.min_free_gib:
                print(f"{name}: stopped before collect ({cur_free:.2f} GiB < {a.min_free_gib})", flush=True)
                low_mem = True
                break
            code, out, err = pytest_run(["--collect-only", "-q", (TESTS / name).as_posix()], tmp, env,
                                        min(120, max(10, end - time.time())))
            nodes = [s.strip() for s in out.splitlines() if "::" in s]
            if code != 0 or not nodes:
                _append_failure_log(log_path, f"{name} collect exit={code}", out, err)
                print(f"{name}: collect failed exit={code} (logged to {log_path})", flush=True)
                bad += 1
                continue
            result, crashes, rounds, codes = {}, Counter(), 0, []
            while len(result) < len(nodes) and rounds < a.max_rounds and time.time() < end:
                cur_free = free_commit_gib()
                if cur_free < a.min_free_gib:
                    print(f"{name}: stopped before round {rounds + 1} ({cur_free:.2f} GiB < {a.min_free_gib})",
                          flush=True)
                    low_mem = True
                    break
                todo = [n for n in nodes if n not in result]
                before = len(result)
                code, out, err = pytest_run(["-v", *todo], tmp, env, max(10, end - time.time()))
                rounds += 1
                codes.append(code)
                for s in out.splitlines():
                    m = LINE.match(s)
                    if m and m.group(1) in nodes:
                        result[m.group(1)] = m.group(2)
                if code != 0:
                    _append_failure_log(log_path, f"{name} round={rounds} exit={code}", out, err)
                left = [n for n in todo if n not in result]
                if code in (1, 2, 3, 4, 5):
                    if len(result) == before:
                        break
                elif left and code not in (0, None):
                    crashes[left[0]] += 1
            counts = Counter(result.get(n, "NO_RESULT") for n in nodes)
            ok = bool(nodes) and set(counts) <= {"PASSED", "SKIPPED"}
            bad += not ok
            print(f"{name}: {dict(counts)} rounds={rounds} exit_codes={codes} crashes={dict(crashes)}", flush=True)
            rows += [(n, result.get(n, "NO_RESULT"), crashes[n]) for n in nodes]
            if low_mem:
                break
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows([("test", "result", "native_crashes_before_result"), *rows])
    if low_mem:
        return 3
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
