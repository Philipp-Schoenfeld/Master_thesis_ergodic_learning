"""Run the repository test files, each in its own process from its own directory.

Many test files in this repo are scripts that set up ``sys.path`` themselves, and the
2D and 3D ``obstacles`` modules collide when several files share one pytest process
(see Kontext/2026-12-19_autonome_forschung/04_cleanup_log.md, findings F4/F5). This
runner therefore starts every file separately with the file's directory as the working
directory, either through pytest or natively (``python test_x.py``), and prints a
Markdown summary table.

Example:
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/run_all_tests.py --only fast
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TA = REPO / "thesis_architecture"

PYTEST_FLAGS = ["-p", "no:cacheprovider", "-p", "no:dash", "-q"]

# (path relative to thesis_architecture, mode, group, known pre-existing issue or "")
# mode: "pytest" = python -m pytest <file> from the file's directory;
#       "native" = python <file> from the file's directory (script-style tests whose
#                  test functions take positional parameters such as tmp/base/device).
#       "functions" = import the file and call every test_* function in source order,
#                  each in try/except, passing one shared temp dir to functions with a
#                  single `tmp` parameter; a failure does not hide the later checks.
# group: "fast" (< ~1 min each), "slow" (minutes, GPU or real checkpoints).
MANIFEST = [
    ("exploration/common/test_adam_svgd.py", "pytest", "slow", ""),
    ("exploration/common/test_sun_sinkhorn.py", "pytest", "slow", ""),
    ("exploration/common/test_tsvec_svgd.py", "pytest", "slow", ""),
    ("evaluation_full_matrix/test_mission_eval.py", "functions", "slow",
     "F1/F2/F3: test_solvers, test_sun_solver, test_plots fail (pre-existing)"),
    ("evaluation_full_matrix/test_plane3d.py", "pytest", "fast", ""),
    ("evaluation_full_matrix/test_plane_obstacles.py", "pytest", "fast", ""),
    ("evaluation_full_matrix/test_surface3d.py", "pytest", "fast", ""),
    ("evaluation_full_matrix/test_smoothness_comparison.py", "pytest", "fast", ""),
    ("evaluation_full_matrix/test_smoothness_comparison_v2.py", "pytest", "slow", ""),
    ("evaluation_full_matrix/test_svgd_convergence.py", "pytest", "fast", ""),
    ("evaluation_full_matrix/test_svgd_inference.py", "native", "fast", ""),
    ("evaluation_full_matrix/test_workspace_obstacles.py", "pytest", "slow", ""),
    ("evaluation_full_matrix/phase01_multisolver/test_phase01_multisolver.py", "pytest", "fast", ""),
    ("evaluation_full_matrix/stageA_model_probes/test_db_quality_probe.py", "pytest", "fast", ""),
    ("evaluation_full_matrix/stageA_model_probes/test_stageA_probes.py", "pytest", "fast", ""),
    ("teacher_study/test_teacher_study.py", "pytest", "fast", ""),
    ("exploration_optimierung/policy/test_policy.py", "pytest", "fast", ""),
    ("exploration_optimierung/test_smoke.py", "native", "slow", ""),
    ("exploration/test_exploration.py", "pytest", "slow", ""),
    # exploration/test_mujoco_tex_isolated.py is excluded: a MuJoCo GUI shim, not a test.
    # thesis_architecture/test_ias_logo_pipeline.py is excluded: an experiment script.
    ("exploration_3d/test_obstacle3d.py", "native", "fast", ""),
    ("ergodic_validation/test_ergodicity_metrics.py", "pytest", "fast", ""),
    ("solver_init_study/test_solver_init_study.py", "pytest", "fast", ""),
    ("test_compare_svgd_variants.py", "pytest", "fast", ""),
    ("test_dichte_dedup.py", "native", "fast", ""),
    ("test_ergodic_energy_port.py", "native", "fast", ""),
    ("test_length_freqs.py", "native", "fast", ""),
    ("test_obstacle_grad.py", "native", "fast", ""),
    ("test_sinkhorn_metric.py", "native", "fast", ""),
    ("test_solver_unroll.py", "pytest", "fast", ""),
    ("test_svgd_iters_reward.py", "pytest", "fast", ""),
    ("research_2026_12/tests/test_bench_cells.py", "pytest", "fast", ""),
    ("research_2026_12/tests/test_inventory_archive_dbs.py", "pytest", "fast", ""),
    ("research_2026_12/tests/test_run_all_tests.py", "pytest", "fast", ""),
    ("research_2026_12/tests/test_research_lib_io.py", "pytest", "fast", ""),
    ("research_2026_12/tests/test_research_lib_metrics.py", "pytest", "fast", ""),
    ("research_2026_12/tests/test_replay_belief_metrics.py", "pytest", "fast", ""),
    ("research_2026_12/tests/test_blind_missions.py", "pytest", "fast", ""),
]


# Exact sets of functions known to fail before 2026-12-19 (04_cleanup_log.md section 4).
# A "functions"-mode file counts as "known-fail" only if exactly these fail.
KNOWN_FAILS = {
    "evaluation_full_matrix/test_mission_eval.py": {"test_solvers", "test_sun_solver", "test_plots"},
}

_FUNCTIONS_DRIVER = r"""
import importlib, inspect, sys, tempfile, traceback
sys.path.insert(0, '.')
mod = importlib.import_module(sys.argv[1])
funcs = [f for n, f in vars(mod).items() if n.startswith('test_') and inspect.isfunction(f)
         and f.__module__ == mod.__name__]
funcs.sort(key=lambda f: f.__code__.co_firstlineno)
n_ok, failed = 0, []
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    for f in funcs:
        params = list(inspect.signature(f).parameters)
        if params not in ([], ['tmp']):
            print('SKIPPED', f.__name__, params, flush=True)
            continue
        try:
            f(tmp) if params else f()
            n_ok += 1
            print('PASSED', f.__name__, flush=True)
        except BaseException as exc:
            failed.append(f.__name__)
            print('FAILED', f.__name__, type(exc).__name__, str(exc)[:200], flush=True)
            traceback.print_exc()
print(f'{n_ok} passed, {len(failed)} failed: {" ".join(failed)}', flush=True)
sys.exit(1 if failed else 0)
"""


def build_command(path, mode, python):
    """Return (argv, cwd) for one test file."""
    full = TA / path
    if mode == "pytest":
        return [python, "-m", "pytest", *PYTEST_FLAGS, full.name], full.parent
    if mode == "native":
        return [python, full.name], full.parent
    if mode == "functions":
        return [python, "-c", _FUNCTIONS_DRIVER, full.stem], full.parent
    raise ValueError(f"unknown mode {mode!r}")


def failed_functions(text):
    """Names reported as FAILED by the functions-mode driver."""
    return {ln.split()[1] for ln in text.splitlines()
            if ln.startswith("FAILED ") and len(ln.split()) > 1}


def classify(path, code, out, note):
    """ok / known-fail / FAIL for one file's result."""
    if code == 0:
        return "ok"
    known = KNOWN_FAILS.get(path)
    if known is not None:
        return "known-fail" if failed_functions(out) == known else "FAIL"
    return "known-fail" if note else "FAIL"


def last_summary_line(text):
    """Pick the most informative tail line (pytest summary or last non-empty line)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if any(k in ln for k in (" passed", " failed", " error", "no tests ran")):
            return ln
    return lines[-1] if lines else ""


def run_one(path, mode, python, timeout):
    argv, cwd = build_command(path, mode, python)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
        code, out = proc.returncode, proc.stdout + "\n" + proc.stderr
    except subprocess.TimeoutExpired:
        code, out = "timeout", ""
    return code, time.perf_counter() - t0, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", choices=["all", "fast", "slow"], default="all",
                    help="run only one group of test files")
    ap.add_argument("--match", default="", help="substring filter on the file path")
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds per file")
    ap.add_argument("--python", default=sys.executable, help="interpreter to use")
    ap.add_argument("--list", action="store_true", help="print the manifest and exit")
    ap.add_argument("--log_dir", default="", help="write full output per file here")
    args = ap.parse_args(argv)

    selected = [m for m in MANIFEST
                if (args.only == "all" or m[2] == args.only) and args.match in m[0]]
    missing = [m[0] for m in selected if not (TA / m[0]).is_file()]
    if missing:
        print("missing test files:", *missing, sep="\n  ")
        return 2
    if args.list:
        for path, mode, group, note in selected:
            print(f"{group:5s} {mode:7s} {path} {note}")
        return 0

    rows, n_bad = [], 0
    for path, mode, group, note in selected:
        code, secs, out = run_one(path, mode, args.python, args.timeout)
        if args.log_dir:
            log = Path(args.log_dir) / (path.replace("/", "__") + ".log")
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(out, encoding="utf-8")
        status = classify(path, code, out, note)
        n_bad += status == "FAIL"
        rows.append((path, mode, status, secs, last_summary_line(out)[:90], note))
        print(f"[{status:10s}] {secs:6.1f}s {path}", flush=True)

    print("\n| file | mode | status | s | tail | known issue |\n|---|---|---|---|---|---|")
    for path, mode, status, secs, tail, note in rows:
        tail = tail.replace("|", "/")
        print(f"| `{path}` | {mode} | {status} | {secs:.0f} | {tail} | {note} |")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
