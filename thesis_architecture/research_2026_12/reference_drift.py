"""E2.0b R* drift check: longer Adam restarts against the frozen best-known reference.

Wraps build_reference.py without editing it (that file is part of the fingerprint of
running E2 chains). Adds two explicit, fingerprinted options to the reference parser:
``--iterations`` (Adam iterations per restart) and ``--restarts`` (8 or 16; 16 equals
``--stability``). Restart i uses the same init and RNG stream as restart i of the frozen
runs, so 8 restarts here are the first 8 restarts of the 16 x 3000 reference.

After the run, ``drift.csv`` pairs every (shape, seed, objective) with the frozen reference
(same start, same target hash) and reports gain = 1 - R_new / R_frozen (positive: the longer
run found a better minimum). ``drift_summary.csv`` gives the median per metric and flags a
finding if the median gain exceeds 5 %. Run from the repository root, e.g.

    .venv/Scripts/python.exe thesis_architecture/research_2026_12/reference_drift.py \
        --exp_id e2_0b_drift6000_val --iterations 6000 --restarts 8 \
        --shapes A,digit_5,rand_ana_poly_10,rand_ana_poly_complex_30,rand_gmm_complex_30 \
        --seeds 0,1,2 --compare_to e2_0_ref3000_val --max_minutes 180
"""
import csv
import json
import re
import statistics
import sys
from pathlib import Path

import build_reference as br
import run_prior_quality as rq

ESCALATE = .05
_ORIGINAL_PARSE = rq.parse
_ORIGINAL_CODE_FILES = rq.blind.code_files


def _pop(argv, flag, default):
    """Remove ``flag value`` from argv; return the value (or the default)."""
    if flag not in argv:
        return default
    i = argv.index(flag)
    if i + 1 >= len(argv):
        raise SystemExit(f"{flag} needs a value")
    value = argv[i + 1]
    del argv[i:i + 2]
    return value


def parse(mode):
    argv = sys.argv
    if "-h" in argv or "--help" in argv:
        print("reference_drift options: --iterations N (Adam iterations per restart, required), "
              "--restarts {8,16} (default 8), --compare_to RUN_ID (frozen reference run to pair "
              "with; writes drift.csv and drift_summary.csv)\n")
    iterations = int(_pop(argv, "--iterations", "0"))
    restarts = int(_pop(argv, "--restarts", "8"))
    compare_to = _pop(argv, "--compare_to", None)
    a = _ORIGINAL_PARSE(mode)
    if mode != "reference":
        raise SystemExit("reference_drift only wraps the reference mode")
    if iterations < 1 or restarts not in (8, 16):
        raise SystemExit("--iterations must be positive and --restarts 8 or 16")
    if a.stability or a.reference_id:
        raise SystemExit("Use --restarts 16 instead of --stability; pair via --compare_to")
    if compare_to is not None and not re.fullmatch(r"[a-zA-Z0-9_-]+", compare_to):
        raise SystemExit("Invalid --compare_to")
    # Both values enter the fingerprint through vars(a); budgets drive the solver.
    a.stability = restarts == 16
    a.budgets = [iterations]
    a.iterations, a.restarts, a.compare_to = iterations, restarts, compare_to
    return a


def code_files():
    files = _ORIGINAL_CODE_FILES()
    files["reference_drift.py"] = Path(__file__).resolve()
    return files


def drift(new_rows, ref_rows, new_targets, ref_targets):
    """Pair best-known rows by (shape, seed, objective); refuse unpaired starts or targets."""
    ref = {(r["shape"], int(r["seed"]), r["objective"]): r for r in ref_rows}
    for row in new_rows:
        key = (row["shape"], int(row["seed"]), row["objective"])
        if key not in ref:
            raise ValueError(f"No frozen reference for {key}")
        old = ref[key]
        if new_targets[row["shape"]] != ref_targets[row["shape"]]:
            raise ValueError(f"Target density differs for {row['shape']}")
        if (float(row["start_x"]), float(row["start_y"])) != (float(old["start_x"]), float(old["start_y"])):
            raise ValueError(f"Start differs for {key}")
        new_r = None if row["R_frozen"] in (None, "") else float(row["R_frozen"])
        old_r = None if old["R_frozen"] in (None, "") else float(old["R_frozen"])
        yield dict(shape=key[0], seed=key[1], objective=key[2],
                   R_new=new_r, restarts_new=int(row["restarts"]), iterations_new=int(row["iterations"]),
                   R_frozen=old_r, restarts_frozen=int(old["restarts"]), iterations_frozen=int(old["iterations"]),
                   gain=None if new_r is None or old_r is None else 1 - new_r/old_r,
                   new_beats_frozen=None if new_r is None or old_r is None else new_r < old_r,
                   init_new=row["init"], init_frozen=old["init"])


def summary(rows):
    for metric in ("E_param", "E_arclen"):
        gains = [r["gain"] for r in rows if r["objective"] == metric and r["gain"] is not None]
        median = statistics.median(gains) if gains else None
        yield dict(metric=metric, pairs=len(gains),
                   median_gain=median, min_gain=min(gains) if gains else None,
                   max_gain=max(gains) if gains else None,
                   new_better=sum(g > 0 for g in gains),
                   escalate=median > ESCALATE if median is not None else None)


def _read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    rq.parse, rq.blind.code_files = parse, code_files
    try:
        folder, data = rq.run("reference", br.reference)
    finally:
        rq.parse, rq.blind.code_files = _ORIGINAL_PARSE, _ORIGINAL_CODE_FILES
    best = list(br.minima(data))
    rq.write_csv(folder/"best_known.csv", best)
    status = json.loads((folder/"status.json").read_text())
    config = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))["identity"]["config"]
    if not config.get("compare_to") or status["total_cells"] != status["complete_cells"]:
        return folder
    other = rq.blind.DEFAULT_OUT_ROOT / config["compare_to"]
    ref_config = json.loads((other/"manifest.json").read_text(encoding="utf-8"))["identity"]["config"]
    if ref_config["mode"] != "reference" or any(ref_config[k] != config[k] for k in
            ("smoke", "shape_set", "obstacles", "grid", "beta")):
        raise ValueError("Incompatible reference protocol")
    rows = list(drift(_read(folder/"best_known.csv"), _read(other/"best_known.csv"),
                      config["targets"], ref_config["targets"]))
    rq.write_csv(folder/"drift.csv", rows)
    rq.write_csv(folder/"drift_summary.csv", list(summary(rows)))
    for row in summary(rows):
        print(row, flush=True)
    return folder


if __name__ == "__main__":
    main()
