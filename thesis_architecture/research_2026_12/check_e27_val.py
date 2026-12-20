"""Audit E2.7 seed-zero replication and extrapolate warm costs before confirmation."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import analyze_e27 as protocol
else:
    import analyze_e27 as protocol


def costs(choices):
    """Seconds from VAL medians, excluding loading, reference generation and I/O."""
    result = {}
    for solver in protocol.SOLVERS:
        c = choices[solver]
        arms = (c["baseline"], c["network"])
        times = np.array([[c["median_seconds"][m][str(k)] for k in protocol.BUDGETS]
                          for m in arms], float)
        if not np.all(np.isfinite(times) & (times > 0)):
            raise ValueError("Invalid VAL clock")
        result[solver] = dict(confirm_timing_seconds=75*4*float(times.sum()),
                              peak_100_seconds=36*3*float(times[:, protocol.BUDGETS.index(100)].sum()))
    return result


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def index(run, methods, fixed, targets, solvers, budgets):
    cells = {}
    stages = {("S0", "none", 0), ("S1", "none", 0)}
    stages.update(("S3", s, min(k, 600) if s == "sun" else k)
                  for s in solvers for k in budgets if k)
    for path in (run/"cells").glob("*.json"):
        rows = load(path)
        first = rows[0]
        key = first["shape"], first["method"]
        if first["seed"] or first["pool"] != 16 or key[1] not in methods:
            continue
        if key in cells:
            raise ValueError(f"Duplicate {key}")
        table = {}
        for r in rows:
            if (r["shape"], r["method"], r["seed"], r.get("start_seed"), r["layout"],
                    r["pool"], r["steps"]) != (*key, 0, fixed, "none", 16, 16):
                raise ValueError(f"Unexpected metadata in {path}")
            table[r["stage"], r["solver"], r["iterations"]] = r
        if set(table) != stages or len(table) != len(rows):
            raise ValueError(f"Incomplete or duplicated trajectory in {path}")
        cells[key] = table
    expected = set(itertools.product(targets, methods))
    if set(cells) != expected:
        raise ValueError(f"Unpaired cells: {expected ^ set(cells)}")
    return cells


def compare(original, fixed):
    differences = []
    for key, trace in sorted(original.items()):
        for stage, a in sorted(trace.items()):
            b = fixed[key][stage]
            fields = [k for k in ("start_x", "start_y", "winner", "feasible", "collision")
                      if a[k] != b[k]]
            for k in ("E_param", "E_arclen", "length", "start_error", "winner_xy"):
                x, y = np.asarray(a[k]), np.asarray(b[k])
                if x.shape != y.shape or not np.allclose(x, y, rtol=1e-5, atol=1e-8):
                    fields.append(k)
            if stage[0] == "S1" and a["candidates_cp"] != b["candidates_cp"]:
                fields.append("candidates_cp")
            if fields:
                differences.append(dict(cell=key, stage=stage, fields=fields))
    return differences


def audit(original, fixed, methods):
    manifests = [load(p/"manifest.json") for p in (original, fixed)]
    source, repeat = [m["identity"] for m in manifests]
    if source["code"] != repeat["code"]:
        raise ValueError("Runner code mismatch")
    for method in methods & set(protocol.NET):
        if (method not in repeat["checkpoints"]
                or source["checkpoints"].get(method) != repeat["checkpoints"][method]):
            raise ValueError(f"Checkpoint mismatch: {method}")
    a, b = [m["identity"]["config"] for m in manifests]
    ignored = {"exp_id", "methods", "fixed_start_seed", "pools", "seeds"}
    for k in (a.keys() | b.keys()) - ignored:
        if a.get(k) != b.get(k):
            raise ValueError(f"Configuration mismatch: {k}")
    if (a.get("fixed_start_seed") is not None or b.get("fixed_start_seed") != 0
            or set(b["methods"]) != methods or not methods <= set(a["methods"])
            or not a["targets"] or not methods):
        raise ValueError("Invalid comparison arms")
    for run in (original, fixed):
        status = load(run/"status.json")
        if status["complete_cells"] != status["total_cells"]:
            raise ValueError(f"Incomplete run {run}")
    args = a["targets"], a["solvers"], a["budgets"]
    left = index(original, methods, None, *args)
    right = index(fixed, methods, 0, *args)
    return dict(fingerprints=[m["fingerprint"] for m in manifests], pairs=len(left),
                rows=sum(map(len, left.values())), differences=compare(left, right))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Research report directory containing runs/")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    freeze = args.root/"e2_7/val_freeze.json"
    payload = freeze.read_bytes()
    frozen = json.loads(payload)
    for file, digest in frozen["sha256"].items():
        if hashlib.sha256(Path(file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed freeze source: {file}")
    choices = frozen["choices"]
    methods = {c[k] for c in choices.values() for k in ("baseline", "network")}
    runs = args.root/"runs"
    fixed = runs/"e2_7_fixed_val"
    cfg = load(fixed/"manifest.json")["identity"]["config"]
    if (len(cfg["targets"]) != 25 or cfg["shape_set"] != "VAL" or cfg["seeds"] != [0, 1, 2]
            or set(cfg["solvers"]) != set(protocol.SOLVERS) or not {100, 1000} <= set(cfg["budgets"])):
        raise ValueError("Incomplete VAL design")
    result = audit(runs/"e2_1_curves_val", fixed, methods)
    result.update(freeze_sha256=hashlib.sha256(payload).hexdigest(), estimates=costs(choices))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return int(bool(result["differences"]))


if __name__ == "__main__":
    raise SystemExit(main())
