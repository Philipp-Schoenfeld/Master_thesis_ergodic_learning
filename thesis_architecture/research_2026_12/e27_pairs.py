"""Exploratory paired diagnostics for frozen E2.7 arms, independent of timing."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analyze_e27 import density, sensitivity, SOLVERS


def flag(value):
    return {"": None, "True": True, "False": False, "1": True, "0": False}[value]


def events(rows):
    out = defaultdict(dict)
    groups = defaultdict(dict)
    for row in rows:
        shape, seed = row["shape"], int(row["seed"])
        if seed in groups[shape] or row["layout"] != "none" or row["pool"] != "16":
            raise ValueError("Duplicate or incompatible diagnostic cell")
        groups[shape][seed] = float(row["end_value"])
        key = shape, seed
        for field in row:
            if field.startswith(("fail_", "jerk_loss_", "invalid_")) or field == "any_missed_end":
                out[field][key] = flag(row[field])
        state = row["stagnation"]
        out["stagnated"][key] = (state == "stagnated" if state in
                                 {"passed", "improved", "stagnated"} else None)
        out["lost_pass"][key] = (None if out["fail_end_E_arclen_x2"][key] is None else
                                 bool(row["first_pass_E_arclen_x2"]) and out["fail_end_E_arclen_x2"][key])
    for shape, values in groups.items():
        out["sensitive"][shape, None] = sensitivity(values)
    return out


def summarize(base, net):
    units = defaultdict(list)
    counts = dict(rescue=0, regression=0, both_fail=0, both_pass=0)
    keys = sorted(base.keys() | net.keys())
    for key in keys:
        b, n = base.get(key), net.get(key)
        if b is None or n is None:
            continue
        units[density(key[0])].append((b, n))
        counts[("both_pass", "regression", "rescue", "both_fail")[2*int(b)+int(n)]] += 1
    result = dict(**counts, missing=len(keys)-sum(counts.values()), units=len(units))
    if units:
        b, n = np.array([np.mean(v, axis=0) for v in units.values()]).T
        delta = b-n
        result.update(base=b.mean(), net=n.mean(), reduction=delta.mean())
        if len(units) > 1:
            draws = np.random.default_rng(0).choice(delta, (10000, len(delta)))
            result["lo"], result["hi"] = np.quantile(draws.mean(1), [.025, .975])
    return result


def build(root, panel):
    choices = json.loads((root / "val_freeze.json").read_text())["choices"]
    with (root / f"{panel}_diag_cells.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for solver in SOLVERS:
        choice = choices[solver]
        arms = []
        for method in (choice["baseline"], choice["network"]):
            subset = [r for r in rows if r["solver"] == solver and r["method"] == method]
            keys = {(r["shape"], r["seed"]) for r in subset}
            if (len(keys) != 75 or len({s for s, _ in keys}) != 25 or
                    {i for _, i in keys} != {"0", "1", "2"} or
                    {r["start_seed"] for r in subset} != ({"0"} if panel == "val_fixed" else {""})):
                raise ValueError("Incomplete panel or wrong start protocol")
            arms.append(events(subset))
        a, b = arms
        for field in sorted(a):
            if a[field].keys() != b[field].keys():
                raise ValueError("Unpaired panel")
            yield dict(solver=solver, baseline=choice["baseline"], network=choice["network"],
                       event=field, **summarize(a[field], b[field]))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("panel", choices=("val", "val_fixed", "conf"))
    args = parser.parse_args()
    table = list(build(args.root, args.panel))
    with (args.root / f"{args.panel}_paired.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in table for k in r)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
