"""Exploratory residual-error comparison of the frozen E2.7 arms (continuous companion to the
saturated binary failure endpoint).

For every solver the frozen pair (baseline, network) from ``val_freeze.json`` is compared on
log(E / R*) of the pool-16 winner at selected iteration budgets (S1 = 0 iterations). Seeds are
averaged within each independent density (A and greek_upper_0 merged) before the paired
difference; CIs are percentile bootstraps over densities, p-values two-sided Wilcoxon over
densities. Exploratory: outside the Holm family F2d.
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analyze_e27 import SOLVERS, density
from .stats import cluster_bootstrap_ci, paired_unit_differences, wilcoxon_units

METRICS = ("E_arclen", "E_param")


def budgets_for(solver):
    return (0, 25, 100, 600 if solver == "sun" else 1000)


def collect(rows, solver, method):
    """(shape, seed, budget, metric) -> log ratio for the pool-16 winner of one arm."""
    out = {}
    wanted = set(budgets_for(solver))
    for r in rows:
        if r["method"] != method or r["pool"] != "16" or r["layout"] != "none":
            continue
        it = int(r["iterations"])
        if r["stage"] == "S1" and r["solver"] == "none":
            it = 0
        elif not (r["stage"] == "S3" and r["solver"] == solver):
            continue
        if it not in wanted:
            continue
        for m in METRICS:
            key = (r["shape"], int(r["seed"]), it, m)
            if key in out:
                raise ValueError(f"Duplicate curve row {key} for {method}")
            out[key] = float(r[f"log_ratio_{m}"])
    return out


def compare(base, net, solver):
    table = []
    for it in budgets_for(solver):
        for m in METRICS:
            # key (density unit, shape, seed): A and greek_upper_0 stay separate replicates
            a = {(density(s), s, sd): v for (s, sd, i, mm), v in base.items() if i == it and mm == m}
            b = {(density(s), s, sd): v for (s, sd, i, mm), v in net.items() if i == it and mm == m}
            if not a or a.keys() != b.keys():
                raise ValueError(f"Unpaired or empty arms at {solver} {it} {m}")
            units, diff = paired_unit_differences(b, a)  # network minus baseline
            base_u = defaultdict(list)
            net_u = defaultdict(list)
            for (u, _, _), v in a.items():
                base_u[u].append(v)
            for (u, _, _), v in b.items():
                net_u[u].append(v)
            ci = cluster_bootstrap_ci(diff, stat=np.median)
            w = wilcoxon_units(diff)
            table.append(dict(
                solver=solver, iterations=it, metric=m, n_units=len(units),
                base_ratio_median=math.exp(np.median([np.mean(v) for v in base_u.values()])),
                net_ratio_median=math.exp(np.median([np.mean(v) for v in net_u.values()])),
                factor_median=math.exp(float(np.median(diff))),
                factor_lo=math.exp(ci["lo"]), factor_hi=math.exp(ci["hi"]),
                net_better_units=int(np.sum(diff < 0)), p_wilcoxon=w["p"]))
    return table


def build(curves_csv, freeze_json):
    choices = json.loads(Path(freeze_json).read_text())["choices"]
    with open(curves_csv, newline="") as stream:
        rows = list(csv.DictReader(stream))
    table = []
    for solver in SOLVERS:
        c = choices[solver]
        rows_b = collect(rows, solver, c["baseline"])
        rows_n = collect(rows, solver, c["network"])
        for r in compare(rows_b, rows_n, solver):
            table.append(dict(baseline=c["baseline"], network=c["network"], **r))
    return table


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curves", type=Path, help="curves.csv of the panel (E2.1 or E2.5 run)")
    parser.add_argument("freeze", type=Path, help="val_freeze.json with the frozen arms")
    parser.add_argument("out", type=Path, help="new output CSV (must not exist)")
    args = parser.parse_args()
    table = build(args.curves, args.freeze)
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    for r in table:
        print(f"{r['solver']:5s} {r['iterations']:5d} {r['metric']:8s} base x{r['base_ratio_median']:.2f}"
              f" net x{r['net_ratio_median']:.2f} factor {r['factor_median']:.3f}"
              f" [{r['factor_lo']:.3f}, {r['factor_hi']:.3f}] better {r['net_better_units']}/{r['n_units']}"
              f" p={r['p_wilcoxon']:.3g}")
