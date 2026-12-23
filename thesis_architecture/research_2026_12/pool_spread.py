"""Post hoc for E2.1-T (#60): start-pool spread per arm against the TSVEC error at 100 iterations.

The TSVEC swarm kernel has a fixed bandwidth (0.05, tsvec_svgd.py). This script measures how far
apart the 16 start candidates of each arm are and rank-correlates that with the VAL arm ranks per
solver setting. Descriptive only: eight arms, and the spread is not varied independently of the arm.

Usage (from thesis_architecture):
  python -m research_2026_12.pool_spread --runs VAL_RUN CONF_RUN --arms e21t_arms.json --out FILE
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def spread(cp):
    """Mean over candidate pairs of the RMS control point distance; cp has shape (N, L, 2)."""
    cp = np.asarray(cp, dtype=float)
    d = np.sqrt(((cp[:, None] - cp[None]) ** 2).sum(-1).mean(-1))
    return float(d[np.triu_indices(len(cp), 1)].mean())


def arm_spreads(run_dir):
    values = defaultdict(list)
    for path in sorted((Path(run_dir) / "cells").glob("*.json")):
        for row in json.loads(path.read_bytes()):
            if row["stage"] == "S1" and row["pool"] == 16:
                values[row["method"]].append(spread(row["candidates_cp"]))
    if not values or len({len(v) for v in values.values()}) != 1:
        raise ValueError(f"Missing or unbalanced S1 pools in {run_dir}")
    return {m: (len(v), float(np.median(v))) for m, v in sorted(values.items())}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", nargs="+", type=Path, required=True, help="VAL run first")
    p.add_argument("--arms", type=Path, required=True, help="e21t_arms.json (VAL ranks per setting)")
    p.add_argument("--out", type=Path, required=True, help="new CSV file")
    a = p.parse_args(argv)
    ranks = json.loads(a.arms.read_text())["ranks"]
    tables = [(d.name, arm_spreads(d)) for d in a.runs]
    with open(a.out, "x", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(["run", "method", "n_cells", "median_spread"]
                   + [f"val_median_ratio_100_{s}" for s in ranks])
        for i, (name, table) in enumerate(tables):
            for m, (n, value) in table.items():
                w.writerow([name, m, n, value] + [ranks[s][m][1] if i == 0 else "" for s in ranks])
    val = tables[0][1]
    for s in ranks:
        rho = spearmanr([val[m][1] for m in val], [ranks[s][m][1] for m in val]).statistic
        print(f"{s:5s} Spearman(spread, median E/R* at 100 iterations) = {rho:+.3f} over {len(val)} arms")


if __name__ == "__main__":
    main()
