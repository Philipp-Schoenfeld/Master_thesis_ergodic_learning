"""Exploratory shape-level uncertainty for the 16 frozen E2.5 comparisons."""
import argparse
import csv
import json
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_2026_12 import analyze_prior_evidence_map as evidence, stats


def panel(rows, shapes, steps, method):
    part = evidence.index_slice(rows, method=method, pool=1, stage="S3",
                                solver="adam", iterations=steps)
    if len(shapes) != 25 or set(part) != set(product(shapes, range(3))):
        raise ValueError(f"Incomplete CONF25 panel for {method} at {steps}")
    for key, row in part.items():
        metrics = ("start_x", "start_y", "E_arclen", "E_param", "length",
                   "jerk_constant", "jerk_phys")
        if (row["layout"] != "none" or not row["feasible"] or row["length"] <= 0
                or not all(math.isfinite(row[m]) for m in metrics)):
            raise ValueError(f"Invalid observation for {method} at {steps}, {key}")
    return part


def summarize(a, b, require_shorter, n_boot=10_000):
    keys = evidence.verify_start_pairing(a, b, atol=0)
    extra = ("length",) if require_shorter else ()
    metrics = ("E_arclen", "jerk_constant") + extra
    w, l, m, scores = evidence.strict_dominance_counts(a, b, metrics)
    units, values = stats.aggregate_units([scores[k] for k in keys], [k[0] for k in keys])
    ci = evidence._bootstrap_ci(values, stat="mean", seed=0, n_boot=n_boot)
    test = stats.wilcoxon_units(np.round(values, 12))
    result = dict(criteria=len(metrics), shapes=len(units), pairs=len(keys),
                  wins=w, losses=l, mixed=m,
                  ties_in_mixed=sum(any(a[k][col] == b[k][col] for col in metrics) for k in keys),
                  net_mean=ci["estimate"], ci_lo=ci["lo"], ci_hi=ci["hi"],
                  nonzero_shapes=test["n_nonzero"], p=test["p"])
    for label, pair in (("param", ("E_param", "jerk_constant")),
                        ("unit_speed", ("E_arclen", "jerk_phys"))):
        wins, losses, mixed, _ = evidence.strict_dominance_counts(a, b, pair + extra)
        result.update({f"{label}_wins": wins, f"{label}_losses": losses, f"{label}_mixed": mixed})
    return result


def analyze():
    source = evidence.RUNS_DIR / "e2_5_curves_conf"
    cfg = json.loads((source / "manifest.json").read_text(encoding="utf-8"))["identity"]["config"]
    if cfg["shape_set"] != "CONF25" or cfg["seeds"] != [0, 1, 2] or cfg["steps"] != [16]:
        raise ValueError("Unexpected E2.5 configuration")
    rows = evidence.load_curves(source / "curves.csv")
    reference = evidence.RESEARCH_DIR / "codex_phase2" / "joint.csv"
    with reference.open(encoding="utf-8", newline="") as stream:
        frozen = list(csv.DictReader(stream))
    design = list(product((25, 1000), evidence.BASELINES, evidence.NETWORKS))
    if [(int(r["iterations"]), r["baseline"], r["network"]) for r in frozen] != design:
        raise ValueError("Unexpected comparison list")
    output = []
    for (steps, base, net), original in zip(design, frozen):
        a, b = (panel(rows, cfg["targets"], steps, method) for method in (net, base))
        for shorter in (False, True):
            summary = summarize(a, b, shorter)
            for name in ("wins", "losses", "mixed"):
                if summary[name] != int(original[name + str(summary["criteria"])]):
                    raise ValueError(f"Count mismatch for {steps}, {base}, {net}, {name}")
            output.append(dict(iterations=steps, baseline=base, network=net, **summary))
    for row, adj in zip(output, stats.holm([r["p"] for r in output])["p_adj"]):
        row["p_holm_32"] = float(adj)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New CSV path")
    args = parser.parse_args()
    table = analyze()
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
