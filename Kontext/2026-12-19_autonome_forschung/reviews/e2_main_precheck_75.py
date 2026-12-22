"""Author pre-check for #75: recompute F2a and the Adam part of F2b from curves.csv without analyze_e2.py."""
import csv
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

NETS = ("dit630", "unet630", "old500")
root = sys.argv[1]


def paired(values, a, b):
    """Seed mean per shape, then mean over names with an identical density, then the median over densities."""
    per_shape = defaultdict(list)
    for (shape, seed, method), v in values.items():
        if method == a:
            per_shape[shape].append(v - values[(shape, seed, b)])
    per_unit = defaultdict(list)
    for shape, d in per_shape.items():
        per_unit["A" if shape == "greek_upper_0" else shape].append(np.mean(d))
    d = np.array([np.mean(v) for v in per_unit.values()])
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return np.median(d), len(d), sum(map(len, per_shape.values())), int((d < 0).sum()), p


for tag, run in (("val", "e2_1_curves_val"), ("conf", "e2_5_curves_conf")):
    raw, hit, seen = {}, {}, set()
    with open(f"{root}/runs/{run}/curves.csv", encoding="utf-8-sig", newline="") as handle:
        for r in csv.DictReader(handle):
            key = (r["shape"], int(r["seed"]), r["method"])
            if r["stage"] == "S1" and r["pool"] == "1":
                raw[key] = np.log(float(r["E_arclen"]))
            if r["solver"] == "adam" and r["pool"] == "16":
                seen.add(key)
                if float(r["E_arclen"]) <= 1.5 * float(r["R_E_arclen"]):
                    hit[key] = min(hit.get(key, 10**9), int(r["iterations"]))
    steps = {key: hit.get(key, 1000) for key in seen}
    for m in NETS:
        med, n, pairs, low, p = paired(raw, m, "tsp_fill")
        print(f"{tag} F2a {m:8s} factor {np.exp(med):.3f} n={n}/{pairs} lower={low} p={p:.3g}")
    for m in NETS:
        med, n, pairs, low, p = paired(steps, m, "ray")
        h = [v for key, v in hit.items() if key[2] == m]
        ray = sum(key[2] == "ray" for key in hit)
        print(f"{tag} F2b adam {m:8s} median diff {med:.1f} n={n}/{pairs} lower={low} p={p:.3g} "
              f"hits={len(h)} at1000={h.count(1000)} ray_hits={ray}")
