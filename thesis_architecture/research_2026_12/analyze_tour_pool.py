"""EXPLORATORY analysis of the VAL probe written by tour_pool.py (numpy/scipy only, read-only on runs).

Paired ratios (shape x start, log ratios averaged per independent density, A = greek_upper_0) of the
diverse tour pool and of mixed pools against the stored jittered `tsp_fill` pool and `dit630_c1`.
A second table compares at equal estimated time: every arm gets the largest stored Adam budget whose
estimated seconds fit the limit. Times are estimates (stored GPU medians, tour time from clock.csv).

    python research_2026_12/analyze_tour_pool.py --probe <dir of tour_pool.py>
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import analyze_prior_evidence_map as em  # noqa: E402

METRICS = ("E_arclen", "E_param", "jerk_constant", "length")
CONTRASTS = (("tours16", "tsp_jitter16"), ("net16", "tsp_jitter16"), ("net16", "tours16"),
             ("mix8", "tours16"), ("mix8", "net16"), ("mix1", "net16"))
ITERATIONS = (0, 25, 50, 100, 150, 200)
# At these limits the stored checkpoint grid leaves similar unused time in every main arm (0.45 s would
# cut dit630_c1 to 50 steps because 100 steps need 0.454 s).
TIME_LIMITS = (0.33, 0.60)


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def table(rows, arm, method=None):
    """{iterations: {(shape, seed): record}} for one arm of probe.csv or a stored curves.csv."""
    out = {}
    for r in rows:
        if method is None:
            if r["arm"] != arm:
                continue
        elif (r["method"] != method or r["pool"] != "16" or
              (r["stage"], r["solver"]) not in (("S1", "none"), ("S3", "adam"))):
            continue
        rec = {m: float(r[m]) for m in METRICS}
        if "start_x" in r:
            rec.update(start_x=float(r["start_x"]), start_y=float(r["start_y"]))
        key = r["shape"], int(r["seed"])
        level = out.setdefault(int(r["iterations"]), {})
        if key in level:
            raise ValueError(f"Duplicate {arm} {key}")
        level[key] = rec
    return out


def contrast(a, b, metric):
    keys = sorted(set(a) & set(b))
    pad = dict(start_x=0., start_y=0.)          # pairing by (shape, seed); starts checked on load
    return em.paired_log_ratio_summary({k: {**a[k], **pad} for k in keys}, {k: {**b[k], **pad} for k in keys},
                                       metric, merge_val_duplicate=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--probe", type=Path, required=True)
    a = p.parse_args()
    runs = em.RUNS_DIR
    probe = read(a.probe / "probe.csv")
    base, v2 = read(runs / "e2_1_curves_val/curves.csv"), read(runs / "e6_2_cfg_val/curves.csv")
    arms = {n: table(probe, n) for n in ("tours16", "mix8", "mix1", "net_cpu_check")}
    arms["tsp_jitter16"] = table(base, None, "tsp_fill")
    arms["net16"] = table(v2, None, "dit630_c1")
    for key, r in arms["net16"][0].items():
        s = arms["tsp_jitter16"][0][key]
        if max(abs(r["start_x"] - s["start_x"]), abs(r["start_y"] - s["start_y"])) > 1e-6:
            raise ValueError("Unpaired start")
    dev = [abs(np.log(rec["E_arclen"] / arms["net16"][k][key]["E_arclen"]))
           for k, level in arms["net_cpu_check"].items() for key, rec in level.items()]
    print(f"CPU vs stored CUDA |log E ratio|: median {np.median(dev):.2e}, max {np.max(dev):.2e}")

    out = []
    for x, y in CONTRASTS:
        for k in ITERATIONS:
            if k in arms[x] and k in arms[y]:
                for m in METRICS:
                    s = contrast(arms[x][k], arms[y][k], m)
                    out.append(dict(a=x, b=y, iterations_a=k, iterations_b=k, metric=m, **s))

    # Equal estimated time. Shared overhead (projection, rendering) is part of every stored median.
    t22 = em.load_timing_medians(runs / "e2_2t_time_val/timing.csv")
    t62 = em.load_timing_medians(runs / "e6_2_time_val/timing.csv")
    clock = read(a.probe / "clock.csv")

    def warm(variant):
        return float(np.median([float(r["seconds"]) for r in clock if r["variant"] == variant and r["repeat"] != "0"]))
    tsp0 = t22["adam", "tsp_fill", 16, 0]["median_s"]
    net0 = t62["adam", "dit630_c1", 16, 0]["median_s"]
    per_it = (t62["adam", "dit630_c1", 16, 100]["median_s"] - net0) / 100
    other = max(tsp0 - warm("one_exact"), 0.)
    start_up = dict(tours16=other + warm("diverse16_2opt"), net16=net0,
                    tsp_jitter16=other + warm("one_2opt"), mix1=net0 + warm("one_2opt"),
                    mix8=net0 + warm("diverse16_2opt") / 2)
    print("estimated seconds before Adam:", {k: round(v, 3) for k, v in start_up.items()}, "per step", round(per_it, 5))
    timed = []
    for limit in TIME_LIMITS:
        pick = {n: max((k for k in ITERATIONS if k in arms[n] and t + k * per_it <= limit), default=None)
                for n, t in start_up.items()}
        for x, y in CONTRASTS:
            if pick[x] is not None and pick[y] is not None:
                for m in METRICS:
                    timed.append(dict(limit_s=limit, a=x, b=y, iterations_a=pick[x], iterations_b=pick[y],
                                      seconds_a=start_up[x] + pick[x] * per_it, seconds_b=start_up[y] + pick[y] * per_it,
                                      metric=m, **contrast(arms[x][pick[x]], arms[y][pick[y]], m)))
    # Same equal-time rule on CONF25, stored curves only (no diverse tours were run there).
    cb, cv = read(runs / "e2_5_curves_conf/curves.csv"), read(runs / "e6_2_cfg_conf/curves.csv")
    tsp = table(cb, None, "tsp_fill")
    net = table([r for r in cv if int(r["seed"]) < 3], None, "dit630_c1")
    for limit in TIME_LIMITS:
        for label, t in (("published_code", tsp0), ("fast_2opt", start_up["tsp_jitter16"])):
            ka = max((k for k in ITERATIONS if k in net and net0 + k * per_it <= limit), default=None)
            kb = max((k for k in ITERATIONS if k in tsp and t + k * per_it <= limit), default=None)
            if ka is not None and kb is not None:
                for m in METRICS:
                    timed.append(dict(limit_s=limit, a="net16", b="CONF25:tsp_" + label, iterations_a=ka, seconds_a=net0 + ka * per_it, seconds_b=t + kb * per_it,
                                      iterations_b=kb, metric=m, **contrast(net[ka], tsp[kb], m)))
    tails = []
    for n in ("tsp_jitter16", "tours16", "net16", "mix1", "mix8"):
        for k in ITERATIONS:
            if k in arms[n] and k in arms["tours16"]:
                keys = sorted(arms["tours16"][k])
                e = np.array([arms[n][k][q]["E_arclen"] for q in keys])
                tails.append(dict(arm=n, iterations=k, n_pairs=len(keys),
                                  **{f"E_arclen_p{q}": float(np.percentile(e, q)) for q in (50, 90, 95, 100)}))
    for name, rows in (("contrasts", out), ("equal_time", timed), ("tails", tails)):
        with (a.probe / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for r in out + timed:
        if r["metric"] in ("E_arclen", "E_param"):
            print(f"{r.get('limit_s', ''):>4} {r['a']:>8}@{r['iterations_a']:<3} / {r['b']:>12}@{r['iterations_b']:<3} "
                  f"{r['metric']:<8} {r['ratio_median']:.3f} [{r['ratio_ci_lo']:.3f}; {r['ratio_ci_hi']:.3f}] "
                  f"{r['units_better']}/{r['n_units']} p={r['wilcoxon_p']:.2g}")
    for r in tails:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
