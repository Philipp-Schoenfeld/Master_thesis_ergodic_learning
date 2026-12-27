"""Independent recomputation of the clean E2.6 timing and of E2.8 (reviewer: Claude Code).

Reads only the per-cell JSON files and the published CSVs. It does not import the
analysis scripts under review. CPU only, a few seconds.
Usage: python verify_e26_e28_nonauthor.py
"""
import csv
import json
import pathlib
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
rng = np.random.default_rng(20261227)


def cells(name: str) -> list[dict]:
    rows = []
    for f in sorted((RUNS / name / "cells").glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("curves") or data.get("timing") or data.get("rows") or [data]
        rows += data
    for r in rows:  # VAL holds one duplicated density: A == greek_upper_0
        r["unit"] = "A" if r["shape"] == "greek_upper_0" else r["shape"]
    return rows


def published(path: str) -> list[dict]:
    with open(ROOT / path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def group(rows, keys, value) -> dict:
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(value(r))
    return out


def per_unit(rows, value) -> np.ndarray:
    g = group(rows, ["unit"], value)
    return np.array([np.mean(g[k]) for k in sorted(g)])


def boot(d, n: int = 10000) -> np.ndarray:
    idx = rng.integers(0, len(d), (n, len(d)))
    return np.percentile(np.median(d[idx], axis=1), [2.5, 97.5])


def signed_rank(d) -> float:
    d = np.round(np.asarray(d, float), 12)
    return 1.0 if not np.any(d) else float(wilcoxon(d).pvalue)


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


def pick(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def check_steps() -> None:
    print("=== E2.6 clean timing")
    t = [r for r in cells("e2_6_time_clean_val") if "measured_seconds" in r and "metric" not in r]
    pub = {(r["method"], int(r["pool"]), int(r["steps"]), int(r["iterations"])): float(r["median_s"])
           for r in published("e2_main/steps_val_clean/timing.csv") if r["kind"] == "budget"}
    worst = worst_ratio = worst_16 = 0.0
    g = group(t, ["method", "pool", "steps", "iterations"], lambda r: r)
    for k, rows in g.items():
        shape_med = [np.median(v) for v in group(rows, ["shape"], lambda r: r["measured_seconds"]).values()]
        s = [r["measured_seconds"] for r in rows]
        worst = max(worst, abs(np.median(shape_med) - pub[k]))
        worst_ratio = max(worst_ratio, max(s) / min(s))
        if k[1] == 16 and k[3] == 0:
            worst_16 = max(worst_16, max(s) / min(s))
    print(f"cells {len(g)} of {len(pub)}, rows per cell {sorted({len(v) for v in g.values()})}, "
          f"max |median - published| {worst:.2e}, max ratio {worst_ratio:.3f}, N16 K0 {worst_16:.3f}")

    with open(RUNS / "e2_6_steps_val" / "curves.csv", encoding="utf-8", newline="") as fh:
        q = [r for r in csv.DictReader(fh) if r["pool"] == "16" and r["solver"] == "adam" and r["iterations"] == "25"]
    for r in q:
        r["unit"] = "A" if r["shape"] == "greek_upper_0" else r["shape"]
    for metric in ("E_arclen", "E_param"):
        val = lambda r: np.log(float(r[metric]))
        base = per_unit(pick(q, method="dit630", steps="16"), val)
        for m, st in [("unet630", "16"), ("old500", "16"), ("unet630", "32"), ("unet630", "100"),
                      ("dit630", "8"), ("dit630", "32"), ("dit630", "100")]:
            d = base - per_unit(pick(q, method=m, steps=st), val)
            lo, hi = np.exp(boot(d))
            print(f"{metric} dit630/16 vs {m}/{st}: {np.exp(np.median(d)):.3f} [{lo:.3f}; {hi:.3f}] "
                  f"p={signed_rank(d):.4g} better {(d < 0).sum()}/{len(d)}")


def check_particles() -> None:
    print("=== E2.8 sweep")
    p = cells("e2_8_particles_val")
    print("rows", len(p), "seeds", {r["seed"] for r in p}, "units", len({r["unit"] for r in p}))
    pub = {(r["method"], int(r["pool"]), r["stage"], int(r["iterations"]), r["metric"], int(r["n_particles"])): r
           for r in published("e2_8_particles/particle_contrasts_vs_256.csv")}
    worst_f = worst_p = worst_ci = 0.0
    n = 0
    ms = [32, 64, 128, 512, 1024]
    for m, pool, stage, it, metric in sorted({k[:5] for k in pub}):
        rows = pick(p, method=m, pool=pool, stage=stage, iterations=it)
        u = {k: per_unit(pick(rows, n_particles=k), lambda r: np.log(r[metric])) for k in ms + [256]}
        ds = [u[k] - u[256] for k in ms]
        ph = holm([signed_rank(d) for d in ds])
        for k, d, h in zip(ms, ds, ph):
            r = pub[(m, pool, stage, it, metric, k)]
            lo, hi = boot(d)
            worst_f = max(worst_f, abs(np.exp(np.median(d)) - float(r["factor"])))
            worst_p = max(worst_p, abs(h - float(r["p_holm"])))
            worst_ci = max(worst_ci, abs(lo - float(r["ci_lo"])), abs(hi - float(r["ci_hi"])))
            n += 1
            if pool == 16 and stage != "S0" and k >= 512:
                print(f"{m} {stage}@{it} {metric} M={k}: {np.exp(np.median(d)):.3f} [{np.exp(lo):.3f}; {np.exp(hi):.3f}] "
                      f"p_holm={h:.4f} |median|<5%: {abs(np.median(d)) < np.log(1.05)} "
                      f"CI inside 5%: {lo > -np.log(1.05) and hi < np.log(1.05)}")
    print(f"contrasts {n} of {len(pub)}; max |factor| {worst_f:.2e}, |p_holm| {worst_p:.2e}, |log CI| {worst_ci:.3f}")

    print("=== E2.8 variance (medians: noise only, particles only, both)")
    v = cells("e2_8_variance_val")
    for m in ("dit630", "unet630", "old500", "selfsup"):
        for col in ("pool_diversity", "E_arclen", "E_param"):
            a, b, c = (per_unit(pick(v, method=m, variance_mode=k), lambda r: r[col]) for k in
                       ("fixed_particles_var_noise", "var_particles_fixed_noise", "var_both"))
            rb, rc = np.log(b / a), np.log(c / a)
            cb, cc = np.exp(boot(rb)), np.exp(boot(rc))
            print(f"{m} {col}: {np.median(a):.3f} {np.median(b):.3f} {np.median(c):.3f} | particles/noise "
                  f"{np.exp(np.median(rb)):.2f} [{cb[0]:.2f}; {cb[1]:.2f}] p={signed_rank(b - a):.2g} | both/noise "
                  f"{np.exp(np.median(rc)):.3f} [{cc[0]:.3f}; {cc[1]:.3f}] diff {np.median(c - a):+.4f} p={signed_rank(c - a):.2g}")

    print("=== E2.8 timing")
    t = cells("e2_8_timing_val")
    for k, s in sorted(group(t, ["method", "n_particles"], lambda r: r["measured_seconds"]).items()):
        print(k, f"median {np.median(s):.3f} max/min {max(s) / min(s):.2f} n={len(s)}")
    for k, s in group(pick(t, method="selfsup", n_particles=128), ["shape"], lambda r: r["measured_seconds"]).items():
        print("selfsup M128", k[0], np.round(s, 4))


if __name__ == "__main__":
    check_steps()
    check_particles()
