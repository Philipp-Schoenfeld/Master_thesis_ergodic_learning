"""EXPLORATORY fairness check: does dit630 still win on obstacles and stress shapes against a diverse
tour pool (`tours16`, see tour_pool.py)? Rule: decisions.md 02.01.2027 06:28.

`run` computes only the new arm on the CPU (Adam, N = 16); the networks and the registered jittered
`tsp_fill` come from the stored E2.3 runs (same shape and start). On the first shapes of each regime the
stored `tsp_fill` pool is refined again on the CPU as a numerical check. `analyze` reuses the selection,
win score and contrasts of the registered E2.3 analysis.

    python research_2026_12/tour_pool_regimes.py run --regime u_trap --out <dir> --max_minutes 30
    python research_2026_12/tour_pool_regimes.py analyze --out <dir>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

LAYOUTS = ("narrow_gate", "diagonal_barrier", "u_trap", "dice6")
REGIMES = (*LAYOUTS, "stress")
BUDGETS = (25, 100)
CHECK_SHAPES = 2


def run(a):
    from research_2026_12 import tour_pool
    _, rq = tour_pool._runtime()
    started = time.monotonic()
    layout = "none" if a.regime == "stress" else a.regime
    shape_set = "stress" if a.regime == "stress" else "VAL"
    obstacle, walls = rq.layout(layout)
    cells = a.out / a.regime
    cells.mkdir(parents=True, exist_ok=True)
    shapes = dict(rq.targets(shape_set))
    order = sorted(shapes)
    if a.regime == "stress":                 # spread over families, so a partial run is not one family
        order = sorted(order, key=lambda s: (s.rsplit("_s", 1)[1], s))
    stored = None
    for i, shape in enumerate(order):
        file = cells / f"{shape}.json"
        if file.exists():
            continue
        if time.monotonic() - started > a.max_minutes * 60:
            print("Time budget reached; rerun to continue.", flush=True)
            return 3
        phi = shapes[shape]
        start = rq.blind.common_start(rq.rng_streams.RngStreams("RQ2", shape, 0), obstacle).astype(np.float32)
        coeffs = rq.sa.compute_phi_k(phi)
        pools = {"tours16": tour_pool._tours(rq, phi, start, shape, 0)}
        if i < CHECK_SHAPES:
            if stored is None:
                stored = tour_pool.stored_candidates(rq.blind.DEFAULT_OUT_ROOT / f"e2_3_{a.regime}", "tsp_fill", 16)
            cp, st = stored[shape, 0]
            if not np.allclose(st, start, atol=1e-6):
                raise ValueError("Unpaired start")
            pools["tsp_check"] = cp
        rows = []
        for arm, cp in pools.items():
            if obstacle is not None:
                cp, _, _ = rq.repair(cp, obstacle, "cpu")
            states = [("S1" if obstacle is None else "S2", "none", 0, rq.sa.render_control_points(cp, rq.B))]
            states += [("S3", "adam", k, x) for k, x in
                       rq.solve("adam", cp, phi, coeffs[0], start, list(BUDGETS), "cpu", obstacle=obstacle)]
            for stage, solver, k, x in states:
                rows.append(dict(shape=shape, seed=0, layout=layout, method=arm, pool=16, stage=stage,
                                 solver=solver, iterations=k, start_x=float(start[0]), start_y=float(start[1]),
                                 **rq.describe(x, coeffs, start, obstacle, walls)))
        temp = file.with_suffix(".partial")
        temp.write_text(json.dumps(rows), encoding="utf-8")
        temp.replace(file)
        print(a.regime, i + 1, len(order), flush=True)
    return 0


def stress_groups(ca, cb, **labels):
    """Paired E factors over all stress units and per shape family. `family_ci_*` resamples whole families
    (the interval for a claim about NEW families), `ratio_q90` is the 90 % quantile of the single-cell ratio."""
    from research_2026_12 import analyze_e2_ext as ext
    from research_2026_12.stats import cluster_bootstrap_ci, paired_unit_differences
    if set(ca) != set(cb):
        raise ValueError("Unpaired cells")

    def family(key):
        return ext.STRESS.match(key[1])["family"]

    out = []
    for group in ("all", *sorted({family(k) for k in ca})):
        x, y = ({k: v for k, v in c.items() if group in ("all", family(k))} for c in (ca, cb))
        row = ext.add_factor(ext.contrast(x, y, group=group, **labels))
        row["ratio_q90"] = math.exp(np.quantile([x[k] - y[k] for k in x], .9))
        units, d = paired_unit_differences(x, y)
        ci = cluster_bootstrap_ci(d, [u.rsplit("_", 1)[0] for u in units]) if group == "all" else None
        row["family_ci_lo"], row["family_ci_hi"] = (math.exp(ci["lo"]), math.exp(ci["hi"])) if ci else ("", "")
        out.append(row)
    return out


def analyze(a):
    from research_2026_12 import analyze_e2_ext as ext
    out, check, families = [], [], []
    new = {}
    for regime in REGIMES:
        files = sorted((a.out / regime).glob("*.json"))
        rows = [{k: str(v) for k, v in r.items()} for f in files for r in json.loads(f.read_text(encoding="utf-8"))]
        if rows:
            new[regime] = rows
            print(regime, len(files), "cells")

    def restrict(cells, keys):
        return {k: cells[k] for k in keys}

    def compare(name, regimes, unit, obstacle):
        regimes = [r for r in regimes if r in new]
        if not regimes:
            return
        mine = [r for g in regimes for r in new[g]]
        old = ext.load([f"e2_3_{g}" for g in regimes])
        for it in (0, *BUDGETS):
            st = ext.state("adam", it, "S2" if obstacle else "S1")
            tours = ext.select(mine, unit, method="tours16", **st)
            arms = {m: ext.select(old, unit, method=m, pool=16, **st) for m in (*ext.NETS, "selfsup", "tsp_fill", "ray")}
            keys = sorted(tours)
            for k in keys:
                if max(abs(float(tours[k][c]) - float(arms["tsp_fill"][k][c])) for c in ("start_x", "start_y")) > 1e-6:
                    raise ValueError("Unpaired start")
            for x, y in [(m, "tours16") for m in (*ext.NETS, "selfsup", "tsp_fill", "ray")] + [("dit630", "tsp_fill")]:
                ca = restrict(arms[x], keys)
                cb = tours if y == "tours16" else restrict(arms[y], keys)
                for metric in ("E_arclen", "E_param", "length", "jerk_constant"):
                    labels = dict(regime=name, iterations=it, metric=metric, a=x, b=y, n_cells=len(keys))
                    if obstacle:
                        out.append(ext.obs_contrast(ca, cb, metric, **labels))
                    else:
                        out.append(ext.add_factor(ext.contrast(ext.logs(ca, metric), ext.logs(cb, metric), **labels)))
                        if metric in ("E_arclen", "E_param"):
                            families.extend(stress_groups(ext.logs(ca, metric), ext.logs(cb, metric),
                                                          iterations=it, metric=metric, a=x, b=y))
            for k, r in ext.select(mine, unit, method="tsp_check", **st).items():
                check.append(abs(math.log(float(r["E_arclen"]) / float(arms["tsp_fill"][k]["E_arclen"]))))
    compare("stress126", ["stress"], ext.stress_unit, False)
    compare("obstacles4", LAYOUTS, ext.density, True)
    for g in LAYOUTS:
        compare(g, [g], ext.density, True)
    for name, flag in (("obstacles", True), ("stress", False)):
        part = [r for r in out if (r["regime"] != "stress126") == flag]
        if part:
            ext.write(a.out / f"regimes_{name}.csv", part)
    if families:
        ext.write(a.out / "regimes_stress_families.csv", families)
    print(f"CPU check of stored tsp_fill: |log E ratio| median {np.median(check):.2e}, max {np.max(check):.2e}")
    for r in out:
        if r["metric"] in ("E_arclen", "E_param") and r["a"] in ("dit630", "unet630", "tsp_fill"):
            extra = (f"feasible {r['feasible_a']:.2f}/{r['feasible_b']:.2f} both-feasible factor {r.get('factor', math.nan):.3f}"
                     if "feasible_a" in r else f"factor {r['factor']:.3f} [{r['factor_lo']:.3f}; {r['factor_hi']:.3f}]")
            print(f"{r['regime']:<17}@{r['iterations']:<4}{r['metric']:<9}{r['a']:>8} vs {r['b']:<9} median "
                  f"{r['median_diff']:+.3f} [{r['ci_lo']:+.3f}; {r['ci_hi']:+.3f}] n={r['n_units']} p={r['p']:.2g} {extra}")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "analyze"])
    p.add_argument("--regime", help="Comma-separated subset of: " + ", ".join(REGIMES))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max_minutes", type=float, default=30)
    a = p.parse_args()
    if a.command == "run" and not a.regime:
        p.error("--regime is required for run")
    if a.command == "analyze":
        return analyze(a)
    todo = a.regime.split(",")
    if set(todo) - set(REGIMES):
        p.error("Unknown regime")
    deadline = time.monotonic() + a.max_minutes * 60
    for a.regime in todo:
        a.max_minutes = (deadline - time.monotonic()) / 60
        code = run(a)
        if code:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
