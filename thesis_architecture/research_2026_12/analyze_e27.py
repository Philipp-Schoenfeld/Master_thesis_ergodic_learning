"""E2.7 CPU analysis. Freeze VAL choices only from complete runner exports."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import minimize_scalar

if __package__:
    from . import stats
else:
    import stats

SOLVERS = ("adam", "tsvec", "sun")
BASE = ("ray", "rw", "tsp_fill", "lawn")
NET = ("old500", "dit630", "unet630", "selfsup")
BUDGETS = (0, 25, 100, 500)
TIMED = ("A", "cjk_0", "korean_5", "rand_gmm_20", "rand_gmm_complex_10",
         "rand_ana_poly_10", "rand_ana_poly_complex_20", "rand_ana_poly_complex_30",
         "organic_0", "organic_20")
DEADLINE_MARGIN = 1.10


def valid(row):
    return str(row["feasible"]) == "True" and float(row["start_error"]) <= 1e-6


def failure(row, ref, metric="E_arclen", factor=2):
    if any(row[k] != ref[k] for k in ("shape", "seed", "layout", "start_x", "start_y")):
        raise ValueError("Unpaired reference")
    if not valid(ref) or not ref["R_frozen"]:
        return None
    r = float(ref["R_frozen"])
    if not np.isfinite(r) or r <= 0:
        return None
    if ref["objective"] != metric or not np.isclose(float(row["R_"+metric]), r, rtol=1e-10, atol=0):
        raise ValueError("Wrong reference")
    e = float(row[metric])
    return int(not valid(row) or not np.isfinite(e) or e > factor*r)


def sensitivity(values):
    if set(values) != {0, 1, 2} or not all(np.isfinite(v) and v > 0 for v in values.values()):
        return None
    return max(values.values()) / min(values.values()) > 2


def stagnation(curve, end, failed):
    """Classify end-of-run stagnation; ``curve`` maps checkpoint to feasible energy, NaN otherwise.

    Returns one category string so that the excluded cases are counted separately
    (protocol #25 item 3): 'no_reference', 'missing_end', 'invalid_at_200',
    'zero_baseline', 'passed' (no failure at the end), 'stagnated' or 'improved'.
    """
    if failed is None:
        return "no_reference"
    if end not in curve:
        return "missing_end"
    if not np.isfinite(curve.get(200, np.nan)):
        return "invalid_at_200"
    best = lambda stop: min(v for k, v in curve.items() if k <= stop and np.isfinite(v))
    before = best(200)
    if not before > 0:
        return "zero_baseline"
    if not failed:
        return "passed"
    return "stagnated" if best(end) > .95*before else "improved"


def jerk_loss(initial, final, key="jerk_constant"):
    if initial["winner"] != final["winner"]:
        raise ValueError("Reconstruct S1 for the final candidate")
    j = float(initial[key])
    return float(final[key]) > 2*j if j > 0 else None


def missed_modes(path, start, means, covs, weights):
    """Return isolated component index, miss, distance and small/far flag."""
    x, mu, c, w = map(lambda a: np.asarray(a, float), (path, means, covs, weights))
    if (len(x) < 2 or len(mu) != len(c) or len(w) != len(c) or
            not all(np.isfinite(a).all() for a in (x, mu, c, w, start)) or
            np.any(w <= 0) or not np.allclose(c, c.transpose(0, 2, 1))
            or np.any(np.linalg.eigvalsh(c) <= 0)):
        raise ValueError("Invalid path or mixture")
    for i, center in enumerate(mu):
        # Minimax of the two squared Mahalanobis distances via convex duality.
        def separated(j):
            delta = center - mu[j]

            def dual(t):
                return -t*(1-t)*(delta @ np.linalg.solve((1-t)*c[i]+t*c[j], delta))
            result = minimize_scalar(dual, bounds=(0, 1), method="bounded",
                                     options={"xatol": 1e-12})
            return result.success and -result.fun > 4+1e-10

        if not all(separated(j) for j in range(len(mu)) if i != j):
            continue
        z = np.linalg.solve(np.linalg.cholesky(c[i]), (x-center).T).T
        a, b = z[:-1], np.diff(z, axis=0)
        norm = (b*b).sum(1)
        t = np.divide(-(a*b).sum(1), norm, out=np.zeros_like(norm), where=norm > 0)
        d2 = ((a+t.clip(0, 1)[:, None]*b)**2).sum(1).min()
        distance = np.linalg.norm(center-start)
        yield i, bool(d2 > 4+1e-10), float(distance), bool(distance >= .5 and w[i]/w.sum() <= .1)


def measurements(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[int(row["iterations"])].append(row)
    if set(groups) != set(BUDGETS):
        return None
    out = {}
    for k, group in groups.items():
        group.sort(key=lambda r: int(r["repeat"]))
        if [int(r["repeat"]) for r in group] != [0, 1, 2]:
            return None
        for field in ("shape", "seed", "start_x", "start_y", "method", "layout",
                      "pool", "steps", "solver", "winner", "feasible"):
            if len({r[field] for r in group}) != 1:
                raise ValueError("Inconsistent repeats: "+field)
        for field in ("E_param", "E_arclen"):
            e = [float(r[field]) for r in group]
            if not np.allclose(e, e[0], rtol=1e-5, atol=1e-8):
                raise ValueError("Inconsistent energy")
        times = [float(r["measured_seconds"]) for r in group]
        if not all(np.isfinite(t) and t > 0 for t in times):
            return None
        out[k] = (median(times), group[0])
    return out


def deadline_failure(times, seconds, ref, fixed=None):
    if times is None:
        return None
    k = fixed if fixed is not None else max((k for k, (t, _) in times.items()
                                             if t <= seconds), default=-1)
    result = failure(times[max(0, k)][1], ref)
    if result is None:
        return None
    return 1 if k < 0 or times[k][0] > seconds else result


def contrasts(pairs):
    """CONF25 only. Map (solver, endpoint) to {(shape, seed): (baseline, network)}."""
    results = []
    for solver in SOLVERS:
        for endpoint in ("100", "deadline"):
            unit = defaultdict(list)
            counts = dict(rescue=0, regression=0, both_fail=0, both_pass=0)
            for (shape, seed), (b, n) in pairs.get((solver, endpoint), {}).items():
                if b is None or n is None:
                    continue
                unit[shape].append((int(b), int(n)))
                counts[{(1, 0): "rescue", (0, 1): "regression", (1, 1): "both_fail",
                        (0, 0): "both_pass"}[b, n]] += 1
            rates = [np.mean(v, axis=0) for v in unit.values()]
            d = [b-n for b, n in rates]
            ci = stats.cluster_bootstrap_ci(d, stat=np.mean) if d else {}
            if rates:
                ci["risk_base"], ci["risk_net"] = np.mean(rates, axis=0)
            results.append(dict(solver=solver, endpoint=endpoint, **counts, **ci,
                                missing=75-sum(counts.values()), p=stats.wilcoxon_units(d)["p"]))
    for row, adj in zip(results, stats.holm([r["p"] for r in results])["p_adj"]):
        row["holm"] = float(adj)
    return results


def freeze(refs, curves, timing):
    ref = {}
    for r in refs:
        if r["objective"] == "E_arclen" and r["layout"] == "none":
            key = r["shape"], int(r["seed"])
            if key in ref:
                raise ValueError("Duplicate reference")
            ref[key] = r
    names = {s for s, _ in ref}
    if (len(names) != 25 or not set(TIMED+("greek_upper_0",)) <= names or
            set(ref) != {(s, i) for s in names for i in range(3)}):
        raise ValueError("Incomplete VAL reference")
    scores, clock = {}, defaultdict(list)
    for source, timed in ((curves, False), (timing, True)):
        for r in source:
            if (r["layout"], r["pool"], r["steps"]) != ("none", "16", "16"):
                continue
            key = r["shape"], int(r["seed"])
            arm = r["solver"], r["method"], key
            if not timed and (r["stage"], r["iterations"]) != ("S3", "100"):
                continue
            f = failure(r, ref[key])
            if f is None:
                raise ValueError("Ineligible VAL reference")
            if timed:
                clock[arm].append(r)
            else:
                if arm in scores:
                    raise ValueError("Duplicate curve")
                scores[arm] = f, float(r["E_arclen"])/float(ref[key]["R_frozen"])
    result = {}
    for solver in SOLVERS:
        ranks = {}
        for m in BASE+NET:
            units = defaultdict(list)
            for key in sorted(ref):
                shape = "A" if key[0] == "greek_upper_0" else key[0]
                units[shape].append(scores[solver, m, key])
            ranks[m] = (float(np.mean([np.mean([f for f, _ in u]) for u in units.values()])),
                        median(median(e for _, e in u) for u in units.values()))
        b, n = [min(group, key=lambda m: (ranks[m], m)) for group in (BASE, NET)]
        times = {}
        for m in (b, n):
            cells = [measurements(clock[solver, m, (s, 0)]) for s in TIMED]
            if None in cells:
                raise ValueError("Incomplete VAL timing")
            times[m] = {k: median(c[k][0] for c in cells) for k in BUDGETS}
        # Pre-registered 10 % margin (review #40, M1): without it the deadline equals the
        # baseline's own median time at 100 steps, so timing jitter would push about half of
        # the CONF25 baseline pairs down to budget 25.
        limit = DEADLINE_MARGIN*times[b][100]
        fixed = {m: max((k for k, t in ts.items() if t <= limit), default=-1)
                 for m, ts in times.items()}
        result[solver] = dict(baseline=b, network=n, ranks=ranks, seconds=limit,
                              deadline_margin=DEADLINE_MARGIN,
                              baseline_seconds_at_100=times[b][100],
                              fixed=fixed, median_seconds=times)
    return result


def confirm(choices, refs, curves, timing):
    """Keep the per-pair outcomes for auditing both forms of deadline."""
    reference = {}
    for r in refs:
        if r["objective"] != "E_arclen" or r["layout"] != "none":
            continue
        key = r["shape"], int(r["seed"])
        if key in reference or not key[0].startswith("conf_") or key[1] not in range(3):
            raise ValueError("Invalid CONF25 key")
        reference[key] = r
    if len(reference) != 75 or len({s for s, _ in reference}) != 25:
        raise ValueError("Incomplete CONF25 grid")
    points, clock = {}, defaultdict(list)
    for source, timed in ((curves, False), (timing, True)):
        for r in source:
            if (r["layout"], r["pool"], r["steps"]) != ("none", "16", "16"):
                continue
            if not timed and (r["stage"], r["iterations"]) != ("S3", "100"):
                continue
            key = r["shape"], int(r["seed"])
            arm = r["solver"], r["method"], key
            f = failure(r, reference[key])
            if timed:
                clock[arm].append(r)
            elif arm in points:
                raise ValueError("Duplicate CONF25 point")
            else:
                points[arm] = f
    pairs, detail = defaultdict(dict), []
    for solver in SOLVERS:
        config = choices[solver]
        for key, ref in sorted(reference.items()):
            outcomes = defaultdict(list)
            for m in (config["baseline"], config["network"]):
                arm = solver, m, key
                times = measurements(clock[arm])
                outcomes["100"].append(points.get(arm))
                for endpoint, fixed in (("deadline", None), ("fixed", config["fixed"][m])):
                    outcomes[endpoint].append(deadline_failure(times, config["seconds"], ref, fixed))
            for endpoint, values in outcomes.items():
                pairs[solver, endpoint][key] = values
            detail.append(dict(shape=key[0], seed=key[1], solver=solver, outcomes=outcomes))
    return dict(primary=contrasts(pairs), pairs=detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "curves", "timing", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--frozen", type=Path, help="Analyze CONF25 using frozen VAL choices")
    args = parser.parse_args()
    inputs = [args.reference, args.curves, args.timing, Path(__file__), Path(stats.__file__)]
    if args.frozen:
        inputs.append(args.frozen)
    def hashes():
        return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    before = hashes()
    def read(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)
    sources = [read(p) for p in inputs[:3]]
    if args.frozen:
        frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
        report = confirm(frozen["choices"], *sources)
    else:
        report = dict(choices=freeze(*sources))
    if before != hashes():
        raise ValueError("Inputs changed during analysis")
    payload = json.dumps(dict(sha256=before, **report), indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload+"\n")


if __name__ == "__main__":
    main()
