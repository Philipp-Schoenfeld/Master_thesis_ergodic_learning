"""E2.7 CPU analysis. Freeze VAL choices only from complete runner exports."""
import argparse
import csv
import hashlib
from functools import lru_cache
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


@lru_cache(maxsize=64)
def isolated_components(means_bytes, covs_bytes):
    """Cache only geometry, independent of start, path, weights and solver."""
    mu = np.frombuffer(means_bytes, dtype=float).reshape(-1, 2)
    c = np.frombuffer(covs_bytes, dtype=float).reshape(-1, 2, 2)
    isolated = []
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
        isolated.append(i)
    return tuple(isolated)


def missed_modes(path, start, means, covs, weights):
    """Return isolated component index, miss, distance and small/far flag."""
    x, mu, c, w = map(lambda a: np.asarray(a, float), (path, means, covs, weights))
    if (len(x) < 2 or len(mu) != len(c) or len(w) != len(c) or
            not all(np.isfinite(a).all() for a in (x, mu, c, w, start)) or
            np.any(w <= 0) or not np.allclose(c, c.transpose(0, 2, 1))
            or np.any(np.linalg.eigvalsh(c) <= 0)):
        raise ValueError("Invalid path or mixture")
    for i in isolated_components(mu.tobytes(), c.tobytes()):
        center = mu[i]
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


def deadline_failure(times, seconds, ref, fixed=None, metric="E_arclen"):
    if times is None:
        return None
    k = fixed if fixed is not None else max((k for k, (t, _) in times.items()
                                             if t <= seconds), default=-1)
    result = failure(times[max(0, k)][1], ref, metric)
    if result is None:
        return None
    return 1 if k < 0 or times[k][0] > seconds else result


def paired_contrast(pairs, total=75):
    """Rescue/regression counts, per-density risk difference (baseline - network), CI and p."""
    unit = defaultdict(list)
    counts = dict(rescue=0, regression=0, both_fail=0, both_pass=0)
    for (shape, seed), (b, n) in pairs.items():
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
    return dict(**counts, **ci, missing=total-sum(counts.values()), p=stats.wilcoxon_units(d)["p"])


def contrasts(pairs):
    """CONF25 only. Map (solver, endpoint) to {(shape, seed): (baseline, network)}."""
    results = [dict(solver=solver, endpoint=endpoint,
                    **paired_contrast(pairs.get((solver, endpoint), {})))
               for solver in SOLVERS for endpoint in ("100", "deadline")]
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
    reference = {"E_arclen": {}, "E_param": {}}
    for r in refs:
        if r["objective"] not in reference or r["layout"] != "none":
            continue
        key = r["shape"], int(r["seed"])
        if (key in reference[r["objective"]] or not key[0].startswith("conf_")
                or key[1] not in range(3)):
            raise ValueError("Invalid CONF25 key")
        reference[r["objective"]][key] = r
    if len(reference["E_arclen"]) != 75 or len({s for s, _ in reference["E_arclen"]}) != 25:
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
            if timed:
                clock[arm].append(r)
            elif arm in points:
                raise ValueError("Duplicate CONF25 point")
            else:
                # E_param on the same (E_arclen-selected) winner; mandatory co-report for Sun (M2).
                points[arm] = {m: failure(r, reference[m][key], m) if key in reference[m] else None
                               for m in reference}
    pairs, detail = defaultdict(dict), []
    over = {}
    for solver in SOLVERS:
        config = choices[solver]
        late = []
        for key, ref in sorted(reference["E_arclen"].items()):
            outcomes = defaultdict(list)
            for m in (config["baseline"], config["network"]):
                arm = solver, m, key
                times = measurements(clock[arm])
                point = points.get(arm, {})
                outcomes["100"].append(point.get("E_arclen"))
                outcomes["100_E_param"].append(point.get("E_param"))
                for endpoint, fixed in (("deadline", None), ("fixed", config["fixed"][m])):
                    outcomes[endpoint].append(deadline_failure(times, config["seconds"], ref, fixed))
                    pref = reference["E_param"].get(key)
                    outcomes[endpoint+"_E_param"].append(
                        deadline_failure(times, config["seconds"], pref, fixed, "E_param")
                        if pref is not None else None)
                if m == config["baseline"] and times is not None:
                    late.append(times[100][0] > config["seconds"])
            for endpoint, values in outcomes.items():
                pairs[solver, endpoint][key] = values
            detail.append(dict(shape=key[0], seed=key[1], solver=solver, outcomes=outcomes))
        # Review #40 M1: share of baseline pairs whose own 100-step time exceeds the deadline;
        # above 10 % the deadline comparison is reported descriptively only.
        share = float(np.mean(late)) if late else None
        over[solver] = dict(over_deadline=int(sum(late)), measured=len(late), share=share,
                            descriptive_only=share is None or share > .10)
    secondary = [dict(solver=s, endpoint=e, **paired_contrast(pairs.get((s, e), {})))
                 for s in SOLVERS for e in ("fixed", "100_E_param", "deadline_E_param")]
    # M2: check direction and significance. Secondary p stays outside F2d.
    primary = contrasts(pairs)
    agree = {}
    for endpoint in ("100", "deadline"):
        main = next(r for r in primary if r["solver"] == "sun" and r["endpoint"] == endpoint)
        alt = next(r for r in secondary if r["solver"] == "sun" and r["endpoint"] == endpoint+"_E_param")
        signs = [np.sign(c.get("estimate", 0.)) for c in (main, alt)]
        agree[endpoint] = bool(signs[0] == signs[1] and signs[0] != 0
                               and (main["holm"] <= .05) == (alt["p"] <= .05))
    return dict(primary=primary, secondary=secondary, baseline_over_deadline=over,
                sun_e_param_agrees=agree, pairs=detail)


# ---------------------------------------------------------------------------------------------
# Exploratory per-cell diagnostics (protocol #25 items 3-4); never part of the F2d family.
# ---------------------------------------------------------------------------------------------
FACTORS = (2., 1.5, 1.1)
METRICS = ("E_arclen", "E_param")
FAMILIES = ("gmm_complex", "gmm", "ana_poly_complex", "ana_poly", "organic")
DENSE_POINTS = 512


def family(name):
    """Generator family from a VAL or CONF25 target name; everything else is a glyph."""
    n = name.removeprefix("conf_").removeprefix("rand_")
    for f in FAMILIES:
        if n.startswith(f+"_") and n[len(f)+1:].isdigit():
            return f
    return "glyph"


def density(name):
    """Independent density unit: A and greek_upper_0 are the same density (P1)."""
    return "A" if name == "greek_upper_0" else name


def _rq():
    if __package__:
        from . import run_prior_quality as rq
    else:
        import run_prior_quality as rq
    return rq


def dense(cp):
    """Evaluate the spline itself at DENSE_POINTS parameters (not the control polygon)."""
    rq = _rq()
    basis = rq.sa.bspline_basis(rq.B.shape[1], DENSE_POINTS)
    return rq.sa.render_control_points(np.asarray(cp, np.float32), basis)


def control_points(xy):
    """Exact control points of a curve rendered with the runner basis (full column rank)."""
    rq = _rq()
    return rq.sa.fit_control_points(np.asarray(xy, np.float32)[None], rq.B)[0]


def references(rows):
    """{(shape, seed): {metric: (R, start)}} with only admissible, positive, finite values."""
    out = defaultdict(dict)
    for r in rows:
        value = float(r["R_frozen"]) if r["R_frozen"] else np.nan
        ok = valid(r) and np.isfinite(value) and value > 0
        target = out[r["shape"], int(r["seed"]), r["layout"]]
        if r["objective"] in target:
            raise ValueError("Duplicate diagnostic reference")
        target[r["objective"]] = (
            value if ok else None, (float(r["start_x"]), float(r["start_y"])))
    return out


def gmm_parameters(shape_set):
    """Known mixture parameters (means, covs, weights) per target; other families are skipped."""
    import json as _json
    rq = _rq()
    cs = rq.confirm_shapes
    if shape_set == "CONF25":
        items = ((name, params) for name, _, _, params in cs.definitions())
    else:
        with cs.ro_db.ro_connect(cs.DB) as db:
            items = [(n, _json.loads(p)) for n, p in db.execute(
                "SELECT DISTINCT shape_name,density_params FROM ergodic_pairs WHERE split='val'")]
    return {n: (p["means"], p["covs"], p["weights"]) for n, p in items
            if isinstance(p, dict) and {"means", "covs", "weights"} <= set(p)}


def _passes(row, r, metric, factor):
    if r is None:
        return None
    e = float(row[metric])
    return int(not valid(row) or not np.isfinite(e) or e > factor*r)


def cell_diagnostics(cell, ref, gmm=None):
    """Per-solver diagnostics of one runner cell (list of row dicts from the cell JSON).

    ``ref`` maps metric -> admissible R_frozen or None. Returns (solver_rows, component_rows).
    """
    rq = _rq()
    meta = cell[0]
    s1 = next(r for r in cell if r["stage"] == "S1")
    if "candidates_cp" not in s1:
        raise ValueError("Cell has no candidate control points; rerun with the current runner")
    cand = np.asarray(s1["candidates_cp"], np.float32)
    # Control: the stored candidates reproduce the stored S1 winner path.
    if np.abs(rq.sa.render_control_points(cand[s1["winner"]], rq.B)
              - np.asarray(s1["winner_xy"])).max() > 1e-5:
        raise ValueError("S1 candidates do not reproduce the stored S1 winner")
    base = next(r for r in cell if r["stage"] == ("S1" if meta["layout"] == "none" else "S2"))
    start = np.array([meta["start_x"], meta["start_y"]], float)
    out, comps = [], []
    for solver in sorted({r["solver"] for r in cell if r["stage"] == "S3"}):
        trace = sorted((r for r in cell if r["solver"] == solver), key=lambda r: r["iterations"])
        at = {r["iterations"]: r for r in trace}
        end = trace[-1]["iterations"]
        row = dict(shape=meta["shape"], seed=meta["seed"], start_seed=meta.get("start_seed"),
                   layout=meta["layout"], method=meta["method"], pool=meta["pool"],
                   solver=solver, end=end, family=family(meta["shape"]),
                   components=None, any_missed_end=None,
                   invalid_end=not valid(at[end]),
                   invalid_100=not valid(at[100]) if 100 in at else None,
                   length_end=float(at[end]["length"]),
                   long_path=bool(at[end]["length"] > rq.LENGTH),
                   s1_winner=s1["winner"], end_winner=at[end]["winner"],
                   winner_switch=bool(s1["winner"] != at[end]["winner"]),
                   init_hash=hashlib.sha256(cand.tobytes()).hexdigest()[:16])
        for metric in METRICS:
            for factor in FACTORS:
                tag = f"{metric}_x{factor:g}"
                for point in (100, end):
                    label = "100" if point == 100 else "end"
                    row[f"fail_{label}_{tag}"] = (_passes(at[point], ref.get(metric), metric, factor)
                                                  if point in at else None)
                r = ref.get(metric)
                hits = [k for k, x in [(0, base)] + sorted(at.items())
                        if r is not None and _passes(x, r, metric, factor) == 0]
                row[f"first_pass_{tag}"] = min(hits) if hits else None
        curve = {0: float(base["E_arclen"]) if valid(base) else np.nan}
        curve.update({k: float(x["E_arclen"]) if valid(x) else np.nan for k, x in at.items()})
        row["stagnation"] = stagnation(curve, end, row["fail_end_E_arclen_x2"])
        # Jerk relative to the S1 path of the *final* winner index (protocol #25 item 3).
        j = at[end]["winner"]
        own = rq.smoothness(rq.sa.render_control_points(cand[j], rq.B))
        for key in ("jerk_constant", "jerk_param"):
            row[f"jerk_ratio_{key}"] = (float(at[end][key])/own[key] if own[key] > 0 else None)
            row[f"jerk_loss_{key}"] = jerk_loss(dict(winner=j, **own), dict(at[end]), key)
        if gmm is not None:
            before = {i: (m, d, s) for i, m, d, s in missed_modes(dense(cand[j]), start, *gmm)}
            after = list(missed_modes(dense(control_points(at[end]["winner_xy"])), start, *gmm))
            for i, miss, dist, small in after:
                comps.append(dict(shape=meta["shape"], seed=meta["seed"], method=meta["method"],
                                  solver=solver, layout=row["layout"], long_path=row["long_path"],
                                  component=i, distance=dist, far=dist >= .5,
                                  small_far=small, missed_s1=before[i][0], missed_end=miss,
                                  transition={(True, False): "found", (False, True): "lost",
                                              (True, True): "kept_missed",
                                              (False, False): "kept_found"}[before[i][0], miss]))
            row["components"] = len(after)
            row["any_missed_end"] = bool(any(m for _, m, _, _ in after)) if after else None
        out.append(row)
    return out, comps


def unit_rate(rows, field):
    """Density-weighted rate: mean over seeds within a density, then mean over densities."""
    units = defaultdict(list)
    for r in rows:
        if r.get(field) is not None:
            units[density(r["shape"])].append(float(r[field]))
    return dict(rate=float(np.mean([np.mean(v) for v in units.values()])) if units else None,
                n=sum(map(len, units.values())), densities=len(units),
                missing=sum(r.get(field) is None for r in rows))


def init_sensitivity(rows):
    """Ratio of highest to lowest valid end value over the three seeds per arm; flags duplicates."""
    groups = defaultdict(dict)
    for r in rows:
        groups[r["solver"], r["method"], r["shape"], r.get("start_seed")][int(r["seed"])] = r
    out = []
    for (solver, method, shape, fixed), by_seed in sorted(groups.items(), key=str):
        values = {s: r["end_value"] for s, r in by_seed.items()}
        out.append(dict(solver=solver, method=method, shape=shape, start_seed=fixed,
                        sensitive=sensitivity(values),
                        duplicates=len(by_seed)-len({r["init_hash"] for r in by_seed.values()})))
    return out


def diagnose(cells_dir, reference_rows, shape_set, pool=16):
    refs = references(reference_rows)
    gmms = gmm_parameters(shape_set)
    rows, comps = [], []
    for path in sorted(Path(cells_dir).glob("*.json")):
        cell = json.loads(path.read_text(encoding="utf-8"))
        meta = cell[0]
        if (meta["pool"], meta["steps"]) != (pool, 16):
            continue
        key = meta["shape"], meta.get("start_seed", meta["seed"]), meta["layout"]
        entry = refs.get(key, {})
        ref = {}
        for metric in METRICS:
            value, start = entry.get(metric, (None, None))
            if start is not None and not np.allclose(start, (meta["start_x"], meta["start_y"]),
                                                     atol=1e-7, rtol=0):
                raise ValueError("Unpaired reference start")
            ref[metric] = value
        r, c = cell_diagnostics(cell, ref, gmms.get(meta["shape"]))
        for x in r:
            final = next(y for y in cell if y["solver"] == x["solver"] and y["iterations"] == x["end"])
            x["end_value"] = float(final["E_arclen"]) if valid(final) else np.nan
        rows += r
        comps += c
    return rows, comps


def diagnose_main(argv):
    parser = argparse.ArgumentParser(description="E2.7 exploratory per-cell diagnostics")
    parser.add_argument("reference", type=Path, help="best_known.csv of the paired E2.0 run")
    parser.add_argument("cells", type=Path, help="cells/ folder of a run_prior_quality curves run")
    parser.add_argument("output", type=Path, help="Output prefix (files must not exist)")
    parser.add_argument("--shape_set", choices=["VAL", "CONF25"], default="VAL")
    parser.add_argument("--pool", type=int, default=16, help="Candidate pool (16 = protocol)")
    args = parser.parse_args(argv)
    with args.reference.open(encoding="utf-8-sig", newline="") as stream:
        rows, comps = diagnose(args.cells, list(csv.DictReader(stream)), args.shape_set, args.pool)
    fields = [k for k in rows[0] if k not in ("end_value",)] if rows else []
    summary = {}
    for solver in SOLVERS:
        for method in sorted({r["method"] for r in rows}):
            arm = [r for r in rows if (r["solver"], r["method"]) == (solver, method)]
            if not arm:
                continue
            strata = dict(all=arm, **{f"family={f}": [r for r in arm if r["family"] == f]
                                      for f in sorted({r["family"] for r in arm})},
                          long_path=[r for r in arm if r["long_path"]],
                          short_path=[r for r in arm if not r["long_path"]])
            summary[f"{solver}/{method}"] = {
                name: {f: unit_rate(group, f) for f in fields
                       if f.startswith(("fail_", "invalid_", "jerk_loss_", "winner_switch", "any_missed"))}
                for name, group in strata.items()}
    out = dict(rows=len(rows), components=len(comps), summary=summary,
               stagnation={f"{r['solver']}/{r['method']}": None for r in rows},
               sensitivity=init_sensitivity(rows))
    for key in out["stagnation"]:
        solver, method = key.split("/")
        cats = [r["stagnation"] for r in rows if (r["solver"], r["method"]) == (solver, method)]
        out["stagnation"][key] = {c: cats.count(c) for c in sorted(set(cats))}
    for suffix, table in (("_cells.csv", rows), ("_components.csv", comps)):
        if table:
            with Path(str(args.output)+suffix).open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
    with Path(str(args.output)+"_summary.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(out, indent=1, default=str))


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "diagnose":
        return diagnose_main(sys.argv[2:])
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
