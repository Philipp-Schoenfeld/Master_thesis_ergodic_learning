"""E2.7-P peak test analysis (decisions.md 20.12.2026 04:34), CPU only, descriptive.

Primary (within this test only): side mode missed by the E_arclen winner after 100 solver steps,
frozen arms per solver from e2_7/val_freeze.json. Secondary: S1 path of the same candidate index,
transitions S1 -> 100, both energies, length, feasibility, and the miss at the deadline-matched
fixed budget of the frozen arms. Weighting: mean over seeds per configuration, then equal weight
per direction; rotations are not independent shapes, so no p-values are reported, only the
range over directions and sign counts.

Usage (from the repository root):
  python thesis_architecture/research_2026_12/analyze_peaks.py <run_dir> <val_freeze.json> <out_prefix>
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from research_2026_12 import analyze_e27 as ae
from research_2026_12 import peak_shapes as ps

PRIMARY_BUDGET = 100


TRANSITION = {(True, False): "found", (False, True): "lost",
              (True, True): "kept_missed", (False, False): "kept_found"}


def misses(dense_xy, start, gmm):
    """(side missed, main missed) for a densely evaluated spline, via analyze_e27.missed_modes."""
    found = {i: miss for i, miss, _, _ in ae.missed_modes(dense_xy, start, *gmm)}
    if ps.SIDE not in found or ps.MAIN not in found:
        raise ValueError("Both peak components must be isolated")
    return found[ps.SIDE], found[ps.MAIN]


def cell_rows(cell):
    """Per-checkpoint rows of one cell (S1 winner and every solver checkpoint).

    Mirrors analyze_e27.cell_diagnostics (same S1 reconstruction check, the S1 path of the
    *same* candidate index as the checkpoint winner, the same dense spline evaluation), but at
    every checkpoint: cell_diagnostics only looks at the last checkpoint and does not set its
    fail_end_* fields when the last checkpoint is exactly 100 (E2.7 always ends at 600/1000).
    """
    meta = cell[0]
    if meta["layout"] != "none":
        raise ValueError("PEAK36 runs have no obstacles")
    gmm = ps.gmm_parameters()[meta["shape"]]
    angle, weight = ps.info(meta["shape"])
    start = np.array([meta["start_x"], meta["start_y"]], float)
    if np.abs(start - ps.start_of(meta["shape"])).max() > 1e-6:
        raise ValueError("Cell start is not the main centre")
    s1 = next(r for r in cell if r["stage"] == "S1")
    cand = np.asarray(s1["candidates_cp"], np.float32)
    rq = ae._rq()
    if np.abs(rq.sa.render_control_points(cand[s1["winner"]], rq.B)
              - np.asarray(s1["winner_xy"])).max() > 1e-5:
        raise ValueError("S1 candidates do not reproduce the stored S1 winner")
    s1_miss = [misses(ae.dense(c), start, gmm)[0] for c in cand]
    base = dict(shape=meta["shape"], angle=angle, weight=weight, seed=meta["seed"],
                method=meta["method"], pool=meta["pool"], steps=meta["steps"])
    out = []
    for row in cell:
        if row["stage"] not in ("S1", "S3"):
            continue
        miss, main_miss = misses(ae.dense(ae.control_points(row["winner_xy"])), start, gmm)
        before = s1_miss[row["winner"]]
        out.append(dict(base, solver=row["solver"] if row["stage"] == "S3" else "S1",
                        iterations=row["iterations"], winner=row["winner"],
                        miss_side=int(miss), miss_main=int(main_miss),
                        miss_side_s1_same_index=int(before),
                        transition=TRANSITION[before, miss] if row["stage"] == "S3" else None,
                        pool_miss_s1=float(np.mean(s1_miss)),
                        E_param=row["E_param"], E_arclen=row["E_arclen"], length=row["length"],
                        feasible=int(ae.valid(row)), start_error=row["start_error"]))
    return out


def config_means(rows, field):
    """{(solver, method, iterations, weight, angle): seed mean of field}."""
    groups = defaultdict(list)
    for r in rows:
        if r[field] is not None:
            groups[r["solver"], r["method"], r["iterations"], r["weight"], r["angle"]].append(float(r[field]))
    return {k: float(np.mean(v)) for k, v in groups.items()}


def summarize(rows, fields=("miss_side", "miss_main", "miss_side_s1_same_index", "pool_miss_s1", "E_arclen", "E_param", "length", "feasible")):
    """Per (solver, method, iterations, weight): mean over directions of the seed means,
    plus min/max over directions; energies and length also as median over all cells."""
    out = []
    keys = sorted({(r["solver"], r["method"], r["iterations"], r["weight"]) for r in rows}, key=str)
    for field in fields:
        means = config_means(rows, field)
        for solver, method, it, weight in keys:
            vals = [v for (s, m, i, w, _), v in means.items() if (s, m, i, w) == (solver, method, it, weight)]
            raw = [float(r[field]) for r in rows if (r["solver"], r["method"], r["iterations"],
                                                     r["weight"]) == (solver, method, it, weight)]
            if not vals:
                continue
            out.append(dict(solver=solver, method=method, iterations=it, weight=weight, field=field,
                            directions=len(vals), cells=len(raw), mean=float(np.mean(vals)),
                            dir_min=float(np.min(vals)), dir_max=float(np.max(vals)),
                            median_cells=float(np.median(raw))))
    return out


def contrasts(rows, choices):
    """Frozen arm contrasts per solver: network minus baseline side-miss rate (seed means),
    at the primary budget (both arms) and at the fixed deadline budgets of the frozen arms."""
    means = config_means(rows, "miss_side")
    out = []
    for solver, choice in choices.items():
        base, net = choice["baseline"], choice["network"]
        plans = [("primary_100", PRIMARY_BUDGET, PRIMARY_BUDGET),
                 ("fixed_deadline", choice["fixed"][base], choice["fixed"][net])]
        for label, kb, kn in plans:
            for weight in (*ps.WEIGHTS, "all"):
                ws = ps.WEIGHTS if weight == "all" else (weight,)
                pairs = [(means.get((solver, base, kb, w, a)), means.get((solver, net, kn, w, a)))
                         for w in ws for a in ps.ANGLES]
                complete = [(b, n) for b, n in pairs if b is not None and n is not None]
                if not complete:
                    continue
                b, n = map(np.array, zip(*complete))
                d = n - b
                out.append(dict(solver=solver, contrast=label, weight=weight, baseline=base,
                                network=net, baseline_iterations=kb, network_iterations=kn,
                                configs=len(complete), missing=len(pairs)-len(complete),
                                miss_baseline=float(b.mean()), miss_network=float(n.mean()),
                                diff=float(d.mean()), dir_min_diff=float(d.min()),
                                dir_max_diff=float(d.max()), network_better=int((d < 0).sum()),
                                ties=int((d == 0).sum()), network_worse=int((d > 0).sum())))
    return out


def envelope(rows):
    """Best observed path per configuration and metric (over seeds, methods, solvers,
    checkpoints; feasible rows only) and whether it misses the side mode. If the best-known
    path also misses, a miss is consistent with the truncated ergodic metric, not a solver error.
    This is a best-known value from this run, not an optimum (P9)."""
    out = []
    for metric in ("E_arclen", "E_param"):
        best = {}
        for r in rows:
            key = r["weight"], r["angle"]
            if r["feasible"] and (key not in best or float(r[metric]) < float(best[key][metric])):
                best[key] = r
        for (weight, angle), r in sorted(best.items()):
            visit = [x for x in rows if (x["weight"], x["angle"]) == (weight, angle)
                     and x["feasible"] and not x["miss_side"]]
            tied = any(x["feasible"] and (x["weight"], x["angle"]) == (weight, angle)
                       and x["miss_side"] != r["miss_side"] and x[metric] == r[metric]
                       for x in rows)
            out.append(dict(metric=metric, weight=weight, angle=angle, best=float(r[metric]),
                            best_misses_side=None if tied else r["miss_side"], best_source=r.get("source"),
                            best_method=r["method"],
                            best_solver=r["solver"], best_iterations=r["iterations"],
                            best_visiting=min((float(x[metric]) for x in visit), default=None)))
    return out


def envelope_classes(env, metric="E_arclen", quorum=8):
    """Per side weight: 'visit_optimal' if the best-known path visits the side mode in at least
    ``quorum`` of the 12 directions, 'miss_optimal' if it misses in at least ``quorum``, else
    'ambiguous' (interpretation rule, decisions.md 22.12.2026)."""
    out = {}
    for weight in ps.WEIGHTS:
        flags = [e["best_misses_side"] for e in env if e["metric"] == metric and e["weight"] == weight]
        if len(flags) != len(ps.ANGLES):
            out[weight] = "incomplete"
        elif flags.count(0) >= quorum:
            out[weight] = "visit_optimal"
        elif flags.count(1) >= quorum:
            out[weight] = "miss_optimal"
        else:
            out[weight] = "ambiguous"
    return out


def transition_table(rows):
    """Counts of S1(same index) -> checkpoint transitions of the side mode, per checkpoint."""
    counts = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r["transition"] is not None:
            counts[r["solver"], r["method"], r["iterations"], r["weight"]][r["transition"]] += 1
    return [dict(solver=s, method=m, iterations=i, weight=w, **{k: c.get(k, 0) for k in
                 TRANSITION.values()}, cells=sum(c.values()))
            for (s, m, i, w), c in sorted(counts.items(), key=str)]


def write(path, rows):
    if not rows:
        return
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_panel(rows, cfg):
    """Reject partial or duplicated cells before taking seed means."""
    points = [("S1", 0)] + [(s, k) for s in cfg["solvers"]
                            for k in ae._rq().checkpoints(s, cfg["budgets"])]
    expected = Counter(product(cfg["targets"], cfg["seeds"], cfg["methods"], points))
    actual = Counter((r["shape"], r["seed"], r["method"], (r["solver"], r["iterations"]))
                     for r in rows)
    if actual != expected or any(n != 1 for n in expected.values()):
        raise ValueError("Incomplete or duplicated PEAK36 panel relative to manifest")


def load_run(run_dir, pool=16, steps=16):
    manifest = json.loads((Path(run_dir)/"manifest.json").read_text(encoding="utf-8"))
    if manifest["identity"]["config"]["shape_set"] != "PEAK36":
        raise ValueError("Not a PEAK36 run: "+str(run_dir))
    rows = []
    for path in sorted((Path(run_dir)/"cells").glob("*.json")):
        cell = json.loads(path.read_text(encoding="utf-8"))
        if (cell[0]["pool"], cell[0]["steps"]) != (pool, steps):
            continue
        rows += [dict(r, source=Path(run_dir).name) for r in cell_rows(cell)]
    if not rows:
        raise ValueError("No matching cells in "+str(run_dir))
    check_panel(rows, manifest["identity"]["config"])
    return rows


def analyze(run_dir, freeze, pool=16, steps=16, envelope_runs=()):
    """Main run for all endpoints; extra runs (e.g. long Adam) only widen the best-known envelope."""
    choices = json.loads(Path(freeze).read_text(encoding="utf-8"))["choices"]
    rows = load_run(run_dir, pool, steps)
    extra = [r for d in envelope_runs for r in load_run(d, pool, steps)]
    env = envelope(rows + extra)
    classes = {m: envelope_classes(env, m) for m in ("E_arclen", "E_param")}
    contrast = contrasts(rows, choices)
    for c in contrast:
        for m in classes:
            c["envelope_class_"+m] = classes[m].get(c["weight"])
    return rows, summarize(rows), contrast, transition_table(rows), env


def main(argv=None):
    p = argparse.ArgumentParser(description="E2.7-P peak test analysis (descriptive)")
    p.add_argument("run_dir", type=Path, help="run_prior_quality curves run with --shape_set PEAK36")
    p.add_argument("freeze", type=Path, help="e2_7/val_freeze.json (frozen arms per solver)")
    p.add_argument("output", type=Path, help="Output prefix; files must not exist")
    p.add_argument("--pool", type=int, default=16)
    p.add_argument("--envelope_runs", type=Path, nargs="*", default=(),
                   help="Further PEAK36 runs used only for the best-known envelope")
    a = p.parse_args(argv)
    rows, summary, contrast, trans, env = analyze(a.run_dir, a.freeze, a.pool,
                                                  envelope_runs=a.envelope_runs)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    for suffix, data in (("cells", rows), ("summary", summary), ("contrast", contrast),
                         ("transitions", trans), ("envelope", env)):
        write(a.output.with_name(a.output.name+f"_{suffix}.csv"), data)
    for c in contrast:
        if c["weight"] == "all":
            print(f"{c['solver']:5s} {c['contrast']:15s} {c['baseline']}@{c['baseline_iterations']} "
                  f"{c['miss_baseline']:.3f} vs {c['network']}@{c['network_iterations']} "
                  f"{c['miss_network']:.3f} (better/tie/worse {c['network_better']}/{c['ties']}/"
                  f"{c['network_worse']})")


if __name__ == "__main__":
    main()
