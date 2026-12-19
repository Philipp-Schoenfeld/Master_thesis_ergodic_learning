"""E2.0 frozen independent Adam restarts, separately optimized for each metric."""
import json
import statistics

import run_prior_quality as rq


def reference(a, method, n, steps, phi, start, streams, obstacle, walls):
    coeffs = rq.sa.compute_phi_k(phi)
    methods = ["ray"]*4 + ["dit630"]*2 + ["rw"]*2
    for i, init in enumerate(methods * (2 if a.stability else 1)):
        rs = rq.rng_streams.RngStreams(f"RQ2-ref-{i}", streams.shape, streams.seed)
        _, _, cp, calls, seconds = rq.initial(a, init, n, steps, phi, start, rs, obstacle)
        for metric in ("E_param", "E_arclen"):
            k, x = next(rq.solve("adam", cp, phi, coeffs[0], start, a.budgets, a.device,
                                 arc=metric == "E_arclen", obstacle=obstacle, record=False))
            yield dict(restart=i, init=init, objective=metric, iterations=k,
                       polish_grad_calls=calls, polish_seconds=seconds,
                       **rq.describe(x, coeffs, start, obstacle, walls, metric=metric))


def minima(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("shape", "seed", "layout", "objective"))
        groups.setdefault(key, []).append(row)
    for group in groups.values():
        metric = group[0]["objective"]
        eligible = [r for r in group if r["feasible"] or r["layout"] == "none"]
        best = min(eligible or group, key=lambda r: r[metric])
        yield dict(best, restarts=len(group), R_frozen=best[metric] if eligible else None)


def stability(best):
    for metric in ("E_param", "E_arclen"):
        paired = [r for r in best if r["objective"] == metric]
        gains = [1-r["R_frozen"]/r["R_"+metric] for r in paired
                 if r["R_frozen"] is not None and r["R_"+metric] is not None]
        median = statistics.median(gains) if gains else None
        yield dict(metric=metric, pairs=len(gains), total=len(paired), median_gain=median,
                   escalate=median > .05 if median is not None else None)


if __name__ == "__main__":
    folder, data = rq.run("reference", reference)
    best = list(minima(data))
    rq.write_csv(folder/"best_known.csv", best)
    status = json.loads((folder/"status.json").read_text())
    if best and "R_E_param" in best[0] and status["total_cells"] == status["complete_cells"]:
        rq.write_csv(folder/"stability.csv", list(stability(best)))

