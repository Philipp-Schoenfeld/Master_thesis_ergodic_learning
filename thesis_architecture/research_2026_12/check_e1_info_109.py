"""Independent read-only audit of VAL E1.1f. Run from the repository root."""
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path("Kontext/2026-12-19_autonome_forschung")
RUN = ROOT / "runs/e1_1_main_val"
OUT = ROOT / "e1_1f_reviewed"


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return tuple(row[c] for c in ("kernel", "method", "shape", "seed"))


def units(values):
    names, densities = defaultdict(list), defaultdict(list)
    for (shape, _), v in sorted(values.items()):
        names[shape].append(v)
    for name, vs in names.items():
        densities["A" if name == "greek_upper_0" else name].append(np.mean(vs))
    return np.array([np.mean(densities[d]) for d in sorted(densities)])


def check(x, y):
    assert math.isclose(float(x), float(y), abs_tol=1e-10, rel_tol=1e-10), (x, y)


def main(out_dir):
    rounds = defaultdict(list)
    for row in read(RUN / "analysis/rounds_info.csv"):
        rounds[key(row)].append(row)
    meta = {key(r): r for r in read(RUN / "analysis/missions.csv")}
    results = {key(r): r for r in read(out_dir / "mission_recovery.csv")}
    assert len(rounds) == 2100 and rounds.keys() == meta.keys() == results.keys()
    rmrt, rates, change, error = (defaultdict(dict) for _ in range(4))
    for idx, rows in rounds.items():
        group, pair = idx[:2], idx[2:]
        rows.sort(key=lambda r: int(r["round"]))
        assert [int(r["round"]) for r in rows] == list(range(len(rows)))
        assert 12 <= len(rows) <= 20
        out = results[idx]
        assert all(r["contended"] == meta[idx]["contended"] == out["contended"] for r in rows)
        h0, ref = (float(meta[idx][c]) for c in ("H0", "H_ref"))
        assert h0 > ref
        for t in (75, 90, 95):
            hit = [float(r["hellinger_end"]) <= h0 - t / 100 * (h0 - ref) for r in rows]
            first = next((i for i, ok in enumerate(hit[:12], 1) if ok), None)
            assert (out[f"hit{t}"] == "True") == (first is not None)
            check(out[f"kfirst{t}"], first or 12)
            for k, suffix in [(12, ""), (len(rows), "_all"), (6, "_K6"), (8, "_K8"), (10, "_K10")]:
                limit = min(12, k)
                last_bad = max((i for i, ok in enumerate(hit[:k], 1) if not ok), default=0)
                assert (out[f"rec{t}{suffix}"] == "True") == (last_bad < limit)
                value = min(last_bad + 1, limit)
                check(out[f"k{t}{suffix}"], value)
                if t == 90 and not suffix:
                    rmrt[group][pair] = value
        change[group][pair] = sum(float(r["belief_change"]) for r in rows[:12])
        error[group][pair] = float(rows[11]["hellinger_end"])
        for phase, lo, hi in [(f"round_{k}", k, k) for k in range(1, 13)] + [
                ("rounds_1-3", 1, 3), ("rounds_4-8", 4, 8), ("rounds_9-12", 9, 12), ("rounds_1-12", 1, 12)]:
            part = rows[lo - 1:hi]
            for col in ("info_gain", "belief_change", "hellinger_drop"):
                total = sum(float(r[col]) for r in part)
                for field, den in [("per_length", "realized_len"), ("per_plan_s", "t_plan")]:
                    if den == "t_plan" and out["contended"] == "True":
                        continue
                    rates[group, phase, col, field][pair] = total / sum(float(r[den]) for r in part)
    for row in read(out_dir / "recovery_rounds.csv"):
        if float(row["threshold"]) == .9:
            u = units(rmrt[row["kernel"], row["method"]])
            assert len(u) == 24
            check(row["rmrt"], np.mean(u))
    families = defaultdict(list)
    for row in read(out_dir / "contrasts_rmrt90.csv"):
        a, b = [rmrt[row["kernel"], row[c]] for c in ("method_a", "method_b")]
        assert a.keys() == b.keys() and len(a) == 75
        d = units({k: a[k] - b[k] for k in a})
        check(row["median_diff"], np.median(d))
        check(row["mean_diff"], np.mean(d))
        # Integer sixths preserve tied magnitudes for the duplicated density.
        p = wilcoxon(np.rint(6 * d[d != 0])).pvalue
        check(row["p"], p)
        families[row["family"]].append((p, float(row["p_holm"])))
    for fam, size in (("R1", 10), ("R2", 18)):
        adj = 0
        assert len(families[fam]) == size
        for i, (p, stored) in enumerate(sorted(families[fam])):
            adj = min(1., max(adj, (size - i) * p))
            check(stored, adj)
    table = read(out_dir / "rates.csv")
    assert len(table) == 28 * 16 * 5
    for r in table:
        if r["measure"] not in ("info_gain", "belief_change", "hellinger_drop"):
            continue
        for field in ("per_length", "per_plan_s"):
            v = rates[(r["kernel"], r["method"]), r["phase"], r["measure"], field]
            check(r[field], np.median(units(v)))
            if field == "per_plan_s":
                assert len(v) == int(r["n_missions_timed"]) and len(units(v)) == int(r["n_units_timed"])
    for r in read(out_dir / "agreement.csv"):
        if r["measure"] == "belief_change_sum":
            groups = sorted(g for g in error if g[0] == r["kernel"] and
                            (r["subset"] == "all" or g[1] not in {"rw", "selfsup@0", "selfsup+A25"}))
            x, y = [np.stack([units(data[g]) for g in groups]).T for data in (error, change)]
            check(r["rho_median"], np.median([spearmanr(-a, b).statistic for a, b in zip(x, y)]))
    print("Validated 2100 histories, 28 RMRT90 cells, 28 Holm contrasts, length and planning rates, KL ranks.")
    print("AK igreedy RMRT90:", np.mean(units(rmrt["ak", "igreedy"])))
    print("AK igreedy first three rounds, nats per length:",
          np.median(units(rates[("ak", "igreedy"), "rounds_1-3", "info_gain", "per_length"])))
    check_ak(rounds, results)


def check_ak(rounds, results):
    """Direct log determinant under each fitted AK, independent of the gain helper."""
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from research_2026_12.run_blind_missions import make_belief
    torch.set_num_threads(1)
    idx = ("ak", "igreedy", "A", "0")
    with np.load(RUN / "missions/ak/A/s0__igreedy.npz") as z, torch.no_grad():
        for k in range(12):
            prefix = f"ak_r{k}__"
            state = {n[len(prefix):]: z[n] for n in z.files if n.startswith(prefix)}
            assert state
            model = make_belief("ak", .05, .08, "cpu", state)
            xy = torch.as_tensor(z["obs_xy"][z["obs_round"] <= k], dtype=torch.float64)
            cov = model._k(xy, xy).numpy() / .05**2 + np.eye(len(xy))
            old = int(np.sum(z["obs_round"] < k))
            total = np.linalg.slogdet(cov)[1] / 2
            check(rounds[idx][k]["info_gain"], total - np.linalg.slogdet(cov[:old, :old])[1] / 2)
        check(results[idx]["ig_total"], total)
        print("AK igreedy A seed 0, round 12 kernel:", total, "sum of increments:",
              sum(float(r["info_gain"]) for r in rounds[idx][:12]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="directory with the analysis tables to audit")
    main(parser.parse_args().out)
