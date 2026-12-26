"""Lightweight independent checks of the stored primary tables for review 136.

Only ordinary CSV files are read. No solver imports, model loading or recomputation
of already completed missions. Run from the local checkout with pytest.
"""
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
import statistics

import pytest

ROOT = Path(__file__).resolve().parents[3] / "Kontext/2026-12-19_autonome_forschung"
RUNS = ROOT / "runs"


def read(path):
    if not path.exists():
        pytest.skip(f"Local results unavailable: {path.name}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_holm(rows, field):
    adjusted = 0.0
    for i, row in enumerate(sorted(rows, key=lambda x: float(x[field]))):
        adjusted = max(adjusted, min(1.0, float(row[field]) * (len(rows) - i)))
        assert float(row["p_holm"]) == pytest.approx(adjusted, abs=1e-12)


def rank_tail(n, score):
    """Exact lower tail of the sum of positive ranks without zeros or ties."""
    counts = [1] + [0] * score
    for j in range(1, n + 1):
        for i in range(score, j - 1, -1):
            counts[i] += counts[i - j]
    return sum(counts) / 2**n


def signed_rank_lower(values):
    """Direct Wilcoxon calculation with average ranks, excluding zeros."""
    data = sorted((x for x in values if x), key=abs)
    if not data:
        return 1.0
    counts = Counter(map(abs, data))
    # Double all ranks so that midranks remain integral.
    rank, offset = {}, 0
    for magnitude, count in counts.items():
        rank[magnitude] = 2 * offset + count + 1
        offset += count
    weights = [rank[abs(x)] for x in data]
    score = sum(w for x, w in zip(data, weights) if x > 0)
    if len(counts) == len(data):
        return rank_tail(len(data), score // 2)
    if len(data) <= 13:
        sums = [0]
        for w in weights:
            sums += [s + w for s in sums]
        return sum(s <= score for s in sums) / len(sums)
    # Null sign variance = sum of squared ranks / 4. No continuity correction.
    z = (2 * score - sum(weights)) / math.sqrt(sum(w**2 for w in weights))
    return 0.5 * math.erfc(-z / math.sqrt(2))


def tost_p(values, margin):
    """Integrate the t density with t = sqrt(df) tan(theta) and a cosine recurrence."""
    df = len(values) - 1
    se = statistics.stdev(values) / math.sqrt(len(values))
    t = (abs(statistics.mean(values)) - math.log1p(margin)) / se

    def integral(angle, power):
        if power == 0:
            return angle
        if power == 1:
            return math.sin(angle)
        edge = math.sin(angle) * math.cos(angle)**(power - 1)
        return (edge + (power - 1) * integral(angle, power - 2)) / power

    angle = math.atan(t / math.sqrt(df))
    return 0.5 + 0.5 * integral(angle, df - 1) / integral(math.pi / 2, df - 1)


def test_conf25_medians_holm_and_missing_target():
    folder = RUNS / "e1_6_conf/analysis"

    def index(path):
        rows = read(folder / path)
        keyed = {(r["kernel"], r["method"], r["shape"], r["seed"]): r for r in rows}
        assert len(rows) == len(keyed) == 1200
        return keyed

    missions = index("missions.csv")
    energy = index("stats_truth/e_truth.csv")
    rounds = index("stats_info/mission_recovery.csv")
    assert missions.keys() == energy.keys() == rounds.keys()
    assert all(12 <= int(r["n_rounds"]) <= 20 for r in missions.values())
    short = {k for k, r in missions.items() if float(r["final_cum_dist"]) < 60}
    assert short == {("ak", "old500@0", "conf_ana_poly_complex_900011", str(i)) for i in range(3)}
    assert short == {k for k, r in energy.items() if not math.isfinite(float(r["Earc_60"]))}

    def value(key, family):
        if family == "E1e_logE60":
            return math.log(float(energy[key]["Earc_60"]))
        if family.startswith("E1f"):
            return float(rounds[key]["k90"])
        m = missions[key]
        return float(m["time90"]) if m["rec90"] == "True" else 60

    groups = defaultdict(list)
    for path in ("stats_directional/f1_directional.csv", "stats/f1_raw.csv",
                 "stats_truth_conf/raw_vs_baselines_directional.csv", "stats_info_conf/rmrt90_directional.csv"):
        for r in read(folder / path):
            family = r["family"]
            if "position" in r:
                kernel, a, b = r["position"].split(" | ")
            else:
                kernel, a, b = r["kernel"], r["method_a"], r["method_b"]
            diffs = defaultdict(list)
            for key in missions:
                if key[:2] == (kernel, a):
                    diff = value(key, family) - value((kernel, b, *key[2:]), family)
                    if math.isfinite(diff):
                        diffs[key[2]].append(diff)
            assert len(diffs) == int(r["n_units"]) and all(len(z) == 3 for z in diffs.values())
            units = [statistics.mean(z) for z in diffs.values()]
            estimate = float(r.get("conf_median", r.get("median_diff")))
            assert statistics.median(units) == pytest.approx(estimate, abs=1e-10)
            if len(units) < 25:
                assert len(units) == 24 and max(units) < 0 and float(r["p_one_sided"]) == 1
                assert float(r["p_worst_rank"]) == rank_tail(25, 25)
            else:
                direction = r.get("val_direction", "lower")
                if family.startswith("E1f"):
                    units = [round(x, 12) for x in units]
                if direction == "higher":
                    units = [-x for x in units]
                expected = 1.0 if direction == "none" else signed_rank_lower(units)
                assert float(r["p_one_sided"]) == pytest.approx(expected, abs=1e-12), (family, kernel, a, b)
            groups[family].append(r)
    assert sorted(map(len, groups.values())) == [4, 10, 10, 12, 12, 12]
    for rows in groups.values():
        check_holm(rows, "p_one_sided")


def test_v2_budget_and_e26_dispersion():
    def cells(run):
        data = defaultdict(lambda: defaultdict(dict))
        for r in read(RUNS / run / "timing.csv"):
            if r["pool"] != "16":
                continue
            k = r["method"], int(r["steps"]), int(r["iterations"])
            reps = data[k][r["shape"]]
            assert r["repeat"] not in reps
            reps[r["repeat"]] = float(r["measured_seconds"])
        for panel in data.values():
            assert len(panel) == 10 and all(set(x) == {"0", "1", "2"} for x in panel.values())
        return data

    times = {}
    for (model, steps, k), panel in cells("e6_2_time_val").items():
        assert steps == 16
        times[model, k] = statistics.median(statistics.median(x.values()) for x in panel.values())
    assert len(times) == 36
    for split in ("val", "conf"):
        for r in read(ROOT / f"w6/v2_{split}/v2_primary.csv"):
            if r["family"] != "V2b":
                continue
            a, b = r["a"], r["b"]
            target = times[b, 25]
            ratio = times[a, 0] / times[b, 0]
            assert ratio <= 0.6 and ratio == pytest.approx(float(r["raw_time_factor"]))
            assert target == pytest.approx(float(r["seconds"]))
            lo, hi = next((i, j) for i, j in ((0, 25), (25, 100), (100, 500))
                          if times[a, i] <= target < times[a, j])
            affordable = lo + (hi - lo) * (target - times[a, lo]) / (times[a, hi] - times[a, lo])
            assert affordable == pytest.approx(float(r["k_equal_time"]))
            assert max(k for k in (0, 10, 25, 35, 50, 75, 100, 150, 200, 300)
                       if k <= affordable) == int(r["it_a"])

    ratios = []
    for (_, _, k), panel in cells("e2_6_time_val").items():
        if k == 0:
            values = [t for reps in panel.values() for t in reps.values()]
            ratios.append(max(values) / min(values))
    assert len(ratios) == 15 and min(ratios) > 2
    assert (round(min(ratios), 2), round(max(ratios), 2)) == (2.32, 28.06)


def curve_index(mode, paths):
    arms = defaultdict(dict)
    for path in paths:
        csv_path = RUNS / path / "curves.csv"
        if not csv_path.exists():
            pytest.skip(f"Local curves unavailable: {path}")
        with csv_path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            fields = next(reader)
            stage = fields.index("stage")
            for row in reader:
                if mode == "steps" and (row[7] not in ("16", "100") or row[stage + 2] != "25"):
                    continue
                if row[stage + 2] not in ("0", "25", "75", "100", "200"):
                    continue
                if row[stage:stage+2] not in (["S3", "adam"], ["S2" if mode == "obs" else "S1", "none"]):
                    continue
                r = dict(zip(fields, row))
                key = r["shape"], r["seed"], r["layout"]
                arm = r["method"], r["pool"], r["steps"], r["iterations"]
                assert key not in arms[arm]
                arms[arm][key] = r["feasible"] == "True", float(r["E_arclen"]), r["start_x"], r["start_y"]
    return arms


@pytest.mark.parametrize("mode,paths,table", [
    ("steps", ["e2_6_steps_val"], "e2_main/steps_val/primary.csv"),
    ("ood", ["e2_3_stress"], "e2_main/ood_stress/primary.csv"),
    ("obs", ["e2_3_" + name for name in ("dice6", "u_trap", "diagonal_barrier", "narrow_gate")],
     "e2_main/obstacles_val/primary.csv"),
    ("v2", ["e6_2_cfg_val"], "w6/v2_val/v2_primary.csv"),
    ("v2", ["e6_2_cfg_conf"], "w6/v2_conf/v2_primary.csv"),
])
def test_primary_tables(mode, paths, table):
    arms = curve_index(mode, paths)
    groups = defaultdict(list)
    for r in read(ROOT / table):
        pool = r.get("pool", "16")
        x = arms[r["a"].split()[0], pool, "16", r.get("it_a", r.get("iterations"))]
        y = arms[r["b"].split()[0], pool, "100" if mode == "steps" else "16", r.get("it_b", r.get("iterations"))]
        assert x.keys() == y.keys() and len(x) == int(r["n_pairs"])
        diffs = defaultdict(list)
        for key, (ok_a, a, sx, sy) in x.items():
            ok_b, b, tx, ty = y[key]
            assert (sx, sy) == (tx, ty)
            shape = key[0]
            unit = "A" if shape == "greek_upper_0" else shape
            if mode == "ood":
                unit = shape.split("_")[1], shape.split("_")[-1]
            score = math.log(a / b)
            if mode == "obs":
                score = int(ok_a) - int(ok_b) if ok_a != ok_b else ((b > a) - (b < a) if ok_a else 0)
            diffs[unit].append(score)
        vals = [statistics.mean(z) for z in diffs.values()]
        assert len(vals) == int(r["n_units"])
        assert statistics.median(vals) == pytest.approx(float(r["median_diff"]), abs=1e-10)
        if mode in ("steps", "ood"):
            margin = math.log(1.1) if mode == "steps" else 0
            ranks = sorted((v - margin for v in vals), key=abs)
            assert len(set(map(abs, ranks))) == len(ranks) and 0 not in ranks
            pos = sum(i for i, v in enumerate(ranks, 1) if v > 0)
            neg = sum(i for i, v in enumerate(ranks, 1) if v < 0)
            p = rank_tail(len(vals), pos) if mode == "steps" else 2 * rank_tail(len(vals), min(pos, neg))
            assert p == pytest.approx(float(r["p"]), abs=1e-12)
        if r["family"] == "V2b":
            assert max(vals) < 0 and float(r["p_one_sided"]) == 2**-len(vals)
        if r["family"] == "V2a":
            assert tost_p(vals, float(r["margin"])) == pytest.approx(float(r["p_tost"]), abs=1e-12)
        if mode == "obs":
            p = min(1.0, 2 * min(signed_rank_lower(vals), signed_rank_lower([-v for v in vals])))
            assert p == pytest.approx(float(r["p"]), abs=1e-12)
        groups[r["family"]].append(r)
    assert sum(map(len, groups.values())) == (3 if mode == "steps" else 6)
    for family, rows in groups.items():
        check_holm(rows, {"V2a": "p_tost", "V2b": "p_one_sided"}.get(family, "p"))
