"""Independent recomputation of the E1.4 tables (review 136, non-author check).

Reads missions.csv and horizons.csv only and does not import the analysis modules under review.
The signed-rank test is the separate implementation in test_review_136.py.
"""
from collections import defaultdict
import csv
import math
from pathlib import Path
import statistics
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_review_136 import ROOT, RUNS, check_holm, read, signed_rank_lower  # noqa: E402

RUN_IDS = ("e1_1_main_val", "e1_4_factorial_val")


def two_sided(values):
    # Averages over seeds of integer distances: round away the last bits so that ties stay ties.
    values = [round(v, 12) for v in values]
    return min(1.0, 2 * min(signed_rank_lower(values), signed_rank_lower([-v for v in values])))


@pytest.fixture(scope="module")
def data():
    """{(kernel, method): {endpoint: {(shape, seed): value}}} and the short missions per cell."""
    out, short = defaultdict(lambda: defaultdict(dict)), defaultdict(int)
    for run in RUN_IDS:
        folder = RUNS / run / "analysis"
        for r in read(folder / "missions.csv"):
            cell, key = (r["kernel"], r["method"]), (r["shape"], r["seed"])
            assert key not in out[cell]["RMDT90"]
            out[cell]["RMDT90"][key] = float(r["time90"]) if r["rec90"] == "True" else 60.0
            out[cell]["rec90"][key] = float(r["rec90"] == "True")
            short[cell] += float(r["last_observed"]) < 60
        sums = defaultdict(list)
        with (folder / "horizons.csv").open(encoding="utf-8", newline="") as stream:
            for r in csv.DictReader(stream):
                if 1 <= float(r["D"]) <= 60 and r["hellinger"] not in ("", "nan"):
                    sums[r["kernel"], r["method"], r["shape"], r["seed"]].append(float(r["hellinger"]))
        for (k, m, s, j), v in sums.items():
            out[k, m]["H_mean"][s, j] = math.fsum(v) / len(v)
    assert len(out) == 50 and all(len(c["RMDT90"]) == len(c["H_mean"]) == 75 for c in out.values())
    return out, short


def units(data, kernel, terms, endpoint):
    """Signed sum per mission, mean over seeds per name, then A and greek_upper_0 merged."""
    names = defaultdict(list)
    for shape, seed in data[kernel, terms[0][1]][endpoint]:
        names[shape].append(sum(w * data[kernel, m][endpoint][shape, seed] for w, m in terms))
    assert len(names) == 25 and all(len(v) == 3 for v in names.values())
    merged = defaultdict(list)
    for shape, v in names.items():
        merged["A" if shape == "greek_upper_0" else shape].append(statistics.fmean(v))
    return [statistics.fmean(v) for v in merged.values()]


def test_primary_interactions(data):
    values, short = data
    families = defaultdict(list)
    for r in read(RUNS / "e1_4_factorial_val/analysis/factorial/e14_primary.csv"):
        net = r["net"]
        terms = [(1, f"{net}+A100"), (-1, "lin+A100"), (-1, f"{net}@0"), (1, "lin@0")]
        u = units(values, r["kernel"], terms, r["endpoint"])
        assert len(u) == int(r["n_units"]) == 24
        assert statistics.median(u) == pytest.approx(float(r["median_diff"]), abs=1e-10)
        n_short = sum(short[r["kernel"], m] for _, m in terms)
        if r["endpoint"] == "H_mean" and n_short:
            assert (r["kernel"], net, n_short) == ("ak", "old500", 2) and float(r["p"]) == 1
            assert two_sided(u) == pytest.approx(float(r["p_observed"]), rel=1e-6)
        else:
            assert two_sided(u) == pytest.approx(float(r["p"]), rel=1e-6)
        families[r["family"]].append(r)
    assert sorted(map(len, families.values())) == [6, 6]
    for rows in families.values():
        check_holm(rows, "p")


def test_solver_and_baseline_contrasts(data):
    values, _ = data
    checked = 0
    for r in read(ROOT / "e1_4_factorial/e14_solver_comparison.csv"):
        if r["endpoint"] not in ("RMDT90", "H_mean"):
            continue
        for other, prefix in ((r["method_lin"], "prior"), ("dit630@0", "vs_dit630_raw")):
            if r["method_net"] == other:
                continue
            u = units(values, r["kernel"], [(1, r["method_net"]), (-1, other)], r["endpoint"])
            name = "prior_diff_median" if prefix == "prior" else "vs_dit630_raw_median"
            assert statistics.median(u) == pytest.approx(float(r[name]), abs=1e-10)
            assert two_sided(u) == pytest.approx(float(r[f"{prefix}_p_observed"]), rel=1e-6)
            checked += 1
    for r in read(ROOT / "e1_4_factorial/e14_solvers_vs_baselines.csv"):
        if r["endpoint"] not in ("RMDT90", "H_mean"):
            continue
        u = units(values, r["kernel"], [(1, r["method"]), (-1, r["baseline"])], r["endpoint"])
        assert statistics.median(u) == pytest.approx(float(r["diff_median"]), abs=1e-10)
        assert two_sided(u) == pytest.approx(float(r["p_observed"]), rel=1e-6)
        checked += 1
    assert checked >= 40


def ceiling_share(data):
    """Share of RBF/AK missions per cell that never recover (RMDT90 at the limit of 60)."""
    values, _ = data
    return {cell: 1 - statistics.fmean(v["rec90"].values()) for cell, v in values.items()}


def test_share_of_missions_at_the_distance_limit(data):
    """Documents the ceiling of RMDT90 quoted in the review (observed shares, not a hypothesis test)."""
    share = ceiling_share(data)
    expected = {("rbf", "dit630+A100"): 0.960, ("rbf", "unet630+A100"): 0.867, ("rbf", "old500+A100"): 0.893,
                ("rbf", "lin+A100"): 0.773, ("rbf", "lin@0"): 0.973, ("ak", "lin@0"): 0.720,
                ("ak", "dit630+A100"): 0.280}
    for cell, value in expected.items():
        assert share[cell] == pytest.approx(value, abs=5e-4)
