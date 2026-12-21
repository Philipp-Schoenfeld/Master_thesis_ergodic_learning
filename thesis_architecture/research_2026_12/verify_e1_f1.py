"""Independent read-only verification of the VAL F1 table and sustained endpoints."""
import csv
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2] / "Kontext/2026-12-19_autonome_forschung/runs/e1_1_main_val/analysis"


def rows(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig") as source:
        yield from csv.DictReader(source)


def key(row):
    return tuple(row[k] for k in ("kernel", "method", "shape", "seed"))


def verify():
    missions = list(rows("missions"))
    data = {key(m): m for m in missions}
    names = sorted({k[2] for k in data})
    assert len(names) == 25 and len(data) == len(missions) == 2100
    curves = {k: np.full(61, np.nan) for k in data}
    for row in rows("horizons"):
        k = key(row)
        m = data[k]
        i = int(float(row["D"]))
        assert float(row["D"]) == i and 0 <= i <= 60 and np.isnan(curves[k][i])
        h = float(m["H0"])
        curves[k][i] = (h - float(row["hellinger"])) / (h - float(m["H_ref"]))
    for k, curve in curves.items():
        m = data[k]
        last = int(float(m["last_observed"]))
        assert np.array_equal(np.isfinite(curve), np.arange(61) <= last)
        assert (last < 60) == (m["admin_censored"] == "True") == (
            k[:3] == ("ak", "old500@0", "organic_30") and k[3] in ("1", "2"))
        assert min(60, int(float(m["final_cum_dist"]))) == last
        for t in (75, 90, 95):
            misses = np.flatnonzero(curve < t / 100)
            onset = int(misses[-1]) + 1 if misses.size else 0
            assert m[f"rec{t}"] == str(last == 60 and onset <= 60)
            assert float(m[f"time{t}"]) == (min(onset, 60) if last == 60 else last)
    pairs = [("dit630+A25", "lin+A100"), ("old500+A25", "lin+A100"),
             ("lin+A100", "lawn"), ("dit630+A25", "lawn"), ("dit630+A25", "igreedy")]
    table = list(rows("stats/f1_primary_contrasts"))
    assert len(table) == 10
    sample = np.random.default_rng(0).integers(24, size=(10000, 24))
    p = []
    for row, (kernel, (a, b)) in zip(table, [(k, pair) for k in ("rbf", "ak") for pair in pairs]):
        assert (kernel, a, b) == (row["kernel"], row["method_a"], row["method_b"])
        assert (row["n_units"], row["n_pairs"], row["family_size"]) == ("24", "75", "10")
        delta = {n: np.mean([float(data[kernel, a, n, s]["time90"]) -
                             float(data[kernel, b, n, s]["time90"]) for s in "012"]) for n in names}
        delta["A"] = (delta["A"] + delta.pop("greek_upper_0")) / 2
        d = np.array(list(delta.values()))
        lo, hi = np.percentile(np.median(d[sample], axis=1), [2.5, 97.5])
        stat, prob = wilcoxon(d[d != 0])
        p.append(prob)
        print(kernel, a, b, "wins/ties/losses", sum(d < 0), sum(d == 0), sum(d > 0), lo, hi)
        for field, value in dict(median_diff=np.median(d), mean_diff=d.mean(), ci_lo=lo, ci_hi=hi,
                                 frac_a_better=(1 - np.sign(d).mean()) / 2,
                                 wilcoxon_stat=stat, p=prob).items():
            np.testing.assert_allclose(value, float(row[field]), atol=1e-12, rtol=0)
    adjusted = 0
    for rank, i in enumerate(np.argsort(p)):
        adjusted = min(1, max(adjusted, (10 - rank) * p[i]))
        assert abs(adjusted - float(table[i]["p_holm"])) < 1e-12
        assert table[i]["reject_holm"] == str(bool(adjusted < .05))


if __name__ == "__main__":
    verify()
