import csv
import json
import math

import pytest

from research_2026_12 import e27_residual as er

FIELDS = ["shape", "seed", "method", "pool", "layout", "stage", "solver", "iterations",
          "log_ratio_E_arclen", "log_ratio_E_param"]


def _rows(shapes, net_shift):
    rows = []
    for shape in shapes:
        for seed in range(3):
            for method, shift in (("tsp_fill", 0.0), ("dit630", net_shift)):
                base = 1.0 + 0.1 * seed
                rows.append(dict(shape=shape, seed=seed, method=method, pool=16, layout="none",
                                 stage="S1", solver="none", iterations=0,
                                 log_ratio_E_arclen=base + shift, log_ratio_E_param=base))
                for solver in er.SOLVERS:
                    for it in er.budgets_for(solver)[1:]:
                        rows.append(dict(shape=shape, seed=seed, method=method, pool=16,
                                         layout="none", stage="S3", solver=solver, iterations=it,
                                         log_ratio_E_arclen=base / it + shift,
                                         log_ratio_E_param=base / it))
    return rows


def _write(tmp_path, rows):
    curves = tmp_path / "curves.csv"
    with curves.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({"choices": {s: {"baseline": "tsp_fill", "network": "dit630"}
                                              for s in er.SOLVERS}}))
    return curves, freeze


def test_factor_and_duplicate_density_merge(tmp_path):
    shapes = ["A", "greek_upper_0"] + [f"s{i}" for i in range(8)]
    curves, freeze = _write(tmp_path, _rows(shapes, net_shift=-math.log(2)))
    table = er.build(curves, freeze)
    arc = [r for r in table if r["metric"] == "E_arclen"]
    assert all(r["n_units"] == 9 for r in table)  # A and greek_upper_0 merged into one unit
    assert all(abs(r["factor_median"] - 0.5) < 1e-9 for r in arc)
    assert all(r["net_better_units"] == 9 for r in arc)
    par = [r for r in table if r["metric"] == "E_param"]
    assert all(abs(r["factor_median"] - 1.0) < 1e-12 and r["p_wilcoxon"] == 1.0 for r in par)


def test_unpaired_raises(tmp_path):
    rows = _rows([f"s{i}" for i in range(4)], 0.0)
    rows = [r for r in rows if not (r["method"] == "dit630" and r["shape"] == "s0"
                                    and r["seed"] == 0 and r["iterations"] == 100)]
    curves, freeze = _write(tmp_path, rows)
    with pytest.raises(ValueError):
        er.build(curves, freeze)
