"""Tests for the E2.7-T late-rise diagnostic (synthetic curves.csv, CPU only)."""
import csv

import pytest

from research_2026_12 import tsvec_diag

FIELDS = ["shape", "seed", "method", "pool", "stage", "solver", "iterations",
          *tsvec_diag.COLUMNS, "E_arclen", "E_param"]


def _write(tmp_path, values):
    run = tmp_path / "run_x"
    run.mkdir()
    with open(run / "curves.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for (shape, solver, it), e in values.items():
            w.writerow(dict(shape=shape, seed=0, method="m", pool=16, stage="S3", solver=solver,
                            iterations=it, E_arclen=e, E_param=2 * e,
                            **{c: e for c in tsvec_diag.COLUMNS}))
        # A non-S3 row must be ignored.
        w.writerow(dict(shape="a", seed=0, method="m", pool=16, stage="S1", solver="none",
                        iterations=0, E_arclen=9, E_param=9, **{c: 9 for c in tsvec_diag.COLUMNS}))
    return run


def test_late_rise_and_medians(tmp_path):
    values = {("a", "tsvec", 100): 1.0, ("a", "tsvec", 1000): 3.0,
              ("b", "tsvec", 100): 2.0, ("b", "tsvec", 1000): 1.0,
              ("a", "adam", 100): 1.0, ("a", "adam", 1000): 0.5}
    run = _write(tmp_path, values)
    med, rise = tsvec_diag.main(["--runs", str(run), "--out", str(tmp_path / "out"), "--no_plot"])
    allrow = {(r["metric"], r["solver"]): r for r in rise if r["method"] == "ALL"}
    t = allrow["E_arclen", "tsvec"]
    assert t["n"] == 2 and t["share_rise"] == pytest.approx(0.5)
    assert t["median_factor"] == pytest.approx((3.0 + 0.5) / 2)
    assert allrow["E_param", "adam"]["share_rise"] == 0.0
    m = {(r["solver"], r["iterations"]): r for r in med}
    assert m["tsvec", 1000]["length"] == pytest.approx(2.0)  # median of 3 and 1
    assert all(r["iterations"] != 0 or r["solver"] != "none" for r in med)
    assert (tmp_path / "out" / "late_rise.csv").exists()
