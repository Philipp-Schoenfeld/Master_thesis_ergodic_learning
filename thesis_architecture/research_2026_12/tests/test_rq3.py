"""Regression checks for the archived paired contrasts."""
import numpy as np
import pytest

from thesis_architecture.research_2026_12.rq3 import audit


def test_match_before_pooling(monkeypatch):
    monkeypatch.setattr(audit, "units", [])
    monkeypatch.setattr(audit, "summary", [])
    a = {("A", 0): 2, ("A", 1): 4, ("greek_upper_0", 0): 9, ("B", 2): 10}
    b = dict.fromkeys(a, 1)
    b["A", 2] = 500
    audit.compare("toy", a, b, infer=False)
    row = audit.summary[0]
    assert (row["bases"], row["pairs"], row["delta"]) == (2, 4, 7)
    with pytest.raises(ValueError):
        audit.compare("unmatched", a, {("B", 0): 1})


def test_outputs():
    root = audit.D/"rq3"
    rows = audit.read(root/"contrasts.csv")
    assert len({r["test"] for r in rows}) == len(rows)
    primary = [r for r in rows if r["f3"]]
    assert {r["test"] for r in primary} == audit.PRIMARY
    np.testing.assert_allclose([float(r["f3"]) for r in primary],
                               audit.stats.holm([float(r["p"]) for r in primary])["p_adj"])
    for r in rows:
        if r["test"].endswith(":prefix"):
            assert int(r["pairs"]) == 175
        if r["test"].startswith("pilot:"):
            assert int(r["bases"]) == 24
    groups = audit.read(root/"rounds.csv")
    assert sum(int(r["n"]) for r in groups if r["metric"]=="gain_gn_arc_unet630"
               and r["step"]=="25") == 3240
