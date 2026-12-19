"""Regression checks for the independent target set."""
import csv
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research_2026_12 import confirm_shapes as cs


def test_nearest():
    a, b = np.eye(2)
    assert cs.nearest([("a", a), ("b", b)], [("ref", a)]) == [("ref", 0), ("ref", 1)]


def test_frozen_targets():
    with (cs.OUT / "nearest.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 50
    conf = [r for r in rows if r["split"] == "CONF25"]
    assert Counter(r["family"] for r in conf) == dict(
        glyph=8, gmm=2, gmm_complex=4, ana_poly=3, ana_poly_complex=4, organic=4)
    assert {int(r["seed"]) for r in conf if r["seed"]} == set(range(900000, 900017))
    assert all(float(r[k]) > .1 for r in conf for k in ("H", "H_alpha001"))
    shapes = cs.load_conf25(64)
    assert cs.hashes(shapes) == {r["name"]: r["sha256_grid64"] for r in conf}
    assert all(a.shape == (64, 64) and a.max() == 1 for _, a in shapes)
