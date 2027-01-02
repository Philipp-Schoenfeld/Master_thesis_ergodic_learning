"""Tests for the shape-level E2.5 supplement, without solver imports."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research_2026_12 import phase2_joint as joint


def observation(**changes):
    row = dict(shape="s", seed=0, start_x=0.1, start_y=0.7, method="ray", layout="none",
               stage="S3", solver="adam", pool=1, iterations=25, feasible=True,
               E_arclen=2., E_param=2., length=1., jerk_constant=2., jerk_phys=2.)
    return {**row, **changes}


def test_shape_resampling_and_ties():
    keys = [(s, i) for s in ("a", "b", "c") for i in range(3)]
    b = {k: observation() for k in keys}
    a = {k: observation(E_arclen=1., length=2., jerk_constant=1. if k[0] == "a" else 2.,
                        jerk_phys=0.25) for k in keys}
    pair = joint.summarize(a, b, False, n_boot=500)
    triple = joint.summarize(a, b, True, n_boot=500)
    ref = joint.stats.cluster_bootstrap_ci([1., 0., 0.], stat=np.mean, n_boot=500)
    assert (pair["ci_lo"], pair["ci_hi"]) == (ref["lo"], ref["hi"])
    assert pair["shapes"] == 3 and pair["nonzero_shapes"] == 1
    assert pair["wins"] == 3 and pair["mixed"] == pair["ties_in_mixed"] == 6
    assert pair["unit_speed_wins"] == 9
    assert triple["mixed"] == 9 and triple["p"] == 1
    a["a", 1]["start_x"] += 1e-8
    with pytest.raises(ValueError, match="Start coordinate"):
        joint.summarize(a, b, False)


@pytest.mark.parametrize("change", [{"seed": 3}, {"feasible": False}, {"length": 0.},
                                    {"jerk_constant": np.nan}, {"layout": "dice6"}])
def test_invalid_panel_stops(change):
    shapes = [str(i) for i in range(25)]
    rows = [observation(shape=s, seed=i) for s in shapes for i in range(3)]
    assert len(joint.panel(rows, shapes, 25, "ray")) == 75
    rows[0].update(change)
    with pytest.raises(ValueError):
        joint.panel(rows, shapes, 25, "ray")


def test_frozen_counts_and_intervals():
    root = joint.evidence.RESEARCH_DIR
    if not (root / "runs/e2_5_curves_conf/curves.csv").exists():
        pytest.skip("Local E2.5 data unavailable")
    results = joint.analyze()
    assert len(results) == 32
    with (root / "prior_advantages/joint_dominance.csv").open(newline="", encoding="utf-8") as f:
        ref = {(int(r["iterations"]), r["baseline"], r["network"]): r for r in csv.DictReader(f)
               if (r["dataset"], r["pool"], r["solver"], r["stage"]) == ("CONF25", "1", "adam", "S3")}
    for r in results:
        assert r["pairs"] == 75 and r["shapes"] == 25
        assert r["net_mean"] == pytest.approx((r["wins"] - r["losses"]) / 75)
        assert r["p"] <= r["p_holm_32"] <= 1
        if r["criteria"] == 2:
            original = ref[r["iterations"], r["baseline"], r["network"]]
            for name in ("mean", "ci_lo", "ci_hi"):
                key = "net_mean" if name == "mean" else name
                assert round(r[key], 4) == float(original["net_adv_ej_" + name])
            assert r["unit_speed_wins"] == int(original["wins_ejphys"])
            assert r["unit_speed_losses"] == int(original["losses_ejphys"])
