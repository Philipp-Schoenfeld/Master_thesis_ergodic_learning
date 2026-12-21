"""Exercise S5 with relabelled fixtures only, without writing results."""
import pytest
from research_2026_12.analyze_e1_s5 import ARMS, base, escalate


def test_s5():
    folder = base.RUNS_ROOT / "e1_1_main_val/analysis"
    main = base.read_csv(folder / "missions.csv")
    extra = [dict(m, seed=m["seed"] + 3) for m in main
             if m["kernel"] == "ak" and m["method"] in ARMS and m["seed"] < 2]
    rows = escalate(main, extra)
    original = base.read_csv(folder / "stats/f1_primary_contrasts.csv")
    assert len(rows) == len(original) == 10
    for r, old in zip(rows, original):
        if r["kernel"] == "ak" and (r["method_a"], r["method_b"]) == ARMS:
            assert r["n_pairs"] == 125
        else:
            assert r["n_pairs"] == 75 and r["p"] == old["p"]
    with pytest.raises(ValueError):
        escalate(main, extra[:-1] + extra[:1])
