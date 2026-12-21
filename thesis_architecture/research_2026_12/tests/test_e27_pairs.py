import pytest
from research_2026_12.e27_pairs import summarize, events


def test_density_weight_and_missing():
    a = {("A", 0): True, ("greek_upper_0", 0): True, ("B", 0): False, ("C", 0): None}
    b = {k: False for k in a}
    r = summarize(a, b)
    assert r["units"] == 2 and r["missing"] == 1 and r["rescue"] == 2
    assert r["reduction"] == .5 and (r["lo"], r["hi"]) == (0, 1)
    assert "lo" not in summarize(a, {("A", 0): False})


def test_lost_and_sensitive():
    rows = [dict(shape="A", seed=i, layout="none", pool="16", end_value=v,
                 stagnation="invalid_at_200", first_pass_E_arclen_x2="0",
                 fail_end_E_arclen_x2="1") for i, v in enumerate([1, 2, 3])]
    out = events(rows)
    assert out["sensitive"]["A", None] and out["lost_pass"]["A", 0]
    assert out["stagnated"]["A", 0] is None
    with pytest.raises(ValueError):
        events(rows + rows)
