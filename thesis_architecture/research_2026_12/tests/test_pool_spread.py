import json

import pytest

from research_2026_12.pool_spread import arm_spreads, spread


def test_spread_is_rms_distance_averaged_over_pairs():
    a = [[0.0, 0.0]] * 4
    b = [[0.3, 0.4]] * 4
    assert spread([a, a]) == 0
    assert spread([a, b]) == pytest.approx(0.5)
    assert spread([a, a, b]) == pytest.approx(1 / 3)


def test_arm_spreads_refuses_unbalanced_runs(tmp_path):
    (tmp_path / "cells").mkdir()
    cell = lambda m: dict(stage="S1", pool=16, method=m, candidates_cp=[[[0, 0]], [[3, 4]]])
    (tmp_path / "cells" / "a.json").write_text(json.dumps([cell("x"), cell("y")]))
    assert arm_spreads(tmp_path) == {"x": (1, 5.0), "y": (1, 5.0)}
    (tmp_path / "cells" / "b.json").write_text(json.dumps([cell("x")]))
    with pytest.raises(ValueError):
        arm_spreads(tmp_path)
