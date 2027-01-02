"""CPU tests for the diverse tour pool and its exploratory analysis."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research_2026_12 import run_blind_missions  # noqa: F401,E402  (sets sys.path)
from research_2026_12 import analyze_tour_pool as an  # noqa: E402
from research_2026_12 import tour_pool as tp  # noqa: E402


def density():
    g = np.linspace(0, 1, 64)
    x, y = np.meshgrid(g, g)
    return (np.exp(-((x-.3)**2+(y-.3)**2)/.02) + np.exp(-((x-.7)**2+(y-.7)**2)/.01)).astype(np.float32)


def test_pool_is_diverse_reproducible_and_keeps_start_and_canonical_tour():
    start = np.array([.1, .9], np.float32)
    a = tp.tour_pool(density(), start, 4, 7, 6.1)
    b = tp.tour_pool(density(), start, 4, 7, 6.1)
    one = tp.tour_pool(density(), start, 4, 7, 6.1, diverse=False)
    assert np.array_equal(a, b) and a.shape == (4, 512, 2)
    assert np.allclose(a[:, 0], start) and np.array_equal(a[0], one[0])
    assert np.array_equal(one[0], one[3])
    assert all(np.abs(a[0]-a[i]).max() > .05 for i in range(1, 4))


def test_exact_solver_reproduces_the_registered_tsp_fill_and_patch_is_undone():
    import torch
    import tsp_tour
    from mission_baselines import tsp_path_fn
    original = tsp_tour.tsp_open_path
    start = np.array([.1, .9], np.float32)
    got = tp.tour_pool(density(), start, 1, 7, 6.1, exact_max=12, diverse=False)[0]
    want = tsp_path_fn(6.1, 7, source="phi", fill=True)(0, torch.tensor(start), torch.tensor(density())).numpy()
    assert np.allclose(got, want, atol=1e-6)
    assert tsp_tour.tsp_open_path is original


def test_mix_takes_the_requested_share():
    t, n = np.zeros((16, 25, 2)), np.ones((16, 25, 2))
    assert tp.mix(t, n, 1, 16).mean() == pytest.approx(15/16)
    assert len(tp.mix(t, n, 8, 16)) == 16
    with pytest.raises(ValueError):
        tp.mix(t[:2], n, 8, 16)


def test_contrast_merges_the_duplicate_density():
    a = {(s, 0): dict(E_arclen=v) for s, v in (("A", 1.), ("greek_upper_0", 4.), ("digit_5", 2.))}
    b = {k: dict(E_arclen=2.) for k in a}
    s = an.contrast(a, b, "E_arclen")
    assert s["n_units"] == 2 and s["ratio_median"] == pytest.approx(1.)


def test_stress_groups_separate_families_and_require_pairs():
    from research_2026_12.tour_pool_regimes import stress_groups
    base = {(f"{f}_{i}", f"stress_{f}_{lv}_s{i}", "0"): 0.0 for f in ("good", "bad")
            for i in range(6) for lv in ("easy", "hard")}
    ours = {k: np.log(.5) if "good" in k[0] else np.log(2) for k in base}
    rows = {r["group"]: r for r in stress_groups(ours, base, metric="E_arclen")}
    assert set(rows) == {"all", "good", "bad"}
    assert rows["good"]["factor"] == pytest.approx(.5) and rows["bad"]["factor"] == pytest.approx(2)
    assert rows["all"]["n_units"] == 12 and rows["good"]["n_units"] == 6
    assert rows["all"]["family_ci_lo"] == pytest.approx(.5) and rows["all"]["family_ci_hi"] == pytest.approx(2)
    assert rows["all"]["ratio_q90"] == pytest.approx(2)
    with pytest.raises(ValueError, match="Unpaired"):
        stress_groups(ours, dict(list(base.items())[1:]))
