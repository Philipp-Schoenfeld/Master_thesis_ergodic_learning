"""Tests for the exploratory Part B supplement (synthetic data, CPU only)."""
import math

import pytest

from research_2026_12 import report_prior_advantages as rpa

STRATA = rpa.apb.STRATA
ARMS = ("dit630_c1", "mix1", "tours16", "tsp_2opt")


def _index(factor, steps):
    """E_arclen = shape level * arm factor, identical starts for all arms."""
    idx = {}
    for arm in ARMS:
        for k in steps:
            idx[(arm, k)] = {
                (f"{s}{i}", 0): dict(stratum=s, start_x="0.5", start_y="0.5", E_arclen=str((1 + i) * factor[arm]))
                for s in STRATA for i in range(6)
            }
    return idx


def test_steps_within_floors_and_never_exceeds_the_time():
    assert rpa.steps_within(0.1, 0.2, 0.01) is None
    assert rpa.steps_within(0.2, 0.2, 0.01) == 0
    assert rpa.steps_within(0.299, 0.2, 0.01) == 5
    assert rpa.steps_within(0.30, 0.2, 0.01) == 10


def test_steps_within_refuses_to_clamp_an_opponent():
    with pytest.raises(ValueError):
        rpa.steps_within(10.0, 0.0, 0.01)


def test_regimes_direction_and_posthoc_holm_over_the_whole_table():
    idx = _index(dict(dit630_c1=0.5, mix1=0.5, tours16=1.0, tsp_2opt=0.25), (100,))
    k = {a: 100 for a in ARMS}
    rows = rpa.regimes(idx, idx, dict(K_eq_adam=k, K_eq_sun={"25": k, "100": k}))
    assert len(rows) == 3 * 2 * 2 * 4
    for r in rows:
        assert math.isclose(r["effect"], 0.5 if r["b"] == "tours16" else 2.0, rel_tol=1e-9)
        assert r["holm_m_posthoc"] == len(rows)
        assert r["p_holm_posthoc"] >= r["p_raw"]


def test_time_curve_skips_times_before_the_network_is_ready():
    idx = _index(dict(dit630_c1=1.0, mix1=1.0, tours16=1.0, tsp_2opt=1.0), range(0, 225, 5))
    clock = dict(startup_median_s=dict(dit630_c1=0.15, tours16=0.07, tsp_2opt=0.01), dt_adam_s=0.0025)
    rows = rpa.time_curve(idx, clock, [0.10, 0.20])
    assert {r["seconds"] for r in rows} == {0.2}
    assert {(r["b"], r["k_a"], r["k_b"]) for r in rows} == {("tours16", 20, 50), ("tsp_2opt", 20, 75)}
