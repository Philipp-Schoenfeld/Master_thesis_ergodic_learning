"""Synthetic E2.7 protocol checks, no GPU or archive access."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_e27 as a


def cell(**kwargs):
    return dict(dict(shape="A", seed="0", method="ray", layout="none", pool="16",
                     steps="16", solver="adam", start_x="0", start_y="0",
                     winner="0", feasible=True, start_error=0, E_arclen=2,
                     E_param=1, R_E_arclen=1, objective="E_arclen", R_frozen=1,
                     stage="S3", iterations="100"), **kwargs)


def repeats(**kwargs):
    return [cell(iterations=str(k), repeat=i, measured_seconds=k+1, **kwargs)
            for k in a.BUDGETS for i in range(3)]


def test_deadline():
    rows = repeats()
    assert a.measurements(rows[:-1]) is None
    clock = a.measurements(rows)
    assert a.deadline_failure(clock, 101, cell(), 100) == 0
    assert a.deadline_failure(clock, 100, cell(), 100) == 1
    assert a.deadline_failure(clock, .5, cell()) == 1
    assert a.deadline_failure(None, 101, cell()) is None
    assert a.deadline_failure(clock, .5, cell(feasible=False)) is None
    rows[1]["winner"] = "1"
    with pytest.raises(ValueError):
        a.measurements(rows)


def test_diagnostics():
    assert a.failure(cell(), cell(feasible=False)) is None
    assert a.failure(cell(feasible=False), cell()) == 1
    assert a.sensitivity({0: 1, 2: 3}) is None
    assert a.sensitivity({0: 1, 1: 1, 2: 3})
    assert a.stagnation({25: 1, 200: 2, 500: .96, 1000: 2}, 1000, True) == "stagnated"
    assert a.stagnation({200: 1, 1000: .95}, 1000, True) == "improved"
    assert a.stagnation({200: 1, 1000: .5}, 1000, False) == "passed"
    assert a.stagnation({200: 1, 1000: 1}, 1000, None) == "no_reference"
    assert a.stagnation({200: 1}, 1000, True) == "missing_end"
    assert a.stagnation({200: np.nan, 1000: 1}, 1000, True) == "invalid_at_200"
    assert a.stagnation({200: 0., 1000: 0.}, 1000, True) == "zero_baseline"
    assert a.jerk_loss(cell(jerk_constant=0), cell()) is None
    with pytest.raises(ValueError):
        a.jerk_loss(cell(), cell(winner=1))


def test_tangent():
    path = [[0, 0], [0, 0], [1, 0]]
    cov = [np.eye(2)*.01]*2
    modes = list(a.missed_modes(path, [0, 0], [[.5, .2], [.5, .8]], cov, [9, 1]))
    assert not modes[0][1] and modes[1][1] and modes[1][3]
    assert not list(a.missed_modes(path, [0, 0], [[.5, .2], [.5, .6]], cov, [9, 1]))


def test_holm():
    pairs = {(str(i), 0): (1, 0) for i in range(8)}
    rows = a.contrasts({("adam", "100"): pairs})
    assert len(rows) == 6 and rows[0]["rescue"] == 8
    assert rows[0]["holm"] == 6*rows[0]["p"]
    assert rows[-1]["holm"] == 1


def test_freeze():
    names = [*a.TIMED, "greek_upper_0", *map(str, range(14))]
    refs = [cell(shape=s, seed=str(i)) for s in names for i in range(3)]
    curves = [dict(r, solver=v, method=m, E_arclen=3 if m == "ray" else 2)
              for v in a.SOLVERS for m in a.BASE+a.NET for r in refs]
    timing = [r for s in a.TIMED for v in a.SOLVERS for m in ("lawn", "dit630")
              for r in repeats(shape=s, solver=v, method=m)]
    result = a.freeze(refs, curves, timing)
    assert result["adam"]["fixed"] == {"lawn": 100, "dit630": 100}
    # Deadline = 1.10 x baseline median at 100 steps (review #40, M1).
    assert result["adam"]["baseline_seconds_at_100"] == 101
    assert np.isclose(result["adam"]["seconds"], 1.10*101)
    # A CONF25 baseline pair that is 4 % slower than the VAL median still affords 100 steps.
    clock = a.measurements(repeats())
    slower = {**clock, 100: (105., clock[100][1]), 25: (26., cell(E_arclen=3))}
    assert a.deadline_failure(slower, result["adam"]["seconds"], cell()) == 0
    # Without the margin the same pair would fall back to its failing 25-step result.
    assert a.deadline_failure(slower, 101, cell()) == 1
    with pytest.raises(ValueError):
        a.freeze(refs[:-1], curves, timing)


def test_confirm_missing_timing():
    refs = [cell(shape=f"conf_{s}", seed=str(i)) for s in range(25) for i in range(3)]
    choices = {v: dict(baseline="ray", network="old500", seconds=101,
                       fixed={"ray": 100, "old500": 25}) for v in a.SOLVERS}
    curves = [dict(refs[0], method=m, feasible=m != "ray") for m in ("ray", "old500")]
    report = a.confirm(choices, refs, curves, repeats(shape="conf_0"))
    assert report["primary"][0]["risk_base"] == 1
    assert report["primary"][0]["missing"] == 74
    assert report["primary"][1]["missing"] == 75
    assert report["pairs"][0]["outcomes"]["fixed"] == [0, None]
