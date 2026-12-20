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


# ---- Diagnostics added in #25 (I4) ----------------------------------------------------------

def _line(p, q):
    rq = a._rq()
    xy = np.linspace(p, q, rq.B.shape[0], dtype=np.float32)
    return control_points_exact(xy)


def control_points_exact(xy):
    cp = a.control_points(xy)
    cp[0] = xy[0]
    return cp.astype(np.float32)


def _row(stage, solver, k, cand, j, e, feasible=True, **extra):
    rq = a._rq()
    x = rq.sa.render_control_points(cand[j], rq.B)
    return dict(shape="rand_gmm_7", seed=0, start_x=0.1, start_y=0.1, layout="none", method="ray",
                pool=16, steps=16, stage=stage, solver=solver, iterations=k, winner=j,
                winner_xy=x.tolist(), E_arclen=e, E_param=e/2, feasible=feasible,
                start_error=0.0, length=float(rq.sa.path_length_batch(x[None])[0]),
                **rq.smoothness(x), **extra)


def test_family_and_density():
    assert [a.family(n) for n in ("rand_gmm_complex_10", "rand_gmm_20", "conf_gmm_900001",
            "conf_ana_poly_complex_900009", "organic_0", "conf_U0411", "cjk_0", "digit_5")] == [
        "gmm_complex", "gmm", "gmm", "ana_poly_complex", "organic", "glyph", "glyph", "glyph"]
    rows = [dict(shape="A", f=1), dict(shape="greek_upper_0", f=0), dict(shape="B", f=0),
            dict(shape="B", f=None)]
    r = a.unit_rate(rows, "f")
    # A/greek_upper_0 form one density (rate .5), B rate 0 -> .25; None counted as missing.
    assert r["rate"] == pytest.approx(.25) and r["densities"] == 2 and r["missing"] == 1


def test_cell_diagnostics_winner_switch_jerk_and_modes():
    start = (0.1, 0.1)
    near = _line(start, (0.2, 0.1))               # never reaches the far component
    far = _line(start, (0.8, 0.8))                # passes through the component at (0.8, 0.8)
    cand = np.stack([near, far])
    s1 = _row("S1", "none", 0, cand, 0, 5.0, candidates_cp=cand.tolist())
    trace = [_row("S3", "adam", k, cand, 1 if k == 1000 else 0, e)
             for k, e in ((100, 3.0), (200, 2.5), (1000, 1.5))]
    gmm = ([[0.8, 0.8], [0.15, 0.6]], [np.eye(2)*1e-3]*2, [0.05, 0.95])
    rows, comps = a.cell_diagnostics([s1]+trace, {"E_arclen": 1.0, "E_param": 1.0}, gmm)
    (r,) = rows
    (glyph,), _ = a.cell_diagnostics([s1]+trace, {})
    assert list(glyph) == list(r) and glyph["any_missed_end"] is None
    assert glyph["fail_end_E_arclen_x2"] is None and not glyph["invalid_end"]
    assert r["winner_switch"] and r["end"] == 1000 and r["end_winner"] == 1
    assert r["fail_100_E_arclen_x2"] == 1 and r["fail_end_E_arclen_x2"] == 0
    assert r["fail_end_E_arclen_x1.1"] == 1 and r["first_pass_E_arclen_x2"] == 1000
    assert r["fail_end_E_param_x2"] == 0 and r["stagnation"] == "passed"
    # The final path equals the S1 path of the final winner index, so the jerk ratio is 1.
    assert r["jerk_ratio_jerk_constant"] == pytest.approx(1, rel=1e-4)
    assert r["jerk_loss_jerk_constant"] is False
    by = {c["component"]: c for c in comps}
    # Compared with the S1 path of the final winner index (which already hits the component),
    # not with the S1 winner: the switch is a selection effect, not a solver rescue.
    assert by[0]["transition"] == "kept_found" and by[0]["small_far"]
    assert by[1]["transition"] == "kept_missed" and not by[1]["small_far"]
    # Same winner index refined from the near to the far path: a genuine solver rescue.
    trace[-1] = dict(trace[-1], winner=0, winner_xy=trace[-1]["winner_xy"])
    rows, comps = a.cell_diagnostics([s1]+trace, {"E_arclen": 1.0, "E_param": 1.0}, gmm)
    assert not rows[0]["winner_switch"]
    assert {c["component"]: c["transition"] for c in comps}[0] == "found"


def test_cell_diagnostics_requires_candidates_and_stagnation():
    cand = np.stack([_line((0.1, 0.1), (0.5, 0.5))])
    s1 = _row("S1", "none", 0, cand, 0, 5.0)
    with pytest.raises(ValueError, match="candidate control points"):
        a.cell_diagnostics([s1], {"E_arclen": 1.0})
    s1["candidates_cp"] = cand.tolist()
    trace = [_row("S3", "tsvec", k, cand, 0, e) for k, e in ((100, 4.0), (200, 3.0), (1000, 2.9))]
    (r,), comps = a.cell_diagnostics([s1]+trace, {"E_arclen": 1.0, "E_param": None})
    assert r["stagnation"] == "stagnated" and r["fail_end_E_param_x2"] is None and comps == []


def test_confirm_counts_baseline_over_deadline_and_sun_e_param():
    names = [f"conf_gmm_{900000+i}" for i in range(25)]
    refs = [cell(shape=s, seed=str(k), objective=o, R_frozen=1, layout="none")
            for s in names for k in range(3) for o in ("E_arclen", "E_param")]
    curves, timing = [], []
    for s in names:
        for k in range(3):
            for solver in a.SOLVERS:
                for m, e in (("ray", 3.0), ("old500", 1.5)):
                    base = dict(shape=s, seed=str(k), solver=solver, method=m, E_arclen=e,
                                E_param=e, R_E_arclen=1, R_E_param=1)
                    curves.append(cell(**base))
                    slow = 1.2 if (m == "ray" and s == names[0]) else 1.0
                    timing += [cell(iterations=str(b), repeat=i, measured_seconds=(b+1)*slow, **base)
                               for b in a.BUDGETS for i in range(3)]
    choices = {s: dict(baseline="ray", network="old500", seconds=110.,
                       fixed=dict(ray=100, old500=100)) for s in a.SOLVERS}
    report = a.confirm(choices, refs, curves, timing)
    over = report["baseline_over_deadline"]["adam"]
    assert over["over_deadline"] == 3 and over["measured"] == 75 and not over["descriptive_only"]
    assert report["sun_e_param_agrees"] == {"100": True, "deadline": True}
    sec = {(r["solver"], r["endpoint"]): r for r in report["secondary"]}
    assert sec["sun", "100_E_param"]["rescue"] == 75
    # One positive density difference has the right sign but insufficient evidence.
    for row in curves:
        if row["solver"] == "sun" and row["shape"] != names[0]:
            row["E_param"] = 1.5
    assert not a.confirm(choices, refs, curves, timing)["sun_e_param_agrees"]["100"]


def test_duplicate_diagnostic_reference():
    with pytest.raises(ValueError, match="Duplicate diagnostic"):
        a.references([cell(), cell()])
