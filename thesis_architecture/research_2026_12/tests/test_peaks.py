"""E2.7-P peak test: targets, start override, side-mode miss logic and frozen-arm contrasts."""
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from research_2026_12 import analyze_e27 as ae
from research_2026_12 import analyze_peaks as ap
from research_2026_12 import peak_shapes as ps
from research_2026_12 import run_prior_quality as rq


def test_definitions_geometry():
    defs = list(ps.definitions())
    assert len(defs) == 36 and len({d[0] for d in defs}) == 36
    for name, angle, weight, params, start in defs:
        main, side = map(np.asarray, params["means"])
        assert np.isclose(np.linalg.norm(side - main), 0.70)
        assert np.allclose((main + side) / 2, 0.5)
        assert np.allclose(start, main) and np.allclose(ps.start_of(name), main)
        assert np.isclose(sum(params["weights"]), 1) and params["weights"][1] == weight
        assert np.allclose(params["covs"], [[[ps.SIGMA**2, 0], [0, ps.SIGMA**2]]] * 2)
        assert ps.info(name) == (angle, weight)
        mu, c = np.asarray(params["means"], float), np.asarray(params["covs"], float)
        assert ae.isolated_components(mu.tobytes(), c.tobytes()) == (0, 1)
    assert ps.name_of(0, 0.05) == "peak_a000_w05"


def test_grid_peaks_at_centres():
    name, _, weight, params, _ = next(d for d in ps.definitions() if d[1] == 90 and d[2] == 0.2)
    from research_2026_12 import confirm_shapes
    g = confirm_shapes.grid(params, 64)
    assert g.max() == 1 and g.shape == (64, 64)
    # Row index is y (pdf_on_grid meshgrid); main at (0.5, 0.15), side at (0.5, 0.85).
    iy, ix = np.unravel_index(np.argmax(g), g.shape)
    assert abs(ix / 63 - 0.5) < 0.03 and abs(iy / 63 - 0.15) < 0.03
    side = g[int(round(0.85 * 63)), int(round(0.5 * 63))]
    assert np.isclose(side, weight / (1 - weight), rtol=0.05)


def _line(a, b, n=64):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) * np.asarray(a, float) + t * np.asarray(b, float)


def test_misses_visit_and_skip():
    name, _, _, params, start = next(ps.definitions())
    gmm = ps.gmm_parameters()[name]
    main, side = map(np.asarray, params["means"])
    assert ap.misses(_line(main, side), start, gmm) == (False, False)
    near = _line(main, main + [0.0, 0.2])
    assert ap.misses(near, start, gmm) == (True, False)
    # Stopping just outside two sigma of the side centre is a miss.
    u = (side - main) / np.linalg.norm(side - main)
    assert ap.misses(_line(main, side - 2.05 * ps.SIGMA * u), start, gmm)[0]
    assert not ap.misses(_line(main, side - 1.95 * ps.SIGMA * u), start, gmm)[0]


def _cell():
    """Synthetic runner cell: the S1 winner visits the side mode, Adam's winner at 100 drops it."""
    name, _, _, params, start = next(d for d in ps.definitions() if d[1] == 0 and d[2] == 0.1)
    main, side = map(np.asarray, params["means"])
    visit = ae.control_points(_line(main, side, rq.B.shape[0]).astype(np.float32))
    stay = ae.control_points(_line(main, main + [0.0, 0.2], rq.B.shape[0]).astype(np.float32))
    cand = np.stack([visit, stay])
    meta = dict(shape=name, seed=0, start_x=float(start[0]), start_y=float(start[1]),
                layout="none", method="tsp_fill", pool=2, steps=16)

    def row(stage, solver, k, cp, winner):
        xy = rq.sa.render_control_points(cp, rq.B)
        return dict(meta, stage=stage, solver=solver, iterations=k, winner=winner,
                    winner_xy=xy.tolist(), E_param=1., E_arclen=1., length=1., feasible=True,
                    start_error=float(np.linalg.norm(xy[0] - start)))
    s1 = row("S1", "none", 0, visit, 0)
    s1["candidates_cp"] = cand.tolist()
    return [s1, row("S3", "adam", 25, visit, 0), row("S3", "adam", 100, stay, 0)]


def test_cell_rows_transitions():
    rows = ap.cell_rows(_cell())
    by = {(r["solver"], r["iterations"]): r for r in rows}
    assert by["S1", 0]["miss_side"] == 0 and by["S1", 0]["transition"] is None
    assert by["adam", 25]["transition"] == "kept_found"
    assert by["adam", 100]["miss_side"] == 1 and by["adam", 100]["transition"] == "lost"
    assert all(r["miss_main"] == 0 for r in rows)
    assert by["S1", 0]["pool_miss_s1"] == 0.5
    table = ap.transition_table(rows)
    assert {(t["iterations"], t["lost"], t["kept_found"]) for t in table} == {(25, 0, 1), (100, 1, 0)}


def test_cell_rows_rejects_wrong_start():
    cell = _cell()
    for r in cell:
        r["start_x"] += 0.01
    with pytest.raises(ValueError):
        ap.cell_rows(cell)


def test_contrasts_and_envelope():
    rows = []
    for weight in ps.WEIGHTS:
        for angle in ps.ANGLES:
            for seed in range(3):
                for method, k, miss in (("tsp_fill", 100, 1), ("dit630", 100, int(seed == 0)),
                                        ("dit630", 25, 0)):
                    rows.append(dict(solver="tsvec", method=method, iterations=k, weight=weight,
                                     angle=angle, seed=seed, miss_side=miss, feasible=1,
                                     E_arclen=1. + miss, E_param=2.))
    choices = {"tsvec": {"baseline": "tsp_fill", "network": "dit630",
                         "fixed": {"tsp_fill": 100, "dit630": 25}}}
    out = {(c["contrast"], c["weight"]): c for c in ap.contrasts(rows, choices)}
    prim = out["primary_100", "all"]
    assert prim["configs"] == 36 and prim["missing"] == 0
    assert np.isclose(prim["miss_baseline"], 1) and np.isclose(prim["miss_network"], 1 / 3)
    assert prim["network_better"] == 36 and prim["ties"] == 0
    fixed = out["fixed_deadline", 0.05]
    assert fixed["network_iterations"] == 25 and fixed["miss_network"] == 0 and fixed["configs"] == 12
    env = [e for e in ap.envelope(rows) if e["metric"] == "E_arclen"]
    assert len(env) == 36 and all(e["best_misses_side"] == 0 and e["best"] == 1. for e in env)


def _parse(argv):
    with patch.object(sys, "argv", ["run_prior_quality.py", *argv]):
        return rq.parse("curves")


def test_parse_guards():
    a = _parse(["--exp_id", "x", "--shape_set", "PEAK36", "--device", "cpu"])
    assert a.shape_set == "PEAK36" and a.solvers == ["adam", "tsvec", "sun"]
    for extra in (["--obstacles", "dice6"], ["--reference_id", "r"], ["--fixed_start_seed", "0"]):
        with pytest.raises(SystemExit):
            _parse(["--exp_id", "x", "--shape_set", "PEAK36", *extra])


def test_target_start_unchanged_for_regular_sets():
    a = SimpleNamespace(shape_set="VAL", fixed_start_seed=None)
    expect = rq.blind.common_start(rq.rng_streams.RngStreams("RQ2", "A", 1), None).astype(np.float32)
    assert np.array_equal(rq.target_start(a, "A", 1, None), expect)
    p = SimpleNamespace(shape_set="PEAK36", fixed_start_seed=None)
    assert np.allclose(rq.target_start(p, "peak_a090_w10", 2, None), [0.5, 0.15])


def test_envelope_classes():
    env = []
    for weight, misses_in in ((0.05, 12), (0.10, 6), (0.20, 0)):
        for i, angle in enumerate(ps.ANGLES):
            env.append(dict(metric="E_arclen", weight=weight, angle=angle,
                            best_misses_side=int(i < misses_in)))
    assert ap.envelope_classes(env) == {0.05: "miss_optimal", 0.10: "ambiguous",
                                        0.20: "visit_optimal"}
    assert ap.envelope_classes(env[:-1])[0.20] == "incomplete"


def test_panel_requires_all_seeds_once():
    rows = ap.cell_rows(_cell())
    cfg = dict(targets=[rows[0]["shape"]], seeds=[0], methods=["tsp_fill"],
               solvers=["adam"], budgets=[0, 25, 100])
    ap.check_panel(rows, cfg)
    with pytest.raises(ValueError, match="panel"):
        ap.check_panel(rows + rows, cfg)
    with pytest.raises(ValueError, match="panel"):
        ap.check_panel(rows, dict(cfg, seeds=[0, 1]))


def test_conflicting_equal_energy_winners_abstain():
    rows = [dict(weight=.05, angle=a, method=str(m), solver="adam", iterations=100,
                 feasible=1, E_param=1., E_arclen=1., miss_side=m)
            for a in ps.ANGLES for m in (0, 1)]
    for order in (rows, rows[::-1]):
        env = ap.envelope(order)
        assert ap.envelope_classes(env)[.05] == "ambiguous"
        assert ap.envelope_classes(env, "E_param")[.05] == "ambiguous"
