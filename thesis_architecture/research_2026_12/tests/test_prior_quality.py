"""CPU contract tests for the RQ2 runners."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_prior_quality as rq
import build_reference as ref


@pytest.fixture
def case():
    start = np.array([.25, .6], np.float32)
    phi = np.ones((64, 64), np.float32)
    raw = rq.registry.make_random_walks(start, 2)
    return start, phi, rq.project(raw, start), rq.sa.compute_phi_k(phi)


@pytest.mark.parametrize("name", ["adam", "tsvec", "sun"])
def test_independent_batch_and_logged_endpoint(case, name):
    start, phi, cp, coeffs = case
    before = cp.copy()
    cp.setflags(write=False)
    start.setflags(write=False)
    coeffs[0].setflags(write=False)

    def evaluate(c, record):
        return list(rq.solve(name, c, phi, coeffs[0], start, [1, 2], "cpu",
                             record=record, independent=True))[-1][1]
    batch = evaluate(cp, True)
    np.testing.assert_allclose(batch, evaluate(cp, False), atol=1e-6, rtol=0)
    for i, curve in enumerate(batch):
        np.testing.assert_allclose(curve, evaluate(cp[i:i+1], True)[0], atol=1e-6, rtol=0)
        np.testing.assert_allclose(curve[0], start, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(cp, before)


def test_tsvec_options(case):
    """E2.1-T: coupling 'none' equals independent=True for TSVEC and leaves Adam coupled;
    the defaults equal the explicit E2.1 setting; beta reaches the solver."""
    start, phi, cp, coeffs = case

    def last(name, **kw):
        return list(rq.solve(name, cp, phi, coeffs[0], start, [1, 2], "cpu", **kw))[-1][1]
    np.testing.assert_array_equal(last("tsvec", tsvec_coupling="none"), last("tsvec", independent=True))
    np.testing.assert_array_equal(last("tsvec"), last("tsvec", tsvec_beta=1., tsvec_coupling="fixed"))
    assert not np.array_equal(last("tsvec"), last("tsvec", tsvec_coupling="none"))
    assert not np.array_equal(last("tsvec"), last("tsvec", tsvec_beta=100.))
    np.testing.assert_array_equal(last("adam", tsvec_coupling="none", tsvec_beta=100.), last("adam"))
    for invalid in (0., -1., np.inf, np.nan):
        with pytest.raises(ValueError):
            last("tsvec", tsvec_beta=invalid)


def test_tsvec_defaults_reproduce_stored_cell():
    """Defaults reproduce the stored E2.1 TSVEC curve of one ray pool (CUDA run, CPU replay:
    agreement to ~7 digits over the first iterations, see 09_e2_7.md TSVEC diagnosis)."""
    run = rq.blind.DEFAULT_OUT_ROOT / "e2_1_curves_val"
    if not (run / "cells").is_dir():
        pytest.skip("E2.1 run data not present")
    import tsvec_probe
    rows = tsvec_probe.find_cell(run, "A", 0, "ray")
    s1 = next(r for r in rows if r["stage"] == "S1")
    stored = {r["iterations"]: r for r in rows if r["stage"] == "S3" and r["solver"] == "tsvec"}
    cp = np.asarray(s1["candidates_cp"], np.float32)
    start = np.array([s1["start_x"], s1["start_y"]], np.float32)
    phi = dict(rq.targets("VAL"))["A"]
    coeffs = rq.sa.compute_phi_k(phi)
    for k, x in rq.solve("tsvec", cp, phi, coeffs[0], start, [5, 10], "cpu"):
        m = rq.describe(x, coeffs, start, None, [])
        assert m["winner"] == stored[k]["winner"]
        for metric in ("E_arclen", "E_param", "length"):
            assert m[metric] == pytest.approx(stored[k][metric], rel=1e-4)


def test_tsvec_options_in_config_and_cells(monkeypatch, tmp_path, case):
    _, phi, _, _ = case
    monkeypatch.setattr(rq.blind, "DEFAULT_OUT_ROOT", tmp_path)
    monkeypatch.setattr(rq, "targets", lambda _: [("fake", phi)])
    monkeypatch.setattr(rq, "teacher_matches", lambda *_: [])
    base = ["run_prior_quality.py", "--methods", "rw", "--pools", "2", "--seeds", "0",
            "--device", "cpu", "--smoke", "--solvers", "tsvec"]
    configs, rows = {}, {}
    for exp, extra in (("default", []), ("b100", ["--tsvec_beta", "100"]),
                       ("none", ["--tsvec_coupling", "none"])):
        monkeypatch.setattr(sys, "argv", base + ["--exp_id", exp] + extra)
        folder, rows[exp] = rq.run()
        configs[exp] = rq.json.loads((folder/"manifest.json").read_text())["identity"]["config"]
        names = sorted(p.name for p in (folder/"cells").glob("*.json"))
        configs[exp]["_cells"] = names
    # Defaults: no new keys, beta dict and cell names as in all earlier runs.
    assert "tsvec_coupling" not in configs["default"] and "tsvec_beta" not in configs["default"]
    assert configs["default"]["beta"] == {"adam": 100, "tsvec": 1}
    assert "tsvec_beta" not in rows["default"][0]
    assert configs["b100"]["beta"]["tsvec"] == 100 and configs["b100"]["tsvec_coupling"] == "fixed"
    assert configs["none"]["tsvec_coupling"] == "none"
    assert all(r["tsvec_beta"] == 100 for r in rows["b100"])
    assert len({tuple(c["_cells"]) for c in configs.values()}) == 3
    s0 = [[r["E_arclen"] for r in rows[e] if r["stage"] == "S1"] for e in rows]
    assert s0[0] == s0[1] == s0[2]  # identical inits across settings
    monkeypatch.setattr(sys, "argv", base[:-2] + ["--solvers", "adam", "--exp_id", "x",
                                                  "--tsvec_beta", "100"])
    with pytest.raises(SystemExit):
        rq.parse("curves")


def test_metrics_and_projection(case):
    start, _, _, coeffs = case
    x = np.zeros((1, 128, 2), dtype=np.float64)
    x[0, :, 0] = np.arange(128)/128
    before = x.copy()
    cp = rq.project(x, start)
    np.testing.assert_equal(cp[0, 0], start)
    np.testing.assert_equal(x, before)
    m = rq.describe(x, coeffs, start, None, [])
    assert m["curvature_p95"] == m["acc_param"] == m["jerk_param"] == 0.
    assert m["length"] == 127/128 and m["boundary"] == 128
    assert not m["feasible"] and m["start_error"] > 0
    assert np.isfinite(list(rq.smoothness(np.zeros_like(x[0])).values())).all()


def test_selection_and_references(case):
    start, phi, cp, coeffs = case
    x = rq.sa.render_control_points(cp, rq.B)
    for metric, score in (("E_param", rq.sa.ergodic_param_batch),
                          ("E_arclen", rq.sa.ergodic_arclen_batch)):
        assert rq.choose(x, coeffs, None, [], metric)[0] == score(x, *coeffs).argmin()
    rows = [dict(shape="A", seed=1, layout="none", objective=m, feasible=True,
                 E_param=i, E_arclen=3-i) for m in ("E_param", "E_arclen") for i in [1, 2]]
    best = list(ref.minima(rows))
    assert [r["R_frozen"] for r in best] == [1, 1]
    assert [r["E_param"] for r in best] == [1, 2]


def test_checkpoint_censoring():
    rows = [dict(iterations=i, E_arclen=v) for i, v in [(0, 4), (5, 3), (10, 2)]]
    assert rq.first_hit(rows, "E_arclen", 2, 1.5, 10) == (5, True)
    assert rq.first_hit(rows, "E_arclen", 1, 2, 10) == (10, True)
    assert rq.first_hit(rows, "E_arclen", 1, 1.1, 10) == (10, False)
    with pytest.raises(ValueError):
        rq.first_hit(rows, "E_arclen", 1, 1.1, 20)
    assert rq.checkpoints("sun", [0, 500, 1000]) == [500, 600]


@pytest.mark.parametrize("name", ["dice6", "diagonal_barrier", "u_trap", "narrow_gate"])
def test_obstacle_segments(name):
    import workspace_obstacles as wo
    obs, walls = rq.layout(name)
    centers, _, _ = wo.arrays(obs)
    x = centers[0] + np.array([[[-.2, 0], [.2, 0]]])
    assert rq.violations(x, obs, walls)[0]


def test_stress_targets():
    shapes = rq.targets("stress")
    assert len(dict(shapes)) == len(shapes) == 126
    assert all(x.shape == (64, 64) and x.max() == 1 for _, x in shapes)



def test_thresholds_use_s2_and_keep_failures():
    rows = [dict(stage=s, iterations=k, solver=name, E_arclen=e, layout="dice6", feasible=f)
            for s, k, name, e, f in [("S1", 0, "none", .1, True), ("S2", 0, "none", 3, True),
                                    ("S3", 5, "adam", .5, False), ("S3", 10, "adam", 1.5, True)]]
    hits = list(rq.endpoints(rows, {"E_param": None, "E_arclen": 1.}))
    assert [(h["iterations"], h["event"]) for h in hits] == [(10, True), (10, True), (10, False)]


def test_measured_thresholds():
    rows = [dict(iterations=k, solver="tsvec", repeat=0, measured_seconds=t, E_param=e)
            for k, t, e in [(0, .1, 2), (25, .6, 1.4), (100, .9, 1.2)]]
    hits = list(rq.timed_endpoints(rows, {"E_param": 1.}))
    assert [h["measured_seconds"] for h in hits] == [.1, .6, .9]
    assert [h["event"] for h in hits] == [True, True, False]


def test_stability_and_envelope():
    best = [dict(objective=m, R_frozen=.93, R_E_param=1., R_E_arclen=1.)
            for m in ("E_param", "E_arclen")]
    assert all(r["escalate"] for r in ref.stability(best))
    data = [dict(stage="S3", iterations=k, method="ray", pool=16, seed=0, shape="A", steps=16,
                 solver="adam", layout="none", E_param=e, E_arclen=2., R_E_param=1., R_E_arclen=1.)
            for k, e in [(25, .1), (1000, .7)]]
    results = list(rq.extended_reference(data))
    assert [(r["R_extended"], r["better"]) for r in results] == [(.7, 1), (1., 0)]


def test_repeated_rays_with_common_start(case):
    start, phi, _, _ = case
    streams = rq.rng_streams.RngStreams("RQ2", "A", 0)
    full = rq.generate("ray", 16, 16, phi, start, streams, "cpu")
    single = rq.generate("ray", 1, 16, phi, start, streams, "cpu")
    np.testing.assert_array_equal(single[0], full[0])
    assert np.unique(full[:, 1], axis=0).shape[0] == 16


def test_resume_before_writing(monkeypatch, tmp_path, case):
    _, phi, _, _ = case
    monkeypatch.setattr(rq.blind, "DEFAULT_OUT_ROOT", tmp_path)
    monkeypatch.setattr(rq, "targets", lambda _: [("fake", phi)])
    monkeypatch.setattr(rq, "teacher_matches", lambda *_: [])
    argv = ["run_prior_quality.py", "--exp_id", "test", "--methods", "rw", "--solvers", "adam",
            "--pools", "1", "--seeds", "0", "--device", "cpu", "--smoke"]
    monkeypatch.setattr(sys, "argv", argv)
    folder, original = rq.run()
    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    _, resumed = rq.run(evaluate=lambda *_: pytest.fail("Recomputed complete cell"))
    assert resumed == original
    manifest = (folder/"manifest.json").read_bytes()
    monkeypatch.setattr(sys, "argv", argv + ["--resume", "--steps", "4"])
    with pytest.raises(rq.fingerprint.IncompatibleResumeError):
        rq.run()
    assert (folder/"manifest.json").read_bytes() == manifest



def test_unavailable_obstacle_reference_is_not_a_censored_event():
    rows = [dict(shape="A", seed=1, layout="dice6", objective=m, feasible=False,
                 E_param=.1, E_arclen=.2) for m in ("E_param", "E_arclen")]
    refs = {r["objective"]: r["R_frozen"] for r in ref.minima(rows)}
    assert refs == {"E_param": None, "E_arclen": None}
    assert list(rq.endpoints(rows, refs)) == []
    timed = [dict(solver="adam", repeat=0, iterations=0, **rows[0])]
    assert list(rq.timed_endpoints(timed, refs)) == []
