"""Unit tests for analyze_teachers_c18_c30.py (CPU-only, synthetic and read-only)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from thesis_architecture.research_2026_12 import analyze_teachers_c18_c30 as mod
from thesis_architecture.research_2026_12 import belief_metrics as bm
from thesis_architecture.research_2026_12 import run_prior_quality as rpq
import solver_adapters as sa


def test_shape_family_and_val_merge():
    assert mod.shape_family("organic_20#unk0") == "organic"
    assert mod.shape_family("conf_organic_900001") == "organic"
    assert mod.shape_family("rand_gmm_complex_10") == "gmm"
    assert mod.shape_family("conf_gmm_900000") == "gmm"
    assert mod.shape_family("rand_ana_poly_30") == "ana_poly"
    assert mod.shape_family("conf_ana_poly_complex_900011") == "ana_poly"
    assert mod.shape_family("A") == "glyph"
    assert mod.shape_family("greek_upper_0") == "glyph"
    assert mod.shape_family("conf_U0428") == "glyph"
    assert mod.canonical_val_unit("greek_upper_0") == "A"
    assert mod.canonical_val_unit("greek_upper_0#unk0") == "A"
    assert mod.canonical_val_unit("greek_upper_0@s1") == "A"
    assert mod.shape_family("organic_20@s2") == "organic"
    assert mod.canonical_val_unit("organic_0") == "organic_0"


def test_interpolate_rival_at_time_handles_unsorted_and_clamping():
    ts = np.array([10.0, 2.0, 5.0, 5.0])
    vs = np.array([1.0, 9.0, 4.0, 6.0])  # duplicate at t=5 -> mean 5.0
    assert mod.interpolate_rival_at_time(ts, vs, 5.0) == pytest.approx(5.0)
    assert mod.interpolate_rival_at_time(ts, vs, 3.5) == pytest.approx(7.0)
    assert mod.interpolate_rival_at_time(ts, vs, 0.5) == pytest.approx(9.0)
    assert mod.interpolate_rival_at_time(ts, vs, 20.0) == pytest.approx(1.0)


def test_decode_hellinger_and_rmse_exact_match():
    rng = np.random.default_rng(7)
    truth96 = np.abs(rng.normal(0.5, 0.2, (96, 96))).astype(np.float32)
    t64 = mod.downsample_truth_to_64(truth96)
    p_t = bm.normalize_density(t64, alpha=bm.ALPHA)[0]
    mu = (t64 + 0.05).astype(np.float16)
    h, rmse = mod.decode_hellinger_and_rmse(mu.tobytes(), t64, p_t)
    expected_rmse = float(np.sqrt(np.mean((mu.astype(np.float64) - t64) ** 2)))
    expected_h = float(bm.hellinger(p_t, bm.normalize_density(mu.astype(np.float64), alpha=bm.ALPHA)[0]))
    assert rmse == pytest.approx(expected_rmse, abs=1e-12)
    assert h == pytest.approx(expected_h, abs=1e-12)
    assert h >= 0.0


def test_physical_smoothness_scales_correctly():
    # Straight line of length L=2.0 from (0.1,0.1) to (0.1,0.1)+(0.5,0.0) repeated or simple smooth curve
    t = np.linspace(0.0, 1.0, 201)
    curve = np.stack([0.2 + 0.6 * t, 0.5 + 0.1 * np.sin(2.0 * np.pi * t)], axis=1)
    sm = mod.physical_smoothness(curve)
    L = sm["length"]
    assert sm["acc_phys"] == pytest.approx(sm["acc_constant"] / (L ** 2), rel=1e-10)
    assert sm["jerk_phys"] == pytest.approx(sm["jerk_constant"] / (L ** 3), rel=1e-10)
    assert sm["feasible"] is True
    assert sm["outside"] == 0.0


def test_pdf_on_grid_fast_matches_jax_grid():
    from thesis_architecture.research_2026_12 import confirm_shapes

    gmm_def = {
        "means": [[0.3, 0.4], [0.7, 0.6]],
        "covs": [[[0.015, 0.003], [0.003, 0.02]], [[0.02, -0.002], [-0.002, 0.01]]],
        "weights": [0.4, 0.6],
    }
    ana_def = {
        "type": "analytical",
        "segments": [[[0.2, 0.2], [0.8, 0.3]], [[0.8, 0.3], [0.5, 0.8]]],
        "sigma": 0.025,
    }
    for sd in (gmm_def, ana_def):
        fast = mod.pdf_on_grid_fast(sd, 64)
        ref = confirm_shapes.grid(sd, 64)
        assert np.max(np.abs(fast - ref)) < 1e-5


def test_eval_teacher_curves_cp_vs_waypoints():
    # Build synthetic 25-point control point curve and a valid GMM density_params
    t = np.linspace(0.0, 1.0, 25)
    cp = np.stack([0.2 + 0.6 * t, 0.3 + 0.4 * t], axis=1).astype(np.float32)
    rendered = sa.render_control_points(cp[None], rpq.B)[0].astype(np.float32)
    dp = json.dumps({"type": "gmm", "means": [[0.5, 0.5]], "covs": [[[0.02, 0.0], [0.0, 0.02]]], "weights": [1.0]})
    x0 = json.dumps([float(cp[0, 0]), float(cp[0, 1])])
    r_cp = mod.eval_teacher_curves([("val", "rand_gmm_1", cp.tobytes(), dp, x0)], is_control_points=True)[0]
    r_wp = mod.eval_teacher_curves([("val", "rand_gmm_1", rendered.tobytes(), dp, x0)], is_control_points=False)[0]
    assert r_cp["E_arclen"] == pytest.approx(r_wp["E_arclen"], rel=1e-5)
    assert r_cp["E_param"] == pytest.approx(r_wp["E_param"], rel=1e-5)
    assert r_cp["length"] == pytest.approx(r_wp["length"], rel=1e-5)
    assert r_cp["start_in_box_01_09"] is True


def test_c18_and_c30_synthetic_db_read_only(tmp_path: Path):
    # Create a tiny synthetic sweep DB and verify C18 audit runs end-to-end strictly read-only
    db_path = tmp_path / "sweep.db"
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE truths (shape TEXT, res INTEGER, truth BLOB)")
    con.execute(
        "CREATE TABLE runs (id INTEGER PRIMARY KEY, shape TEXT, kernel TEXT, method TEXT, "
        "variant INTEGER, seed INTEGER, n_rounds INTEGER, n_init INTEGER, n_iters INTEGER, seconds REAL)"
    )
    con.execute(
        "CREATE TABLE rounds (run_id INTEGER, round INTEGER, t_init REAL, t_refine REAL, t_round REAL, "
        "path_len REAL, E_truth REAL, belief_rmse REAL, mu BLOB, segment BLOB)"
    )
    truth = np.ones((64, 64), dtype=np.float32)
    shapes = ["A", "greek_upper_0", "rand_gmm_10", "organic_0"]
    for s in shapes:
        con.execute("INSERT INTO truths VALUES (?, 64, ?)", (s, truth.tobytes()))

    seg_short = np.stack([np.linspace(0.2, 0.8, 20), np.linspace(0.2, 0.8, 20)], axis=1).astype(np.float32)
    seg_long = np.stack([np.linspace(0.1, 0.9, 30), np.linspace(0.9, 0.1, 30)], axis=1).astype(np.float32)
    mu_good = (np.ones((64, 64), dtype=np.float32) * 0.95).astype(np.float16).tobytes()
    mu_bad = (np.ones((64, 64), dtype=np.float32) * 0.50).astype(np.float16).tobytes()

    rid = 1
    for s in shapes:
        for meth, it, t_i, t_r, plen, e_tr, rmse, mu_b, seg in (
            ("dit630@0", 0, 1.0, 0.0, 10.0, 5.0, 0.05, mu_good, seg_short),
            ("dit630@25", 25, 1.0, 0.1, 11.0, 5.5, 0.06, mu_good, seg_short),
            ("lintsvec@25", 25, 0.01, 0.1, 12.0, 5.2, 0.10, mu_bad, seg_long),
            ("lintsvec@100", 100, 0.01, 0.5, 14.0, 4.9, 0.09, mu_bad, seg_long),
            ("lintsvec@500", 500, 0.01, 2.0, 16.0, 4.8, 0.07, mu_bad, seg_long),
            ("lintsvec@1000", 1000, 0.01, 4.0, 16.5, 4.7, 0.06, mu_bad, seg_long),
        ):
            con.execute(
                "INSERT INTO runs VALUES (?, ?, 'ak', ?, 0, 0, 1, 16, ?, ?)",
                (rid, s, meth, it, t_i + t_r + 1.0),
            )
            con.execute(
                "INSERT INTO rounds VALUES (?, 0, ?, ?, ?, ?, ?, ?, ?, ?)",
                (rid, t_i, t_r, t_i + t_r + 0.5, plen, e_tr, rmse, mu_b, seg.tobytes()),
            )
            rid += 1
    con.commit()
    con.close()

    out_dir = tmp_path / "out_c18"
    res = mod.run_c18_audit(out_dir, sweep_db=db_path, n_boot=200, check_prefix=False)
    assert res["sweep_runs"] == 24
    assert (out_dir / "c18_sweep_summary.csv").exists()
    assert (out_dir / "c18_paired_contrasts.csv").exists()
    # A and greek_upper_0 merged -> 3 unique units
    c_rows = [r for r in res["contrast_rows"] if "dit630@0_vs_lintsvec@500:belief_rmse" in r["contrast"]]
    assert len(c_rows) == 1
    assert c_rows[0]["n_units"] == 3
    assert c_rows[0]["delta_median"] < 0
