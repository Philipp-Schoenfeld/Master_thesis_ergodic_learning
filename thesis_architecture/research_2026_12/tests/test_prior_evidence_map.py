"""Unit tests for analyze_prior_evidence_map.py (pure CPU/NumPy, no PyTorch/JAX)."""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import pytest

_TA_ROOT = Path(__file__).resolve().parents[2]
if str(_TA_ROOT) not in sys.path:
    sys.path.insert(0, str(_TA_ROOT))

from research_2026_12 import analyze_prior_evidence_map as apm  # noqa: E402


def _make_row(
    shape: str,
    seed: int,
    method: str,
    *,
    pool: int = 16,
    stage: str = "S3",
    solver: str = "adam",
    iterations: int = 100,
    e_arc: float = 0.1,
    e_par: float = 0.1,
    length: float = 5.0,
    jerk_c: float = 100.0,
    feasible: bool = True,
    r_arc: float = 0.05,
    r_par: float = 0.05,
    sx: float = 0.25,
    sy: float = 0.75,
    layout: str = "none",
) -> dict:
    return dict(
        shape=shape,
        seed=seed,
        start_x=sx,
        start_y=sy,
        layout=layout,
        method=method,
        pool=pool,
        stage=stage,
        solver=solver,
        iterations=iterations,
        E_arclen=e_arc,
        E_param=e_par,
        length=length,
        jerk_constant=jerk_c,
        jerk_phys=jerk_c / (length ** 3),
        feasible=feasible,
        R_E_arclen=r_arc,
        R_E_param=r_par,
    )


def test_shape_family_and_val_duplicate_merge():
    assert apm.density_unit("A", True) == apm.density_unit("greek_upper_0", True)
    assert apm.density_unit("A", False) != apm.density_unit("greek_upper_0", False)
    assert apm.shape_family("A") == "glyph"
    assert apm.shape_family("cjk_10") == "glyph"
    assert apm.shape_family("rand_gmm_complex_20") == "gmm"
    assert apm.shape_family("rand_ana_poly_10") == "analytic_polygon"
    assert apm.shape_family("organic_30") == "organic"
    assert apm.shape_family("conf_U0411") == "glyph"
    assert apm.shape_family("conf_gmm_900000") == "gmm"
    assert apm.shape_family("conf_ana_poly_900006") == "analytic_polygon"
    assert apm.shape_family("conf_organic_900013") == "organic"
    assert apm.shape_family("stress_rings_r0.3_s0") == "rings"
    assert apm.shape_family("stress_far_d0.3_s1") == "far"


def test_verify_start_pairing_detects_mismatch():
    a = {("A", 0): _make_row("A", 0, "dit630", sx=0.1, sy=0.2)}
    b = {("A", 0): _make_row("A", 0, "tsp_fill", sx=0.1, sy=0.25)}
    with pytest.raises(ValueError, match="Start coordinate mismatch"):
        apm.verify_start_pairing(a, b)


def test_strict_dominance_counts_and_feasibility_first():
    a = {
        ("s1", 0): _make_row("s1", 0, "dit630", e_arc=0.1, jerk_c=50.0, length=4.0, feasible=True),
        ("s2", 0): _make_row("s2", 0, "dit630", e_arc=0.2, jerk_c=50.0, length=6.0, feasible=True),
        ("s3", 0): _make_row("s3", 0, "dit630", e_arc=0.3, jerk_c=90.0, length=6.0, feasible=True),
        ("s4", 0): _make_row("s4", 0, "dit630", e_arc=0.9, jerk_c=900.0, length=9.0, feasible=True),
    }
    b = {
        ("s1", 0): _make_row("s1", 0, "tsp_fill", e_arc=0.2, jerk_c=80.0, length=5.0, feasible=True),
        ("s2", 0): _make_row("s2", 0, "tsp_fill", e_arc=0.1, jerk_c=80.0, length=5.0, feasible=True),
        ("s3", 0): _make_row("s3", 0, "tsp_fill", e_arc=0.1, jerk_c=40.0, length=5.0, feasible=True),
        ("s4", 0): _make_row("s4", 0, "tsp_fill", e_arc=0.1, jerk_c=40.0, length=5.0, feasible=False),
    }
    w2, l2, m2, _ = apm.strict_dominance_counts(a, b, ("E_arclen", "jerk_constant"), feasibility_first=False)
    assert (w2, l2, m2) == (1, 2, 1)
    wf, lf, mf, _ = apm.strict_dominance_counts(a, b, ("E_arclen", "jerk_constant"), feasibility_first=True)
    # s4 flips from loss to win because A is feasible and B is infeasible
    assert (wf, lf, mf) == (2, 1, 1)


def test_miso_sbo_uses_only_pre_solver_s1_no_peeking():
    # Shape 1: dit630 better at S1 (0.1 < 0.5) AND worse at S3 (0.9 > 0.2) -> SBO MUST still pick dit630!
    # Shape 2: tsp_fill better at S1 (0.1 < 0.5) AND better at S3 (0.2 < 0.4) -> SBO picks tsp_fill.
    rows = [
        _make_row("conf_gmm_900000", 0, "dit630", stage="S1", solver="none", iterations=0, e_arc=0.1),
        _make_row("conf_gmm_900000", 0, "tsp_fill", stage="S1", solver="none", iterations=0, e_arc=0.5),
        _make_row("conf_gmm_900000", 0, "dit630", stage="S3", solver="adam", iterations=100, e_arc=0.9),
        _make_row("conf_gmm_900000", 0, "tsp_fill", stage="S3", solver="adam", iterations=100, e_arc=0.2),
        _make_row("conf_gmm_900001", 0, "dit630", stage="S1", solver="none", iterations=0, e_arc=0.5),
        _make_row("conf_gmm_900001", 0, "tsp_fill", stage="S1", solver="none", iterations=0, e_arc=0.1),
        _make_row("conf_gmm_900001", 0, "dit630", stage="S3", solver="adam", iterations=100, e_arc=0.4),
        _make_row("conf_gmm_900001", 0, "tsp_fill", stage="S3", solver="adam", iterations=100, e_arc=0.2),
    ]
    # Add required dummy slices for iterations 0, 25, 1000 so compute_miso_sbo_offline can run on CONF25
    for it in (25, 1000):
        for sh in ("conf_gmm_900000", "conf_gmm_900001"):
            for m in ("dit630", "tsp_fill"):
                rows.append(_make_row(sh, 0, m, stage="S3", solver="adam", iterations=it, e_arc=0.2))
    # Also add pool=1 and sun slices minimally? Instead call only CONF25 pool=16 adam via empty other sets
    summary, contrasts = apm.compute_miso_sbo_offline({"OOD_STRESS": ([
        {**r, "shape": "stress_far_d0.1_s0" if r["shape"].endswith("0") else "stress_rings_r0.2_s0"}
        for r in rows
    ], False, False)}, n_boot=200)
    sbo_100 = [r for r in summary if r["iterations"] == 100 and r["policy"] == "miso_sbo"][0]
    orc_100 = [r for r in summary if r["iterations"] == 100 and r["policy"] == "oracle_min"][0]
    # SBO picks dit630 on shape 1 (0.9/0.05=18.0) and tsp_fill on shape 2 (0.2/0.05=4.0) -> median = 11.0
    assert sbo_100["frac_picked_dit630"] == 0.5
    assert math.isclose(sbo_100["e_arc_over_R_p50"], 11.0, rel_tol=1e-6)
    # Oracle picks tsp_fill on both (0.2/0.05=4.0) -> median = 4.0
    assert math.isclose(orc_100["e_arc_over_R_p50"], 4.0, rel_tol=1e-6)
    assert len(contrasts) > 0


def test_paired_log_ratio_merges_val_duplicate():
    a = {
        ("A", 0): _make_row("A", 0, "dit630", e_arc=0.2),
        ("greek_upper_0", 0): _make_row("greek_upper_0", 0, "dit630", e_arc=0.2),
        ("digit_5", 0): _make_row("digit_5", 0, "dit630", e_arc=0.1),
    }
    b = {
        ("A", 0): _make_row("A", 0, "tsp_fill", e_arc=0.4),
        ("greek_upper_0", 0): _make_row("greek_upper_0", 0, "tsp_fill", e_arc=0.4),
        ("digit_5", 0): _make_row("digit_5", 0, "tsp_fill", e_arc=0.2),
    }
    s = apm.paired_log_ratio_summary(a, b, "E_arclen", merge_val_duplicate=True, n_boot=200)
    assert s["n_pairs"] == 3
    assert s["n_units"] == 2
    assert math.isclose(s["ratio_median"], 0.5, rel_tol=1e-6)


def test_codex_joint_csv_exact_reproduction():
    conf_csv = apm.RUNS_DIR / "e2_5_curves_conf" / "curves.csv"
    codex_csv = apm.RESEARCH_DIR / "codex_phase2" / "joint.csv"
    if not (conf_csv.exists() and codex_csv.exists()):
        pytest.skip("Local CONF25 or codex_phase2/joint.csv not present")
    conf_rows = apm.load_curves(conf_csv)
    res = apm.verify_codex_joint_csv(conf_rows, codex_csv)
    assert res["n_rows"] == 16
    assert res["n_mismatches"] == 0


def test_fast_bootstrap_matches_stats_cluster_bootstrap():
    import numpy as np
    from research_2026_12 import stats

    vals = np.array([-0.5, -0.2, 0.1, -0.3, 0.4, -0.1, -0.6, 0.05, -0.25, 0.2])
    for stat_name, fn in (("median", np.median), ("mean", np.mean)):
        ref = stats.cluster_bootstrap_ci(vals, clusters=None, stat=fn, n_boot=1000, seed=7)
        got = apm._bootstrap_ci(vals, clusters=None, stat=stat_name, n_boot=1000, seed=7)
        assert math.isclose(got["estimate"], ref["estimate"], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(got["lo"], ref["lo"], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(got["hi"], ref["hi"], rel_tol=1e-12, abs_tol=1e-12)


def test_cli_help():
    with pytest.raises(SystemExit) as exc:
        apm.main(["--help"])
    assert exc.value.code == 0
