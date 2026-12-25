"""Unit and read-only integration tests for analyze_e23_obs_report.py."""
from __future__ import annotations

import csv
import json
import math
import pathlib
import sys

import pytest

_TESTS = pathlib.Path(__file__).resolve().parent
_THESIS = _TESTS.parents[1]
if str(_THESIS) not in sys.path:
    sys.path.insert(0, str(_THESIS))

from research_2026_12 import analyze_e23_obs_report as obs  # noqa: E402


def _row(
    shape: str,
    layout: str,
    method: str,
    pool: int,
    stage: str,
    solver: str,
    iterations: int,
    feasible: bool,
    e_arc: float,
    e_par: float | None = None,
    length: float = 4.0,
    start_x: float = 0.5,
    start_y: float = 0.5,
    polish_s: float = 0.25,
    tsvec_beta: float = 100.0,
    tsvec_coupling: str = "fixed",
) -> dict[str, str]:
    e_par = e_arc * 0.8 if e_par is None else e_par
    return {
        "shape": shape,
        "seed": "0",
        "start_x": str(start_x),
        "start_y": str(start_y),
        "layout": layout,
        "method": method,
        "pool": str(pool),
        "steps": "16",
        "tsvec_beta": str(tsvec_beta),
        "tsvec_coupling": tsvec_coupling,
        "stage": stage,
        "solver": solver,
        "iterations": str(iterations),
        "raw_start_error": "0.0",
        "polish_grad_calls": "100" if stage == "S2" else "0",
        "polish_seconds": str(polish_s if stage == "S2" else 0.0),
        "winner": "0",
        "E_param": str(e_par),
        "E_arclen": str(e_arc),
        "length": str(length),
        "start_error": "0.0",
        "feasible": "True" if feasible else "False",
        "spatially_valid_count": str(pool if feasible else 0),
        "collision": "False" if feasible else "True",
        "outside": "0.0",
        "boundary": "0",
        "correction": "0.05",
        "acc_param": "10.0",
        "jerk_param": "100.0",
        "acc_constant": str(2.0 * (length ** 2)),
        "jerk_constant": str(3.0 * (length ** 3)),
        "curvature_p95": "12.0",
        "R_E_param": "0.1",
        "log_ratio_E_param": str(math.log(e_par / 0.1)),
        "beats_E_param": "False",
        "R_E_arclen": "0.1",
        "log_ratio_E_arclen": str(math.log(e_arc / 0.1)),
        "beats_E_arclen": "False",
    }


def test_win_decomposition_exact_and_duplicate_merge():
    # A and greek_upper_0 map to the same density unit; digit_5, organic_0, rand_gmm_10 are distinct units.
    rows = [
        # A: dit630 feasible, tsp_fill infeasible -> +1 (win_feas_only)
        _row("A", "u_trap", "dit630", 16, "S3", "adam", 100, True, 0.20),
        _row("A", "u_trap", "tsp_fill", 16, "S3", "adam", 100, False, 0.10),
        # greek_upper_0: both feasible, dit630 lower energy -> +1 (win_energy_both_feas), ratio 0.5
        _row("greek_upper_0", "u_trap", "dit630", 16, "S3", "adam", 100, True, 0.25),
        _row("greek_upper_0", "u_trap", "tsp_fill", 16, "S3", "adam", 100, True, 0.50),
        # digit_5: neither feasible -> 0 (tie_both_infeas)
        _row("digit_5", "u_trap", "dit630", 16, "S3", "adam", 100, False, 0.90),
        _row("digit_5", "u_trap", "tsp_fill", 16, "S3", "adam", 100, False, 0.80),
        # organic_0: both feasible, tsp_fill lower energy -> -1 (loss_energy_both_feas), ratio 2.0
        _row("organic_0", "u_trap", "dit630", 16, "S3", "adam", 100, True, 0.80),
        _row("organic_0", "u_trap", "tsp_fill", 16, "S3", "adam", 100, True, 0.40),
        # rand_gmm_10: tsp_fill feasible only -> -1 (loss_feas_only)
        _row("rand_gmm_10", "u_trap", "dit630", 16, "S3", "adam", 100, False, 0.15),
        _row("rand_gmm_10", "u_trap", "tsp_fill", 16, "S3", "adam", 100, True, 0.30),
    ]
    out = obs.compute_win_decomposition(rows, layouts=("u_trap",), n_boot=200)
    rec = [r for r in out if r["metric"] == "E_arclen"][0]
    assert rec["n_cells"] == 5
    assert rec["n_units"] == 4  # A + greek_upper_0 merged
    assert rec["win_feas_only"] == 1
    assert rec["win_energy_both_feas"] == 1
    assert rec["tie_both_infeas"] == 1
    assert rec["loss_energy_both_feas"] == 1
    assert rec["loss_feas_only"] == 1
    assert math.isclose(rec["mean_win_score"], 0.0, abs_tol=1e-12)
    assert rec["n_both_feasible"] == 2
    assert rec["cond_n_units"] == 2
    # Log-ratios are log(0.5) and log(2.0), median is 0.0 -> factor = 1.0
    assert math.isclose(rec["cond_factor"], 1.0, rel_tol=1e-9)


def test_solver_transitions_and_physical_smoothness():
    rows = [
        # Shape A: S0 False -> S2 True -> Adam 100 True, TSVEC 1000 False (regression!)
        _row("A", "narrow_gate", "dit630", 16, "S0", "none", 0, False, 1.0, length=3.0),
        _row("A", "narrow_gate", "dit630", 16, "S2", "none", 0, True, 0.5, length=4.0),
        _row("A", "narrow_gate", "dit630", 16, "S3", "adam", 100, True, 0.2, length=5.0),
        _row("A", "narrow_gate", "dit630", 16, "S3", "tsvec", 1000, False, 0.4, length=4.0),
        # Shape digit_5: S0 False -> S2 False -> Adam 100 True (rescue!), TSVEC 1000 False
        _row("digit_5", "narrow_gate", "dit630", 16, "S0", "none", 0, False, 1.2, length=3.0),
        _row("digit_5", "narrow_gate", "dit630", 16, "S2", "none", 0, False, 0.8, length=4.0),
        _row("digit_5", "narrow_gate", "dit630", 16, "S3", "adam", 100, True, 0.3, length=5.0),
        _row("digit_5", "narrow_gate", "dit630", 16, "S3", "tsvec", 1000, False, 0.5, length=4.0),
    ]
    trans = {r["transition"]: r for r in obs.compute_solver_transitions(rows, layouts=("narrow_gate",))}
    assert trans["S0_to_S2_polish"]["infeas_to_feas_rescue"] == 1
    assert trans["S2_to_adam_100"]["infeas_to_feas_rescue"] == 1
    assert trans["S2_to_adam_100"]["feas_to_infeas_regression"] == 0
    assert trans["S2_to_tsvec_1000"]["feas_to_infeas_regression"] == 1
    assert math.isclose(trans["S2_to_tsvec_1000"]["net_feas_delta"], -0.5)

    stages = {(r["stage"], r["solver"], r["iterations"]): r for r in obs.compute_stage_progression(rows, layouts=("narrow_gate",))}
    a100 = stages[("S3", "adam", 100)]
    assert math.isclose(a100["jerk_phys_med_feas"], 3.0, rel_tol=1e-9)
    assert math.isclose(a100["acc_phys_med_feas"], 2.0, rel_tol=1e-9)


def test_obs_vs_free_penalty_start_filter_and_tsvec_beta(tmp_path: pathlib.Path):
    free_adam = tmp_path / "free_adam.csv"
    free_tsvec = tmp_path / "free_tsvec.csv"
    f_adam_rows = [
        _row("A", "none", "dit630", 16, "S1", "none", 0, True, 0.50, start_x=0.5, start_y=0.5),
        _row("digit_5", "none", "dit630", 16, "S1", "none", 0, True, 0.40, start_x=0.2, start_y=0.2),
        _row("A", "none", "dit630", 16, "S3", "adam", 100, True, 0.10, start_x=0.5, start_y=0.5),
        _row("digit_5", "none", "dit630", 16, "S3", "adam", 100, True, 0.20, start_x=0.2, start_y=0.2),
    ]
    f_tsvec_rows = [
        # beta=1 row must be ignored; beta=100 row must be matched
        _row("A", "none", "dit630", 16, "S3", "tsvec", 1000, True, 9.99, tsvec_beta=1.0, start_x=0.5, start_y=0.5),
        _row("A", "none", "dit630", 16, "S3", "tsvec", 1000, True, 0.25, tsvec_beta=100.0, start_x=0.5, start_y=0.5),
    ]
    obs._write_csv(free_adam, f_adam_rows)
    obs._write_csv(free_tsvec, f_tsvec_rows)

    obs_rows = [
        # A has identical start (0.5, 0.5), ratio 2.0; digit_5 has redrawn start (0.8, 0.8), ratio 4.0
        _row("A", "u_trap", "dit630", 16, "S2", "none", 0, True, 1.00, start_x=0.5, start_y=0.5),
        _row("digit_5", "u_trap", "dit630", 16, "S2", "none", 0, True, 1.60, start_x=0.8, start_y=0.8),
        _row("A", "u_trap", "dit630", 16, "S3", "tsvec", 1000, True, 0.50, start_x=0.5, start_y=0.5),
    ]
    pen = obs.compute_obs_vs_free_penalty(
        obs_rows, free_adam_csv=free_adam, free_tsvec_b100_csv=free_tsvec, layouts=("u_trap",), n_boot=200
    )
    idx = {(r["comparison"], r["subset"]): r for r in pen}
    assert idx[("S2_vs_S1", "all_shapes")]["n_shapes"] == 2
    assert idx[("S2_vs_S1", "all_shapes")]["n_same_start"] == 1
    assert idx[("S2_vs_S1", "same_start_only")]["n_shapes"] == 1
    assert math.isclose(idx[("S2_vs_S1", "same_start_only")]["ratio_E_arclen_feas"], 2.0, rel_tol=1e-9)
    assert math.isclose(idx[("tsvec_1000", "same_start_only")]["ratio_E_arclen_feas"], 2.0, rel_tol=1e-9)


def test_by_family_merges_duplicate_glyph():
    rows = [
        _row("A", "dice6", "dit630", 16, "S3", "adam", 100, True, 0.1),
        _row("A", "dice6", "tsp_fill", 16, "S3", "adam", 100, True, 0.2),
        _row("greek_upper_0", "dice6", "dit630", 16, "S3", "adam", 100, True, 0.1),
        _row("greek_upper_0", "dice6", "tsp_fill", 16, "S3", "adam", 100, True, 0.2),
        _row("rand_gmm_complex_0", "dice6", "dit630", 16, "S3", "adam", 100, True, 0.15),
        _row("rand_gmm_complex_0", "dice6", "tsp_fill", 16, "S3", "adam", 100, True, 0.30),
        _row("rand_ana_poly_complex_0", "dice6", "dit630", 16, "S3", "adam", 100, True, 0.12),
        _row("rand_ana_poly_complex_0", "dice6", "tsp_fill", 16, "S3", "adam", 100, True, 0.24),
        _row("organic_0", "dice6", "dit630", 16, "S3", "adam", 100, True, 0.3),
        _row("organic_0", "dice6", "tsp_fill", 16, "S3", "adam", 100, True, 0.1),
    ]
    fam = {r["shape_family"]: r for r in obs.compute_by_family(rows, layouts=("dice6",), n_boot=100)}
    assert set(fam) == {"glyph", "gmm", "ana_poly", "organic"}
    assert fam["glyph"]["n_cells"] == 2
    assert fam["glyph"]["n_units"] == 1  # A and greek_upper_0 merged
    assert fam["gmm"]["n_units"] == 1  # complex GMM included in gmm
    assert fam["ana_poly"]["n_units"] == 1  # complex polygon included in ana_poly
    assert fam["glyph"]["small_n"] is True
    assert math.isclose(fam["glyph"]["mean_win_score"], 1.0)
    assert math.isclose(fam["organic"]["mean_win_score"], -1.0)


@pytest.mark.skipif(
    not (obs.DEFAULT_RUNS / "e2_3_u_trap" / "status.json").exists(),
    reason="e2_3_u_trap not present locally",
)
def test_readonly_integration_on_real_u_trap(tmp_path: pathlib.Path):
    out_dir = tmp_path / "obs_u_trap"
    diag = obs.run_report(
        runs_dir=obs.DEFAULT_RUNS,
        out_dir=out_dir,
        layouts=("u_trap",),
        validate_full=False,
        n_boot=200,
        no_figures=False,
    )
    assert diag["n_curve_rows"] == 5700
    assert (out_dir / "obs_stage_progression.csv").exists()
    assert (out_dir / "obs_win_decomposition.csv").exists()
    assert (out_dir / "obs_solver_transitions.csv").exists()
    assert (out_dir / "obs_by_family.csv").exists()
    assert (out_dir / "obs_vs_free_penalty.csv").exists()
    assert (out_dir / "fig_e2_3_obs_overview.png").stat().st_size > 20_000
    assert (out_dir / "fig_e2_3_obs_failure_cases.png").stat().st_size > 20_000
    assert len(diag["panel_cases"]) == 4
    with (out_dir / "obs_by_family.csv").open("r", encoding="utf-8", newline="") as f:
        frows = [r for r in csv.DictReader(f) if r["a"] == "dit630" and int(r["pool"]) == 16]
    assert sum(int(r["n_units"]) for r in frows) == 24
