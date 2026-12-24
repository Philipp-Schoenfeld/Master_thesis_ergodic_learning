"""Unit tests for thesis_architecture/research_2026_12/analyze_reference_hull.py."""
from __future__ import annotations

import csv
import math
import pathlib
import sys

import pytest

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(_HERE.parents[1]))

from research_2026_12 import analyze_reference_hull as arh  # noqa: E402


def _write(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def test_recompute_thresholds_exact_and_censoring():
    curves = [
        {"shape": "A", "seed": "0", "layout": "none", "method": "dit630", "pool": "16", "steps": "16",
         "stage": "S1", "solver": "none", "iterations": "0", "E_arclen": "0.50", "E_param": "0.50"},
        {"shape": "A", "seed": "0", "layout": "none", "method": "dit630", "pool": "16", "steps": "16",
         "stage": "S3", "solver": "adam", "iterations": "25", "E_arclen": "0.19", "E_param": "0.25"},
        {"shape": "A", "seed": "0", "layout": "none", "method": "dit630", "pool": "16", "steps": "16",
         "stage": "S3", "solver": "adam", "iterations": "100", "E_arclen": "0.14", "E_param": "0.16"},
        {"shape": "A", "seed": "0", "layout": "none", "method": "dit630", "pool": "16", "steps": "16",
         "stage": "S3", "solver": "adam", "iterations": "1000", "E_arclen": "0.12", "E_param": "0.14"},
    ]
    ref = {("A", 0, "E_arclen"): 0.10, ("A", 0, "E_param"): 0.10}
    th = arh._recompute_thresholds(curves, ref, factors=(2.0, 1.5, 1.1))
    by_mf = {(r["metric"], float(r["factor"])): (int(r["iterations"]), r["event"]) for r in th}
    assert by_mf[("E_arclen", 2.0)] == (25, "True")
    assert by_mf[("E_arclen", 1.5)] == (100, "True")
    assert by_mf[("E_arclen", 1.1)] == (1000, "False")
    assert by_mf[("E_param", 2.0)] == (100, "True")
    assert by_mf[("E_param", 1.5)] == (1000, "True")
    assert by_mf[("E_param", 1.1)] == (1000, "False")


def test_start_matching_excludes_mismatched_and_infeasible(tmp_path):
    ref_dir = tmp_path / "ref"
    _write(ref_dir / "best_known.csv", [
        {"shape": "A", "seed": "0", "start_x": "0.25", "start_y": "0.75", "layout": "none",
         "objective": "E_arclen", "R_frozen": "0.10", "E_arclen": "0.10", "E_param": "0.20",
         "init": "dit630", "restart": "0", "iterations": "3000", "pool": "16", "steps": "16", "feasible": "True"},
        {"shape": "A", "seed": "0", "start_x": "0.25", "start_y": "0.75", "layout": "none",
         "objective": "E_param", "R_frozen": "0.08", "E_arclen": "0.30", "E_param": "0.08",
         "init": "ray", "restart": "1", "iterations": "3000", "pool": "16", "steps": "16", "feasible": "True"},
    ])
    cur_dir = tmp_path / "cur"
    _write(cur_dir / "curves.csv", [
        # Exact start match, feasible, beats R_frozen
        {"shape": "A", "seed": "0", "start_x": "0.25", "start_y": "0.75", "layout": "none",
         "method": "dit630", "solver": "adam", "pool": "16", "steps": "16", "stage": "S3",
         "iterations": "1000", "E_arclen": "0.09", "E_param": "0.07", "feasible": "True"},
        # Wrong start: must be skipped
        {"shape": "A", "seed": "0", "start_x": "0.90", "start_y": "0.10", "layout": "none",
         "method": "dit630", "solver": "adam", "pool": "16", "steps": "16", "stage": "S3",
         "iterations": "1000", "E_arclen": "0.01", "E_param": "0.01", "feasible": "True"},
        # Wrong layout: must be skipped
        {"shape": "A", "seed": "0", "start_x": "0.25", "start_y": "0.75", "layout": "dice6",
         "method": "dit630", "solver": "adam", "pool": "16", "steps": "16", "stage": "S3",
         "iterations": "1000", "E_arclen": "0.01", "E_param": "0.01", "feasible": "True"},
    ])
    frozen, starts, _ = arh._load_frozen_reference(ref_dir)
    recs, st = arh._iter_run_candidates("cur", tmp_path, starts)
    assert st["matched_rows"] == 1
    assert st["skipped_start"] == 1
    assert st["skipped_layout"] == 1
    assert len(recs) == 2
    assert min(r["energy"] for r in recs if r["metric"] == "E_arclen") == pytest.approx(0.09)
    assert frozen[("A", 0, "E_arclen")] == pytest.approx(0.10)


def test_cross_method_log_ratio_strictly_invariant_to_reference():
    e_a, e_b = 0.23, 0.37
    r1, r2 = 0.10, 0.073
    d1 = math.log(e_a / r1) - math.log(e_b / r1)
    d2 = math.log(e_a / r2) - math.log(e_b / r2)
    assert abs(d1 - d2) < 1e-14


def test_real_runs_hull_reproduces_frozen_thresholds(tmp_path):
    """End-to-end check on real VAL and CONF25 runs into a fresh temp directory."""
    if not (arh.RUNS / "e2_1_curves_val/curves.csv").exists():
        pytest.skip("Real RQ2 runs not present")
    diag = arh.analyze_all(runs_root=arh.RUNS, out_dir=tmp_path)
    for panel in ("VAL", "CONF25"):
        pdiag = diag["panels"][panel]
        assert pdiag["n_cells"] == 75
        assert pdiag["threshold_recomp_mismatches"] == 0
        assert pdiag["max_cross_method_ratio_invariance_err"] < 1e-13
    for fname in (
        "hull_per_cell.csv",
        "hull_summary.csv",
        "ref_winner_composition.csv",
        "beating_by_arm.csv",
        "threshold_sensitivity.csv",
        "gap_sensitivity.csv",
        "diagnostics.json",
        "fig_reference_hull_sensitivity.png",
    ):
        assert (tmp_path / fname).exists() and (tmp_path / fname).stat().st_size > 0
