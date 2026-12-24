"""Unit tests for E2.3 OOD synthesis, geometric mechanism metrics, and figure generation."""
from __future__ import annotations

import csv
import json
import math
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_THESIS = _HERE.parent.parent
if str(_THESIS) not in sys.path:
    sys.path.insert(0, str(_THESIS))

from research_2026_12 import analyze_e23_ood_report as mod  # noqa: E402


def test_resample_arclength_uniform_line():
    xy = np.array([[0.0, 0.0], [0.2, 0.0], [1.0, 0.0]])
    res = mod.resample_arclength(xy, m=11)
    assert res.shape == (11, 2)
    assert np.allclose(res[:, 0], np.linspace(0.0, 1.0, 11))
    assert np.allclose(res[:, 1], 0.0)


def test_trajectory_geometry_metrics_on_ring_vs_crossing():
    res = 64
    g = np.linspace(0.0, 1.0, res)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    r = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
    grid = np.exp(-0.5 * ((r - 0.35) / 0.025) ** 2)

    theta = np.linspace(0.0, 2.0 * math.pi, 100)
    ring_path = np.stack([0.5 + 0.35 * np.cos(theta), 0.5 + 0.35 * np.sin(theta)], axis=1)
    cross_path = np.stack([np.linspace(0.15, 0.85, 100), np.full(100, 0.5)], axis=1)

    m_ring = mod.trajectory_geometry_metrics(ring_path, grid)
    m_cross = mod.trajectory_geometry_metrics(cross_path, grid)

    assert m_ring["target_dwell_frac"] > 0.95
    assert m_ring["low_density_frac"] < 0.05
    assert m_ring["target_mass_cov_r05"] > 0.95
    assert m_cross["low_density_frac"] > 0.60
    assert m_cross["target_mass_cov_r05"] < 0.25


def test_compute_overall_arms_and_s1_over_s0():
    rows = []
    for i, shape in enumerate(("s0", "s1")):
        base_row = {
            "shape": shape, "seed": "0", "layout": "none", "method": "dit630", "pool": "1",
            "steps": "16", "solver": "none", "iterations": "0", "feasible": "True",
            "outside": "False", "length": "2.0", "jerk_constant": "8000.0", "jerk_param": "1000.0",
            "curvature_p95": "10.0", "raw_start_error": "0.0", "E_param": "1.0",
            "log_ratio_E_arclen": str(math.log(2.0 if i == 0 else 0.5)),
            "log_ratio_E_param": str(math.log(1.5)),
        }
        rows.append(dict(base_row, stage="S0", E_arclen="2.0"))
        rows.append(dict(base_row, stage="S1", E_arclen="2.5"))
    out = mod.compute_overall_arms(rows)
    s1_row = [r for r in out if r["method"] == "dit630" and r["pool"] == 1 and r["stage"] == "S1"][0]
    assert math.isclose(s1_row["median_s1_over_s0_E_arclen"], 1.25, rel_tol=1e-9)
    assert math.isclose(s1_row["undercut_R_arclen_rate"], 0.5, rel_tol=1e-9)
    assert math.isclose(s1_row["median_jerk_phys"], 8000.0 / 8.0, rel_tol=1e-9)


def test_verify_ood_primary_and_read_only_smoke(tmp_path: pathlib.Path):
    stress_run = mod.DEFAULT_RUNS / "e2_3_stress"
    primary_csv = mod.DEFAULT_E2_MAIN / "ood_stress/primary.csv"
    if not (stress_run / "curves.csv").exists() or not primary_csv.exists():
        return
    ver = mod.verify_ood_primary(stress_run, primary_csv)
    assert ver["complete_cells"] == 1512
    assert ver["total_cells"] == 1512
    assert ver["exact_match"] is True
    assert ver["max_abs_diff_factor"] <= 1e-12
    assert ver["max_abs_diff_p_holm"] <= 1e-12


def test_build_id_vs_ood_table_skips_empty_iterations(tmp_path: pathlib.Path):
    header = ["kind", "group", "a", "b", "pool", "solver", "iterations", "metric",
              "n_units", "n_lower", "n_higher", "factor", "factor_lo", "factor_hi", "p"]
    for sub in ("val", "conf", "ood_stress"):
        d = tmp_path / sub
        d.mkdir(parents=True)
        rows = [
            ["threshold", "all", "dit630", "tsp_fill", "16", "adam", "", "E_arclen", "24", "10", "14", "1.0", "0.9", "1.1", "0.5"],
            ["fixed_budget", "all", "dit630", "tsp_fill", "16", "adam", "100", "E_arclen", "24", "18", "6", "0.85", "0.75", "0.95", "0.01"],
        ]
        with (d / "exploratory.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
    out = mod.build_id_vs_ood_table(tmp_path)
    assert len(out) == 3
    assert {r["panel"] for r in out} == {"VAL", "CONF25", "Stress126_OOD"}
    assert all(r["iterations"] == 100 and math.isclose(r["factor"], 0.85) for r in out)

