"""Unit tests for analyze_e14_e15_report.py (E1.4 factorial & E1.5 obstacle active sensing)."""
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

_TESTS = pathlib.Path(__file__).resolve().parent
_THESIS = _TESTS.parents[1]
if str(_THESIS) not in sys.path:
    sys.path.insert(0, str(_THESIS))

from research_2026_12 import analyze_e14_e15_report as rep  # noqa: E402
from research_2026_12 import analyze_e1_factorial as fac  # noqa: E402
from research_2026_12 import analyze_e1_stats as e1s  # noqa: E402


def _make_synthetic_panel(methods: tuple[str, ...], shapes: tuple[str, ...], h_fn, rmdt_fn):
    missions = []
    horizons = []
    rounds = []
    for k in e1s.KERNELS:
        for m in methods:
            for sh in shapes:
                for seed in range(3):
                    rmdt = float(rmdt_fn(k, m, sh, seed))
                    rec90 = rmdt < 60.0
                    missions.append({
                        "kernel": k,
                        "method": m,
                        "shape": sh,
                        "seed": seed,
                        "rec75": True,
                        "time75": max(1.0, rmdt * 0.6),
                        "rec90": rec90,
                        "time90": rmdt if rec90 else float("nan"),
                        "rec95": False,
                        "time95": float("nan"),
                        "last_observed": 60,
                        "admin_censored": False,
                        "n_rounds": 12,
                        "total_dist": 60.0,
                        "contended": (seed == 2 and sh == shapes[0]),
                    })
                    base_h = float(h_fn(k, m, sh, seed))
                    for d in range(61):
                        horizons.append({
                            "kernel": k,
                            "method": m,
                            "shape": sh,
                            "seed": seed,
                            "D": d,
                            "hellinger": max(0.01, base_h * (1.0 - 0.5 * d / 60.0)),
                        })
                    # Uncontended rounds get plan_seconds = 0.5; contended gets 99.0 (must be excluded!)
                    pt = 99.0 if (seed == 2 and sh == shapes[0]) else (0.4 if "@0" in m else 1.2)
                    rounds.append({
                        "kernel": k,
                        "method": m,
                        "shape": sh,
                        "seed": str(seed),
                        "realized_len": "5.0",
                        "t_plan": str(pt),
                        "info_gain_per_m": "6.5",
                        "contended": "True" if (seed == 2 and sh == shapes[0]) else "False",
                    })
    return missions, horizons, rounds


def test_e14_matrix_solver_and_figure(tmp_path: pathlib.Path):
    shapes = ("A", "greek_upper_0", "digit_5", "organic_0", "rand_gmm_10")
    methods = fac.CELLS + fac.SOLVER_CELLS + ("igreedy", "lawn")

    def h_fn(k, m, sh, seed):
        base = 0.25 if m.startswith("dit630") else 0.35 if m.startswith("lin") else 0.30
        if "+A100" in m:
            base += 0.04 if m.startswith("dit630") else -0.02
        return base + 0.01 * seed + (0.02 if sh == "organic_0" else 0.0)

    def rmdt_fn(k, m, sh, seed):
        base = 24.0 if m.startswith("dit630") else 38.0 if m.startswith("lin") else 30.0
        if "+A100" in m:
            base += 5.0 if m.startswith("dit630") else -3.0
        return base + seed

    ms, hz, rds = _make_synthetic_panel(methods, shapes, h_fn, rmdt_fn)
    pv = rep.verify_e14_primary(ms, hz, None, e1s.DEFAULT_DUPLICATES, n_boot=200)
    assert pv["n_tests"] == 12  # 2 endpoints x 2 kernels x 3 nets
    # For dit630: DiD = (dit+A100 - lin+A100) - (dit@0 - lin@0) = (+5 - (-3)) = +8.0 on RMDT90
    dit_ak = [r for r in pv["recomputed"] if r["kernel"] == "ak" and r["net"] == "dit630" and r["endpoint"] == "RMDT90"][0]
    assert math.isclose(dit_ak["median_diff"], 8.0, abs_tol=1e-9)

    mat, solv = rep.compute_e14_matrix(ms, hz, rds, e1s.DEFAULT_DUPLICATES, n_boot=200)
    assert len(mat) == 2 * len(fac.CELLS) * 6
    # Contended seed==2 on shape A had plan_seconds=99.0; excluding it keeps median at 0.4 for @0
    raw_row = [r for r in mat if r["kernel"] == "ak" and r["method"] == "dit630@0" and r["endpoint"] == "RMDT90"][0]
    assert raw_row["n_units"] == 4  # A + greek_upper_0 merged
    assert math.isclose(raw_row["plan_sec_med"], 0.4, abs_tol=1e-9)

    s_row = [r for r in solv if r["kernel"] == "ak" and r["solver_setting"] == "raw_0" and r["endpoint"] == "RMDT90"][0]
    assert math.isclose(s_row["prior_diff_median"], -14.0, abs_tol=1e-9)
    assert math.isclose(s_row["net_plan_sec_med"], 0.4, abs_tol=1e-9)

    vs_base, ref_med = rep.compute_e14_vs_baselines(ms, hz, e1s.DEFAULT_DUPLICATES, n_boot=200)
    assert len(vs_base) == 2 * 6 * 2 * 2  # 2 kernels x 6 arms x 2 baselines x 2 endpoints
    assert ("ak", "igreedy") in ref_med

    fig_path = tmp_path / "fig_e1_4_factorial.png"
    rep.plot_e14_factorial(mat, solv, pv["recomputed"], fig_path, ref_medians=ref_med)
    assert fig_path.stat().st_size > 15_000


def test_e15_penalty_mass_sensitivity_and_figure(tmp_path: pathlib.Path):
    shapes = ("A", "greek_upper_0", "digit_5", "organic_0", "rand_gmm_10")
    methods = ("dit630@0", "dit630+A25", "igreedy", "lawn")

    mass_map = {"A": 0.05, "greek_upper_0": 0.05, "digit_5": 0.15, "organic_0": 0.25, "rand_gmm_10": 0.35}

    free_ms, free_hz, _ = _make_synthetic_panel(
        methods, shapes,
        h_fn=lambda k, m, sh, s: 0.20 + 0.02 * (m == "lawn"),
        rmdt_fn=lambda k, m, sh, s: 25.0 + 3.0 * (m == "lawn"),
    )
    obs_ms, obs_hz, _ = _make_synthetic_panel(
        methods, shapes,
        h_fn=lambda k, m, sh, s: 0.20 + 0.50 * mass_map[sh] + 0.02 * (m == "lawn"),
        rmdt_fn=lambda k, m, sh, s: 25.0 + 40.0 * mass_map[sh] + 3.0 * (m == "lawn"),
    )
    # Mark shape 'rand_gmm_10' seed 0 as start_redrawn
    obs_feas_ms = [
        {
            "kernel": m["kernel"],
            "method": m["method"],
            "shape": m["shape"],
            "seed": str(m["seed"]),
            "start_redrawn": "True" if (m["shape"] == "rand_gmm_10" and m["seed"] == 0) else "False",
        }
        for m in obs_ms
    ]
    pen = rep.compute_e15_vs_free(free_ms, free_hz, obs_ms, obs_hz, obs_feas_ms, e1s.DEFAULT_DUPLICATES, n_boot=200)
    idx = {(r["kernel"], r["method"], r["endpoint"], r["subset"]): r for r in pen}
    assert idx[("ak", "dit630@0", "RMDT90", "all_missions")]["n_pairs"] == 15
    assert idx[("ak", "dit630@0", "RMDT90", "same_start_only")]["n_pairs"] == 14
    assert idx[("ak", "dit630@0", "RMDT90", "all_missions")]["delta_median"] > 0.0

    truth_mass = [{"shape": sh, "truth_mass_in_obstacles": str(v)} for sh, v in mass_map.items()]
    msens = rep.compute_e15_mass_sensitivity(obs_ms, obs_hz, truth_mass, e1s.DEFAULT_DUPLICATES)
    dit_m = [r for r in msens if r["kernel"] == "ak" and r["method"] == "dit630@0" and r["endpoint"] == "RMDT90"][0]
    assert dit_m["n_units"] == 4
    assert math.isclose(dit_m["spearman_rho"], 1.0, abs_tol=1e-9)

    by_method = [
        {"kernel": "ak", "method": m, "n_collision": "0", "fallback_frac": "0.10", "infeasible_winner_frac": "0.25"}
        for m in methods
    ]
    fig_path = tmp_path / "fig_e1_5_obstacles.png"
    rep.plot_e15_obstacles(obs_ms, by_method, pen, fig_path)
    assert fig_path.stat().st_size > 15_000
