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


def test_e15_href_sensitivity_exact_recompute_and_shift():
    """Verify exact frozen H_ref check and RMDT90/F1 shift when tightening H_ref on one target."""
    from research_2026_12 import recovery

    shapes = ("A", "greek_upper_0", "rand_gmm_complex_0", "digit_5", "organic_0")
    methods = ("dit630+A25", "old500+A25", "lin+A100", "lawn", "igreedy")
    h0 = 0.2729
    href_froz = 0.1049
    href_alt = 0.0999
    # Frozen 90% threshold: H <= h0 - 0.90*(h0 - href_froz) = 0.12170
    # Alt    90% threshold: H <= h0 - 0.90*(h0 - href_alt)  = 0.11720
    missions = []
    horizons = []
    grid = np.arange(0, 61, dtype=np.float64)
    for k in e1s.KERNELS:
        for m in methods:
            for sh in shapes:
                for seed in range(3):
                    # Construct linear decay from h0 to a method-dependent final H
                    if k == "rbf" and sh == "rand_gmm_complex_0" and m == "dit630+A25":
                        # Crosses frozen threshold at D=30 (H=0.121) and alt threshold at D=45 (H=0.116)
                        h_curve = np.where(grid < 30, 0.20, np.where(grid < 45, 0.120, 0.115))
                    else:
                        d_hit = 20.0 if m in ("dit630+A25", "igreedy") else 35.0
                        h_curve = np.where(grid < d_hit, 0.22, 0.110)
                    r_froz = recovery.recovery_ratio(h_curve, h0, href_froz)
                    res = recovery.sustained_recovery(grid, r_froz, 0.90, 60.0, require_full_followup=True)
                    missions.append({
                        "kernel": k,
                        "method": m,
                        "shape": sh,
                        "seed": seed,
                        "H0": h0,
                        "H_ref": href_froz,
                        "rec90": res.recovered,
                        "time90": res.time,
                        "first90": res.first_hit,
                    })
                    for d, hv in zip(grid, h_curve):
                        horizons.append({
                            "kernel": k,
                            "method": m,
                            "shape": sh,
                            "seed": seed,
                            "D": float(d),
                            "hellinger": float(hv),
                        })

    m_rows, f1_rows, summary = rep.compute_e15_href_sensitivity(
        missions,
        horizons,
        target_kernel="rbf",
        target_shape="rand_gmm_complex_0",
        alt_href_value=href_alt,
        href_json={"rbf": {"rand_gmm_complex_0": {"H0": h0, "H_ref": href_froz}}},
        d_max=60.0,
        duplicates=e1s.DEFAULT_DUPLICATES,
        n_boot=100,
    )
    assert summary["frozen_exact_match"] is True
    assert summary["max_frozen_err"] == 0.0
    assert summary["n_target_missions"] == len(methods) * 3
    assert summary["n_missions_changed"] == 3  # 3 seeds of dit630+A25 moved from D=30 to D=45
    assert summary["n_f1_contrasts"] == 10
    dit_row = [r for r in m_rows if r["method"] == "dit630+A25"][0]
    assert math.isclose(dit_row["rmdt90_frozen"], 30.0, abs_tol=1e-9)
    assert math.isclose(dit_row["rmdt90_alt"], 45.0, abs_tol=1e-9)
    assert math.isclose(dit_row["delta_rmdt90"], 15.0, abs_tol=1e-9)
    assert dit_row["n_changed_missions"] == 3
    # Non-dit methods stayed at D=20 or D=35 under both H_ref values
    lawn_row = [r for r in m_rows if r["method"] == "lawn"][0]
    assert lawn_row["n_changed_missions"] == 0
    assert math.isclose(lawn_row["delta_rmdt90"], 0.0, abs_tol=1e-9)
    # F1 rows must capture both kernels and finite p_holm values
    assert len(f1_rows) == 10
    assert all(0.0 <= r["p_holm_alt"] <= 1.0 for r in f1_rows)
