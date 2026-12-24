"""Unit tests for thesis_architecture.research_2026_12.rq3.audit_c21_c27."""
from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from thesis_architecture.research_2026_12.rq3 import audit_c21_c27 as mod


def test_eta_squared_groups_exact():
    # Pure between-group separation -> eta^2 == 1.0
    vals = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 5.0])
    grps = ["a", "a", "a", "b", "b", "b"]
    assert mod.eta_squared_groups(vals, grps) == pytest.approx(1.0)

    # Identical group means -> eta^2 == 0.0
    vals2 = np.array([0.0, 2.0, 0.0, 2.0])
    grps2 = ["a", "a", "b", "b"]
    assert mod.eta_squared_groups(vals2, grps2) == pytest.approx(0.0)


def test_censoring_bias_detection(tmp_path: Path, monkeypatch):
    # Synthetic study_dir with 4 targets, 1 solver, 4 groups where extreme reaches only 25%
    study = tmp_path / "study"
    (study / "analysis" / "tables").mkdir(parents=True)
    targets = ["t0", "t1", "t2", "t3"]
    monkeypatch.setattr(mod, "_target_floors", lambda ts: {t: 0.1 for t in ts})

    rows_w1 = []
    w3_runs = []
    for ti, t in enumerate(targets):
        for grp in mod.GROUP_ORDER:
            for seed in range(4):
                # informed always succeeds at it=50; extreme succeeds only on seed 0 at it=200
                ok = True if grp != "extreme" else (seed == 0)
                hel = 0.15 if ok else 0.35
                it = 50.0 if grp == "informed" else (200.0 if ok else "")
                rows_w1.append({
                    "exp": "W1", "role": "single", "hp_tag": "",
                    "solver": "fourier_gd", "target": t, "init": f"{grp}_0",
                    "init_group": grp, "seed": str(seed), "hellinger": str(hel),
                    "erg_k10": "0.1", "init_hel": str(0.3 + 0.05 * seed), "path_len": "4.0", "jerk_rms": "100.0",
                })
                w3_runs.append({
                    "solver": "fourier_gd", "target": t, "init": f"{grp}_0",
                    "group": grp, "seed": str(seed), "reached": str(ok),
                    "it": str(it), "time": "0.5" if ok else "",
                })

    with open(study / "rows_all.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_w1[0].keys()))
        w.writeheader()
        w.writerows(rows_w1)
    with open(study / "analysis" / "tables" / "w3_time_to_epsilon_runs.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(w3_runs[0].keys()))
        w.writeheader()
        w.writerows(w3_runs)

    c21_sum, c21_grp, c22_sum, c22_con, diag = mod.audit_c21_c22(study, n_boot=200, verify_trace=False)
    assert len(c21_sum) == 1
    assert diag["n_w1_rows"] == 64
    ext = [r for r in c22_sum if r["init_group"] == "extreme"][0]
    assert ext["reached_rate"] == pytest.approx(0.25)
    assert ext["it_median_success_only"] == pytest.approx(200.0)
    assert ext["it_median_censored_1000"] == pytest.approx(1000.0)
    assert ext["median_censored_exceeds_1000"] is True
    assert ext["rmit1000"] == pytest.approx(0.25 * 200.0 + 0.75 * 1000.0)
    assert ext["success_only_bias_iters"] == pytest.approx(800.0)


def test_smoothness_length_normalisation_and_duplicate_merge(tmp_path: Path):
    # A and greek_upper_0 should merge into 1 unit; curv2_proxy scales out L^4
    def write_sm(p: Path, rows: list[dict]):
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "shape", "variant", "n_cand", "smooth_final_mean", "smooth_final_std",
                    "path_len_final_mean", "path_len_final_std", "ergodic_final_mean", "ergodic_final_std",
                ],
            )
            w.writeheader()
            w.writerows(rows)

    r1 = tmp_path / "r1.csv"
    v6 = tmp_path / "v6.csv"
    v6c = tmp_path / "v6c.csv"
    study = tmp_path / "study"
    (study / "analysis" / "tables").mkdir(parents=True)

    shapes = ["A", "greek_upper_0", "B", "C", "D"]
    r1_rows = []
    for shp in shapes:
        # cfm_only L=2, smooth=16 -> curv2=1.0; cfm_svgd L=4, smooth=256 -> curv2=1.0 (pure length scaling!)
        specs = [
            ("cfm_only", 16.0, 2.0, 3.0),
            ("cfm_svgd", 256.0, 4.0, 1.0),
            ("linear_svgd_bspline", 32.0, 2.0, 6.0),
            ("linear_svgd_raw", 40.0, 2.0, 6.5),
            ("linear_svgd_raw_smooth", 20.0, 2.0, 6.8),
        ]
        for v, sm, ln, erg in specs:
            r1_rows.append({
                "shape": shp, "variant": v, "n_cand": 30,
                "smooth_final_mean": sm, "smooth_final_std": 0.1,
                "path_len_final_mean": ln, "path_len_final_std": 0.1,
                "ergodic_final_mean": erg, "ergodic_final_std": 0.1,
            })
    write_sm(r1, r1_rows)

    v6_variants = [
        "cfm_only", "cfm_adam_bspline", "linear_adam_bspline", "cfm_bspline_svgd",
        "linear_bspline_svgd", "linear_adam_waypoint", "linear_waypoint_svgd",
        "linear_sun_jerk", "linear_sun_pointmass",
    ]
    v6_rows = [
        {
            "shape": shp, "variant": v, "n_cand": 30,
            "smooth_final_mean": 1.0 + i, "smooth_final_std": 0.1,
            "path_len_final_mean": 3.0, "path_len_final_std": 0.1,
            "ergodic_final_mean": 0.5 + 0.1 * i, "ergodic_final_std": 0.1,
        }
        for shp in shapes
        for i, v in enumerate(v6_variants)
    ]
    write_sm(v6, v6_rows)
    write_sm(v6c, v6_rows)

    with open(study / "rows_all.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["exp", "role", "hp_tag", "solver", "target", "init", "hellinger", "erg_k10", "path_len", "jerk_rms"],
        )
        w.writeheader()
        w.writerow({
            "exp": "W5", "role": "single", "hp_tag": "smooth_order=2;w_smooth=0",
            "solver": "fourier_gn", "target": "A", "init": "tsp",
            "hellinger": "0.2", "erg_k10": "0.05", "path_len": "4.0", "jerk_rms": "6400.0",
        })

    summ, cons, w5, _ = mod.audit_c23_c24(r1, v6, v6c, study, n_boot=200)
    r1_cfm = [r for r in summ if r["dataset"] == "r1_20261009_sun600" and r["variant"] == "cfm_svgd"][0]
    assert r1_cfm["n_shapes"] == 5
    assert r1_cfm["n_units"] == 4
    c_curv = [c for c in cons if c["contrast"] == "r1:curv2_proxy_L4:cfm_svgd_vs_cfm_only"][0]
    assert c_curv["n_units"] == 4
    assert c_curv["delta_median"] == pytest.approx(0.0)
    assert c_curv["ratio_median"] == pytest.approx(1.0)
    assert w5[0]["jerk_phys_median_all"] == pytest.approx(6400.0 / 64.0)


def test_dice6_db_ro_and_decoding(tmp_path: Path):
    db_path = tmp_path / "dice6_synth.db"
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE truths (shape TEXT, res INTEGER, truth BLOB)")
    con.execute(
        "CREATE TABLE runs (id INTEGER PRIMARY KEY, shape TEXT, kernel TEXT, method TEXT, "
        "variant INTEGER, seed INTEGER, n_rounds INTEGER)"
    )
    con.execute(
        "CREATE TABLE rounds (run_id INTEGER, round INTEGER, E_truth REAL, E_truth_free REAL, "
        "belief_rmse REAL, path_len REAL, swept06 REAL, swept06_free REAL, "
        "obs_pen_max REAL, obs_in_frac REAL, seg_obs_pen_max REAL, seg_obs_len_in_frac REAL, "
        "obs_fallback REAL, mu BLOB)"
    )
    rng = np.random.default_rng(0)
    shapes = ["A", "greek_upper_0", "B", "C"]
    truths = {}
    for shp in shapes:
        g = rng.uniform(0.1, 1.0, size=(64, 64)).astype(np.float32)
        if shp == "greek_upper_0":
            g = truths["A"].copy()
        truths[shp] = g
        con.execute("INSERT INTO truths VALUES (?, 64, ?)", (shp, g.tobytes()))

    rid = 1
    for shp in shapes:
        for meth, noise_scale in (("lm1300", 0.02), ("lintsvec", 0.08)):
            con.execute("INSERT INTO runs VALUES (?, ?, 'ak', ?, 0, 0, 2)", (rid, shp, meth))
            mu = np.clip(truths[shp] + noise_scale, 0.0, 2.0).astype(np.float16)
            rmse = float(np.sqrt(np.mean((mu.astype(np.float64) - truths[shp].astype(np.float64)) ** 2)))
            for rnd in (0, 1):
                con.execute(
                    "INSERT INTO rounds VALUES (?, ?, ?, ?, ?, ?, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, ?)",
                    (rid, rnd, 5.0 + noise_scale * 10, 4.5, rmse, 28.0 if meth == "lm1300" else 33.0, mu.tobytes()),
                )
            rid += 1
    con.commit()
    con.close()

    before = db_path.read_bytes()
    rank, cons, diag = mod.audit_c27_dice6_db(db_path, n_boot=200)
    after = db_path.read_bytes()
    assert before == after
    assert diag["n_decoded_final_rounds"] == 8
    assert diag["max_rmse_diff_vs_db"] < 1e-6
    assert rank[0]["method"] == "lm1300"
    assert rank[0]["n_units"] == 3  # A and greek_upper_0 merged
    c_hel = [c for c in cons if c["contrast"] == "dice6:ak:hellinger:lm1300_vs_lintsvec"][0]
    assert c_hel["n_units"] == 3
    assert c_hel["delta_median"] < 0.0
