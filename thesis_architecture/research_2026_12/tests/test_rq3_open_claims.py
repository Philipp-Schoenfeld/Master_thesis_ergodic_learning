"""Unit tests for rq3.audit_open_claims (C2, C11-C13, C29)."""
from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import torch

from thesis_architecture.research_2026_12.rq3 import audit_open_claims as aoc


def _make_synthetic_db(path: Path, *, with_mu: bool = False) -> None:
    """Create a tiny valid exploration_comparison SQLite DB for synthetic audit tests."""
    import sys
    sys.path.insert(0, str(Path("thesis_architecture").resolve()))
    from evaluation_full_matrix.metrics_explore_exploit import ExploreExploitErgodic
    from thesis_architecture.research_2026_12 import belief_metrics as bm
    from thesis_architecture.research_2026_12.replay_belief_metrics import resample_bilinear

    ee = ExploreExploitErgodic(device="cpu")
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE truths (shape TEXT PRIMARY KEY, res INT, truth BLOB)")
    con.execute(
        "CREATE TABLE runs (id INTEGER PRIMARY KEY AUTOINCREMENT, shape TEXT, kernel TEXT, "
        "method TEXT, variant INT, seed INT, n_rounds INT)"
    )
    con.execute(
        "CREATE TABLE rounds (run_id INT, round INT, E_truth REAL, path_len REAL, "
        "belief_rmse REAL, belief_tv REAL, swept06 REAL, segment BLOB, mu BLOB)"
    )

    xs = np.linspace(0, 1, 96, dtype=np.float32)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    fams = ["far", "rings", "thin"]
    shapes = []
    for fi, fam in enumerate(fams):
        for si in range(2):
            shp = f"stress_{fam}_d0.1_s{si}"
            shapes.append(shp)
            cx = 0.25 + 0.2 * fi + 0.05 * si
            cy = 0.5
            t = np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / 0.02).astype(np.float32)
            t = t / t.max()
            con.execute("INSERT INTO truths VALUES (?, ?, ?)", (shp, 96, t.tobytes()))

    methods = ("unet630", "smc", "gpgoal", "igreedy") if with_mu else ("unet630", "smc", "dit630")
    kernels = ("ak", "rbf") if with_mu else ("rbf",)
    for kern in kernels:
        for shp in shapes:
            t_arr = np.frombuffer(
                con.execute("SELECT truth FROM truths WHERE shape=?", (shp,)).fetchone()[0],
                dtype=np.float32,
            ).reshape(96, 96)
            t64 = resample_bilinear(t_arr.astype(np.float64), 64)
            target = ee.target_coeffs(torch.from_numpy(t_arr.copy()))
            for var in (0, 1):
                for meth in methods:
                    cur = con.execute(
                        "INSERT INTO runs(shape,kernel,method,variant,seed,n_rounds) VALUES (?,?,?,?,?,?)",
                        (shp, kern, meth, var, 100 + var, 2),
                    )
                    rid = cur.lastrowid
                    # Different path lengths to exercise equal-length prefix trimming
                    n_pts = 20 if meth == "unet630" else 35
                    t_param = np.linspace(0.1, 0.9, n_pts, dtype=np.float32)
                    y_off = {"unet630": 0.5, "smc": 0.2, "dit630": 0.45, "gpgoal": 0.5, "igreedy": 0.35}[meth]
                    pts = np.stack([t_param, np.full_like(t_param, y_off + 0.02 * var)], axis=1)
                    seg0 = pts[: n_pts // 2]
                    seg1 = pts[n_pts // 2 - 1 :]
                    full = np.concatenate([seg0, seg1], axis=0)
                    e_tot = float(ee.score(torch.from_numpy(full), target)["E_ergodic_total"])
                    plen = float(np.sum(np.linalg.norm(np.diff(full, axis=0), axis=1)))
                    if meth == "gpgoal":
                        mu_grid = np.zeros((64, 64), dtype=np.float16)
                    else:
                        mu_grid = (t64 * (0.9 if meth == "igreedy" else 0.7)).astype(np.float16)
                    st_rmse = bm.belief_rmse(mu_grid.astype(np.float64), t64)
                    con.execute(
                        "INSERT INTO rounds VALUES (?,?,?,?,?,?,?,?,?)",
                        (rid, 0, e_tot + 0.5, plen * 0.5, st_rmse + 0.05, 0.1, 0.5, seg0.tobytes(), mu_grid.tobytes()),
                    )
                    con.execute(
                        "INSERT INTO rounds VALUES (?,?,?,?,?,?,?,?,?)",
                        (rid, 1, e_tot, plen, st_rmse, 0.05, 0.9, seg1.tobytes(), mu_grid.tobytes()),
                    )
    con.commit()
    con.close()


def test_stress_family_parsing():
    assert aoc.stress_family("stress_far_d0.15_s0") == "far"
    assert aoc.stress_family("stress_multiscale_0") == "multiscale"
    assert aoc.stress_family("A") == "A"


def test_paired_contrast_merges_a_and_greek_upper_0():
    # A and greek_upper_0 have opposite effects that cancel when merged into one unit
    a = {("A", 0): 1.0, ("greek_upper_0", 0): 3.0, ("B", 0): 2.0, ("C", 0): 4.0}
    b = {("A", 0): 2.0, ("greek_upper_0", 0): 2.0, ("B", 0): 1.0, ("C", 0): 1.0}
    r = aoc.paired_contrast("test", a, b, merge_a_greek=True, n_boot=200, seed=0, better_lower=True)
    assert r["n_pairs"] == 4
    assert r["n_units"] == 3  # A+greek merged -> 0.0, B -> +1.0, C -> +3.0
    assert pytest.approx(r["delta_median"]) == 1.0
    assert r["units_a_better"] == 0


def test_paired_contrast_rejects_unpaired_keys():
    with pytest.raises(ValueError, match="unpaired"):
        aoc.paired_contrast("bad", {("A", 0): 1.0}, {("B", 0): 1.0}, n_boot=100)


def test_audit_c2_synthetic_and_prefix_trimming(tmp_path: Path):
    db = tmp_path / "l40.db"
    _make_synthetic_db(db, with_mu=False)
    rank, con, fam, diag = aoc.audit_c2(db, n_boot=200, check_prefix=True)
    assert len(rank) == 3
    assert diag["c2_max_recomputed_E_truth_diff"] < 1e-4
    assert diag["c2_prefix_pairs_checked"] == 24  # 6 shapes x 2 vars x 2 rivals (smc, dit630)
    prefix_rows = [r for r in con if r["family"] == "C2_prefix"]
    assert len(prefix_rows) == 2
    assert all(r["p_holm_wilcoxon"] != "" for r in prefix_rows)
    assert len(fam) == 3


def test_audit_c29_synthetic_decodes_mu_and_hellinger(tmp_path: Path):
    db = tmp_path / "active.db"
    _make_synthetic_db(db, with_mu=True)
    rank, corr, con, diag = aoc.audit_c29(db, n_boot=200)
    assert diag["c29_max_recomputed_rmse_diff"] < 1e-4
    assert diag["c29_final_rounds_decoded"] == 96  # 2 kernels x 6 shapes x 2 vars x 4 methods
    assert len(rank) == 8
    # gpgoal has zero mu -> worst belief_rmse and Hellinger
    ak_gp = [r for r in rank if r["kernel"] == "ak" and r["method"] == "gpgoal"][0]
    assert ak_gp["rank_median_belief_rmse"] == 4
    assert ak_gp["rank_median_hellinger"] == 4
    assert len(corr) == 16  # 2 kernels x 2 subsets x 2 aggs x 2 y-metrics
    assert any(r["contrast"] == "c29:ak:hellinger:gpgoal_vs_igreedy" for r in con)


def test_audit_c11_13_merges_duplicate_and_applies_holm(tmp_path: Path):
    csv_path = tmp_path / "phase2.csv"
    fieldnames = [
        "kernel", "shape", "variant", "solver", "method",
        "E_truth", "belief_rmse", "swept06", "path_len",
    ]
    rows = []
    shapes = ["A", "greek_upper_0", "B", "C", "D"]
    for kern in ("ak", "rbf"):
        for solv in ("adam", "sun", "tsvec"):
            for shp in shapes:
                for meth, swe, et, rmse in (
                    ("linear", 0.90, 5.0, 0.10),
                    ("dit630", 0.95, 4.0, 0.09),
                    ("old500", 0.91, 6.0, 0.10),
                    ("selfsup", 0.92, 3.5, 0.12),
                ):
                    rows.append({
                        "kernel": kern, "shape": shp, "variant": 0, "solver": solv,
                        "method": meth, "E_truth": et, "belief_rmse": rmse,
                        "swept06": swe, "path_len": 19.9,
                    })
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    con, diag = aoc.audit_c11_13(csv_path, n_boot=200)
    assert diag["phase2_shapes"] == 5
    assert diag["phase2_merged_a_greek"] is True
    dit_swept = [r for r in con if r["family"] == "P2_dit630_swept06"]
    assert len(dit_swept) == 6
    assert all(r["n_units"] == 4 for r in dit_swept)  # 5 shapes -> 4 merged base units
    assert all(r["delta_median"] > 0 for r in dit_swept)
    assert all(r["p_holm_wilcoxon"] != "" for r in dit_swept)
