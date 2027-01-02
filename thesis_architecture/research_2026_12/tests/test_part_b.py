"""CPU unit tests and end-to-end smoke checks for Part B (#175): HOLD60, run_part_b, analyze_part_b."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_ARCH = Path(__file__).resolve().parents[2]
if str(_ARCH) not in sys.path:
    sys.path.insert(0, str(_ARCH))

from research_2026_12 import analyze_part_b as an  # noqa: E402
from research_2026_12 import hold60_shapes as h60  # noqa: E402
from research_2026_12 import rng_streams, run_part_b as rpb  # noqa: E402
from research_2026_12 import run_w6  # noqa: E402


def test_hold60_structure_and_frozen_audit_csv():
    defs = list(h60.definitions())
    assert len(defs) == 60
    strata = [d[1] for d in defs]
    assert strata.count("standard") == 20
    assert strata.count("tour_weak") == 20
    assert strata.count("rings") == 20
    tw_subtypes = [d[2] for d in defs if d[1] == "tour_weak"]
    for sub in ("far", "imbalance", "thin", "plateau"):
        assert tw_subtypes.count(sub) == 5
    clock_names = h60.clock_subset_names()
    assert len(clock_names) == 12
    meta = h60.metadata()
    assert sum(meta[n]["stratum"] == "standard" for n in clock_names) == 4
    assert sum(meta[n]["stratum"] == "tour_weak" for n in clock_names) == 4
    assert sum(meta[n]["stratum"] == "rings" for n in clock_names) == 4

    nearest_csv = h60.OUT / "nearest.csv"
    assert nearest_csv.is_file()
    rows = list(csv.DictReader(nearest_csv.open(encoding="utf-8")))
    assert len(rows) == 60
    assert len({r["sha256_grid64"] for r in rows}) == 60
    for col in ("H_train", "H_train_alpha001", "H_val", "H_conf25", "H_stress", "H_self"):
        assert min(float(r[col]) for r in rows) > 0.10


def test_pool_diversity_identifies_distinct_modes():
    # Build two distinct constant-speed curves plus one duplicate of curve 0.
    t = np.linspace(0, 1, 64)
    c0 = np.stack([0.2 + 0.6 * t, 0.2 + 0.0 * t], axis=-1)
    c1 = np.stack([0.2 + 0.6 * t, 0.8 + 0.0 * t], axis=-1)
    c0_dup = c0 + 1e-4
    x = np.stack([c0, c0_dup, c1], axis=0).astype(np.float32)
    phi = np.ones((64, 64), dtype=np.float32)
    coeffs = rpb.rq.sa.compute_phi_k(phi)
    div = rpb.pool_diversity(x, coeffs, good_ratio=10.0, dist_thresh=0.15)
    assert div["distinct_good_count"] == 2
    assert div["good_count"] == 3
    assert div["pool_spread_rms"] > 0.15


def test_compute_equal_time_budgets_deterministic_and_monotonic():
    rows = []
    startups = {"dit630_c1": 0.19, "tours16": 0.18, "tsp_2opt": 0.04, "ray": 0.01, "mix1": 0.20}
    for rep in (0, 1, 2):
        # Deliberately slow warmup on rep=0 must be ignored.
        mult = 5.0 if rep == 0 else 1.0
        for arm, s in startups.items():
            rows.append(dict(shape="s0", stage="startup", arm=arm, budget=0, repeat=rep, seconds=s * mult))
        for k in (25, 100, 200):
            rows.append(dict(shape="s0", stage="adam_solver", arm="dit630_c1", budget=k, repeat=rep, seconds=(0.0027 * k) * mult))
        for k in (25, 100):
            rows.append(dict(shape="s0", stage="sun_solver", arm="dit630_c1", budget=k, repeat=rep, seconds=(0.036 * k) * mult))
    summary = rpb.compute_equal_time_budgets(rows, max_adam=220)
    assert summary["K_eq_adam"]["dit630_c1"] == 100
    assert summary["K_eq_adam"]["tsp_2opt"] == 155  # (0.46 - 0.04) / 0.0027 = 155.55 -> 155
    assert summary["K_eq_adam"]["tours16"] == 100
    assert summary["K_eq_adam"]["mix1"] == 95
    assert summary["K_eq_sun"]["25"]["dit630_c1"] == 25
    assert summary["K_eq_sun"]["25"]["tsp_2opt"] == 29  # +0.15 / 0.036 = +4.17 -> 29
    assert summary["K_eq_sun"]["100"]["tsp_2opt"] == 104


def test_dit630_c1_batched_matches_unbatched_euler_cached():
    torch.set_num_threads(1)
    planner = rpb.rq.planner("dit630", rpb.ODE_STEPS, "cpu")
    planner.model.eval()
    shapes = h60.load_hold60(64)[:2]
    parts_list, starts_list, x0_list, ref_list = [], [], [], []
    for idx, (name, phi) in enumerate(shapes):
        streams = rng_streams.RngStreams("PARTB", name, 0)
        start = rpb.rq.blind.common_start(streams, None).astype(np.float32)
        pseed = streams.seed_of("planner") % (2**31 - 1)
        parts = rpb.rq.registry.sample_particles_from_grid(phi, 256, seed=pseed, device="cpu")
        torch.manual_seed(100 + idx)
        x0 = torch.randn(2, planner.nxi, 2, device="cpu")
        ref = run_w6.euler_cached(planner.model, parts, torch.tensor(start, dtype=torch.float32), x0, 4, 1.0)
        parts_list.append(parts)
        starts_list.append(torch.tensor(start, dtype=torch.float32))
        x0_list.append(x0)
        ref_list.append(ref)
    batched = rpb.dit630_c1_batched(
        planner.model,
        torch.stack(parts_list, dim=0),
        torch.stack(starts_list, dim=0),
        torch.stack(x0_list, dim=0),
        steps=4,
    )
    expected = torch.stack(ref_list, dim=0)
    assert torch.allclose(batched, expected, atol=1e-5, rtol=0.0)
    items = [(name, phi, st.numpy(), 0) for (name, phi), st in zip(shapes, starts_list)]
    projected = rpb._project_batch(planner, batched, items)
    for i, item in enumerate(items):
        individual = rpb.rq.project(planner.render(batched[i]).cpu().numpy(), item[2])
        np.testing.assert_allclose(projected[i], individual, atol=1e-5)


def test_paired_arms_share_mix1_and_jitter_tsp2opt():
    torch.set_num_threads(1)
    name, phi = h60.load_hold60(64)[0]
    streams = rng_streams.RngStreams("PARTB", name, 0)
    start = rpb.rq.blind.common_start(streams, None).astype(np.float32)
    arms = rpb.build_paired_arms(rpb.ARMS, phi, start, streams, "cpu", n=4)
    assert set(arms) == set(rpb.ARMS)
    for cp in arms.values():
        assert cp.shape == (4, 25, 2)
        assert np.allclose(cp[:, 0], start, atol=1e-6)
    # mix1 reuses tours16[0] and dit630_c1[:3] bit-identically.
    assert np.array_equal(arms["mix1"][0], arms["tours16"][0])
    assert np.array_equal(arms["mix1"][1:], arms["dit630_c1"][:3])
    # tsp_2opt has 0.01 control-point jitter so candidates 0 and 1 are not identical copies.
    assert np.abs(arms["tsp_2opt"][0, 1:] - arms["tsp_2opt"][1, 1:]).max() > 1e-4
    import tsp_tour
    from functools import partial
    from unittest.mock import patch
    with patch.object(tsp_tour, "tsp_open_path", partial(tsp_tour.tsp_open_path, exact_max=0)):
        raw = rpb.rq.generate("tsp_fill", 4, 16, phi, start, streams, "cpu")
    expected = rpb.rq.project(raw, start, np.random.default_rng(streams.seed_of("solver")))
    np.testing.assert_array_equal(arms["tsp_2opt"], expected)
    timed_mix = rpb._build_arm_cp("mix1", phi, start, streams, "cpu", n=4)
    np.testing.assert_allclose(timed_mix, arms["mix1"], atol=1e-6)


def test_wall_validation_measures_frozen_steps(monkeypatch):
    shapes = h60.load_hold60(64)[:1]
    steps = dict.fromkeys(rpb.ARMS, 1)
    steps["ray"] = 0
    plan = {"K_eq_adam": steps, "K_eq_sun": {"25": steps, "100": steps}}
    monkeypatch.setattr(rpb, "_build_arm_cp", lambda *args: np.zeros((16, 25, 2)))
    calls = []

    def fake_solve(solver, cp, phi, fk, start, budgets, device, record):
        assert not record and budgets == [1]
        calls.append(solver)
        yield 1, rpb.rq.sa.render_control_points(cp, rpb.rq.B)

    monkeypatch.setattr(rpb.rq, "solve", fake_solve)
    times, ratios = rpb.validate_wall_times(shapes, plan, "cpu", 3, float("inf"))
    assert len(times) == 45 and len(ratios) == 15
    assert calls.count("adam") == 12 and calls.count("sun") == 24
    assert all(r["time_ratio"] == 1 for r in ratios if r["arm"] == "dit630_c1")
    with pytest.raises(TimeoutError):
        rpb.validate_wall_times(shapes, plan, "cpu", 3, 0)


def test_analyze_part_b_holm_verdict_and_synthetic_pipeline(tmp_path):
    # Build synthetic T1, T2, T3 outputs over 60 shapes (20 per stratum) and verify Holm + verdict rules.
    clock_summary = {
        "T_eq_adam_s": 0.46,
        "K_eq_adam": {"dit630_c1": 100, "tours16": 100, "tsp_2opt": 150, "ray": 160, "mix1": 95},
        "K_eq_sun": {
            "25": {"dit630_c1": 25, "tours16": 25, "tsp_2opt": 29, "ray": 30, "mix1": 25},
            "100": {"dit630_c1": 100, "tours16": 100, "tsp_2opt": 104, "ray": 105, "mix1": 100},
        },
    }
    clock_path = tmp_path / "clock_summary.json"
    clock_path.write_text(json.dumps(clock_summary), encoding="utf-8")

    meta = h60.metadata()
    t1_dir = tmp_path / "t1"
    t2_dir = tmp_path / "t2"
    t3_dir = tmp_path / "t3"
    for d in (t1_dir, t2_dir, t3_dir):
        d.mkdir()

    def make_row(shape, seed, arm, it, e_arc, solver="adam"):
        m = meta[shape]
        return dict(
            shape=shape, stratum=m["stratum"], subtype=m["subtype"], seed=seed, arm=arm, solver=solver,
            iterations=it, start_x=0.5, start_y=0.5, E_arclen=e_arc, E_param=e_arc * 0.9,
            length=6.1, jerk_constant=10.0, distinct_good_count=3, pool_spread_rms=0.25,
        )

    t1_rows = []
    for i, (shape, m) in enumerate(meta.items()):
        for seed in (0, 1):
            base = 0.20 + 0.002 * i + 0.01 * seed
            for arm, k in clock_summary["K_eq_adam"].items():
                if m["stratum"] == "tour_weak" and arm in ("dit630_c1", "mix1"):
                    val = base * 0.50
                elif m["stratum"] == "rings" and arm == "dit630_c1":
                    val = base * 2.00
                elif m["stratum"] == "rings" and arm == "mix1":
                    val = base * 0.95
                else:
                    val = base
                t1_rows.append(make_row(shape, seed, arm, k, val))
                t1_rows.append(make_row(shape, seed, arm, 0, val * 2.0, solver="none"))
    an.write_csv(t1_dir / "curves.csv", t1_rows)
    missing = [row for row in t1_rows if not (row["shape"] == next(iter(meta)) and row["seed"] == 1)]
    with pytest.raises(ValueError, match="Incomplete HOLD60"):
        an.analyze_t1(missing, clock_summary, tmp_path)

    t2_rows = []
    for i, shape in enumerate(meta):
        base = 0.30 + 0.001 * i
        for k_ref in ("25", "100"):
            for arm, k in clock_summary["K_eq_sun"][k_ref].items():
                val = base * (0.60 if arm in ("dit630_c1", "mix1") else 1.0)
                t2_rows.append(make_row(shape, 0, arm, k, val, solver="sun"))
    an.write_csv(t2_dir / "curves.csv", t2_rows)

    t3_rows = [
        dict(method="dit630_c1_cuda_n16", batch_size=b, pool=16, workers=1, repeat=rep,
             seconds=0.1 * b, densities_per_s=10.0, ms_per_density=100.0, oom_chunked=0, chunk_size=b)
        for b in (1, 4, 16, 64) for rep in (0, 1, 2)
    ]
    an.write_csv(t3_dir / "throughput.csv", t3_rows)

    out_dir = tmp_path / "analysis"
    res = subprocess.run(
        [
            sys.executable,
            str(_ARCH / "research_2026_12/analyze_part_b.py"),
            "--clock_summary", str(clock_path),
            "--t1_run", str(t1_dir),
            "--t2_run", str(t2_dir),
            "--t3_run", str(t3_dir),
            "--out", str(out_dir),
            "--expect_shapes", "60",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Analysis written" in res.stdout
    summary = json.loads((out_dir / "part_b_summary.json").read_text(encoding="utf-8"))
    f_b1 = {(r["stratum"], r["b"]): r for r in summary["f_b1"]}
    assert f_b1[("tour_weak", "tours16")]["verdict"] == "prior_helps"
    assert f_b1[("rings", "tours16")]["verdict"] == "prior_loses"
    assert f_b1[("standard", "tours16")]["verdict"] == "inconclusive"
    assert all(r["holm_m"] == 6 for r in summary["f_b1"])
    assert all(r["verdict"] == "prior_helps" and r["holm_m"] == 2 for r in summary["f_b2"])
    for fig in ("fig_part_b_t1.png", "fig_part_b_t2.png", "fig_part_b_t3.png"):
        assert (out_dir / fig).is_file()


def test_fingerprint_refuses_incompatible_resume(tmp_path):
    run_dir = tmp_path / "t1_fp"
    rpb._init_manifest(run_dir, {"command": "t1", "seeds": [0]}, resume=False)
    # Matching resume succeeds
    rpb._init_manifest(run_dir, {"command": "t1", "seeds": [0]}, resume=True)
    # Changed seeds must refuse
    with pytest.raises(rpb.fingerprint.IncompatibleResumeError):
        rpb._init_manifest(run_dir, {"command": "t1", "seeds": [0, 1]}, resume=True)


def test_fast_bootstrap_matches_cluster_bootstrap_ci_exactly():
    from research_2026_12 import stats as st
    vals = np.linspace(-0.4, 0.7, 20)
    clusters = [f"s{i}" for i in range(20)]
    ref = st.cluster_bootstrap_ci(vals, clusters, n_boot=500, seed=7)
    got = an._fast_unit_bootstrap_ci(vals, n_boot=500, seed=7)
    assert got["estimate"] == ref["estimate"]
    assert got["lo"] == ref["lo"] and got["hi"] == ref["hi"]


def test_cli_help_and_chain_dry_run():
    for script, args in (
        ("hold60_shapes.py", ["--help"]),
        ("run_part_b.py", ["--help"]),
        ("run_part_b.py", ["clock", "--help"]),
        ("run_part_b.py", ["t1", "--help"]),
        ("run_part_b.py", ["t2", "--help"]),
        ("run_part_b.py", ["t3", "--help"]),
        ("analyze_part_b.py", ["--help"]),
    ):
        r = subprocess.run([sys.executable, str(_ARCH / "research_2026_12" / script), *args],
                           capture_output=True, text=True, check=True)
        assert "usage:" in r.stdout.lower()

    chain = _ARCH.parent / "Kontext/2026-12-19_autonome_forschung/runs/logs/part_b_chain.ps1"
    r = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(chain), "-DryRun"],
        capture_output=True,
        text=True,
        check=True,
    )
    for sub, name in (("clock", "clock"), ("t3", "t3_batch"), ("t1", "t1_adam"), ("t2", "t2_sun")):
        assert f"run_part_b.py {sub} --exp_id partb_{name} " in r.stdout
    assert "analyze_part_b.py --clock_summary" in r.stdout
