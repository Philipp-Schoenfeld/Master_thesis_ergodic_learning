"""Unit tests for thesis_architecture/research_2026_12/run_particle_sensitivity.py."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest
import torch

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(_HERE.parents[1]))
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

import run_prior_quality as rq  # noqa: E402
from research_2026_12 import rng_streams  # noqa: E402
from research_2026_12 import run_particle_sensitivity as rps  # noqa: E402


class _FakePlanner:
    """Deterministic lightweight planner whose output depends on both particles and torch RNG."""

    def __init__(self, method: str, steps: int = 16, device: str = "cpu"):
        self.method = method
        self.steps = int(steps)
        self.device = device
        self.start_cond = True
        self.start_inpaint = True
        self.cfg_weight = 2.0

    def plan(self, parts: torch.Tensor, n_candidates: int = 1, start: torch.Tensor | None = None) -> torch.Tensor:
        # Mean particle centroid + torch noise => sensitive to BOTH particle draw and flow noise.
        mean_xy = parts[:, :2].mean(dim=0)
        noise = 0.04 * torch.randn((n_candidates, 25, 2))
        t = torch.linspace(0.0, 1.0, 25).view(1, 25, 1)
        st = start.view(1, 1, 2) if start is not None else torch.full((1, 1, 2), 0.5)
        cps = st + t * (mean_xy.view(1, 1, 2) - st) + noise
        cps[:, 0, :] = st[:, 0, :]
        return cps

    def render(self, cps: torch.Tensor) -> torch.Tensor:
        B = torch.tensor(rq.B, dtype=torch.float32)
        return torch.einsum("pi,kid->kpd", B, cps)


def test_variance_modes_separate_particle_and_noise_sources():
    phi = np.zeros((64, 64), dtype=np.float64)
    phi[16:48, 16:48] = 1.0
    phi /= phi.sum()
    start = np.array([0.2, 0.2], dtype=np.float32)
    m = _FakePlanner("dit630", steps=4)

    c_noise = rps.sample_with_mode(m, phi, 64, 4, 4, start, 7, "fixed_particles_var_noise", "cpu")
    c_parts = rps.sample_with_mode(m, phi, 64, 4, 4, start, 7, "var_particles_fixed_noise", "cpu")
    c_both = rps.sample_with_mode(m, phi, 64, 4, 4, start, 7, "var_both", "cpu")

    assert c_noise.shape == c_parts.shape == c_both.shape == (4, 128, 2)
    assert rps._pairwise_rms_diversity(c_noise) > 0.0
    assert rps._pairwise_rms_diversity(c_parts) > 0.0
    assert rps._pairwise_rms_diversity(c_both) > 0.0
    # Candidate 0 in var_particles_fixed_noise and var_both share the exact same seed & particles.
    np.testing.assert_allclose(c_parts[0], c_both[0], atol=0.0, rtol=0.0)


def test_real_dit630_matches_run_prior_quality_generate_at_m256():
    """Verify bit-identical equivalence to run_prior_quality.generate at M=256 on CPU."""
    phi = dict(rq.targets("VAL"))["A"]
    streams = rng_streams.RngStreams("RQ2", "A", 0)
    start = rq.blind.common_start(streams, None).astype(np.float32)
    p_seed = streams.seed_of("planner") % (2**31 - 1)

    ref_curves = rq.generate("dit630", 2, 2, phi, start, streams, "cpu")
    model = rq.planner("dit630", 2, "cpu")
    got_curves = rps.sample_with_mode(model, phi, 256, 2, 2, start, p_seed, "fixed_particles_var_noise", "cpu")
    np.testing.assert_allclose(got_curves, ref_curves, atol=0.0, rtol=0.0)


def test_sweep_variance_timing_and_analyze_end_to_end(tmp_path):
    loads = []

    def fake_loader(method, steps=16, device="cpu"):
        loads.append((method, steps, device))
        return _FakePlanner(method, steps=steps, device=device)

    sw_args = rps.parse_args([
        "sweep", "--exp_id", "sw", "--shapes", "A,greek_upper_0,digit_5",
        "--methods", "dit630,old500", "--particles", "64,256", "--seeds", "0",
        "--pool", "4", "--steps", "4", "--budgets", "0,5", "--reference_id", "",
        "--device", "cpu", "--out_root", str(tmp_path),
    ])
    sw_dir, sw_rows, rc = rps.run_sweep(sw_args, loader=fake_loader)
    assert rc == 0
    assert (sw_dir / "particle_sweep.csv").exists()
    # Single-resident discipline: 2 methods loaded exactly once each.
    assert len(loads) == 2
    assert len(sw_rows) == 2 * 3 * 2 * 5  # S0/S1 N=1, S0/S1 N=4, S3 K=5

    va_args = rps.parse_args([
        "variance", "--exp_id", "va", "--shapes", "A,greek_upper_0,digit_5",
        "--methods", "dit630", "--particles", "256", "--seeds", "0",
        "--pool", "4", "--steps", "4", "--reference_id", "",
        "--device", "cpu", "--out_root", str(tmp_path),
    ])
    va_dir, va_rows, rc = rps.run_variance(va_args, loader=fake_loader)
    assert rc == 0
    assert len(va_rows) == 3 * 3  # 3 shapes x 3 modes

    ti_args = rps.parse_args([
        "timing", "--exp_id", "ti", "--shapes", "A,digit_5",
        "--methods", "dit630", "--particles", "64,256", "--seeds", "0",
        "--pool", "4", "--steps", "4", "--repeats", "2", "--max_ratio", "100.0",
        "--reference_id", "", "--device", "cpu", "--out_root", str(tmp_path),
    ])
    ti_dir, ti_rows, rc = rps.run_timing(ti_args, loader=fake_loader)
    assert rc == 0
    assert len(ti_rows) == 2 * 2 * 2  # 2 shapes x 2 particle counts x 2 repeats
    assert json.loads((ti_dir / "vram_audit.json").read_text(encoding="utf-8"))["flagged_cells"] == []

    an_out = tmp_path / "analysis"
    an_args = rps.parse_args([
        "analyze", "--sweep_run", str(sw_dir), "--variance_run", str(va_dir),
        "--timing_run", str(ti_dir), "--out", str(an_out),
    ])
    assert rps.analyze_results(an_args) == 0
    for fn in (
        "particle_arm_medians.csv",
        "particle_contrasts_vs_256.csv",
        "particle_variance_summary.csv",
        "particle_timing_summary.csv",
        "fig_particle_sensitivity.png",
    ):
        assert (an_out / fn).exists() and (an_out / fn).stat().st_size > 0
    # Verify A + greek_upper_0 merged into 2 densities (not 3).
    rows = rps._read_csv(an_out / "particle_contrasts_vs_256.csv")
    assert all(int(r["n_units"]) == 2 for r in rows)


def test_single_pass_selfsup_cache():
    cache = rps.SingleResidentPlannerCache(loader=lambda *a, **kw: object())
    model = cache.get("selfsup", 16, "cpu")
    assert cache.get("selfsup", 16, "cpu") is model
    assert cache.load_count == 1


def test_registered_e22t_timing_shapes():
    panel = rps._select_timing_shapes(dict(rq.targets("VAL")))
    assert len(panel) == 10 and "korean_5" in panel and "digit_5" not in panel


def test_reference_uses_obstacle_free_starts(monkeypatch):
    args = rps.parse_args(["sweep", "--exp_id", "ref_check", "--device", "cpu"])

    def read_reference(params, config):
        assert params.obstacles == config["obstacles"] == "none"
        assert params.reference_id == args.reference_id
        assert params.seeds == [0]
        config["reference_csv"] = "checked"
        return {("A", 0): {}}

    monkeypatch.setattr(rps.rq, "read_reference", read_reference)
    config = {}
    assert rps._load_refs(args, config) == {("A", 0): {}}
    assert config["reference_csv"] == "checked"


def test_reject_duplicate_and_missing_particle_cells(tmp_path):
    cfg = dict(mode="particle_variance", methods=["selfsup"], targets={"A": "hash"},
               seeds=[0], particles=[256])
    (tmp_path / "manifest.json").write_text(json.dumps(dict(identity=dict(config=cfg))))
    (tmp_path / "status.json").write_text(json.dumps(dict(total_cells=3, complete_cells=3)))
    rows = [dict(method="selfsup", shape="A", seed=0, n_particles=256, variance_mode=mode)
            for mode in rps.VARIANCE_MODES]
    for bad in (rows[:-1], [rows[0], rows[0], rows[2]]):
        rps._write_csv(tmp_path / "particle_variance.csv", bad)
        with pytest.raises(ValueError):
            rps._load_panel(tmp_path, "variance")


def test_dry_runs_write_nothing(tmp_path):
    for subcmd in ("sweep", "variance", "timing"):
        args = rps.parse_args([subcmd, "--exp_id", f"dry_{subcmd}", "--dry_run",
                               "--device", "cpu", "--out_root", str(tmp_path)])
        fn = {"sweep": rps.run_sweep, "variance": rps.run_variance, "timing": rps.run_timing}[subcmd]
        out, rows, rc = fn(args)
        assert rc == 0 and rows == [] and not out.exists()
