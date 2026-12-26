"""Unit tests for E2.6 WDDM VRAM-paging audit, plotter, and clean single-resident step timer."""
from __future__ import annotations

import csv
import json
import pathlib
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

_HERE = pathlib.Path(__file__).resolve().parent
_RES = _HERE.parent
if str(_RES.parent) not in sys.path:
    sys.path.insert(0, str(_RES.parent))
if str(_RES) not in sys.path:
    sys.path.insert(0, str(_RES))

from research_2026_12 import analyze_e26_audit_and_plot as audit_mod
from research_2026_12 import run_prior_quality as rq
from research_2026_12 import time_e26_steps_clean as clean_mod


class _DummyPlanner:
    """Lightweight deterministic planner mimicking CfmPlanner's mutable `.steps` contract."""

    def __init__(self, method: str, steps: int, device: str):
        self.method = method
        self.steps = int(steps)
        self.device = device
        self.start_cond = False
        self.start_inpaint = True
        self.cfg_weight = 2.0

    def plan(self, parts, n_candidates=1, start=None):
        g = torch.Generator().manual_seed(self.steps + int(n_candidates) * 1000)
        cps = torch.linspace(0.1, 0.9, 25).view(1, 25, 1).repeat(n_candidates, 1, 2)
        cps = cps + 0.01 * torch.randn(cps.shape, generator=g)
        if start is not None:
            cps[:, 0] = start.to(cps.device)
        return cps

    def render(self, cps):
        B = torch.tensor(rq.B, dtype=cps.dtype, device=cps.device)
        return torch.einsum("pi,kid->kpd", B, cps)


def test_single_resident_cache_loads_once_per_method_and_mutates_steps():
    calls = []

    def fake_loader(method, *, steps=16, device="cpu"):
        calls.append((method, steps, device))
        return _DummyPlanner(method, steps, device)

    cache = clean_mod.SingleResidentPlannerCache(loader=fake_loader)
    for st in (4, 8, 16, 32, 100):
        m = cache.get("dit630", st, "cpu")
        assert m.steps == st
    assert cache.load_count == 1
    assert len(calls) == 1

    # Switching method triggers eviction and a single load for the new method.
    m2 = cache.get("old500", 4, "cpu")
    assert m2.method == "old500" and m2.steps == 4
    m2b = cache.get("old500", 100, "cpu")
    assert m2b is m2 and m2b.steps == 100
    assert cache.load_count == 2
    assert len(calls) == 2


def test_clean_timer_end_to_end_cpu_smoke_and_paging_guard(tmp_path):
    calls = []

    def fake_loader(method, *, steps=16, device="cpu"):
        calls.append((method, steps, device))
        return _DummyPlanner(method, steps, device)

    out, rows, code = clean_mod.run_clean_timing(
        [
            "--exp_id", "clean_smoke",
            "--shapes", "A,cjk_0",
            "--methods", "dit630,old500",
            "--pools", "1,16",
            "--steps", "4,16",
            "--budgets", "5",
            "--seeds", "0",
            "--repeats", "2",
            "--reference_id", "",
            "--device", "cpu",
            "--max_ratio", "100.0",  # CPU dummy jitter is tiny (~ms), keep guard loose in unit test
            "--out_root", str(tmp_path),
        ],
        loader=fake_loader,
    )
    assert code == 0
    # 2 methods x 2 shapes x 2 pools x 2 steps = 16 cells, but ONLY 2 model loads total!
    assert len(calls) == 2
    assert [c[0] for c in calls] == ["dit630", "old500"]
    # 16 cells x 2 budgets (0, 5) x 2 repeats = 64 timing rows.
    assert len(rows) == 64
    assert (out / "timing.csv").is_file()
    assert (out / "status.json").is_file()
    assert (out / "manifest.json").is_file()
    assert (out / "vram_audit.json").is_file()
    st = json.loads((out / "status.json").read_text(encoding="utf-8"))
    assert st == {"total_cells": 16, "complete_cells": 16}
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert man["identity"]["config"]["mode"] == "timing"
    assert man["extra"]["single_model_resident"] is True
    assert man["extra"]["job_order"] == "method_outer"
    assert man["identity"]["config"]["timing_wrapper_sha256"] == man["extra"]["wrapper_sha256"]
    assert man["identity"]["config"]["max_ratio"] == 100.0
    va = json.loads((out / "vram_audit.json").read_text(encoding="utf-8"))
    assert va["model_loads"] == 2
    assert va["flagged_cells"] == []


@pytest.mark.parametrize("flag,value", [
    ("--exp_id", "../other"), ("--max_ratio", "nan"), ("--steps", "4,4"),
    ("--methods", "selfsup"), ("--repeats", "0"), ("--max_minutes", "inf"),
])
def test_invalid_clean_protocol(flag, value):
    with pytest.raises(SystemExit):
        clean_mod.parse_args(["--exp_id", "test", flag, value])


def test_corrupt_resume_and_changed_wrapper_are_refused(tmp_path, monkeypatch):
    args = ["--exp_id", "tiny", "--methods", "dit630", "--steps", "4", "--pools", "1",
            "--shapes", "A", "--device", "cpu", "--reference_id", "", "--out_root", str(tmp_path)]
    monkeypatch.setattr(clean_mod, "_code_files_like_rq", lambda methods: ({}, {}))
    out, _, _ = clean_mod.run_clean_timing(args, loader=_DummyPlanner)
    original = (out / "manifest.json").read_bytes()
    with monkeypatch.context() as m:
        m.setattr(clean_mod.fingerprint, "file_sha256", lambda path: "changed")
        with pytest.raises(clean_mod.fingerprint.IncompatibleResumeError):
            clean_mod.run_clean_timing(args + ["--resume"], loader=_DummyPlanner)
    assert (out / "manifest.json").read_bytes() == original
    cell = next((out / "cells").glob("*.json"))
    cell.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="timing cell"):
        clean_mod.run_clean_timing(args + ["--resume"], loader=_DummyPlanner)


def test_clean_timer_dry_run_writes_nothing(tmp_path):
    out, rows, code = clean_mod.run_clean_timing(
        [
            "--exp_id", "dry_only",
            "--shapes", "A,cjk_0",
            "--methods", "dit630,unet630,old500",
            "--pools", "1,16",
            "--steps", "4,8,16,32,100",
            "--device", "cpu",
            "--dry_run",
            "--out_root", str(tmp_path),
        ]
    )
    assert code == 0
    assert rows == []
    assert not out.exists()


def test_audit_timing_run_flags_wddm_paging(tmp_path):
    tcsv = tmp_path / "synthetic_run/timing.csv"
    tcsv.parent.mkdir(parents=True)
    fieldnames = ["shape", "method", "pool", "steps", "iterations", "repeat", "measured_seconds"]
    rows = []
    # Clean model: 0.35s across shapes.
    for sh in ("A", "B", "C"):
        for rep, val in enumerate((0.34, 0.35, 0.36)):
            rows.append(dict(shape=sh, method="dit630", pool=16, steps=16, iterations=0, repeat=rep, measured_seconds=val))
            rows.append(dict(shape=sh, method="dit630", pool=16, steps=16, iterations=25, repeat=rep, measured_seconds=val + 0.08))
    # Paged model: 0.80s on shape A, 13.6s on shapes B and C (tight repeats -> persistent paging).
    for sh, base in (("A", 0.80), ("B", 13.60), ("C", 13.70)):
        for rep in range(3):
            rows.append(dict(shape=sh, method="old500", pool=16, steps=16, iterations=0, repeat=rep, measured_seconds=base + 0.01 * rep))
            rows.append(dict(shape=sh, method="old500", pool=16, steps=16, iterations=25, repeat=rep, measured_seconds=base + 0.07 + 0.01 * rep))
    with tcsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    audited = audit_mod.audit_timing_run(tcsv, ratio_threshold=2.0)
    by = {(r["method"], r["iterations"]): r for r in audited}
    assert by[("dit630", 0)]["paging_flagged"] is False
    assert by[("old500", 0)]["paging_flagged"] is True
    assert by[("old500", 0)]["max_over_min"] > 16.0
    assert by[("old500", 0)]["median_repeat_cv"] < 0.02
    assert abs(by[("old500", 25)]["adam25_delta_median_s"] - 0.07) < 1e-6


def test_audit_curve_identity_and_real_timing_runs():
    runs_dir = audit_mod.DEFAULT_RUNS
    if not (runs_dir / "e2_6_time_val/timing.csv").is_file():
        pytest.skip("E2.6 runs not present")
    cid = audit_mod.audit_curve_identity(runs_dir)
    assert cid["e2_6_steps_val"]["matched_rows"] == 450
    assert cid["e2_6_steps_val"]["bit_identical"] is True
    assert cid["e2_6_pools_val"]["matched_rows"] == 150
    assert cid["e2_6_pools_val"]["bit_identical"] is True

    _, summary = audit_mod.audit_all_timing_runs(runs_dir)
    assert summary["e2_2t_time_val"]["clean"] is True
    assert summary["e6_2_time_val"]["clean"] is True
    assert summary["e2_7_time_conf_at"]["clean"] is True
    assert summary["e2_7_time_conf_sun"]["clean"] is True
    assert summary["e2_6_time_val"]["clean"] is False
    assert summary["e2_6_time_val"]["net_n16_it0_flagged"] == 15


def test_make_e26_figure_smoke(tmp_path):
    if not (audit_mod.DEFAULT_STEPS_DIR / "arms.csv").is_file():
        pytest.skip("E2.6 analysis CSVs not present")
    out_png = tmp_path / "fig_test.png"
    audit_mod.make_e26_figure(audit_mod.DEFAULT_STEPS_DIR, audit_mod.DEFAULT_RUNS, out_png)
    assert out_png.is_file() and out_png.stat().st_size > 20_000
