"""Unit and integration tests for analyze_v3_e18_report.py (W6 V3 and E1.8 turnkey pipelines)."""
from __future__ import annotations

import csv
import json
import math
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_THESIS = _HERE.parents[1]
if str(_THESIS) not in sys.path:
    sys.path.insert(0, str(_THESIS))

from research_2026_12 import analyze_e1_gpmi as e18mod  # noqa: E402
from research_2026_12 import analyze_e1_stats as e1s  # noqa: E402
from research_2026_12 import analyze_v3_e18_report as rep  # noqa: E402
from research_2026_12 import analyze_w6 as w6mod  # noqa: E402

VAL_25 = [
    "A", "greek_upper_0", "korean_5", "digit_5", "a_lc", "cjk_0", "cjk_10", "cjk_20",
    "rand_gmm_10", "rand_gmm_20", "rand_gmm_complex_0", "rand_gmm_complex_10",
    "rand_gmm_complex_20", "rand_gmm_complex_30",
    "rand_ana_poly_10", "rand_ana_poly_20", "rand_ana_poly_30",
    "rand_ana_poly_complex_0", "rand_ana_poly_complex_10", "rand_ana_poly_complex_20",
    "rand_ana_poly_complex_30",
    "organic_0", "organic_10", "organic_20", "organic_30",
]


def _make_manifest(fp: str, extension=None) -> dict:
    cfg = {
        "shape_set": "VAL",
        "obstacles": "none",
        "sensor": {"truth_res": 64},
        "d_max": 60.0,
    }
    if extension is not None:
        cfg["extension"] = extension
    return {
        "fingerprint": fp,
        "identity": {
            "config": cfg,
            "checkpoints": {"dit630": "sha_dit"},
            "code": {"run_blind_missions.py": "sha_rbm"},
        },
    }


def _make_analysis_cfg(fp: str) -> dict:
    return {
        "fingerprint": fp,
        "version": 1,
        "d_max": 60,
        "step": 1,
        "ak_rule": "causal",
        "gp_noise": 0.05,
        "lengthscale": 0.1,
        "href_sha": "sha_href",
    }


def _write_synthetic_run(
    runs_root: pathlib.Path,
    run_name: str,
    methods: tuple[str, ...],
    offsets: dict[str, float],
    t_plans: dict[str, float],
    fp: str,
    extension=None,
    contended_methods: set[str] | None = None,
) -> None:
    contended_methods = contended_methods or set()
    d = runs_root / run_name
    ad = d / "analysis"
    ad.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps(_make_manifest(fp, extension)), encoding="utf-8")
    (ad / "analysis_config.json").write_text(json.dumps(_make_analysis_cfg(fp)), encoding="utf-8")

    missions, horizons, rinfo, rraw = [], [], [], []
    rng = np.random.default_rng(12345)
    for k_idx, kernel in enumerate(("rbf", "ak")):
        k_bonus = -8.0 if kernel == "ak" else 0.0
        for s_idx, shape in enumerate(VAL_25):
            shape_base = 34.0 + 0.4 * s_idx + k_bonus
            for seed in range(3):
                seed_jit = 0.7 * (seed - 1)
                for m in methods:
                    off = offsets[m]
                    t90 = float(np.clip(shape_base + seed_jit + off, 5.0, 58.0))
                    t75 = float(np.clip(t90 - 8.0, 3.0, 55.0))
                    is_cont = (m in contended_methods) and (seed == 0)
                    h0 = 0.65
                    href = 0.10
                    missions.append({
                        "kernel": kernel,
                        "shape": shape,
                        "seed": seed,
                        "method": m,
                        "H0": h0,
                        "H_ref": href,
                        "H_at_0": h0,
                        "r_dmax": 0.96,
                        "r_max": 0.97,
                        "r_gt1": False,
                        "rec75": True,
                        "time75": t75,
                        "first75": t75,
                        "rec75_sens": True,
                        "rec90": True,
                        "time90": t90,
                        "first90": t90,
                        "rec90_sens": True,
                        "rec95": False,
                        "time95": "",
                        "first95": "",
                        "rec95_sens": False,
                        "admin_censored": False,
                        "last_observed": 60,
                        "H_10": 0.40 + 0.002 * off,
                        "rmse_10": 0.12,
                        "H_20": 0.30 + 0.002 * off,
                        "rmse_20": 0.10,
                        "H_30": 0.22 + 0.002 * off,
                        "rmse_30": 0.08,
                        "H_45": 0.16 + 0.002 * off,
                        "rmse_45": 0.06,
                        "H_60": max(0.08, 0.13 + 0.0015 * off),
                        "rmse_60": 0.05,
                        "n_rounds": 12,
                        "final_cum_dist": 60.5,
                        "n_obs": 774,
                        "budget_conforming_frac": 1.0,
                        "wall_s": 12.0,
                        "stop_reason": "d_max",
                        "contended": is_cont,
                    })
                    for D in range(61):
                        frac = D / 60.0
                        hval = max(0.06, h0 * (1.0 - 0.78 * (frac ** 0.7)) + 0.002 * off * frac)
                        horizons.append({
                            "kernel": kernel,
                            "shape": shape,
                            "seed": seed,
                            "method": m,
                            "D": D,
                            "hellinger": hval,
                            "belief_rmse": 0.5 * hval,
                            "r": max(0.0, (h0 - hval) / (h0 - href)),
                        })
                    tp = t_plans[m] * (5.0 if is_cont else 1.0)
                    for rnd in range(12):
                        rlen = 5.0
                        ig_m = max(1.0, 12.0 - 0.6 * rnd - 0.15 * off)
                        rinfo.append({
                            "kernel": kernel,
                            "shape": shape,
                            "seed": seed,
                            "method": m,
                            "round": rnd,
                            "realized_len": rlen,
                            "cum_dist": rlen * (rnd + 1),
                            "n_new": 64,
                            "t_plan": tp,
                            "info_gain": ig_m * rlen,
                            "info_gain_per_m": ig_m,
                            "info_gain_per_s": (ig_m * rlen) / tp,
                            "belief_change": 0.2,
                            "belief_change_per_m": 0.04,
                            "hellinger_end": max(0.08, 0.55 - 0.035 * rnd + 0.002 * off),
                            "hellinger_drop": 0.03,
                            "hellinger_drop_per_m": 0.006,
                            "hellinger_drop_per_s": 0.03 / tp,
                            "contended": is_cont,
                        })
                        rraw.append({
                            "kernel": kernel,
                            "shape": shape,
                            "seed": seed,
                            "method": m,
                            "round": rnd,
                            "realized_len": rlen,
                            "t_plan": tp,
                            "hellinger": max(0.08, 0.55 - 0.035 * rnd + 0.002 * off),
                            "uncertainty_proxy": max(10.0, 400.0 - 25.0 * rnd),
                            "captured_mass": min(0.99, 0.35 + 0.05 * rnd),
                            "neg_mass_frac": 0.05 + 0.001 * float(rng.normal()),
                        })

    def _dump(path: pathlib.Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _dump(ad / "missions.csv", missions)
    _dump(ad / "horizons.csv", horizons)
    _dump(ad / "rounds_info.csv", rinfo)
    _dump(d / "rounds.csv", rraw)


def test_v3_report_end_to_end_and_exact_repro(tmp_path):
    runs_root = tmp_path / "runs"
    base_methods = ("dit630@0", "dit630+A25", "igreedy", "lawn")
    ext_methods = ("dit630g1@0", "dit630g0@0", "dit630g1+A25", "dit630g0+A25")
    ref_methods = ("dit630+A100",)
    offsets = {
        "dit630@0": 0.0,
        "dit630g0@0": -1.5,
        "dit630g1@0": -7.5,
        "dit630+A25": 4.0,
        "dit630g0+A25": 2.0,
        "dit630g1+A25": -3.0,
        "dit630+A100": 5.0,
        "igreedy": -2.0,
        "lawn": 6.0,
    }
    t_plans = {
        "dit630@0": 0.35,
        "dit630g0@0": 0.70,
        "dit630g1@0": 0.85,
        "dit630+A25": 0.45,
        "dit630g0+A25": 0.80,
        "dit630g1+A25": 0.95,
        "dit630+A100": 0.75,
        "igreedy": 0.12,
        "lawn": 0.01,
    }
    _write_synthetic_run(runs_root, "base_v3", base_methods, offsets, t_plans, "fp_base", contended_methods={"dit630@0"})
    _write_synthetic_run(runs_root, "ext_v3", ext_methods, offsets, t_plans, "fp_ext", extension={"v3": True})
    _write_synthetic_run(runs_root, "ref_v3", ref_methods, offsets, t_plans, "fp_ref", extension={"e14": True})

    # Write a reference v3_primary.csv directly via analyze_w6.v3
    ms_all = (
        e1s.read_csv(runs_root / "base_v3/analysis/missions.csv")
        + e1s.read_csv(runs_root / "ext_v3/analysis/missions.csv")
        + e1s.read_csv(runs_root / "ref_v3/analysis/missions.csv")
    )
    hz_all = (
        e1s.read_csv(runs_root / "base_v3/analysis/horizons.csv")
        + e1s.read_csv(runs_root / "ext_v3/analysis/horizons.csv")
        + e1s.read_csv(runs_root / "ref_v3/analysis/horizons.csv")
    )
    vals = rep.fac.endpoint_values(ms_all, hz_all)
    ref_primary, _ = w6mod.v3(vals, e1s.DEFAULT_DUPLICATES, n_boot=200, refined=True, censored={})
    ref_dir = tmp_path / "ref_v3_out"
    ref_dir.mkdir()
    rep._write_csv(ref_dir / "v3_primary.csv", ref_primary)

    out_dir = tmp_path / "v3_report"
    diag = rep.run_v3_report(
        "base_v3",
        "ext_v3",
        out_dir,
        refined_run="ref_v3",
        runs_root=runs_root,
        reference_out=ref_dir,
        n_boot=200,
        strict_protocol=True,
    )
    assert diag["repro_check"]["checked"] is True
    assert diag["repro_check"]["matched_keys"] is True
    assert diag["repro_check"]["max_abs_diff"] == 0.0
    assert diag["accept_any"] is True
    assert (out_dir / "fig_w6_v3_guidance.png").stat().st_size > 10_000

    # Verify A/greek_upper_0 merge -> 24 units, and contended exclusion on dit630@0
    summ_rows = rep._read_csv(out_dir / "v3_method_summary.csv")
    dit_rbf = next(r for r in summ_rows if r["kernel"] == "rbf" and r["method"] == "dit630@0")
    assert int(dit_rbf["n_units"]) == 24
    assert int(dit_rbf["n_contended"]) == 25
    assert math.isclose(float(dit_rbf["t_plan_med_clean"]), 0.35, rel_tol=1e-6)

    # Verify exact additivity of mean_diff: guided_vs_plain == info_term + target_term
    decomp = rep._read_csv(out_dir / "v3_decomposition.csv")
    by_ke = {(r["kernel"], r["effect"], r["endpoint"]): float(r["mean_diff"]) for r in decomp}
    for k in ("rbf", "ak"):
        lhs = by_ke[(k, "guided_vs_plain@0", "RMDT90")]
        rhs = by_ke[(k, "info_term@0", "RMDT90")] + by_ke[(k, "target_term@0", "RMDT90")]
        assert math.isclose(lhs, rhs, abs_tol=1e-12)


def test_e18_report_end_to_end_and_exact_repro(tmp_path):
    runs_root = tmp_path / "runs"
    base_methods = e18mod.REFS
    ext_methods = e18mod.NEW
    offsets = {
        "gpmi1": -5.0,
        "gpmi4": -6.5,
        "igreedy": -2.0,
        "dit630@0": -1.0,
        "dit630+A25": 4.0,
        "old500@0": -0.5,
        "unet630@0": 0.5,
        "lin+A100": 3.0,
        "lawn": 6.0,
        "cgreedy": 1.0,
    }
    t_plans = {
        "gpmi1": 0.25,
        "gpmi4": 1.40,
        "igreedy": 0.12,
        "dit630@0": 0.35,
        "dit630+A25": 0.45,
        "old500@0": 0.80,
        "unet630@0": 0.80,
        "lin+A100": 0.55,
        "lawn": 0.01,
        "cgreedy": 0.20,
    }
    ext_tag = {"version": "gpmi_v1", "methods": {"gpmi1": 1, "gpmi4": 4}, "headings": 32}
    _write_synthetic_run(runs_root, "base_e18", base_methods, offsets, t_plans, "fp_b18")
    _write_synthetic_run(runs_root, "ext_e18", ext_methods, offsets, t_plans, "fp_e18", extension=ext_tag)

    ms = (
        e1s.read_csv(runs_root / "base_e18/analysis/missions.csv")
        + e1s.read_csv(runs_root / "ext_e18/analysis/missions.csv")
    )
    hz = (
        e1s.read_csv(runs_root / "base_e18/analysis/horizons.csv")
        + e1s.read_csv(runs_root / "ext_e18/analysis/horizons.csv")
    )
    ref_tables = e18mod.analyse(ms, hz, e1s.DEFAULT_DUPLICATES, n_boot=200)
    ref_dir = tmp_path / "ref_e18_out"
    ref_dir.mkdir()
    rep._write_csv(ref_dir / "e18_primary.csv", ref_tables["e18_primary"])

    out_dir = tmp_path / "e18_report"
    diag = rep.run_e18_report(
        "base_e18",
        "ext_e18",
        out_dir,
        runs_root=runs_root,
        reference_out=ref_dir,
        n_boot=200,
        strict_protocol=True,
    )
    assert diag["repro_check"]["checked"] is True
    assert diag["repro_check"]["matched_keys"] is True
    assert diag["repro_check"]["max_abs_diff"] == 0.0
    assert len(diag["significant_primary"]) == 12
    assert (out_dir / "fig_e1_8_gpmi.png").stat().st_size > 10_000

    fam_rows = rep._read_csv(out_dir / "e18_family_breakdown.csv")
    fams = {r["shape_family"] for r in fam_rows}
    assert fams == {"glyph", "gmm", "ana_poly", "organic"}
    # Ensure all 24 merged VAL units are accounted for across the 4 families (no dropped sub-families)
    one_slice = [r for r in fam_rows if r["kernel"] == "rbf" and r["effect"] == "gpmi1_vs_igreedy" and r["endpoint"] == "RMDT90"]
    assert sum(int(r["n_units"]) for r in one_slice) == 24
    glyph_row = next(r for r in one_slice if r["shape_family"] == "glyph")
    assert int(glyph_row["n_units"]) == 7  # 8 glyph shapes minus 1 duplicate merge (A + greek_upper_0)
    assert glyph_row["small_n"] == "False"
    org_row = next(r for r in one_slice if r["shape_family"] == "organic")
    assert int(org_row["n_units"]) == 4
    assert org_row["small_n"] == "True"


def test_v3_cli_allow_partial_without_refined(tmp_path):
    runs_root = tmp_path / "runs"
    base_methods = ("dit630@0", "dit630+A25", "igreedy", "lawn")
    ext_methods = ("dit630g1@0", "dit630g0@0", "dit630g1+A25", "dit630g0+A25")
    offsets = {m: 0.0 for m in base_methods + ext_methods}
    t_plans = {m: 0.25 for m in base_methods + ext_methods}
    _write_synthetic_run(runs_root, "b_cli", base_methods, offsets, t_plans, "fp_b")
    _write_synthetic_run(runs_root, "e_cli", ext_methods, offsets, t_plans, "fp_e", extension={"v3": True})

    out_dir = tmp_path / "cli_out"
    rc = rep.main([
        "v3", "--base", "b_cli", "--ext", "e_cli",
        "--runs_root", str(runs_root), "--out", str(out_dir),
        "--n_boot", "100", "--allow_partial",
    ])
    assert rc == 0
    assert (out_dir / "v3_diagnostics.json").is_file()
    assert (out_dir / "fig_w6_v3_guidance.png").is_file()

