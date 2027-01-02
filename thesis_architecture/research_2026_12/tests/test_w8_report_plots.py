"""Unit tests for research_2026_12.w8_report_plots (CPU-only, no PyTorch/JAX)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from research_2026_12 import audit_thesis_assets as audit
from research_2026_12 import stats
from research_2026_12 import w8_report_plots as wrp


def _make_synthetic_confirm_dir(
    tmp_path: Path,
    include_bb2: bool = True,
    with_frozen: bool = True,
    scale_ce4: float = 0.82,
    outlier_scale: bool = False,
) -> tuple[Path, Path | None, Path]:
    confirm_dir = tmp_path / "confirm"
    confirm_dir.mkdir(parents=True)
    runs_root = tmp_path / "runs_w8"
    runs_root.mkdir(parents=True)

    shapes = [f"conf_shape_{i:02d}" for i in range(25)]
    base_q = np.linspace(0.05, 0.30, 25)
    if outlier_scale:
        # Construct a case where absolute diff vs log-ratio Wilcoxon behave differently:
        # 20 small shapes improved by 20%, 5 huge shapes slightly worse in absolute terms
        base_q = np.array([0.02] * 20 + [5.0] * 5, dtype=np.float64)
        ce4_q = np.array([0.015] * 20 + [5.15] * 5, dtype=np.float64)
    else:
        ce4_q = base_q * scale_ce4
    bb2_q = base_q * 0.96

    cands_present = ["BB0", "CE4"] + (["BB2"] if include_bb2 else [])
    q_map = {"BB0": base_q, "CE4": ce4_q, "BB2": bb2_q}

    # Write units.csv
    unit_rows = []
    for cand in cands_present:
        q = q_map[cand]
        for i, s in enumerate(shapes):
            unit_rows.append(
                {
                    "candidate": cand,
                    "shape": s,
                    "q_e_arc_it200": float(q[i]),
                    "qp_e_par_it200": float(q[i] * 0.9),
                    "q_e_arc_it25": float(q[i] * 2.2),
                    "qp_e_par_it25": float(q[i] * 2.0),
                }
            )
    with (confirm_dir / "units.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(unit_rows[0]))
        w.writeheader()
        w.writerows(unit_rows)

    # Write optional frozen panel
    frozen_csv: Path | None = None
    frozen_q = {"dit630": base_q * 1.02, "old500": base_q * 1.25, "selfsup": base_q * 1.45}
    frozen_ms = {"dit630": 310.0, "old500": 440.0, "selfsup": 25.0}
    if with_frozen:
        frozen_csv = tmp_path / "frozen_rows.csv"
        f_rows = []
        for cand in wrp.FROZEN_NAMES:
            q = frozen_q[cand]
            for i, s in enumerate(shapes):
                f_rows.append(
                    {
                        "candidate": cand,
                        "shape": s,
                        "q_e_arc_it200": float(q[i]),
                        "qp_e_par_it200": float(q[i] * 0.95),
                        "q_e_arc_it25": float(q[i] * 2.5),
                        "qp_e_par_it25": float(q[i] * 2.1),
                        "sample_ms": frozen_ms[cand],
                        "raw_e_arc_sel": float(q[i] * 6.0),
                        "raw_e_par_sel": float(q[i] * 5.0),
                        "start_err_untouched": 0.0 if cand == "dit630" else 0.08,
                        "sampler_max_diff": 1e-5,
                    }
                )
        with frozen_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(f_rows[0]))
            w.writeheader()
            w.writerows(f_rows)

    # Write synthetic summaries.jsonl for run metadata
    run_dirs = []
    ms_map = {"BB0": 335.0, "CE4": 88.0, "BB2": 142.0}
    params_map = {"BB0": 39954818, "CE4": 20312194, "BB2": 19784962}
    for cand in cands_present:
        rdir = runs_root / f"{cand}-s42"
        rdir.mkdir(parents=True)
        run_dirs.append(str(rdir))
        (rdir / "summaries.jsonl").write_text(
            json.dumps(
                {
                    "candidate": cand,
                    "seed": 42,
                    "step": 119880,
                    "reason": "done",
                    "params": params_map[cand],
                    "s_update_median": 0.2,
                    "infer_ms_median": ms_map[cand],
                    "wall_seconds_invocation": 3600.0,
                }
            )
            + "\n",
            encoding="utf-8",
        )

    # Write contrasts.csv matching w8_confirm.py schema
    contrast_rows = []
    primary = []
    bases = {"BB0": base_q}
    if with_frozen:
        bases.update(frozen_q)

    for base_name, b_arr in bases.items():
        for cand in cands_present:
            if cand == base_name:
                continue
            for m_idx, metric in enumerate(wrp.METRICS):
                mult = [1.0, 0.9, 2.2, 2.0][m_idx]
                x = q_map[cand] * mult
                y = b_arr * ([1.0, 0.95, 2.5, 2.1][m_idx] if base_name in wrp.FROZEN_NAMES else mult)
                ci = stats.cluster_bootstrap_ci(x / y, n_boot=200, seed=0)
                row = {
                    "candidate": cand,
                    "baseline": base_name,
                    "metric": metric,
                    "n": 25,
                    "median": float(np.median(x)),
                    "baseline_median": float(np.median(y)),
                    "ratio": ci["estimate"],
                    "lo": ci["lo"],
                    "hi": ci["hi"],
                    "delta": float(np.median(x - y)),
                    "wins": int((x < y).sum()),
                    "p": "",
                    "p_holm": "",
                    "downstream": "",
                    "status": "complete",
                }
                if base_name == "BB0" and metric == wrp.Q_METRIC:
                    row["p"] = stats.wilcoxon_units(x - y)["p"]
                    primary.append(row)
                if base_name == "dit630" and metric == wrp.Q_METRIC:
                    row["downstream"] = ci["hi"] < 1.0
                contrast_rows.append(row)

    if not include_bb2:
        row = {k: "" for k in contrast_rows[0]}
        row.update(
            candidate="BB2",
            baseline="BB0",
            metric=wrp.Q_METRIC,
            n=0,
            p=1.0,
            status="incomplete_at_cutoff",
        )
        primary.append(row)
        contrast_rows.append(row)

    for row, padj in zip(primary, stats.holm([float(r["p"]) for r in primary])["p_adj"]):
        row["p_holm"] = float(padj)

    with (confirm_dir / "contrasts.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(contrast_rows[0]))
        w.writeheader()
        w.writerows(contrast_rows)

    (confirm_dir / "inputs.json").write_text(
        json.dumps(
            {
                "frozen": str(frozen_csv) if frozen_csv else None,
                "runs": run_dirs,
                "incomplete_at_cutoff": [] if include_bb2 else ["BB2"],
            }
        ),
        encoding="utf-8",
    )
    return confirm_dir, frozen_csv, runs_root


def test_confirm_complete_3_candidates_and_style(tmp_path: Path):
    confirm_dir, frozen_csv, runs_root = _make_synthetic_confirm_dir(tmp_path, include_bb2=True)
    out_dir = tmp_path / "out_complete"
    rc = wrp.main(
        [
            "confirm",
            "--confirm_dir",
            str(confirm_dir),
            "--out",
            str(out_dir),
            "--frozen",
            str(frozen_csv),
            "--runs_root",
            str(runs_root),
            "--n_boot",
            "200",
        ]
    )
    assert rc == 0
    sens = wrp._read_csv(out_dir / "log_ratio_sensitivity.csv")
    summ = wrp._read_csv(out_dir / "confirm_summary.csv")
    fig = out_dir / "fig_w8_confirm.png"
    assert fig.is_file()

    # Check fixed Holm family size m = 2 on primary rows (CE4, BB2 vs BB0)
    prim = [r for r in sens if r["baseline"] == "BB0" and r["metric"] == wrp.Q_METRIC]
    assert len(prim) == 2
    assert {r["candidate"] for r in prim} == {"CE4", "BB2"}
    assert all(r["p_holm_log"] != "" for r in prim)
    ce4_prim = [r for r in prim if r["candidate"] == "CE4"][0]
    assert float(ce4_prim["p_holm_log"]) < 0.05
    assert abs(float(ce4_prim["gmean_ratio"]) - 0.82) < 1e-6

    # Check summary rows cover 3 full-budget + 3 frozen benchmarks
    assert len(summ) == 6
    assert {r["candidate"] for r in summ} == {"BB0", "CE4", "BB2", "dit630", "old500", "selfsup"}

    # Check CLAUDE.md white-background style via audit_thesis_assets
    info = audit.inspect_png(fig, tmp_path)
    assert info["all_checks_ok"], info


def test_confirm_incomplete_at_cutoff_preserves_m2_holm(tmp_path: Path):
    confirm_dir, frozen_csv, runs_root = _make_synthetic_confirm_dir(tmp_path, include_bb2=False)
    out_dir = tmp_path / "out_cutoff"
    rc = wrp.main(
        [
            "confirm",
            "--confirm_dir",
            str(confirm_dir),
            "--out",
            str(out_dir),
            "--frozen",
            str(frozen_csv),
            "--runs_root",
            str(runs_root),
            "--n_boot",
            "200",
        ]
    )
    assert rc == 0
    sens = wrp._read_csv(out_dir / "log_ratio_sensitivity.csv")
    prim = {r["candidate"]: r for r in sens if r["baseline"] == "BB0" and r["metric"] == wrp.Q_METRIC}
    assert set(prim) == {"CE4", "BB2"}
    assert prim["BB2"]["status"] == "incomplete_at_cutoff"
    assert float(prim["BB2"]["p_log"]) == 1.0
    assert float(prim["BB2"]["p_holm_log"]) == 1.0
    # Verify Holm adjustment uses m = 2: p_holm_log(CE4) == min(1, 2 * p_log(CE4))
    p_raw = float(prim["CE4"]["p_log"])
    assert abs(float(prim["CE4"]["p_holm_log"]) - min(1.0, 2.0 * p_raw)) < 1e-12

    info = audit.inspect_png(out_dir / "fig_w8_confirm.png", tmp_path)
    assert info["all_checks_ok"], info


def test_c4_detects_diff_vs_log_ratio_disagreement(tmp_path: Path):
    confirm_dir, frozen_csv, runs_root = _make_synthetic_confirm_dir(
        tmp_path, include_bb2=False, outlier_scale=True
    )
    out_dir = tmp_path / "out_disagree"
    wrp.main(
        [
            "confirm",
            "--confirm_dir",
            str(confirm_dir),
            "--out",
            str(out_dir),
            "--frozen",
            str(frozen_csv),
            "--runs_root",
            str(runs_root),
            "--n_boot",
            "200",
        ]
    )
    sens = wrp._read_csv(out_dir / "log_ratio_sensitivity.csv")
    ce4 = [r for r in sens if r["candidate"] == "CE4" and r["baseline"] == "BB0" and r["metric"] == wrp.Q_METRIC][0]
    # On outlier_scale: 20 shapes improve 25% (-0.005), 5 shapes worsen 3% (+0.15),
    # so diff Wilcoxon is non-significant while log-ratio Wilcoxon strongly favors CE4.
    assert float(ce4["p_holm_diff"]) > 0.05
    assert float(ce4["p_holm_log"]) < 0.05
    assert ce4["disagrees_at_005"] == "True"


def test_curves_handles_mixed_progress_and_dedup(tmp_path: Path):
    runs_root = tmp_path / "runs_w8"
    sel_path = tmp_path / "selection.json"
    sel_path.write_text(
        json.dumps(
            {
                "frozen": True,
                "seeds": [42, 43, 44],
                "candidates": [{"candidate": "BB0"}, {"candidate": "CE4"}],
            }
        ),
        encoding="utf-8",
    )

    # BB0-s42-full in progress with duplicate step 100
    bb0 = runs_root / "BB0-s42-full"
    bb0.mkdir(parents=True)
    with (bb0 / "train_log.jsonl").open("w", encoding="utf-8") as fh:
        for s in range(1, 301):
            fh.write(json.dumps({"step": s, "loss": 1.5 - 0.002 * s, "cfm": 0.9 - 0.001 * s}) + "\n")
        fh.write(json.dumps({"step": 100, "loss": 1.23, "cfm": 0.77}) + "\n")
    (bb0 / "summaries.jsonl").write_text(
        json.dumps(
            {
                "candidate": "BB0",
                "seed": 42,
                "step": 300,
                "reason": "time_budget",
                "params": 39954818,
                "s_update_median": 0.62,
                "infer_ms_median": 336.0,
                "wall_seconds_invocation": 1800.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # CE4-s42 with VAL_reduced_raw snapshots (including A / greek_upper_0 duplicate unit merge)
    ce4 = runs_root / "CE4-s42"
    (ce4 / "eval" / "VAL_reduced_raw").mkdir(parents=True)
    with (ce4 / "train_log.jsonl").open("w", encoding="utf-8") as fh:
        for s in range(1, 201):
            fh.write(json.dumps({"step": s, "loss": 1.4 - 0.002 * s, "cfm": 0.85 - 0.001 * s}) + "\n")
    with (ce4 / "eval" / "VAL_reduced_raw" / "rows.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["snapshot", "shape", "unit", "q_e_arc_it25"])
        w.writeheader()
        for snap, mult in [(6660, 0.4), (13320, 0.25)]:
            w.writerow({"snapshot": snap, "shape": "A", "unit": "A", "q_e_arc_it25": mult * 1.0})
            w.writerow({"snapshot": snap, "shape": "greek_upper_0", "unit": "A", "q_e_arc_it25": mult * 4.0})
            w.writerow({"snapshot": snap, "shape": "digit_5", "unit": "digit_5", "q_e_arc_it25": mult * 3.0})

    out_dir = tmp_path / "curves_out"
    rc = wrp.main(
        [
            "curves",
            "--selection",
            str(sel_path),
            "--runs_root",
            str(runs_root),
            "--out",
            str(out_dir),
            "--window",
            "25",
        ]
    )
    assert rc == 0
    prog = wrp._read_csv(out_dir / "full_progress_summary.csv")
    assert len(prog) == 6
    by_job = {(r["candidate"], int(r["seed"])): r for r in prog}
    assert by_job[("BB0", 42)]["run_dir"] == "BB0-s42-full"
    assert int(by_job[("BB0", 42)]["last_step"]) == 300
    assert by_job[("BB0", 43)]["status"] == "not_started"
    assert int(by_job[("CE4", 42)]["val_reduced_snapshots"]) == 2

    # Check geometric unit merge: sqrt(1*4)=2.0, median([2.0, 3.0])=2.5 * 0.4 = 1.0
    meds = wrp._val_snapshot_medians(ce4 / "eval" / "VAL_reduced_raw" / "rows.csv", wrp.Q25_METRIC)
    assert abs(meds[6660] - 1.0) < 1e-12
    assert abs(meds[13320] - 0.625) < 1e-12

    info = audit.inspect_png(out_dir / "fig_w8_full_learning_curves.png", tmp_path)
    assert info["all_checks_ok"], info


def test_curves_marks_finished_screening_run(tmp_path: Path):
    runs_root = tmp_path / "runs_w8"
    sel_path = tmp_path / "selection.json"
    sel_path.write_text(
        json.dumps({"seeds": [42], "candidates": [{"candidate": "CE4"}]}), encoding="utf-8"
    )
    rdir = runs_root / "CE4-s42"
    rdir.mkdir(parents=True)
    (rdir / "train_log.jsonl").write_text(
        "".join(json.dumps({"step": s, "loss": 1.0, "cfm": 0.5}) + "\n" for s in range(1, 101)),
        encoding="utf-8",
    )
    (rdir / "summaries.jsonl").write_text(
        json.dumps({"step": 13320, "reason": "done"}) + "\n", encoding="utf-8"
    )
    res = wrp.build_learning_curves(sel_path, runs_root, tmp_path / "out", window=10)
    assert wrp._read_csv(res["progress_csv"])[0]["status"] == "screening_only"


def test_confirm_fails_on_missing_inputs_or_frozen_file(tmp_path: Path):
    confirm_dir, _, _ = _make_synthetic_confirm_dir(tmp_path, with_frozen=False)
    args = ["confirm", "--confirm_dir", str(confirm_dir), "--out", str(tmp_path / "out"), "--n_boot", "50"]
    with pytest.raises(FileNotFoundError, match="Frozen benchmark"):
        wrp.main([*args, "--frozen", str(tmp_path / "missing.csv")])
    (confirm_dir / "inputs.json").unlink()
    with pytest.raises(FileNotFoundError, match="inputs.json"):
        wrp.main(args)


def test_frozen_summary_on_real_panel(tmp_path: Path):
    if not wrp.DEFAULT_FROZEN.is_file():
        pytest.skip("Real frozen CONF25 panel not present")
    out_dir = tmp_path / "frozen_out"
    rc = wrp.main(
        [
            "frozen_summary",
            "--frozen",
            str(wrp.DEFAULT_FROZEN),
            "--out",
            str(out_dir),
            "--n_boot",
            "500",
        ]
    )
    assert rc == 0
    summ = wrp._read_csv(out_dir / "frozen_conf25_summary.csv")
    cont = wrp._read_csv(out_dir / "frozen_conf25_contrasts.csv")
    assert len(summ) == 3
    assert len(cont) == 8
    assert {r["candidate"] for r in summ} == set(wrp.FROZEN_NAMES)
