"""Unit and integration tests for analyze_w8_axis_report.py (W8.3a axis screening report)."""
from __future__ import annotations

import csv
import json
import math
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
_THESIS = _HERE.parents[1]
_REPO = _THESIS.parent
if str(_THESIS) not in sys.path:
    sys.path.insert(0, str(_THESIS))

from research_2026_12 import analyze_w8_axis_report as axrep  # noqa: E402
from research_2026_12 import w8_axis  # noqa: E402
from research_2026_12 import w8_screen_summary as summ  # noqa: E402

REAL_BB2 = _REPO / "Kontext/2026-12-19_autonome_forschung/runs/w8/BB2-s42"


def _clone_scaled_run(
    src_bb2: pathlib.Path,
    dst_dir: pathlib.Path,
    candidate: str,
    seed: int,
    q_scale: float,
    qp_scale: float,
    infer_ms: float,
    *,
    reference: str | None = "BB2",
    add_few_steps: bool = False,
    few_step_mult: dict[int, float] | None = None,
) -> None:
    """Build a valid W8 run directory from the real BB2-s42 rows by scaling energies."""
    run_name = f"{candidate}-s{seed}"
    dst_dir.mkdir(parents=True, exist_ok=True)
    # Manifest with real structure
    man = json.loads((src_bb2 / "manifest.json").read_text(encoding="utf-8"))
    man["identity"]["config"]["candidate"] = candidate
    rec = man["identity"]["config"]["recipe"]
    rec["seed"] = seed
    rec["lr"] = 1e-4
    rec.setdefault("extra", {})
    if reference is not None:
        rec["extra"]["reference"] = reference
    else:
        rec["extra"].pop("reference", None)
    (dst_dir / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")

    # Summary + compact train_log
    s_rec = {
        "step": 13320,
        "reason": "done",
        "params": 18_500_000,
        "infer_ms_median": infer_ms,
        "wall_seconds_invocation": 600.0,
    }
    (dst_dir / "summaries.jsonl").write_text(json.dumps(s_rec) + "\n", encoding="utf-8")
    tlines = []
    for st in (1998, 3996, 6660, 9990, 11655, 13320):
        tlines.append(json.dumps({
            "step": st,
            "cfm": 0.25 * q_scale,
            "erg": 0.0007 * qp_scale,
            "grad_norm": 3.5 + (8.0 if candidate == "CE1" and st == 13320 else 0.0),
            "seconds_update": 0.045,
            "seconds": st * 0.045,
        }))
    (dst_dir / "train_log.jsonl").write_text("\n".join(tlines) + "\n", encoding="utf-8")

    def _transform_rows(src_csv: pathlib.Path, dst_csv: pathlib.Path, scale_q: float, scale_qp: float, steps_override: int | None = None) -> None:
        rows = summ.read_rows(src_csv)
        out = []
        steps_str = str(steps_override) if steps_override is not None else ("1" if candidate in ("GF3", "GF4", "GF5") else "16")
        for r in rows:
            if steps_override is not None and int(r["snapshot"]) != w8_axis.UPDATES:
                continue
            nr = dict(r)
            nr["candidate"] = candidate
            nr["run"] = run_name
            nr["reference"] = reference or ""
            nr["sample_steps"] = steps_str
            for c in ("q_e_arc_it25", "q_e_arc_it200", "raw_e_arc_sel", "raw_e_arc_median", "raw_e_arc_best", "raw_e_arc_first"):
                if nr.get(c):
                    nr[c] = str(float(nr[c]) * scale_q)
            for c in ("qp_e_par_it25", "qp_e_par_it200", "raw_e_par_sel", "raw_e_par_median", "raw_e_par_best", "raw_e_par_first"):
                if nr.get(c):
                    nr[c] = str(float(nr[c]) * scale_qp)
            out.append(nr)
        dst_csv.parent.mkdir(parents=True, exist_ok=True)
        with dst_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)

    _transform_rows(src_bb2 / "eval/VAL_full_raw/rows.csv", dst_dir / "eval/VAL_full_raw/rows.csv", q_scale, qp_scale)
    _transform_rows(src_bb2 / "eval/VAL_reduced_raw/rows.csv", dst_dir / "eval/VAL_reduced_raw/rows.csv", q_scale, qp_scale)

    if add_few_steps:
        mults = few_step_mult or {1: 1.8, 2: 1.3, 4: 1.1}
        for st, m in mults.items():
            _transform_rows(
                src_bb2 / "eval/VAL_full_raw/rows.csv",
                dst_dir / f"eval/VAL_full_raw_steps{st}/rows.csv",
                q_scale * m,
                qp_scale * m,
                steps_override=st,
            )


def test_w8_axis_report_end_to_end_repro_and_gf2(tmp_path):
    assert REAL_BB2.is_dir(), f"Missing real BB2-s42 run at {REAL_BB2}"
    runs_dir = tmp_path / "runs_w8"
    ref_file = tmp_path / "axis_reference.json"
    ref_file.write_text(json.dumps({"frozen": True, "reference": "BB2"}), encoding="utf-8")

    # Build reference BB2 + TR3a (seed 43 noise floor) + CE1 (winner) + GF2 (few-step) + TR1
    _clone_scaled_run(
        REAL_BB2, runs_dir / "BB2-s42", "BB2", 42, 1.0, 1.0, 142.0,
        reference=None, add_few_steps=True, few_step_mult={1: 3.5, 2: 2.1, 4: 1.4},
    )
    _clone_scaled_run(REAL_BB2, runs_dir / "TR3a-s43", "TR3a", 43, 1.03, 1.02, 142.0)
    _clone_scaled_run(REAL_BB2, runs_dir / "CE1-s42", "CE1", 42, 0.88, 0.92, 155.0)
    _clone_scaled_run(
        REAL_BB2, runs_dir / "GF2-s42", "GF2", 42, 1.04, 1.05, 145.0,
        add_few_steps=True, few_step_mult={1: 1.25, 2: 1.12, 4: 1.05},
    )
    _clone_scaled_run(REAL_BB2, runs_dir / "TR1-s42", "TR1", 42, 0.91, 0.95, 142.0)

    # Produce canonical axis_vs_R.csv via w8_axis.compare to test exact reproduction
    comp = w8_axis.compare(
        summ.load_runs(runs_dir, 42),
        summ.load_runs(runs_dir, 43).get("TR3a"),
        "BB2",
        n_boot=200,
        include_tr1=True,
    )
    ref_out = tmp_path / "ref_axis"
    ref_out.mkdir()
    summ.write_csv(ref_out / "axis_vs_R.csv", comp["rows"])

    out_dir = tmp_path / "axis_report"
    diag = axrep.run_axis_report(
        out_dir,
        runs_dir=runs_dir,
        rescue_dir=tmp_path / "no_rescue",
        reference_file=ref_file,
        include_tr1=True,
        reference_out=ref_out,
        n_boot=200,
    )
    assert diag["reference"] == "BB2"
    assert diag["repro_check"]["checked"] is True
    assert diag["repro_check"]["matched_keys"] is True
    assert diag["repro_check"]["max_abs_diff"] == 0.0
    assert diag["sys1_components"] == ["CE1", "TR1"]
    assert diag["sys1_needed"] is True
    assert diag["tr3a_noise_floor"]["present"] is True
    assert math.isclose(diag["tr3a_noise_floor"]["q_ratio"], 1.03, rel_tol=1e-6)
    assert diag["gf2_few_step_present"] is True

    # Check figures exist and are non-empty
    assert (out_dir / "fig_w8_axis_overview.png").stat().st_size > 10_000
    assert (out_dir / "fig_w8_gf2_fewstep.png").stat().st_size > 10_000

    # Verify full table metrics & noise-floor logic
    ftab = axrep._read_csv(out_dir / "axis_full_table.csv")
    ce1 = next(r for r in ftab if r["candidate"] == "CE1")
    assert ce1["selected_for_sys1"] == "True"
    assert ce1["exceeds_tr3a_noise_floor"] == "True"
    assert int(ce1["spikes_gt10"]) == 1  # step 13320 had grad_norm 11.5

    # Verify GF2 few-step ratio at 1 step: (1.04*1.25) / (1.0*3.5) = 0.371428...
    gf2_rows = axrep._read_csv(out_dir / "gf2_few_step_comparison.csv")
    st1 = next(r for r in gf2_rows if int(r["steps"]) == 1 and r["metric"] == "q_e_arc_it200")
    assert math.isclose(float(st1["ratio_gf2_vs_ref"]), (1.04 * 1.25) / 3.5, rel_tol=1e-6)
    assert int(st1["n_units"]) == 24

    # Verify family breakdown merges A/greek_upper_0 -> 7 glyph units and covers all 24 VAL units
    fam_rows = axrep._read_csv(out_dir / "axis_family_breakdown.csv")
    ce1_fams = [r for r in fam_rows if r["candidate"] == "CE1"]
    assert {r["shape_family"] for r in ce1_fams} == {"glyph", "gmm", "ana_poly", "organic"}
    assert sum(int(r["n_units"]) for r in ce1_fams) == 24
    glyph = next(r for r in ce1_fams if r["shape_family"] == "glyph")
    assert int(glyph["n_units"]) == 7
    assert glyph["small_n"] == "False"


def test_w8_axis_report_cli_and_provisional_without_gf2(tmp_path):
    assert REAL_BB2.is_dir()
    runs_dir = tmp_path / "runs_w8_min"
    ref_file = tmp_path / "axis_reference.json"
    ref_file.write_text(json.dumps({"frozen": True, "reference": "BB2"}), encoding="utf-8")
    _clone_scaled_run(REAL_BB2, runs_dir / "BB2-s42", "BB2", 42, 1.0, 1.0, 142.0, reference=None)
    _clone_scaled_run(REAL_BB2, runs_dir / "TR3a-s43", "TR3a", 43, 0.98, 1.01, 142.0)
    _clone_scaled_run(REAL_BB2, runs_dir / "CE5-s42", "CE5", 42, 1.01, 0.99, 148.0)

    out_dir = tmp_path / "axis_min_out"
    rc = axrep.main([
        "--runs_dir", str(runs_dir),
        "--rescue_dir", str(tmp_path / "no_rescue"),
        "--reference_file", str(ref_file),
        "--out", str(out_dir),
        "--n_boot", "100",
    ])
    assert rc == 0
    diag = json.loads((out_dir / "axis_diagnostics.json").read_text(encoding="utf-8"))
    assert diag["status"] == "provisional"
    assert diag["gf2_few_step_present"] is False
    assert (out_dir / "fig_w8_axis_overview.png").is_file()
    assert not (out_dir / "fig_w8_gf2_fewstep.png").exists()

