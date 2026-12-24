"""Synthesize the global P9 R_extended reference hull and audit RQ2 threshold sensitivity.

Plan P9 [R2] requires aggregating the best-known hull across all comparable runs on the
same (shape, seed, start, layout='none') cells while keeping ``R_frozen`` as the primary
denominator for registered endpoints. This script:
  1. Verifies exact start-coordinate matching across all comparable VAL and CONF25 runs.
  2. Builds ``R_hull_standard`` (all comparable <=3,000-iteration runs, feasible rows) and
     ``R_hull_all`` (also incorporating ``e2_0b_drift6000_val`` on the 5 stability shapes),
     and checks whether any infeasible row ever beats ``R_frozen``.
  3. Quantifies how often each restart init wins ``R_frozen`` and how often each arm/solver/run
     beats ``R_frozen``.
  4. Audits the sensitivity of reference-dependent RQ2 endpoints (F2b iterations to 1.5x R*,
     secondary 2.0x / 1.1x thresholds, failure rates > 2x R*, and absolute E/R* gaps) across
     ``R_frozen``, ``R_hull_standard``, ``R_hull_all``, ``R_1000`` (VAL 8x1000), and ``R_6000``
     (5 VAL stability shapes).
  5. Produces a 2x2 summary figure in the project visualization style.

CPU-only, strictly read-only on ``runs/``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import analyze_e2 as ae2  # noqa: E402
from research_2026_12.analyze_e27 import density  # noqa: E402
from research_2026_12.stats import holm, paired_unit_differences, wilcoxon_units  # noqa: E402

RUNS = _HERE.parents[1] / "Kontext" / "2026-12-19_autonome_forschung" / "runs"
DEFAULT_OUT = _HERE.parents[1] / "Kontext" / "2026-12-19_autonome_forschung" / "e2_reference_hull"
METRICS = ("E_arclen", "E_param")
HORIZON = dict(adam=1000, tsvec=1000, sun=600)
START_TOL = 1e-10

# Canonical comparable runs (layout='none', same RQ2 start stream).
PANEL_SPECS = {
    "VAL": {
        "frozen_ref": "e2_0_ref3000_val",
        "main_curves": "e2_1_curves_val",
        "ref_1000": "e2_0_ref_val",
        "drift_6000": "e2_0b_drift6000_val",
        "standard_runs": (
            "e2_0_ref3000_val",
            "e2_0_ref_val",
            "e2_1_curves_val",
            "e2_1t_tsvec_b100_val",
            "e2_1t_tsvec_free_val",
            "e2_6_steps_val",
            "e2_6_pools_val",
            "e6_2_cfg_val",
            "e2_7_fixed_val",
        ),
        "extra_runs": ("e2_0b_drift6000_val",),
    },
    "CONF25": {
        "frozen_ref": "e2_0_ref3000_conf",
        "main_curves": "e2_5_curves_conf",
        "ref_1000": None,
        "drift_6000": None,
        "standard_runs": (
            "e2_0_ref3000_conf",
            "e2_5_curves_conf",
            "e2_5t_tsvec_b100_conf",
            "e2_5t_tsvec_free_conf",
            "e6_2_cfg_conf",
            "e6_2_pool_conf",
        ),
        "extra_runs": (),
    },
}


def _read_csv(path: pathlib.Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=names, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _load_frozen_reference(ref_dir: pathlib.Path) -> tuple[dict, dict, dict]:
    """Return frozen_R[(shape, seed, metric)], starts[(shape, seed)], and winner meta."""
    rows = _read_csv(ref_dir / "best_known.csv")
    frozen: dict[tuple[str, int, str], float] = {}
    starts: dict[tuple[str, int], tuple[float, float]] = {}
    meta: dict[tuple[str, int, str], dict] = {}
    for r in rows:
        if r.get("layout", "none") != "none":
            continue
        shape = r["shape"]
        seed = int(r["seed"])
        metric = r["objective"]
        val = float(r["R_frozen"])
        sx, sy = float(r["start_x"]), float(r["start_y"])
        if (shape, seed) in starts:
            ox, oy = starts[(shape, seed)]
            if abs(ox - sx) > START_TOL or abs(oy - sy) > START_TOL:
                raise ValueError(f"Start mismatch inside {ref_dir.name} for {(shape, seed)}")
        starts[(shape, seed)] = (sx, sy)
        frozen[(shape, seed, metric)] = val
        meta[(shape, seed, metric)] = {
            "init": r["init"],
            "restart": int(r["restart"]),
            "iterations": int(r["iterations"]),
            "feasible": r["feasible"] == "True",
        }
    return frozen, starts, meta


def _iter_run_candidates(
    run_name: str,
    runs_root: pathlib.Path,
    starts: dict[tuple[str, int], tuple[float, float]],
) -> tuple[list[dict], dict]:
    """Yield start-matched candidate energy records from one run directory."""
    d = runs_root / run_name
    stats = {"run": run_name, "present": d.exists(), "matched_rows": 0, "skipped_start": 0, "skipped_layout": 0}
    if not d.exists():
        return [], stats

    records: list[dict] = []
    if (d / "curves.csv").exists():
        for r in _read_csv(d / "curves.csv"):
            if r.get("layout", "none") != "none":
                stats["skipped_layout"] += 1
                continue
            key = (r["shape"], int(r["seed"]))
            if key not in starts:
                stats["skipped_start"] += 1
                continue
            sx, sy = float(r["start_x"]), float(r["start_y"])
            ox, oy = starts[key]
            if abs(ox - sx) > START_TOL or abs(oy - sy) > START_TOL:
                stats["skipped_start"] += 1
                continue
            stats["matched_rows"] += 1
            feas = r["feasible"] == "True"
            for metric in METRICS:
                records.append({
                    "run": run_name,
                    "shape": r["shape"],
                    "seed": int(r["seed"]),
                    "metric": metric,
                    "energy": float(r[metric]),
                    "feasible": feas,
                    "method": r["method"],
                    "solver": r["solver"],
                    "pool": int(r["pool"]),
                    "steps": int(r["steps"]),
                    "stage": r["stage"],
                    "iterations": int(r["iterations"]),
                })
    elif (d / "best_known.csv").exists():
        for r in _read_csv(d / "best_known.csv"):
            if r.get("layout", "none") != "none":
                stats["skipped_layout"] += 1
                continue
            key = (r["shape"], int(r["seed"]))
            if key not in starts:
                stats["skipped_start"] += 1
                continue
            sx, sy = float(r["start_x"]), float(r["start_y"])
            ox, oy = starts[key]
            if abs(ox - sx) > START_TOL or abs(oy - sy) > START_TOL:
                stats["skipped_start"] += 1
                continue
            stats["matched_rows"] += 1
            metric = r["objective"]
            records.append({
                "run": run_name,
                "shape": r["shape"],
                "seed": int(r["seed"]),
                "metric": metric,
                "energy": float(r[metric]),
                "feasible": r["feasible"] == "True",
                "method": f"ref:{r['init']}",
                "solver": "adam",
                "pool": int(r["pool"]),
                "steps": int(r["steps"]),
                "stage": "REF",
                "iterations": int(r["iterations"]),
            })
    return records, stats


def _recompute_thresholds(
    curve_rows: list[dict],
    ref_map: dict[tuple[str, int, str], float],
    factors: tuple[float, ...] = (2.0, 1.5, 1.1),
) -> list[dict]:
    """Recompute censored first-hit iterations from curves.csv against an arbitrary ref_map."""
    # Group by (shape, seed, method, pool, steps, solver)
    grouped: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for r in curve_rows:
        if r.get("layout", "none") != "none":
            continue
        stage = r["stage"]
        if stage == "S0":
            continue
        key_base = (r["shape"], int(r["seed"]), r["method"], int(r["pool"]), int(r["steps"]))
        if stage == "S1":
            grouped[(*key_base, "__S1__")][0] = r
        elif stage == "S3":
            grouped[(*key_base, r["solver"])][int(r["iterations"])] = r

    out: list[dict] = []
    for key, by_it in sorted(grouped.items()):
        shape, seed, method, pool, steps, solver = key
        if solver == "__S1__":
            continue
        s1_row = grouped.get((shape, seed, method, pool, steps, "__S1__"), {}).get(0)
        checkpoints = {}
        if s1_row is not None:
            checkpoints[0] = s1_row
        checkpoints.update(by_it)
        horizon = HORIZON[solver]
        sorted_its = sorted(checkpoints)
        for metric in METRICS:
            if (shape, seed, metric) not in ref_map:
                continue
            r_val = float(ref_map[(shape, seed, metric)])
            for factor in factors:
                hit_it = horizon
                event = False
                limit = factor * r_val
                for it in sorted_its:
                    if float(checkpoints[it][metric]) <= limit:
                        hit_it = it
                        event = True
                        break
                out.append({
                    "shape": shape,
                    "seed": str(seed),
                    "layout": "none",
                    "method": method,
                    "pool": str(pool),
                    "steps": str(steps),
                    "solver": solver,
                    "metric": metric,
                    "factor": str(factor),
                    "horizon": str(horizon),
                    "iterations": str(hit_it),
                    "event": "True" if event else "False",
                    "R_ref": str(r_val),
                })
    return out


def _density_median_ci(values_by_key: dict[tuple, float]) -> dict:
    units, vals = paired_unit_differences(values_by_key, dict.fromkeys(values_by_key, 0.0))
    ci = ae2.median_ci(vals)
    return {
        "n_units": len(units),
        "n_pairs": len(values_by_key),
        "median": ci["estimate"],
        "ci_lo": ci["lo"],
        "ci_hi": ci["hi"],
        "mean": float(np.mean(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
    }


def _f2b_under_reference(
    panel: str,
    ref_label: str,
    curve_rows: list[dict],
    ref_map: dict[tuple[str, int, str], float],
) -> list[dict]:
    """Compute F2b primary (1.5x) and secondary (2.0x, 1.1x) threshold metrics under ref_map."""
    allowed_shapes_seeds = {(s, sd) for (s, sd, _) in ref_map}
    sub_curves = [r for r in curve_rows if (r["shape"], int(r["seed"])) in allowed_shapes_seeds]
    th_rows = _recompute_thresholds(sub_curves, ref_map, factors=(2.0, 1.5, 1.1))
    out: list[dict] = []

    for factor in (1.5, 2.0, 1.1):
        for metric in METRICS:
            h = ae2.hits(th_rows, 16, metric, factor)
            family_rows = []
            for solver in ("adam", "tsvec", "sun"):
                for net in ae2.NETS:
                    if (solver, net) not in h or (solver, "ray") not in h:
                        continue
                    c = ae2.contrast(
                        ae2.iterations(h[solver, net]),
                        ae2.iterations(h[solver, "ray"]),
                        panel=panel,
                        ref_variant=ref_label,
                        metric=metric,
                        factor=factor,
                        solver=solver,
                        a=net,
                        b="ray",
                    )
                    reach_a = {k: float(v[1]) for k, v in h[solver, net].items()}
                    reach_b = {k: float(v[1]) for k, v in h[solver, "ray"].items()}
                    _, ua = paired_unit_differences(reach_a, dict.fromkeys(reach_a, 0.0))
                    _, ub = paired_unit_differences(reach_b, dict.fromkeys(reach_b, 0.0))
                    c["reached_a_raw"] = float(np.mean([v[1] for v in h[solver, net].values()]))
                    c["reached_b_raw"] = float(np.mean([v[1] for v in h[solver, "ray"].values()]))
                    c["reached_a_unit"] = float(np.mean(ua))
                    c["reached_b_unit"] = float(np.mean(ub))
                    c["fail_a_raw"] = 1.0 - c["reached_a_raw"]
                    c["fail_b_raw"] = 1.0 - c["reached_b_raw"]
                    # Also report tsp_fill reached rate on the same cells
                    if (solver, "tsp_fill") in h:
                        c["reached_tsp_raw"] = float(np.mean([v[1] for v in h[solver, "tsp_fill"].values()]))
                        c_tsp = ae2.contrast(
                            ae2.iterations(h[solver, net]),
                            ae2.iterations(h[solver, "tsp_fill"]),
                        )
                        c["diff_vs_tsp_med"] = c_tsp["median_diff"]
                        c["diff_vs_tsp_mean"] = c_tsp["mean_diff"]
                        c["p_vs_tsp"] = c_tsp["p"]
                    else:
                        c["reached_tsp_raw"] = ""
                        c["diff_vs_tsp_med"] = ""
                        c["diff_vs_tsp_mean"] = ""
                        c["p_vs_tsp"] = ""
                    family_rows.append(c)
            if family_rows:
                hl = holm([r["p"] for r in family_rows])
                for r, pa, rj in zip(family_rows, hl["p_adj"], hl["reject"]):
                    r["p_holm"] = float(pa)
                    r["reject_holm"] = bool(rj)
                out.extend(family_rows)
    return out


def _gap_under_reference(
    panel: str,
    ref_label: str,
    curve_rows: list[dict],
    ref_map: dict[tuple[str, int, str], float],
) -> list[dict]:
    """Compute density-weighted E/R* medians and cross-method invariance checks."""
    allowed = {(s, sd) for (s, sd, _) in ref_map}
    by_cell: dict[tuple, dict[tuple, float]] = defaultdict(dict)
    for r in curve_rows:
        if r.get("layout", "none") != "none":
            continue
        shape, seed = r["shape"], int(r["seed"])
        if (shape, seed) not in allowed:
            continue
        stage, solver, it, pool, method = r["stage"], r["solver"], int(r["iterations"]), int(r["pool"]), r["method"]
        if stage == "S1" and it == 0 and pool in (1, 16):
            for metric in METRICS:
                val = math.log(float(r[metric]) / ref_map[(shape, seed, metric)])
                by_cell[(metric, pool, "none", 0, method)][(density(shape), shape, seed)] = val
        elif stage == "S3" and solver == "adam" and it in (25, 100, 1000) and pool == 16:
            for metric in METRICS:
                val = math.log(float(r[metric]) / ref_map[(shape, seed, metric)])
                by_cell[(metric, pool, "adam", it, method)][(density(shape), shape, seed)] = val

    out: list[dict] = []
    for (metric, pool, solver, it, method), vals in sorted(by_cell.items()):
        if method not in ("dit630", "unet630", "old500", "selfsup", "tsp_fill", "ray"):
            continue
        st = _density_median_ci(vals)
        out.append({
            "panel": panel,
            "ref_variant": ref_label,
            "metric": metric,
            "pool": pool,
            "solver": solver,
            "iterations": it,
            "method": method,
            "n_units": st["n_units"],
            "n_pairs": st["n_pairs"],
            "median_E_over_R": math.exp(st["median"]),
            "ci_lo": math.exp(st["ci_lo"]),
            "ci_hi": math.exp(st["ci_hi"]),
        })
    return out


def analyze_all(runs_root: pathlib.Path = RUNS, out_dir: pathlib.Path = DEFAULT_OUT) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    hull_per_cell: list[dict] = []
    hull_summary: list[dict] = []
    winner_comp: list[dict] = []
    beating_by_arm: list[dict] = []
    threshold_sens: list[dict] = []
    gap_sens: list[dict] = []
    diagnostics: dict = {"panels": {}}

    for panel, spec in PANEL_SPECS.items():
        ref_dir = runs_root / spec["frozen_ref"]
        frozen, starts, ref_meta = _load_frozen_reference(ref_dir)
        main_curves = _read_csv(runs_root / spec["main_curves"] / "curves.csv")

        # Verify against main_curves/thresholds.csv on R_frozen
        orig_th = _read_csv(runs_root / spec["main_curves"] / "thresholds.csv")
        recomp_th = _recompute_thresholds(main_curves, frozen)
        orig_idx = {
            (r["shape"], r["seed"], r["method"], r["pool"], r["steps"], r["solver"], r["metric"], float(r["factor"])):
            (int(r["iterations"]), r["event"] == "True")
            for r in orig_th if r.get("layout", "none") == "none"
        }
        recomp_idx = {
            (r["shape"], r["seed"], r["method"], r["pool"], r["steps"], r["solver"], r["metric"], float(r["factor"])):
            (int(r["iterations"]), r["event"] == "True")
            for r in recomp_th
        }
        mismatches = sum(1 for k, v in orig_idx.items() if recomp_idx.get(k) != v)
        if mismatches != 0 or len(orig_idx) != len(recomp_idx):
            raise RuntimeError(
                f"Threshold recomputation mismatch on {panel}: mismatches={mismatches}, "
                f"orig={len(orig_idx)}, recomp={len(recomp_idx)}"
            )

        # Gather all records from standard and extra runs
        std_records: list[dict] = []
        extra_records: list[dict] = []
        run_stats = []
        for rn in spec["standard_runs"]:
            recs, st = _iter_run_candidates(rn, runs_root, starts)
            std_records.extend(recs)
            run_stats.append(st)
        for rn in spec["extra_runs"]:
            recs, st = _iter_run_candidates(rn, runs_root, starts)
            extra_records.extend(recs)
            run_stats.append(st)

        # Group by (shape, seed, metric)
        std_by_cell: dict[tuple, list[dict]] = defaultdict(list)
        all_by_cell: dict[tuple, list[dict]] = defaultdict(list)
        for rec in std_records:
            key = (rec["shape"], rec["seed"], rec["metric"])
            std_by_cell[key].append(rec)
            all_by_cell[key].append(rec)
        for rec in extra_records:
            key = (rec["shape"], rec["seed"], rec["metric"])
            all_by_cell[key].append(rec)

        # Check infeasible beaters across all records
        infeasible_beaters = [
            rec for rec in (std_records + extra_records)
            if (not rec["feasible"]) and rec["energy"] < frozen[(rec["shape"], rec["seed"], rec["metric"])]
        ]

        # Build hulls (strictly feasible candidates, plus R_frozen which is 100% feasible)
        hull_std_map: dict[tuple[str, int, str], float] = {}
        hull_all_map: dict[tuple[str, int, str], float] = {}
        frozen_init_counts: dict[str, Counter] = {m: Counter() for m in METRICS}
        hull_std_winner_counts: dict[str, Counter] = {m: Counter() for m in METRICS}
        hull_all_winner_counts: dict[str, Counter] = {m: Counter() for m in METRICS}
        arm_beats: dict[tuple, list[float]] = defaultdict(list)
        arm_totals: Counter = Counter()

        # Cross-check against main_curves/extended_reference.csv
        main_ext = _read_csv(runs_root / spec["main_curves"] / "extended_reference.csv")
        main_ext_map = {
            (r["shape"], int(r["seed"]), r["metric"]): float(r["R_extended"])
            for r in main_ext if r.get("layout", "none") == "none"
        }
        ext_violations = 0

        for (shape, seed, metric), r_fr in sorted(frozen.items()):
            frozen_init_counts[metric][ref_meta[(shape, seed, metric)]["init"]] += 1

            std_feas = [r for r in std_by_cell[(shape, seed, metric)] if r["feasible"]]
            all_feas = [r for r in all_by_cell[(shape, seed, metric)] if r["feasible"]]

            best_std = min(std_feas, key=lambda r: r["energy"])
            best_all = min(all_feas, key=lambda r: r["energy"])

            r_std = min(r_fr, best_std["energy"])
            r_all = min(r_fr, best_all["energy"])
            hull_std_map[(shape, seed, metric)] = r_std
            hull_all_map[(shape, seed, metric)] = r_all

            # Check monotonicity vs main_curves/extended_reference.csv (tolerance for any infeasible row)
            if (shape, seed, metric) in main_ext_map and r_std > main_ext_map[(shape, seed, metric)] + 1e-12:
                ext_violations += 1

            std_beaters = [r for r in std_feas if r["energy"] < r_fr - 1e-15]
            all_beaters = [r for r in all_feas if r["energy"] < r_fr - 1e-15]

            std_winner_tag = (
                f"{best_std['run']}|{best_std['method']}|{best_std['solver']}|k{best_std['iterations']}"
                if best_std["energy"] < r_fr - 1e-15
                else f"frozen:{ref_meta[(shape, seed, metric)]['init']}"
            )
            all_winner_tag = (
                f"{best_all['run']}|{best_all['method']}|{best_all['solver']}|k{best_all['iterations']}"
                if best_all["energy"] < r_fr - 1e-15
                else f"frozen:{ref_meta[(shape, seed, metric)]['init']}"
            )
            hull_std_winner_counts[metric][std_winner_tag] += 1
            hull_all_winner_counts[metric][all_winner_tag] += 1

            # Track per-arm beating (using each arm's best feasible checkpoint per cell)
            by_arm: dict[tuple, float] = {}
            for r in all_feas:
                if r["stage"] == "REF" and r["run"] == spec["frozen_ref"]:
                    continue
                akey = (panel, metric, r["run"], r["method"], r["solver"], r["pool"])
                if akey not in by_arm or r["energy"] < by_arm[akey]:
                    by_arm[akey] = r["energy"]
            for akey, best_e in by_arm.items():
                arm_totals[akey] += 1
                if best_e < r_fr - 1e-15:
                    arm_beats[akey].append(best_e / r_fr)

            hull_per_cell.append({
                "panel": panel,
                "density": density(shape),
                "shape": shape,
                "seed": seed,
                "metric": metric,
                "R_frozen": r_fr,
                "R_frozen_init": ref_meta[(shape, seed, metric)]["init"],
                "R_hull_standard": r_std,
                "R_hull_all": r_all,
                "ratio_std": r_std / r_fr,
                "ratio_all": r_all / r_fr,
                "beaten_std": r_std < r_fr - 1e-15,
                "beaten_all": r_all < r_fr - 1e-15,
                "std_best_source": std_winner_tag,
                "all_best_source": all_winner_tag,
                "n_runs_beating_std": len({r["run"] for r in std_beaters}),
                "n_rows_beating_std": len(std_beaters),
                "n_runs_beating_all": len({r["run"] for r in all_beaters}),
            })

        # Panel-level hull summary (density-weighted)
        for metric in METRICS:
            for scope, ratio_col, beaten_col in (
                ("standard_runs", "ratio_std", "beaten_std"),
                ("all_runs_incl_6000", "ratio_all", "beaten_all"),
            ):
                rows_m = [r for r in hull_per_cell if r["panel"] == panel and r["metric"] == metric]
                log_r = {(r["density"], r["shape"], r["seed"]): math.log(r[ratio_col]) for r in rows_m}
                st = _density_median_ci(log_r)
                n_beaten = sum(1 for r in rows_m if r[beaten_col])
                min_ratio = min(r[ratio_col] for r in rows_m)
                beaten_ratios = [r[ratio_col] for r in rows_m if r[beaten_col]]
                hull_summary.append({
                    "panel": panel,
                    "metric": metric,
                    "scope": scope,
                    "n_units": st["n_units"],
                    "n_cells": len(rows_m),
                    "n_beaten": n_beaten,
                    "share_beaten": n_beaten / len(rows_m),
                    "median_ratio": math.exp(st["median"]),
                    "ci_lo": math.exp(st["ci_lo"]),
                    "ci_hi": math.exp(st["ci_hi"]),
                    "mean_ratio_geom": math.exp(st["mean"]),
                    "median_ratio_among_beaten": float(np.median(beaten_ratios)) if beaten_ratios else 1.0,
                    "min_ratio": min_ratio,
                    "max_drop_pct": (1.0 - min_ratio) * 100.0,
                })

            for init_name, cnt in sorted(frozen_init_counts[metric].items()):
                winner_comp.append({
                    "panel": panel, "metric": metric, "table": "R_frozen_init",
                    "winner": init_name, "count": cnt, "share": cnt / 75.0,
                })
            for tag, cnt in hull_std_winner_counts[metric].most_common():
                winner_comp.append({
                    "panel": panel, "metric": metric, "table": "R_hull_standard",
                    "winner": tag, "count": cnt, "share": cnt / 75.0,
                })
            for tag, cnt in hull_all_winner_counts[metric].most_common():
                winner_comp.append({
                    "panel": panel, "metric": metric, "table": "R_hull_all",
                    "winner": tag, "count": cnt, "share": cnt / 75.0,
                })

        for akey, tot in sorted(arm_totals.items()):
            if akey[0] != panel:
                continue
            beats = arm_beats.get(akey, [])
            if not beats:
                continue
            _, metric, rn, meth, solv, pool = akey
            beating_by_arm.append({
                "panel": panel,
                "metric": metric,
                "run": rn,
                "method": meth,
                "solver": solv,
                "pool": pool,
                "n_cells": tot,
                "n_beating_frozen": len(beats),
                "share_beating": len(beats) / tot,
                "median_ratio_when_beating": float(np.median(beats)),
                "min_ratio": float(min(beats)),
            })

        # Threshold & gap sensitivity under alternative references
        ref_variants: list[tuple[str, dict]] = [
            ("R_frozen_16x3000", frozen),
            ("R_hull_standard", hull_std_map),
        ]
        if spec["extra_runs"]:
            ref_variants.append(("R_hull_all", hull_all_map))
        if spec["ref_1000"] and (runs_root / spec["ref_1000"]).exists():
            ref_1000, _, _ = _load_frozen_reference(runs_root / spec["ref_1000"])
            ref_variants.append(("R_1000_8x1000", ref_1000))
        if spec["drift_6000"] and (runs_root / spec["drift_6000"]).exists():
            ref_6000, _, _ = _load_frozen_reference(runs_root / spec["drift_6000"])
            stab_keys = set(ref_6000.keys())
            ref_frozen_stab = {k: frozen[k] for k in stab_keys}
            ref_variants.append(("R_frozen_stab5", ref_frozen_stab))
            ref_variants.append(("R_6000_stab5", ref_6000))

        for label, rmap in ref_variants:
            threshold_sens.extend(_f2b_under_reference(panel, label, main_curves, rmap))
            gap_sens.extend(_gap_under_reference(panel, label, main_curves, rmap))

        # Check strict invariance of cross-method log-ratios under R_frozen vs R_hull_standard
        cur_main = ae2.Curves(main_curves)
        max_invariance_err = 0.0
        for m in METRICS:
            for a, b in (("dit630", "tsp_fill"), ("dit630", "ray")):
                for it in (0, 25, 100, 1000):
                    st_a = cur_main.state(a, 16, "adam", it)
                    st_b = cur_main.state(b, 16, "adam", it)
                    for uk in st_a:
                        shape, seed = uk[1], uk[2]
                        d_fr = math.log(float(st_a[uk][m]) / frozen[(shape, seed, m)]) - math.log(float(st_b[uk][m]) / frozen[(shape, seed, m)])
                        d_hu = math.log(float(st_a[uk][m]) / hull_std_map[(shape, seed, m)]) - math.log(float(st_b[uk][m]) / hull_std_map[(shape, seed, m)])
                        max_invariance_err = max(max_invariance_err, abs(d_fr - d_hu))

        diagnostics["panels"][panel] = {
            "n_cells": len(starts),
            "threshold_recomp_mismatches": mismatches,
            "infeasible_beaters_count": len(infeasible_beaters),
            "infeasible_beaters_sample": infeasible_beaters[:5],
            "ext_monotonicity_violations": ext_violations,
            "max_cross_method_ratio_invariance_err": max_invariance_err,
            "run_stats": run_stats,
        }

    # Sort beating_by_arm by share descending
    beating_by_arm.sort(key=lambda r: (r["panel"], r["metric"], -r["n_beating_frozen"], r["min_ratio"]))

    _write_csv(out_dir / "hull_per_cell.csv", hull_per_cell)
    _write_csv(out_dir / "hull_summary.csv", hull_summary)
    _write_csv(out_dir / "ref_winner_composition.csv", winner_comp)
    _write_csv(out_dir / "beating_by_arm.csv", beating_by_arm)
    _write_csv(out_dir / "threshold_sensitivity.csv", threshold_sens)
    _write_csv(out_dir / "gap_sensitivity.csv", gap_sens)
    (out_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")

    _plot_summary(out_dir, hull_per_cell, winner_comp, threshold_sens, gap_sens)
    return diagnostics


def _style_ax(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(True, alpha=0.2, color="#888888", linestyle="-", linewidth=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cccccc")
    ax.tick_params(colors="#555555", labelsize=8.5)
    ax.title.set_color("#1A1A2E")
    ax.xaxis.label.set_color("#1A1A2E")
    ax.yaxis.label.set_color("#1A1A2E")


def _plot_summary(
    out_dir: pathlib.Path,
    hull_per_cell: list[dict],
    winner_comp: list[dict],
    threshold_sens: list[dict],
    gap_sens: list[dict],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4), facecolor="white")

    # Panel A: Distribution of R_hull_standard / R_frozen across 75 cells per panel & metric
    ax = axes[0, 0]
    _style_ax(ax)
    labels = ["VAL\nE_arclen", "VAL\nE_param", "CONF25\nE_arclen", "CONF25\nE_param"]
    groups = [
        [r["ratio_std"] for r in hull_per_cell if r["panel"] == p and r["metric"] == m]
        for p in ("VAL", "CONF25") for m in ("E_arclen", "E_param")
    ]
    colors = ["#1565C0", "#42A5F5", "#00C853", "#66BB6A"]
    bp = ax.boxplot(groups, tick_labels=labels, patch_artist=True, widths=0.5,
                    medianprops=dict(color="#1A1A2E", lw=2.0),
                    flierprops=dict(marker="o", markersize=3.5, alpha=0.5, markeredgecolor="#444444"))
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    ax.axhline(1.0, color="#444444", ls="--", lw=1.0, alpha=0.7)
    for i, g in enumerate(groups, 1):
        n_beat = sum(1 for x in g if x < 1.0 - 1e-12)
        ax.text(i, 1.015, f"{n_beat}/75", ha="center", va="bottom", fontsize=8, color="#1A1A2E")
    ax.set_ylim(0.20, 1.08)
    ax.set_ylabel("R_hull_standard / R_frozen")
    ax.set_title("A. Global Standard Hull vs. Frozen 16x3000 Reference", fontsize=10, fontweight="bold")

    # Panel B: Which restart family wins R_frozen (16x3000) vs uniform restart share (4/16, 8/16, 4/16)
    ax = axes[0, 1]
    _style_ax(ax)
    inits = ["dit630", "ray", "rw"]
    expected = {"dit630": 4 / 16, "ray": 8 / 16, "rw": 4 / 16}
    x = np.arange(len(inits))
    width = 0.19
    combos = [("VAL", "E_arclen", "#1565C0"), ("VAL", "E_param", "#64B5F6"),
              ("CONF25", "E_arclen", "#00C853"), ("CONF25", "E_param", "#81C784")]
    for idx, (p, m, col) in enumerate(combos):
        shares = []
        for ini in inits:
            hit = [r["share"] for r in winner_comp
                   if r["panel"] == p and r["metric"] == m and r["table"] == "R_frozen_init" and r["winner"] == ini]
            shares.append(hit[0] if hit else 0.0)
        ax.bar(x + (idx - 1.5) * width, shares, width=width, color=col, alpha=0.85, label=f"{p} {m}")
    for i, ini in enumerate(inits):
        ax.hlines(expected[ini], i - 0.42, i + 0.42, colors="#D32F2F", linestyles="--", lw=1.5,
                  label="Restart allocation share" if i == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels(["dit630\n(4/16 restarts)", "ray\n(8/16 restarts)", "rw\n(4/16 restarts)"])
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Fraction of 75 Cells Won")
    ax.set_title("B. R_frozen Winner Composition vs. Restart Budget", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2)

    # Panel C: F2b Adam 1.5x and 2.0x hit rates across reference definitions (CONF25 & VAL)
    ax = axes[1, 0]
    _style_ax(ax)
    ref_order = [
        ("VAL", "R_1000_8x1000", "VAL\n8x1000"),
        ("VAL", "R_frozen_16x3000", "VAL\nFrozen"),
        ("VAL", "R_hull_standard", "VAL\nHull std"),
        ("VAL", "R_6000_stab5", "VAL5\n8x6000"),
        ("CONF25", "R_frozen_16x3000", "CONF25\nFrozen"),
        ("CONF25", "R_hull_standard", "CONF25\nHull std"),
    ]
    x = np.arange(len(ref_order))
    w = 0.25
    series = [
        ("dit630 (1.5x)", "dit630", 1.5, "reached_a_raw", "#00C853"),
        ("tsp_fill (1.5x)", "dit630", 1.5, "reached_tsp_raw", "#1565C0"),
        ("ray (1.5x)", "dit630", 1.5, "reached_b_raw", "#757575"),
    ]
    for idx, (lab, arm, fac, col_name, col) in enumerate(series):
        vals = []
        for p, rv, _ in ref_order:
            hits = [r[col_name] for r in threshold_sens
                    if r["panel"] == p and r["ref_variant"] == rv and r["metric"] == "E_arclen"
                    and r["solver"] == "adam" and float(r["factor"]) == fac and r["a"] == arm]
            vals.append(float(hits[0]) if hits and hits[0] != "" else np.nan)
        ax.bar(x + (idx - 1) * w, vals, width=w, color=col, alpha=0.85, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([r[2] for r in ref_order], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Hit Rate <= 1.5x R* (Adam N=16, <=1000 it)")
    ax.set_title("C. Reference Sensitivity of F2b Threshold Hit Rates", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    # Panel D: E_arclen / R* gap shift (R_1000 vs R_frozen vs R_hull vs R_6000) for dit630 & tsp_fill
    ax = axes[1, 1]
    _style_ax(ax)
    budgets = [0, 25, 100, 1000]
    x = np.arange(len(budgets))
    plot_specs = [
        ("VAL", "R_1000_8x1000", "dit630", "VAL dit630 / R_1000", "#1565C0", "--", "s"),
        ("VAL", "R_frozen_16x3000", "dit630", "VAL dit630 / R_frozen", "#00C853", "-", "o"),
        ("VAL", "R_hull_standard", "dit630", "VAL dit630 / R_hull", "#2E7D32", ":", "^"),
        ("CONF25", "R_frozen_16x3000", "dit630", "CONF25 dit630 / R_frozen", "#FF6F00", "-", "D"),
        ("CONF25", "R_hull_standard", "dit630", "CONF25 dit630 / R_hull", "#E65100", ":", "v"),
    ]
    for p, rv, meth, lab, col, ls, mk in plot_specs:
        ys = []
        for it in budgets:
            solv = "none" if it == 0 else "adam"
            hit = [r["median_E_over_R"] for r in gap_sens
                   if r["panel"] == p and r["ref_variant"] == rv and r["metric"] == "E_arclen"
                   and r["pool"] == 16 and r["solver"] == solv and r["iterations"] == it and r["method"] == meth]
            ys.append(hit[0] if hit else np.nan)
        ax.plot(x, ys, color=col, ls=ls, marker=mk, lw=1.8, markersize=5.5, label=lab)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["Raw S1\n(K=0)", "Adam\nK=25", "Adam\nK=100", "Adam\nK=1000"])
    ax.set_ylabel("Median E_arclen / R* (log scale, N=16)")
    ax.set_title("D. Absolute E/R* Gap Shift Across Reference Definitions", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    fig.suptitle("Plan P9 Reference Hull Synthesis and RQ2 Threshold Sensitivity",
                 fontsize=12, fontweight="bold", color="#1A1A2E", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_dir / "fig_reference_hull_sensitivity.png", dpi=180, facecolor="white")
    plt.close(fig)


def parse_args(argv: list[str] | None = None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs_root", type=pathlib.Path, default=RUNS)
    p.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    diag = analyze_all(runs_root=a.runs_root, out_dir=a.out)
    print(json.dumps(diag, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
