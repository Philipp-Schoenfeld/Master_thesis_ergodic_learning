"""Read-only paired audit of RQ3 claims C21, C22, C23, C24, and C27.

Closes the final remaining archive claims in the RQ3 audit (bringing C1-C30 to
100% direct raw-data verification; C31 is outside RQ1-RQ3). Reuses the shared
research library (``ro_db``, ``stats``, ``belief_metrics``,
``replay_belief_metrics``, ``audit_open_claims``) strictly read-only without
modifying any archived DB, CSV, or locked runner.

Run from the repository root:

    CUDA_VISIBLE_DEVICES=-1 PYTORCH_NVML_BASED_CUDA_CHECK=1 \\
        .venv/Scripts/python.exe -m thesis_architecture.research_2026_12.rq3.audit_c21_c27 \\
        --out Kontext/2026-12-19_autonome_forschung/rq3_c21_c27
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from .. import belief_metrics as bm
from .. import stats
from ..replay_belief_metrics import decode_grid, resample_bilinear
from ..ro_db import ro_connect
from .audit_open_claims import apply_holm_by_family, paired_contrast, write_csv

DEFAULT_SOLVER_INIT_DIR = Path("thesis_architecture/solver_init_study/results/main")
DEFAULT_SMOOTH_R1 = Path(
    "thesis_architecture/evaluation_full_matrix/results/smoothness_comparison_20261009/summary.csv"
)
DEFAULT_SMOOTH_V6 = Path(
    "thesis_architecture/evaluation_full_matrix/results/smoothness_comparison_v6_20261012/summary.csv"
)
DEFAULT_SMOOTH_V6CONT2 = Path(
    "thesis_architecture/evaluation_full_matrix/results/smoothness_comparison_v6cont2_20261012/summary.csv"
)
DEFAULT_HARD_OBS = Path(
    "thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/"
    "phase1_init_sensitivity_local_gpu_arclen/hard_obstacles.csv"
)
DEFAULT_HARD_OBS_V2 = Path(
    "thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/"
    "phase1_init_sensitivity_v2/hard_obstacles.csv"
)
DEFAULT_DICE6_DB = Path(
    "transfer/15_12_26/unpacked/2026-12-15_intermediate_dbs/"
    "evaluation_full_matrix/plots/exploration_comparison_obstacles_dice6_r0.08/"
    "exploration_comparison_obstacles_dice6_r0.08.db"
)
DEFAULT_OUT = Path("Kontext/2026-12-19_autonome_forschung/rq3_c21_c27")

SOLVER_ORDER = (
    "fourier_gd", "fourier_gn", "kernel_erg", "mmd", "ce",
    "svgd", "tsvec", "sun_stein", "sun_sinkhorn",
)
GROUP_ORDER = ("literature", "generic", "informed", "extreme")
FAIL_MARGIN = 0.1


def eta_squared_groups(values: np.ndarray, groups: list[str]) -> float:
    """One-way ANOVA share of variance between ``groups`` (matches analyze_study.eta_squared)."""
    x = np.asarray(values, dtype=np.float64)
    if x.size < 3 or float(np.nanvar(x)) == 0.0:
        return float("nan")
    m = float(np.nanmean(x))
    ss_tot = float(np.nansum((x - m) ** 2))
    by_g: dict[str, list[float]] = defaultdict(list)
    for v, g in zip(x, groups):
        by_g[g].append(float(v))
    ss_b = sum(len(vs) * (float(np.nanmean(vs)) - m) ** 2 for vs in by_g.values())
    return float(ss_b / ss_tot)


def _target_floors(targets: list[str]) -> dict[str, float]:
    """Compute exact i.i.d. finite-sample Hellinger floors using solver_init_study."""
    from ...solver_init_study import metrics as sim_metrics
    from ...solver_init_study import targets as sim_targets

    return {t: float(sim_metrics.TargetCtx(sim_targets.get(t)).floor()["hel"]) for t in sorted(set(targets))}


def audit_c21_c22(
    study_dir: Path,
    *,
    n_boot: int = 10_000,
    verify_trace: bool = True,
) -> tuple[list[dict], list[dict], list[dict], list[dict], dict]:
    """Audit C21 (init variance share & fail rates) and C22 (censored vs uncensored time to eps)."""
    rows_path = study_dir / "rows_all.csv"
    w3_runs_path = study_dir / "analysis" / "tables" / "w3_time_to_epsilon_runs.csv"
    w1_ref_path = study_dir / "analysis" / "tables" / "w1_effect_summary.csv"
    w1_grp_ref_path = study_dir / "analysis" / "tables" / "w1_fail_rate_by_group.csv"
    w3_ref_path = study_dir / "analysis" / "tables" / "w3_time_to_epsilon.csv"
    trace_path = study_dir / "trace_all.csv"

    w1_rows: list[dict] = []
    with open(rows_path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["exp"] == "W1" and r["role"] in ("single", "best") and r["hp_tag"] == "":
                w1_rows.append(r)

    targets = sorted({r["target"] for r in w1_rows})
    floors = _target_floors(targets)

    # Group W1 runs by (solver, target) and (solver, target, init)
    by_st: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_sti: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    by_sg_t: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    final_ok_map: dict[tuple[str, str, str, int], bool] = {}

    for r in w1_rows:
        s = r["solver"]
        t = r["target"]
        ini = r["init"]
        grp = r["init_group"]
        seed = int(float(r["seed"]))
        hel = float(r["hellinger"])
        erg = float(r["erg_k10"])
        init_hel = float(r["init_hel"])
        fail = hel > floors[t] + FAIL_MARGIN
        rec = {
            "solver": s,
            "target": t,
            "init": ini,
            "group": grp,
            "seed": seed,
            "hel": hel,
            "log_erg": math.log10(max(erg, 1e-6)),
            "erg": erg,
            "init_hel": init_hel,
            "fail": float(fail),
        }
        by_st[(s, t)].append(rec)
        by_sti[(s, t, ini)].append(rec)
        by_sg_t[(s, grp, t)].append(float(fail))
        final_ok_map[(s, t, ini, seed)] = not fail

    solvers = [s for s in SOLVER_ORDER if any(k[0] == s for k in by_st)]

    # Per-(solver, target) metrics
    per_st: dict[str, list[dict]] = defaultdict(list)
    for s in solvers:
        for t in targets:
            recs = by_st[(s, t)]
            hels = np.array([x["hel"] for x in recs], dtype=np.float64)
            log_ergs = np.array([x["log_erg"] for x in recs], dtype=np.float64)
            init_hels = np.array([x["init_hel"] for x in recs], dtype=np.float64)
            inits = [x["init"] for x in recs]
            eta_h = eta_squared_groups(hels, inits)
            eta_e = eta_squared_groups(log_ergs, inits)

            init_med_h = {}
            init_med_e = {}
            for ini in sorted(set(inits)):
                sub = by_sti[(s, t, ini)]
                init_med_h[ini] = float(np.median([x["hel"] for x in sub]))
                init_med_e[ini] = float(np.median([x["erg"] for x in sub]))
            wb_h = max(init_med_h.values()) / min(init_med_h.values())
            wb_e = max(init_med_e.values()) / min(init_med_e.values())
            rho = float(spearmanr(init_hels, hels).statistic)
            fail_rate = float(np.mean([x["fail"] for x in recs]))
            per_st[s].append({
                "target": t,
                "eta2_hel": eta_h,
                "eta2_logerg": eta_e,
                "worst_best_hel": wb_h,
                "worst_best_erg": wb_e,
                "spearman": rho,
                "fail_rate": fail_rate,
            })

    # Reference cross-check against w1_effect_summary.csv
    ref_w1 = {}
    if w1_ref_path.exists():
        with open(w1_ref_path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                ref_w1[r["solver"]] = {k: float(v) for k, v in r.items() if k != "solver" and v != ""}

    c21_summary_rows = []
    max_eta2_diff = 0.0
    max_fail_diff = 0.0
    for s in solvers:
        rows_s = per_st[s]
        t_labels = [x["target"] for x in rows_s]
        eh = np.array([x["eta2_hel"] for x in rows_s], dtype=np.float64)
        ee = np.array([x["eta2_logerg"] for x in rows_s], dtype=np.float64)
        wbh = np.array([x["worst_best_hel"] for x in rows_s], dtype=np.float64)
        wbe = np.array([x["worst_best_erg"] for x in rows_s], dtype=np.float64)
        sp = np.array([x["spearman"] for x in rows_s], dtype=np.float64)
        fr = np.array([x["fail_rate"] for x in rows_s], dtype=np.float64)

        ci_eh = stats.cluster_bootstrap_ci(eh, t_labels, stat=np.median, n_boot=n_boot, seed=0)
        ci_ee = stats.cluster_bootstrap_ci(ee, t_labels, stat=np.median, n_boot=n_boot, seed=1)
        ci_wbh = stats.cluster_bootstrap_ci(wbh, t_labels, stat=np.median, n_boot=n_boot, seed=2)
        ci_fr = stats.cluster_bootstrap_ci(fr, t_labels, stat=np.mean, n_boot=n_boot, seed=3)

        med_eh = float(np.median(eh))
        mean_fr = float(np.mean(fr))
        if s in ref_w1:
            max_eta2_diff = max(max_eta2_diff, abs(med_eh - ref_w1[s]["eta2_hel"]))
            max_fail_diff = max(max_fail_diff, abs(mean_fr - ref_w1[s]["fail_rate"]))

        c21_summary_rows.append({
            "solver": s,
            "n_targets": len(rows_s),
            "n_runs": sum(len(by_st[(s, t)]) for t in targets),
            "eta2_hel_median": med_eh,
            "eta2_hel_ci_lo": float(ci_eh["lo"]),
            "eta2_hel_ci_hi": float(ci_eh["hi"]),
            "eta2_hel_min": float(np.min(eh)),
            "eta2_hel_max": float(np.max(eh)),
            "eta2_logerg_median": float(np.median(ee)),
            "eta2_logerg_ci_lo": float(ci_ee["lo"]),
            "eta2_logerg_ci_hi": float(ci_ee["hi"]),
            "worst_best_hel_median": float(np.median(wbh)),
            "worst_best_hel_ci_lo": float(ci_wbh["lo"]),
            "worst_best_hel_ci_hi": float(ci_wbh["hi"]),
            "worst_best_erg_median": float(np.median(wbe)),
            "spearman_median": float(np.median(sp)),
            "fail_rate_mean": mean_fr,
            "fail_rate_ci_lo": float(ci_fr["lo"]),
            "fail_rate_ci_hi": float(ci_fr["hi"]),
        })

    # Per-(solver, group) fail rates with 8-target CIs
    ref_grp = {}
    if w1_grp_ref_path.exists():
        with open(w1_grp_ref_path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                ref_grp[r["solver"]] = {g: float(r[g]) for g in GROUP_ORDER if r.get(g, "") != ""}

    c21_group_rows = []
    max_grp_fail_diff = 0.0
    for s in solvers:
        for grp in GROUP_ORDER:
            per_t = np.array([float(np.mean(by_sg_t[(s, grp, t)])) for t in targets], dtype=np.float64)
            n_runs_g = sum(len(by_sg_t[(s, grp, t)]) for t in targets)
            n_fail_g = int(round(sum(sum(by_sg_t[(s, grp, t)]) for t in targets)))
            rate = float(n_fail_g / n_runs_g)
            ci = stats.cluster_bootstrap_ci(per_t, targets, stat=np.mean, n_boot=n_boot, seed=4)
            if s in ref_grp and grp in ref_grp[s]:
                max_grp_fail_diff = max(max_grp_fail_diff, abs(rate - ref_grp[s][grp]))
            c21_group_rows.append({
                "solver": s,
                "init_group": grp,
                "n_runs": n_runs_g,
                "n_failed": n_fail_g,
                "fail_rate": rate,
                "ci_lo": float(ci["lo"]),
                "ci_hi": float(ci["hi"]),
                "target_min_fail": float(np.min(per_t)),
                "target_max_fail": float(np.max(per_t)),
            })

    # C22: time to epsilon (success-only vs right-censored at 1000 + sustained check)
    w3_records: list[dict] = []
    with open(w3_runs_path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            reached = r["reached"].strip() == "True"
            it_val = float(r["it"]) if r["it"] != "" else float("nan")
            t_val = float(r["time"]) if r["time"] != "" else float("nan")
            key4 = (r["solver"], r["target"], r["init"], int(float(r["seed"])))
            sustained = bool(reached and final_ok_map.get(key4, False))
            w3_records.append({
                "solver": r["solver"],
                "target": r["target"],
                "init": r["init"],
                "group": r["group"],
                "seed": int(float(r["seed"])),
                "reached": reached,
                "sustained_at_1000": sustained,
                "it": it_val,
                "it_censored": it_val if reached else 1000.0,
                "time": t_val,
            })

    # Optional direct cross-check against trace_all.csv
    trace_mismatches = 0
    trace_checked = 0
    if verify_trace and trace_path.exists():
        first_ok: dict[tuple[str, str, str, int], float] = {}
        seen_keys: set[tuple[str, str, str, int]] = set()
        with open(trace_path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["exp"] != "W1" or r["role"] not in ("single", "best") or r["hp_tag"] != "":
                    continue
                k4 = (r["solver"], r["target"], r["init"], int(float(r["seed"])))
                seen_keys.add(k4)
                it_cur = float(r["it"])
                hel_cur = float(r["hel"])
                if hel_cur <= floors[r["target"]] + FAIL_MARGIN:
                    if k4 not in first_ok or it_cur < first_ok[k4]:
                        first_ok[k4] = it_cur
        for rec in w3_records:
            k4 = (rec["solver"], rec["target"], rec["init"], rec["seed"])
            if k4 in seen_keys:
                trace_checked += 1
                exp_r = k4 in first_ok
                if exp_r != rec["reached"]:
                    trace_mismatches += 1
                elif exp_r and abs(first_ok[k4] - rec["it"]) > 1e-9:
                    trace_mismatches += 1

    # Compare against stored w3_time_to_epsilon.csv
    ref_w3_it: dict[tuple[str, str], float] = {}
    if w3_ref_path.exists():
        with open(w3_ref_path, "r", encoding="utf-8", newline="") as f:
            raw_rows = list(csv.reader(f))
        if len(raw_rows) >= 4:
            metric_hdr = raw_rows[0]
            group_hdr = raw_rows[1]
            for row in raw_rows[3:]:
                if not row or not row[0]:
                    continue
                s = row[0]
                for col_i in range(1, len(row)):
                    if metric_hdr[col_i] == "it_median" and row[col_i] != "":
                        ref_w3_it[(s, group_hdr[col_i])] = float(row[col_i])

    c22_rows = []
    c22_contrasts = []
    max_w3_succ_diff = 0.0
    for s in solvers:
        by_gt: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for rec in w3_records:
            if rec["solver"] == s:
                by_gt[(rec["group"], rec["target"])].append(rec)

        per_group_target_rmit: dict[str, dict[tuple[str], float]] = defaultdict(dict)
        for grp in GROUP_ORDER:
            all_g = [rec for t in targets for rec in by_gt[(grp, t)]]
            r_rate = float(np.mean([x["reached"] for x in all_g]))
            sust_rate = float(np.mean([x["sustained_at_1000"] for x in all_g]))
            succ_its = [x["it"] for x in all_g if x["reached"]]
            med_succ = float(np.median(succ_its)) if succ_its else float("nan")
            cens_its = np.array([x["it_censored"] for x in all_g], dtype=np.float64)
            med_cens = float(np.median(cens_its))
            censored_gt_1000 = r_rate < 0.5

            per_t_rmit = np.array(
                [float(np.mean([x["it_censored"] for x in by_gt[(grp, t)]])) for t in targets],
                dtype=np.float64,
            )
            for t, val in zip(targets, per_t_rmit):
                per_group_target_rmit[grp][(t,)] = float(val)
            ci_rmit = stats.cluster_bootstrap_ci(per_t_rmit, targets, stat=np.mean, n_boot=n_boot, seed=5)
            rmit = float(np.mean(cens_its))

            if (s, grp) in ref_w3_it and np.isfinite(med_succ):
                max_w3_succ_diff = max(max_w3_succ_diff, abs(med_succ - ref_w3_it[(s, grp)]))

            c22_rows.append({
                "solver": s,
                "init_group": grp,
                "n_runs": len(all_g),
                "reached_rate": r_rate,
                "sustained_rate_at_1000": sust_rate,
                "relapse_count": int(sum(1 for x in all_g if x["reached"] and not x["sustained_at_1000"])),
                "it_median_success_only": med_succ,
                "it_median_censored_1000": med_cens,
                "median_censored_exceeds_1000": censored_gt_1000,
                "rmit1000": rmit,
                "rmit1000_ci_lo": float(ci_rmit["lo"]),
                "rmit1000_ci_hi": float(ci_rmit["hi"]),
                "success_only_bias_iters": float(med_cens - med_succ) if np.isfinite(med_succ) else float("nan"),
            })

        # Paired per-target contrasts on RMIT1000: informed vs literature and informed vs extreme
        for ref_g in ("literature", "extreme"):
            c22_contrasts.append(
                paired_contrast(
                    f"c22_rmit1000:{s}:informed_vs_{ref_g}",
                    per_group_target_rmit["informed"],
                    per_group_target_rmit[ref_g],
                    family=f"C22_informed_vs_{ref_g}",
                    n_boot=n_boot,
                    seed=6,
                    better_lower=True,
                )
            )

    apply_holm_by_family(c22_contrasts)
    diag = {
        "n_w1_rows": len(w1_rows),
        "n_w3_runs": len(w3_records),
        "max_eta2_diff_vs_ref": max_eta2_diff,
        "max_fail_diff_vs_ref": max_fail_diff,
        "max_grp_fail_diff_vs_ref": max_grp_fail_diff,
        "max_w3_succ_median_diff_vs_ref": max_w3_succ_diff,
        "trace_checked_runs": trace_checked,
        "trace_mismatches": trace_mismatches,
        "targets": targets,
    }
    return c21_summary_rows, c21_group_rows, c22_rows, c22_contrasts, diag


def _load_smooth_summary(path: Path) -> dict[str, dict[tuple[str], dict[str, float]]]:
    """Load smoothness_comparison summary.csv indexed by variant -> (shape,) -> metrics."""
    out: dict[str, dict[tuple[str], dict[str, float]]] = defaultdict(dict)
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            v = r["variant"]
            shp = r["shape"]
            sm = float(r["smooth_final_mean"])
            ln = float(r["path_len_final_mean"])
            erg = float(r["ergodic_final_mean"])
            out[v][(shp,)] = {
                "smooth": sm,
                "path_len": ln,
                "erg": erg,
                "bend_proxy_L3": sm / (ln ** 3),
                "curv2_proxy_L4": sm / (ln ** 4),
            }
    return out


def _smooth_summary_table(
    dataset: str,
    data: dict[str, dict[tuple[str], dict[str, float]]],
    *,
    n_boot: int = 10_000,
) -> list[dict]:
    rows = []
    for v in sorted(data):
        items = data[v]
        # Raw 25-shape mean (matches historical summary) + 24-unit merged median/CI
        metrics = ("erg", "smooth", "path_len", "bend_proxy_L3", "curv2_proxy_L4")
        rec: dict = {"dataset": dataset, "variant": v, "n_shapes": len(items)}
        # Group A and greek_upper_0 for 24-unit summaries
        by_base: dict[str, list[dict[str, float]]] = defaultdict(list)
        for (shp,), m in items.items():
            base = "A" if shp == "greek_upper_0" else shp
            by_base[base].append(m)
        bases = sorted(by_base)
        rec["n_units"] = len(bases)
        for col in metrics:
            raw_vals = np.array([m[col] for m in items.values()], dtype=np.float64)
            unit_vals = np.array([float(np.mean([x[col] for x in by_base[b]])) for b in bases], dtype=np.float64)
            ci = stats.cluster_bootstrap_ci(unit_vals, bases, stat=np.median, n_boot=n_boot, seed=7)
            rec[f"{col}_mean25"] = float(np.mean(raw_vals))
            rec[f"{col}_median24"] = float(np.median(unit_vals))
            rec[f"{col}_ci_lo"] = float(ci["lo"])
            rec[f"{col}_ci_hi"] = float(ci["hi"])
        rows.append(rec)
    return rows


def audit_c23_c24(
    r1_csv: Path,
    v6_csv: Path,
    v6cont2_csv: Path,
    study_dir: Path,
    *,
    n_boot: int = 10_000,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Audit C23 (Sun FM-Stein + v6/v6cont2 smoothness) and C24 (W5 GN smoothness tradeoff)."""
    r1 = _load_smooth_summary(r1_csv)
    v6 = _load_smooth_summary(v6_csv)
    v6c2 = _load_smooth_summary(v6cont2_csv)

    summary_rows = (
        _smooth_summary_table("r1_20261009_sun600", r1, n_boot=n_boot)
        + _smooth_summary_table("v6_20261012_2000it", v6, n_boot=n_boot)
        + _smooth_summary_table("v6cont2_20261012_cont", v6c2, n_boot=n_boot)
    )

    contrast_rows = []
    # Round 1 paired contrasts (A/greek_upper_0 merged -> 24 densities)
    r1_pairs = [
        ("cfm_svgd", "cfm_only"),
        ("cfm_svgd", "linear_svgd_bspline"),
        ("cfm_svgd", "linear_svgd_raw"),
        ("cfm_svgd", "linear_svgd_raw_smooth"),
        ("cfm_only", "linear_svgd_bspline"),
        ("linear_svgd_raw_smooth", "linear_svgd_raw"),
    ]
    for metric in ("erg", "smooth", "path_len", "bend_proxy_L3", "curv2_proxy_L4"):
        for a_name, b_name in r1_pairs:
            a_map = {k: m[metric] for k, m in r1[a_name].items()}
            b_map = {k: m[metric] for k, m in r1[b_name].items()}
            c = paired_contrast(
                f"r1:{metric}:{a_name}_vs_{b_name}",
                a_map,
                b_map,
                family=f"C23_r1_{metric}",
                merge_a_greek=True,
                n_boot=n_boot,
                seed=8,
                better_lower=True,
            )
            c["ratio_median"] = float(np.median([a_map[k] / b_map[k] for k in sorted(a_map)]))
            contrast_rows.append(c)

    # Round 2 (v6cont2) paired contrasts (B-spline vs Waypoint vs Sun, CFM vs linear)
    v6_pairs = [
        ("cfm_adam_bspline", "cfm_only"),
        ("cfm_adam_bspline", "linear_adam_bspline"),
        ("cfm_bspline_svgd", "cfm_only"),
        ("cfm_bspline_svgd", "linear_bspline_svgd"),
        ("linear_adam_bspline", "linear_adam_waypoint"),
        ("linear_bspline_svgd", "linear_waypoint_svgd"),
        ("linear_sun_jerk", "linear_sun_pointmass"),
        ("cfm_adam_bspline", "linear_sun_pointmass"),
    ]
    for metric in ("erg", "smooth", "path_len", "curv2_proxy_L4"):
        for a_name, b_name in v6_pairs:
            a_map = {k: m[metric] for k, m in v6c2[a_name].items()}
            b_map = {k: m[metric] for k, m in v6c2[b_name].items()}
            c = paired_contrast(
                f"v6cont2:{metric}:{a_name}_vs_{b_name}",
                a_map,
                b_map,
                family=f"C23_v6cont2_{metric}",
                merge_a_greek=True,
                n_boot=n_boot,
                seed=9,
                better_lower=True,
            )
            c["ratio_median"] = float(np.median([a_map[k] / b_map[k] for k in sorted(a_map)]))
            contrast_rows.append(c)

    apply_holm_by_family(contrast_rows)

    # C24: W5 smoothness tradeoff from solver_init_study/results/main/rows_all.csv
    rows_path = study_dir / "rows_all.csv"
    w5_ref_path = study_dir / "analysis" / "tables" / "w5_smoothness.csv"
    by_sow: dict[tuple[str, float, float], list[dict]] = defaultdict(list)
    with open(rows_path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["exp"] != "W5" or r["role"] not in ("single", "best"):
                continue
            parts = dict(kv.split("=", 1) for kv in r["hp_tag"].split(";") if "=" in kv)
            order = float(parts["smooth_order"])
            w_val = float(parts["w_smooth"])
            plen = float(r["path_len"])
            jerk = float(r["jerk_rms"])
            by_sow[(r["solver"], order, w_val)].append({
                "target": r["target"],
                "init": r["init"],
                "hel": float(r["hellinger"]),
                "erg": float(r["erg_k10"]),
                "path_len": plen,
                "jerk_rms": jerk,
                "jerk_phys": jerk / (plen ** 3) if plen > 0 else float("nan"),
            })

    ref_w5: dict[tuple[str, float, float], tuple[float, float]] = {}
    if w5_ref_path.exists():
        with open(w5_ref_path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                ref_w5[(r["solver"], float(r["order"]), float(r["w"]))] = (float(r["hel"]), float(r["jerk"]))

    w5_rows = []
    max_w5_hel_diff = 0.0
    max_w5_jerk_diff = 0.0
    for (s, order, w_val), recs in sorted(by_sow.items()):
        hels = np.array([x["hel"] for x in recs], dtype=np.float64)
        jerks = np.array([x["jerk_rms"] for x in recs], dtype=np.float64)
        jphys = np.array([x["jerk_phys"] for x in recs], dtype=np.float64)
        lens = np.array([x["path_len"] for x in recs], dtype=np.float64)

        by_t: dict[str, list[dict]] = defaultdict(list)
        for x in recs:
            by_t[x["target"]].append(x)
        t_names = sorted(by_t)
        med_hel = float(np.median(hels))
        med_jerk = float(np.median(jerks))
        if (s, order, w_val) in ref_w5:
            rh, rj = ref_w5[(s, order, w_val)]
            max_w5_hel_diff = max(max_w5_hel_diff, abs(med_hel - rh))
            max_w5_jerk_diff = max(max_w5_jerk_diff, abs(med_jerk - rj))

        row = {
            "solver": s,
            "smooth_order": order,
            "w_smooth": w_val,
            "n_runs": len(recs),
            "n_targets": len(t_names),
            "hel_median_all": med_hel,
            "jerk_median_all": med_jerk,
            "jerk_phys_median_all": float(np.median(jphys)),
            "path_len_median_all": float(np.median(lens)),
            "hel_target_min": float(min(np.median([x["hel"] for x in by_t[t]]) for t in t_names)),
            "hel_target_max": float(max(np.median([x["hel"] for x in by_t[t]]) for t in t_names)),
            "jerk_target_min": float(min(np.median([x["jerk_rms"] for x in by_t[t]]) for t in t_names)),
            "jerk_target_max": float(max(np.median([x["jerk_rms"] for x in by_t[t]]) for t in t_names)),
        }
        w5_rows.append(row)

    diag = {
        "r1_n_variants": len(r1),
        "v6_n_variants": len(v6),
        "v6cont2_n_variants": len(v6c2),
        "w5_n_settings": len(w5_rows),
        "max_w5_hel_diff_vs_ref": max_w5_hel_diff,
        "max_w5_jerk_diff_vs_ref": max_w5_jerk_diff,
    }
    return summary_rows, contrast_rows, w5_rows, diag


def audit_c27_hard_obstacles(arclen_csv: Path, v2_csv: Path | None = None) -> tuple[list[dict], dict]:
    """Audit Phase 1.3 hard_obstacles.csv (3 scenarios x 2 solvers x 6 methods)."""
    rows: list[dict] = []
    with open(arclen_csv, "r", encoding="utf-8", newline="") as f:
        raw = list(csv.DictReader(f))

    # Index linear_L35 reference per (scenario, solver)
    ref_l35: dict[tuple[str, str], dict] = {}
    for r in raw:
        if r["method"] == "linear_L35":
            ref_l35[(r["scenario"], r["solver"])] = r

    for r in raw:
        scen = r["scenario"]
        sol = r["solver"]
        ref = ref_l35.get((scen, sol))
        e_feas = float(r["e_arclen_feas_mean"]) if r["e_arclen_feas_mean"] not in ("", "nan") else float("nan")
        e_best = float(r["e_arclen_feas_best"]) if r["e_arclen_feas_best"] not in ("", "nan") else float("nan")
        ref_e = float(ref["e_arclen_feas_mean"]) if ref and ref["e_arclen_feas_mean"] not in ("", "nan") else float("nan")
        ratio = e_feas / ref_e if (np.isfinite(e_feas) and np.isfinite(ref_e) and ref_e > 0) else float("nan")
        rows.append({
            "scenario": scen,
            "solver": sol,
            "beta": float(r["beta"]),
            "method": r["method"],
            "n_iters": int(float(r["n_iters"])),
            "feasible_rate": float(r["feasible_rate"]),
            "wall_cross_rate": float(r["wall_cross_rate"]),
            "e_arclen_feas_mean": e_feas,
            "e_arclen_feas_best": e_best,
            "e_arclen_all_mean": float(r["e_arclen_all_mean"]),
            "max_pen_phys_mean": float(r["max_pen_phys_mean"]),
            "ratio_vs_linear_L35_feas": ratio,
            "init_ms": float(r["init_ms"]),
            "solver_ms": float(r["solver_ms"]),
        })

    v2_n_rows = 0
    if v2_csv is not None and v2_csv.exists():
        with open(v2_csv, "r", encoding="utf-8", newline="") as f:
            v2_n_rows = sum(1 for _ in csv.DictReader(f))

    return rows, {"arclen_rows": len(rows), "v2_rows": v2_n_rows}


def audit_c27_dice6_db(
    db_path: Path,
    *,
    n_boot: int = 10_000,
) -> tuple[list[dict], list[dict], dict]:
    """Read-only paired audit of exploration_comparison_obstacles_dice6_r0.08.db (4 550 runs)."""
    metrics_by_km: dict[tuple[str, str], dict[tuple, dict[str, float]]] = defaultdict(dict)
    max_rmse_diff = 0.0
    n_decoded = 0
    n_missing_mu = 0
    max_pen_any_round = 0.0
    max_in_frac_any_round = 0.0

    with ro_connect(db_path) as con:
        truths: dict[str, np.ndarray] = {}
        for shp, res, blob in con.execute("SELECT shape, res, truth FROM truths"):
            res_i = int(res)
            arr = np.frombuffer(blob, dtype=np.float32).copy().reshape(res_i, res_i).astype(np.float64)
            truths[shp] = arr if res_i == 64 else resample_bilinear(arr, 64)

        # Check obstacle violations across ALL rounds (not just final round)
        pen_row = con.execute(
            "SELECT MAX(obs_pen_max), MAX(obs_in_frac), MAX(seg_obs_pen_max), MAX(seg_obs_len_in_frac) FROM rounds"
        ).fetchone()
        max_pen_any_round = float(pen_row[0] or 0.0)
        max_in_frac_any_round = float(pen_row[1] or 0.0)
        max_seg_pen_any = float(pen_row[2] or 0.0)
        max_seg_in_any = float(pen_row[3] or 0.0)

        # Per-run fallback rate across all 5 rounds
        fb_by_run: dict[int, float] = {}
        for rid, fb in con.execute(
            "SELECT run_id, AVG(COALESCE(obs_fallback, 0.0)) FROM rounds GROUP BY run_id"
        ):
            fb_by_run[int(rid)] = float(fb)

        q = (
            "SELECT r.id, r.kernel, r.method, r.shape, r.variant, r.seed, "
            "rd.E_truth, rd.E_truth_free, rd.belief_rmse, rd.path_len, "
            "rd.swept06, rd.swept06_free, rd.obs_pen_max, rd.obs_in_frac, rd.mu "
            "FROM runs r JOIN rounds rd ON r.id = rd.run_id "
            "WHERE rd.round = r.n_rounds - 1"
        )
        for (
            rid, kern, meth, shp, var, seed,
            e_t, e_tf, rmse_db, plen, sw, swf, pen, infr, mu_blob,
        ) in con.execute(q):
            if mu_blob is None:
                n_missing_mu += 1
                continue
            mu = decode_grid(mu_blob)
            if mu.shape != (64, 64):
                mu = resample_bilinear(mu, 64)
            truth = truths[shp]
            rmse_calc = float(np.sqrt(np.mean((mu - truth) ** 2)))
            max_rmse_diff = max(max_rmse_diff, abs(rmse_calc - float(rmse_db)))
            b_row = bm.belief_row(mu, np.zeros_like(mu), truth)
            n_decoded += 1
            key = (shp, int(var), int(seed))
            metrics_by_km[(kern, meth)][key] = {
                "hellinger": float(b_row["hellinger"]),
                "belief_rmse": float(rmse_db),
                "E_truth": float(e_t),
                "E_truth_free": float(e_tf),
                "path_len": float(plen),
                "swept06": float(sw),
                "swept06_free": float(swf),
                "obs_pen_max": float(pen or 0.0),
                "obs_in_frac": float(infr or 0.0),
                "obs_fallback_mean": fb_by_run.get(int(rid), 0.0),
            }

    # Ranking table (24 merged VAL densities per kernel x method)
    ranking_rows = []
    kernels = sorted({k for k, _ in metrics_by_km})
    for kern in kernels:
        methods = sorted({m for k, m in metrics_by_km if k == kern})
        kern_rows = []
        for meth in methods:
            d = metrics_by_km[(kern, meth)]
            by_base: dict[str, list[dict[str, float]]] = defaultdict(list)
            for (shp, _, _), vals in d.items():
                base = "A" if shp == "greek_upper_0" else shp
                by_base[base].append(vals)
            bases = sorted(by_base)
            rec: dict = {
                "kernel": kern,
                "method": meth,
                "n_runs": len(d),
                "n_units": len(bases),
            }
            for col in ("hellinger", "belief_rmse", "E_truth", "E_truth_free", "path_len", "swept06_free", "obs_fallback_mean"):
                u_vals = np.array([float(np.mean([x[col] for x in by_base[b]])) for b in bases], dtype=np.float64)
                raw_vals = np.array([x[col] for x in d.values()], dtype=np.float64)
                rec[f"mean_{col}"] = float(np.mean(raw_vals))
                rec[f"median_{col}"] = float(np.median(u_vals))
            rec["max_obs_pen"] = float(max(x["obs_pen_max"] for x in d.values()))
            kern_rows.append(rec)
        kern_rows.sort(key=lambda r: r["median_hellinger"])
        for rk, r in enumerate(kern_rows, 1):
            r["rank_hellinger"] = rk
        for rk, r in enumerate(sorted(kern_rows, key=lambda x: x["median_E_truth"]), 1):
            r["rank_E_truth"] = rk
        ranking_rows.extend(kern_rows)

    # Paired contrasts (24 merged densities, Holm per kernel x metric)
    contrast_pairs = [
        ("lm1300", "lintsvec"),
        ("lm1300", "linadam"),
        ("lm1300", "dit630"),
        ("lm1300", "unet630"),
        ("dit630", "lintsvec"),
        ("dit630", "linadam"),
        ("unet630", "lintsvec"),
        ("unet630", "old500"),
        ("old500", "lintsvec"),
        ("selfsup", "dit630"),
        ("dit630", "lawn"),
        ("lm1300", "lawn"),
    ]
    contrast_rows = []
    for kern in kernels:
        for metric in ("hellinger", "belief_rmse", "E_truth", "E_truth_free", "path_len"):
            for a_m, b_m in contrast_pairs:
                if (kern, a_m) not in metrics_by_km or (kern, b_m) not in metrics_by_km:
                    continue
                a_map = {k: v[metric] for k, v in metrics_by_km[(kern, a_m)].items()}
                b_map = {k: v[metric] for k, v in metrics_by_km[(kern, b_m)].items()}
                c = paired_contrast(
                    f"dice6:{kern}:{metric}:{a_m}_vs_{b_m}",
                    a_map,
                    b_map,
                    family=f"C27_dice6_{kern}_{metric}",
                    merge_a_greek=True,
                    n_boot=n_boot,
                    seed=10,
                    better_lower=True,
                )
                c["kernel"] = kern
                c["metric"] = metric
                contrast_rows.append(c)
    apply_holm_by_family(contrast_rows)

    diag = {
        "n_decoded_final_rounds": n_decoded,
        "n_missing_mu": n_missing_mu,
        "max_rmse_diff_vs_db": max_rmse_diff,
        "max_obs_pen_any_round": max_pen_any_round,
        "max_obs_in_frac_any_round": max_in_frac_any_round,
        "max_seg_obs_pen_any_round": max_seg_pen_any,
        "max_seg_obs_in_frac_any_round": max_seg_in_any,
    }
    return ranking_rows, contrast_rows, diag


def make_figure(
    out_path: Path,
    c21_rows: list[dict],
    c22_rows: list[dict],
    c23_summary: list[dict],
    c27_hard: list[dict],
    c27_dice6_rank: list[dict],
) -> None:
    """Create a 2x2 diagnostic figure in CLAUDE.md Visualization Aesthetics."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), facecolor="white")
    plt.subplots_adjust(hspace=0.36, wspace=0.28)

    def _style(ax):
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.2, color="#888888")
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color("#cccccc")
        ax.tick_params(colors="#555555", labelsize=8.5)
        ax.xaxis.label.set_color("#1A1A2E")
        ax.yaxis.label.set_color("#1A1A2E")
        ax.title.set_color("#1A1A2E")

    # Panel (a): C22 success-only median vs right-censored RMIT1000 (extreme & literature vs informed)
    ax = axes[0, 0]
    _style(ax)
    sol_names = [r["solver"] for r in c21_rows]
    y = np.arange(len(sol_names))
    c22_map = {(r["solver"], r["init_group"]): r for r in c22_rows}
    inf_rmit = [c22_map[(s, "informed")]["rmit1000"] for s in sol_names]
    ext_succ = [c22_map[(s, "extreme")]["it_median_success_only"] for s in sol_names]
    ext_rmit = [c22_map[(s, "extreme")]["rmit1000"] for s in sol_names]
    h = 0.26
    ax.barh(y - h, inf_rmit, height=h, color="#00C853", alpha=0.9, label="Informed (RMIT1000)")
    ax.barh(y, [v if np.isfinite(v) else 0.0 for v in ext_succ], height=h, color="#90CAF9", alpha=0.85,
            label="Extreme (success-only median)")
    ax.barh(y + h, ext_rmit, height=h, color="#1565C0", alpha=0.9, label="Extreme (censored RMIT1000)")
    ax.set_yticks(y)
    ax.set_yticklabels(sol_names)
    ax.invert_yaxis()
    ax.set_xlabel("Iterations to epsilon (max budget = 1000)")
    ax.set_title("(a) C22: Censoring Bias in Time-to-Epsilon (7 920 W1 runs)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=True, facecolor="white", edgecolor="#cccccc", loc="lower right")

    # Panel (b): C23 Round 1 length-scaling decomposition (raw smooth vs smooth/L^4)
    ax = axes[0, 1]
    _style(ax)
    r1_rows = [r for r in c23_summary if r["dataset"] == "r1_20261009_sun600"]
    order_r1 = ["cfm_only", "cfm_svgd", "linear_svgd_bspline", "linear_svgd_raw", "linear_svgd_raw_smooth"]
    r1_map = {r["variant"]: r for r in r1_rows}
    base_sm = r1_map["cfm_only"]["smooth_median24"]
    base_c2 = r1_map["cfm_only"]["curv2_proxy_L4_median24"]
    x = np.arange(len(order_r1))
    w = 0.34
    rel_sm = [r1_map[v]["smooth_median24"] / base_sm for v in order_r1]
    rel_c2 = [r1_map[v]["curv2_proxy_L4_median24"] / base_c2 for v in order_r1]
    ax.bar(x - w / 2, rel_sm, width=w, color="#1565C0", alpha=0.9, label="Raw smoothness_energy (scales ~ L^4)")
    ax.bar(x + w / 2, rel_c2, width=w, color="#00C853", alpha=0.9, label="Length-normalised smooth / L^4")
    ax.axhline(1.0, color="#555555", ls="--", lw=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(["cfm_only", "cfm_svgd", "lin_bspl", "lin_raw", "lin_smooth"], rotation=15, ha="right")
    ax.set_ylabel("Ratio vs. cfm_only (24-density median)")
    ax.set_title("(b) C23: Sun FM-Stein Roughness Is Driven by Path Length L", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=True, facecolor="white", edgecolor="#cccccc")

    # Panel (c): C27a Closed obstacle barrier feasibility (Adam vs TSVEC)
    ax = axes[1, 0]
    _style(ax)
    scens = ["narrow_gate", "diagonal_barrier", "u_trap"]
    hmap = {(r["scenario"], r["solver"], r["method"]): r["feasible_rate"] * 100.0 for r in c27_hard}
    x = np.arange(len(scens))
    w = 0.19
    series = [
        ("dit630 (Adam)", "adam", "dit630", "#00C853"),
        ("old500 (Adam)", "adam", "old500", "#2E7D32"),
        ("dit630 (TSVEC b=1)", "tsvec", "dit630", "#FB8C00"),
        ("linear_L35 (Adam)", "adam", "linear_L35", "#1565C0"),
    ]
    for idx, (lbl, sol, meth, col) in enumerate(series):
        vals = [hmap.get((sc, sol, meth), 0.0) for sc in scens]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, alpha=0.9, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(["narrow_gate", "diagonal_barrier", "u_trap"])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Strict feasibility rate (%)")
    ax.set_title("(c) C27a: Closed Barriers — Solver Split & Concave Trap", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=True, facecolor="white", edgecolor="#cccccc", loc="upper right")

    # Panel (d): C27b obstacles_dice6 (AK, 24 merged densities): Hellinger vs E_truth
    ax = axes[1, 1]
    _style(ax)
    ak_rows = [r for r in c27_dice6_rank if r["kernel"] == "ak"]
    highlight = {"lm1300", "dit630", "unet630", "old500", "selfsup", "lintsvec", "linadam", "gpgoal", "lawn", "rw"}
    for r in ak_rows:
        m = r["method"]
        if m not in highlight:
            continue
        is_net = m in {"lm1300", "dit630", "unet630", "old500", "selfsup"}
        col = "#00C853" if is_net else ("#1565C0" if m in {"lintsvec", "linadam"} else "#555555")
        ax.scatter(r["median_E_truth"], r["median_hellinger"], s=65, color=col, alpha=0.9, zorder=3)
        ax.annotate(
            f"{m} ({r['median_path_len']:.1f}m)",
            (r["median_E_truth"], r["median_hellinger"]),
            textcoords="offset points",
            xytext=(4, 3),
            fontsize=7.2,
            color="#1A1A2E",
        )
    ax.set_xlabel("Median E_truth (AK, 24 densities, lower is better)")
    ax.set_ylabel("Median decoded 64x64 Hellinger (lower is better)")
    ax.set_title("(d) C27b: obstacles_dice6 Archive (AK, 2 275 runs)", fontsize=10, fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only paired audit of RQ3 claims C21, C22, C23, C24, and C27.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--study_dir", type=Path, default=DEFAULT_SOLVER_INIT_DIR)
    ap.add_argument("--smooth_r1", type=Path, default=DEFAULT_SMOOTH_R1)
    ap.add_argument("--smooth_v6", type=Path, default=DEFAULT_SMOOTH_V6)
    ap.add_argument("--smooth_v6cont2", type=Path, default=DEFAULT_SMOOTH_V6CONT2)
    ap.add_argument("--hard_obs", type=Path, default=DEFAULT_HARD_OBS)
    ap.add_argument("--hard_obs_v2", type=Path, default=DEFAULT_HARD_OBS_V2)
    ap.add_argument("--dice6_db", type=Path, default=DEFAULT_DICE6_DB)
    ap.add_argument("--n_boot", type=int, default=10_000)
    ap.add_argument("--skip_trace_check", action="store_true")
    args = ap.parse_args(argv)

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    c21_sum, c21_grp, c22_sum, c22_con, d21 = audit_c21_c22(
        args.study_dir, n_boot=args.n_boot, verify_trace=not args.skip_trace_check
    )
    c23_sum, c23_con, c24_w5, d23 = audit_c23_c24(
        args.smooth_r1, args.smooth_v6, args.smooth_v6cont2, args.study_dir, n_boot=args.n_boot
    )
    c27_hard, d27h = audit_c27_hard_obstacles(args.hard_obs, args.hard_obs_v2)
    c27_rank, c27_con, d27d = audit_c27_dice6_db(args.dice6_db, n_boot=args.n_boot)

    write_csv(out_dir / "c21_eta2_summary.csv", c21_sum)
    write_csv(out_dir / "c21_fail_by_group.csv", c21_grp)
    write_csv(out_dir / "c22_time_to_eps.csv", c22_sum)
    write_csv(out_dir / "c22_rmit_contrasts.csv", c22_con)
    write_csv(out_dir / "c23_smoothness_summary.csv", c23_sum)
    write_csv(out_dir / "c23_smoothness_contrasts.csv", c23_con)
    write_csv(out_dir / "c24_w5_smoothness.csv", c24_w5)
    write_csv(out_dir / "c27_hard_obstacles.csv", c27_hard)
    write_csv(out_dir / "c27_dice6_ranking.csv", c27_rank)
    write_csv(out_dir / "c27_dice6_contrasts.csv", c27_con)

    make_figure(out_dir / "fig_c21_c27_audit.png", c21_sum, c22_sum, c23_sum, c27_hard, c27_rank)

    diag = {
        "c21_c22": d21,
        "c23_c24": d23,
        "c27_hard_obstacles": d27h,
        "c27_dice6": d27d,
    }
    with open(out_dir / "diagnostics.json", "x", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)

    print("Wrote C21-C27 audit outputs to", out_dir)
    print(json.dumps(diag, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
