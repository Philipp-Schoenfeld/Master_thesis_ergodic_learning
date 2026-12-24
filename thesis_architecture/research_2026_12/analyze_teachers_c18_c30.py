"""Read-only CPU audit of teacher datasets (lm_nxi25, 775), RQ3 C18 (sweep.db), and C30 (3D flat).

Reuses existing research_2026_12 modules strictly read-only on archives and run outputs.
Run from the repository root, e.g.:
    CUDA_VISIBLE_DEVICES=-1 PYTORCH_NVML_BASED_CUDA_CHECK=1 \\
      .venv/Scripts/python.exe -m thesis_architecture.research_2026_12.analyze_teachers_c18_c30 all \\
      --out Kontext/2026-12-19_autonome_forschung/teachers_c18_c30
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_THESIS = _HERE.parent
_REPO = _THESIS.parent
for _p in (
    str(_REPO),
    str(_THESIS),
    str(_THESIS / "ergodic_dataset_generator"),
    str(_THESIS / "evaluation_full_matrix"),
    str(_THESIS / "evaluation_full_matrix" / "phase01_multisolver"),
    str(_REPO / "bsplinax-main"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research_2026_12 import belief_metrics as bm
from research_2026_12 import confirm_shapes, ro_db, run_prior_quality as rpq, stats
from thesis_architecture.research_2026_12.rq3 import audit_open_claims as aoc
import solver_adapters as sa
from evaluation_full_matrix.metrics_explore_exploit import ExploreExploitErgodic
from thesis_architecture.exploration.common.metrics import path_length, trim_to_length

DEFAULT_LM_DB = _REPO / "transfer" / "ergodic_dataset_lm_nxi25.db"
DEFAULT_775_DB = _REPO / "transfer" / "ergodic_dataset_775.db"
DEFAULT_SWEEP_DB = (
    _REPO
    / "transfer"
    / "15_12_26"
    / "unpacked"
    / "2026-12-15_intermediate_dbs"
    / "evaluation_full_matrix"
    / "results"
    / "convergence_tests_main"
    / "sweep.db"
)
DEFAULT_3D_FLAT_DB = (
    _REPO
    / "transfer"
    / "15_12_26"
    / "unpacked"
    / "2026-12-15_intermediate_dbs"
    / "evaluation_full_matrix"
    / "plots"
    / "exploration_comparison_3d_flat"
    / "exploration_comparison.db"
)
DEFAULT_3D_DICE6_DB = (
    _REPO
    / "transfer"
    / "15_12_26"
    / "unpacked"
    / "2026-12-15_intermediate_dbs"
    / "evaluation_full_matrix"
    / "plots"
    / "exploration_comparison_3d_flat_obstacles_dice6_r0.08"
    / "exploration_comparison.db"
)
DEFAULT_NEAREST_CSV = _REPO / "Kontext" / "2026-12-19_autonome_forschung" / "conf25" / "nearest.csv"
DEFAULT_E2_VAL = _REPO / "Kontext" / "2026-12-19_autonome_forschung" / "runs" / "e2_1_curves_val" / "curves.csv"
DEFAULT_E2_CONF = _REPO / "Kontext" / "2026-12-19_autonome_forschung" / "runs" / "e2_5_curves_conf" / "curves.csv"
DEFAULT_RSTAR_VAL = (
    _REPO / "Kontext" / "2026-12-19_autonome_forschung" / "runs" / "e2_0_ref3000_val" / "best_known.csv"
)

# Measured W6 V2 cached CFG=1 N=16 raw generation times per round (seconds, RTX 2070 SUPER, e6_2_time_val).
V2_RAW_SEC_PER_ROUND = {
    "dit630": 0.189,
    "unet630": 0.229,
    "old500": 0.229,
}

FAMILIES = ("glyph", "gmm", "ana_poly", "organic")


def shape_family(name: str) -> str:
    """Map any VAL, CONF25, 775, or lm_nxi25 shape name to one of the 4 canonical families."""
    base = name.split("#")[0].split("@")[0]
    if base.startswith("rand_gmm") or base.startswith("conf_gmm"):
        return "gmm"
    if base.startswith("rand_ana_poly") or base.startswith("conf_ana_poly"):
        return "ana_poly"
    if "organic" in base:
        return "organic"
    return "glyph"


def canonical_val_unit(name: str) -> str:
    """Merge identical VAL densities A and greek_upper_0 (stripping #unk and @s suffixes)."""
    base = name.split("#")[0].split("@")[0]
    return "A" if base == "greek_upper_0" else base


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Empty rows for {path}")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def downsample_truth_to_64(arr: np.ndarray) -> np.ndarray:
    """Bilinearly downsample a 2D truth grid (e.g. 96x96) to 64x64 matching mission_db / replay."""
    if arr.shape == (64, 64):
        return arr.astype(np.float64, copy=False)
    t = torch.from_numpy(arr.astype(np.float32))[None, None]
    out = F.interpolate(t, size=(64, 64), mode="bilinear", align_corners=True)[0, 0].numpy()
    return out.astype(np.float64)


def decode_hellinger_and_rmse(mu_blob: bytes, truth64: np.ndarray, p_truth: np.ndarray) -> tuple[float, float]:
    """Decode float16 64x64 mu blob and compute P7 Hellinger distance and raw RMSE to truth64."""
    mu = np.frombuffer(mu_blob, dtype=np.float16).reshape(64, 64).astype(np.float64)
    rmse = float(np.sqrt(np.mean((mu - truth64) ** 2)))
    p_b = bm.normalize_density(mu, alpha=bm.ALPHA)[0]
    h = float(bm.hellinger(p_truth, p_b))
    return h, rmse


def physical_smoothness(curve: np.ndarray) -> dict[str, float]:
    """Compute RQ2 smoothness metrics plus physical unit-speed acc_phys/jerk_phys (plan P12)."""
    sm = rpq.smoothness(curve)
    length = float(sa.path_length_batch(curve[None])[0])
    l_safe = max(length, 1e-12)
    sm["acc_phys"] = float(sm["acc_constant"] / (l_safe ** 2))
    sm["jerk_phys"] = float(sm["jerk_constant"] / (l_safe ** 3))
    sm["length"] = length
    sm["outside"] = float(sa.out_of_domain_frac_batch(curve[None])[0])
    sm["feasible"] = bool(sm["outside"] == 0.0)
    sm["boundary"] = int((np.minimum(curve, 1.0 - curve).min(axis=1) < 0.01).sum())
    return sm


def pdf_on_grid_fast(shape_def: dict, resolution: int = 64) -> np.ndarray:
    """Pure-NumPy equivalent of confirm_shapes.grid for base GMM and analytical shapes (no JAX JIT cache)."""
    if "pedestal" in shape_def or "unknown_region" in shape_def:
        return confirm_shapes.grid(shape_def, resolution)
    xs = np.linspace(0.0, 1.0, resolution, dtype=np.float64)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)  # (N, 2)
    if shape_def.get("type") == "analytical":
        segs = np.asarray(shape_def["segments"], dtype=np.float64)  # (S, 2, 2)
        sigma = float(shape_def.get("sigma", 0.025))
        a = segs[:, 0, :]  # (S, 2)
        b = segs[:, 1, :]
        dx = b - a  # (S, 2)
        l2 = np.sum(dx * dx, axis=1) + 1e-8  # (S,)
        # (N, S, 2)
        pa = pts[:, None, :] - a[None, :, :]
        t = np.clip(np.sum(pa * dx[None, :, :], axis=2) / l2[None, :], 0.0, 1.0)
        proj = a[None, :, :] + t[:, :, None] * dx[None, :, :]
        d2 = np.sum((pts[:, None, :] - proj) ** 2, axis=2)
        vals = np.max(np.exp(-d2 / (2.0 * sigma * sigma)), axis=1) + 1e-10
    else:
        means = np.asarray(shape_def["means"], dtype=np.float64)  # (K, 2)
        covs = np.asarray(shape_def["covs"], dtype=np.float64)  # (K, 2, 2)
        w = np.asarray(shape_def["weights"], dtype=np.float64)
        w = w / w.sum()
        # Analytic 2x2 inverse and determinant
        c00 = covs[:, 0, 0]
        c01 = covs[:, 0, 1]
        c10 = covs[:, 1, 0]
        c11 = covs[:, 1, 1]
        det = c00 * c11 - c01 * c10
        inv00 = c11 / det
        inv01 = -c01 / det
        inv10 = -c10 / det
        inv11 = c00 / det
        norm = w / (2.0 * math.pi * np.sqrt(det))
        vals = np.full(len(pts), 1e-10, dtype=np.float64)
        # Chunk over K to keep peak memory tiny even when K=250
        for start_k in range(0, len(means), 64):
            end_k = start_k + 64
            diff = pts[:, None, :] - means[None, start_k:end_k, :]  # (N, C, 2)
            dx0 = diff[:, :, 0]
            dx1 = diff[:, :, 1]
            quad = (
                dx0 * (inv00[None, start_k:end_k] * dx0 + inv01[None, start_k:end_k] * dx1)
                + dx1 * (inv10[None, start_k:end_k] * dx0 + inv11[None, start_k:end_k] * dx1)
            )
            vals += np.sum(norm[None, start_k:end_k] * np.exp(-0.5 * quad), axis=1)
    arr = vals.reshape(resolution, resolution)
    m = float(arr.max())
    if m > 0:
        arr = arr / m
    return arr.astype(np.float32)


def eval_teacher_curves(
    rows: list[tuple[str, str, bytes, str, str]],
    *,
    is_control_points: bool,
) -> list[dict]:
    """Evaluate teacher curves (control points or raw 2D waypoints) with exact RQ2 metrics."""
    out = []
    coeff_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split, shape_name, blob, dparams, x0_str in rows:
        pts = np.frombuffer(blob, dtype=np.float32).reshape(-1, 2)
        curve = sa.render_control_points(pts[None], rpq.B)[0] if is_control_points else pts.astype(np.float64)
        if dparams not in coeff_cache:
            phi = pdf_on_grid_fast(json.loads(dparams), 64)
            coeff_cache[dparams] = sa.compute_phi_k(phi)
        coeffs = coeff_cache[dparams]
        e_arc = float(sa.ergodic_arclen_batch(curve[None], *coeffs)[0])
        e_par = float(sa.ergodic_param_batch(curve[None], *coeffs)[0])
        sm = physical_smoothness(curve)
        x0 = json.loads(x0_str) if x0_str else [float(curve[0, 0]), float(curve[0, 1])]
        in_box = bool(0.1 <= x0[0] <= 0.9 and 0.1 <= x0[1] <= 0.9)
        dist_center = float(math.hypot(x0[0] - 0.5, x0[1] - 0.5))
        out.append(
            {
                "split": split,
                "shape_name": shape_name,
                "base_shape": shape_name.split("#")[0],
                "is_unk": "#" in shape_name,
                "family": shape_family(shape_name),
                "E_arclen": e_arc,
                "E_param": e_par,
                "length": sm["length"],
                "acc_param": sm["acc_param"],
                "jerk_param": sm["jerk_param"],
                "acc_constant": sm["acc_constant"],
                "jerk_constant": sm["jerk_constant"],
                "acc_phys": sm["acc_phys"],
                "jerk_phys": sm["jerk_phys"],
                "curvature_p95": sm["curvature_p95"],
                "outside": sm["outside"],
                "feasible": sm["feasible"],
                "boundary": sm["boundary"],
                "start_x": float(x0[0]),
                "start_y": float(x0[1]),
                "start_in_box_01_09": in_box,
                "start_dist_center": dist_center,
                "start_err_to_curve0": float(math.hypot(curve[0, 0] - x0[0], curve[0, 1] - x0[1])),
            }
        )
    return out


def interpolate_rival_at_time(
    rival_times: np.ndarray,
    rival_vals: np.ndarray,
    target_t: float,
) -> float:
    """Piecewise-linear interpolation of a rival's per-(shape,variant) curve vs planning time.

    Monotone-sorted by time; clamps to endpoints if target_t lies outside [min_t, max_t].
    """
    order = np.argsort(rival_times)
    ts = rival_times[order]
    vs = rival_vals[order]
    # Average duplicate timestamps if any exist
    uniq_t, inv = np.unique(ts, return_inverse=True)
    if len(uniq_t) < len(ts):
        uniq_v = np.array([vs[inv == i].mean() for i in range(len(uniq_t))], dtype=np.float64)
        ts, vs = uniq_t, uniq_v
    return float(np.interp(target_t, ts, vs))


def run_teachers_audit(
    out_dir: Path,
    *,
    lm_db: Path = DEFAULT_LM_DB,
    db775: Path = DEFAULT_775_DB,
    nearest_csv: Path = DEFAULT_NEAREST_CSV,
    e2_val_csv: Path = DEFAULT_E2_VAL,
    e2_conf_csv: Path = DEFAULT_E2_CONF,
    rstar_val_csv: Path = DEFAULT_RSTAR_VAL,
    max_train_eval: int | None = None,
) -> dict:
    """Audit teacher datasets (lm_nxi25 and 775), RQ2 teacher benchmark, and organic root causes."""
    comp_rows: list[dict] = []
    lm_eval_rows: list[dict] = []
    s775_eval_rows: list[dict] = []

    with ro_db.ro_connect(lm_db) as con:
        all_lm = con.execute(
            "SELECT split, shape_name, control_points, density_params, x0 FROM ergodic_pairs ORDER BY id ASC"
        ).fetchall()
    lm_counts: dict[tuple[str, bool, str], int] = defaultdict(int)
    lm_totals: dict[tuple[str, bool], int] = defaultdict(int)
    lm_truth_train = []
    lm_truth_val = []
    lm_truth_val_start = []
    for sp, name, cp_blob, dparams, x0_str in all_lm:
        is_unk = "#" in name
        fam = shape_family(name)
        lm_counts[(sp, is_unk, fam)] += 1
        lm_totals[(sp, is_unk)] += 1
        if not is_unk:
            if sp == "train":
                lm_truth_train.append((sp, name, cp_blob, dparams, x0_str))
            elif sp == "val":
                lm_truth_val.append((sp, name, cp_blob, dparams, x0_str))
            elif sp == "val_start":
                lm_truth_val_start.append((sp, name, cp_blob, dparams, x0_str))

    for (sp, is_unk), tot in sorted(lm_totals.items()):
        for fam in FAMILIES:
            n = lm_counts[(sp, is_unk, fam)]
            comp_rows.append(
                {
                    "dataset": "lm_nxi25",
                    "split": sp,
                    "variant_type": "unk0" if is_unk else "truth",
                    "family": fam,
                    "count": n,
                    "split_total": tot,
                    "share_pct": round(100.0 * n / tot, 2) if tot else 0.0,
                }
            )

    with ro_db.ro_connect(db775) as con:
        all_775 = con.execute(
            "SELECT split, shape_name, trajectory, density_params, x0 FROM ergodic_pairs ORDER BY id ASC"
        ).fetchall()
    c775_counts: dict[tuple[str, str], int] = defaultdict(int)
    c775_totals: dict[str, int] = defaultdict(int)
    s775_train = []
    s775_val = []
    for sp, name, tr_blob, dparams, x0_str in all_775:
        fam = shape_family(name)
        c775_counts[(sp, fam)] += 1
        c775_totals[sp] += 1
        if sp == "train":
            s775_train.append((sp, name, tr_blob, dparams, x0_str))
        elif sp == "val":
            s775_val.append((sp, name, tr_blob, dparams, x0_str))

    for sp, tot in sorted(c775_totals.items()):
        for fam in FAMILIES:
            n = c775_counts[(sp, fam)]
            comp_rows.append(
                {
                    "dataset": "ergodic_775",
                    "split": sp,
                    "variant_type": "truth",
                    "family": fam,
                    "count": n,
                    "split_total": tot,
                    "share_pct": round(100.0 * n / tot, 2) if tot else 0.0,
                }
            )

    if max_train_eval is not None:
        lm_truth_train_eval = lm_truth_train[:max_train_eval]
        s775_train_eval = s775_train[:max_train_eval]
    else:
        lm_truth_train_eval = lm_truth_train
        s775_train_eval = s775_train

    lm_eval_rows.extend(eval_teacher_curves(lm_truth_val, is_control_points=True))
    lm_eval_rows.extend(eval_teacher_curves(lm_truth_val_start, is_control_points=True))
    lm_eval_rows.extend(eval_teacher_curves(lm_truth_train_eval, is_control_points=True))
    s775_eval_rows.extend(eval_teacher_curves(s775_val, is_control_points=False))
    s775_eval_rows.extend(eval_teacher_curves(s775_train_eval, is_control_points=False))

    def summarize_group(rows: list[dict], dataset: str, split: str, family: str) -> dict:
        def q(key: str):
            vals = np.array([float(r[key]) for r in rows], dtype=np.float64)
            return float(np.median(vals)), float(np.percentile(vals, 25)), float(np.percentile(vals, 75))

        ea, ea25, ea75 = q("E_arclen")
        ep, ep25, ep75 = q("E_param")
        ln, ln25, ln75 = q("length")
        jp, _, _ = q("jerk_param")
        jc, _, _ = q("jerk_constant")
        jph, _, _ = q("jerk_phys")
        cv, _, _ = q("curvature_p95")
        dc, _, _ = q("start_dist_center")
        return {
            "dataset": dataset,
            "split": split,
            "family": family,
            "n_rows": len(rows),
            "median_E_arclen": ea,
            "iqr_E_arclen_lo": ea25,
            "iqr_E_arclen_hi": ea75,
            "median_E_param": ep,
            "iqr_E_param_lo": ep25,
            "iqr_E_param_hi": ep75,
            "median_length": ln,
            "iqr_length_lo": ln25,
            "iqr_length_hi": ln75,
            "median_jerk_param": jp,
            "median_jerk_constant": jc,
            "median_jerk_phys": jph,
            "median_curvature_p95": cv,
            "feasible_pct": round(100.0 * float(np.mean([r["feasible"] for r in rows])), 2),
            "start_in_box_01_09_pct": round(
                100.0 * float(np.mean([r["start_in_box_01_09"] for r in rows])), 2
            ),
            "median_start_dist_center": dc,
        }

    qual_rows: list[dict] = []
    for ds, rows in (("lm_nxi25", lm_eval_rows), ("ergodic_775", s775_eval_rows)):
        by_sp: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_sp[r["split"]].append(r)
        for sp, sp_rows in sorted(by_sp.items()):
            qual_rows.append(summarize_group(sp_rows, ds, sp, "ALL"))
            for fam in FAMILIES:
                sub = [r for r in sp_rows if r["family"] == fam]
                if sub:
                    qual_rows.append(summarize_group(sub, ds, sp, fam))

    # Load nearest-train Hellinger per family (VAL and CONF25)
    nearest_by_split_fam: dict[tuple[str, str], list[float]] = defaultdict(list)
    if nearest_csv.exists():
        with open(nearest_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                sp = r["split"]
                name = r["name"]
                if sp == "VAL" and name == "greek_upper_0":
                    continue  # deduplicate A/greek_upper_0 for 24 unique VAL densities
                fam = r["family"].strip() or shape_family(name)
                nearest_by_split_fam[(sp, fam)].append(float(r["H"]))

    # Load R* (e2_0_ref3000_val) and RQ2 VAL/CONF25 curves
    rstar_by_unit: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"E_arclen": [], "E_param": []})
    rq2_starts_val: list[tuple[float, float]] = []
    seen_rq2_starts: set[tuple[str, int]] = set()
    if rstar_val_csv.exists():
        with open(rstar_val_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                u = canonical_val_unit(r["shape"])
                rstar_by_unit[u]["E_arclen"].append(float(r["R_E_arclen"]))
                rstar_by_unit[u]["E_param"].append(float(r["R_E_param"]))
                sk = (u, int(r["seed"]))
                if sk not in seen_rq2_starts:
                    seen_rq2_starts.add(sk)
                    rq2_starts_val.append((float(r["start_x"]), float(r["start_y"])))

    def load_rq2_arm_metrics(path: Path, is_val: bool) -> dict[tuple[str, int, str, int], dict[str, dict[str, list[float]]]]:
        """Map (method, pool, solver, iterations) -> unit -> metric -> list of values."""
        data: dict[tuple[str, int, str, int], dict[str, dict[str, list[float]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(list))
        )
        if not path.exists():
            return data
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                stage = r["stage"]
                if stage not in ("S1", "S3"):
                    continue
                if stage == "S1" and r["solver"] != "none":
                    continue
                key = (r["method"], int(r["pool"]), r["solver"], int(r["iterations"]))
                u = canonical_val_unit(r["shape"]) if is_val else r["shape"]
                L = max(float(r["length"]), 1e-12)
                d = data[key][u]
                d["E_arclen"].append(float(r["E_arclen"]))
                d["E_param"].append(float(r["E_param"]))
                d["length"].append(L)
                d["jerk_phys"].append(float(r["jerk_constant"]) / (L ** 3))
                d["jerk_param"].append(float(r["jerk_param"]))
                d["curvature_p95"].append(float(r["curvature_p95"]))
                d["feasible"].append(1.0 if r["feasible"] == "True" else 0.0)
                d["ratio_R_arclen"].append(float(r["E_arclen"]) / float(r["R_E_arclen"]))
                d["ratio_R_param"].append(float(r["E_param"]) / float(r["R_E_param"]))
        return data

    rq2_val = load_rq2_arm_metrics(e2_val_csv, is_val=True)
    rq2_conf = load_rq2_arm_metrics(e2_conf_csv, is_val=False)

    # Teacher vs RQ2 VAL table (24 unique densities; explicitly non-matched starts per protocol 3a.7)
    def unit_medians_from_teacher(rows: list[dict], label: str, n_starts_note: str) -> dict:
        by_u: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_u[canonical_val_unit(r["shape_name"])].append(r)
        units = sorted(by_u)
        ea_u = [float(np.mean([x["E_arclen"] for x in by_u[u]])) for u in units]
        ep_u = [float(np.mean([x["E_param"] for x in by_u[u]])) for u in units]
        ln_u = [float(np.mean([x["length"] for x in by_u[u]])) for u in units]
        jp_u = [float(np.mean([x["jerk_phys"] for x in by_u[u]])) for u in units]
        jpar_u = [float(np.mean([x["jerk_param"] for x in by_u[u]])) for u in units]
        cv_u = [float(np.mean([x["curvature_p95"] for x in by_u[u]])) for u in units]
        feas_u = [float(np.mean([1.0 if x["feasible"] else 0.0 for x in by_u[u]])) for u in units]
        r_arc = [
            float(np.mean([x["E_arclen"] for x in by_u[u]])) / float(np.mean(rstar_by_unit[u]["E_arclen"]))
            for u in units
            if u in rstar_by_unit
        ]
        r_par = [
            float(np.mean([x["E_param"] for x in by_u[u]])) / float(np.mean(rstar_by_unit[u]["E_param"]))
            for u in units
            if u in rstar_by_unit
        ]
        # Verify exact start overlap with RQ2 VAL starts (protocol 3a.7)
        matched_starts = 0
        if rq2_starts_val:
            for r in rows:
                for sx, sy in rq2_starts_val:
                    if math.hypot(r["start_x"] - sx, r["start_y"] - sy) < 1e-4:
                        matched_starts += 1
                        break
        return {
            "arm": label,
            "n_units": len(units),
            "starts_note": n_starts_note,
            "start_matched_with_rq2": matched_starts > 0,
            "n_matched_starts": matched_starts,
            "median_E_arclen": float(np.median(ea_u)),
            "median_E_param": float(np.median(ep_u)),
            "median_ratio_to_Rstar_arclen": float(np.median(r_arc)) if r_arc else float("nan"),
            "median_ratio_to_Rstar_param": float(np.median(r_par)) if r_par else float("nan"),
            "median_length": float(np.median(ln_u)),
            "median_jerk_phys": float(np.median(jp_u)),
            "median_jerk_param": float(np.median(jpar_u)),
            "median_curvature_p95": float(np.median(cv_u)),
            "feasible_pct": round(100.0 * float(np.mean(feas_u)), 2),
        }

    vs_rows: list[dict] = [
        unit_medians_from_teacher(
            [r for r in lm_eval_rows if r["split"] == "val"],
            "teacher_lm_val",
            "1 teacher start/density (DB x0, not matched to RQ2)",
        ),
        unit_medians_from_teacher(
            [r for r in lm_eval_rows if r["split"] in ("val", "val_start")],
            "teacher_lm_val_3starts",
            "3 teacher starts/density (val + val_start, not matched to RQ2)",
        ),
        unit_medians_from_teacher(
            [r for r in s775_eval_rows if r["split"] == "val"],
            "teacher_sun775_val",
            "1 Sun-775 start/density (DB x0, not matched to RQ2)",
        ),
    ]
    if rstar_by_unit:
        u_sorted = sorted(rstar_by_unit)
        vs_rows.append(
            {
                "arm": "Rstar_adam16x3000",
                "n_units": len(u_sorted),
                "starts_note": "3 RQ2 starts/density on [0.1,0.9]^2",
                "start_matched_with_rq2": True,
                "n_matched_starts": 72,
                "median_E_arclen": float(np.median([np.mean(rstar_by_unit[u]["E_arclen"]) for u in u_sorted])),
                "median_E_param": float(np.median([np.mean(rstar_by_unit[u]["E_param"]) for u in u_sorted])),
                "median_ratio_to_Rstar_arclen": 1.0,
                "median_ratio_to_Rstar_param": 1.0,
                "median_length": float("nan"),
                "median_jerk_phys": float("nan"),
                "median_jerk_param": float("nan"),
                "median_curvature_p95": float("nan"),
                "feasible_pct": float("nan"),
            }
        )

    rq2_specs = [
        ("dit630_S1_N1", ("dit630", 1, "none", 0)),
        ("dit630_S1_N16", ("dit630", 16, "none", 0)),
        ("unet630_S1_N16", ("unet630", 16, "none", 0)),
        ("old500_S1_N16", ("old500", 16, "none", 0)),
        ("tsp_fill_S1_N16", ("tsp_fill", 16, "none", 0)),
        ("ray_S1_N16", ("ray", 16, "none", 0)),
        ("dit630_A25_N16", ("dit630", 16, "adam", 25)),
        ("dit630_A100_N16", ("dit630", 16, "adam", 100)),
        ("dit630_A1000_N16", ("dit630", 16, "adam", 1000)),
        ("tsp_fill_A100_N16", ("tsp_fill", 16, "adam", 100)),
    ]
    for label, key in rq2_specs:
        if key not in rq2_val:
            continue
        units = sorted(rq2_val[key])
        vs_rows.append(
            {
                "arm": label,
                "n_units": len(units),
                "starts_note": "3 RQ2 starts/density on [0.1,0.9]^2",
                "start_matched_with_rq2": True,
                "n_matched_starts": 72,
                "median_E_arclen": float(np.median([np.mean(rq2_val[key][u]["E_arclen"]) for u in units])),
                "median_E_param": float(np.median([np.mean(rq2_val[key][u]["E_param"]) for u in units])),
                "median_ratio_to_Rstar_arclen": float(
                    np.median([np.mean(rq2_val[key][u]["ratio_R_arclen"]) for u in units])
                ),
                "median_ratio_to_Rstar_param": float(
                    np.median([np.mean(rq2_val[key][u]["ratio_R_param"]) for u in units])
                ),
                "median_length": float(np.median([np.mean(rq2_val[key][u]["length"]) for u in units])),
                "median_jerk_phys": float(np.median([np.mean(rq2_val[key][u]["jerk_phys"]) for u in units])),
                "median_jerk_param": float(np.median([np.mean(rq2_val[key][u]["jerk_param"]) for u in units])),
                "median_curvature_p95": float(
                    np.median([np.mean(rq2_val[key][u]["curvature_p95"]) for u in units])
                ),
                "feasible_pct": round(
                    100.0 * float(np.mean([np.mean(rq2_val[key][u]["feasible"]) for u in units])), 2
                ),
            }
        )

    # Organic root-cause table across the 4 families
    def paired_ratio_family(rq2_dict, k_a, k_b, fam: str) -> float:
        if k_a not in rq2_dict or k_b not in rq2_dict:
            return float("nan")
        units = sorted(u for u in rq2_dict[k_a] if u in rq2_dict[k_b] and shape_family(u) == fam)
        if not units:
            return float("nan")
        logs = []
        for u in units:
            ea = np.array(rq2_dict[k_a][u]["E_arclen"], dtype=np.float64)
            eb = np.array(rq2_dict[k_b][u]["E_arclen"], dtype=np.float64)
            logs.append(float(np.mean(np.log(ea / eb))))
        return float(np.exp(np.median(logs)))

    org_rows: list[dict] = []
    lm_train_by_fam = defaultdict(list)
    for r in lm_eval_rows:
        if r["split"] == "train":
            lm_train_by_fam[r["family"]].append(r)
    for fam in FAMILIES:
        lm_tr_n = lm_counts[("train", False, fam)]
        lm_tr_tot = lm_totals[("train", False)]
        s775_tr_n = c775_counts[("train", fam)]
        s775_tr_tot = c775_totals["train"]
        h_val = nearest_by_split_fam.get(("VAL", fam), [])
        h_conf = nearest_by_split_fam.get(("CONF25", fam), [])
        tr_sub = lm_train_by_fam[fam]
        org_rows.append(
            {
                "family": fam,
                "lm_train_truth_n": lm_tr_n,
                "lm_train_truth_share_pct": round(100.0 * lm_tr_n / lm_tr_tot, 2),
                "s775_train_n": s775_tr_n,
                "s775_train_share_pct": round(100.0 * s775_tr_n / s775_tr_tot, 2),
                "eval_val_share_pct": round(
                    100.0 * lm_counts[("val", False, fam)] / lm_totals[("val", False)], 2
                ),
                "nearest_train_H_val_median": float(np.median(h_val)) if h_val else float("nan"),
                "nearest_train_H_conf_median": float(np.median(h_conf)) if h_conf else float("nan"),
                "lm_train_teacher_E_arclen_med": float(np.median([x["E_arclen"] for x in tr_sub]))
                if tr_sub
                else float("nan"),
                "lm_train_teacher_length_med": float(np.median([x["length"] for x in tr_sub]))
                if tr_sub
                else float("nan"),
                "lm_train_teacher_jerk_phys_med": float(np.median([x["jerk_phys"] for x in tr_sub]))
                if tr_sub
                else float("nan"),
                "dit630_vs_tsp_S1_N1_val": paired_ratio_family(
                    rq2_val, ("dit630", 1, "none", 0), ("tsp_fill", 1, "none", 0), fam
                ),
                "dit630_vs_tsp_S1_N1_conf": paired_ratio_family(
                    rq2_conf, ("dit630", 1, "none", 0), ("tsp_fill", 1, "none", 0), fam
                ),
                "dit630_vs_tsp_S1_N16_val": paired_ratio_family(
                    rq2_val, ("dit630", 16, "none", 0), ("tsp_fill", 16, "none", 0), fam
                ),
                "dit630_vs_tsp_S1_N16_conf": paired_ratio_family(
                    rq2_conf, ("dit630", 16, "none", 0), ("tsp_fill", 16, "none", 0), fam
                ),
                "dit630_vs_tsp_A25_N16_val": paired_ratio_family(
                    rq2_val, ("dit630", 16, "adam", 25), ("tsp_fill", 16, "adam", 25), fam
                ),
                "dit630_vs_tsp_A25_N16_conf": paired_ratio_family(
                    rq2_conf, ("dit630", 16, "adam", 25), ("tsp_fill", 16, "adam", 25), fam
                ),
                "dit630_vs_tsp_A100_N16_val": paired_ratio_family(
                    rq2_val, ("dit630", 16, "adam", 100), ("tsp_fill", 16, "adam", 100), fam
                ),
                "dit630_vs_tsp_A100_N16_conf": paired_ratio_family(
                    rq2_conf, ("dit630", 16, "adam", 100), ("tsp_fill", 16, "adam", 100), fam
                ),
            }
        )

    write_csv(out_dir / "teacher_dataset_composition.csv", comp_rows)
    write_csv(out_dir / "teacher_quality_val_and_train.csv", qual_rows)
    write_csv(out_dir / "teacher_vs_rq2_val.csv", vs_rows)
    write_csv(out_dir / "organic_rootcause_table.csv", org_rows)

    _plot_teachers_and_organic(
        out_dir / "fig_teacher_and_organic_rootcause.png",
        org_rows,
        vs_rows,
        lm_eval_rows,
        s775_eval_rows,
        rq2_starts_val,
    )
    return {
        "lm_total_rows": len(all_lm),
        "lm_evaluated_truth_rows": len(lm_eval_rows),
        "s775_total_rows": len(all_775),
        "s775_evaluated_rows": len(s775_eval_rows),
    }


def _plot_teachers_and_organic(
    out_path: Path,
    org_rows: list[dict],
    vs_rows: list[dict],
    lm_eval_rows: list[dict],
    s775_eval_rows: list[dict],
    rq2_starts_val: list[tuple[float, float]],
) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#cccccc",
            "axes.labelcolor": "#1A1A2E",
            "xtick.color": "#555555",
            "ytick.color": "#555555",
            "text.color": "#1A1A2E",
            "font.size": 9,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), dpi=160)

    # Panel A: Training share vs eval share + nearest-train Hellinger
    ax = axes[0, 0]
    fams = [r["family"] for r in org_rows]
    x = np.arange(len(fams))
    w = 0.28
    ax.bar(x - w, [r["lm_train_truth_share_pct"] for r in org_rows], width=w, color="#1565C0", alpha=0.9, label="LM train (%)")
    ax.bar(x, [r["s775_train_share_pct"] for r in org_rows], width=w, color="#5C85D6", alpha=0.85, label="775 train (%)")
    ax.bar(x + w, [r["eval_val_share_pct"] for r in org_rows], width=w, color="#00C853", alpha=0.9, label="VAL/CONF eval (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(fams)
    ax.set_ylabel("Dataset share (%)")
    ax.set_title("A. Family representation: organic is 4.05% of LM train vs 16% of eval")
    ax.grid(True, axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax2 = ax.twinx()
    ax2.plot(
        x,
        [r["nearest_train_H_val_median"] for r in org_rows],
        "o--",
        color="#B71C1C",
        lw=1.8,
        label="Nearest-train H (VAL)",
    )
    ax2.plot(
        x,
        [r["nearest_train_H_conf_median"] for r in org_rows],
        "s-",
        color="#E65100",
        lw=1.8,
        label="Nearest-train H (CONF25)",
    )
    ax2.set_ylabel("Nearest-train Hellinger", color="#B71C1C")
    ax2.set_ylim(0.0, 0.55)
    ax2.legend(frameon=False, fontsize=7.5, loc="center right")

    # Panel B: dit630 / tsp_fill E_arclen ratio by family (VAL & CONF25)
    ax = axes[0, 1]
    w = 0.2
    ax.bar(x - 1.5 * w, [r["dit630_vs_tsp_S1_N16_val"] for r in org_rows], width=w, color="#1565C0", alpha=0.9, label="S1 N=16 VAL")
    ax.bar(x - 0.5 * w, [r["dit630_vs_tsp_S1_N16_conf"] for r in org_rows], width=w, color="#64B5F6", alpha=0.9, label="S1 N=16 CONF25")
    ax.bar(x + 0.5 * w, [r["dit630_vs_tsp_A100_N16_val"] for r in org_rows], width=w, color="#00C853", alpha=0.9, label="A100 N=16 VAL")
    ax.bar(x + 1.5 * w, [r["dit630_vs_tsp_A100_N16_conf"] for r in org_rows], width=w, color="#81C784", alpha=0.9, label="A100 N=16 CONF25")
    ax.axhline(1.0, color="#444444", ls="--", lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(fams)
    ax.set_ylabel("Median E_arclen ratio (dit630 / tsp_fill)")
    ax.set_title("B. dit630 vs tsp_fill by family (<1 favors dit630; organic reverses)")
    ax.grid(True, axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    # Panel C: Teacher vs RQ2 VAL E_arclen and physical jerk (non-matched starts flagged)
    ax = axes[1, 0]
    pick = [
        ("teacher_lm_val_3starts", "LM teacher\n(3 DB starts)", "#1565C0"),
        ("teacher_sun775_val", "Sun-775\n(1 DB start)", "#5C85D6"),
        ("Rstar_adam16x3000", "R*\n(16x3000)", "#1A1A2E"),
        ("dit630_S1_N16", "dit630 S1\n(N=16)", "#00C853"),
        ("dit630_A25_N16", "dit630+A25\n(N=16)", "#00A152"),
        ("dit630_A100_N16", "dit630+A100\n(N=16)", "#2E7D32"),
        ("tsp_fill_S1_N16", "tsp_fill S1\n(N=16)", "#757575"),
        ("ray_S1_N16", "ray S1\n(N=16)", "#BDBDBD"),
    ]
    by_arm = {r["arm"]: r for r in vs_rows}
    labels, vals, cols = [], [], []
    for k, lbl, col in pick:
        if k in by_arm:
            labels.append(lbl)
            vals.append(by_arm[k]["median_E_arclen"])
            cols.append(col)
    y = np.arange(len(labels))
    ax.barh(y, vals, color=cols, alpha=0.9)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Median E_arclen on 24 VAL densities (log scale)")
    ax.set_title("C. Teacher trajectories vs R* and RQ2 arms (starts unmatched)")
    ax.grid(True, axis="x", alpha=0.2)

    # Panel D: Spatial distribution of start points x0 (LM teachers vs 775 vs RQ2)
    ax = axes[1, 1]
    lm_val_pts = np.array(
        [[r["start_x"], r["start_y"]] for r in lm_eval_rows if r["split"] in ("val", "val_start")],
        dtype=np.float64,
    )
    s775_val_pts = np.array(
        [[r["start_x"], r["start_y"]] for r in s775_eval_rows if r["split"] == "val"],
        dtype=np.float64,
    )
    rq2_pts = np.array(rq2_starts_val, dtype=np.float64) if rq2_starts_val else np.zeros((0, 2))
    ax.add_patch(plt.Rectangle((0.1, 0.1), 0.8, 0.8, fill=False, edgecolor="#888888", ls="--", lw=1.0, label="RQ2 box [0.1, 0.9]^2"))
    if len(rq2_pts):
        ax.scatter(rq2_pts[:, 0], rq2_pts[:, 1], s=20, color="#00C853", alpha=0.65, label=f"RQ2 VAL starts (n={len(rq2_pts)})")
    if len(lm_val_pts):
        ax.scatter(lm_val_pts[:, 0], lm_val_pts[:, 1], s=22, marker="^", color="#1565C0", alpha=0.75, label=f"LM VAL starts (n={len(lm_val_pts)})")
    if len(s775_val_pts):
        ax.scatter(s775_val_pts[:, 0], s775_val_pts[:, 1], s=24, marker="x", color="#B71C1C", alpha=0.85, label=f"Sun-775 VAL starts (n={len(s775_val_pts)})")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.18)
    ax.set_xlabel("start x")
    ax.set_ylabel("start y")
    ax.set_title("D. Start-point distributions (0/72 exact matches with RQ2)")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.5, ncol=2, loc="upper center")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_c18_audit(
    out_dir: Path,
    *,
    sweep_db: Path = DEFAULT_SWEEP_DB,
    n_boot: int = 10_000,
    check_prefix: bool = True,
) -> dict:
    """Direct paired audit of RQ3 Claim C18 on convergence_tests_main/sweep.db (3,600 AK runs)."""
    with ro_db.ro_connect(sweep_db) as con:
        truths_raw = {}
        truths64 = {}
        p_truths = {}
        for shp, res, blob in con.execute("SELECT shape, res, truth FROM truths"):
            arr = np.frombuffer(blob, dtype=np.float32).reshape(res, res).copy()
            truths_raw[shp] = arr
            t64 = downsample_truth_to_64(arr)
            truths64[shp] = t64
            p_truths[shp] = bm.normalize_density(t64, alpha=bm.ALPHA)[0]

        run_rows = con.execute(
            "SELECT id, shape, kernel, method, variant, n_rounds, n_iters, seconds FROM runs"
        ).fetchall()
        runs_by_id = {
            r[0]: dict(
                shape=r[1],
                kernel=r[2],
                method=r[3],
                variant=int(r[4]),
                n_rounds=int(r[5]),
                n_iters=int(r[6]),
                seconds=float(r[7]),
            )
            for r in run_rows
        }

        # Aggregate per-run times and concatenated segments across all rounds, plus final-round metrics
        sum_init: dict[int, float] = defaultdict(float)
        sum_ref: dict[int, float] = defaultdict(float)
        sum_round: dict[int, float] = defaultdict(float)
        segs_by_run: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
        final_metrics: dict[int, dict] = {}
        max_rmse_err = 0.0

        for rid, rnd, t_i, t_r, t_rd, plen, e_tr, b_rmse, mu_b, seg_b in con.execute(
            "SELECT run_id, round, t_init, t_refine, t_round, path_len, E_truth, belief_rmse, mu, segment "
            "FROM rounds ORDER BY run_id, round"
        ):
            info = runs_by_id[rid]
            sum_init[rid] += float(t_i or 0.0)
            sum_ref[rid] += float(t_r or 0.0)
            sum_round[rid] += float(t_rd or 0.0)
            if seg_b is not None and check_prefix:
                segs_by_run[rid].append((int(rnd), np.frombuffer(seg_b, dtype=np.float32).reshape(-1, 2).copy()))
            if int(rnd) == info["n_rounds"] - 1:
                shp = info["shape"]
                h, rmse_re = decode_hellinger_and_rmse(mu_b, truths64[shp], p_truths[shp])
                err = abs(rmse_re - float(b_rmse))
                if err > max_rmse_err:
                    max_rmse_err = err
                final_metrics[rid] = dict(
                    path_len=float(plen),
                    E_truth=float(e_tr),
                    belief_rmse=float(b_rmse),
                    hellinger=h,
                )

    # Organize by method string (e.g. 'dit630@0') -> (shape, variant) -> record
    by_method: dict[str, dict[tuple[str, int], dict]] = defaultdict(dict)
    by_family_iter: dict[str, dict[int, dict[tuple[str, int], dict]]] = defaultdict(lambda: defaultdict(dict))
    for rid, info in runs_by_id.items():
        fm = final_metrics[rid]
        fam_m = info["method"].split("@")[0]
        rec = dict(
            run_id=rid,
            shape=info["shape"],
            variant=info["variant"],
            method=info["method"],
            family_method=fam_m,
            n_iters=info["n_iters"],
            seconds=info["seconds"],
            sum_init=sum_init[rid],
            sum_refine=sum_ref[rid],
            plan_s=sum_init[rid] + sum_ref[rid],
            sum_round=sum_round[rid],
            path_len=fm["path_len"],
            E_truth=fm["E_truth"],
            belief_rmse=fm["belief_rmse"],
            hellinger=fm["hellinger"],
        )
        key = (info["shape"], info["variant"])
        by_method[info["method"]][key] = rec
        by_family_iter[fam_m][info["n_iters"]][key] = rec

    # Summary table for all 48 methods
    summary_rows = []
    for method in sorted(by_method):
        recs = list(by_method[method].values())
        fam_m = recs[0]["family_method"]
        n_it = recs[0]["n_iters"]
        n_rounds = runs_by_id[recs[0]["run_id"]]["n_rounds"]
        v2_init = V2_RAW_SEC_PER_ROUND.get(fam_m)
        v2_plan_s = (
            float(n_rounds * v2_init + np.mean([r["sum_refine"] for r in recs]))
            if v2_init is not None
            else float("nan")
        )
        summary_rows.append(
            {
                "method": method,
                "base_method": fam_m,
                "n_iters": n_it,
                "n_runs": len(recs),
                "mean_seconds": float(np.mean([r["seconds"] for r in recs])),
                "mean_plan_s": float(np.mean([r["plan_s"] for r in recs])),
                "mean_init_s": float(np.mean([r["sum_init"] for r in recs])),
                "mean_refine_s": float(np.mean([r["sum_refine"] for r in recs])),
                "modern_v2_plan_s": v2_plan_s,
                "mean_path_len": float(np.mean([r["path_len"] for r in recs])),
                "mean_E_truth": float(np.mean([r["E_truth"] for r in recs])),
                "median_E_truth": float(np.median([r["E_truth"] for r in recs])),
                "mean_belief_rmse": float(np.mean([r["belief_rmse"] for r in recs])),
                "median_belief_rmse": float(np.median([r["belief_rmse"] for r in recs])),
                "mean_hellinger": float(np.mean([r["hellinger"] for r in recs])),
                "median_hellinger": float(np.median([r["hellinger"] for r in recs])),
            }
        )

    # Precompute full concatenated paths for equal-length prefix-truncation checks on key methods
    max_e_recomp_err = 0.0
    full_paths: dict[int, torch.Tensor] = {}
    full_lens: dict[int, float] = {}
    ee = ExploreExploitErgodic(device="cpu") if check_prefix else None
    targets = (
        {s: ee.target_coeffs(torch.from_numpy(arr)) for s, arr in truths_raw.items()}
        if check_prefix and ee is not None
        else {}
    )
    prefix_methods = {
        "unet630@0",
        "unet630@25",
        "dit630@0",
        "dit630@25",
        "old500@0",
        "selfsup@0",
        "lintsvec@25",
        "lintsvec@100",
        "lintsvec@500",
        "lintsvec@1000",
        "linadam@100",
        "linadam@500",
    }
    if check_prefix and ee is not None:
        for m in prefix_methods:
            if m not in by_method:
                continue
            for key, rec in by_method[m].items():
                rid = rec["run_id"]
                cat = torch.cat([torch.from_numpy(seg) for _, seg in sorted(segs_by_run[rid])], dim=0)
                full_paths[rid] = cat
                full_lens[rid] = float(path_length(cat))
                recomp = float(ee.score(cat, targets[key[0]])["E_ergodic_total"])
                err = abs(recomp - rec["E_truth"])
                if err > max_e_recomp_err:
                    max_e_recomp_err = err

    def add_pair_contrasts(
        out_list: list[dict],
        tag: str,
        fam_label: str,
        m_a: str,
        m_b: str,
        *,
        do_prefix: bool = False,
    ) -> None:
        if m_a not in by_method or m_b not in by_method:
            return
        keys = sorted(by_method[m_a])
        for metric in ("E_truth", "belief_rmse", "hellinger", "path_len"):
            a_map = {k: by_method[m_a][k][metric] for k in keys}
            b_map = {k: by_method[m_b][k][metric] for k in keys}
            row = aoc.paired_contrast(
                f"{tag}:{m_a}_vs_{m_b}:{metric}",
                a_map,
                b_map,
                family=f"{fam_label}_{metric}" if fam_label else "",
                merge_a_greek=True,
                n_boot=n_boot,
                better_lower=(metric != "path_len"),
            )
            row["metric"] = metric
            row["mode"] = tag
            out_list.append(row)
        if do_prefix and check_prefix and ee is not None:
            a_pref, b_pref = {}, {}
            for k in keys:
                ra = by_method[m_a][k]["run_id"]
                rb = by_method[m_b][k]["run_id"]
                pa, pb = full_paths[ra], full_paths[rb]
                la, lb = full_lens[ra], full_lens[rb]
                common = min(la, lb)
                ca = pa if abs(la - common) < 1e-7 else trim_to_length(pa, common)
                cb = pb if abs(lb - common) < 1e-7 else trim_to_length(pb, common)
                a_pref[k] = float(ee.score(ca, targets[k[0]])["E_ergodic_total"])
                b_pref[k] = float(ee.score(cb, targets[k[0]])["E_ergodic_total"])
            row = aoc.paired_contrast(
                f"{tag}:{m_a}_vs_{m_b}:E_truth_equal_len",
                a_pref,
                b_pref,
                family=f"{fam_label}_E_truth_equal_len" if fam_label else "",
                merge_a_greek=True,
                n_boot=n_boot,
                better_lower=True,
            )
            row["metric"] = "E_truth_equal_len"
            row["mode"] = tag
            out_list.append(row)

    contrast_rows: list[dict] = []

    # 1. Equal-time interpolated contrasts vs lintsvec (historical t_plan and modern V2 t_plan)
    lintsvec_iters = sorted(by_family_iter["lintsvec"])
    eq_targets = [
        ("unet630@0", "unet630", 0),
        ("unet630@25", "unet630", 25),
        ("dit630@0", "dit630", 0),
        ("dit630@25", "dit630", 25),
        ("old500@0", "old500", 0),
        ("selfsup@0", "selfsup", 0),
    ]
    for m_name, fam_m, n_it in eq_targets:
        if m_name not in by_method:
            continue
        keys = sorted(by_method[m_name])
        for time_mode in ("hist_plan_s", "v2_plan_s"):
            if time_mode == "v2_plan_s" and fam_m not in V2_RAW_SEC_PER_ROUND:
                continue
            for metric in ("E_truth", "belief_rmse", "hellinger", "path_len"):
                a_map, b_map = {}, {}
                for k in keys:
                    rec_a = by_method[m_name][k]
                    a_map[k] = rec_a[metric]
                    if time_mode == "hist_plan_s":
                        t_target = rec_a["plan_s"]
                    else:
                        n_rd = runs_by_id[rec_a["run_id"]]["n_rounds"]
                        t_target = n_rd * V2_RAW_SEC_PER_ROUND[fam_m] + rec_a["sum_refine"]
                    ts = np.array([by_family_iter["lintsvec"][it][k]["plan_s"] for it in lintsvec_iters], dtype=np.float64)
                    vs = np.array([by_family_iter["lintsvec"][it][k][metric] for it in lintsvec_iters], dtype=np.float64)
                    b_map[k] = interpolate_rival_at_time(ts, vs, t_target)
                row = aoc.paired_contrast(
                    f"eqtime_{time_mode}:{m_name}_vs_lintsvec_interp:{metric}",
                    a_map,
                    b_map,
                    family=f"C18_{time_mode}_{metric}",
                    merge_a_greek=True,
                    n_boot=n_boot,
                    better_lower=(metric != "path_len"),
                )
                row["metric"] = metric
                row["mode"] = f"eqtime_{time_mode}"
                contrast_rows.append(row)

    # 2. Direct discrete paired contrasts (with equal-length prefix-trimmed E_truth!)
    discrete_pairs = [
        ("unet630@0", "lintsvec@500"),
        ("unet630@0", "lintsvec@1000"),
        ("unet630@25", "lintsvec@500"),
        ("dit630@0", "lintsvec@100"),
        ("dit630@0", "lintsvec@500"),
        ("dit630@0", "lintsvec@1000"),
        ("dit630@25", "lintsvec@500"),
        ("dit630@0", "linadam@100"),
        ("dit630@0", "linadam@500"),
        ("unet630@0", "linadam@100"),
        ("unet630@0", "linadam@500"),
        ("dit630@0", "dit630@25"),
        ("unet630@0", "unet630@25"),
    ]
    for ma, mb in discrete_pairs:
        add_pair_contrasts(contrast_rows, "discrete", "C18_discrete", ma, mb, do_prefix=True)

    aoc.apply_holm_by_family(contrast_rows)

    write_csv(out_dir / "c18_sweep_summary.csv", summary_rows)
    write_csv(out_dir / "c18_paired_contrasts.csv", contrast_rows)
    return {
        "sweep_runs": len(runs_by_id),
        "sweep_methods": len(by_method),
        "max_abs_rmse_err_sweep": max_rmse_err,
        "max_abs_e_recomp_err_sweep": max_e_recomp_err,
        "summary_rows": summary_rows,
        "contrast_rows": contrast_rows,
    }


def run_c30_audit(
    out_dir: Path,
    *,
    flat3d_db: Path = DEFAULT_3D_FLAT_DB,
    flat3d_dice6_db: Path = DEFAULT_3D_DICE6_DB,
    n_boot: int = 10_000,
) -> dict:
    """Direct paired audit of RQ3 Claim C30 on 3D flat and 3D flat + dice6 archives (8,400 runs)."""
    rank_rows: list[dict] = []
    contrast_rows: list[dict] = []
    max_rmse_err = 0.0
    total_runs = 0

    for db_label, db_path in (("flat3d", flat3d_db), ("flat3d_dice6", flat3d_dice6_db)):
        with ro_db.ro_connect(db_path) as con:
            truths64 = {}
            p_truths = {}
            for shp, res, blob in con.execute("SELECT shape, res, truth FROM truths"):
                arr = np.frombuffer(blob, dtype=np.float32).reshape(res, res).copy()
                t64 = downsample_truth_to_64(arr)
                truths64[shp] = t64
                p_truths[shp] = bm.normalize_density(t64, alpha=bm.ALPHA)[0]

            rows = con.execute(
                """
                SELECT r.kernel, r.method, r.shape, r.variant, rd.path_len, rd.E_truth, rd.belief_rmse, rd.mu
                FROM runs r
                JOIN rounds rd ON r.id = rd.run_id AND rd.round = r.n_rounds - 1
                """
            ).fetchall()

        total_runs += len(rows)
        # Organize by (kernel, method) -> (shape, variant) -> metrics
        data: dict[tuple[str, str], dict[tuple[str, int], dict]] = defaultdict(dict)
        for kern, meth, shp, var, plen, e_tr, b_rmse, mu_b in rows:
            h, rmse_re = decode_hellinger_and_rmse(mu_b, truths64[shp], p_truths[shp])
            err = abs(rmse_re - float(b_rmse))
            if err > max_rmse_err:
                max_rmse_err = err
            data[(kern, meth)][(shp, int(var))] = dict(
                path_len=float(plen),
                E_truth=float(e_tr),
                belief_rmse=float(b_rmse),
                hellinger=h,
            )

        kernels = sorted({k for k, _ in data})
        for kern in kernels:
            methods = sorted(m for k, m in data if k == kern)
            # Per-unit means for ranking
            per_m_stats = []
            for m in methods:
                d = data[(kern, m)]
                by_u = defaultdict(list)
                for (shp, _var), vals in d.items():
                    by_u[canonical_val_unit(shp)].append(vals)
                units = sorted(by_u)
                row = {
                    "db": db_label,
                    "kernel": kern,
                    "method": m,
                    "n_runs": len(d),
                    "n_units": len(units),
                    "mean_path_len": float(np.mean([v["path_len"] for v in d.values()])),
                    "mean_E_truth": float(np.mean([v["E_truth"] for v in d.values()])),
                    "median_E_truth": float(np.median([np.mean([x["E_truth"] for x in by_u[u]]) for u in units])),
                    "mean_belief_rmse": float(np.mean([v["belief_rmse"] for v in d.values()])),
                    "median_belief_rmse": float(
                        np.median([np.mean([x["belief_rmse"] for x in by_u[u]]) for u in units])
                    ),
                    "mean_hellinger": float(np.mean([v["hellinger"] for v in d.values()])),
                    "median_hellinger": float(
                        np.median([np.mean([x["hellinger"] for x in by_u[u]]) for u in units])
                    ),
                }
                per_m_stats.append(row)
            # Assign ranks by median_E_truth and median_hellinger
            for metric, rk_col in (("median_E_truth", "rank_E_truth"), ("median_hellinger", "rank_hellinger")):
                order = np.argsort([r[metric] for r in per_m_stats])
                for rk, idx in enumerate(order, 1):
                    per_m_stats[idx][rk_col] = rk
            rank_rows.extend(sorted(per_m_stats, key=lambda r: r["rank_hellinger"]))

            # Paired contrasts: learned nets vs baselines
            nets = [m for m in ("dit630", "unet630", "selfsup", "dits_old") if (kern, m) in data]
            rivals = [m for m in ("lintsvec", "linadam", "tsp_fill", "lawn") if (kern, m) in data]
            for net in nets:
                for riv in rivals:
                    keys = sorted(data[(kern, net)])
                    for metric in ("E_truth", "belief_rmse", "hellinger", "path_len"):
                        a_map = {k: data[(kern, net)][k][metric] for k in keys}
                        b_map = {k: data[(kern, riv)][k][metric] for k in keys}
                        c_row = aoc.paired_contrast(
                            f"{db_label}:{kern}:{net}_vs_{riv}:{metric}",
                            a_map,
                            b_map,
                            family=f"C30_{db_label}_{kern}_{metric}",
                            merge_a_greek=True,
                            n_boot=n_boot,
                            better_lower=(metric != "path_len"),
                        )
                        c_row["db"] = db_label
                        c_row["kernel"] = kern
                        c_row["metric"] = metric
                        contrast_rows.append(c_row)

    aoc.apply_holm_by_family(contrast_rows)
    write_csv(out_dir / "c30_3d_ranking.csv", rank_rows)
    write_csv(out_dir / "c30_3d_paired_contrasts.csv", contrast_rows)
    return {
        "c30_total_runs": total_runs,
        "max_abs_rmse_err_3d": max_rmse_err,
        "rank_rows": rank_rows,
        "contrast_rows": contrast_rows,
    }


def _plot_c18_c30(
    out_path: Path,
    c18_summary: list[dict],
    c30_ranking: list[dict],
) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#cccccc",
            "axes.labelcolor": "#1A1A2E",
            "xtick.color": "#555555",
            "ytick.color": "#555555",
            "text.color": "#1A1A2E",
            "font.size": 9,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6), dpi=160)

    by_base: dict[str, list[dict]] = defaultdict(list)
    for r in c18_summary:
        by_base[r["base_method"]].append(r)
    for rows in by_base.values():
        rows.sort(key=lambda r: r["n_iters"])

    styles = {
        "lintsvec": ("#1565C0", "o-", "lintsvec (rays+TSVEC)"),
        "linadam": ("#5C85D6", "s--", "linadam (rays+Adam)"),
        "dit630": ("#00C853", "^-", "dit630 (historical init)"),
        "unet630": ("#00897B", "D-", "unet630 (historical init)"),
        "selfsup": ("#FB8C00", "v:", "selfsup"),
    }

    # Panel A: C18 E_truth vs total planning time (t_init + t_refine)
    ax = axes[0, 0]
    for bm_name, (col, sty, lbl) in styles.items():
        if bm_name not in by_base:
            continue
        rows = by_base[bm_name]
        ax.plot([r["mean_plan_s"] for r in rows], [r["mean_E_truth"] for r in rows], sty, color=col, lw=1.8, ms=5, label=lbl)
    # Mark modern V2 cached CFG=1 dit630@0 and unet630@0
    for bm_name, col, mkr in (("dit630", "#00C853", "*"), ("unet630", "#00897B", "P")):
        r0 = next((r for r in by_base.get(bm_name, []) if r["n_iters"] == 0), None)
        if r0 is not None and math.isfinite(r0["modern_v2_plan_s"]):
            ax.scatter([r0["modern_v2_plan_s"]], [r0["mean_E_truth"]], s=120, marker=mkr, color=col, edgecolor="#1A1A2E", zorder=6, label=f"{bm_name}@0 (V2 time)")
    ax.set_xscale("log")
    ax.set_xlabel("5-round planning time: sum(t_init + t_refine) [s, log]")
    ax.set_ylabel("Mean final E_truth (lower is better)")
    ax.set_title("A. C18 sweep.db (AK): E_truth vs planning time")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    # Panel B: C18 decoded Hellinger vs planning time + path length annotation
    ax = axes[0, 1]
    for bm_name, (col, sty, lbl) in styles.items():
        if bm_name not in by_base:
            continue
        rows = by_base[bm_name]
        ax.plot([r["mean_plan_s"] for r in rows], [r["median_hellinger"] for r in rows], sty, color=col, lw=1.8, ms=5, label=lbl)
    for bm_name, col, mkr in (("dit630", "#00C853", "*"), ("unet630", "#00897B", "P")):
        r0 = next((r for r in by_base.get(bm_name, []) if r["n_iters"] == 0), None)
        if r0 is not None and math.isfinite(r0["modern_v2_plan_s"]):
            ax.scatter([r0["modern_v2_plan_s"]], [r0["median_hellinger"]], s=120, marker=mkr, color=col, edgecolor="#1A1A2E", zorder=6, label=f"{bm_name}@0 (V2 time)")
    ax.set_xscale("log")
    ax.set_xlabel("5-round planning time: sum(t_init + t_refine) [s, log]")
    ax.set_ylabel("Median decoded 64x64 Hellinger (lower is better)")
    ax.set_title("B. C18 sweep.db (AK): Hellinger flips C18 (dit630@0 L=24.5 vs lintsvec L=33.4)")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    # Panels C & D: C30 3D flat and 3D flat + dice6 (E_truth vs Hellinger scatter, AK)
    offsets_c = {
        "tsp_fill": (6, 2),
        "dit630": (6, -7),
        "unet630": (6, 2),
        "lintsvec": (6, -7),
        "gpgoal": (-38, -2),
        "lawn": (6, 2),
        "dits_old": (6, 4),
        "nooffset200": (-56, 5),
        "linadam": (6, -3),
        "selfsup": (6, 3),
        "linray": (6, -2),
        "rw": (-18, -10),
    }
    offsets_d = {
        "tsp_fill": (6, 2),
        "nooffset200": (6, 2),
        "dit630": (6, -8),
        "unet630": (6, 4),
        "lintsvec": (-42, -8),
        "dits_old": (6, -1),
        "linadam": (6, 4),
        "lawn": (6, 2),
        "gpgoal": (6, 7),
        "linray": (6, 2),
        "selfsup": (6, 2),
        "rw": (-18, -10),
    }
    for ax, db_lbl, title, offs in (
        (axes[1, 0], "flat3d", "C. C30 3D flat plane (4,200 runs): E_truth vs decoded Hellinger", offsets_c),
        (axes[1, 1], "flat3d_dice6", "D. C30 3D flat + dice6 obstacles (4,200 runs): E_truth vs Hellinger", offsets_d),
    ):
        sub = [r for r in c30_ranking if r["db"] == db_lbl and r["kernel"] == "ak"]
        for r in sub:
            m = r["method"]
            if m in ("dit630", "unet630", "dits_old", "selfsup"):
                col, mk = "#00C853", "^"
            elif m in ("lintsvec", "linadam", "tsp_fill"):
                col, mk = "#1565C0", "o"
            elif m == "gpgoal":
                col, mk = "#B71C1C", "X"
            else:
                col, mk = "#757575", "s"
            ax.scatter(r["median_E_truth"], r["median_hellinger"], s=65, color=col, marker=mk, alpha=0.9)
            dx, dy = offs.get(m, (5, 3))
            ax.annotate(m, (r["median_E_truth"], r["median_hellinger"]), textcoords="offset points", xytext=(dx, dy), fontsize=7.5)
        ax.set_xlabel("Median final E_truth (AK, 24 VAL densities)")
        ax.set_ylabel("Median decoded 64x64 Hellinger (AK)")
        ax.set_title(title)
        ax.grid(True, alpha=0.2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Read-only CPU audit of teacher datasets, RQ3 C18, and C30.")
    p.add_argument("cmd", choices=("teachers", "c18", "c30", "all"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n_boot", type=int, default=10_000)
    p.add_argument("--max_train_eval", type=int, default=None)
    p.add_argument("--no_prefix", action="store_true")
    args = p.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    diag: dict[str, object] = {}

    if args.cmd in ("teachers", "all"):
        diag["teachers"] = run_teachers_audit(args.out, max_train_eval=args.max_train_eval)

    c18_res = None
    if args.cmd in ("c18", "all"):
        c18_res = run_c18_audit(args.out, n_boot=args.n_boot, check_prefix=not args.no_prefix)
        diag["c18"] = {k: v for k, v in c18_res.items() if k not in ("summary_rows", "contrast_rows")}

    c30_res = None
    if args.cmd in ("c30", "all"):
        c30_res = run_c30_audit(args.out, n_boot=args.n_boot)
        diag["c30"] = {k: v for k, v in c30_res.items() if k not in ("rank_rows", "contrast_rows")}

    if c18_res is not None and c30_res is not None:
        _plot_c18_c30(args.out / "fig_c18_c30_audit.png", c18_res["summary_rows"], c30_res["rank_rows"])

    with open(args.out / "diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)
    print(json.dumps(diag, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
