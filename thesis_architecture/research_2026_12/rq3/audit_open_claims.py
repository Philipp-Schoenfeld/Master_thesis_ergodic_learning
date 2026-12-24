"""Read-only paired audit of the remaining open RQ3 archive claims (C2, C11-C13, C29).

Reuses the shared research library (``ro_db``, ``stats``, ``belief_metrics``,
``replay_belief_metrics``) and the solver ergodic metric (``ExploreExploitErgodic``)
without touching any archived database or locked runner. Run as a module from the
repository root:

    CUDA_VISIBLE_DEVICES=-1 PYTORCH_NVML_BASED_CUDA_CHECK=1 \\
        .venv/Scripts/python.exe -m thesis_architecture.research_2026_12.rq3.audit_open_claims \\
        --out Kontext/2026-12-19_autonome_forschung/rq3_open_claims
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch

from .. import belief_metrics as bm
from .. import stats
from ..replay_belief_metrics import decode_grid, resample_bilinear
from ..ro_db import ro_connect
from ...exploration.common.metrics import path_length, trim_to_length

DEFAULT_STRESS_L40 = Path(
    "transfer/15_12_26/unpacked/2026-12-15_intermediate_dbs/"
    "evaluation_full_matrix/plots/exploration_comparison_stress_L40_with_isvgd/"
    "exploration_comparison_stress_L40_with_isvgd.db"
)
DEFAULT_STRESS_ACTIVE = Path(
    "transfer/15_12_26/unpacked/2026-12-15_intermediate_dbs/"
    "evaluation_full_matrix/plots/exploration_comparison_stress_active/"
    "exploration_comparison_stress_active.db"
)
DEFAULT_PHASE2_CSV = Path(
    "thesis_architecture/evaluation_full_matrix/phase01_multisolver/"
    "results/phase2_pilot_local_gpu/phase2_pilot.csv"
)
DEFAULT_OUT = Path("Kontext/2026-12-19_autonome_forschung/rq3_open_claims")

C2_RIVALS_FINAL = (
    "smc", "linadam_full", "lintsvec_full", "dit630",
    "unet630_isvgd", "dit630_isvgd", "tsp_fill", "gpgoal",
)
C2_RIVALS_PREFIX = ("smc", "linadam_full", "lintsvec_full", "dit630", "tsp_fill")
C29_RIVALS = (
    "lintsvec", "igreedy", "unet630", "dit630", "old500",
    "linadam", "smc", "tsp_fill", "lawn",
)


def stress_family(shape: str) -> str:
    """Return the stress family label (e.g. 'far' from 'stress_far_d0.15_s0')."""
    if shape.startswith("stress_"):
        parts = shape.split("_")
        if len(parts) >= 2:
            return parts[1]
    return shape


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"no rows to write for {path}")
    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def paired_contrast(
    label: str,
    a: dict,
    b: dict,
    *,
    family: str = "",
    merge_a_greek: bool = False,
    cluster_fn=None,
    n_boot: int = 10_000,
    seed: int = 0,
    better_lower: bool = True,
) -> dict:
    """Compute paired per-base-shape contrast A - B with cluster bootstrap, Wilcoxon, and sign-flip."""
    if set(a) != set(b):
        missing = sorted(set(a) ^ set(b), key=str)[:5]
        raise ValueError(f"{label}: unpaired keys, e.g. {missing}")
    keys = sorted(a, key=str)
    by_shape: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for k in keys:
        by_shape[k[0]].append((float(a[k]), float(b[k])))

    groups: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for shp in sorted(by_shape):
        base = "A" if merge_a_greek and shp == "greek_upper_0" else shp
        x, y = np.mean(by_shape[shp], axis=0)
        groups[base].append((float(x), float(y)))

    bases = sorted(groups)
    xy = np.array([np.mean(groups[u], axis=0) for u in bases], dtype=np.float64)
    x_u, y_u = xy[:, 0], xy[:, 1]
    diff = x_u - y_u
    if not np.all(np.isfinite(diff)):
        raise ValueError(f"{label}: non-finite paired differences")

    clusters = [cluster_fn(u) for u in bases] if cluster_fn is not None else list(bases)
    ci = stats.cluster_bootstrap_ci(diff, clusters, stat=np.median, n_boot=n_boot, seed=seed)
    wil = stats.wilcoxon_units(diff)

    cl_labels, cl_means = stats.aggregate_units(diff, clusters, how="mean")
    sf = stats.sign_flip_test(cl_means, seed=seed)

    win_u = int(np.sum(diff < 0)) if better_lower else int(np.sum(diff > 0))
    win_cl = int(np.sum(cl_means < 0)) if better_lower else int(np.sum(cl_means > 0))

    raw_a = np.array([float(a[k]) for k in keys], dtype=np.float64)
    raw_b = np.array([float(b[k]) for k in keys], dtype=np.float64)
    return {
        "contrast": label,
        "family": family,
        "n_pairs": len(keys),
        "n_units": len(bases),
        "n_clusters": len(cl_labels),
        "mean_a": float(np.mean(raw_a)),
        "mean_b": float(np.mean(raw_b)),
        "median_a": float(np.median(x_u)),
        "median_b": float(np.median(y_u)),
        "delta_median": float(np.median(diff)),
        "ci_lo": float(ci["lo"]),
        "ci_hi": float(ci["hi"]),
        "units_a_better": win_u,
        "clusters_a_better": win_cl,
        "p_wilcoxon": float(wil["p"]),
        "p_sign_flip_cluster": float(sf["p"]),
        "p_holm_wilcoxon": "",
        "p_holm_sign_flip": "",
    }


def apply_holm_by_family(rows: list[dict]) -> None:
    """Apply Holm adjustment separately within each non-empty contrast family."""
    by_fam: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        if r.get("family"):
            by_fam[r["family"]].append(idx)
    for idxs in by_fam.values():
        pw = [float(rows[i]["p_wilcoxon"]) for i in idxs]
        ps = [float(rows[i]["p_sign_flip_cluster"]) for i in idxs]
        hw = stats.holm(pw)["p_adj"]
        hs = stats.holm(ps)["p_adj"]
        for i, aw, as_ in zip(idxs, hw, hs):
            rows[i]["p_holm_wilcoxon"] = float(aw)
            rows[i]["p_holm_sign_flip"] = float(as_)


def audit_c2(
    db_path: Path,
    *,
    n_boot: int = 10_000,
    check_prefix: bool = True,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Audit C2 on stress_L40_with_isvgd.db (126 stress shapes x 2 variants, GT setting)."""
    sys.path.insert(0, str(Path("thesis_architecture").resolve()))
    from evaluation_full_matrix.metrics_explore_exploit import ExploreExploitErgodic

    final_e: dict[str, dict] = defaultdict(dict)
    final_len: dict[str, dict] = defaultdict(dict)
    final_rmse: dict[str, dict] = defaultdict(dict)
    final_swept: dict[str, dict] = defaultdict(dict)
    curves: dict[tuple[str, tuple], list[torch.Tensor]] = defaultdict(list)

    prefix_methods = {"unet630", *C2_RIVALS_PREFIX}

    with ro_connect(db_path) as con:
        truths_raw = {
            s: (int(res), np.frombuffer(t, dtype=np.float32).copy().reshape(int(res), int(res)))
            for s, res, t in con.execute("SELECT shape, res, truth FROM truths")
        }
        q = (
            "SELECT r.shape, r.variant, r.seed, r.method, r.n_rounds, "
            "rd.round, rd.E_truth, rd.path_len, rd.belief_rmse, rd.swept06, rd.segment "
            "FROM runs r JOIN rounds rd ON r.id = rd.run_id "
            "ORDER BY r.id, rd.round"
        )
        for shp, var, seed, meth, n_rnd, rnd, e_t, plen, rmse, swept, seg_blob in con.execute(q):
            key = (shp, int(var), int(seed))
            if check_prefix and meth in prefix_methods:
                curves[(meth, key)].append(
                    torch.from_numpy(np.frombuffer(seg_blob, dtype=np.float32).copy().reshape(-1, 2))
                )
            if int(rnd) == int(n_rnd) - 1:
                if key in final_e[meth]:
                    raise ValueError(f"duplicate final round for {meth} {key}")
                final_e[meth][key] = float(e_t)
                final_len[meth][key] = float(plen)
                final_rmse[meth][key] = float(rmse)
                final_swept[meth][key] = float(swept)

    # Ranking table across all methods
    ranking_rows = []
    methods = sorted(final_e)
    for meth in methods:
        by_shape_e: dict[str, list[float]] = defaultdict(list)
        by_shape_l: dict[str, list[float]] = defaultdict(list)
        by_shape_r: dict[str, list[float]] = defaultdict(list)
        by_shape_s: dict[str, list[float]] = defaultdict(list)
        for k, v in final_e[meth].items():
            by_shape_e[k[0]].append(v)
            by_shape_l[k[0]].append(final_len[meth][k])
            by_shape_r[k[0]].append(final_rmse[meth][k])
            by_shape_s[k[0]].append(final_swept[meth][k])
        shp_e = np.array([np.mean(by_shape_e[s]) for s in sorted(by_shape_e)])
        shp_l = np.array([np.mean(by_shape_l[s]) for s in sorted(by_shape_l)])
        shp_r = np.array([np.mean(by_shape_r[s]) for s in sorted(by_shape_r)])
        shp_s = np.array([np.mean(by_shape_s[s]) for s in sorted(by_shape_s)])
        ranking_rows.append({
            "method": meth,
            "n_runs": len(final_e[meth]),
            "n_shapes": len(by_shape_e),
            "mean_E_truth": float(np.mean(list(final_e[meth].values()))),
            "median_E_truth": float(np.median(shp_e)),
            "mean_path_len": float(np.mean(list(final_len[meth].values()))),
            "median_path_len": float(np.median(shp_l)),
            "mean_swept06": float(np.mean(list(final_swept[meth].values()))),
            "mean_belief_rmse": float(np.mean(list(final_rmse[meth].values()))),
        })
    ranking_rows.sort(key=lambda r: r["median_E_truth"])
    for rank, r in enumerate(ranking_rows, 1):
        r["rank_median_E_truth"] = rank
    by_mean = sorted(ranking_rows, key=lambda r: r["mean_E_truth"])
    for rank, r in enumerate(by_mean, 1):
        r["rank_mean_E_truth"] = rank

    # Paired contrasts (final E_truth + path_len)
    contrast_rows = []
    for rival in C2_RIVALS_FINAL:
        if rival not in final_e:
            continue
        contrast_rows.append(
            paired_contrast(
                f"c2_final:unet630_vs_{rival}",
                final_e["unet630"],
                final_e[rival],
                family="C2_final",
                cluster_fn=stress_family,
                n_boot=n_boot,
                better_lower=True,
            )
        )
        contrast_rows.append(
            paired_contrast(
                f"c2_len:unet630_vs_{rival}",
                final_len["unet630"],
                final_len[rival],
                family="",
                cluster_fn=stress_family,
                n_boot=n_boot,
                better_lower=True,
            )
        )

    # Bonus C25 check on 126 stress shapes: isvgd vs base
    for base_m, isvgd_m in (("unet630", "unet630_isvgd"), ("dit630", "dit630_isvgd")):
        if base_m in final_e and isvgd_m in final_e:
            contrast_rows.append(
                paired_contrast(
                    f"c25_stress:{isvgd_m}_vs_{base_m}",
                    final_e[isvgd_m],
                    final_e[base_m],
                    family="C25_stress",
                    cluster_fn=stress_family,
                    n_boot=n_boot,
                    better_lower=True,
                )
            )

    # Equal-length prefix trimming for unet630 vs key rivals
    max_recomp_err = 0.0
    prefix_pairs_checked = 0
    prefix_deltas_by_rival: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    if check_prefix:
        ee = ExploreExploitErgodic(device="cpu")
        targets = {
            s: ee.target_coeffs(torch.from_numpy(arr))
            for s, (_res, arr) in truths_raw.items()
        }
        full_paths: dict[tuple[str, tuple], torch.Tensor] = {}
        full_lens: dict[tuple[str, tuple], float] = {}
        for mk, segs in curves.items():
            cat = torch.cat(segs, dim=0)
            full_paths[mk] = cat
            full_lens[mk] = float(path_length(cat))
            # Verify recomputed full-path E_truth against stored final E_truth
            m, key = mk
            recomp = float(ee.score(cat, targets[key[0]])["E_ergodic_total"])
            err = abs(recomp - final_e[m][key])
            if err > max_recomp_err:
                max_recomp_err = err
            if err > 2e-4 and err / max(abs(final_e[m][key]), 1e-8) > 2e-4:
                raise AssertionError(
                    f"stored E_truth mismatch for {m} {key}: stored={final_e[m][key]} recomp={recomp}"
                )

        for rival in C2_RIVALS_PREFIX:
            if rival not in final_e:
                continue
            left, right = {}, {}
            for key in sorted(final_e["unet630"]):
                pa = full_paths[("unet630", key)]
                pb = full_paths[(rival, key)]
                la = full_lens[("unet630", key)]
                lb = full_lens[(rival, key)]
                common = min(la, lb)
                ca = pa if abs(la - common) < 1e-7 else trim_to_length(pa, common)
                cb = pb if abs(lb - common) < 1e-7 else trim_to_length(pb, common)
                if abs(float(path_length(ca)) - common) > 1e-3 or abs(float(path_length(cb)) - common) > 1e-3:
                    raise AssertionError(f"trim length mismatch for {rival} {key}")
                va = float(ee.score(ca, targets[key[0]])["E_ergodic_total"])
                vb = float(ee.score(cb, targets[key[0]])["E_ergodic_total"])
                left[key] = va
                right[key] = vb
                prefix_deltas_by_rival[rival][key[0]].append(va - vb)
                prefix_pairs_checked += 1
            contrast_rows.append(
                paired_contrast(
                    f"c2_prefix:unet630_vs_{rival}",
                    left,
                    right,
                    family="C2_prefix",
                    cluster_fn=stress_family,
                    n_boot=n_boot,
                    better_lower=True,
                )
            )

    apply_holm_by_family(contrast_rows)

    # Family breakdown table
    family_rows = []
    fams = sorted({stress_family(s) for s in truths_raw})
    key_methods = [m for m in ("unet630", "dit630", "smc", "linadam_full", "lintsvec_full", "tsp_fill") if m in final_e]
    for fam in fams:
        fam_shapes = sorted(s for s in truths_raw if stress_family(s) == fam)
        row: dict[str, object] = {"stress_family": fam, "n_shapes": len(fam_shapes)}
        for m in key_methods:
            vals = [
                float(np.mean([v for k, v in final_e[m].items() if k[0] == s]))
                for s in fam_shapes
            ]
            row[f"med_E_{m}"] = float(np.median(vals))
        for rival in C2_RIVALS_PREFIX:
            if rival in prefix_deltas_by_rival:
                dvals = [float(np.mean(prefix_deltas_by_rival[rival][s])) for s in fam_shapes]
                row[f"med_prefix_delta_unet630_vs_{rival}"] = float(np.median(dvals))
        family_rows.append(row)

    diag = {
        "c2_max_recomputed_E_truth_diff": float(max_recomp_err),
        "c2_prefix_pairs_checked": int(prefix_pairs_checked),
        "c2_n_shapes": len(truths_raw),
        "c2_n_families": len(fams),
    }
    return ranking_rows, contrast_rows, family_rows, diag


def audit_c29(
    db_path: Path,
    *,
    n_boot: int = 10_000,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Audit C29 on exploration_comparison_stress_active.db (126 shapes x 2 vars x 2 kernels)."""
    data: dict[tuple[str, str], dict[str, dict]] = defaultdict(lambda: defaultdict(dict))
    max_rmse_diff = 0.0
    n_final_decoded = 0

    with ro_connect(db_path) as con:
        truths_raw = {
            s: np.frombuffer(t, dtype=np.float32).astype(np.float64).reshape(int(res), int(res))
            for s, res, t in con.execute("SELECT shape, res, truth FROM truths")
        }
        truth_64: dict[str, np.ndarray] = {}
        truth_norm: dict[str, np.ndarray] = {}

        q = (
            "SELECT r.kernel, r.method, r.shape, r.variant, r.seed, "
            "rd.E_truth, rd.belief_rmse, rd.belief_tv, rd.swept06, rd.path_len, rd.mu "
            "FROM runs r JOIN rounds rd ON r.id = rd.run_id "
            "WHERE rd.round = r.n_rounds - 1 "
            "ORDER BY r.id"
        )
        for kern, meth, shp, var, seed, e_t, st_rmse, tv, swept, plen, mu_blob in con.execute(q):
            mu = decode_grid(mu_blob, dtype=np.float16)
            g = mu.shape[0]
            if shp not in truth_64:
                t64 = resample_bilinear(truths_raw[shp], g)
                truth_64[shp] = t64
                truth_norm[shp] = bm.normalize_density(t64)
            re_rmse = bm.belief_rmse(mu, truth_64[shp])
            diff_rmse = abs(re_rmse - float(st_rmse))
            if diff_rmse > max_rmse_diff:
                max_rmse_diff = diff_rmse
            if diff_rmse > 1e-3:
                raise AssertionError(
                    f"belief_rmse mismatch for {kern} {meth} {shp}: stored={st_rmse} recomp={re_rmse}"
                )
            h_val = bm.hellinger(bm.normalize_density(mu), truth_norm[shp])
            n_final_decoded += 1

            key = (shp, int(var), int(seed))
            for metric_name, val in (
                ("E_truth", float(e_t)),
                ("belief_rmse", float(st_rmse)),
                ("hellinger", float(h_val)),
                ("belief_tv", float(tv)),
                ("swept06", float(swept)),
                ("path_len", float(plen)),
            ):
                if key in data[(kern, metric_name)][meth]:
                    raise ValueError(f"duplicate final row for {kern} {meth} {key}")
                data[(kern, metric_name)][meth][key] = val

    kernels = sorted({k for k, _ in data})
    ranking_rows = []
    corr_rows = []
    contrast_rows = []

    for kern in kernels:
        methods = sorted(data[(kern, "E_truth")])
        k_rows = []
        for meth in methods:
            row: dict[str, object] = {"kernel": kern, "method": meth, "n_runs": len(data[(kern, "E_truth")][meth])}
            for mname in ("E_truth", "belief_rmse", "hellinger", "swept06", "path_len"):
                d = data[(kern, mname)][meth]
                by_s: dict[str, list[float]] = defaultdict(list)
                for k, v in d.items():
                    by_s[k[0]].append(v)
                shp_means = np.array([np.mean(by_s[s]) for s in sorted(by_s)])
                row[f"mean_{mname}"] = float(np.mean(list(d.values())))
                row[f"median_{mname}"] = float(np.median(shp_means))
            k_rows.append(row)

        for mname, rev in (("E_truth", False), ("belief_rmse", False), ("hellinger", False), ("swept06", True)):
            for agg in ("mean", "median"):
                ordered = sorted(k_rows, key=lambda r: float(r[f"{agg}_{mname}"]), reverse=rev)
                for rank, r in enumerate(ordered, 1):
                    r[f"rank_{agg}_{mname}"] = rank

        k_rows.sort(key=lambda r: int(r["rank_median_E_truth"]))
        ranking_rows.extend(k_rows)

        # Rank correlations across methods
        for subset_label, sub_rows in (
            ("all_methods", k_rows),
            ("without_gpgoal", [r for r in k_rows if r["method"] != "gpgoal"]),
        ):
            for agg in ("mean", "median"):
                et = [float(r[f"{agg}_E_truth"]) for r in sub_rows]
                for target_m in ("belief_rmse", "hellinger"):
                    tm = [float(r[f"{agg}_{target_m}"]) for r in sub_rows]
                    rho, pval = spearmanr(et, tm)
                    corr_rows.append({
                        "kernel": kern,
                        "subset": subset_label,
                        "n_methods": len(sub_rows),
                        "agg": agg,
                        "metric_y": target_m,
                        "spearman_rho": float(rho),
                        "p_value": float(pval),
                    })

        # Paired contrasts: gpgoal vs rivals
        if "gpgoal" in data[(kern, "E_truth")]:
            for mname in ("E_truth", "belief_rmse", "hellinger", "path_len"):
                fam = f"C29_{kern}_{mname}" if mname != "path_len" else ""
                for rival in C29_RIVALS:
                    if rival not in data[(kern, mname)]:
                        continue
                    contrast_rows.append(
                        paired_contrast(
                            f"c29:{kern}:{mname}:gpgoal_vs_{rival}",
                            data[(kern, mname)]["gpgoal"],
                            data[(kern, mname)][rival],
                            family=fam,
                            cluster_fn=stress_family,
                            n_boot=n_boot,
                            better_lower=True,
                        )
                    )

    apply_holm_by_family(contrast_rows)
    diag = {
        "c29_max_recomputed_rmse_diff": float(max_rmse_diff),
        "c29_final_rounds_decoded": int(n_final_decoded),
        "c29_kernels": kernels,
    }
    return ranking_rows, corr_rows, contrast_rows, diag


def audit_c11_13(
    csv_path: Path,
    *,
    n_boot: int = 10_000,
) -> tuple[list[dict], dict]:
    """Re-audit Phase-2 pilot CSV for C11, C12, C13 (25 VAL shapes -> 24 base units)."""
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    # Map (kernel, solver, method, metric) -> {(shape, variant): value}
    table: dict[tuple[str, str, str, str], dict] = defaultdict(dict)
    shapes = set()
    for r in rows:
        kern = r["kernel"]
        solv = r["solver"]
        meth = r["method"]
        key = (r["shape"], int(r["variant"]))
        shapes.add(r["shape"])
        for mname in ("swept06", "E_truth", "belief_rmse", "path_len"):
            if key in table[(kern, solv, meth, mname)]:
                raise ValueError(f"duplicate phase2 key {kern} {solv} {meth} {key}")
            table[(kern, solv, meth, mname)][key] = float(r[mname])

    kernels = sorted({r["kernel"] for r in rows})
    solvers = sorted({r["solver"] for r in rows if r["solver"] != "baseline"})

    contrast_rows = []
    for meth in ("dit630", "old500", "selfsup"):
        for mname, better_lower in (
            ("swept06", False),
            ("E_truth", True),
            ("belief_rmse", True),
            ("path_len", True),
        ):
            fam = f"P2_{meth}_{mname}" if mname != "path_len" else ""
            for kern in kernels:
                for solv in solvers:
                    a = table[(kern, solv, meth, mname)]
                    b = table[(kern, solv, "linear", mname)]
                    row = paired_contrast(
                        f"phase2:{kern}:{solv}:{mname}:{meth}_vs_linear",
                        a,
                        b,
                        family=fam,
                        merge_a_greek=True,
                        cluster_fn=None,
                        n_boot=n_boot,
                        better_lower=better_lower,
                    )
                    row["kernel"] = kern
                    row["solver"] = solv
                    row["method"] = meth
                    row["metric"] = mname
                    contrast_rows.append(row)

    # Also selfsup vs dit630 on E_truth and belief_rmse (part of C13 check)
    for mname in ("E_truth", "belief_rmse"):
        for kern in kernels:
            for solv in solvers:
                row = paired_contrast(
                    f"phase2:{kern}:{solv}:{mname}:selfsup_vs_dit630",
                    table[(kern, solv, "selfsup", mname)],
                    table[(kern, solv, "dit630", mname)],
                    family=f"P2_selfsup_vs_dit630_{mname}",
                    merge_a_greek=True,
                    cluster_fn=None,
                    n_boot=n_boot,
                    better_lower=True,
                )
                row["kernel"] = kern
                row["solver"] = solv
                row["method"] = "selfsup_vs_dit630"
                row["metric"] = mname
                contrast_rows.append(row)

    apply_holm_by_family(contrast_rows)
    diag = {
        "phase2_rows": len(rows),
        "phase2_shapes": len(shapes),
        "phase2_merged_a_greek": ("A" in shapes and "greek_upper_0" in shapes),
    }
    return contrast_rows, diag


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stress_l40_db", type=Path, default=DEFAULT_STRESS_L40)
    ap.add_argument("--stress_active_db", type=Path, default=DEFAULT_STRESS_ACTIVE)
    ap.add_argument("--phase2_csv", type=Path, default=DEFAULT_PHASE2_CSV)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n_boot", type=int, default=10_000)
    ap.add_argument("--skip_prefix", action="store_true", help="skip equal-length prefix recomputation for C2")
    args = ap.parse_args(argv)

    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite existing output dir: {args.out}")

    torch.set_num_threads(1)

    c2_rank, c2_con, c2_fam, c2_diag = audit_c2(
        args.stress_l40_db, n_boot=args.n_boot, check_prefix=not args.skip_prefix
    )
    c29_rank, c29_corr, c29_con, c29_diag = audit_c29(
        args.stress_active_db, n_boot=args.n_boot
    )
    c11_con, c11_diag = audit_c11_13(args.phase2_csv, n_boot=args.n_boot)

    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "c2_ranking.csv", c2_rank)
    write_csv(args.out / "c2_contrasts.csv", c2_con)
    write_csv(args.out / "c2_family_medians.csv", c2_fam)
    write_csv(args.out / "c29_ranking.csv", c29_rank)
    write_csv(args.out / "c29_rank_correlations.csv", c29_corr)
    write_csv(args.out / "c29_contrasts.csv", c29_con)
    write_csv(args.out / "c11_13_contrasts.csv", c11_con)

    summary_diag = {
        "stress_l40_db": str(args.stress_l40_db),
        "stress_active_db": str(args.stress_active_db),
        "phase2_csv": str(args.phase2_csv),
        "n_boot": args.n_boot,
        **c2_diag,
        **c29_diag,
        **c11_diag,
    }
    (args.out / "diagnostics.json").write_text(
        json.dumps(summary_diag, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote 7 CSVs + diagnostics.json to {args.out}")
    print(json.dumps(summary_diag, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
