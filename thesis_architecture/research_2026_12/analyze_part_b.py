"""Read-only CPU analysis for Part B confirmation experiments (#175): T1, T2, and T3.

Pre-registered Holm families (14b_test_plan.md §4 and decisions.md 02.01.2027):
  - F-B1 (m = 6): dit630_c1 vs. {tours16, tsp_2opt} on E_arclen at the calibrated
                  time horizon T_eq_adam across the 3 strata (standard, tour_weak, rings).
  - F-B1-mix (m = 2, secondary): mix1 vs. {dit630_c1, tours16} on rings at T_eq_adam
                  (paired median factor and bootstrap CI of the q90 tail ratio).
  - F-B2 (m = 2): dit630_c1 vs. tours16 on E_arclen across all 60 HOLD60 densities at the
                  equal-time Sun FM-Stein budgets matched to dit630_c1 @ 25 and @ 100.
  - Decision rule: 'prior_helps' only if p_holm < 0.05 AND 95% CI upper bound < 1.0.
    Every tested regime is reported honestly, including regimes where the prior loses.

Run from the repository root:
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_part_b.py \
        --clock_summary <dir>/clock_summary.json \
        --t1_run <dir_t1> --t2_run <dir_t2> --t3_run <dir_t3> --out <out_dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import hold60_shapes, stats  # noqa: E402

STRATA = hold60_shapes.STRATA
SECONDARY_METRICS = ("E_param", "length", "jerk_constant", "distinct_good_count", "pool_spread_rms")
ALL_METRICS = ("E_arclen", *SECONDARY_METRICS)


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _index_curves(rows: list[dict]) -> dict[tuple[str, int], dict[tuple[str, int], dict]]:
    """Index rows as (arm, iterations) -> {(shape, seed): row}."""
    idx: dict[tuple[str, int], dict[tuple[str, int], dict]] = {}
    for r in rows:
        key = (r["arm"], int(r["iterations"]))
        cell = (r["shape"], int(r["seed"]))
        bucket = idx.setdefault(key, {})
        if cell in bucket:
            raise ValueError(f"Duplicate row for {key} {cell}")
        bucket[cell] = r
    return idx


def _check_paired_starts(a_map: dict, b_map: dict, tol: float = 1e-6):
    if set(a_map) != set(b_map):
        raise ValueError(f"Unpaired keys: {len(a_map)} vs {len(b_map)}")
    for k in a_map:
        dx = abs(float(a_map[k]["start_x"]) - float(b_map[k]["start_x"]))
        dy = abs(float(a_map[k]["start_y"]) - float(b_map[k]["start_y"]))
        if not math.isfinite(dx + dy) or max(dx, dy) > tol:
            raise ValueError(f"Start mismatch on {k}: dx={dx}, dy={dy}")


def _check_hold60(idx, budgets, seeds, solver):
    """Reject jointly missing starts and mislabelled strata even when both arms match."""
    meta = hold60_shapes.metadata()
    expected = {(name, seed) for name in meta for seed in seeds}
    reference = idx[("dit630_c1", int(budgets["dit630_c1"]))]
    for arm, k in budgets.items():
        panel = idx[(arm, int(k))]
        if set(panel) != expected:
            raise ValueError(f"Incomplete HOLD60 design for {arm} at {k}")
        _check_paired_starts(panel, reference)
        for (name, _), row in panel.items():
            if (row["solver"] != (solver if int(k) else "none")
                    or any(row[key] != meta[name][key] for key in ("stratum", "subtype"))):
                raise ValueError(f"Unexpected HOLD60 labels for {name} at {k}")


def _q90_ratio_ci(vals_a: np.ndarray, vals_b: np.ndarray, n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Paired bootstrap 95% CI for q90(a) / q90(b) across independent shape units."""
    rng = np.random.default_rng(seed)
    n = len(vals_a)
    q_a = float(np.percentile(vals_a, 90))
    q_b = float(np.percentile(vals_b, 90))
    point = q_a / max(q_b, 1e-12)
    idx = rng.integers(0, n, size=(n_boot, n))
    qa_b = np.percentile(vals_a[idx], 90, axis=1)
    qb_b = np.percentile(vals_b[idx], 90, axis=1)
    ratios = qa_b / np.maximum(qb_b, 1e-12)
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    return point, float(lo), float(hi)


def _fast_unit_bootstrap_ci(values: np.ndarray, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Vectorized percentile bootstrap of the median for 1-element independent shape clusters.

    Matches `stats.cluster_bootstrap_ci(values, clusters=shapes, stat=np.median, n_boot=n_boot,
    alpha=alpha, seed=seed)` because PCG64 draws the same integers row-by-row.
    """
    v = np.asarray(values, dtype=np.float64)
    k = v.size
    if k == 0:
        raise ValueError("no values")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    reps = np.median(v[idx], axis=1)
    lo, hi = np.quantile(reps, [alpha / 2.0, 1.0 - alpha / 2.0])
    return dict(estimate=float(np.median(v)), lo=float(lo), hi=float(hi), n_units=int(k), n_clusters=int(k), n_boot=int(n_boot))


def paired_ratio_contrast(
    a_map: dict[tuple[str, int], dict],
    b_map: dict[tuple[str, int], dict],
    metric: str,
    *,
    is_count: bool = False,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict:
    """Paired comparison aggregated by independent shape unit (mean over seeds per shape).

    For positive continuous metrics: log-ratio log(a / b), reported as exp(median) with bootstrap CI
    and two-sided Wilcoxon p-value.
    For count metrics (e.g. distinct_good_count): additive difference (a - b), reported as median diff.
    """
    _check_paired_starts(a_map, b_map)
    by_shape_a: dict[str, list[float]] = {}
    by_shape_b: dict[str, list[float]] = {}
    by_shape_d: dict[str, list[float]] = {}
    for (shape, _seed) in sorted(a_map):
        va = float(a_map[(shape, _seed)][metric])
        vb = float(b_map[(shape, _seed)][metric])
        by_shape_a.setdefault(shape, []).append(va)
        by_shape_b.setdefault(shape, []).append(vb)
        if is_count:
            by_shape_d.setdefault(shape, []).append(va - vb)
        else:
            if not math.isfinite(va + vb) or va <= 0 or vb <= 0:
                raise ValueError(f"Non-positive value for log-ratio metric {metric}: {va}, {vb}")
            by_shape_d.setdefault(shape, []).append(math.log(va / vb))

    shapes = sorted(by_shape_d)
    d_unit = np.array([float(np.mean(by_shape_d[s])) for s in shapes], dtype=np.float64)
    # Per-shape representative value (geometric mean for positive metrics, arithmetic mean for counts).
    va_unit = np.array(
        [float(np.mean(by_shape_a[s])) if is_count else math.exp(float(np.mean(np.log(by_shape_a[s])))) for s in shapes],
        dtype=np.float64,
    )
    vb_unit = np.array(
        [float(np.mean(by_shape_b[s])) if is_count else math.exp(float(np.mean(np.log(by_shape_b[s])))) for s in shapes],
        dtype=np.float64,
    )
    ci = _fast_unit_bootstrap_ci(d_unit, n_boot=n_boot, seed=seed)
    w = stats.wilcoxon_units(d_unit)
    med_d = float(np.median(d_unit))

    if is_count:
        out = dict(
            n_units=len(shapes),
            n_pairs=len(a_map),
            median_a=float(np.median(va_unit)),
            median_b=float(np.median(vb_unit)),
            q90_a=float(np.percentile(va_unit, 90)),
            q90_b=float(np.percentile(vb_unit, 90)),
            effect=med_d,
            ci_lo=float(ci["lo"]),
            ci_hi=float(ci["hi"]),
            q90_ratio=math.nan,
            q90_ci_lo=math.nan,
            q90_ci_hi=math.nan,
            units_a_better=int(np.sum(d_unit > 0)),
            p_raw=float(w["p"]),
        )
    else:
        q90_r, q90_lo, q90_hi = _q90_ratio_ci(va_unit, vb_unit, n_boot=n_boot, seed=seed + 17)
        out = dict(
            n_units=len(shapes),
            n_pairs=len(a_map),
            median_a=float(np.median(va_unit)),
            median_b=float(np.median(vb_unit)),
            q90_a=float(np.percentile(va_unit, 90)),
            q90_b=float(np.percentile(vb_unit, 90)),
            effect=math.exp(med_d),
            ci_lo=math.exp(float(ci["lo"])),
            ci_hi=math.exp(float(ci["hi"])),
            q90_ratio=q90_r,
            q90_ci_lo=q90_lo,
            q90_ci_hi=q90_hi,
            units_a_better=int(np.sum(d_unit < 0)),
            p_raw=float(w["p"]),
        )
    return out


def apply_holm_and_verdict(rows: list[dict], *, family_size: int | None = None) -> list[dict]:
    """Apply Holm-Bonferroni correction and the pre-registered decision rule (14b §4)."""
    m = len(rows) if family_size is None else int(family_size)
    if m < len(rows):
        raise ValueError(f"family_size {m} < len(rows) {len(rows)}")
    p_vals = [float(r["p_raw"]) for r in rows] + [1.0] * (m - len(rows))
    adj = stats.holm(p_vals)["p_adj"][: len(rows)]
    for r, ph in zip(rows, adj):
        r["holm_m"] = m
        r["p_holm"] = float(ph)
        if r["p_holm"] < 0.05 and float(r["ci_hi"]) < 1.0:
            r["verdict"] = "prior_helps"
        elif r["p_holm"] < 0.05 and float(r["ci_lo"]) > 1.0:
            r["verdict"] = "prior_loses"
        else:
            r["verdict"] = "inconclusive"
    return rows


def _filter_stratum(cell_map: dict, stratum: str) -> dict:
    if stratum == "all":
        return dict(cell_map)
    return {k: v for k, v in cell_map.items() if v["stratum"] == stratum}


def _filter_subtype(cell_map: dict, subtype: str) -> dict:
    return {k: v for k, v in cell_map.items() if v["subtype"] == subtype}


def analyze_t1(t1_rows: list[dict], clock_summary: dict, out_dir: Path, expect_shapes: int = 60) -> dict:
    idx = _index_curves(t1_rows)
    k_eq = clock_summary["K_eq_adam"]
    shapes_seen = {r["shape"] for r in t1_rows}
    if expect_shapes and len(shapes_seen) != expect_shapes:
        raise ValueError(f"Expected {expect_shapes} shapes in T1, found {len(shapes_seen)}")
    if expect_shapes == 60:
        _check_hold60(idx, k_eq, (0, 1), "adam")

    # Primary family F-B1 (m = 6): dit630_c1 vs {tours16, tsp_2opt} at T_eq_adam across the 3 strata.
    f_b1 = []
    for stratum in STRATA:
        for opp in ("tours16", "tsp_2opt"):
            ka, kb = int(k_eq["dit630_c1"]), int(k_eq[opp])
            a_map = _filter_stratum(idx[("dit630_c1", ka)], stratum)
            b_map = _filter_stratum(idx[(opp, kb)], stratum)
            res = paired_ratio_contrast(a_map, b_map, "E_arclen")
            f_b1.append(
                dict(
                    family="F-B1",
                    stratum=stratum,
                    a="dit630_c1",
                    b=opp,
                    k_a=ka,
                    k_b=kb,
                    metric="E_arclen",
                    **res,
                )
            )
    apply_holm_and_verdict(f_b1, family_size=6)
    write_csv(out_dir / "t1_f_b1_primary.csv", f_b1)

    # Secondary family F-B1-mix (m = 2): mix1 vs {dit630_c1, tours16} on rings at T_eq_adam.
    f_mix = []
    for opp in ("dit630_c1", "tours16"):
        ka, kb = int(k_eq["mix1"]), int(k_eq[opp])
        a_map = _filter_stratum(idx[("mix1", ka)], "rings")
        b_map = _filter_stratum(idx[(opp, kb)], "rings")
        res = paired_ratio_contrast(a_map, b_map, "E_arclen")
        f_mix.append(
            dict(
                family="F-B1-mix",
                stratum="rings",
                a="mix1",
                b=opp,
                k_a=ka,
                k_b=kb,
                metric="E_arclen",
                **res,
            )
        )
    apply_holm_and_verdict(f_mix, family_size=2)
    write_csv(out_dir / "t1_f_b1_mix_rings.csv", f_mix)

    # Secondary full table: equal-time AND equal-step (0, 25, 100) contrasts across strata, all metrics & ray/mix1.
    secondary = []
    modes = [("equal_time", None), ("step_0", 0), ("step_25", 25), ("step_100", 100)]
    for mode_name, fixed_k in modes:
        for stratum in ("all", *STRATA):
            for a_arm, b_arm in (
                ("dit630_c1", "tours16"),
                ("dit630_c1", "tsp_2opt"),
                ("dit630_c1", "ray"),
                ("mix1", "tours16"),
                ("mix1", "dit630_c1"),
            ):
                ka = int(k_eq[a_arm]) if fixed_k is None else fixed_k
                kb = int(k_eq[b_arm]) if fixed_k is None else fixed_k
                if (a_arm, ka) not in idx or (b_arm, kb) not in idx:
                    continue
                a_map = _filter_stratum(idx[(a_arm, ka)], stratum)
                b_map = _filter_stratum(idx[(b_arm, kb)], stratum)
                for metric in ALL_METRICS:
                    is_cnt = metric == "distinct_good_count"
                    res = paired_ratio_contrast(a_map, b_map, metric, is_count=is_cnt)
                    secondary.append(
                        dict(
                            mode=mode_name,
                            stratum=stratum,
                            a=a_arm,
                            b=b_arm,
                            k_a=ka,
                            k_b=kb,
                            metric=metric,
                            **res,
                        )
                    )
    write_csv(out_dir / "t1_secondary_all.csv", secondary)

    # Subtype breakdown within tour_weak (far, imbalance, thin, plateau) at T_eq and K=25,100.
    subtypes = sorted({r["subtype"] for r in t1_rows if r["stratum"] == "tour_weak"})
    sub_rows = []
    for mode_name, fixed_k in (("equal_time", None), ("step_25", 25), ("step_100", 100)):
        for sub in subtypes:
            for opp in ("tours16", "tsp_2opt"):
                ka = int(k_eq["dit630_c1"]) if fixed_k is None else fixed_k
                kb = int(k_eq[opp]) if fixed_k is None else fixed_k
                if ("dit630_c1", ka) not in idx or (opp, kb) not in idx:
                    continue
                a_map = _filter_subtype(idx[("dit630_c1", ka)], sub)
                b_map = _filter_subtype(idx[(opp, kb)], sub)
                res = paired_ratio_contrast(a_map, b_map, "E_arclen")
                sub_rows.append(
                    dict(mode=mode_name, subtype=sub, a="dit630_c1", b=opp, k_a=ka, k_b=kb, metric="E_arclen", **res)
                )
    write_csv(out_dir / "t1_tour_weak_subtypes.csv", sub_rows)
    return dict(f_b1=f_b1, f_mix=f_mix, secondary=secondary, subtypes=sub_rows)


def analyze_t2(t2_rows: list[dict], clock_summary: dict, out_dir: Path, expect_shapes: int = 60) -> dict:
    idx = _index_curves(t2_rows)
    k_eq_sun = clock_summary["K_eq_sun"]
    shapes_seen = {r["shape"] for r in t2_rows}
    if expect_shapes and len(shapes_seen) != expect_shapes:
        raise ValueError(f"Expected {expect_shapes} shapes in T2, found {len(shapes_seen)}")
    if expect_shapes == 60:
        for ref in ("25", "100"):
            _check_hold60(idx, k_eq_sun[ref], (0,), "sun")

    # Primary family F-B2 (m = 2): dit630_c1 vs tours16 across all 60 HOLD60 shapes at equal-time Sun 25 & 100.
    f_b2 = []
    for k_ref in ("25", "100"):
        ka = int(k_eq_sun[k_ref]["dit630_c1"])
        kb = int(k_eq_sun[k_ref]["tours16"])
        res = paired_ratio_contrast(idx[("dit630_c1", ka)], idx[("tours16", kb)], "E_arclen")
        f_b2.append(
            dict(
                family="F-B2",
                ref_budget=int(k_ref),
                stratum="all",
                a="dit630_c1",
                b="tours16",
                k_a=ka,
                k_b=kb,
                metric="E_arclen",
                **res,
            )
        )
    apply_holm_and_verdict(f_b2, family_size=2)
    write_csv(out_dir / "t2_f_b2_primary.csv", f_b2)

    # Secondary breakdown: per stratum, additional opponents (tsp_2opt, ray, mix1), all metrics.
    sec = []
    for k_ref in ("25", "100"):
        for stratum in ("all", *STRATA):
            for a_arm, b_arm in (
                ("dit630_c1", "tours16"),
                ("dit630_c1", "tsp_2opt"),
                ("dit630_c1", "ray"),
                ("mix1", "tours16"),
            ):
                ka = int(k_eq_sun[k_ref][a_arm])
                kb = int(k_eq_sun[k_ref][b_arm])
                if (a_arm, ka) not in idx or (b_arm, kb) not in idx:
                    continue
                a_map = _filter_stratum(idx[(a_arm, ka)], stratum)
                b_map = _filter_stratum(idx[(b_arm, kb)], stratum)
                for metric in ALL_METRICS:
                    is_cnt = metric == "distinct_good_count"
                    res = paired_ratio_contrast(a_map, b_map, metric, is_count=is_cnt)
                    sec.append(
                        dict(
                            ref_budget=int(k_ref),
                            stratum=stratum,
                            a=a_arm,
                            b=b_arm,
                            k_a=ka,
                            k_b=kb,
                            metric=metric,
                            **res,
                        )
                    )
    write_csv(out_dir / "t2_secondary_all.csv", sec)
    return dict(f_b2=f_b2, secondary=sec)


def analyze_t3(t3_rows: list[dict], out_dir: Path) -> list[dict]:
    warm = [r for r in t3_rows if int(r["repeat"]) > 0]
    if not warm:
        warm = t3_rows
    groups: dict[tuple[str, int], list[dict]] = {}
    for r in warm:
        groups.setdefault((r["method"], int(r["batch_size"])), []).append(r)
    summary = []
    for (method, b), grp in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1])):
        secs = [float(r["seconds"]) for r in grp]
        dps = [float(r["densities_per_s"]) for r in grp]
        mpd = [float(r["ms_per_density"]) for r in grp]
        summary.append(
            dict(
                method=method,
                batch_size=b,
                pool=int(grp[0]["pool"]),
                workers=int(grp[0]["workers"]),
                n_warm=len(grp),
                seconds_median=float(np.median(secs)),
                densities_per_s_median=float(np.median(dps)),
                ms_per_density_median=float(np.median(mpd)),
                any_oom_chunked=int(any(int(r.get("oom_chunked", 0)) for r in grp)),
            )
        )
    write_csv(out_dir / "t3_throughput_summary.csv", summary)
    return summary


def make_figures(t1_res: dict | None, t2_res: dict | None, t3_sum: list[dict] | None, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def style(ax):
        ax.set_facecolor("white")
        ax.grid(alpha=0.2, color="#888")
        for sp in ax.spines.values():
            sp.set_color("#ccc")
        ax.tick_params(colors="#555")

    if t1_res is not None:
        rows = t1_res["f_b1"]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
        fig.patch.set_facecolor("white")
        style(ax)
        y_pos = np.arange(len(rows))
        eff = [r["effect"] for r in rows]
        lo = [r["effect"] - r["ci_lo"] for r in rows]
        hi = [r["ci_hi"] - r["effect"] for r in rows]
        colors = ["#00C853" if r["verdict"] == "prior_helps" else ("#C62828" if r["verdict"] == "prior_loses" else "#1565C0") for r in rows]
        ax.axvline(1.0, color="#555", ls="--", lw=1.2)
        for i in range(len(rows)):
            ax.errorbar(eff[i], y_pos[i], xerr=[[lo[i]], [hi[i]]], fmt="o", color=colors[i], lw=2.0, capsize=4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{r['stratum']} | vs {r['b']} ({r['k_a']}/{r['k_b']})" for r in rows], color="#1A1A2E", fontsize=9)
        ax.set_xlabel("Paired E_arclen ratio (dit630_c1 / opponent, < 1 favors prior)", color="#1A1A2E")
        ax.set_title("Part B T1 (HOLD60, Adam, equal wall-clock time): Primary Family F-B1", color="#1A1A2E")
        ax.set_xscale("log")
        fig.savefig(out_dir / "fig_part_b_t1.png", dpi=160, facecolor="white")
        plt.close(fig)

    if t2_res is not None:
        rows = [r for r in t2_res["secondary"] if r["a"] == "dit630_c1" and r["b"] == "tours16" and r["metric"] == "E_arclen"]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
        fig.patch.set_facecolor("white")
        style(ax)
        y_pos = np.arange(len(rows))
        ax.axvline(1.0, color="#555", ls="--", lw=1.2)
        for i, r in enumerate(rows):
            c = "#00C853" if r["ci_hi"] < 1.0 else ("#C62828" if r["ci_lo"] > 1.0 else "#1565C0")
            ax.errorbar(r["effect"], y_pos[i], xerr=[[r["effect"] - r["ci_lo"]], [r["ci_hi"] - r["effect"]]], fmt="o", color=c, lw=2.0, capsize=4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"Sun@{r['ref_budget']} | {r['stratum']} ({r['k_a']}/{r['k_b']})" for r in rows], color="#1A1A2E", fontsize=9)
        ax.set_xlabel("Paired E_arclen ratio (dit630_c1 / tours16, < 1 favors prior)", color="#1A1A2E")
        ax.set_title("Part B T2 (HOLD60, Sun FM-Stein, equal wall-clock time)", color="#1A1A2E")
        ax.set_xscale("log")
        fig.savefig(out_dir / "fig_part_b_t2.png", dpi=160, facecolor="white")
        plt.close(fig)

    if t3_sum:
        fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
        fig.patch.set_facecolor("white")
        style(ax)
        methods = sorted({r["method"] for r in t3_sum})
        palette = ["#00C853", "#1565C0", "#FF8F00", "#6A1B9A", "#444444", "#00838F"]
        for i, m in enumerate(methods):
            pts = sorted([r for r in t3_sum if r["method"] == m], key=lambda x: x["batch_size"])
            ax.plot([p["batch_size"] for p in pts], [p["densities_per_s_median"] for p in pts],
                    marker="o", lw=2.0, color=palette[i % len(palette)], label=m)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Batch size B (number of densities)", color="#1A1A2E")
        ax.set_ylabel("Throughput (densities / second)", color="#1A1A2E")
        ax.set_title("Part B T3: Multi-Target Generation Throughput", color="#1A1A2E")
        ax.legend(fontsize=8, frameon=True, facecolor="white")
        fig.savefig(out_dir / "fig_part_b_t3.png", dpi=160, facecolor="white")
        plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clock_summary", type=Path, required=True)
    p.add_argument("--t1_run", type=Path, default=None)
    p.add_argument("--t2_run", type=Path, default=None)
    p.add_argument("--t3_run", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--expect_shapes", type=int, default=60, help="Expected unique shapes (60 for full HOLD60, 0 to skip).")
    return p


def main() -> int:
    a = build_parser().parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    clock_summary = json.loads(a.clock_summary.read_text(encoding="utf-8"))
    t1_res = analyze_t1(read_csv(a.t1_run / "curves.csv"), clock_summary, a.out, expect_shapes=a.expect_shapes) if a.t1_run else None
    t2_res = analyze_t2(read_csv(a.t2_run / "curves.csv"), clock_summary, a.out, expect_shapes=a.expect_shapes) if a.t2_run else None
    t3_sum = analyze_t3(read_csv(a.t3_run / "throughput.csv"), a.out) if a.t3_run else None
    make_figures(t1_res, t2_res, t3_sum, a.out)
    summary = {
        "T_eq_adam_s": clock_summary["T_eq_adam_s"],
        "K_eq_adam": clock_summary["K_eq_adam"],
        "K_eq_sun": clock_summary["K_eq_sun"],
        "f_b1": t1_res["f_b1"] if t1_res else None,
        "f_b1_mix": t1_res["f_mix"] if t1_res else None,
        "f_b2": t2_res["f_b2"] if t2_res else None,
        "t3_summary": t3_sum,
    }
    (a.out / "part_b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Analysis written to {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
