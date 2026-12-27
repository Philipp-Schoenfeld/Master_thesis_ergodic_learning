"""W6 V3 (belief-guided flow matching) and E1.8 (GP-consistent greedy mutual information
baseline: gpmi1, gpmi4) synthesis, mechanism diagnostics, and publication figures.

Read-only on run directories and existing analyze_w6 / analyze_e1_gpmi outputs; CPU-only.
Does not modify any locked or fingerprinted module.

Usage:
    CUDA_VISIBLE_DEVICES=-1 PYTORCH_NVML_BASED_CUDA_CHECK=1 \\
      .venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_v3_e18_report.py v3 \\
      --base e1_1_main_val --ext e6_3_guided_val \\
      --refined_run e1_4_factorial_val \\
      --reference_out Kontext/2026-12-19_autonome_forschung/w6/v3_val \\
      --out Kontext/2026-12-19_autonome_forschung/w6/v3_report

    CUDA_VISIBLE_DEVICES=-1 PYTORCH_NVML_BASED_CUDA_CHECK=1 \\
      .venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_v3_e18_report.py e18 \\
      --base e1_1_main_val --ext e1_8_gpmi_val \\
      --reference_out Kontext/2026-12-19_autonome_forschung/runs/e1_8_gpmi_val/analysis/gpmi \\
      --out Kontext/2026-12-19_autonome_forschung/e1_8_gpmi_report
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_THESIS = _HERE.parent
_REPO = _THESIS.parent
if str(_THESIS) not in sys.path:
    sys.path.insert(0, str(_THESIS))

from research_2026_12 import analyze_e1_factorial as fac  # noqa: E402
from research_2026_12 import analyze_e1_gpmi as e18mod  # noqa: E402
from research_2026_12 import analyze_e1_stats as e1s  # noqa: E402
from research_2026_12 import analyze_w6 as w6mod  # noqa: E402
from research_2026_12.analyze_families_and_failures import shape_family  # noqa: E402

DEFAULT_RESEARCH = _REPO / "Kontext/2026-12-19_autonome_forschung"
DEFAULT_RUNS = DEFAULT_RESEARCH / "runs"

V3_METHODS_CORE = (
    "dit630g1@0",
    "dit630g0@0",
    "dit630@0",
    "dit630g1+A25",
    "dit630g0+A25",
    "dit630+A25",
)
V3_METHODS_CTX = ("igreedy", "lawn")
V3_METHODS_REF = ("dit630+A100",)

E18_METHODS_ORDER = (
    "gpmi1",
    "gpmi4",
    "igreedy",
    "dit630@0",
    "dit630+A25",
    "old500@0",
    "unet630@0",
    "lin+A100",
    "lawn",
    "cgreedy",
)

METHOD_COLORS = {
    "dit630g1@0": "#00C853",
    "dit630g0@0": "#00838F",
    "dit630@0": "#1565C0",
    "dit630g1+A25": "#2E7D32",
    "dit630g0+A25": "#006064",
    "dit630+A25": "#5E35B1",
    "dit630+A100": "#7B1FA2",
    "gpmi1": "#00C853",
    "gpmi4": "#00838F",
    "igreedy": "#D32F2F",
    "cgreedy": "#AD1457",
    "old500@0": "#1E88E5",
    "unet630@0": "#3949AB",
    "lin+A100": "#E65100",
    "lawn": "#455A64",
}

METHOD_LABELS = {
    "dit630g1@0": "dit630 guided (beta=1, @0)",
    "dit630g0@0": "dit630 control (beta=0, @0)",
    "dit630@0": "dit630 plain (@0)",
    "dit630g1+A25": "dit630 guided (beta=1, +A25)",
    "dit630g0+A25": "dit630 control (beta=0, +A25)",
    "dit630+A25": "dit630 plain (+A25)",
    "dit630+A100": "dit630 plain (+A100)",
    "gpmi1": "gpmi1 (1-step MI)",
    "gpmi4": "gpmi4 (4-step MI)",
    "igreedy": "igreedy (max var)",
    "cgreedy": "cgreedy (UCB)",
    "old500@0": "old500@0",
    "unet630@0": "unet630@0",
    "lin+A100": "lin+A100",
    "lawn": "lawnmower",
}

FAMILIES_ORDER = ("glyph", "gmm", "ana_poly", "organic")


def _write_csv(path: pathlib.Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    if fieldnames is None:
        cols: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    cols.append(k)
    else:
        cols = fieldnames
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(True, alpha=0.2, color="#999999", linestyle="-", linewidth=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cccccc")
    ax.tick_params(colors="#555555", labelsize=8)


def _read_run_from_root(runs_root: pathlib.Path, run_name: str):
    """Load manifest, analysis config, missions, horizons, rounds_info, and rounds.csv read-only."""
    d = runs_root / run_name
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    ad = d / "analysis"
    cfg = json.loads((ad / "analysis_config.json").read_text(encoding="utf-8"))
    missions = e1s.read_csv(ad / "missions.csv")
    horizons = e1s.read_csv(ad / "horizons.csv")
    ri_path = ad / "rounds_info.csv"
    rounds_info = _read_csv(ri_path) if ri_path.is_file() else []
    r_path = d / "rounds.csv"
    rounds_raw = _read_csv(r_path) if r_path.is_file() else []
    return man, cfg, missions, horizons, rounds_info, rounds_raw


def _safe_float(val) -> float:
    try:
        x = float(val)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _median_finite(vals: list[float]) -> float:
    arr = [x for x in vals if math.isfinite(x)]
    return float(np.median(arr)) if arr else float("nan")


def _mean_finite(vals: list[float]) -> float:
    arr = [x for x in vals if math.isfinite(x)]
    return float(np.mean(arr)) if arr else float("nan")


def _compare_primary_csv(
    computed: list[dict],
    ref_csv: pathlib.Path,
    key_cols: tuple[str, ...],
    num_cols: tuple[str, ...],
) -> dict:
    """Compare recomputed primary table against an existing reference CSV."""
    if not ref_csv.is_file():
        return {"checked": False, "reason": f"missing {ref_csv}"}
    ref_rows = _read_csv(ref_csv)
    by_key_ref = {tuple(r[k] for k in key_cols): r for r in ref_rows}
    by_key_new = {tuple(str(r[k]) for k in key_cols): r for r in computed}
    if set(by_key_ref) != set(by_key_new):
        return {
            "checked": True,
            "matched_keys": False,
            "missing_in_new": sorted(set(by_key_ref) - set(by_key_new)),
            "extra_in_new": sorted(set(by_key_new) - set(by_key_ref)),
        }
    max_diff = 0.0
    worst = None
    for key, r_ref in by_key_ref.items():
        r_new = by_key_new[key]
        for col in num_cols:
            if col not in r_ref or col not in r_new:
                continue
            a, b = _safe_float(r_ref[col]), _safe_float(r_new[col])
            if math.isnan(a) and math.isnan(b):
                continue
            diff = abs(a - b)
            if diff > max_diff:
                max_diff = diff
                worst = {"key": list(key), "col": col, "ref": a, "new": b, "abs_diff": diff}
    return {
        "checked": True,
        "matched_keys": True,
        "n_rows": len(computed),
        "max_abs_diff": float(max_diff),
        "worst": worst,
    }


def compute_method_summary(
    missions: list[dict],
    horizons: list[dict],
    rounds_info: list[dict[str, str]],
    rounds_raw: list[dict[str, str]],
    methods: tuple[str, ...],
    duplicates: dict[str, str],
) -> list[dict]:
    """Compute per-(kernel, method) summary across endpoints, timing (clean vs all), and info gain."""
    values = fac.endpoint_values(missions, horizons)
    by_km: dict[tuple[str, str], list[dict]] = defaultdict(list)
    contended_keys: set[tuple[str, str, str, int]] = set()
    for m in missions:
        if m["method"] not in methods:
            continue
        by_km[(m["kernel"], m["method"])].append(m)
        if bool(m.get("contended", False)):
            contended_keys.add((m["kernel"], m["method"], m["shape"], int(m["seed"])))

    h60_by_km: dict[tuple[str, str], dict[tuple[str, int], float]] = defaultdict(dict)
    for h in horizons:
        if h["method"] in methods and int(h["D"]) == 60:
            h60_by_km[(h["kernel"], h["method"])][(h["shape"], int(h["seed"]))] = float(h["hellinger"])

    ri_by_km: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rounds_info:
        if r.get("method") not in methods:
            continue
        km = (r["kernel"], r["method"])
        mk = (r["kernel"], r["method"], r["shape"], int(r["seed"]))
        is_contended = mk in contended_keys or str(r.get("contended", "")).lower() == "true"
        ri_by_km[km]["realized_len"].append(_safe_float(r.get("realized_len")))
        ri_by_km[km]["t_plan_all"].append(_safe_float(r.get("t_plan")))
        ri_by_km[km]["info_gain_per_m"].append(_safe_float(r.get("info_gain_per_m")))
        ri_by_km[km]["belief_change_per_m"].append(_safe_float(r.get("belief_change_per_m")))
        ri_by_km[km]["hellinger_drop_per_m"].append(_safe_float(r.get("hellinger_drop_per_m")))
        if not is_contended:
            ri_by_km[km]["t_plan_clean"].append(_safe_float(r.get("t_plan")))
            ri_by_km[km]["info_gain_per_s_clean"].append(_safe_float(r.get("info_gain_per_s")))

    # Fallback to rounds.csv if rounds_info.csv is absent (e.g., compact test fixtures)
    if not rounds_info and rounds_raw:
        for r in rounds_raw:
            if r.get("method") not in methods:
                continue
            km = (r["kernel"], r["method"])
            mk = (r["kernel"], r["method"], r["shape"], int(r["seed"]))
            ri_by_km[km]["realized_len"].append(_safe_float(r.get("realized_len")))
            ri_by_km[km]["t_plan_all"].append(_safe_float(r.get("t_plan")))
            if mk not in contended_keys:
                ri_by_km[km]["t_plan_clean"].append(_safe_float(r.get("t_plan")))

    rows: list[dict] = []
    for k in e1s.KERNELS:
        for m in methods:
            ms = by_km.get((k, m), [])
            if not ms:
                continue
            units, rec_u, _ = e1s.two_step_unit_means(
                {(r["shape"], int(r["seed"])): float(r["rec90"]) for r in ms}, duplicates
            )
            _, rec75_u, _ = e1s.two_step_unit_means(
                {(r["shape"], int(r["seed"])): float(r["rec75"]) for r in ms}, duplicates
            )
            row: dict = {
                "kernel": k,
                "method": m,
                "n_missions": len(ms),
                "n_units": len(units),
                "n_contended": sum(1 for r in ms if bool(r.get("contended", False))),
                "short_missions": sum(1 for r in ms if int(r["last_observed"]) < 60),
                "rec90_unit_rate": float(np.mean(rec_u)),
                "rec75_unit_rate": float(np.mean(rec75_u)),
                "mean_n_rounds": _mean_finite([_safe_float(r.get("n_rounds")) for r in ms]),
                "mean_final_dist": _mean_finite([_safe_float(r.get("final_cum_dist")) for r in ms]),
                "mean_round_len": _mean_finite(ri_by_km[(k, m)]["realized_len"]),
                "t_plan_med_all": _median_finite(ri_by_km[(k, m)]["t_plan_all"]),
                "t_plan_med_clean": _median_finite(ri_by_km[(k, m)]["t_plan_clean"]),
                "n_clean_rounds": sum(1 for x in ri_by_km[(k, m)]["t_plan_clean"] if math.isfinite(x)),
                "info_gain_per_m_med": _median_finite(ri_by_km[(k, m)]["info_gain_per_m"]),
                "info_gain_per_s_clean_med": _median_finite(ri_by_km[(k, m)]["info_gain_per_s_clean"]),
                "belief_change_per_m_med": _median_finite(ri_by_km[(k, m)]["belief_change_per_m"]),
                "hellinger_drop_per_m_med": _median_finite(ri_by_km[(k, m)]["hellinger_drop_per_m"]),
            }
            for ep in ("RMDT90", "RMDT75", "H_mean", "H_early", "H_mid", "H_late"):
                _, u, _ = e1s.two_step_unit_means(values[k, m][ep], duplicates)
                row[f"{ep}_median"] = float(np.median(u))
                row[f"{ep}_mean"] = float(np.mean(u))
            h60_map = {key: val for key, val in h60_by_km[(k, m)].items() if math.isfinite(val)}
            if h60_map:
                _, u60, _ = e1s.two_step_unit_means(h60_map, duplicates)
                row["H_60_median"] = float(np.median(u60))
                row["H_60_mean"] = float(np.mean(u60))
                row["H_60_n_units"] = len(u60)
            else:
                row["H_60_median"] = float("nan")
                row["H_60_mean"] = float("nan")
                row["H_60_n_units"] = 0
            rows.append(row)
    return rows


def compute_round_dynamics(
    missions: list[dict],
    rounds_info: list[dict[str, str]],
    rounds_raw: list[dict[str, str]],
    methods: tuple[str, ...],
    max_round: int = 11,
) -> list[dict]:
    """Per-round (0..max_round) progression of length, clean planning time, info gain, and belief state."""
    contended_keys = {
        (m["kernel"], m["method"], m["shape"], int(m["seed"]))
        for m in missions
        if bool(m.get("contended", False))
    }
    raw_by_key: dict[tuple[str, str, str, int, int], dict[str, str]] = {}
    for r in rounds_raw:
        if r.get("method") not in methods:
            continue
        rnd = int(r["round"])
        if rnd <= max_round:
            raw_by_key[(r["kernel"], r["method"], r["shape"], int(r["seed"]), rnd)] = r

    buckets: dict[tuple[str, str, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    if rounds_info:
        for r in rounds_info:
            if r.get("method") not in methods:
                continue
            rnd = int(r["round"])
            if rnd > max_round:
                continue
            k, m, s, seed = r["kernel"], r["method"], r["shape"], int(r["seed"])
            b = buckets[(k, m, rnd)]
            b["realized_len"].append(_safe_float(r.get("realized_len")))
            b["info_gain_per_m"].append(_safe_float(r.get("info_gain_per_m")))
            b["belief_change_per_m"].append(_safe_float(r.get("belief_change_per_m")))
            b["hellinger_end"].append(_safe_float(r.get("hellinger_end")))
            b["hellinger_drop_per_m"].append(_safe_float(r.get("hellinger_drop_per_m")))
            mk = (k, m, s, seed)
            is_contended = mk in contended_keys or str(r.get("contended", "")).lower() == "true"
            if not is_contended:
                b["t_plan_clean"].append(_safe_float(r.get("t_plan")))
            rr = raw_by_key.get((k, m, s, seed, rnd))
            if rr:
                b["uncertainty_proxy"].append(_safe_float(rr.get("uncertainty_proxy")))
                b["captured_mass"].append(_safe_float(rr.get("captured_mass")))
                b["neg_mass_frac"].append(_safe_float(rr.get("neg_mass_frac")))
    else:
        for (k, m, s, seed, rnd), rr in raw_by_key.items():
            b = buckets[(k, m, rnd)]
            b["realized_len"].append(_safe_float(rr.get("realized_len")))
            b["hellinger_end"].append(_safe_float(rr.get("hellinger")))
            b["uncertainty_proxy"].append(_safe_float(rr.get("uncertainty_proxy")))
            b["captured_mass"].append(_safe_float(rr.get("captured_mass")))
            b["neg_mass_frac"].append(_safe_float(rr.get("neg_mass_frac")))
            if (k, m, s, seed) not in contended_keys:
                b["t_plan_clean"].append(_safe_float(rr.get("t_plan")))

    rows: list[dict] = []
    for k in e1s.KERNELS:
        for m in methods:
            for rnd in range(max_round + 1):
                b = buckets.get((k, m, rnd))
                if not b:
                    continue
                rows.append({
                    "kernel": k,
                    "method": m,
                    "round": rnd,
                    "n_rounds_obs": len(b["realized_len"]),
                    "realized_len_med": _median_finite(b["realized_len"]),
                    "t_plan_clean_med": _median_finite(b["t_plan_clean"]),
                    "info_gain_per_m_med": _median_finite(b["info_gain_per_m"]),
                    "belief_change_per_m_med": _median_finite(b["belief_change_per_m"]),
                    "hellinger_end_med": _median_finite(b["hellinger_end"]),
                    "hellinger_drop_per_m_med": _median_finite(b["hellinger_drop_per_m"]),
                    "uncertainty_proxy_med": _median_finite(b["uncertainty_proxy"]),
                    "captured_mass_med": _median_finite(b["captured_mass"]),
                    "neg_mass_frac_med": _median_finite(b["neg_mass_frac"]),
                })
    return rows


def compute_horizon_curves(
    missions: list[dict],
    horizons: list[dict],
    methods: tuple[str, ...],
    duplicates: dict[str, str],
) -> list[dict]:
    """Unit-level H(D) median/IQR and sustained recovery survival rec90(D) over D=0..60."""
    by_kmd: dict[tuple[str, str, int], dict[tuple[str, int], float]] = defaultdict(dict)
    for h in horizons:
        if h["method"] in methods:
            v = float(h["hellinger"])
            if math.isfinite(v):
                by_kmd[(h["kernel"], h["method"], int(h["D"]))][(h["shape"], int(h["seed"]))] = v

    rec_by_km: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for m in missions:
        if m["method"] in methods:
            rec_by_km[(m["kernel"], m["method"])].append(m)

    rows: list[dict] = []
    for k in e1s.KERNELS:
        for m in methods:
            ms = rec_by_km.get((k, m), [])
            if not ms:
                continue
            for d in range(61):
                hmap = by_kmd.get((k, m, d), {})
                if hmap:
                    _, uh, _ = e1s.two_step_unit_means(hmap, duplicates)
                    h_med = float(np.median(uh))
                    h_q25 = float(np.percentile(uh, 25))
                    h_q75 = float(np.percentile(uh, 75))
                    n_h = len(uh)
                else:
                    h_med = h_q25 = h_q75 = float("nan")
                    n_h = 0
                rec_map = {
                    (r["shape"], int(r["seed"])): 1.0 if (bool(r["rec90"]) and float(r["time90"]) <= d) else 0.0
                    for r in ms
                }
                _, ur, _ = e1s.two_step_unit_means(rec_map, duplicates)
                rows.append({
                    "kernel": k,
                    "method": m,
                    "D": d,
                    "n_units_h": n_h,
                    "H_median": h_med,
                    "H_q25": h_q25,
                    "H_q75": h_q75,
                    "rec90_frac": float(np.mean(ur)),
                })
    return rows


def compute_family_breakdown(
    values: dict,
    contrasts: list[tuple[str, list[tuple[int, str]]]],
    endpoints: tuple[str, ...],
    all_shapes: set[str],
    duplicates: dict[str, str],
    n_boot: int,
) -> list[dict]:
    """Paired contrasts stratified by shape family (A/greek_upper_0 merged inside glyph)."""
    fam_shapes: dict[str, set[str]] = defaultdict(set)
    for s in all_shapes:
        fam_shapes[shape_family(s)].add(s)

    rows: list[dict] = []
    for fam in FAMILIES_ORDER:
        fshapes = fam_shapes.get(fam, set())
        if not fshapes:
            continue
        for k in e1s.KERNELS:
            for label, terms in contrasts:
                if any((k, m) not in values for _, m in terms):
                    continue
                for ep in endpoints:
                    r = fac.effect_row(
                        values, k, label, terms, ep, duplicates, n_boot, shapes=fshapes, family=f"strat_{fam}"
                    )
                    r["shape_family"] = fam
                    r["small_n"] = bool(r["n_units"] < 6)
                    rows.append(r)
    return rows


def _annotate_non_overlapping(
    ax,
    items: list[tuple[float, float, str, str]],
    *,
    x_right_factor: float = 1.15,
    min_dy_frac: float = 0.055,
) -> None:
    """Place scatter annotations to the right of clusters without vertical overlap."""
    if not items:
        return
    ys = [it[1] for it in items]
    ymin, ymax = min(ys), max(ys)
    yrange = max(ymax - ymin, 1e-6)
    min_dy = min_dy_frac * yrange
    # Separate items into left (low x, e.g. lawn) and right (high x) groups
    xs = [it[0] for it in items]
    log_xs = [math.log10(x) for x in xs]
    x_split = min(log_xs) + 0.45 * (max(log_xs) - min(log_xs)) if max(log_xs) > min(log_xs) else min(log_xs) - 1.0
    left_grp = [it for it in items if math.log10(it[0]) <= x_split]
    right_grp = [it for it in items if math.log10(it[0]) > x_split]

    all_y_pos: list[float] = list(ys)
    for grp, is_left in ((left_grp, True), (right_grp, False)):
        if not grp:
            continue
        grp_sorted = sorted(grp, key=lambda t: (t[1], t[0]))
        y_pos = [t[1] for t in grp_sorted]
        # Iterative symmetric repulsion within group
        for _ in range(40):
            moved = False
            for i in range(len(y_pos) - 1):
                gap = y_pos[i + 1] - y_pos[i]
                if gap < min_dy:
                    push = 0.5 * (min_dy - gap)
                    y_pos[i] -= push
                    y_pos[i + 1] += push
                    moved = True
            if not moved:
                break
        # Clamp top to ymax + 0.03*yrange so labels never crowd the panel title
        top_cap = ymax + 0.03 * yrange
        if y_pos[-1] > top_cap:
            shift = y_pos[-1] - top_cap
            y_pos = [yp - shift for yp in y_pos]
        all_y_pos.extend(y_pos)
        if is_left:
            for (x, y, lbl, col), yp in zip(grp_sorted, y_pos):
                ax.annotate(
                    lbl, (x, y),
                    xytext=(x * 1.12, yp), textcoords="data",
                    fontsize=6.6, color="#222222", va="center",
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6) if abs(yp - y) > 0.015 * yrange else None,
                )
        else:
            x_col = max(t[0] for t in grp_sorted) * x_right_factor
            for (x, y, lbl, col), yp in zip(grp_sorted, y_pos):
                ax.annotate(
                    lbl, (x, y),
                    xytext=(x_col, yp), textcoords="data",
                    fontsize=6.5, color="#222222", va="center",
                    arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.6, shrinkA=1, shrinkB=3),
                )
    ax.set_ylim(min(all_y_pos) - 0.06 * yrange, max(all_y_pos) + 0.06 * yrange)


def plot_v3_figure(
    horizon_rows: list[dict],
    decomp_rows: list[dict],
    summary_rows: list[dict],
    out_png: pathlib.Path,
) -> None:
    """2x2 CLAUDE.md-style figure for W6 V3 belief-guided flow matching."""
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.0), facecolor="white")
    fig.subplots_adjust(hspace=0.34, wspace=0.28, top=0.90, bottom=0.08, left=0.15, right=0.97)

    plot_methods = [
        m for m in ("dit630g1@0", "dit630g0@0", "dit630@0", "dit630g1+A25", "dit630+A25", "igreedy", "lawn")
        if any(r["method"] == m for r in horizon_rows)
    ]

    # Panels (A) RBF and (B) AK: H(D) median + IQR
    for ax, kernel, title in (
        (axes[0, 0], "rbf", "A. Belief Hellinger H(D) — Fixed RBF"),
        (axes[0, 1], "ak", "B. Belief Hellinger H(D) — Attentive Kernel"),
    ):
        _style_axis(ax)
        for m in plot_methods:
            sub = sorted([r for r in horizon_rows if r["kernel"] == kernel and r["method"] == m], key=lambda x: x["D"])
            if not sub:
                continue
            ds = np.array([r["D"] for r in sub], dtype=float)
            med = np.array([r["H_median"] for r in sub], dtype=float)
            q25 = np.array([r["H_q25"] for r in sub], dtype=float)
            q75 = np.array([r["H_q75"] for r in sub], dtype=float)
            color = METHOD_COLORS.get(m, "#333333")
            ls = "--" if "+A25" in m else (":" if m in ("igreedy", "lawn") else "-")
            lw = 2.2 if m in ("dit630g1@0", "dit630@0") else 1.6
            ax.plot(ds, med, label=METHOD_LABELS.get(m, m), color=color, linestyle=ls, linewidth=lw, alpha=0.95)
            if m in ("dit630g1@0", "dit630@0", "igreedy"):
                ax.fill_between(ds, q25, q75, color=color, alpha=0.10)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#1A1A2E", pad=8)
        ax.set_xlabel("Cumulative path distance D", fontsize=9, color="#333333")
        ax.set_ylabel("Belief Hellinger distance H(D) (lower better)", fontsize=9, color="#333333")
        ax.set_xlim(0, 60)
        if kernel == "rbf":
            ax.legend(fontsize=7.3, frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper right")

    # Panel (C): Forest plot of paired ΔRMDT90 (primary + decomposition)
    ax_c = axes[1, 0]
    _style_axis(ax_c)
    rmdt_rows = [
        r for r in decomp_rows
        if r["endpoint"] == "RMDT90"
        and r["effect"] in ("guided_vs_plain@0", "info_term@0", "target_term@0", "guided_vs_plain+A25", "info_term+A25", "guided_vs_A100")
    ]
    rmdt_rows.sort(key=lambda r: (0 if r["kernel"] == "rbf" else 1, r["effect"]))
    if rmdt_rows:
        y = np.arange(len(rmdt_rows))
        lo_x = min(r["ci_lo"] for r in rmdt_rows)
        hi_x = max(r["ci_hi"] for r in rmdt_rows)
        span = max(hi_x - lo_x, 4.0)
        x_txt = hi_x + 0.06 * span
        for i, r in enumerate(rmdt_rows):
            c = "#00C853" if r["effect"].startswith("guided_vs_plain") else ("#1565C0" if r["effect"].startswith("info_term") else "#555555")
            ax_c.errorbar(
                r["median_diff"], i,
                xerr=[[r["median_diff"] - r["ci_lo"]], [r["ci_hi"] - r["median_diff"]]],
                fmt="o", color=c, ecolor=c, elinewidth=1.6, capsize=3, markersize=5.5,
            )
            tag = ""
            if r.get("accept") is True:
                tag = " [ACC]"
            elif _safe_float(r.get("p_holm", r.get("p"))) < 0.05:
                tag = " *"
            ax_c.text(
                x_txt, i,
                f"{r['median_diff']:+.1f}{tag}",
                va="center", ha="left", fontsize=7.5, color="#1A1A2E",
            )
        ax_c.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0, alpha=0.7)
        ax_c.set_yticks(y)
        ax_c.set_yticklabels([f"{r['kernel'].upper()} · {r['effect']}" for r in rmdt_rows], fontsize=7.8)
        ax_c.invert_yaxis()
        ax_c.set_xlim(lo_x - 0.10 * span, hi_x + 0.30 * span)
    ax_c.set_title("C. Paired RMDT90 Contrasts (< 0 favors first term)", fontsize=10.5, fontweight="bold", color="#1A1A2E", pad=8)
    ax_c.set_xlabel("Paired median difference in RMDT90 (distance units)", fontsize=9, color="#333333")

    # Panel (D): Efficiency Pareto — clean t_plan (log) vs RMDT90
    ax_d = axes[1, 1]
    _style_axis(ax_d)
    ts_plotted: list[float] = []
    annot_items: list[tuple[float, float, str, str]] = []
    for r in summary_rows:
        t = _safe_float(r.get("t_plan_med_clean"))
        if not math.isfinite(t) or t <= 0:
            t = _safe_float(r.get("t_plan_med_all"))
        yval = _safe_float(r.get("RMDT90_median"))
        if not (math.isfinite(t) and t > 0 and math.isfinite(yval)):
            continue
        ts_plotted.append(t)
        marker = "o" if r["kernel"] == "ak" else "^"
        color = METHOD_COLORS.get(r["method"], "#333333")
        ax_d.scatter([t], [yval], color=color, marker=marker, s=62, edgecolors="#1A1A2E", linewidths=0.6, zorder=4)
        ig = _safe_float(r.get("info_gain_per_m_med"))
        short_m = r["method"].replace("dit630", "dit")
        lbl = f"{r['kernel']}:{short_m}" + (f" ({ig:.1f})" if math.isfinite(ig) else "")
        annot_items.append((t, yval, lbl, color))
    ax_d.set_xscale("log")
    if ts_plotted:
        ax_d.set_xlim(min(ts_plotted) * 0.72, max(ts_plotted) * 5.8)
    _annotate_non_overlapping(ax_d, annot_items, x_right_factor=1.22, min_dy_frac=0.068)
    ax_d.set_title("D. Planning Time vs RMDT90 (o=AK, ^=RBF; parens=info/m)", fontsize=10.0, fontweight="bold", color="#1A1A2E", pad=8)
    ax_d.set_xlabel("Median clean planning time per round (s, log scale)", fontsize=9, color="#333333")
    ax_d.set_ylabel("Median RMDT90 (lower better)", fontsize=9, color="#333333")

    fig.suptitle("W6 V3 · Belief-Guided Flow Matching in Blind Active Sensing (VAL)", fontsize=12.5, fontweight="bold", color="#1A1A2E", y=0.965)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_e18_figure(
    horizon_rows: list[dict],
    primary_rows: list[dict],
    gpmi4_rows: list[dict],
    summary_rows: list[dict],
    out_png: pathlib.Path,
) -> None:
    """2x2 CLAUDE.md-style figure for E1.8 GP-consistent mutual-information baseline."""
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.0), facecolor="white")
    fig.subplots_adjust(hspace=0.34, wspace=0.28, top=0.90, bottom=0.08, left=0.15, right=0.97)

    plot_methods = [
        m for m in ("gpmi1", "gpmi4", "igreedy", "dit630@0", "dit630+A25", "lin+A100", "lawn")
        if any(r["method"] == m for r in horizon_rows)
    ]

    for ax, kernel, title in (
        (axes[0, 0], "rbf", "A. Belief Hellinger H(D) — Fixed RBF"),
        (axes[0, 1], "ak", "B. Belief Hellinger H(D) — Attentive Kernel"),
    ):
        _style_axis(ax)
        for m in plot_methods:
            sub = sorted([r for r in horizon_rows if r["kernel"] == kernel and r["method"] == m], key=lambda x: x["D"])
            if not sub:
                continue
            ds = np.array([r["D"] for r in sub], dtype=float)
            med = np.array([r["H_median"] for r in sub], dtype=float)
            q25 = np.array([r["H_q25"] for r in sub], dtype=float)
            q75 = np.array([r["H_q75"] for r in sub], dtype=float)
            color = METHOD_COLORS.get(m, "#333333")
            ls = "--" if m in ("gpmi4", "dit630+A25") else (":" if m == "lawn" else "-")
            lw = 2.2 if m in ("gpmi1", "igreedy", "dit630@0") else 1.5
            ax.plot(ds, med, label=METHOD_LABELS.get(m, m), color=color, linestyle=ls, linewidth=lw, alpha=0.95)
            if m in ("gpmi1", "igreedy", "dit630@0"):
                ax.fill_between(ds, q25, q75, color=color, alpha=0.10)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#1A1A2E", pad=8)
        ax.set_xlabel("Cumulative path distance D", fontsize=9, color="#333333")
        ax.set_ylabel("Belief Hellinger distance H(D) (lower better)", fontsize=9, color="#333333")
        ax.set_xlim(0, 60)
        if kernel == "rbf":
            ax.legend(fontsize=7.4, frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper right")

    # Panel (C): Forest plot of F-E18-RMDT90 + gpmi4 vs gpmi1
    ax_c = axes[1, 0]
    _style_axis(ax_c)
    f_rows = [r for r in primary_rows if r["endpoint"] == "RMDT90"] + [
        r for r in gpmi4_rows if r["endpoint"] == "RMDT90"
    ]
    f_rows.sort(key=lambda r: (0 if r["kernel"] == "rbf" else 1, 0 if r["effect"].startswith("gpmi1") else 1, r["effect"]))
    if f_rows:
        y = np.arange(len(f_rows))
        lo_x = min(r["ci_lo"] for r in f_rows)
        hi_x = max(r["ci_hi"] for r in f_rows)
        span = max(hi_x - lo_x, 4.0)
        x_txt = hi_x + 0.06 * span
        for i, r in enumerate(f_rows):
            is_prim = r.get("family", "").startswith("F-E18")
            c = "#00C853" if is_prim else "#00838F"
            ax_c.errorbar(
                r["median_diff"], i,
                xerr=[[r["median_diff"] - r["ci_lo"]], [r["ci_hi"] - r["median_diff"]]],
                fmt="o" if is_prim else "s", color=c, ecolor=c, elinewidth=1.6, capsize=3, markersize=5.5,
            )
            star = " ***" if _safe_float(r.get("p_holm", 1.0)) < 0.001 else (
                " *" if _safe_float(r.get("p_holm", 1.0)) < 0.05 else ""
            )
            ax_c.text(x_txt, i, f"{r['median_diff']:+.1f}{star}", va="center", ha="left", fontsize=7.5, color="#1A1A2E")
        ax_c.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0, alpha=0.7)
        ax_c.set_yticks(y)
        ax_c.set_yticklabels([f"{r['kernel'].upper()} · {r['effect']}" for r in f_rows], fontsize=7.8)
        ax_c.invert_yaxis()
        ax_c.set_xlim(lo_x - 0.10 * span, hi_x + 0.30 * span)
    ax_c.set_title("C. Paired RMDT90 Contrasts (< 0 favors gpmi; * Holm<0.05)", fontsize=10.0, fontweight="bold", color="#1A1A2E", pad=8)
    ax_c.set_xlabel("Paired median difference in RMDT90 (distance units)", fontsize=9, color="#333333")

    # Panel (D): Pareto clean t_plan vs H_mean (lower better)
    ax_d = axes[1, 1]
    _style_axis(ax_d)
    ts_plotted: list[float] = []
    annot_items: list[tuple[float, float, str, str]] = []
    for r in summary_rows:
        t = _safe_float(r.get("t_plan_med_clean"))
        if not math.isfinite(t) or t <= 0:
            t = _safe_float(r.get("t_plan_med_all"))
        yval = _safe_float(r.get("H_mean_median"))
        if not (math.isfinite(t) and t > 0 and math.isfinite(yval)):
            continue
        ts_plotted.append(t)
        marker = "o" if r["kernel"] == "ak" else "^"
        color = METHOD_COLORS.get(r["method"], "#333333")
        ax_d.scatter([t], [yval], color=color, marker=marker, s=62, edgecolors="#1A1A2E", linewidths=0.6, zorder=4)
        ig = _safe_float(r.get("info_gain_per_m_med"))
        lbl = f"{r['kernel']}:{r['method']}" + (f" ({ig:.1f})" if math.isfinite(ig) else "")
        annot_items.append((t, yval, lbl, color))
    ax_d.set_xscale("log")
    if ts_plotted:
        ax_d.set_xlim(min(ts_plotted) * 0.72, max(ts_plotted) * 5.8)
    _annotate_non_overlapping(ax_d, annot_items, x_right_factor=1.22, min_dy_frac=0.058)
    ax_d.set_title("D. Planning Time vs H_mean (o=AK, ^=RBF; parens=info/m)", fontsize=10.0, fontweight="bold", color="#1A1A2E", pad=8)
    ax_d.set_xlabel("Median clean planning time per round (s, log scale)", fontsize=9, color="#333333")
    ax_d.set_ylabel("Median H_mean over D=1..60 (lower better)", fontsize=9, color="#333333")

    fig.suptitle("E1.8 · GP-Consistent Greedy Mutual Information (gpmi1 / gpmi4) vs Baselines (VAL)", fontsize=12.5, fontweight="bold", color="#1A1A2E", y=0.965)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def run_v3_report(
    base_run: str,
    ext_run: str,
    out_dir: pathlib.Path,
    *,
    refined_run: str = "",
    runs_root: pathlib.Path = DEFAULT_RUNS,
    reference_out: pathlib.Path | None = None,
    n_boot: int = 10_000,
    strict_protocol: bool = True,
) -> dict:
    """End-to-end turnkey synthesis, mechanism diagnostics, and figure for W6 V3."""
    man_a, cfg_a, ms_a, hz_a, ri_a, rr_a = _read_run_from_root(runs_root, base_run)
    man_b, cfg_b, ms_b, hz_b, ri_b, rr_b = _read_run_from_root(runs_root, ext_run)
    if strict_protocol:
        fac.check_compatible(man_a, man_b, cfg_a, cfg_b)

    missions = list(ms_a) + list(ms_b)
    horizons = list(hz_a) + list(hz_b)
    rounds_info = list(ri_a) + list(ri_b)
    rounds_raw = list(rr_a) + list(rr_b)

    has_refined = bool(refined_run)
    if has_refined:
        man_r, cfg_r, ms_r, hz_r, ri_r, rr_r = _read_run_from_root(runs_root, refined_run)
        if strict_protocol:
            fac.check_compatible(man_a, man_r, cfg_a, cfg_r)
        missions += list(ms_r)
        horizons += list(hz_r)
        rounds_info += list(ri_r)
        rounds_raw += list(rr_r)

    all_shapes = {m["shape"] for m in ms_b}
    v3_methods = V3_METHODS_CORE + (V3_METHODS_REF if has_refined else ()) + V3_METHODS_CTX
    present_methods = tuple(m for m in v3_methods if any(r["method"] == m for r in missions))

    core_cells = {
        (k, m)
        for k in e1s.KERNELS
        for _, terms in w6mod.v3_effects(refined=has_refined)
        for _, m in terms
    }
    if strict_protocol:
        short = fac.check_missions(missions, horizons, core_cells, all_shapes)
    else:
        short = {}
        for r in missions:
            cell = (r["kernel"], r["method"])
            if cell in core_cells:
                short[cell] = short.get(cell, 0) + int(r["last_observed"] < 60)

    values = fac.endpoint_values(missions, horizons)
    duplicates = e1s.DEFAULT_DUPLICATES
    primary, extra = w6mod.v3(values, duplicates, n_boot, refined=has_refined, censored=short)
    decomp = primary + extra

    summary = compute_method_summary(missions, horizons, rounds_info, rounds_raw, present_methods, duplicates)
    # Add planning time ratio vs plain counterpart for dit630 variants
    t_plain = {
        (r["kernel"], r["method"]): _safe_float(r["t_plan_med_clean"])
        for r in summary
    }
    for r in summary:
        m = r["method"]
        plain_key = (r["kernel"], "dit630@0" if "@0" in m else ("dit630+A25" if "+A25" in m else ""))
        denom = t_plain.get(plain_key, float("nan"))
        num = _safe_float(r["t_plan_med_clean"])
        r["t_plan_ratio_vs_plain"] = float(num / denom) if (math.isfinite(num) and math.isfinite(denom) and denom > 0) else float("nan")

    round_dyn = compute_round_dynamics(missions, rounds_info, rounds_raw, present_methods)
    hz_curves = compute_horizon_curves(missions, horizons, present_methods, duplicates)
    fam_contrasts = [
        ("guided_vs_plain@0", [(1, "dit630g1@0"), (-1, "dit630@0")]),
        ("info_term@0", [(1, "dit630g1@0"), (-1, "dit630g0@0")]),
        ("guided_vs_plain+A25", [(1, "dit630g1+A25"), (-1, "dit630+A25")]),
        ("info_term+A25", [(1, "dit630g1+A25"), (-1, "dit630g0+A25")]),
    ]
    fam_rows = compute_family_breakdown(values, fam_contrasts, ("RMDT90", "H_mean"), all_shapes, duplicates, n_boot)

    repro_check = {"checked": False}
    if reference_out is not None:
        repro_check = _compare_primary_csv(
            primary,
            reference_out / "v3_primary.csv",
            ("family", "kernel", "effect", "endpoint"),
            ("median_diff", "mean_diff", "mean_reduction", "p", "p_holm"),
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "v3_primary_repro.csv", primary)
    _write_csv(out_dir / "v3_decomposition.csv", decomp)
    _write_csv(out_dir / "v3_method_summary.csv", summary)
    _write_csv(out_dir / "v3_family_breakdown.csv", fam_rows)
    _write_csv(out_dir / "v3_round_dynamics.csv", round_dyn)
    _write_csv(out_dir / "v3_horizon_curves.csv", hz_curves)

    fig_path = out_dir / "fig_w6_v3_guidance.png"
    plot_v3_figure(hz_curves, decomp, summary, fig_path)

    accepted = [f"{r['kernel']}:{r['effect']}:{r['endpoint']}" for r in primary if bool(r["accept"])]
    diag = {
        "command": "v3",
        "base_run": base_run,
        "ext_run": ext_run,
        "refined_run": refined_run or None,
        "n_shapes": len(all_shapes),
        "strict_protocol": strict_protocol,
        "accepted_primary_cells": accepted,
        "accept_any": bool(accepted),
        "short_missions_core": {f"{k}:{m}": v for (k, m), v in sorted(short.items())},
        "repro_check": repro_check,
        "figure": str(fig_path),
    }
    (out_dir / "v3_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    return diag


def run_e18_report(
    base_run: str,
    ext_run: str,
    out_dir: pathlib.Path,
    *,
    runs_root: pathlib.Path = DEFAULT_RUNS,
    reference_out: pathlib.Path | None = None,
    n_boot: int = 10_000,
    strict_protocol: bool = True,
) -> dict:
    """End-to-end turnkey synthesis, mechanism diagnostics, and figure for E1.8 (gpmi1, gpmi4)."""
    man_a, cfg_a, ms_a, hz_a, ri_a, rr_a = _read_run_from_root(runs_root, base_run)
    man_b, cfg_b, ms_b, hz_b, ri_b, rr_b = _read_run_from_root(runs_root, ext_run)
    if strict_protocol:
        e18mod.check_protocol(man_a, man_b, cfg_a, cfg_b)

    ms = [r for r in ms_a if r["method"] in e18mod.REFS] + [r for r in ms_b if r["method"] in e18mod.NEW]
    hz = [r for r in hz_a if r["method"] in e18mod.REFS] + [r for r in hz_b if r["method"] in e18mod.NEW]
    ri = [r for r in ri_a if r.get("method") in e18mod.REFS] + [r for r in ri_b if r.get("method") in e18mod.NEW]
    rr = [r for r in rr_a if r.get("method") in e18mod.REFS] + [r for r in rr_b if r.get("method") in e18mod.NEW]

    all_shapes = {r["shape"] for r in ms_b}
    present_methods = tuple(m for m in E18_METHODS_ORDER if any(r["method"] == m for r in ms))
    if strict_protocol:
        fac.validate_panel(ms, hz, e18mod.NEW + e18mod.REFS, all_shapes)

    duplicates = e1s.DEFAULT_DUPLICATES
    # Keep only references present in the data when running in non-strict smoke mode
    if strict_protocol:
        tables = e18mod.analyse(ms, hz, duplicates, n_boot)
        primary = tables["e18_primary"]
        explo = tables["e18_exploratory"]
    else:
        values = fac.endpoint_values(ms, hz)
        for r in ms:
            values[r["kernel"], r["method"]].setdefault("last_observed", {})[r["shape"], r["seed"]] = r["last_observed"]
        primary, explo = [], []
        avail_prim = [b for b in e18mod.PRIMARY_REF if all((k, b) in values for k in e1s.KERNELS)]
        for ep in fac.PRIMARY:
            fam = [
                fac.effect_row(values, k, f"gpmi1_vs_{b}", [(1, "gpmi1"), (-1, b)], ep, duplicates, n_boot, family=f"F-E18-{ep}")
                for k in e1s.KERNELS for b in avail_prim
            ]
            if fam:
                h = e1s.stats.holm([r["p"] for r in fam])
                for r, p, rej in zip(fam, h["p_adj"], h["reject"]):
                    r.update(family_size=len(fam), p_holm=float(p), reject_holm=bool(rej))
                primary += fam
        if all((k, "gpmi4") in values and (k, "gpmi1") in values for k in e1s.KERNELS):
            for k in e1s.KERNELS:
                for ep in e18mod.ENDPOINTS:
                    explo.append(
                        fac.effect_row(values, k, "gpmi4_vs_gpmi1", [(1, "gpmi4"), (-1, "gpmi1")], ep, duplicates, n_boot, family="exploratory")
                    )

    values = fac.endpoint_values(ms, hz)
    summary = compute_method_summary(ms, hz, ri, rr, present_methods, duplicates)
    round_dyn = compute_round_dynamics(ms, ri, rr, present_methods)
    hz_curves = compute_horizon_curves(ms, hz, present_methods, duplicates)

    fam_contrasts = [
        ("gpmi1_vs_igreedy", [(1, "gpmi1"), (-1, "igreedy")]),
        ("gpmi1_vs_dit630@0", [(1, "gpmi1"), (-1, "dit630@0")]),
        ("gpmi1_vs_dit630+A25", [(1, "gpmi1"), (-1, "dit630+A25")]),
        ("gpmi4_vs_gpmi1", [(1, "gpmi4"), (-1, "gpmi1")]),
    ]
    fam_rows = compute_family_breakdown(values, fam_contrasts, ("RMDT90", "H_mean"), all_shapes, duplicates, n_boot)
    gpmi4_rows = [r for r in explo if r["effect"] == "gpmi4_vs_gpmi1"]

    repro_check = {"checked": False}
    if reference_out is not None:
        repro_check = _compare_primary_csv(
            primary,
            reference_out / "e18_primary.csv",
            ("family", "kernel", "effect", "endpoint"),
            ("median_diff", "mean_diff", "p", "p_holm"),
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "e18_primary_repro.csv", primary)
    _write_csv(out_dir / "e18_exploratory_repro.csv", explo)
    _write_csv(out_dir / "e18_method_summary.csv", summary)
    _write_csv(out_dir / "e18_family_breakdown.csv", fam_rows)
    _write_csv(out_dir / "e18_round_dynamics.csv", round_dyn)
    _write_csv(out_dir / "e18_horizon_curves.csv", hz_curves)

    fig_path = out_dir / "fig_e1_8_gpmi.png"
    plot_e18_figure(hz_curves, primary, gpmi4_rows, summary, fig_path)

    sig_primary = [
        f"{r['kernel']}:{r['effect']}:{r['endpoint']} ({r['median_diff']:+.3g}, p_holm={r['p_holm']:.3g})"
        for r in primary if bool(r.get("reject_holm"))
    ]
    diag = {
        "command": "e18",
        "base_run": base_run,
        "ext_run": ext_run,
        "n_shapes": len(all_shapes),
        "strict_protocol": strict_protocol,
        "significant_primary": sig_primary,
        "gpmi4_vs_gpmi1_rmdt90": [
            {
                "kernel": r["kernel"],
                "median_diff": r["median_diff"],
                "ci_lo": r["ci_lo"],
                "ci_hi": r["ci_hi"],
                "p": r["p"],
            }
            for r in gpmi4_rows if r["endpoint"] == "RMDT90"
        ],
        "repro_check": repro_check,
        "figure": str(fig_path),
    }
    (out_dir / "e18_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    return diag


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Turnkey synthesis, diagnostics, and figures for W6 V3 and E1.8.")
    ap.add_argument("command", choices=["v3", "e18"])
    ap.add_argument("--base", default="e1_1_main_val", help="base E1.1 run name")
    ap.add_argument("--ext", required=True, help="extension run name (e6_3_guided_val or e1_8_gpmi_val)")
    ap.add_argument("--refined_run", default="", help="v3 only: optional E1.4 run containing dit630+A100")
    ap.add_argument("--runs_root", type=pathlib.Path, default=DEFAULT_RUNS)
    ap.add_argument("--reference_out", type=pathlib.Path, default=None, help="optional existing primary CSV directory to cross-check")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--n_boot", type=int, default=10_000)
    ap.add_argument("--allow_partial", action="store_true", help="skip 25-shape strict completeness check (smoke/tests only)")
    a = ap.parse_args(argv)

    if a.command == "v3":
        diag = run_v3_report(
            a.base,
            a.ext,
            a.out,
            refined_run=a.refined_run,
            runs_root=a.runs_root,
            reference_out=a.reference_out,
            n_boot=a.n_boot,
            strict_protocol=not a.allow_partial,
        )
    else:
        diag = run_e18_report(
            a.base,
            a.ext,
            a.out,
            runs_root=a.runs_root,
            reference_out=a.reference_out,
            n_boot=a.n_boot,
            strict_protocol=not a.allow_partial,
        )
    print(json.dumps(diag, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
