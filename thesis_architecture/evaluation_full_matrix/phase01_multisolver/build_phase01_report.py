"""Aggregate Phase 0, Phase 1, and Phase 2 outputs into a data-driven report.

All takeaway numbers are derived directly from the CSV artifacts (never hardcoded)
so summary statements cannot drift from the tables underneath.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from scipy.stats import wilcoxon

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from build_wp1_thesis_stats import holm_bonferroni as _holm_bonferroni

BASE = _THIS_DIR / "results"
BASELINES = {"linear", "linear_L35", "random_walk"}


def _phase1_ref_is_stale(phase1_dir: Path) -> bool:
    """Detect pre-adam@1000 Phase 1 artifacts (retired tsvec@250 / tsvec@150 reference)."""
    for fname in ("phase1_static_summary.md", "phase1_ood_summary.md"):
        p = phase1_dir / fname
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        if "tsvec@250" in txt or "tsvec(arclen)` reference" in txt:
            return True
    return False


def _paired_wilcoxon(vals_a: list[float], vals_b: list[float]) -> tuple[float, float]:
    diffs = [a - b for a, b in zip(vals_a, vals_b) if not (math.isnan(a) or math.isnan(b))]
    if not diffs:
        return float("nan"), float("nan")
    med_diff = float(statistics.median(diffs))
    if all(abs(d) < 1e-12 for d in diffs):
        return med_diff, 1.0
    _, p = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
    return med_diff, float(p)


def _compute_phase2_wilcoxon(p2_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Paired Wilcoxon tests (learned vs linear) with Holm-Bonferroni per model across all (kernel, solver, metric) cells."""
    if not p2_rows:
        return []
    by_ksm: dict[tuple[str, str, str], dict[tuple[str, str], dict[str, str]]] = defaultdict(dict)
    for r in p2_rows:
        by_ksm[(r["kernel"], r["solver"], r["method"])][(r["shape"], r["variant"])] = r
    ks_pairs = sorted({(r["kernel"], r["solver"]) for r in p2_rows if r["solver"] != "baseline"})
    learned_methods = sorted({r["method"] for r in p2_rows if r["solver"] != "baseline" and r["method"] not in BASELINES})
    if not ks_pairs or not learned_methods:
        return []

    records: list[dict[str, Any]] = []
    for m in learned_methods:
        fam_raw: list[dict[str, Any]] = []
        for k, sol in ks_pairs:
            lin_map = by_ksm.get((k, sol, "linear"), {})
            m_map = by_ksm.get((k, sol, m), {})
            keys = sorted(set(m_map) & set(lin_map))
            if not keys:
                continue
            for metric, lower_better in (("E_truth", True), ("belief_rmse", True), ("swept06", False)):
                va = [_f(m_map[kk], metric) for kk in keys]
                vb = [_f(lin_map[kk], metric) for kk in keys]
                med_diff, p_raw = _paired_wilcoxon(va, vb)
                if math.isnan(med_diff) or abs(med_diff) < 1e-12:
                    favors = "tie"
                elif (med_diff < 0.0) if lower_better else (med_diff > 0.0):
                    favors = "learned"
                else:
                    favors = "linear"
                fam_raw.append({
                    "kernel": k,
                    "solver": sol,
                    "metric": metric,
                    "method": m,
                    "n": len(keys),
                    "med_diff": med_diff,
                    "favors": favors,
                    "p_raw": p_raw,
                })
        p_adj = _holm_bonferroni([x["p_raw"] for x in fam_raw])
        for rec, ph in zip(fam_raw, p_adj):
            rec["p_holm"] = ph
            rec["sig"] = (not math.isnan(ph)) and (ph < 0.05)
            rec["family_size"] = len(fam_raw)
            records.append(rec)
    records.sort(key=lambda r: (r["kernel"], r["solver"], r["metric"], r["method"]))
    return records


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _f(row: dict[str, str], key: str, default: float = float("nan")) -> float:
    raw = row.get(key, "")
    if raw in ("", None, "nan", "NaN"):
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _derive_takeaways(
    phase0_dir: Path,
    phase1_dir: Path,
    phase2_dir: Path,
    *,
    legacy_dir: Path | None = None,
    stale_ref: bool = False,
) -> list[str]:
    bullets: list[str] = []

    # 1. Metric disagreement (within-shape Spearman)
    m_rows = _read_csv(phase1_dir / "metric_integrity_within_shape.csv")
    if m_rows:
        by_src: dict[str, list[float]] = defaultdict(list)
        for r in m_rows:
            v = _f(r, "spearman_rho")
            if not math.isnan(v):
                by_src[r["source"]].append(v)
        raw_learned = {
            k.split(":", 1)[1]: statistics.mean(vs)
            for k, vs in sorted(by_src.items())
            if k.startswith("raw:") and k.split(":", 1)[1] not in BASELINES
        }
        raw_base = {
            k.split(":", 1)[1]: statistics.mean(vs)
            for k, vs in sorted(by_src.items())
            if k.startswith("raw:") and k.split(":", 1)[1] in BASELINES
        }
        if raw_learned:
            l_str = ", ".join(f"`{k}` {v:.3f}" for k, v in raw_learned.items())
            b_str = ", ".join(f"`{k}` {v:.3f}" for k, v in raw_base.items())
            reg_str = ""
            if "selection_regret" in m_rows[0]:
                reg_by_src: dict[str, list[float]] = defaultdict(list)
                for r in m_rows:
                    rv = _f(r, "selection_regret")
                    if not math.isnan(rv):
                        reg_by_src[r["source"]].append(rv)
                reg_l = {
                    k.split(":", 1)[1]: statistics.mean(vs)
                    for k, vs in sorted(reg_by_src.items())
                    if k.startswith("raw:") and k.split(":", 1)[1] not in BASELINES
                }
                if reg_l:
                    reg_str = " Mean selection regret (`E_arclen(argmin E_param) - min E_arclen`): " + ", ".join(
                        f"`{k}` {v:.3f}" for k, v in reg_l.items()
                    ) + "."
            bullets.append(
                f"1. **Metric ranking disagreement (`E_param` vs `E_arclen`):** Within-shape Spearman rho on raw candidates is {l_str} for learned priors versus {b_str} for baselines.{reg_str}"
            )

    # 2. Static 3-solver init-sensitivity (per-iteration, comparing against best non-learned baseline)
    s_rows = _read_csv(phase1_dir / "static_final.csv")
    if s_rows:
        has_ref = "ref_opt_e_arclen" in s_rows[0]
        n_shapes = len({r["shape"] for r in s_rows})
        by_sm: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for r in s_rows:
            by_sm[(r["solver"], r["method"])].append(r)
        leg_rows = _read_csv(legacy_dir / "static_final.csv") if legacy_dir is not None else []
        leg_by_sm: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for r in leg_rows:
            leg_by_sm[(r["solver"], r["method"])].append(r)
        solvers = sorted({r["solver"] for r in s_rows})
        parts = []
        for sol in solvers:
            sol_methods = {m: statistics.mean(_f(x, "e_arclen_mean") for x in rs) for (s, m), rs in by_sm.items() if s == sol}
            baselines = {m: v for m, v in sol_methods.items() if m in BASELINES}
            learned = {m: v for m, v in sol_methods.items() if m not in BASELINES}
            if not baselines or not learned:
                continue
            best_b_name, best_b_val = min(baselines.items(), key=lambda kv: kv[1])
            leg_methods = {m: statistics.mean(_f(x, "e_arclen_mean") for x in rs) for (s, m), rs in leg_by_sm.items() if s == sol}
            leg_base = {m: v for m, v in leg_methods.items() if m in BASELINES}
            leg_best_val = min(leg_base.values()) if leg_base else float("nan")
            l_bits = []
            for m, v in sorted(learned.items()):
                ratio = best_b_val / max(v, 1e-9)
                extra_bits = []
                if not math.isnan(leg_best_val) and m in leg_methods:
                    leg_ratio = leg_best_val / max(leg_methods[m], 1e-9)
                    extra_bits.append(f"arclen=False {leg_ratio:.1f}x")
                if has_ref and not stale_ref:
                    rs = by_sm[(sol, m)]
                    fail_pct = 100.0 * statistics.mean(
                        1.0 if _f(x, "e_arclen_mean") > 2.0 * max(_f(x, "ref_opt_e_arclen"), 1e-6) else 0.0
                        for x in rs
                    )
                    extra_bits.append(f"mean>2xRef={fail_pct:.0f}%")
                extra = (", " + ", ".join(extra_bits)) if extra_bits else ""
                l_bits.append(f"`{m}` {v:.3f} ({ratio:.1f}x vs `{best_b_name}` {best_b_val:.3f}{extra})")
            parts.append(f"`{sol}`: " + "; ".join(l_bits))
        if stale_ref:
            schema_note = " _[STALE pre-`adam@1000` ref: `>2xRef` omitted pending rerun]_"
        elif not has_ref:
            schema_note = " _(stale pre-`ref_iters` schema; no independent reference column in CSV)_"
        else:
            schema_note = ""
        bullets.append(
            f"2. **Static 3-solver init-sensitivity (`n={n_shapes}` shapes, fixed-budget `E_arclen` against best non-learned baseline per solver; TSVEC ratio depends on `arclen_weights`, see 1.2b{schema_note}):** "
            + " | ".join(parts)
            + "."
        )

    # 3. Closed 2D obstacle barriers (report every scenario faithfully)
    o_rows = _read_csv(phase1_dir / "hard_obstacles.csv")
    if o_rows:
        by_sc: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in o_rows:
            by_sc[r["scenario"]].append(r)
        sc_bits = []
        for sc in ("narrow_gate", "diagonal_barrier", "u_trap"):
            rs = by_sc.get(sc, [])
            if not rs:
                continue
            learned_rs = [r for r in rs if r["method"] not in BASELINES]
            base_rs = [r for r in rs if r["method"] in BASELINES]
            l_feas = [100.0 * _f(r, "feasible_rate") for r in learned_rs]
            b_feas = [100.0 * _f(r, "feasible_rate") for r in base_rs]
            def _span(v: list[float]) -> str:
                return f"`{min(v):.0f}%-{max(v):.0f}%`" if v else "`n/a`"
            sc_bits.append(f"`{sc}` learned feas {_span(l_feas)} vs baselines {_span(b_feas)}")
        bullets.append(
            "3. **Closed 2D obstacle barriers (strict physical radius `<=1e-3` + zero wall crossings):** "
            + "; ".join(sc_bits)
            + "."
        )

    # 4. Stratified OOD check (anchor on as_round_1 -> as_round_4; round 0 is a single GP-prior target)
    ood_rows = _read_csv(phase1_dir / "debt_density_ood.csv")
    if ood_rows:
        r1 = {r["model"]: r for r in ood_rows if r.get("split_label") == "as_round_1"}
        r4 = [r for r in ood_rows if r.get("split_label") == "as_round_4"]
        if r4:
            h_gap_col = "hellinger_best_gap_vs_ref" if "hellinger_best_gap_vs_ref" in r4[0] else "hellinger_gap_vs_ref"
            ea_gap_col = "e_arclen_best_gap_vs_ref" if "e_arclen_best_gap_vs_ref" in r4[0] else "e_arclen_gap_vs_ref"
            bits = []
            for r in r4:
                m = r["model"]
                h4, ea4 = _f(r, h_gap_col), _f(r, ea_gap_col)
                if m in r1:
                    h1, ea1 = _f(r1[m], h_gap_col), _f(r1[m], ea_gap_col)
                    bits.append(f"`{m}` H_gap `{h1:+.4f} -> {h4:+.4f}`, E_arc_gap `{ea1:+.2f} -> {ea4:+.2f}`")
                else:
                    bits.append(f"`{m}` H_gap `{h4:+.4f}`, E_arc_gap `{ea4:+.2f}`")
            stat_note = (
                "like-with-like best-of-k"
                if h_gap_col == "hellinger_best_gap_vs_ref"
                else "legacy mean-vs-min ref"
            )
            stale_tag = " [STALE pre-`adam@1000` ref — awaiting rerun]" if stale_ref else ""
            bullets.append(
                f"4. **Stratified active-sensing OOD (`as_round_1 -> as_round_4`; round 0 is a single GP-prior target, {stat_note}){stale_tag}:** "
                + "; ".join(bits)
                + "."
            )

    # 5. Phase 2 active-sensing pilot (Holm-adjusted paired significance per model, no post-hoc best-of-3 pooling)
    p2_rows = _read_csv(phase2_dir / "phase2_pilot.csv")
    if p2_rows:
        by_ksm: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
        for r in p2_rows:
            by_ksm[(r["kernel"], r["solver"], r["method"])].append(r)
        ks_pairs = sorted({(r["kernel"], r["solver"]) for r in p2_rows if r["solver"] != "baseline"})
        n_shapes_p2 = len({r["shape"] for r in p2_rows})
        n_vars_p2 = len({r["variant"] for r in p2_rows})
        cell_caps = [
            statistics.mean(
                100.0 * _f(x, "path_len") / max(_f(x, "target_total_len", 1.0), 1e-6)
                for x in rs
                if not math.isnan(_f(x, "target_total_len"))
            )
            for rs in by_ksm.values()
        ]
        cap_str = f"cell-mean path length `{min(cell_caps):.1f}%-{max(cell_caps):.1f}%` of cap; " if cell_caps else ""
        w_recs = _compute_phase2_wilcoxon(p2_rows)
        learned_models = sorted({r["method"] for r in w_recs})
        fam_size = w_recs[0]["family_size"] if w_recs else 0
        m_summaries = []
        for m in learned_models:
            m_recs = [r for r in w_recs if r["method"] == m]
            metric_bits = []
            for metric in ("E_truth", "belief_rmse", "swept06"):
                sub = [r for r in m_recs if r["metric"] == metric]
                wins = sum(1 for r in sub if r["sig"] and r["favors"] == "learned")
                losses = sum(1 for r in sub if r["sig"] and r["favors"] == "linear")
                ns = len(sub) - wins - losses
                metric_bits.append(f"{metric} {wins}W/{losses}L/{ns}ns")
            # Joint significance across all 3 co-primary metrics in the same cell vs directional by cell mean
            joint_sig = 0
            dir_mean = 0
            for k, sol in ks_pairs:
                cell_sub = [r for r in m_recs if r["kernel"] == k and r["solver"] == sol]
                if len(cell_sub) == 3 and all(r["sig"] and r["favors"] == "learned" for r in cell_sub):
                    joint_sig += 1
                lm_rows = by_ksm.get((k, sol, m), [])
                lin_rows = by_ksm.get((k, sol, "linear"), [])
                if lm_rows and lin_rows:
                    if (
                        statistics.mean(_f(x, "E_truth") for x in lm_rows) < statistics.mean(_f(x, "E_truth") for x in lin_rows)
                        and statistics.mean(_f(x, "belief_rmse") for x in lm_rows) < statistics.mean(_f(x, "belief_rmse") for x in lin_rows)
                        and statistics.mean(_f(x, "swept06") for x in lm_rows) > statistics.mean(_f(x, "swept06") for x in lin_rows)
                    ):
                        dir_mean += 1
            m_summaries.append(
                f"`{m}`: " + ", ".join(metric_bits) + f" (joint-sig all-3: {joint_sig}/{len(ks_pairs)}, directional by mean: {dir_mean}/{len(ks_pairs)})"
            )
        bullets.append(
            f"5. **Phase 2 active-sensing (`n={n_shapes_p2}` shapes x `{n_vars_p2}` variant, paired Wilcoxon vs `linear`, Holm-Bonferroni per model across {fam_size} cell-metric tests, `alpha=0.05`):** "
            f"{cap_str}" + "; ".join(m_summaries) + "."
        )

    # 6. Phase 0 GPU/CPU latency summary if present
    p0_rows = _read_csv(phase0_dir / "fewstep_sweep.csv")
    if p0_rows:
        by_ms: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
        for r in p0_rows:
            by_ms[(r["model"], int(float(r["steps"])))].append(r)
        p0_bits = []
        for m in sorted({r["model"] for r in p0_rows}):
            target_step = 1 if m == "selfsup" else 16
            rs = by_ms.get((m, target_step))
            if rs:
                w = statistics.mean(_f(x, "wall_ms") for x in rs)
                h = statistics.mean(_f(x, "hellinger_mean") for x in rs)
                p0_bits.append(f"`{m}@{target_step}`: {w:.1f} ms (H={h:.4f})")
        if p0_bits:
            bullets.insert(0, "0. **Phase 0.2 latency snapshot:** " + ", ".join(p0_bits) + ".")

    return bullets


def _arclen_ablation_section(arclen_dir: Path, legacy_dir: Path) -> list[str]:
    """Compare A2a (arclen_weights=True) vs A2b (arclen_weights=False) on both E_arclen and E_param."""
    r_on = _read_csv(arclen_dir / "static_final.csv")
    r_off = _read_csv(legacy_dir / "static_final.csv")
    if not r_on or not r_off:
        missing = [str(p) for p, rows in ((arclen_dir / "static_final.csv", r_on), (legacy_dir / "static_final.csv", r_off)) if not rows]
        return [
            "## Phase 1.2b — Controlled `arclen_weights` On vs Off Ablation",
            "",
            f"_Not generated (missing {', '.join(missing)})._",
        ]
    on_map = {(r["shape"], r["solver"], r["method"]): r for r in r_on}
    off_map = {(r["shape"], r["solver"], r["method"]): r for r in r_off}
    common = sorted(set(on_map) & set(off_map))
    if not common:
        return []
    hash_checked, hash_match = 0, 0
    for k in common:
        h1, h2 = on_map[k].get("init_hash", ""), off_map[k].get("init_hash", "")
        if h1 and h2:
            hash_checked += 1
            if h1 == h2:
                hash_match += 1
    lines = [
        "## Phase 1.2b — Controlled `arclen_weights` On vs Off Ablation (Identical Initializations)",
        "",
        f"Init-curve hash parity across matched `(shape, solver, method)` rows: `{hash_match}/{hash_checked}` identical.",
        "",
        "| Solver | Method | N | E_arclen (arclen=True) | E_arclen (arclen=False) | Delta E_arc | E_param (arclen=True) | E_param (arclen=False) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    sm_pairs = sorted({(k[1], k[2]) for k in common})
    for sol, m in sm_pairs:
        ks = [k for k in common if k[1] == sol and k[2] == m]
        ea_on = statistics.mean(_f(on_map[k], "e_arclen_mean") for k in ks)
        ea_off = statistics.mean(_f(off_map[k], "e_arclen_mean") for k in ks)
        ep_on = statistics.mean(_f(on_map[k], "e_param_mean") for k in ks)
        ep_off = statistics.mean(_f(off_map[k], "e_param_mean") for k in ks)
        lines.append(
            f"| `{sol}` | `{m}` | {len(ks)} | {ea_on:.4f} | {ea_off:.4f} | {ea_on - ea_off:+.4f} | {ep_on:.4f} | {ep_off:.4f} |"
        )
    return lines


def _tsvec_trace_diagnostic(phase1_dir: Path) -> list[str]:
    """Quantify minimum vs final E_arclen along TSVEC iteration traces (flags over-iteration drift)."""
    t_rows = _read_csv(phase1_dir / "static_traces.csv")
    if not t_rows:
        return []
    by_mi: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in t_rows:
        if r.get("solver") != "tsvec":
            continue
        by_mi[(r["method"], int(float(r["iter"])))].append(_f(r, "e_arclen_mean"))
    methods = sorted({m for m, _ in by_mi})
    if not methods:
        return []
    summary_rows = []
    for m in methods:
        iters = sorted(it for mm, it in by_mi if mm == m)
        means = [(it, statistics.mean(by_mi[(m, it)])) for it in iters]
        init_e = means[0][1]
        best_it, min_e = min(means, key=lambda kv: kv[1])
        final_it, fin_e = means[-1]
        summary_rows.append((m, init_e, min_e, best_it, final_it, fin_e))
    learned_best_its = [r[3] for r in summary_rows if r[0] not in BASELINES]
    max_it = max(r[4] for r in summary_rows)
    if learned_best_its:
        lo_it, hi_it = min(learned_best_its), max(learned_best_its)
        span_txt = f"{lo_it}" if lo_it == hi_it else f"{lo_it}-{hi_it}"
        intro = (
            f"Fixed-step `tsvec(arclen, beta=1)` reaches its lowest mean `E_arclen` for learned priors at "
            f"iteration {span_txt} before SVGD repulsion causes gradual upward drift through iteration {max_it}:"
        )
    else:
        intro = f"Fixed-step `tsvec(arclen, beta=1)` minimum vs final `E_arclen` through iteration {max_it}:"
    lines = [
        "## Phase 1.2c — TSVEC Convergence Trace Diagnostic (Best Iteration vs Final Iteration)",
        "",
        intro,
        "",
        "| Method | Init E_arc (iter 0) | Min Mean E_arc | Best Iter | Final E_arc (max iter) | Drift (Final - Min) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m, init_e, min_e, best_it, final_it, fin_e in summary_rows:
        lines.append(
            f"| `{m}` | {init_e:.4f} | {min_e:.4f} | {best_it} | {fin_e:.4f} (it={final_it}) | {fin_e - min_e:+.4f} |"
        )
    return lines


def _phase2_wilcoxon_section(phase2_dir: Path) -> list[str]:
    """Paired Wilcoxon + Holm-Bonferroni tests for Phase 2 learned models vs linear baseline."""
    p2_rows = _read_csv(phase2_dir / "phase2_pilot.csv")
    records = _compute_phase2_wilcoxon(p2_rows)
    if not records:
        return []
    fam_size = records[0]["family_size"]
    lines = [
        "## Phase 2b — Paired Wilcoxon + Holm-Bonferroni Tests (`learned` vs `linear`, Co-Primary Metrics)",
        "",
        f"Each row pairs `(shape, variant)` strictly within the same `(kernel, solver)` cell; Holm-Bonferroni correction is applied **per learned model across all {fam_size} `(kernel, solver, metric)` tests** (`alpha = 0.05`). Negative `Med Diff` favors the learned model for `E_truth` and `belief_rmse`; positive `Med Diff` favors the learned model for `swept06`.",
        "",
        "| Kernel | Solver | Metric | Learned vs `linear` | N | Med Diff | Favors | p_raw | p_holm | Sig |",
        "|---|---|---|---|---:|---:|:---:|---:|---:|:---:|",
    ]
    for r in records:
        sig = "yes" if r["sig"] else "no"
        fmt_d = f"{r['med_diff']:+.4f}" if r["metric"] != "E_truth" else f"{r['med_diff']:+.3f}"
        lines.append(
            f"| `{r['kernel']}` | `{r['solver']}` | `{r['metric']}` | `{r['method']}` | {r['n']} | {fmt_d} | {r['favors']} | {r['p_raw']:.2e} | {r['p_holm']:.2e} | {sig} |"
        )
    return lines


def build_report(mode: str) -> Path:
    legacy_dir: Path | None = None
    stale_ref = False
    if mode == "local_gpu":
        p0_dir = BASE / "phase0_fewstep_local_gpu"
        p1_dir = BASE / "phase1_init_sensitivity_local_gpu_arclen"
        legacy_dir = BASE / "phase1_init_sensitivity_local_gpu_legacy"
        p2_dir = BASE / "phase2_pilot_local_gpu"
        stale_ref = _phase1_ref_is_stale(p1_dir)
        if stale_ref:
            title = "# [INTERIM — PRE-ADAM-REFERENCE PHASE 1] Phase 0–2 Local GPU Report (RTX 2070 SUPER)"
            scope_lines = [
                "- **Stale-reference notice:** Embedded Phase 1 (`phase1_init_sensitivity_local_gpu_arclen`, `phase1_init_sensitivity_local_gpu_legacy`) still uses the retired `tsvec@250`/`tsvec@150` reference rather than `adam@1000` (`beta=100`). All `>2xRefBest` columns and Phase 1.4 OOD reference gaps are stale until the active `adam@1000` local GPU rerun finishes.",
                "- Phase 2 (`phase2_pilot_local_gpu`) does not depend on the Phase 1 reference and is complete (`25` shapes x `1` variant).",
                "- Primary U-Net is `old500` (recorded user choice in `best_models.json`); `unet630` appears only as a labelled Phase 0.2 ablation.",
                "- All summary bullets below are computed directly from the CSV artifacts.",
            ]
        else:
            title = "# Phase 0–2 Final Local GPU Report (RTX 2070 SUPER)"
            scope_lines = [
                "- Generated from fresh local CUDA runs (`phase0_fewstep_local_gpu`, `phase1_init_sensitivity_local_gpu_arclen`, `phase1_init_sensitivity_local_gpu_legacy`, `phase2_pilot_local_gpu`) with converged `adam@1000` (`beta=100`) Phase 1 reference.",
                "- Primary U-Net is `old500` (recorded user choice in `best_models.json`); `unet630` appears only as a labelled Phase 0.2 ablation.",
                "- All summary bullets below are computed directly from the CSV artifacts.",
            ]
        report_path = BASE / "phase01_local_gpu_final_report.md"
    elif mode == "gpu":
        p0_dir = BASE / "phase0_fewstep_gpu"
        p1_dir = BASE / "phase1_init_sensitivity_gpu_arclen"
        p2_dir = BASE / "phase2_pilot_gpu"
        title = "# Phase 0–2 Local GPU Report (RTX 2070 SUPER, Earlier Pre-Fix Run)"
        scope_lines = [
            "- Generated from earlier local CUDA runs (`phase0_fewstep_gpu`, `phase1_init_sensitivity_gpu_arclen`, `phase2_pilot_gpu`).",
            "- **Caveat:** `phase1_init_sensitivity_gpu_arclen/phase1_static_summary.md` and `debt_density_ood.csv` were produced by an earlier code revision (pre-`ref_iters` / legacy mean-vs-min OOD reference); superseded by `phase01_local_gpu_final_report.md` once `local_gpu` runs complete.",
            "- All headline bullets below are derived directly from the CSV files.",
        ]
        report_path = BASE / "phase01_local_gpu_report.md"
    else:
        p0_dir = BASE / "phase0_fewstep"
        p1_dir = BASE / "phase1_init_sensitivity_v2"
        p2_dir = BASE / "phase2_pilot_smoke_v2"
        title = "# [SUPERSEDED BY LOCAL GPU RUNS] Phase 0–2 CPU Smoke Verification Report (`v2`)"
        scope_lines = [
            "- **Status:** Superseded for quantitative claims by the 25-shape local RTX 2070 SUPER GPU runs (`results/phase01_local_gpu_final_report.md`). Kept strictly as a small-scale (`n=6` static, `n=12/round` OOD, `n=1` Phase 2) CPU verification artifact.",
            "- All headline bullets below are derived directly from the CSV files (zero hardcoded claims).",
        ]
        report_path = BASE / "phase01_v2_report.md"

    sections = [
        ("Phase 0.2 — Few-Step ODE Sweep", p0_dir / "fewstep_summary.md"),
        ("Phase 1.1 & 1.2 — Within-Shape Metric Ranking, Selection Regret & 3-Solver Init-Sensitivity", p1_dir / "phase1_static_summary.md"),
        ("Phase 1.3 — Closed 2D Obstacle Barriers (Strict Physical + Topological Check)", p1_dir / "phase1_obstacles_summary.md"),
        ("Phase 1.4 — Stratified Active-Sensing OOD Check with Per-Target Reference", p1_dir / "phase1_ood_summary.md"),
        ("Phase 2 — Multi-Solver Active-Sensing Holdout", p2_dir / "phase2_pilot_summary.md"),
    ]

    takeaways = _derive_takeaways(p0_dir, p1_dir, p2_dir, legacy_dir=legacy_dir, stale_ref=stale_ref)
    out = [title, "", "**Scope & Caveats:**", *scope_lines, "", "## Data-Derived Summary", *takeaways, "", "---", ""]
    for idx, (sec_title, path) in enumerate(sections):
        out.append(f"## {sec_title}")
        out.append("")
        if path.exists():
            out.append(path.read_text(encoding="utf-8").strip())
        else:
            out.append(f"_Not generated (`{path}`)._")
        out.append("")
        out.append("---")
        out.append("")
        if idx == 1 and legacy_dir is not None:
            ab_lines = _arclen_ablation_section(p1_dir, legacy_dir)
            if ab_lines:
                out.extend(ab_lines)
                out.extend(["", "---", ""])
            tr_lines = _tsvec_trace_diagnostic(p1_dir)
            if tr_lines:
                out.extend(tr_lines)
                out.extend(["", "---", ""])
        if idx == 4:
            p2w_lines = _phase2_wilcoxon_section(p2_dir)
            if p2w_lines:
                out.extend(p2w_lines)
                out.extend(["", "---", ""])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}")
    return report_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Build data-driven Phase 0-2 summary report.")
    ap.add_argument("--mode", choices=["local_gpu", "gpu", "cpu_v2", "both", "all"], default="local_gpu",
                    help="local_gpu (default, current runs); both = legacy gpu + cpu_v2; all = every report")
    args = ap.parse_args()
    if args.mode in ("local_gpu", "all"):
        build_report("local_gpu")
    if args.mode in ("gpu", "both", "all"):
        build_report("gpu")
    if args.mode in ("cpu_v2", "both", "all"):
        build_report("cpu_v2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
