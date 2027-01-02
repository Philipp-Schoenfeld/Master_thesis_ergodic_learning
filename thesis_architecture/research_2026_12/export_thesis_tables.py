"""Deterministic LaTeX booktabs table exporter and pre-freeze consistency auditor.

Generates publication-ready LaTeX tables directly from the canonical CSV outputs
of the autonomous research program (RQ1, RQ2, W6, W8 screening, literature core
matrix) and audits cross-report consistency across all top-level Markdown reports
and the unified BibTeX bibliography.

Pure Python standard library (zero PyTorch/JAX/GPU dependency, read-only on all
experiment archives and reports).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Iterable


DEFAULT_RESEARCH_DIR = pathlib.Path("Kontext/2026-12-19_autonome_forschung")
DEFAULT_OUT_DIR = DEFAULT_RESEARCH_DIR / "thesis_assets" / "latex_tables"
DEFAULT_CHECKLIST_PATH = (
    DEFAULT_RESEARCH_DIR / "thesis_assets" / "prefreeze_consistency_checklist.md"
)

RQ1_VAL_CANONICAL_METHODS = [
    ("igreedy", r"\texttt{igreedy}"),
    ("gpmi1", r"\texttt{gpmi1}"),
    ("tsp_ucb", r"\texttt{tsp\_ucb}"),
    ("dit630+S60", r"\texttt{dit630+S60}"),
    ("lin+S60", r"\texttt{lin+S60}"),
    ("dit630@0", r"\texttt{dit630@0}"),
    ("old500@0", r"\texttt{old500@0}"),
    ("smc", r"\texttt{smc}"),
    ("lin+A100", r"\texttt{lin+A100}"),
    ("dit630+A25", r"\texttt{dit630+A25}"),
    ("lawn", "Lawnmower"),
    ("rw", "Random Walk"),
]

AMENDED_LOCAL_W8_SET = {"BB0", "CE4", "BB2"}
CLUSTER_FULL_W8_SET = {"BB0", "CE1", "CE4", "BB2", "GF2"}
CLUSTER_W8_ARRAY_ROWS = 15  # must match "sbatch --array=0-14%3"

# Update this sentence once the non-author review of report 14 (#185) is done.
PART_B_REVIEW_NOTE = r"Results are not yet independently reviewed (review \#185 pending)."


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv_rows(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def tex_escape(text: str) -> str:
    """Escape plain text for safe LaTeX text mode."""
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
        ("−", "$-$"),
        ("–", "--"),
        ("—", "---"),
        ("≤", r"$\le$"),
        ("≥", r"$\ge$"),
        ("×", r"$\times$"),
        ("±", r"$\pm$"),
        ("·", r"$\cdot$"),
        ("→", r"$\to$"),
        ("≈", r"$\approx$"),
        ("≠", r"$\ne$"),
        ("ℓ", r"$\ell$"),
        ("κ", r"$\kappa$"),
        ("β", r"$\beta$"),
        ("ρ", r"$\rho$"),
        ("σ", r"$\sigma$"),
        ("α", r"$\alpha$"),
        ("λ", r"$\lambda$"),
    ]
    out = str(text)
    for src, dst in replacements:
        out = out.replace(src, dst)
    return out


def parse_float(val: str | None) -> float:
    if val is None or val == "" or val.lower() == "nan":
        return math.nan
    return float(val)


def fmt_num(val: float, digits: int = 2, signed: bool = False) -> str:
    if math.isnan(val):
        return "--"
    if abs(val) < 0.5 * (10 ** (-digits)):
        val = 0.0
    if signed:
        if val > 0:
            return f"$+{val:.{digits}f}$"
        if val < 0:
            return f"$-{abs(val):.{digits}f}$"
        return f"${val:.{digits}f}$"
    if val < 0:
        return f"$-{abs(val):.{digits}f}$"
    return f"{val:.{digits}f}"


def fmt_ci(
    est: float,
    lo: float,
    hi: float,
    digits: int = 2,
    signed: bool = False,
    bold: bool = False,
) -> str:
    if math.isnan(est):
        return "--"
    est_s = fmt_num(est, digits=digits, signed=signed)
    if bold:
        if est_s.startswith("$") and est_s.endswith("$"):
            est_s = r"$\mathbf{" + est_s[1:-1] + "}$"
        else:
            est_s = r"\textbf{" + est_s + "}"
    if math.isnan(lo) or math.isnan(hi):
        return est_s
    lo_s = fmt_num(lo, digits=digits, signed=signed)
    hi_s = fmt_num(hi, digits=digits, signed=signed)
    return f"{est_s} [{lo_s}, {hi_s}]"


def fmt_p(val: float, inline_math: bool = False) -> str:
    if math.isnan(val):
        return "--"
    if val < 1e-4:
        exp = int(math.floor(math.log10(val)))
        mant = val / (10**exp)
        core = f"{mant:.1f}\\times 10^{{{exp}}}"
        return core if inline_math else f"${core}$"
    if val < 0.01:
        return f"{val:.4f}"
    return f"{val:.3f}"


def fmt_pct(val: float, digits: int = 0) -> str:
    if math.isnan(val):
        return "--"
    return f"{100.0 * val:.{digits}f}\\%"


def wrap_table(
    caption: str,
    label: str,
    colspec: str,
    header_rows: list[str],
    body_rows: list[str],
    note: str,
    source_rel: list[str],
    resize_to_textwidth: bool = False,
) -> str:
    lines = [
        "% Auto-generated by thesis_architecture/research_2026_12/export_thesis_tables.py",
        "% Source CSVs: " + ", ".join(source_rel),
        "% Do not edit numbers manually; regenerate from the source CSVs.",
        r"\begin{table}[tbp]",
        r"\centering",
        r"\footnotesize",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
    ]
    if resize_to_textwidth:
        lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(f"\\begin{{tabular}}{{{colspec}}}")
    lines.append(r"\toprule")
    lines.extend(header_rows)
    lines.append(r"\midrule")
    lines.extend(body_rows)
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    if resize_to_textwidth:
        lines.append(r"}")
    if note:
        lines.append(r"\vspace{0.35em}")
        lines.append(r"\parbox{\linewidth}{\scriptsize\emph{Note.} " + note + r"}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def _find_row(
    rows: list[dict[str, str]],
    pred: Callable[[dict[str, str]], bool],
    desc: str,
) -> dict[str, str]:
    matches = [r for r in rows if pred(r)]
    if not matches:
        raise KeyError(f"Expected row not found: {desc}")
    if len(matches) > 1:
        raise ValueError(f"Ambiguous row ({len(matches)} matches): {desc}")
    return matches[0]


def build_tab_rq1_val_recovery(
    root: pathlib.Path, sources: set[pathlib.Path]
) -> tuple[str, dict[str, Any]]:
    dist_p = root / "rq1_combined_e19/recovery_distance.csv"
    rnd_e11_p = root / "e1_1f_reviewed/recovery_rounds.csv"
    rnd_ext_p = root / "rq1_combined_e19/recovery_rounds.csv"
    sources.update({dist_p, rnd_e11_p, rnd_ext_p})

    dist_rows = read_csv_rows(dist_p)
    rnd_rows = read_csv_rows(rnd_e11_p) + read_csv_rows(rnd_ext_p)

    dist_map = {(r["kernel"], r["method"]): r for r in dist_rows}
    rnd_map = {
        (r["kernel"], r["method"]): r
        for r in rnd_rows
        if abs(parse_float(r["threshold"]) - 0.90) < 1e-6
    }

    best_ak = min(
        parse_float(dist_map[("ak", m)]["rmdt90"])
        for m, _ in RQ1_VAL_CANONICAL_METHODS
    )
    best_rbf = min(
        parse_float(dist_map[("rbf", m)]["rmdt90"])
        for m, _ in RQ1_VAL_CANONICAL_METHODS
    )

    body = []
    stats_out: dict[str, Any] = {}
    for method, display in RQ1_VAL_CANONICAL_METHODS:
        dak = dist_map[("ak", method)]
        drbf = dist_map[("rbf", method)]
        rak = rnd_map[("ak", method)]
        rrbf = rnd_map[("rbf", method)]

        ak_rec = parse_float(dak["seed_share_rec90"])
        ak_rmdt = parse_float(dak["rmdt90"])
        ak_rmrt = parse_float(rak["rmrt"])
        rbf_rec = parse_float(drbf["seed_share_rec90"])
        rbf_rmdt = parse_float(drbf["rmdt90"])
        rbf_rmrt = parse_float(rrbf["rmrt"])

        ak_rmdt_s = (
            r"\textbf{" + f"{ak_rmdt:.1f}" + "}"
            if abs(ak_rmdt - best_ak) < 1e-9
            else f"{ak_rmdt:.1f}"
        )
        rbf_rmdt_s = (
            r"\textbf{" + f"{rbf_rmdt:.1f}" + "}"
            if abs(rbf_rmdt - best_rbf) < 1e-9
            else f"{rbf_rmdt:.1f}"
        )
        body.append(
            f"{display} & {ak_rec:.2f} & {ak_rmdt_s} & {ak_rmrt:.1f} "
            f"& {rbf_rec:.2f} & {rbf_rmdt_s} & {rbf_rmrt:.1f} \\\\"
        )
        stats_out[method] = {
            "ak_rmdt90": ak_rmdt,
            "rbf_rmdt90": rbf_rmdt,
            "ak_rmrt90": ak_rmrt,
            "rbf_rmrt90": rbf_rmrt,
        }

    header = [
        r" & \multicolumn{3}{c}{Attentive Kernel (AK)} & \multicolumn{3}{c}{Fixed RBF Kernel} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Method & Rec. & RMDT90 & RMRT90 & Rec. & RMDT90 & RMRT90 \\",
    ]
    tex = wrap_table(
        caption=(
            r"RQ1 active sensing recovery on VAL (24 independent target densities, "
            r"3 seeds; sustained $r \ge 0.90$, right-censored at $D=60$ / $K=12$ rounds)."
        ),
        label="tab:rq1_val_recovery",
        colspec="lrrrrrr",
        header_rows=header,
        body_rows=body,
        note=(
            r"Independently reviewed (E1.1/E1.4/E1.8/E1.9). Duplicate VAL densities "
            r"\texttt{A} and \texttt{greek\_upper\_0} are merged into one unit ($n=24$). "
            r"Unrecovered missions contribute the censoring horizon ($60$ distance units or $12$ rounds). "
            r"AK and RBF use kernel-specific dense survey references $H_{\mathrm{ref}}$."
        ),
        source_rel=[
            "rq1_combined_e19/recovery_distance.csv",
            "e1_1f_reviewed/recovery_rounds.csv",
            "rq1_combined_e19/recovery_rounds.csv",
        ],
    )
    return tex, stats_out


def build_tab_rq1_conf25_contrasts(
    root: pathlib.Path, sources: set[pathlib.Path]
) -> tuple[str, dict[str, Any]]:
    f1_raw_p = root / "runs/e1_6_conf/analysis/stats/f1_raw.csv"
    e18_p = root / "runs/e1_8_gpmi_conf/analysis/gpmi_conf/e18_conf_primary.csv"
    e19_p = root / "runs/e1_9_smc_tsp_conf/analysis/smc_tsp_conf/e19_conf_families.csv"
    sun_p = root / "e1_6_sun_conf/f_sun_rmdt.csv"
    sources.update({f1_raw_p, e18_p, e19_p, sun_p})

    f1_raw = read_csv_rows(f1_raw_p)
    e18 = read_csv_rows(e18_p)
    e19 = read_csv_rows(e19_p)
    sun = read_csv_rows(sun_p)

    selected: list[tuple[str, str, str, float, float, float, float, str]] = []

    for k, m_a, m_b in [
        ("rbf", "dit630@0", "dit630+A25"),
        ("ak", "dit630@0", "dit630+A25"),
    ]:
        r = _find_row(
            f1_raw,
            lambda x, k=k, m_a=m_a, m_b=m_b: x["kernel"] == k
            and x["method_a"] == m_a
            and x["method_b"] == m_b,
            f"f1_raw {k} {m_a} vs {m_b}",
        )
        selected.append(
            (
                k.upper(),
                f"\\texttt{{{tex_escape(m_a)}}} vs.\\ \\texttt{{{tex_escape(m_b)}}}",
                "F1-raw (4)",
                parse_float(r["median_diff"]),
                parse_float(r["ci_lo"]),
                parse_float(r["ci_hi"]),
                parse_float(r["p_holm"]),
                "Confirmed" if r["reject_holm"].lower() == "true" else "Not conf.",
            )
        )

    for k, eff, disp in [
        ("rbf", "gpmi1_vs_dit630@0", r"\texttt{gpmi1} vs.\ \texttt{dit630@0}"),
        ("rbf", "gpmi1_vs_igreedy", r"\texttt{gpmi1} vs.\ \texttt{igreedy}"),
        ("ak", "gpmi1_vs_dit630@0", r"\texttt{gpmi1} vs.\ \texttt{dit630@0}"),
    ]:
        r = _find_row(
            e18,
            lambda x, k=k, eff=eff: x["kernel"] == k
            and x["effect"] == eff
            and x["endpoint"] == "RMDT90",
            f"e18 {k} {eff}",
        )
        st = r["status"]
        st_disp = "Confirmed" if st == "confirmed" else "Not conf."
        selected.append(
            (
                k.upper(),
                disp,
                "E1.8 (6)",
                parse_float(r["median_diff"]),
                parse_float(r["ci_lo"]),
                parse_float(r["ci_hi"]),
                parse_float(r["p_holm"]),
                st_disp,
            )
        )

    for k, m_a, m_b, fam_lbl in [
        ("rbf", "tsp_ucb", "dit630@0", "E1.9-tsp (6)"),
        ("ak", "tsp_ucb", "dit630@0", "E1.9-tsp (6)"),
        ("ak", "tsp_ucb", "igreedy", "E1.9-tsp (6)"),
        ("rbf", "tsp_ucb", "dit630+S60", "E1.9-sun (2)"),
        ("ak", "tsp_ucb", "dit630+S60", "E1.9-sun (2)"),
    ]:
        r = _find_row(
            e19,
            lambda x, k=k, m_a=m_a, m_b=m_b: x["kernel"] == k
            and x["method"] == m_a
            and x["reference"] == m_b
            and x["endpoint"] == "RMDT90",
            f"e19 {k} {m_a} vs {m_b}",
        )
        status_map = {
            "confirmed": "Confirmed",
            "conf_only": "CONF25 only",
            "not_confirmed": "Not conf.",
        }
        selected.append(
            (
                k.upper(),
                f"\\texttt{{{tex_escape(m_a)}}} vs.\\ \\texttt{{{tex_escape(m_b)}}}",
                fam_lbl,
                parse_float(r["median_diff"]),
                parse_float(r["ci_lo"]),
                parse_float(r["ci_hi"]),
                parse_float(r["p_holm"]),
                status_map.get(r["status"], tex_escape(r["status"])),
            )
        )

    for k, m_a, m_b in [
        ("rbf", "dit630+S60", "dit630@0"),
        ("ak", "dit630+S60", "dit630@0"),
        ("rbf", "dit630+S60", "lin+S60"),
        ("ak", "dit630+S60", "lin+S60"),
    ]:
        r = _find_row(
            sun,
            lambda x, k=k, m_a=m_a, m_b=m_b: x["kernel"] == k
            and x["method_a"] == m_a
            and x["method_b"] == m_b,
            f"sun {k} {m_a} vs {m_b}",
        )
        selected.append(
            (
                k.upper(),
                f"\\texttt{{{tex_escape(m_a)}}} vs.\\ \\texttt{{{tex_escape(m_b)}}}",
                "E1.6-Sun (7)",
                parse_float(r["median_diff"]),
                parse_float(r["ci_lo"]),
                parse_float(r["ci_hi"]),
                parse_float(r["p_holm"]),
                "Confirmed" if r["reject_holm"].lower() == "true" else "Not conf.",
            )
        )

    body = []
    for k, disp, fam, med, lo, hi, ph, st in selected:
        bold = ph < 0.05
        body.append(
            f"{k} & {disp} & {fam} & {fmt_ci(med, lo, hi, digits=2, signed=True, bold=bold)} "
            f"& {fmt_p(ph)} & {st} \\\\"
        )

    header = [
        r"Kernel & Paired contrast (RMDT90, A $-$ B) & Family ($m$) & Median $\Delta$ [95\% CI] & $p_{\mathrm{Holm}}$ & Verdict \\"
    ]
    tex = wrap_table(
        caption=(
            r"RQ1 pre-registered confirmation contrasts on disjoint CONF25 shapes "
            r"($n=25$ independent shapes, 3 seeds; negative $\Delta$ favors method A)."
        ),
        label="tab:rq1_conf25_contrasts",
        colspec="lllrrl",
        header_rows=header,
        body_rows=body,
        note=(
            r"All rows are independently reviewed (E1.6, E1.8-CONF, E1.9-CONF, E1.6-Sun). "
            r"The rows are a selection; each Holm correction covers the full family of size $m$, "
            r"including tests not shown. One-sided Wilcoxon signed-rank tests (direction fixed beforehand) "
            r"run on shape-averaged paired differences. For E1.6-Sun, all 7 RMDT90 tests reject, while the overall "
            r"joint verdict was formally missed due to one short AK mission on $E_{\mathrm{truth}}$."
        ),
        source_rel=[
            "runs/e1_6_conf/analysis/stats/f1_raw.csv",
            "runs/e1_8_gpmi_conf/analysis/gpmi_conf/e18_conf_primary.csv",
            "runs/e1_9_smc_tsp_conf/analysis/smc_tsp_conf/e19_conf_families.csv",
            "e1_6_sun_conf/f_sun_rmdt.csv",
        ],
        resize_to_textwidth=True,
    )
    return tex, {"n_rows": len(selected)}


def build_tab_rq1_info_metrics(
    root: pathlib.Path, sources: set[pathlib.Path]
) -> tuple[str, dict[str, Any]]:
    agree_p = root / "e1_1f_reviewed/agreement.csv"
    sources.add(agree_p)
    rows = read_csv_rows(agree_p)
    rmap = {(r["kernel"], r["subset"], r["measure"]): r for r in rows}

    measures = [
        ("kl_truth", r"Truth-relative error $\mathrm{KL}(p_{\mathrm{true}} \parallel b_{12})$"),
        ("var_rel", r"Residual marginal GP variance proxy"),
        ("ig_total", r"Joint GP mutual information gain"),
        ("belief_change_sum", r"Cumulative belief change $\sum_t \mathrm{KL}(b_t \parallel b_{t-1})$"),
        ("cum_dist", r"Cumulative realized path length $D_{12}$"),
    ]
    body = []
    out_meta: dict[str, Any] = {}
    for m_key, m_disp in measures:
        r_rbf_all = rmap[("rbf", "all", m_key)]
        r_ak_all = rmap[("ak", "all", m_key)]
        r_rbf_sub = rmap[("rbf", "without_selfsup_rw", m_key)]
        r_ak_sub = rmap[("ak", "without_selfsup_rw", m_key)]

        def _cell(row: dict[str, str]) -> str:
            return fmt_ci(
                parse_float(row["rho_median"]),
                parse_float(row["rho_lo"]),
                parse_float(row["rho_hi"]),
                digits=2,
                signed=True,
            )

        body.append(
            f"{m_disp} & {_cell(r_rbf_all)} & {_cell(r_ak_all)} "
            f"& {_cell(r_rbf_sub)} & {_cell(r_ak_sub)} \\\\"
        )
        out_meta[m_key] = {
            "rbf_all": parse_float(r_rbf_all["rho_median"]),
            "ak_all": parse_float(r_ak_all["rho_median"]),
        }

    header = [
        r" & \multicolumn{2}{c}{All 14 VAL methods} & \multicolumn{2}{c}{Without \texttt{selfsup} \& RW (11)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Information / belief measure & RBF $\rho$ [95\% CI] & AK $\rho$ [95\% CI] & RBF $\rho$ [95\% CI] & AK $\rho$ [95\% CI] \\",
    ]
    tex = wrap_table(
        caption=(
            r"RQ1 rank correlation (Spearman $\rho$ across methods, median over 24 VAL densities) "
            r"between round-12 information measures and low Hellinger reconstruction error."
        ),
        label="tab:rq1_info_metrics",
        colspec="lcccc",
        header_rows=header,
        body_rows=body,
        note=(
            r"Independently reviewed (E1.1f). Positive $\rho$ indicates agreement with smaller "
            r"truth-reconstruction error $H$ after round 12. Successive belief KL correlates negatively "
            r"because Random Walk creates large belief oscillations without recovering the true density."
        ),
        source_rel=["e1_1f_reviewed/agreement.csv"],
        resize_to_textwidth=True,
    )
    return tex, out_meta


def build_tab_rq2_raw_and_anytime(
    root: pathlib.Path, sources: set[pathlib.Path]
) -> tuple[str, dict[str, Any]]:
    val_pri_p = root / "e2_main/val/primary.csv"
    conf_pri_p = root / "e2_main/conf/primary.csv"
    val_exp_p = root / "e2_main/val/exploratory.csv"
    conf_exp_p = root / "e2_main/conf/exploratory.csv"
    conf_res_p = root / "e2_7/conf_residual.csv"
    sources.update({val_pri_p, conf_pri_p, val_exp_p, conf_exp_p, conf_res_p})

    val_pri = read_csv_rows(val_pri_p)
    conf_pri = read_csv_rows(conf_pri_p)
    val_exp = read_csv_rows(val_exp_p)
    conf_exp = read_csv_rows(conf_exp_p)
    conf_res = read_csv_rows(conf_res_p)

    body = [r"\multicolumn{5}{l}{\emph{Panel A: Single-sample raw output ($K=0$, $N=1$, $E_{\mathrm{arclen}}$ ratio; $<1$ favors network)}} \\"]
    for net in ["dit630", "unet630", "old500"]:
        vr = _find_row(
            val_exp,
            lambda x, n=net: x["kind"] == "raw"
            and x["pool"] == "1"
            and x["a"] == n
            and x["b"] == "ray"
            and x["metric"] == "E_arclen",
            f"val raw ray {net}",
        )
        cr = _find_row(
            conf_exp,
            lambda x, n=net: x["kind"] == "raw"
            and x["pool"] == "1"
            and x["a"] == n
            and x["b"] == "ray"
            and x["metric"] == "E_arclen",
            f"conf raw ray {net}",
        )
        vt = _find_row(
            val_pri,
            lambda x, n=net: x["family"] == "F2a" and x["a"] == n and x["b"] == "tsp_fill",
            f"val F2a {net}",
        )
        ct = _find_row(
            conf_pri,
            lambda x, n=net: x["family"] == "F2a" and x["a"] == n and x["b"] == "tsp_fill",
            f"conf F2a {net}",
        )
        body.append(
            f"\\texttt{{{net}}} & "
            f"{parse_float(vr['factor']):.2f} / {parse_float(cr['factor']):.2f} & "
            f"{fmt_ci(parse_float(vt['factor']), parse_float(vt['factor_lo']), parse_float(vt['factor_hi']))} & "
            f"{fmt_ci(parse_float(ct['factor']), parse_float(ct['factor_lo']), parse_float(ct['factor_hi']))} & "
            f"{fmt_p(parse_float(ct['p_holm']))} \\\\"
        )

    body.append(r"\midrule")
    body.append(r"\multicolumn{5}{l}{\emph{Panel B: Pool-16 Adam refinement (\texttt{dit630} vs.\ legacy \texttt{tsp\_fill}; exploratory, uncorrected $p$)}} \\")
    for it in ["25", "100", "1000"]:
        ve = _find_row(
            val_exp,
            lambda x, it=it: x["kind"] == "fixed_budget"
            and x["solver"] == "adam"
            and x["pool"] == "16"
            and x["a"] == "dit630"
            and x["b"] == "tsp_fill"
            and x["metric"] == "E_arclen"
            and x["iterations"] == it,
            f"val adam16 {it}",
        )
        ce_arc = _find_row(
            conf_res,
            lambda x, it=it: x["network"] == "dit630"
            and x["solver"] == "adam"
            and x["baseline"] == "tsp_fill"
            and x["metric"] == "E_arclen"
            and x["iterations"] == it,
            f"conf res arc {it}",
        )
        ce_par = _find_row(
            conf_res,
            lambda x, it=it: x["network"] == "dit630"
            and x["solver"] == "adam"
            and x["baseline"] == "tsp_fill"
            and x["metric"] == "E_param"
            and x["iterations"] == it,
            f"conf res par {it}",
        )
        body.append(
            f"Adam $K={it}$ & "
            f"{fmt_ci(parse_float(ce_par['factor_median']), parse_float(ce_par['factor_lo']), parse_float(ce_par['factor_hi']))} ($E_{{\\mathrm{{param}}}}$) & "
            f"{fmt_ci(parse_float(ve['factor']), parse_float(ve['factor_lo']), parse_float(ve['factor_hi']))} & "
            f"{fmt_ci(parse_float(ce_arc['factor_median']), parse_float(ce_arc['factor_lo']), parse_float(ce_arc['factor_hi']))} & "
            f"{fmt_p(parse_float(ce_arc['p_wilcoxon']))} \\\\"
        )

    header = [
        r"Setting / Network & vs.\ \texttt{ray} (VAL/CONF) or $E_{\mathrm{param}}$ & VAL $E_{\mathrm{arclen}}$ [95\% CI] & CONF25 $E_{\mathrm{arclen}}$ [95\% CI] & $p$ (CONF25) \\"
    ]
    tex = wrap_table(
        caption=(
            r"RQ2 prior quality without optimization (Panel A, pre-registered F2a, $N=1$) and "
            r"with Adam-SVGD refinement (Panel B, $N=16$, exploratory) on VAL ($n=24$) and CONF25 ($n=25$)."
        ),
        label="tab:rq2_raw_anytime",
        colspec="lcccc",
        header_rows=header,
        body_rows=body,
        note=(
            r"Independently reviewed (RQ2 main / E2.7). Panel A shows Holm-adjusted $p$ for F2a ($m=3$). "
            r"Fairness caveat (2027-01-02): legacy \texttt{tsp\_fill} in Panel B used 16 noisy copies of one tour; "
            r"against 16 distinct 2-opt tours (\texttt{tours16}) on VAL, the free-space Adam $E_{\mathrm{arclen}}$ "
            r"ratio shrinks to $0.89$--$0.91$ (not significant; see Table~\ref{tab:rq2_ood_tours16})."
        ),
        source_rel=[
            "e2_main/val/primary.csv",
            "e2_main/conf/primary.csv",
            "e2_main/val/exploratory.csv",
            "e2_main/conf/exploratory.csv",
            "e2_7/conf_residual.csv",
        ],
        resize_to_textwidth=True,
    )
    return tex, {"ok": True}


def build_tab_rq2_smoothness_and_tsvec(
    root: pathlib.Path, sources: set[pathlib.Path]
) -> tuple[str, dict[str, Any]]:
    sm_p = root / "plan_gaps_audit/rq2_smoothness_ratios.csv"
    ts_p = root / "e2_7/e21t/e21t_residual.csv"
    sources.update({sm_p, ts_p})

    sm_rows = read_csv_rows(sm_p)
    ts_rows = read_csv_rows(ts_p)

    body = [r"\multicolumn{5}{l}{\emph{Panel A: Smoothness change after refining a single \texttt{dit630} trajectory ($N=1$, ratio vs.\ raw S1)}} \\"]
    for solver, it, disp in [
        ("adam", "25", r"Adam, $K=25$"),
        ("adam", "1000", r"Adam, $K=1000$"),
        ("tsvec", "1000", r"TSVEC, $K=1000$"),
        ("sun", "600", r"Sun FM-Stein, $K=600$"),
    ]:
        vc = _find_row(
            sm_rows,
            lambda x, s=solver, i=it: x["panel"] == "VAL"
            and x["solver"] == s
            and x["pool"] == "1"
            and x["iterations"] == i
            and x["method"] == "dit630"
            and x["metric"] == "jerk_constant",
            f"val jerk_constant {solver} {it}",
        )
        cc = _find_row(
            sm_rows,
            lambda x, s=solver, i=it: x["panel"] == "CONF25"
            and x["solver"] == s
            and x["pool"] == "1"
            and x["iterations"] == i
            and x["method"] == "dit630"
            and x["metric"] == "jerk_constant",
            f"conf jerk_constant {solver} {it}",
        )
        vp = _find_row(
            sm_rows,
            lambda x, s=solver, i=it: x["panel"] == "VAL"
            and x["solver"] == s
            and x["pool"] == "1"
            and x["iterations"] == i
            and x["method"] == "dit630"
            and x["metric"] == "jerk_phys",
            f"val jerk_phys {solver} {it}",
        )
        cp = _find_row(
            sm_rows,
            lambda x, s=solver, i=it: x["panel"] == "CONF25"
            and x["solver"] == s
            and x["pool"] == "1"
            and x["iterations"] == i
            and x["method"] == "dit630"
            and x["metric"] == "jerk_phys",
            f"conf jerk_phys {solver} {it}",
        )
        body.append(
            f"{disp} & "
            f"{fmt_ci(parse_float(vc['estimate']), parse_float(vc['ci_lo']), parse_float(vc['ci_hi']))} & "
            f"{fmt_ci(parse_float(cc['estimate']), parse_float(cc['ci_lo']), parse_float(cc['ci_hi']))} & "
            f"{fmt_ci(parse_float(vp['estimate']), parse_float(vp['ci_lo']), parse_float(vp['ci_hi']))} & "
            f"{fmt_ci(parse_float(cp['estimate']), parse_float(cp['ci_lo']), parse_float(cp['ci_hi']))} \\\\"
        )

    body.append(r"\midrule")
    body.append(r"\multicolumn{5}{l}{\emph{Panel B: TSVEC swarm coupling effect on CONF25 ($K=100$, $N=16$, \texttt{dit630} vs.\ \texttt{tsp\_fill}, E2.1-T)}} \\")
    for setting, disp in [
        ("b1", r"Coupled TSVEC ($\beta=1$)"),
        ("b100", r"Coupled TSVEC ($\beta=100$)"),
        ("free", r"Uncoupled TSVEC ($\beta=1$, independent)"),
    ]:
        ra = _find_row(
            ts_rows,
            lambda x, s=setting: x["panel"] == "CONF25"
            and x["setting"] == s
            and x["pair"] == "frozen"
            and x["iterations"] == "100"
            and x["metric"] == "E_arclen",
            f"e21t arc {setting}",
        )
        rp = _find_row(
            ts_rows,
            lambda x, s=setting: x["panel"] == "CONF25"
            and x["setting"] == s
            and x["pair"] == "frozen"
            and x["iterations"] == "100"
            and x["metric"] == "E_param",
            f"e21t par {setting}",
        )
        body.append(
            f"{disp} & "
            f"{fmt_ci(parse_float(ra['factor_median']), parse_float(ra['factor_lo']), parse_float(ra['factor_hi']))} ($E_{{\\mathrm{{arclen}}}}$) & "
            f"$p={fmt_p(parse_float(ra['p_wilcoxon']), inline_math=True)}$ & "
            f"{fmt_ci(parse_float(rp['factor_median']), parse_float(rp['factor_lo']), parse_float(rp['factor_hi']))} ($E_{{\\mathrm{{param}}}}$) & "
            f"$p={fmt_p(parse_float(rp['p_wilcoxon']), inline_math=True)}$ \\\\"
        )

    header = [
        r"Configuration & Equal-duration jerk (VAL) / $E_{\mathrm{arclen}}$ & Equal-duration (CONF25) / $p$ & Const.-speed jerk (VAL) / $E_{\mathrm{param}}$ & Const.-speed (CONF25) / $p$ \\"
    ]
    tex = wrap_table(
        caption=(
            r"RQ2 trajectory smoothness under refinement (Panel A, F2c) and TSVEC swarm-coupling "
            r"mechanism (Panel B, E2.1-T on CONF25)."
        ),
        label="tab:rq2_smoothness_tsvec",
        colspec="lcccc",
        header_rows=header,
        body_rows=body,
        note=(
            r"Independently reviewed (RQ2 main, Plan-gaps audit, E2.1-T). Panel A separates equal-duration "
            r"jerk (\texttt{jerk\_constant}, grows partly from path lengthening) from constant-speed physical jerk "
            r"(\texttt{jerk\_phys}, unchanged at 25 Adam steps, $+20$--$40\%$ at full refinement). "
            r"Panel B shows that swarm repulsion hurts \texttt{dit630} under coupled TSVEC ($>1$) and reverses when uncoupled ($<1$)."
        ),
        source_rel=[
            "plan_gaps_audit/rq2_smoothness_ratios.csv",
            "e2_7/e21t/e21t_residual.csv",
        ],
        resize_to_textwidth=True,
    )
    return tex, {"ok": True}


def build_tab_rq2_ood_and_tours16(
    root: pathlib.Path, sources: set[pathlib.Path]
) -> tuple[str, dict[str, Any]]:
    ood_p = root / "e2_main/ood_stress/primary.csv"
    obs_p = root / "e2_main/obstacles_val/primary.csv"
    ts_str_p = root / "prior_advantages/tour_pool/regimes_stress.csv"
    ts_fam_p = root / "prior_advantages/tour_pool/regimes_stress_families.csv"
    ts_obs_p = root / "prior_advantages/tour_pool/regimes_obstacles.csv"
    sources.update({ood_p, obs_p, ts_str_p, ts_fam_p, ts_obs_p})

    ood_pri = read_csv_rows(ood_p)
    obs_pri = read_csv_rows(obs_p)
    ts_str = read_csv_rows(ts_str_p)
    ts_fam = read_csv_rows(ts_fam_p)
    ts_obs = read_csv_rows(ts_obs_p)

    body = [r"\multicolumn{5}{l}{\emph{Panel A: Stress-126 OOD (42 units, 7 families, \texttt{dit630}, Adam $N=16$, $E_{\mathrm{arclen}}$ ratio)}} \\"]
    r_ood100 = _find_row(
        ood_pri,
        lambda x: x["a"] == "dit630" and x["b"] == "tsp_fill" and x["iterations"] == "100",
        "F-OOD dit630 100",
    )
    body.append(
        r"All 42 units vs.\ legacy \texttt{tsp\_fill} ($K=100$, F-OOD) & "
        f"{fmt_ci(parse_float(r_ood100['factor']), parse_float(r_ood100['factor_lo']), parse_float(r_ood100['factor_hi']), bold=True)} & "
        f"[{parse_float(r_ood100['family_ci_lo']):.3f}, {parse_float(r_ood100['family_ci_hi']):.3f}] & "
        f"{fmt_p(parse_float(r_ood100['p_holm']))} (Holm) & Reviewed \\\\"
    )

    for it in ["25", "100"]:
        r_all = _find_row(
            ts_fam,
            lambda x, i=it: x["group"] == "all"
            and x["a"] == "dit630"
            and x["b"] == "tours16"
            and x["iterations"] == i
            and x["metric"] == "E_arclen",
            f"tours16 stress all {it}",
        )
        body.append(
            f"All 42 units vs.\\ fair \\texttt{{tours16}} ($K={it}$)$^\\dagger$ & "
            f"{fmt_ci(parse_float(r_all['factor']), parse_float(r_all['factor_lo']), parse_float(r_all['factor_hi']), bold=True)} & "
            f"[{parse_float(r_all['family_ci_lo']):.3f}, {parse_float(r_all['family_ci_hi']):.3f}] & "
            f"{fmt_p(parse_float(r_all['p']))} & Gate passed \\\\"
        )

    for fam, disp in [
        ("far", r"Family \texttt{far} (6 units, $K=25$ / $100$)$^\dagger$"),
        ("imbalance", r"Family \texttt{imbalance} (6 units, $K=25$ / $100$)$^\dagger$"),
        ("thin", r"Family \texttt{thin} (6 units, $K=25$ / $100$)$^\dagger$"),
        ("rings", r"Family \texttt{rings} (6 units, failure counter-probe)$^\dagger$"),
    ]:
        r25 = _find_row(
            ts_fam,
            lambda x, f=fam: x["group"] == f
            and x["a"] == "dit630"
            and x["b"] == "tours16"
            and x["iterations"] == "25"
            and x["metric"] == "E_arclen",
            f"tours16 {fam} 25",
        )
        r100 = _find_row(
            ts_fam,
            lambda x, f=fam: x["group"] == f
            and x["a"] == "dit630"
            and x["b"] == "tours16"
            and x["iterations"] == "100"
            and x["metric"] == "E_arclen",
            f"tours16 {fam} 100",
        )
        body.append(
            f"\\quad {disp} & "
            f"{parse_float(r25['factor']):.3f} / {parse_float(r100['factor']):.3f} & "
            f"$q_{{90}}$: {parse_float(r25['ratio_q90']):.2f} / {parse_float(r100['ratio_q90']):.2f} & "
            f"{r25['n_lower']}/6 ; {r100['n_lower']}/6 & Exploratory \\\\"
        )

    body.append(r"\midrule")
    body.append(r"\multicolumn{5}{l}{\emph{Panel B: Obstacles (4 layouts, 100 VAL cells, win-score $>0$ favors network)}} \\")
    r_obs100 = _find_row(
        obs_pri,
        lambda x: x["a"] == "dit630" and x["b"] == "tsp_fill" and x["iterations"] == "100",
        "F-OBS dit630 100",
    )
    body.append(
        r"\texttt{dit630} vs.\ legacy \texttt{tsp\_fill} ($K=100$, F-OBS) & "
        f"{fmt_ci(parse_float(r_obs100['median_diff']), parse_float(r_obs100['ci_lo']), parse_float(r_obs100['ci_hi']), signed=True)} & "
        f"Feas.: {fmt_pct(parse_float(r_obs100['feasible_a']))} vs.\\ {fmt_pct(parse_float(r_obs100['feasible_b']))} & "
        f"{fmt_p(parse_float(r_obs100['p_holm']))} (Holm) & Opponent-dep. \\\\"
    )
    for it in ["25", "100"]:
        rt = _find_row(
            ts_obs,
            lambda x, i=it: x["regime"] == "obstacles4"
            and x["a"] == "dit630"
            and x["b"] == "tours16"
            and x["iterations"] == i
            and x["metric"] == "E_arclen",
            f"tours16 obs {it}",
        )
        body.append(
            f"\\texttt{{dit630}} vs.\\ fair \\texttt{{tours16}} ($K={it}$)$^\\dagger$ & "
            f"{fmt_ci(parse_float(rt['median_diff']), parse_float(rt['ci_lo']), parse_float(rt['ci_hi']), signed=True)} & "
            f"Feas.: {fmt_pct(parse_float(rt['feasible_a']))} vs.\\ {fmt_pct(parse_float(rt['feasible_b']))} & "
            f"{fmt_p(parse_float(rt['p']))} & Gate failed \\\\"
        )

    header = [
        r"Regime / Comparison & Primary estimate [95\% CI] & 7-family CI / $q_{90}$ / Feas. & $p$ / Wins & Status \\"
    ]
    tex = wrap_table(
        caption=(
            r"RQ2 OOD-126 stress benchmark and 4-layout obstacle comparison: original "
            r"E2.3 results (\texttt{tsp\_fill}) versus the fair diverse 2-opt tour pool (\texttt{tours16})."
        ),
        label="tab:rq2_ood_tours16",
        colspec="lcccc",
        header_rows=header,
        body_rows=body,
        note=(
            r"E2.3 rows against \texttt{tsp\_fill} are independently reviewed. Rows marked $^\dagger$ are "
            r"exploratory CPU gate checks from Report~14b~\S2 (independently reviewed in \#181). "
            r"Against \texttt{tours16}, the obstacle advantage disappears completely (retracted; algorithm, "
            r"diversity, and resampling all differ, so the isolated diversity share remains open), whereas "
            r"the Stress-126 advantage holds on \texttt{far}, \texttt{imbalance}, and \texttt{thin} "
            r"with hollow \texttt{rings} remaining a sharp failure mode."
        ),
        source_rel=[
            "e2_main/ood_stress/primary.csv",
            "e2_main/obstacles_val/primary.csv",
            "prior_advantages/tour_pool/regimes_stress_families.csv",
            "prior_advantages/tour_pool/regimes_obstacles.csv",
        ],
        resize_to_textwidth=True,
    )
    return tex, {"ok": True}


def build_tab_part_b_confirmation(
    root: pathlib.Path, sources: set[pathlib.Path]
) -> tuple[str, dict[str, Any]]:
    """All ten registered Part B tests on HOLD60 (report 14, section 3)."""
    base = root / "prior_advantages/part_b_conf"
    specs = [
        (base / "t1_f_b1_primary.csv", "F-B1", 6),
        (base / "t1_f_b1_mix_rings.csv", "F-B1-mix", 2),
        (base / "t2_f_b2_primary.csv", "F-B2", 2),
    ]
    arm_disp = {
        "dit630_c1": r"\texttt{dit630\_c1}",
        "tours16": r"\texttt{tours16}",
        "tsp_2opt": r"\texttt{tsp\_2opt}",
        "mix1": r"\texttt{mix1}",
    }
    stratum_disp = {
        "standard": "Standard",
        "tour_weak": "Difficult",
        "rings": "Hollow rings",
        "all": "All shapes",
    }
    verdict_disp = {
        "prior_helps": "Helps",
        "prior_loses": "Loses",
        "inconclusive": "Open",
    }

    body: list[str] = []
    counts = {v: 0 for v in verdict_disp}
    for idx, (path, family, m) in enumerate(specs):
        sources.add(path)
        rows = read_csv_rows(path)
        # A partial family would silently change what "all registered tests" means.
        if len(rows) != m or any(
            r["family"] != family or int(r["holm_m"]) != m for r in rows
        ):
            raise ValueError(f"{path.name}: expected the complete {family} family (m={m})")
        solver = "Sun" if family == "F-B2" else "Adam"
        if idx:
            body.append(r"\midrule")
        for r in rows:
            if r["metric"] != "E_arclen":
                raise ValueError(f"{path.name}: unexpected metric {r['metric']!r}")
            verdict = r["verdict"]
            counts[verdict] += 1
            body.append(
                f"{solver}, {r['k_a']} vs.\\ {r['k_b']} & "
                f"{arm_disp[r['a']]} vs.\\ {arm_disp[r['b']]} & "
                f"{stratum_disp[r['stratum']]} & "
                f"{fmt_ci(parse_float(r['effect']), parse_float(r['ci_lo']), parse_float(r['ci_hi']), bold=verdict != 'inconclusive')} & "
                f"{r['units_a_better']}/{r['n_units']} & "
                f"{fmt_p(parse_float(r['p_holm']))} & {verdict_disp[verdict]} \\\\"
            )

    header = [
        r"Solver, steps (A vs.\ B) & Comparison (A vs.\ B) & Target group & $E_{\mathrm{arclen}}$ ratio [95\% CI] & A better & $p_{\mathrm{Holm}}$ & Verdict \\"
    ]
    tex = wrap_table(
        caption=(
            r"Part B: all ten pre-registered equal-time tests on the 60 held-out HOLD60 shapes "
            r"(best of 16 candidates; ratio $<1$ favors method A)."
        ),
        label="tab:part_b_confirmation",
        colspec="lllrrrl",
        header_rows=header,
        body_rows=body,
        note=(
            PART_B_REVIEW_NOTE
            + r" Two-sided Wilcoxon tests on shape means, Holm-corrected within each family "
            r"($m=6$, $2$, $2$). Step counts differ because the faster generator receives more solver steps. "
            r"``Open'' means neither a benefit nor equivalence was shown. Confidence intervals are not adjusted for multiple testing, "
            r"so a row can be ``Open'' although its interval lies below $1$. \texttt{mix1} is one tour plus 15 network trajectories."
        ),
        source_rel=[p.relative_to(root).as_posix() for p, _, _ in specs],
        resize_to_textwidth=True,
    )
    return tex, {"n_tests": sum(counts.values()), "verdicts": counts}


def build_tab_w6_variants(
    root: pathlib.Path, sources: set[pathlib.Path]
) -> tuple[str, dict[str, Any]]:
    v1_p = root / "w6/v1_conf/v1_primary.csv"
    v2_p = root / "w6/v2_conf/v2_primary.csv"
    v3_p = root / "w6/v3_val/v3_primary.csv"
    sources.update({v1_p, v2_p, v3_p})

    v1 = read_csv_rows(v1_p)
    v2 = read_csv_rows(v2_p)
    v3 = read_csv_rows(v3_p)

    body = []
    for r in v1:
        if r["family"] == "V1b":
            body.append(
                f"V1b Best-of-16 ({tex_escape(r['a'].split()[0])}, CONF25) & "
                f"{fmt_ci(parse_float(r['factor']), parse_float(r['factor_lo']), parse_float(r['factor_hi']))} & "
                f"{fmt_p(parse_float(r['p_holm']))} & "
                f"{'Accepted' if r['accept'].lower() == 'true' else 'Rejected'} \\\\"
            )
    body.append(r"\midrule")
    for r in v2:
        if r["family"] == "V2b":
            net = r["b"]
            raw_tf = parse_float(r["raw_time_factor"])
            body.append(
                f"V2b CFG=1+Cache ({tex_escape(net)}, $K={r['it_a']}$ vs.\\ {r['it_b']}, CONF25) & "
                f"{fmt_ci(parse_float(r['factor']), parse_float(r['factor_lo']), parse_float(r['factor_hi']), bold=True)} "
                f"(time {raw_tf:.2f}$\\times$) & "
                f"{fmt_p(parse_float(r['p_holm']))} & "
                f"{'Accepted' if r['accept_v2'].lower() == 'true' else 'Rejected'} \\\\"
            )
    body.append(r"\midrule")
    for r in v3:
        if r["endpoint"] == "RMDT90" and r["effect"] == "guided_vs_plain@0":
            body.append(
                f"V3 Belief Guidance ({r['kernel'].upper()}, \\texttt{{dit630@0}}, VAL) & "
                f"{fmt_ci(parse_float(r['median_diff']), parse_float(r['ci_lo']), parse_float(r['ci_hi']), signed=True)} "
                f"({fmt_pct(parse_float(r['mean_reduction']), digits=1)} red.) & "
                f"{fmt_p(parse_float(r['p_holm']))} & "
                f"{'Accepted' if r['accept'].lower() == 'true' else 'Rejected'} \\\\"
            )

    header = [
        r"Variant / Comparison & Primary effect [95\% CI] & $p_{\mathrm{Holm}}$ & Decision \\"
    ]
    tex = wrap_table(
        caption=(
            r"W6 inference-time variants: pre-registered primary outcomes for V1 (Best-of-16, CONF25), "
            r"V2 (CFG=1 with cached conditioning, CONF25), and V3 (belief guidance, VAL)."
        ),
        label="tab:w6_variants",
        colspec="lccc",
        header_rows=header,
        body_rows=body,
        note=(
            r"All three variants are independently reviewed (Report~11). Only V2 is accepted: "
            r"it cuts generation time to $29$--$56\%$ and lowers $E_{\mathrm{arclen}}$ to $0.19$--$0.58\times$ when reinvesting "
            r"the saved budget into additional Adam steps ($25/25$ CONF25 shapes). V1 reverses under $E_{\mathrm{param}}$; "
            r"V3 improves by $<6\%$ (target $\ge 10\%$, $0/8$ tests accepted)."
        ),
        source_rel=[
            "w6/v1_conf/v1_primary.csv",
            "w6/v2_conf/v2_primary.csv",
            "w6/v3_val/v3_primary.csv",
        ],
        resize_to_textwidth=True,
    )
    return tex, {"ok": True}


def build_tab_w8_screening(
    root: pathlib.Path, sources: set[pathlib.Path]
) -> tuple[str, dict[str, Any]]:
    scr_p = root / "w8/screen/screen_table.csv"
    ax_p = root / "w8/axis_report/axis_full_table.csv"
    sources.update({scr_p, ax_p})

    scr = read_csv_rows(scr_p)
    ax = read_csv_rows(ax_p)

    body = [r"\multicolumn{7}{l}{\emph{Panel A: Backbone screening (9 architectures, 13\,320 updates, 1 seed, VAL, ratio vs.\ \texttt{BB0})}} \\"]
    for r in scr:
        cand = r["candidate"]
        params_m = parse_float(r["params"]) / 1e6
        infer_ms = parse_float(r["infer_ms"])
        q_arc = parse_float(r["q_e_arc_it200"])
        q_par = parse_float(r["qp_e_par_it200"])
        ratio = parse_float(r["q_ratio_bb0"])
        lo = parse_float(r["q_ratio_lo"])
        hi = parse_float(r["q_ratio_hi"])
        tag = "Local core" if cand == "BB0" else ("Local add." if cand == "BB2" else "Screen only")
        ratio_s = "1.00 (ref.)" if cand == "BB0" else fmt_ci(ratio, lo, hi)
        body.append(
            f"\\texttt{{{cand}}} & {params_m:.1f}M & {infer_ms:.1f} & "
            f"{q_arc:.4f} & {q_par:.4f} & {ratio_s} & {tag} \\\\"
        )

    body.append(r"\midrule")
    body.append(r"\multicolumn{7}{l}{\emph{Panel B: Selected axis variants on \texttt{BB2} (13\,320 updates, ratio vs.\ \texttt{BB2})}} \\")
    for cand in ["CE1", "CE4", "GF1", "GF2", "GF3", "GF4", "GF5", "TR1", "TR3a", "TR3b"]:
        r = _find_row(ax, lambda x, c=cand: x["candidate"] == c, f"axis {cand}")
        params_m = parse_float(r["params"]) / 1e6
        infer_ms = parse_float(r["infer_ms_median"])
        q_arc = parse_float(r["Q"])
        q_par = parse_float(r["Q_param"])
        ratio = parse_float(r["q_ratio_vs_R"])
        lo = parse_float(r["q_lo"])
        hi = parse_float(r["q_hi"])
        if cand == "CE4":
            tag = "Local core"
        elif cand in ("CE1", "GF2"):
            tag = "Cluster opt."
        else:
            tag = "Screen only"
        body.append(
            f"\\texttt{{{cand}}} & {params_m:.1f}M & {infer_ms:.1f} & "
            f"{q_arc:.4f} & {q_par:.4f} & {fmt_ci(ratio, lo, hi)} & {tag} \\\\"
        )

    header = [
        r"Candidate & Params & Infer (ms) & $Q$ ($E_{\mathrm{arclen}}$) & $Q_{\mathrm{param}}$ & Paired $Q$ ratio [95\% CI] & Full-budget status \\"
    ]
    tex = wrap_table(
        caption=(
            r"W8 architecture screening on VAL (13\,320 updates, 1 seed, $n=24$ densities): "
            r"backbones (Panel A) and key axis variants on \texttt{BB2} (Panel B)."
        ),
        label="tab:w8_screening",
        colspec="lrrrrcl",
        header_rows=header,
        body_rows=body,
        note=(
            r"Independently reviewed (W8 screening \& amendment). Exploratory screening only; "
            r"no architecture recommendation before CONF25 full-budget confirmation (119\,880 updates, 3 seeds). "
            r"Amended local full-budget plan runs \texttt{BB0} + \texttt{CE4} (core) and \texttt{BB2} "
            r"(cutoff 2027-01-09 00:00, fixed Holm $m=2$); \texttt{CE1} (51\,h, 294\,ms, lowest absolute median $Q=0.0902$, "
            r"paired ratio $1.057$ vs.\ \texttt{BB0}) and \texttt{GF2} remain in the 15-run cluster option."
        ),
        source_rel=[
            "w8/screen/screen_table.csv",
            "w8/axis_report/axis_full_table.csv",
        ],
        resize_to_textwidth=True,
    )
    return tex, {"n_backbones": len(scr)}


def build_tab_literature_core_matrix(
    root: pathlib.Path, sources: set[pathlib.Path]
) -> tuple[str, dict[str, Any]]:
    mat_p = root / "literature_second_pass/core_papers_matrix.csv"
    sources.add(mat_p)
    rows = read_csv_rows(mat_p)

    cluster_short = {
        "ergodic_flow_matching": "Ergodic FM",
        "learned_coverage_control": "Coverage Policy",
        "learned_coverage_path": "Coverage Path",
        "ergodic_start_selection": "Ergodic Start",
        "prior_plus_stein": "Prior + Stein",
        "warm_start_audit": "Warm-Start Audit",
        "flow_warm_start": "FM Warm-Start",
        "multimodal_warm_start": "Multi-Start",
        "warm_start_ood_failure": "OOD Failure",
        "gp_ipp_vs_ergodic": "GP-IPP vs. Ergodic",
        "dynamic_ergodic_ipp": "Dynamic Ergodic",
        "bspline_flow_matching": "B-Spline FM",
        "constrained_stein_opt": "Constrained Stein",
        "svgd_active_sensing": "SVGD Active Sens.",
        "diffusion_exploration": "Diffusion IPP",
        "bezier_warm_start": "Bezier Warm-Start",
        "ergodic_sensor_footprint": "Sensor Footprint",
        "dynamic_hedac_ergodic": "Dynamic HEDAC",
        "nonconvex_ergodic_control": "Nonconvex Ergodic",
        "ak_gp_ipp": "AK GP-IPP",
        "one_step_drift_motion": "One-Step Drift",
    }

    body = []
    full_text_count = 0
    bib_keys: list[str] = []
    for r in rows:
        key = r["bib_key"].strip()
        bib_keys.append(key)
        rd = r["read_depth"].strip()
        if rd == "full_text":
            full_text_count += 1
            rd_s = "Full text"
        else:
            rd_s = "Abstract only"
        venue_s = tex_escape(r["venue"].strip())
        if len(venue_s) > 28:
            venue_s = venue_s[:25] + "..."
        cl = tex_escape(cluster_short.get(r["cluster"].strip(), r["cluster"].strip()))
        adopt = tex_escape(r["adopt_or_limit"].strip())
        if len(adopt) > 95:
            adopt = adopt[:92].rstrip() + "..."
        body.append(
            f"\\cite{{{key}}} & {r['year'].strip()} & {venue_s} & {cl} & {rd_s} & {adopt} \\\\"
        )

    header = [
        r"Work & Year & Venue & Topic & Depth & Relation / Key takeaway for this thesis \\"
    ]
    tex = wrap_table(
        caption=(
            f"Core literature matrix from Week-3 deep search ({len(rows)} core papers; "
            f"{full_text_count}/{len(rows)} read in full text, {len(rows) - full_text_count}/{len(rows)} "
            r"paywalled abstract-only)."
        ),
        label="tab:literature_core_matrix",
        colspec=r"lclllp{6.6cm}",
        header_rows=header,
        body_rows=body,
        note=(
            r"Report~13 §§1--7 are independently reviewed; full-text extractions (§§4a--4b) and the "
            r"core matrix were cross-checked only against stored abstracts; full-text details await non-author review. "
            r"Every \texttt{\textbackslash cite\{\}} key is verified against \texttt{13\_thesis\_master.bib}."
        ),
        source_rel=["literature_second_pass/core_papers_matrix.csv"],
        resize_to_textwidth=True,
    )
    return tex, {
        "n_papers": len(rows),
        "full_text": full_text_count,
        "abstract_only": len(rows) - full_text_count,
        "bib_keys": bib_keys,
    }


def extract_bib_keys(bib_path: pathlib.Path) -> set[str]:
    text = bib_path.read_text(encoding="utf-8", errors="replace")
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", text))


def audit_prefreeze_consistency(root: pathlib.Path) -> dict[str, Any]:
    """Audit all top-level reports for broken links, BibTeX alignment, and stale claims."""
    md_files = sorted(
        p for p in root.glob("*.md") if p.name not in ("STATUS.md", "decisions.md")
    )
    link_re = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
    broken_links: list[dict[str, Any]] = []
    total_links = 0

    for md in md_files:
        text = md.read_text(encoding="utf-8", errors="replace")
        for m in link_re.finditer(text):
            target = m.group(2).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            if target.startswith("[") or "Ziel:" in target:
                continue
            clean = target.split("#")[0].split("?")[0]
            if not clean:
                continue
            total_links += 1
            resolved = (md.parent / clean).resolve()
            if not resolved.exists() and not pathlib.Path(clean).resolve().exists():
                line_no = text[: m.start()].count("\n") + 1
                broken_links.append(
                    {"file": md.name, "line": line_no, "target": target}
                )

    stale_patterns = [
        (
            "99_s7_running",
            "99_abschlussbericht.md",
            r"rechnet S7",
            "S7 was paused and deferred on 2027-01-02 04:55 in favor of W8 and Part B.",
        ),
        (
            "99_metric_open",
            "99_abschlussbericht.md",
            r"Welches Fehlerma. f.hrt die Thesis\?",
            "Philipp decided E_arclen as primary metric (co-reporting E_param) on 2027-01-02.",
        ),
        (
            "99_fobs_needs_action",
            "99_abschlussbericht.md",
            r"auf den Stressformen und mit Hindernissen",
            "F-OBS failed the tours16 fairness gate on 2027-01-02 (reviewed #181) and was retracted (algorithm, diversity, and resampling all differ).",
        ),
        (
            "99_drive_g_full",
            "99_abschlussbericht.md",
            r"G: ist mit 0,25 GiB praktisch voll",
            "Drive G: was cleared on 2027-01-01/02 (~154 GiB free); update before final report.",
        ),
        (
            "99_w8_15_local",
            "99_abschlussbericht.md",
            r"Offen sind 15 Volltrainings",
            "Local W8 full budget was amended on 2027-01-02 to 9 runs (BB0, CE4, optional BB2); 15 runs remain cluster-only.",
        ),
        (
            "99_w8_four_against_bb0",
            "99_abschlussbericht.md",
            r"testet vier Kandidaten gegen BB0 auf CONF25",
            "Amended local W8 confirmation tests 2 candidates (CE4, BB2) against BB0 with fixed Holm m=2.",
        ),
        (
            "99_mufm_unread_title_only",
            "99_abschlussbericht.md",
            r"MUFM-RPL \(ACC 2026\) nutzt laut Titel",
            "MUFM-RPL metadata & abstract were verified (Gao et al., ACC 2026, pp. 2645-2650); only full text remains behind paywall.",
        ),
        (
            "12_slide11_20_of_25",
            "12_thesis_asset_map.md",
            r"138 Quellen, 20/25 Volltexte",
            "Core matrix reached 21/25 full texts (Lanca et al. arXiv:2503.11235) and 333 unified entries in 13_thesis_master.bib.",
        ),
    ]

    stale_findings: list[dict[str, Any]] = []
    for fid, fname, pat, reason in stale_patterns:
        fpath = root / fname
        if not fpath.exists():
            continue
        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(lines, 1):
            if re.search(pat, line):
                stale_findings.append(
                    {
                        "id": fid,
                        "file": fname,
                        "line": idx,
                        "snippet": line.strip()[:140],
                        "reason": reason,
                    }
                )

    master_bib = root / "13_thesis_master.bib"
    mat_p = root / "literature_second_pass/core_papers_matrix.csv"
    missing_bib_keys: list[str] = []
    master_bib_count = 0
    if master_bib.exists() and mat_p.exists():
        bkeys = extract_bib_keys(master_bib)
        master_bib_count = len(bkeys)
        for r in read_csv_rows(mat_p):
            k = r["bib_key"].strip()
            if k not in bkeys:
                missing_bib_keys.append(k)

    tsv_p = root / "w8/w8_full_table.tsv"
    tsv_rows = (
        len(tsv_p.read_text(encoding="utf-8").splitlines()) - 1
        if tsv_p.exists()
        else 0
    )

    return {
        "n_reports_scanned": len(md_files),
        "total_relative_links": total_links,
        "broken_links": broken_links,
        "stale_findings": stale_findings,
        "master_bib_entries": master_bib_count,
        "missing_core_bib_keys": missing_bib_keys,
        "w8_cluster_tsv_rows": tsv_rows,
    }


def build_tab_prefreeze_audit(
    audit: dict[str, Any],
) -> str:
    n_broken = len(audit["broken_links"])
    n_missing = len(audit["missing_core_bib_keys"])
    tsv_ok = audit["w8_cluster_tsv_rows"] == CLUSTER_W8_ARRAY_ROWS
    links_s = "Clean" if n_broken == 0 else r"\textbf{Fix broken links}"
    bib_s = (
        "All core keys present"
        if n_missing == 0
        else f"\\textbf{{{n_missing} missing core keys}}"
    )
    tsv_s = (
        r"Matches \texttt{--array=0-14\%3}"
        if tsv_ok
        else f"\\textbf{{Expected {CLUSTER_W8_ARRAY_ROWS} rows}}"
    )
    body = [
        f"Top-level Markdown reports scanned & {audit['n_reports_scanned']} & All relative links checked \\\\",
        f"Relative Markdown links broken & {len(audit['broken_links'])} / {audit['total_relative_links']} & {links_s} \\\\",
        f"Unified BibTeX entries (\\texttt{{13\\_thesis\\_master.bib}}) & {audit['master_bib_entries']} & {bib_s} \\\\",
        f"Cluster W8 array table rows (\\texttt{{w8\\_full\\_table.tsv}}) & {audit['w8_cluster_tsv_rows']} & {tsv_s} \\\\",
        f"Pre-freeze update reminders flagged in interim reports & {len(audit['stale_findings'])} & Logged for 09.01.\\ finalization \\\\",
    ]
    header = [r"Check & Measured count & Status / Action \\"]
    return wrap_table(
        caption=(
            r"Automated pre-freeze cross-report consistency summary across all top-level "
            r"project reports and bibliography artifacts."
        ),
        label="tab:prefreeze_audit",
        colspec="lcl",
        header_rows=header,
        body_rows=body,
        note=(
            r"Generated automatically by \texttt{export\_thesis\_tables.py}. "
            r"Detailed line references for every flagged interim statement in "
            r"\texttt{99\_abschlussbericht.md} are listed in "
            r"\texttt{thesis\_assets/prefreeze\_consistency\_checklist.md} for finalization after 2027-01-09 12:00."
        ),
        source_rel=["Kontext/2026-12-19_autonome_forschung/*.md", "13_thesis_master.bib"],
    )


def write_prefreeze_checklist_md(
    audit: dict[str, Any], out_path: pathlib.Path
) -> None:
    tsv_md = (
        "passt zum optionalen Cluster-Befehl `--array=0-14%3`"
        if audit["w8_cluster_tsv_rows"] == CLUSTER_W8_ARRAY_ROWS
        else f"**erwartet: {CLUSTER_W8_ARRAY_ROWS}**, Cluster-Befehl `--array=0-14%3` vor Gebrauch prüfen"
    )
    lines = [
        "# Vorab-Konsistenzprüfung vor dem Einfrieren am 09.01.2027",
        "",
        "- **Erzeugt von:** `thesis_architecture/research_2026_12/export_thesis_tables.py` (reine CPU-Prüfung, read-only auf Berichten und CSVs)",
        f"- **Geprüfte Hauptberichte:** `{audit['n_reports_scanned']}` Markdown-Dateien, `{audit['total_relative_links']}` relative Links (`{len(audit['broken_links'])}` defekt)",
        f"- **Bibliografie-Abgleich:** `{audit['master_bib_entries']}` Einträge in `13_thesis_master.bib`, `{len(audit['missing_core_bib_keys'])}` fehlende Kern-Schlüssel aus `core_papers_matrix.csv`",
        f"- **Cluster-Tabelle:** `w8/w8_full_table.tsv` enthält `{audit['w8_cluster_tsv_rows']}` Zeilen ({tsv_md}; für die lokale 9-Läufe-Auswahl sind die Indizes im Bericht explizit abzugrenzen)",
        "",
        "## Vormerkungen für die Endfassung nach dem Einfrieren (`#148` / `99_abschlussbericht.md`)",
        "",
        "Diese Punkte betreffen den Zwischenstand von `99_abschlussbericht.md` vor den Änderungen vom `02.01.2027` (Woche-3-Aktivierung, W8-Kürzung, `tours16`-Tor, Speicherbereinigung auf `G:`). `99_abschlussbericht.md` wird bewusst erst nach dem Einfrieren am `09.01. 12:00` vollständig überarbeitet; diese Liste verhindert, dass alte Textstellen stehen bleiben.",
        "",
    ]
    if audit["stale_findings"]:
        lines.extend(
            [
                "| ID | Datei & Zeile | Grund für Aktualisierung nach 09.01. |",
                "|---|---|---|",
            ]
        )
        for item in audit["stale_findings"]:
            lines.append(
                f"| `{item['id']}` | `{item['file']}:{item['line']}` | {item['reason']} |"
            )
    else:
        lines.append("Keine veralteten Zwischenstand-Formulierungen gefunden.")

    lines.extend(
        [
            "",
            "## Offene Nichtautor-Reviews (Stand 02.01.2027, vor Endfassung abschließen)",
            "",
            "1. Literatur-Nachtrag (`13` §§4a–4b, `r7`, `core_papers_matrix.csv`, `13_thesis_master.bib`, 13 Einträge aus Suchlauf 1).",
            "2. Thesis-Werkzeuge: geprüft in `reviews/thesis_tools_review_r1.md` (`#187`). Offen ist die Gegenprüfung der dabei gemachten Korrekturen und der neuen Teil-B-Tabelle.",
            "3. Teil-B-Ergebnisse (`14_prior_advantages.md`, `#185`).",
            "4. Nach Abschluss / Einfrieren (`09.01. 12:00`): W8-Volltrainings & CONF25 (`07`), Endfassung `99_abschlussbericht.md` (`#148`) und Präsentation `15_ergebnisvorstellung` (`#177`).",
            "",
            "*(Bereits am `02.01.2027` nicht-autorseitig abgeschlossen: `#178` W8-Kürzung & Guard, `#179` `codex_phase2`/Nachtrag, `#181` `tours16`-Tor/`14a` R2/`14b` §§1–4, `#182` Teil-B-Implementierung.)*",
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_preview_wrapper(out_dir: pathlib.Path, table_files: list[str]) -> pathlib.Path:
    wrapper = out_dir / "preview_all_tables.tex"
    inputs = "\n".join(f"\\input{{{name}}}" for name in table_files)
    content = (
        r"\documentclass[11pt,a4paper]{article}" + "\n"
        r"\IfFileExists{geometry.sty}{\usepackage[margin=1.8cm]{geometry}}{%" + "\n"
        r"  \setlength{\textwidth}{17cm}\setlength{\oddsidemargin}{-0.5cm}%" + "\n"
        r"  \setlength{\textheight}{24cm}\setlength{\topmargin}{-1cm}}" + "\n"
        r"\IfFileExists{booktabs.sty}{\usepackage{booktabs}}{%" + "\n"
        r"  \newcommand{\toprule}{\hline}%" + "\n"
        r"  \newcommand{\midrule}{\hline}%" + "\n"
        r"  \newcommand{\bottomrule}{\hline}%" + "\n"
        r"  \def\cmidrule(##1)##2{\cline{##2}}}" + "\n"
        r"\IfFileExists{infwarerr.sty}{\usepackage{graphicx}}{\newcommand{\resizebox}[3]{##3}}" + "\n"
        r"\usepackage{array}" + "\n"
        r"\usepackage{amsmath,amssymb}" + "\n"
        r"\usepackage[T1]{fontenc}" + "\n"
        r"\usepackage[utf8]{inputenc}" + "\n"
        r"\providecommand{\url}[1]{\texttt{#1}}" + "\n"
        r"\begin{document}" + "\n"
        r"\section*{Auto-Generated Thesis Tables Verification}" + "\n"
        + inputs
        + "\n"
        r"\bibliographystyle{plain}" + "\n"
        r"\bibliography{13_thesis_master}" + "\n"
        r"\end{document}" + "\n"
    )
    wrapper.write_text(content, encoding="utf-8")
    return wrapper


def run_pdflatex_compile_check(
    out_dir: pathlib.Path, bib_path: pathlib.Path
) -> dict[str, Any]:
    """Compile preview_all_tables.tex + 13_thesis_master.bib inside a temporary folder."""
    pdflatex = shutil.which("pdflatex")
    bibtex = shutil.which("bibtex")
    if not pdflatex or not bibtex:
        return {"ran": False, "reason": "pdflatex or bibtex not found on PATH"}

    with tempfile.TemporaryDirectory(prefix="thesis_tables_tex_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        for f in out_dir.glob("*.tex"):
            shutil.copy2(f, tmp_dir / f.name)
        shutil.copy2(bib_path, tmp_dir / "13_thesis_master.bib")

        def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                cmd,
                cwd=str(tmp_dir),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=45,
                check=False,
            )

        tex_cmd = [
            pdflatex,
            "--disable-installer",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "preview_all_tables.tex",
        ]
        p1 = _run(tex_cmd)
        if p1.returncode != 0:
            return {"ran": True, "ok": False, "stage": "pdflatex_1", "rc": p1.returncode, "tail": p1.stdout[-1200:]}
        pb = _run([bibtex, "preview_all_tables"])
        if pb.returncode != 0:
            return {"ran": True, "ok": False, "stage": "bibtex", "rc": pb.returncode, "tail": pb.stdout[-1200:]}
        p2 = _run(tex_cmd)
        if p2.returncode != 0:
            return {"ran": True, "ok": False, "stage": "pdflatex_2", "rc": p2.returncode, "tail": p2.stdout[-1200:]}
        p3 = _run(tex_cmd)
        if p3.returncode != 0:
            return {"ran": True, "ok": False, "stage": "pdflatex_3", "rc": p3.returncode, "tail": p3.stdout[-1200:]}

        log_text = (tmp_dir / "preview_all_tables.log").read_text(encoding="utf-8", errors="replace")
        blg_text = (tmp_dir / "preview_all_tables.blg").read_text(encoding="utf-8", errors="replace")
        undef_cites = re.findall(r"Citation `([^']+)' on page", log_text)
        undef_refs = re.findall(r"Reference `([^']+)' on page", log_text)
        bib_warnings = [ln for ln in blg_text.splitlines() if "Warning--" in ln]
        pdf_size = (tmp_dir / "preview_all_tables.pdf").stat().st_size if (tmp_dir / "preview_all_tables.pdf").exists() else 0

        ok = len(undef_cites) == 0 and len(undef_refs) == 0 and len(bib_warnings) == 0 and pdf_size > 0
        return {
            "ran": True,
            "ok": ok,
            "pdf_bytes": pdf_size,
            "undefined_citations": sorted(set(undef_cites)),
            "undefined_references": sorted(set(undef_refs)),
            "bibtex_warnings": bib_warnings,
        }


def export_all(
    research_dir: pathlib.Path,
    out_dir: pathlib.Path,
    checklist_path: pathlib.Path | None = None,
    compile_check: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sources: set[pathlib.Path] = set()

    tables: list[tuple[str, str, dict[str, Any]]] = []
    t1, m1 = build_tab_rq1_val_recovery(research_dir, sources)
    tables.append(("tab_rq1_val_recovery.tex", t1, m1))

    t2, m2 = build_tab_rq1_conf25_contrasts(research_dir, sources)
    tables.append(("tab_rq1_conf25_contrasts.tex", t2, m2))

    t3, m3 = build_tab_rq1_info_metrics(research_dir, sources)
    tables.append(("tab_rq1_info_metrics.tex", t3, m3))

    t4, m4 = build_tab_rq2_raw_and_anytime(research_dir, sources)
    tables.append(("tab_rq2_raw_and_anytime.tex", t4, m4))

    t5, m5 = build_tab_rq2_smoothness_and_tsvec(research_dir, sources)
    tables.append(("tab_rq2_smoothness_and_tsvec.tex", t5, m5))

    t6, m6 = build_tab_rq2_ood_and_tours16(research_dir, sources)
    tables.append(("tab_rq2_ood_and_tours16.tex", t6, m6))

    t_b, m_b = build_tab_part_b_confirmation(research_dir, sources)
    tables.append(("tab_part_b_confirmation.tex", t_b, m_b))

    t7, m7 = build_tab_w6_variants(research_dir, sources)
    tables.append(("tab_w6_variants.tex", t7, m7))

    t8, m8 = build_tab_w8_screening(research_dir, sources)
    tables.append(("tab_w8_screening.tex", t8, m8))

    t9, m9 = build_tab_literature_core_matrix(research_dir, sources)
    tables.append(("tab_literature_core_matrix.tex", t9, m9))

    # Write first: reports may link to a table that is exported for the first time.
    for fname, content, _ in tables:
        (out_dir / fname).write_text(content, encoding="utf-8")

    audit = audit_prefreeze_consistency(research_dir)
    t10 = build_tab_prefreeze_audit(audit)
    tables.append(("tab_prefreeze_report_audit.tex", t10, audit))

    written_files: list[str] = []
    for fname, content, _ in tables:
        (out_dir / fname).write_text(content, encoding="utf-8")
        written_files.append(fname)

    write_preview_wrapper(out_dir, written_files)

    if checklist_path is not None:
        write_prefreeze_checklist_md(audit, checklist_path)

    compile_result: dict[str, Any] = {"ran": False}
    if compile_check:
        compile_result = run_pdflatex_compile_check(
            out_dir, research_dir / "13_thesis_master.bib"
        )

    manifest = {
        "research_dir": str(research_dir).replace("\\", "/"),
        "out_dir": str(out_dir).replace("\\", "/"),
        "n_tables": len(written_files),
        "tables": written_files,
        "sources": {
            str(p.relative_to(research_dir)).replace("\\", "/"): {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            }
            for p in sorted(sources)
        },
        "audit_summary": {
            "n_reports_scanned": audit["n_reports_scanned"],
            "total_relative_links": audit["total_relative_links"],
            "n_broken_links": len(audit["broken_links"]),
            "n_stale_findings": len(audit["stale_findings"]),
            "master_bib_entries": audit["master_bib_entries"],
            "n_missing_core_bib_keys": len(audit["missing_core_bib_keys"]),
            "w8_cluster_tsv_rows": audit["w8_cluster_tsv_rows"],
        },
        "compile_check": compile_result,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Export deterministic LaTeX booktabs tables from canonical research CSVs "
            "and run a pre-freeze cross-report consistency audit."
        )
    )
    ap.add_argument(
        "--research_dir",
        type=pathlib.Path,
        default=DEFAULT_RESEARCH_DIR,
        help="Root directory of the autonomous research outputs.",
    )
    ap.add_argument(
        "--out_dir",
        type=pathlib.Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for generated .tex tables and manifest.json.",
    )
    ap.add_argument(
        "--checklist",
        type=pathlib.Path,
        default=DEFAULT_CHECKLIST_PATH,
        help="Output path for the German pre-freeze consistency checklist Markdown file.",
    )
    ap.add_argument(
        "--compile_check",
        action="store_true",
        help="Verify LaTeX + BibTeX compilation of all tables in a temporary directory.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = export_all(
        research_dir=args.research_dir,
        out_dir=args.out_dir,
        checklist_path=args.checklist,
        compile_check=args.compile_check,
    )
    print(
        f"Exported {manifest['n_tables']} LaTeX tables from {len(manifest['sources'])} CSVs "
        f"to {manifest['out_dir']}."
    )
    au = manifest["audit_summary"]
    print(
        f"Audit: {au['n_reports_scanned']} reports, {au['total_relative_links']} links "
        f"({au['n_broken_links']} broken), {au['n_stale_findings']} pre-freeze reminders, "
        f"{au['master_bib_entries']} bib entries ({au['n_missing_core_bib_keys']} missing core keys)."
    )
    cc = manifest["compile_check"]
    if cc.get("ran"):
        print(
            f"LaTeX compile check: ok={cc.get('ok')}, pdf_bytes={cc.get('pdf_bytes', 0)}, "
            f"undef_cites={len(cc.get('undefined_citations', []))}, "
            f"undef_refs={len(cc.get('undefined_references', []))}, "
            f"bib_warnings={len(cc.get('bibtex_warnings', []))}."
        )
        if not cc.get("ok"):
            print("Compile failure details:", json.dumps(cc, indent=2))
            return 2
    if (
        au["n_broken_links"] > 0
        or au["n_missing_core_bib_keys"] > 0
        or au["w8_cluster_tsv_rows"] != CLUSTER_W8_ARRAY_ROWS
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
