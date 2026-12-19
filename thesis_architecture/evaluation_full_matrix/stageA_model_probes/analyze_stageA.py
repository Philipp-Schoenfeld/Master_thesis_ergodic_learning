"""Analysis of the Stage A sampler probes (pre-registered protocol, see Kontext/2026-12-16_unet_dit_research/01_synthese.md).

Confirmatory part (pre-registered):
  primary metric  = E_arclen of the deployed trajectory after P1 refinement (200 Adam iterations),
  baseline        = euler16_cfg2,
  contrasts       = C1 midpoint16_cfg2, C2 heun16_cfg2, C3 euler16_icfg2, C4 euler16_cfg1,
  family          = 4 contrasts x 2 models = 8 tests, Holm-corrected,
  test            = two-sided Wilcoxon signed-rank over shapes on log(contrast / baseline),
  effect size     = median log-ratio with paired bootstrap 95 % CI (resampling shapes).
Everything else (screening grid, mu interventions, anytime curves, P2 best-of-M, latency) is exploratory.

Usage:
  python analyze_stageA.py --csv results/stageA_dev.csv --tag dev
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

THIS_DIR = Path(__file__).resolve().parent
BASELINE = "euler16_cfg2"
PRIMARY_CONTRASTS = {
    "C1": "midpoint16_cfg2",
    "C2": "heun16_cfg2",
    "C3": "euler16_icfg2",
    "C4": "euler16_cfg1",
}
PRIMARY_METRIC = "p1_e_arc_it200"
SECONDARY_METRICS = ("raw_e_arc_sel", "raw_e_arc_mean", "raw_hel_sel", "raw_hel_mean", "start_err_max",
                     "p1_e_arc_it20", "p1_e_arc_it50",
                     "p2m1_e_arc_it200", "p2m4_e_arc_it200", "p2m16_e_arc_it200", "sample_ms", "p1_total_ms",
                     "p2m1_total_ms", "p2m4_total_ms", "p2m16_total_ms")
# The registered confirmatory family: these two models x 4 contrasts = 8 Holm-corrected tests, always.
# Any other model in the CSV is analysed as exploratory and never enters the correction.
CONFIRM_MODELS = ("dit630", "unet630")
MODEL_LABEL = {"dit630": "DiT (dit630)", "unet630": "U-Net (unet630)"}
N_BOOT = 10000

# Style (project guide + validated categorical slots 1-3)
C_TEXT, C_TEXT2, C_SPINE = "#1A1A2E", "#555555", "#cccccc"
INTEG_COLOR = {"euler": "#257de0", "midpoint": "#f47230", "heun": "#00b894"}
INTEG_MARKER = {"euler": "o", "midpoint": "s", "heun": "^"}
MODEL_COLOR = {"dit630": "#257de0", "unet630": "#f47230"}
MODEL_MARKER = {"dit630": "o", "unet630": "s"}
FALLBACK_STYLES = (("#00b894", "^"), ("#6a4ce2", "D"), ("#f2a600", "v"), ("#555555", "P"))


def model_style(model, models):
    """Colour, marker and label of a model; exploratory models get deterministic fallback styles."""
    if model in MODEL_COLOR:
        return MODEL_COLOR[model], MODEL_MARKER[model], MODEL_LABEL[model]
    extra = sorted(m for m in models if m not in MODEL_COLOR)
    color, marker = FALLBACK_STYLES[extra.index(model) % len(FALLBACK_STYLES)]
    return color, marker, f"{model} (exploratory)"


def style_axes(ax):
    ax.set_facecolor("white")
    ax.grid(True, alpha=0.2)
    for s in ax.spines.values():
        s.set_color(C_SPINE)
    ax.tick_params(colors=C_TEXT2, labelsize=9)
    ax.xaxis.label.set_color(C_TEXT)
    ax.yaxis.label.set_color(C_TEXT)
    ax.title.set_color(C_TEXT)


# ----------------------------------------------------------------------------- data
def load(path: Path, set_name: str | None):
    """Rows keyed by (model, config, shape) for exactly one evaluation set.

    A CSV holding several sets is refused unless `set_name` selects one, so development and
    confirmation shapes are never pooled. Later rows of the same key replace earlier ones only
    if they carry the primary metric (refined rows win over raw-only rows)."""
    with path.open(newline="", encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))
    sets = sorted({r["set"] for r in all_rows})
    if set_name is None:
        if len(sets) != 1:
            raise SystemExit(f"{path} contains sets {sets}; choose one with --set")
        set_name = sets[0]
    rows = {}
    for r in all_rows:
        if r["set"] != set_name:
            continue
        k = (r["model"], r["config"], r["shape"])
        if k not in rows or r.get(PRIMARY_METRIC, "") != "":
            rows[k] = r
    models = sorted({k[0] for k in rows})
    configs = list(dict.fromkeys(k[1] for k in rows))
    shapes = sorted({k[2] for k in rows})
    return rows, models, configs, shapes, set_name


def values(rows, model, config, shapes, metric):
    out = []
    for s in shapes:
        r = rows.get((model, config, s))
        v = r.get(metric, "") if r else ""
        out.append(float(v) if v not in ("", None) else math.nan)
    return np.asarray(out)


def paired_logratio(rows, model, cfg_a, cfg_b, shapes, metric):
    """log(metric[cfg_a] / metric[cfg_b]) on the shapes present in both."""
    a = values(rows, model, cfg_a, shapes, metric)
    b = values(rows, model, cfg_b, shapes, metric)
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    return np.log(a[ok] / b[ok])


def boot_ci_median(x: np.ndarray, seed: int = 0):
    if len(x) == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    med = np.median(x[idx], axis=1)
    return float(np.quantile(med, 0.025)), float(np.quantile(med, 0.975))


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def contrast_stats(rows, model, cfg, shapes, metric, seed=0):
    lr = paired_logratio(rows, model, cfg, BASELINE, shapes, metric)
    lo, hi = boot_ci_median(lr, seed)
    if len(lr) >= 5 and np.any(lr != 0):
        p = float(wilcoxon(lr, alternative="two-sided").pvalue)
    else:
        p = math.nan
    return {"n": len(lr), "med": float(np.median(lr)) if len(lr) else math.nan, "lo": lo, "hi": hi,
            "p": p, "wins": int((lr < 0).sum())}


def fmt_ratio(med, lo, hi):
    return f"{math.exp(med):.3f} [{math.exp(lo):.3f}, {math.exp(hi):.3f}]"


# ----------------------------------------------------------------------------- report sections
def primary_section(rows, models, shapes):
    """The registered family is fixed: CONFIRM_MODELS x PRIMARY_CONTRASTS = 8 tests, whatever the CSV holds.

    A test without data (model missing, contrast incomplete) keeps its place in the family with p = 1 and is
    marked unavailable, so the correction never shrinks. Other models are reported below, uncorrected."""
    tests = []
    for m in CONFIRM_MODELS:
        for cid, cfg in PRIMARY_CONTRASTS.items():
            st = contrast_stats(rows, m, cfg, shapes, PRIMARY_METRIC)
            tests.append((m, cid, cfg, st))
    avail = [np.isfinite(t[3]["p"]) and t[3]["n"] == len(shapes) for t in tests]
    adj = holm([t[3]["p"] if ok else 1.0 for t, ok in zip(tests, avail)])
    n_missing = avail.count(False)
    lines = ["## Pre-registered contrasts (P1, E_arclen after 200 Adam iterations)", "",
             "Ratio = median over shapes of contrast/baseline (baseline euler16_cfg2), paired bootstrap 95 % CI; "
             f"< 1 means the contrast is better. Wilcoxon two-sided, Holm over the registered family of {len(tests)} "
             f"tests ({' and '.join(CONFIRM_MODELS)} x {len(PRIMARY_CONTRASTS)} contrasts).", ""]
    if n_missing:
        lines += [f"**{n_missing} of {len(tests)} registered tests are unavailable** (missing or incomplete over "
                  f"{len(shapes)} shapes); they enter the correction with p = 1. "
                  "Confirmatory conclusions require the complete family.", ""]
    lines += ["| model | id | config | n | ratio [95 % CI] | wins | p | p_Holm |",
              "|---|---|---|---|---|---|---|---|"]
    out = []
    for (m, cid, cfg, st), pa, ok in zip(tests, adj, avail):
        if not ok:
            lines.append(f"| {m} | {cid} | {cfg} | {st['n']} | unavailable | | p := 1 | {pa:.4f} |")
            continue
        lines.append(f"| {m} | {cid} | {cfg} | {st['n']} | {fmt_ratio(st['med'], st['lo'], st['hi'])} | "
                     f"{st['wins']}/{st['n']} | {st['p']:.4f} | {pa:.4f} |")
        out.append((m, cid, cfg, st, pa))
    extra = [m for m in models if m not in CONFIRM_MODELS]
    if extra:
        lines += ["", "Exploratory models (same contrasts, outside the registered family, no correction):", "",
                  "| model | id | config | n | ratio [95 % CI] | wins | p |", "|---|---|---|---|---|---|---|"]
        for m in extra:
            for cid, cfg in PRIMARY_CONTRASTS.items():
                st = contrast_stats(rows, m, cfg, shapes, PRIMARY_METRIC)
                if st["n"]:
                    lines.append(f"| {m} | {cid} | {cfg} | {st['n']} | {fmt_ratio(st['med'], st['lo'], st['hi'])} | "
                                 f"{st['wins']}/{st['n']} | {st['p']:.4f} |")
    return lines, out


def secondary_section(rows, models, shapes):
    lines = ["## Primary contrasts on secondary metrics (exploratory, no correction)", "",
             "Median ratio contrast/baseline [paired bootstrap 95 % CI].", ""]
    for metric in SECONDARY_METRICS:
        lines += [f"### {metric}", "", "| model | " + " | ".join(f"{k} {v}" for k, v in PRIMARY_CONTRASTS.items()) + " |",
                  "|---|" + "---|" * len(PRIMARY_CONTRASTS)]
        for m in models:
            cells = []
            for cfg in PRIMARY_CONTRASTS.values():
                st = contrast_stats(rows, m, cfg, shapes, metric)
                cells.append(fmt_ratio(st["med"], st["lo"], st["hi"]) if st["n"] else "n/a")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


SCREEN_COLS = ("raw_e_arc_mean", "raw_e_arc_sel", "raw_hel_mean", "raw_hel_sel", "start_err_max", "ode_err_rms",
               "ode_ref_e_arc_mean", "diversity",
               "p1_e_arc_it20", "p1_e_arc_it50", "p1_e_arc_it200", "p2m1_e_arc_it200", "p2m4_e_arc_it200",
               "p2m16_e_arc_it200", "branch_evals", "sample_ms", "select_ms", "p1_total_ms", "p2m1_total_ms",
               "p2m4_total_ms", "p2m16_total_ms")


def screening_section(rows, models, configs, shapes):
    lines = ["## Screening grid (exploratory): medians over shapes", ""]
    for m in models:
        lines += [f"### {m}", "", "| config | n | " + " | ".join(SCREEN_COLS) + " |",
                  "|---|---|" + "---|" * len(SCREEN_COLS)]
        for c in configs:
            if "__" in c:
                continue
            vals = [values(rows, m, c, shapes, col) for col in SCREEN_COLS]
            n = int(np.isfinite(vals[0]).sum())
            if n == 0:
                continue
            cells = [f"{np.nanmedian(v):.4g}" if np.isfinite(v).any() else "" for v in vals]
            lines.append(f"| {c} | {n} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def screen_winners(rows, models, configs, shapes):
    """Per model and metric: configs with the lowest median log-ratio vs baseline (exploratory)."""
    lines = ["## Screening ranking vs baseline (exploratory, median ratio [95 % CI], lower is better)", ""]
    for metric in ("raw_e_arc_sel", "p1_e_arc_it20", PRIMARY_METRIC, "p2m16_e_arc_it200"):
        lines += [f"### {metric}", ""]
        for m in models:
            ranked = []
            for c in configs:
                if c == BASELINE or "__" in c:
                    continue
                st = contrast_stats(rows, m, c, shapes, metric)
                if st["n"]:
                    ranked.append((st["med"], c, st))
            ranked.sort()
            top = ", ".join(f"{c} {fmt_ratio(st['med'], st['lo'], st['hi'])} (wins {st['wins']}/{st['n']})"
                            for _, c, st in ranked[:3])
            lines.append(f"- **{m}**: {top}")
        lines.append("")
    return lines


def mu_section(rows, models, configs, shapes):
    mus = [c for c in configs if c.startswith(BASELINE + "__")]
    if not mus:
        return []
    lines = ["## Conditioning interventions on mu (exploratory)", "",
             "Median ratio intervention/original [95 % CI]; > 1 means the intervention hurts, i.e. the model uses mu.", "",
             "| model | intervention | raw_e_arc_mean | raw_e_arc_sel | p1_e_arc_it20 | p1_e_arc_it200 |",
             "|---|---|---|---|---|---|"]
    for m in models:
        for c in mus:
            cells = []
            for metric in ("raw_e_arc_mean", "raw_e_arc_sel", "p1_e_arc_it20", PRIMARY_METRIC):
                st = contrast_stats(rows, m, c, shapes, metric)
                cells.append(fmt_ratio(st["med"], st["lo"], st["hi"]) if st["n"] else "n/a")
            lines.append(f"| {m} | {c.split('__')[1]} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


# ----------------------------------------------------------------------------- figures
def fig_nfe(rows, models, shapes, out_png):
    metrics = (("raw_e_arc_mean", "raw E_arclen (mean of 16 candidates)"),
               ("ode_err_rms", "distance to Heun-256 solution (RMS)"),
               (PRIMARY_METRIC, "E_arclen after P1 refinement (200 it)"))
    fig, axes = plt.subplots(len(metrics), len(models), figsize=(4.6 * len(models), 3.1 * len(metrics)),
                             facecolor="white", squeeze=False)
    for j, m in enumerate(models):
        for i, (metric, ylabel) in enumerate(metrics):
            ax = axes[i, j]
            style_axes(ax)
            for integ in ("euler", "midpoint", "heun"):
                xs, med, q1, q3 = [], [], [], []
                for nfe in (4, 8, 16, 32):
                    v = values(rows, m, f"{integ}{nfe}_cfg2", shapes, metric)
                    v = v[np.isfinite(v)]
                    if len(v) == 0:
                        continue
                    xs.append(nfe)
                    med.append(np.median(v))
                    q1.append(np.quantile(v, 0.25))
                    q3.append(np.quantile(v, 0.75))
                if not xs:
                    continue
                ax.fill_between(xs, q1, q3, color=INTEG_COLOR[integ], alpha=0.12, linewidth=0)
                ax.plot(xs, med, color=INTEG_COLOR[integ], marker=INTEG_MARKER[integ], lw=2, ms=6,
                        label=integ)
            if metric == "raw_e_arc_mean":
                ref = values(rows, m, BASELINE, shapes, "ode_ref_e_arc_mean")
                if np.isfinite(ref).any():
                    ax.axhline(np.nanmedian(ref), color="#888888", ls="--", lw=1.2,
                               label="Heun-256 solution")
            ax.set_xscale("log", base=2)
            ax.set_xticks([4, 8, 16, 32])
            ax.set_xticklabels(["4", "8", "16", "32"])
            ax.set_yscale("log")
            if i == len(metrics) - 1:
                ax.set_xlabel("network evaluations per candidate (NFE, CFG 2)")
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            if i == 0:
                ax.set_title(MODEL_LABEL.get(m, m), fontsize=11)
            if i == 0 and j == len(models) - 1:
                ax.legend(frameon=False, fontsize=8, labelcolor=C_TEXT)
    fig.suptitle("Integrator and NFE screening: median over shapes, band = interquartile range",
                 color=C_TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160, facecolor="white")
    plt.close(fig)


def fig_contrasts(rows, models, shapes, primary, out_png):
    panels = (("raw_e_arc_sel", "raw, selected candidate"),
              ("p1_e_arc_it20", "P1 after 20 iterations"),
              (PRIMARY_METRIC, "P1 after 200 iterations (primary)"))
    cids = list(PRIMARY_CONTRASTS)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 3.6), sharey=True, facecolor="white")
    padj = {(m, cid): pa for m, cid, _, _, pa in primary}
    for ax, (metric, title) in zip(axes, panels):
        style_axes(ax)
        ax.axvline(1.0, color="#888888", lw=1)
        for k, m in enumerate(models):
            off = (k - (len(models) - 1) / 2) * 0.22
            for yi, cid in enumerate(cids):
                st = contrast_stats(rows, m, PRIMARY_CONTRASTS[cid], shapes, metric)
                if not st["n"]:
                    continue
                y = yi + off
                color, marker, label = model_style(m, models)
                ax.plot([math.exp(st["lo"]), math.exp(st["hi"])], [y, y], color=color, lw=2)
                ax.plot(math.exp(st["med"]), y, marker=marker, color=color, ms=7,
                        mec="white", mew=1.5, ls="none", label=label if yi == 0 else None)
                if metric == PRIMARY_METRIC and (m, cid) in padj:
                    ax.annotate(f"p_Holm={padj[(m, cid)]:.3f}", (math.exp(st["hi"]), y), xytext=(4, -3),
                                textcoords="offset points", fontsize=7, color=C_TEXT2)
        ax.set_xscale("log")
        lo, hi = ax.get_xlim()
        if metric == PRIMARY_METRIC:
            hi *= 1.35  # room for the p_Holm annotations inside the panel
            ax.set_xlim(lo, hi)
        # plain-number ticks instead of overlapping "a x 10^b" labels on short log ranges
        ticks = [v for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0) if lo <= v <= hi]
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("ratio to euler16_cfg2 (median, 95 % CI)")
    axes[0].set_yticks(range(len(cids)))
    axes[0].set_yticklabels([f"{cid} {PRIMARY_CONTRASTS[cid]}" for cid in cids], fontsize=9, color=C_TEXT)
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, fontsize=8, loc="lower right", labelcolor=C_TEXT)
    fig.suptitle("Pre-registered sampler contrasts (E_arclen ratio, < 1 = better than baseline)",
                 color=C_TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160, facecolor="white")
    plt.close(fig)


def fig_anytime(rows, models, shapes, out_png):
    cfgs = [BASELINE] + list(PRIMARY_CONTRASTS.values())
    colors = {BASELINE: "#257de0", "midpoint16_cfg2": "#f47230", "heun16_cfg2": "#00b894",
              "euler16_icfg2": "#f2a600", "euler16_cfg1": "#6a4ce2"}
    fig, axes = plt.subplots(1, len(models), figsize=(4.8 * len(models), 3.6), facecolor="white", squeeze=False)
    its = (0, 20, 50, 200)
    for ax, m in zip(axes[0], models):
        style_axes(ax)
        for c in cfgs:
            med = []
            for it in its:
                metric = "raw_e_arc_sel" if it == 0 else f"p1_e_arc_it{it}"
                v = values(rows, m, c, shapes, metric)
                med.append(np.nanmedian(v) if np.isfinite(v).any() else math.nan)
            ax.plot([1, 21, 51, 201], med, marker="o", ms=5, lw=2, color=colors[c], label=c)
        ax.set_xscale("log")
        ax.set_xticks([1, 21, 51, 201])
        ax.set_xticklabels(["0", "20", "50", "200"])
        ax.set_yscale("log")
        ax.set_xlabel("Adam refinement iterations (P1)")
        ax.set_title(MODEL_LABEL.get(m, m), fontsize=11)
    axes[0, 0].set_ylabel("median E_arclen of deployed trajectory")
    axes[0, -1].legend(frameon=False, fontsize=8, labelcolor=C_TEXT)
    fig.suptitle("Anytime behaviour of the primary configurations", color=C_TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=THIS_DIR / "results" / "stageA_dev.csv")
    ap.add_argument("--tag", default=None, help="output name tag (default: the analysed set name)")
    ap.add_argument("--set", default=None, help="evaluation set to analyse (required if the CSV holds several)")
    ap.add_argument("--out_dir", type=Path, default=THIS_DIR / "results")
    args = ap.parse_args()

    rows, models, configs, shapes, set_name = load(args.csv, args.set)
    tag = args.tag or set_name
    args.out_dir.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(int)
    for (m, c, _s) in rows:
        counts[(m, c)] += 1
    incomplete = [f"{m}/{c}: {n}" for (m, c), n in counts.items() if n != len(shapes)]

    lines = [f"# Stage A analysis ({tag})", "",
             f"Source: `{args.csv.name}`, evaluation set `{set_name}`; {len(rows)} rows, {len(models)} models, {len(configs)} configs, "
             f"{len(shapes)} shapes.", ""]
    if incomplete:
        lines += ["**Incomplete cells:** " + "; ".join(incomplete), ""]
    plines, primary = primary_section(rows, models, shapes)
    lines += plines + [""]
    lines += secondary_section(rows, models, shapes)
    lines += screen_winners(rows, models, configs, shapes)
    lines += mu_section(rows, models, configs, shapes)
    lines += screening_section(rows, models, configs, shapes)

    out_md = args.out_dir / f"stageA_{tag}_summary.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    fig_contrasts(rows, models, shapes, primary, args.out_dir / f"stageA_{tag}_contrasts.png")
    fig_anytime(rows, models, shapes, args.out_dir / f"stageA_{tag}_anytime.png")
    if any(c.startswith("midpoint4") for c in configs):
        fig_nfe(rows, models, shapes, args.out_dir / f"stageA_{tag}_nfe_integrators.png")
    print(f"wrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
