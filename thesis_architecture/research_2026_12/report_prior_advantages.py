"""Exploratory supplement to Part B (#176): regime overview and time curve for report 14.

Read-only on the finished HOLD60 runs, CPU only (NumPy/SciPy/Matplotlib). The registered
verdicts stay in analyze_part_b.py; this script adds, clearly labelled as exploratory:
  - regimes.csv: dit630_c1 and mix1 against tours16 / tsp_2opt per stratum for Adam and Sun at
    equal time. Holm correction over ALL rows of this table, because it was searched as a whole.
  - time_curve.csv: E_arclen ratio against estimated wall time (Adam). Step counts follow from
    the calibrated start-up and step times. Only T = 0.41 s was measured end to end.
  - tails.csv: quantiles of E_arclen over runs (shape x start), per arm and stratum.

Run from the repository root:
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/report_prior_advantages.py --out <dir>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import analyze_part_b as apb  # noqa: E402
from research_2026_12 import stats  # noqa: E402

RUNS = _HERE.parents[1] / "Kontext" / "2026-12-19_autonome_forschung" / "runs"
GROUPS = ("all", *apb.STRATA)
OPPONENTS = ("tours16", "tsp_2opt")
STEP_GRID = 5
MAX_STEPS = 220


def steps_within(t: float, startup: float, dt: float) -> int | None:
    """Largest stored Adam budget that fits into t seconds; None if the start alone does not fit.

    Raises if the stored curves (up to MAX_STEPS) are too short, so no arm is silently handicapped.
    """
    if t < startup:
        return None
    k = int((t - startup) / dt / STEP_GRID + 1e-9) * STEP_GRID
    if k > MAX_STEPS:
        raise ValueError(f"{t} s needs {k} steps, but only {MAX_STEPS} are stored")
    return k


def contrast(idx, a, ka, b, kb, group, metric="E_arclen") -> dict:
    res = apb.paired_ratio_contrast(
        apb._filter_stratum(idx[(a, ka)], group), apb._filter_stratum(idx[(b, kb)], group), metric
    )
    keep = ("n_units", "effect", "ci_lo", "ci_hi", "units_a_better", "p_raw")
    return dict(stratum=group, a=a, b=b, k_a=ka, k_b=kb, metric=metric, **{k: res[k] for k in keep})


def regimes(t1, t2, clock) -> list[dict]:
    panels = [("adam", 100, t1, clock["K_eq_adam"])]
    panels += [("sun", int(ref), t2, clock["K_eq_sun"][ref]) for ref in ("25", "100")]
    rows = [
        dict(solver=solver, ref_steps=ref, **contrast(idx, a, int(k[a]), b, int(k[b]), g))
        for solver, ref, idx, k in panels for a in ("dit630_c1", "mix1") for b in OPPONENTS for g in GROUPS
    ]
    for r, p in zip(rows, stats.holm([r["p_raw"] for r in rows])["p_adj"]):
        r["holm_m_posthoc"], r["p_holm_posthoc"] = len(rows), float(p)
    return rows


def time_curve(t1, clock, times) -> list[dict]:
    start, dt = clock["startup_median_s"], clock["dt_adam_s"]
    rows = []
    for t in times:
        ka = steps_within(t, start["dit630_c1"], dt)
        if ka is None:
            continue
        for b in OPPONENTS:
            kb = steps_within(t, start[b], dt)
            rows += [dict(seconds=round(float(t), 4), **contrast(t1, "dit630_c1", ka, b, kb, g)) for g in GROUPS]
    return rows


def tails(t1, t2, clock) -> list[dict]:
    rows = []
    for solver, ref, idx, k in (("adam", 100, t1, clock["K_eq_adam"]),
                                ("sun", 25, t2, clock["K_eq_sun"]["25"]), ("sun", 100, t2, clock["K_eq_sun"]["100"])):
        for g in GROUPS:
            for arm in ("dit630_c1", "mix1", "tours16", "tsp_2opt", "ray"):
                v = np.array([float(r["E_arclen"]) for r in apb._filter_stratum(idx[(arm, int(k[arm]))], g).values()])
                q = np.percentile(v, [50, 75, 90])
                rows.append(dict(solver=solver, ref_steps=ref, stratum=g, arm=arm, steps=int(k[arm]), n_runs=v.size,
                                 q50=float(q[0]), q75=float(q[1]), q90=float(q[2]), max=float(v.max())))
    return rows


def _style(ax):
    ax.set_facecolor("white")
    ax.grid(alpha=0.2, color="#888")
    for sp in ax.spines.values():
        sp.set_color("#ccc")
    ax.tick_params(colors="#555")


def _ratio_axis(axis, ticks):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def figures(reg, curve, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    color = {"tours16": "#1565C0", "tsp_2opt": "#FF8F00"}
    label = {"tours16": "vs. 16 different tours", "tsp_2opt": "vs. one fast tour"}
    names = {"all": "all 60", "standard": "standard", "tour_weak": "hard targets", "rings": "hollow rings"}

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True, layout="constrained")
    fig.patch.set_facecolor("white")
    for ax, (solver, ref, title) in zip(axes, (("adam", 100, "Adam, about 0.41 s"),
                                               ("sun", 25, "Sun FM-Stein, about 0.9 s"),
                                               ("sun", 100, "Sun FM-Stein, about 3.2 s"))):
        _style(ax)
        ax.axvline(1, color="#555", ls="--", lw=1.1)
        for i, g in enumerate(GROUPS):
            for b, off in (("tours16", -0.14), ("tsp_2opt", 0.14)):
                r = next(x for x in reg if (x["solver"], x["ref_steps"], x["a"], x["b"], x["stratum"])
                         == (solver, ref, "dit630_c1", b, g))
                ax.errorbar(r["effect"], i + off, xerr=[[r["effect"] - r["ci_lo"]], [r["ci_hi"] - r["effect"]]],
                            fmt="o", ms=6, lw=2, capsize=3, color=color[b], label=label[b] if i == 0 else None)
        ax.set_xscale("log")
        ax.set_xlim(0.14, 4.2)
        _ratio_axis(ax.xaxis, [0.2, 0.5, 1, 2, 4])
        ax.set_title(title, color="#1A1A2E", fontsize=11)
        ax.set_xlabel("E_arclen ratio, network / tour", color="#1A1A2E")
    axes[0].set_yticks(range(len(GROUPS)), [names[g] for g in GROUPS], color="#1A1A2E")
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("Equal wall-clock time on 60 new shapes (below 1: learned prior better)", color="#1A1A2E", fontsize=12)
    fig.savefig(out / "fig_regimes.png", dpi=160, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.7), sharey=True, layout="constrained")
    fig.patch.set_facecolor("white")
    for ax, g in zip(axes, GROUPS):
        _style(ax)
        ax.axhline(1, color="#555", ls="--", lw=1.1)
        for b in OPPONENTS:
            p = [r for r in curve if r["stratum"] == g and r["b"] == b]
            x = [r["seconds"] for r in p]
            ax.fill_between(x, [r["ci_lo"] for r in p], [r["ci_hi"] for r in p], color=color[b], alpha=0.15, lw=0)
            ax.plot(x, [r["effect"] for r in p], color=color[b], lw=2, label=label[b])
        ax.set_yscale("log")
        _ratio_axis(ax.yaxis, [0.5, 1, 2, 4, 8])
        ax.set_title(names[g], color="#1A1A2E", fontsize=11)
        ax.set_xlabel("Estimated time [s]", color="#1A1A2E")
    axes[0].set_ylabel("E_arclen ratio, network / tour", color="#1A1A2E")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("Adam: tours win at short times, the learned prior catches up later", color="#1A1A2E", fontsize=12)
    fig.savefig(out / "fig_time_curve.png", dpi=160, facecolor="white")
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=RUNS, help="Folder holding partb_clock, partb_t1_adam, partb_t2_sun.")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    clock = json.loads((a.runs / "partb_clock" / "clock_summary.json").read_text(encoding="utf-8"))
    t1 = apb._index_curves(apb.read_csv(a.runs / "partb_t1_adam" / "curves.csv"))
    t2 = apb._index_curves(apb.read_csv(a.runs / "partb_t2_sun" / "curves.csv"))
    apb._check_hold60(t1, clock["K_eq_adam"], (0, 1), "adam")
    for ref in ("25", "100"):
        apb._check_hold60(t2, clock["K_eq_sun"][ref], (0,), "sun")
    a.out.mkdir(parents=True, exist_ok=True)
    reg = regimes(t1, t2, clock)
    # Upper end: every arm still fits into the stored 220 steps.
    curve = time_curve(t1, clock, [*np.arange(0.16, 0.561, 0.02), clock["T_eq_adam_s"] + 1e-9])
    curve.sort(key=lambda r: r["seconds"])
    apb.write_csv(a.out / "regimes.csv", reg)
    apb.write_csv(a.out / "time_curve.csv", curve)
    apb.write_csv(a.out / "tails.csv", tails(t1, t2, clock))
    figures(reg, curve, a.out)
    print(f"Supplement written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
