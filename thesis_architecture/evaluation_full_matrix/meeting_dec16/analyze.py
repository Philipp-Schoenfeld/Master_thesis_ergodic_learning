"""Audit the local RBF/AK pilot and separate CPU controls. Run in this directory."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = ["belief_rmse", "E_truth", "swept06"]
KEY = ["kernel", "solver", "method"]


def family(name):
    for prefix, label in [("line_", "Lines"), ("islands_", "Islands"), ("rand_gmm", "Mixtures"),
                          ("organic_", "Organic"), ("rand_ana_poly", "Polygons")]:
        if name.startswith(prefix):
            return label
    if name in ("A", "a_lc") or name.startswith(("cjk_", "greek_", "korean_", "digit_")):
        return "Glyphs"
    raise ValueError(name)


def enrich(frame):
    keys = KEY + ["shape", "variant"]
    d = frame.sort_values(keys + ["round"]).copy()
    runs = d.groupby(keys)
    if not runs["round"].apply(lambda r: list(r) == list(range(5))).all():
        raise ValueError("Missing or duplicate rounds")
    if not np.isfinite(d[METRICS + ["seg_len", "path_len", "t_round"]]).all().all():
        raise ValueError("Non-finite measurement")
    if not np.allclose(runs.seg_len.cumsum(), d.path_len, atol=.0005):
        raise ValueError("Inconsistent distances")
    d["family"] = d["shape"].map(family)
    for m in METRICS:
        d["delta_" + m] = runs[m].diff()
    d["rmse_gain_per_unit"] = -d.delta_belief_rmse / d.seg_len.where(d.seg_len > 0)
    d["time_so_far"] = runs.t_round.cumsum()
    return d


def chart(d):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True, sharey="col")
    for row, kernel in enumerate(["rbf", "ak"]):
        for method, color, label in [("linear", "#b25b14", "Linear + TSVEC"),
                                      ("lawn", "#64748b", "Lawnmower"),
                                      ("dit630", "#1565C0", "DiT + TSVEC")]:
            sub = d[(d.kernel == kernel) & (d.method == method) & d.solver.isin(["baseline","tsvec"])]
            for j, metric in enumerate(METRICS):
                ax = axes[row,j]
                y = sub.groupby("round")[metric].mean()
                ax.plot(y.index+1, y, "o-", color=color, label=label, markersize=4, lw=2)
                ax.set_xticks(range(1,6))
                ax.grid(alpha=.2)
                for spine in ax.spines.values():
                    spine.set_color("#ccc")
                if not j:
                    ax.set_ylabel(kernel.upper(), weight="bold")
                if row:
                    ax.set_xlabel("Round")
    for ax, title in zip(axes[0], ["Belief RMSE (lower)", "Ergodic error (lower)", "Swept mass at 0.06 (higher)"]):
        ax.set_title(title, fontsize=11)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Active sensing   /   25 held-out targets, mean after each round", weight="bold")
    fig.tight_layout(rect=(0,.07,1,1))
    fig.savefig("rounds.png", dpi=160)
    plt.close(fig)


def guidance():
    source = pd.read_csv("pairs.csv")
    out = []
    for suite in ["showcase25", "stress"]:
        data = source[source.suite == suite]
        for model in ["dit630","unet630"]:
            idx = ["kernel","shape","variant","seed"]
            pair = data[data.method.isin([model,model+"_isvgd"])].pivot(index=idx,columns="method",values=["E_truth","seconds"])
            if pair.isna().any().any() or len(pair) != (175 if suite == "showcase25" else 252):
                raise ValueError("Unpaired guidance data")
            delta = pair.E_truth[model+"_isvgd"] - pair.E_truth[model]
            by_shape = delta.groupby(level="shape").mean()
            out.append(dict(suite=suite, model=model, pairs=len(delta), shapes=len(by_shape),
                            mean_delta=delta.mean(), median_delta=delta.median(),
                            seconds=pair.seconds[model].median(), guided_seconds=pair.seconds[model+"_isvgd"].median(),
                            p=wilcoxon(by_shape).pvalue))
    holm(out).to_csv("guidance.csv", index=False)


def holm(rows):
    stats = pd.DataFrame(rows).sort_values("p")
    stats["p_holm"] = (stats.p * np.arange(len(stats),0,-1)).cummax().clip(upper=1)
    return stats


def compare_initializers(pilot):
    end = pilot[(pilot["round"] == 4) & (pilot.method != "lawn")]
    tests = []
    rng = np.random.default_rng(20261216)
    for (kernel, solver), group in end.groupby(["kernel","solver"]):
        for metric in METRICS:
            wide = group.pivot(index="shape", columns="method", values=metric)
            change = (wide.dit630 - wide.linear).to_numpy()
            if len(change) != 25 or not np.isfinite(change).all():
                raise ValueError("Incomplete paired comparison")
            boot = rng.choice(change, (10000, 25)).mean(axis=1)
            lo, hi = np.quantile(boot, [.025, .975])
            tests.append(dict(kernel=kernel, solver=solver, metric=metric, n=len(change),
                              mean_difference=change.mean(), lo=lo, hi=hi, p=wilcoxon(change).pvalue))
    holm(tests).to_csv("dit_vs_linear.csv", index=False)


def tradeoffs(sweep, active):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    ax = axes[0]
    for model, label, color in [("dit630","DiT","#1565C0"), ("old500","U-Net 500","#b25b14"),
                                ("unet630","U-Net 630","#64748b")]:
        d = sweep[sweep.model == model].groupby("steps").mean(numeric_only=True)
        ax.plot(d.wall_ms, d.hellinger_mean, "o-", color=color, label=label, ms=4)
        if model == "dit630":
            for k in (8,16,50):
                ax.annotate(str(k), (d.loc[k,"wall_ms"],d.loc[k,"hellinger_mean"]),
                            xytext=(0,7), textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("GPU time / 16 candidates (ms, log scale)")
    ax.set_title("Mean Hellinger distance")
    ax.legend(frameon=False, fontsize=8)
    for ax, metric, title in zip(axes[1:], METRICS, ["Belief RMSE", "Ergodic error"]):
        wide = active[active["round"] == 4].pivot(index="shape", columns="weight", values=metric)
        change = (wide[.5] - wide[0.]).sort_values()
        ax.barh(change.index, change, color=np.where(change < 0, "#1565C0", "#b25b14"))
        ax.axvline(0, color="#555", lw=.9)
        ax.set_title(title)
        ax.set_xlabel("Guided minus plain (lower is better)")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color("#ccc")
    fig.suptitle("Flow steps on 25 targets (left)     /     Active guidance on six tasks (right)", weight="bold")
    fig.tight_layout()
    fig.savefig("tradeoffs.png", dpi=150)
    plt.close(fig)


def main():
    pilot = enrich(pd.read_csv("pilot.csv"))
    assert len(pilot) == 3250 and (pilot.groupby(KEY)["shape"].nunique() == 25).all()
    pilot.to_csv("pilot_deltas.csv", index=False)
    pilot.groupby(KEY + ["family","round"]).mean(numeric_only=True).to_csv("families.csv")
    pilot.groupby(KEY + ["round"]).mean(numeric_only=True).to_csv("round_means.csv")
    chart(pilot)
    compare_initializers(pilot)
    sweep = pd.read_csv("fewstep.csv")
    sweep["ode_dt"] = np.where(sweep.model == "selfsup", np.nan, 1. / sweep.steps)
    sweep.groupby(["model","steps"]).mean(numeric_only=True).to_csv("ode.csv")
    active = pd.read_csv("active_guidance.csv")
    assert len(active) == 60 and active.groupby(["shape","weight"])["round"].nunique().eq(5).all()
    assert (active.calls == np.where(active.weight == 0, 0, 5)).all()
    final = active[active["round"] == 4].groupby("weight")[METRICS + ["path_len"]].mean()
    final["median_plan_s"] = active.groupby("weight").plan_s.median()
    final.to_csv("active_summary.csv")
    guidance()
    tradeoffs(sweep, active)
    data = pd.read_csv("controls.csv").assign(kernel="rbf", variant=0)
    data["solver"] = np.where(data.method.str.startswith(("raw","lawn")), "baseline", "tsvec")
    controls = enrich(data)
    assert controls["shape"].nunique() == 41 and len(controls) == 705
    controls.to_csv("control_deltas.csv", index=False)
    end = controls[controls["round"] == 4]
    # Rank by the reference policy's reconstruction error, never by model performance.
    reference = end[end.method == "lawn4"][["shape", "family", "belief_rmse"]].copy()
    reference["difficulty"] = pd.qcut(reference.belief_rmse, 3, labels=["low", "medium", "high"])
    reference.sort_values("belief_rmse").to_csv("difficulty.csv", index=False)
    summary = end.groupby(["family","method"])[METRICS + ["path_len","time_so_far"]].mean()
    summary["n"] = end.groupby(["family","method"]).size()
    summary.to_csv("controls_by_family.csv")
    paired = end[end["shape"].isin(end.loc[end.method == "dit1","shape"])]
    assert len(paired) == 36 and paired.groupby("method")["shape"].nunique().eq(6).all()
    paired.groupby("method")[METRICS + ["path_len","time_so_far"]].mean().to_csv("decision.csv")
    holdout = end[end["shape"].isin(pilot["shape"]) & (end.solver == "baseline")]
    holdout.groupby("method")[METRICS + ["path_len","time_so_far"]].mean().to_csv("holdout.csv")


if __name__ == "__main__":
    main()
