"""E2.7-T: why does the TSVEC residual grow from 100 to 1000 iterations?

Read-only re-analysis of run_prior_quality.py curve files (CPU only). For every
(run, method, pool, solver, iterations) it writes the median of log(E/R*) for both
metrics, path length, start error, constant-speed jerk and boundary contacts, plus a
"late rise" table: per (run, pool, solver) the share of cells whose error at 1000
iterations is above the error at 100 iterations and the median factor E(1000)/E(100).

Usage (from the repo root):
  .venv/Scripts/python.exe thesis_architecture/research_2026_12/tsvec_diag.py \
      --runs Kontext/2026-12-19_autonome_forschung/runs/e2_1_curves_val \
             Kontext/2026-12-19_autonome_forschung/runs/e2_5_curves_conf \
      --out Kontext/2026-12-19_autonome_forschung/e2_7/tsvec_diag
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

COLUMNS = ("log_ratio_E_arclen", "log_ratio_E_param", "length", "start_error",
           "jerk_constant", "boundary", "outside")
LATE = (100, 1000)


def load(run_dir):
    with open(Path(run_dir) / "curves.csv", newline="") as fh:
        return [r for r in csv.DictReader(fh) if r["stage"] == "S3"]


def medians(rows, run):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], int(r["pool"]), r["solver"], int(r["iterations"]))].append(r)
    out = []
    for (method, pool, solver, it), g in sorted(groups.items()):
        row = dict(run=run, method=method, pool=pool, solver=solver, iterations=it, n=len(g))
        for c in COLUMNS:
            row[c] = float(np.median([float(x[c]) for x in g]))
        out.append(row)
    return out


def late_rise(rows, run, metric):
    """Per (pool, solver, method): share of cells with E(1000) > E(100), median factor."""
    cell = defaultdict(dict)
    for r in rows:
        it = int(r["iterations"])
        if it in LATE:
            key = (int(r["pool"]), r["solver"], r["method"], r["shape"], r["seed"])
            cell[key][it] = float(r[metric])
    acc = defaultdict(list)
    for (pool, solver, method, _s, _d), v in cell.items():
        if len(v) == 2 and v[LATE[0]] > 0:
            f = v[LATE[1]] / v[LATE[0]]
            acc[(pool, solver, method)].append(f)
            acc[(pool, solver, "ALL")].append(f)
    out = []
    for (pool, solver, method), f in sorted(acc.items()):
        f = np.asarray(f)
        out.append(dict(run=run, metric=metric, pool=pool, solver=solver, method=method, n=len(f),
                        share_rise=float(np.mean(f > 1.0)),
                        median_factor=float(np.median(f)),
                        p90_factor=float(np.percentile(f, 90))))
    return out


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot(med, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = sorted({r["run"] for r in med})
    panels = [("log_ratio_E_arclen", "median log(E_arclen / R*)"),
              ("log_ratio_E_param", "median log(E_param / R*)"),
              ("length", "median path length"),
              ("jerk_constant", "median jerk RMS (constant speed)")]
    colors = {"adam": "#1565C0", "tsvec": "#D84315", "sun": "#00C853"}
    fig, axes = plt.subplots(len(runs) * 2, len(panels), figsize=(4.2 * len(panels), 3.2 * 2 * len(runs)),
                             facecolor="white", squeeze=False)
    for ri, run in enumerate(runs):
        for pi, pool in enumerate((1, 16)):
            for ci, (col, label) in enumerate(panels):
                ax = axes[2 * ri + pi, ci]
                for solver, color in colors.items():
                    # Median over all arms per iteration (arm medians pooled).
                    its = sorted({r["iterations"] for r in med if r["run"] == run and r["pool"] == pool
                                  and r["solver"] == solver})
                    for method in sorted({r["method"] for r in med if r["run"] == run}):
                        pts = [(r["iterations"], r[col]) for r in med if r["run"] == run and r["pool"] == pool
                               and r["solver"] == solver and r["method"] == method]
                        if not pts:
                            continue
                        x, y = zip(*sorted(pts))
                        ax.plot([max(v, 1) for v in x], y, color=color, alpha=0.35, lw=1)
                    if its:
                        ax.plot([], [], color=color, label=solver)
                ax.set_xscale("log")
                if col == "jerk_constant":
                    ax.set_yscale("log")
                ax.set_title(f"{run} | pool {pool}", fontsize=9, color="#1A1A2E")
                ax.set_xlabel("iterations (0 plotted at 1)", color="#555")
                ax.set_ylabel(label, color="#555")
                ax.grid(alpha=0.2)
                for s in ax.spines.values():
                    s.set_color("#ccc")
                if ri == 0 and pi == 0 and ci == 0:
                    ax.legend(frameon=False, fontsize=8)
    fig.suptitle("E2.7-T: solver curves per arm (one line per arm)", color="#1A1A2E")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="run_prior_quality curve run directories")
    ap.add_argument("--out", required=True, help="output directory for CSVs and the figure")
    ap.add_argument("--no_plot", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    med, rise = [], []
    for run_dir in a.runs:
        name = Path(run_dir).name
        rows = load(run_dir)
        med += medians(rows, name)
        for metric in ("E_arclen", "E_param"):
            rise += late_rise(rows, name, metric)
    write(out / "curve_medians.csv", med)
    write(out / "late_rise.csv", rise)
    if not a.no_plot:
        plot(med, out / "curves.png")
    for r in rise:
        if r["method"] == "ALL":
            print(f"{r['run']:18s} {r['metric']:8s} pool={r['pool']:2d} {r['solver']:5s} n={r['n']:4d} "
                  f"rise={r['share_rise']:.2f} median E1000/E100={r['median_factor']:.2f} "
                  f"p90={r['p90_factor']:.2f}")
    return med, rise


if __name__ == "__main__":
    main()
