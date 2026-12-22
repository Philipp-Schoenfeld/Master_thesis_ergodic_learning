"""E2.1-T (#60): TSVEC pool-16 re-measurement, prior-vs-baseline contrast per solver setting.

Settings: ``b1`` = coupled pool, beta=1 (original E2.1/E2.5 run), ``b100`` = coupled pool,
beta=100 (main follow-up), ``free`` = uncoupled candidates, beta=1 (sensitivity). Everything is
exploratory (outside the Holm families) and CPU only; run directories are only read.

Per panel it writes
  <out>_residual.csv  network vs conventional start on log(E/R*) of the pool-16 winner, for the
                      frozen E2.7 pair and for the pair re-selected per setting on VAL,
  <out>_settings.csv  the same arm under b100/free vs b1, and every setting vs Adam (same arm),
  <out>_late_rise.csv share of cells whose error grows from 100 to 1000 iterations,
  <out>_arms.json     re-selected arms with their VAL ranks and the start-pool pairing check.

Usage (from thesis_architecture):
  python -m research_2026_12.analyze_e21t --val B1 B100 FREE --conf B1 B100 FREE \
      --val_refs best_known.csv --freeze val_freeze.json --out_dir DIR
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from .analyze_e27 import BASE, NET, density, failure
from .e27_residual import collect, compare
from .fingerprint import canonical_json, file_sha256
from .tsvec_diag import late_rise

SETTINGS = ("b1", "b100", "free")
EXPECTED = {"b1": (1.0, "fixed"), "b100": (100.0, "fixed"), "free": (1.0, "none")}
# Conventional starts measured on both panels; only these can be confirmed on CONF25.
BASE_BOTH = ("ray", "tsp_fill")
S1_RTOL = 1e-3
CP_ATOL = 1e-6


def load(run_dir, setting):
    """TSVEC (and, for b1, Adam) pool-16 rows of one run; checks completeness and the setting."""
    run_dir = Path(run_dir)
    status = json.loads((run_dir / "status.json").read_text())
    if status["complete_cells"] != status["total_cells"]:
        raise ValueError(f"Incomplete run {run_dir.name}: {status}")
    with open(run_dir / "curves.csv", newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["pool"] == "16" and r["steps"] == "16" and r["layout"] == "none"]
    # The runner writes the setting columns only when they differ from the defaults.
    found = {(float(r.get("tsvec_beta", 1)), r.get("tsvec_coupling", "fixed")) for r in rows}
    if found != {EXPECTED[setting]}:
        raise ValueError(f"{run_dir.name}: solver setting {found} is not '{setting}'")
    # A complete status file does not establish that the exported CSV is complete.
    cells = {(r["shape"], r["seed"], r["method"]) for r in rows}
    expected = {(s, str(i), m) for s in {r["shape"] for r in rows}
                for i in range(3) for m in methods_of(rows)}
    if cells != expected:
        raise ValueError(f"Incomplete shape/seed/method grid in {run_dir.name}")
    solvers = ("tsvec", "adam") if setting == "b1" else ("tsvec",)
    needed = {("S1", "none", "0")} | {
        ("S3", solver, it) for solver in solvers for it in ("25", "100", "1000")}
    seen = defaultdict(set)
    starts = {}
    for r in rows:
        slot = r["stage"], r["solver"], r["iterations"]
        if slot not in needed:
            continue
        key = r["shape"], r["seed"], r["method"]
        start = r["start_x"], r["start_y"]
        if slot in seen[key] or starts.setdefault(key[:2], start) != start:
            raise ValueError(f"Duplicate or unpaired curve in {run_dir.name}: {key} {slot}")
        seen[key].add(slot)
        for metric in ("E_arclen", "E_param"):
            e, value = float(r[metric]), float(r["log_ratio_" + metric])
            if not (math.isfinite(e) and e > 0 and math.isfinite(value)):
                raise ValueError(f"Invalid energy in {run_dir.name}: {key} {slot}")
    if any(seen[key] != needed for key in cells):
        raise ValueError(f"Incomplete solver budgets in {run_dir.name}")
    return rows


def methods_of(rows):
    return {r["method"] for r in rows}


def start_pool_check(base, other):
    """Relative S1 winner energy check, additional to the full control point comparison."""
    def s1(rows):
        return {(r["shape"], r["seed"], r["method"]): float(r["E_arclen"])
                for r in rows if r["stage"] == "S1"}
    a, b = s1(base), s1(other)
    if a.keys() != b.keys():
        raise ValueError("The runs cover different cells")
    def starts(rows):
        return {(r["shape"], r["seed"], r["start_x"], r["start_y"]) for r in rows if r["stage"] == "S1"}
    if starts(base) != starts(other):
        raise ValueError("The runs use different starts")
    worst = max(abs(a[k] - b[k]) / abs(a[k]) for k in a)
    if worst > S1_RTOL:
        raise ValueError(f"Start pools differ between settings (relative S1 deviation {worst:.3g})")
    return worst


def read_pools(directory, rows):
    """Read only the matched S1 cells, preserving the solver's candidate order."""
    pools = {}
    for r in rows:
        if r["stage"] != "S1":
            continue
        meta = dict(shape=r["shape"], seed=int(r["seed"]), method=r["method"], layout="none",
                    start_x=float(r["start_x"]), start_y=float(r["start_y"]), pool=16, steps=16)
        if "tsvec_beta" in r:
            meta.update(tsvec_beta=float(r["tsvec_beta"]), tsvec_coupling=r["tsvec_coupling"])
        stem = hashlib.sha256(canonical_json(meta).encode()).hexdigest()[:24]
        cell = json.loads((directory / "cells" / (stem + ".json")).read_bytes())
        s1, = (x for x in cell if x["stage"] == "S1")
        cp = np.asarray(s1["candidates_cp"], dtype=float)
        if (cp.shape != (16, 25, 2) or not np.isfinite(cp).all()
                or any(s1[k] != v for k, v in meta.items()) or s1["E_arclen"] != float(r["E_arclen"])):
            raise ValueError(f"Invalid S1 cell or CSV mismatch: {directory.name}/{stem}")
        pools[r["shape"], r["seed"], r["method"]] = cp
    return pools


def verify_panel(panel, dirs, runs, val_refs):
    """Check the runner manifests and all 16 initializations, including non-winners."""
    methods = set((BASE if panel == "VAL" else BASE_BOTH) + NET)
    worst = {}
    for setting, directory in zip(SETTINGS, dirs):
        identity = json.loads((directory / "manifest.json").read_bytes())["identity"]
        cfg = identity["config"]
        if setting == "b1":
            original = identity
        same = ("targets", "reference_csv", "reference_fingerprint", "budgets")
        if (cfg["shape_set"] != panel or len(cfg["targets"]) != 25
                or set(cfg["targets"]) != {r["shape"] for r in runs[setting]}
                or methods_of(runs[setting]) != methods or cfg["fixed_start_seed"] is not None
                or (cfg["beta"]["tsvec"], cfg.get("tsvec_coupling", "fixed")) != EXPECTED[setting]
                or cfg["beta"]["adam"] != 100 or identity["checkpoints"] != original["checkpoints"]
                or any(cfg[k] != original["config"][k] for k in same)
                or (panel == "VAL" and file_sha256(val_refs) != cfg["reference_csv"])):
            raise ValueError(f"Incompatible {panel} run: {directory.name}")
        pools = read_pools(directory, runs[setting])
        if setting == "b1":
            initial = pools
        else:
            worst[setting] = max(float(np.max(np.abs(initial[k] - pools[k]))) for k in initial)
            if worst[setting] > CP_ATOL:
                raise ValueError(f"Start pools differ in {panel}/{setting}: {worst[setting]:.3g}")
    return worst


def rank_arms(rows, refs, methods):
    """E2.7 VAL rule: failure rate (2 x R*) at 100 steps, then median E_arclen/R*, then name."""
    eligible = [r for r in refs if r["objective"] == "E_arclen" and r["layout"] == "none"]
    ref = {(r["shape"], int(r["seed"])): r for r in eligible}
    if len(ref) != len(eligible) or ref.keys() != {(r["shape"], int(r["seed"])) for r in rows}:
        raise ValueError("Duplicate or unmatched VAL references")
    ranks = {}
    for m in methods:
        units = defaultdict(list)
        selected = [r for r in rows if (r["method"], r["stage"], r["solver"], r["iterations"])
                    == (m, "S3", "tsvec", "100")]
        for r in sorted(selected, key=lambda x: (x["shape"], int(x["seed"]))):
            q = ref[r["shape"], int(r["seed"])]
            failed = failure(r, q)
            if failed is None:
                raise ValueError("Ineligible VAL reference")
            units[density(r["shape"])].append((failed, float(r["E_arclen"]) / float(q["R_frozen"])))
        if not units:
            raise ValueError(f"No TSVEC rows at 100 steps for {m}")
        ranks[m] = (float(np.mean([np.mean([f for f, _ in u]) for u in units.values()])),
                    median(median(e for _, e in u) for u in units.values()))
    return ranks


def select(ranks, group):
    return min((m for m in group if m in ranks), key=lambda m: (ranks[m], m))


def residual_table(runs, pairs, panel):
    table = []
    for setting, rows in runs.items():
        for label, (b, n) in pairs[setting].items():
            for r in compare(collect(rows, "tsvec", b), collect(rows, "tsvec", n), "tsvec"):
                table.append(dict(panel=panel, setting=setting, pair=label, baseline=b, network=n, **r))
    return table


def settings_table(runs, panel):
    """factor < 1: the setting has a lower residual than the reference solver for the same arm."""
    table = []
    for m in sorted(methods_of(runs["b1"])):
        b1 = collect(runs["b1"], "tsvec", m)
        adam = collect(runs["b1"], "adam", m)
        arms = {s: collect(rows, "tsvec", m) for s, rows in runs.items()}
        contrasts = [("tsvec_b1", b1, s) for s in SETTINGS[1:]] + [("adam_b100", adam, s) for s in SETTINGS]
        for name, reference, s in contrasts:
            for r in compare(reference, arms[s], "tsvec"):
                if r["iterations"]:  # S1 is shared by construction
                    table.append(dict(panel=panel, method=m, setting=s, reference=name, **r))
    return table


def write(path, rows):
    with open(path, "x", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--val", nargs=3, type=Path, required=True, metavar=("B1", "B100", "FREE"))
    p.add_argument("--conf", nargs=3, type=Path, required=True, metavar=("B1", "B100", "FREE"))
    p.add_argument("--val_refs", type=Path, required=True, help="best_known.csv of the VAL R* run")
    p.add_argument("--freeze", type=Path, required=True, help="val_freeze.json (frozen E2.7 arms)")
    p.add_argument("--out_dir", type=Path, required=True, help="output directory (files must not exist)")
    a = p.parse_args(argv)

    freeze = json.loads(a.freeze.read_text())
    frozen = freeze["choices"]["tsvec"]
    with open(a.val_refs, newline="") as stream:
        refs = list(csv.DictReader(stream))
    panels = {name: {s: load(d, s) for s, d in zip(SETTINGS, dirs)}
              for name, dirs in (("VAL", a.val), ("CONF25", a.conf))}
    arms = dict(s1_max_relative_deviation={}, ranks={}, reselected={}, s1_max_abs_cp_delta={})
    for name, runs in panels.items():
        arms["s1_max_relative_deviation"][name] = {
            s: start_pool_check(runs["b1"], runs[s]) for s in SETTINGS[1:]}
    # CSV-only fixtures have neither the E2.7 freeze hashes nor runner manifests.
    if "sha256" in freeze or any((d / "manifest.json").exists() for d in a.val + a.conf):
        for name, dirs in (("VAL", a.val), ("CONF25", a.conf)):
            arms["s1_max_abs_cp_delta"][name] = verify_panel(name, dirs, panels[name], a.val_refs)
    pairs = {}
    for s in SETTINGS:  # arms are chosen on VAL only and carried over to CONF25
        ranks = rank_arms(panels["VAL"][s], refs, BASE + NET)
        again = (select(ranks, BASE_BOTH), select(ranks, NET))
        arms["ranks"][s] = ranks
        arms["reselected"][s] = dict(baseline=again[0], network=again[1],
                                     best_baseline_all_four=select(ranks, BASE))
        pairs[s] = {"frozen": (frozen["baseline"], frozen["network"]), "reselected": again}

    residual, settings, rise = [], [], []
    for name, runs in panels.items():
        residual += residual_table(runs, pairs, name)
        settings += settings_table(runs, name)
        for s, rows in runs.items():
            s3 = [r for r in rows if r["stage"] == "S3" and r["solver"] == "tsvec"]
            for metric in ("E_arclen", "E_param"):
                rise += [dict(panel=name, **r) for r in late_rise(s3, s, metric)]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    write(a.out_dir / "e21t_residual.csv", residual)
    write(a.out_dir / "e21t_settings.csv", settings)
    write(a.out_dir / "e21t_late_rise.csv", rise)
    with open(a.out_dir / "e21t_arms.json", "x") as stream:
        json.dump(arms, stream, indent=2)
    print(json.dumps(arms, indent=2))
    for r in residual:
        print(f"{r['panel']:6s} {r['setting']:4s} {r['pair']:10s} {r['baseline']}/{r['network']} "
              f"{r['iterations']:4d} {r['metric']:8s} factor {r['factor_median']:.3f} "
              f"[{r['factor_lo']:.3f}, {r['factor_hi']:.3f}] better {r['net_better_units']}/{r['n_units']} "
              f"p={r['p_wilcoxon']:.3g}")
    if any(not math.isfinite(r["factor_median"]) for r in residual):
        raise ValueError("Non-finite contrast")


if __name__ == "__main__":
    main()
