"""Print E1.6 Markdown tables from the completed local analysis. Never start or modify a run."""
import argparse
import json
from collections import defaultdict
from statistics import median

import numpy as np

if __package__:
    from . import analyze_e1_conf as conf
else:
    import analyze_e1_conf as conf

base = conf.base


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def index(rows, fields, expected):
    result = {tuple(row[k] for k in fields): row for row in rows}
    if len(result) != len(rows) or result.keys() != set(expected):
        raise ValueError(f"Missing, duplicate or unexpected rows for {fields}")
    return result


def check_protocol(val, panel, ref):
    """Only the target set differs from VAL. The reference must survey those same targets."""
    def settings(identity):
        return {k: v for k, v in identity["config"].items() if k not in ("shape_set", "truth_sha256")}

    if (settings(val) != settings(panel) or val["checkpoints"] != panel["checkpoints"]
            or any(panel["code"].get(k) != h for k, h in val["code"].items())):
        raise ValueError("VAL and CONF25 protocols, shared code or checkpoints differ")
    cfg, ref_code, ref = panel["config"], ref["code"], ref["config"]
    hashes = cfg["truth_sha256"]
    if (len(set(hashes.values())) != 25 or hashes != ref["truth_sha256"]
            or ref["shape_set"] != "CONF25" or ref["ds_survey"] != cfg["ds"] / 2
            or ref["noise"] != cfg["sensor"]["noise_std"]
            or ref["truth_res"] != cfg["sensor"]["truth_res"]
            or any(ref[k] != cfg[k] for k in ("family", "seg_budget", "device_type"))
            or any(ref[k] != cfg["belief"][k] for k in ("ak_fit_iters", "lengthscale", "gp_noise"))
            or any(panel["code"][k] != h for k, h in ref_code.items() if k in panel["code"])):
        raise ValueError("Incompatible CONF25 reference")


def check_distances(missions, rounds, href):
    """Return all realized lengths, including the final round and lawn approach."""
    grouped = defaultdict(list)
    def key(r):
        return r["kernel"], r["method"], r["shape"], r["seed"]

    for r in rounds:
        grouped[key(r)].append((r["round"], r["realized_len"]))
    if grouped.keys() != {key(m) for m in missions}:
        raise ValueError("Round and mission keys differ")
    lengths = defaultdict(list)
    for m in missions:
        k = key(m)
        h = href[m["kernel"]][m["shape"]]
        if (h["n_seeds"] != 3 or not h["H_ref"] < h["H0"] or h["H_ref"] != m["H_ref"]
                or h["H0"] != m["H0"] or not np.isclose(m["H_at_0"], m["H0"], atol=1e-7, rtol=0)):
            raise ValueError(f"Invalid reference for {k}")
        pairs = sorted(grouped[k])
        values = [v for i, v in pairs]
        if ([i for i, v in pairs] != list(range(int(m["n_rounds"]))) or min(values) < 0
                or not np.isclose(sum(values), m["final_cum_dist"], atol=1e-5, rtol=0)):
            raise ValueError(f"Invalid round lengths for {k}")
        lengths[k[:2]].extend(values)
    return lengths


def table(header, rows):
    lines = [header.split("|")]
    lines.append(["---"] * len(lines[0]))
    lines.extend(rows)
    return "\n".join("| " + " | ".join(map(str, cells)) + " |" for cells in lines)


def check_export(path, expected):
    """Compare parsed CSV rows, allowing undefined signed-rank statistics for all ties."""
    rows = base.read_csv(path)
    if len(rows) != len(expected):
        raise ValueError(f"Incomplete export: {path.name}")
    for row, target in zip(rows, expected):
        for field, value in target.items():
            if row[field] != value and not (isinstance(value, float) and np.isnan(value)
                                             and isinstance(row[field], float) and np.isnan(row[field])):
                raise ValueError(f"Stale {field} in {path.name}")
    return rows


def ci(r, col, prefix="ci", digits=2):
    return " ".join((f"{r[col]:.{digits}f}", f"[{r[prefix+'_lo']:.{digits}f}, {r[prefix+'_hi']:.{digits}f}]"))


def build(root):
    run, val, ref = (root / s for s in ("e1_6_conf", "e1_1_main_val", "e1_0_href_conf"))
    ad = run / "analysis"
    if not all(load(d / "status.json")["complete"] for d in (run, ref)):
        raise ValueError("Incomplete missions or reference")
    check_protocol(*(load(d / "manifest.json")["identity"] for d in (val, run)),
                   load(ref / "manifest.json")["identity"])
    cfg, f1 = conf.read_panel(ad, "CONF25")
    _, screening = conf.read_panel(val / "analysis", "VAL")
    ms = base.read_csv(ad / "missions.csv")
    conf.check_missions(ms, cfg["truth_sha256"])
    stats, controls = ad / "stats", ad / "stats_rounds"
    hfile = ref / "h_ref.json"
    if base._sha(hfile) != load(ad / "analysis_config.json")["href_sha"]:
        raise ValueError("Reference changed after replay")
    if any(load(p)["n_boot"] != 10_000 for p in (stats / "stats_config.json", controls / "stats_rounds_config.json")):
        raise ValueError("Statistics need 10 000 bootstrap draws")
    for stem in ("rounds_info", "horizons"):
        filename = stem + ".csv"
        digest = base._sha(ad / filename)
        if (digest != load(stats / "stats_config.json")["inputs"][stem]
                or digest != load(controls / "stats_rounds_config.json")["inputs"][filename]):
            raise ValueError(f"Stale statistics for {filename}")
    href = load(hfile)
    lengths = check_distances(ms, base.read_csv(ad / "rounds_info.csv"), href)
    check_export(stats / "f1_primary_contrasts.csv", base.primary_family(ms, 60, {}, 10_000))
    rep = check_export(stats / "f1_replication.csv", conf.replication(f1, screening))
    raw = check_export(stats / "f1_raw.csv", conf.raw_family(ms))
    recovery = check_export(stats / "recovery_by_method.csv", base.recovery_table(ms, 60, {}, 10_000))
    rec = index(recovery, ("kernel", "method"), lengths)
    pairs = [(k, n) for k in base.KERNELS for n in conf.RAW_NETS]

    def lead(name, field, value):
        rows = [r for r in base.read_csv(controls / name) if r[field] == value]
        if any(r["n_pairs"] != 75 or r["n_units"] != 25 for r in rows):
            raise ValueError("Incomplete planning-frequency controls")
        return index(rows, ("kernel", "net"), pairs)

    k1 = lead("k1_equal_rounds.csv", "round", 12)
    k2 = lead("k2_regression.csv", "D", 45)
    best = base.read_csv(stats / "best_per_horizon.csv")
    cells = [f"D={d}" for d in base.BEST_HORIZONS] + ["early_1-15", "late_45-60"]
    index(best, ("kernel", "method", "cell"), [(*p, cell) for p in lengths for cell in cells])
    sections = [
        table("Kernel|A|B|VAL A-B [95% CI]|VAL p Holm|CONF25 A-B [95% CI]|CONF25 p Holm|Direction|In VAL CI",
              [(r["kernel"], r["method_a"], r["method_b"], ci(r, "val_median", "val"),
                f'{r["val_p_holm"]:.4g}', ci(r, "conf_median", "conf"), f'{r["conf_p_holm"]:.4g}',
                r["direction"], r["conf_median_in_val_ci"]) for r in rep]),
        table("Kernel|Raw vs A25|RMDT90 difference [95% CI]|Nonzero / 25|One-sided p|p Holm|Reject",
              [(r["kernel"], r["method_a"], ci(r, "median_diff"), int(r["n_nonzero"]),
                f'{r["p_one_sided"]:.4g}', f'{r["p_holm"]:.4g}', r["reject_holm"]) for r in raw]),
        table("Kernel|Network|K1 H difference [95% CI]|Distance difference|Carried|K1 p Holm|K2 a [95% CI]|K2 p Holm|Matched fraction",
              [(*p, ci(k1[p], "median_diff", digits=4), f'{k1[p]["dist_diff_median"]:.2f}',
                int(k1[p]["n_carried"]), f'{k1[p]["p_holm"]:.4g}', ci(k2[p], "a", "a", 4),
                f'{k2[p]["p_holm"]:.4g}', f'{k2[p]["frac_dn_zero"]:.3f}') for p in pairs]),
        table("Kernel|Method|P90 [95% CI]|RMDT90 [95% CI]|Early stops|Ever r > 1|Rounds|Median length|Mean conformity",
              [(*p, ci(r, "seed_share_rec90", "seed_share_rec90", 3), ci(r, "rmdt90", "rmdt90"),
                int(r["n_admin_censored"]), f'{r["frac_r_gt1"]:.1%}', len(lengths[p]),
                f'{median(lengths[p]):.3f}', f'{r["mean_budget_conforming"]:.1%}') for p, r in rec.items()]),
        table("Kernel|Saturated / 25|Spread check failed|Median H_ref",
              [(k, sum(h["saturated"] for h in group.values()), sum(not h["accept_spread"] for h in group.values()),
                f'{median(h["H_ref"] for h in group.values()):.4f}') for k, group in href.items()]),
        table("Kernel|Window|Lowest median H|H [95% CI]|Shapes|Second|Paired gap [95% CI]",
              [(r["kernel"], r["cell"], r["method"], ci(r, "median_H", digits=4), int(r["n_units"]),
                r["runner_up"], ci(r, "gap_to_runner_up", "gap", 4)) for r in best if r["rank"] == 1])]
    return "\n\n".join(sections)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(build(base.RUNS_ROOT))
