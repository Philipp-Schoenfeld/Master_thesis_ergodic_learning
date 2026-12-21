"""Adaptive S5 sensitivity, preserving the original ten-test family."""
import json
from itertools import product

if __package__:
    from . import analyze_e1_stats as base
else:
    import analyze_e1_stats as base

ARMS = ("dit630+A25", "lawn")


def escalate(main, extra):
    names = {m["shape"] for m in main}
    expected = set(product(names, (3, 4), ARMS, ("ak",)))
    keys = {(m["shape"], m["seed"], m["method"], m["kernel"]) for m in extra}
    if len(extra) != 100 or keys != expected:
        raise ValueError("Expected exactly 100 paired AK missions")
    for m in extra:
        ref = next(x for x in main if x["shape"] == m["shape"] and x["kernel"] == "ak")
        if any(m[k] != ref[k] for k in ("H0", "H_ref")):
            raise ValueError("Reference mismatch")
    rows = base.primary_family(main, 60, base.DEFAULT_DUPLICATES, 10000)
    if len(rows) != 10 or any(r["n_pairs"] != 75 or r["n_units"] != 24 for r in rows):
        raise ValueError("Incomplete original family")
    target = next(r for r in rows if (r["kernel"], r["method_a"], r["method_b"]) == ("ak", *ARMS))
    target.update(base.contrast_row(main + extra, "ak", *ARMS, "RMDT90",
                                    base.rmdt_value("90", 60), base.DEFAULT_DUPLICATES, 10000))
    h = base.stats.holm([r["p"] for r in rows])
    for r, p, reject in zip(rows, h["p_adj"], h["reject"]):
        r.update(family="F1_adaptive_S5", p_holm=float(p), reject_holm=bool(reject))
    return rows


if __name__ == "__main__":
    dirs = [base.RUNS_ROOT / name for name in ("e1_1_main_val", "e1_1_s5_ak")]
    a, b = [json.loads((d / "manifest.json").read_text())["identity"] for d in dirs]
    if (a["config"] != b["config"] or a["code"] != b["code"] or
            a["checkpoints"]["dit630"] != b["checkpoints"]["dit630"]):
        raise ValueError("Check protocol, code and checkpoint before pooling")
    result = escalate(*(base.read_csv(d / "analysis/missions.csv") for d in dirs))
    base.write_csv(dirs[1] / "analysis/f1_adaptive_s5.csv", result)
