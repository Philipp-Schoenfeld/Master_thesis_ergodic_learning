"""Synthetic checks of the E2.1-T analysis (CPU, no run data)."""
import csv
import json
import math

import pytest

from research_2026_12 import analyze_e21t as t

SHAPES = ["A", "greek_upper_0", "s1", "s2", "s3", "s4", "s5", "s6"]
# log(E/R*) at 100 steps per setting: the network is worse under b1, better under b100.
LEVEL = {"b1": {"tsp_fill": 1.0, "dit630": 1.5, "ray": 2.0},
         "b100": {"tsp_fill": 1.0, "dit630": 0.8, "ray": 0.5},
         "free": {"tsp_fill": 1.0, "dit630": 1.0, "ray": 2.0}}


def rows_for(setting, methods=t.BASE + t.NET, shapes=SHAPES, s1_shift=0.0):
    out = []
    for si, shape in enumerate(shapes):
        for seed in range(3):
            for m in methods:
                base = dict(shape=shape, seed=str(seed), start_x="0", start_y="0", layout="none",
                            method=m, pool="16", steps="16", feasible="True", start_error="0")
                if setting == "b100":
                    base.update(tsvec_beta="100.0", tsvec_coupling="fixed")
                if setting == "free":
                    base.update(tsvec_beta="1.0", tsvec_coupling="none")

                def row(stage, solver, it, v):
                    return dict(base, stage=stage, solver=solver, iterations=str(it),
                                E_arclen=str(math.exp(v)), E_param=str(math.exp(v)), R_E_arclen="1.0",
                                log_ratio_E_arclen=str(v), log_ratio_E_param=str(v))
                out.append(row("S1", "none", 0, 3.0 + s1_shift))
                level = LEVEL[setting].get(m, 2.5) + 0.01 * si * (m == "dit630")
                late = 0.5 if setting == "b1" else -0.5
                for solver in (("adam", "tsvec") if setting == "b1" else ("tsvec",)):
                    for it, extra in ((25, 0.2), (100, 0.0), (1000, late)):
                        out.append(row("S3", solver, it, level + extra))
    return out


def save(path, rows, complete=True):
    path.mkdir()
    with open(path / "curves.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    (path / "status.json").write_text(
        json.dumps(dict(total_cells=n, complete_cells=n if complete else n - 1)))
    return path


@pytest.fixture
def inputs(tmp_path):
    conf_methods = t.BASE_BOTH + t.NET
    val = [save(tmp_path / f"v_{s}", rows_for(s)) for s in t.SETTINGS]
    conf = [save(tmp_path / f"c_{s}", rows_for(s, conf_methods, [f"conf_{i}" for i in range(8)]))
            for s in t.SETTINGS]
    refs = [dict(shape=s, seed=str(d), layout="none", start_x="0", start_y="0", objective="E_arclen",
                 R_frozen="1.0", feasible="True", start_error="0") for s in SHAPES for d in range(3)]
    with open(tmp_path / "refs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(refs[0]))
        w.writeheader()
        w.writerows(refs)
    (tmp_path / "freeze.json").write_text(json.dumps(
        {"choices": {"tsvec": {"baseline": "tsp_fill", "network": "dit630"}}}))
    return tmp_path, val, conf


def run(root, val, conf):
    t.main(["--val", *map(str, val), "--conf", *map(str, conf), "--val_refs", str(root / "refs.csv"),
            "--freeze", str(root / "freeze.json"), "--out_dir", str(root / "out")])
    with open(root / "out" / "e21t_residual.csv", newline="") as fh:
        residual = list(csv.DictReader(fh))
    return residual, json.loads((root / "out" / "e21t_arms.json").read_text())


def test_contrast_direction_units_and_reselection(inputs):
    residual, arms = run(*inputs)
    table = {(r["panel"], r["setting"], r["pair"]): r for r in residual
             if (r["iterations"], r["metric"]) == ("100", "E_arclen")}
    assert table["VAL", "b1", "frozen"]["n_units"] == "7"  # A and greek_upper_0 merged
    assert table["CONF25", "b1", "frozen"]["n_units"] == "8"
    assert float(table["VAL", "b1", "frozen"]["factor_median"]) > 1.5    # network worse
    assert float(table["VAL", "b100", "frozen"]["factor_median"]) < 0.9  # network better
    # VAL selects ray under beta=100 and the same arm is then used on CONF25.
    assert arms["reselected"]["b100"]["baseline"] == "ray"
    assert table["CONF25", "b100", "reselected"]["baseline"] == "ray"
    assert float(table["CONF25", "b100", "reselected"]["factor_median"]) > 1.2
    with open(inputs[0] / "out" / "e21t_late_rise.csv", newline="") as fh:
        rise = {(r["panel"], r["run"], r["metric"]): float(r["share_rise"])
                for r in csv.DictReader(fh) if r["method"] == "ALL"}
    assert rise["VAL", "b1", "E_arclen"] == 1.0
    assert rise["VAL", "b100", "E_arclen"] == 0.0


def test_refuses_swapped_incomplete_and_unpaired_runs(inputs):
    root, val, conf = inputs
    with pytest.raises(ValueError, match="solver setting"):
        run(root, [val[0], val[2], val[1]], conf)
    broken = save(root / "incomplete", rows_for("b100"), complete=False)
    with pytest.raises(ValueError, match="Incomplete"):
        run(root, [val[0], broken, val[2]], conf)
    shifted = save(root / "shifted", rows_for("b100", s1_shift=0.1))
    with pytest.raises(ValueError, match="Start pools differ"):
        run(root, [val[0], shifted, val[2]], conf)
