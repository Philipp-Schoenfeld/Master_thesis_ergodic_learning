"""Regression tests for the Stage A harness (no checkpoints or GPU needed).

Run: python test_stageA_probes.py   (also collected by pytest if installed)
"""
from __future__ import annotations

import contextlib
import csv
import itertools
import tempfile
from pathlib import Path

import torch

import _paths  # noqa: F401
import analyze_stageA as an
import run_stageA_probes as rp
from sampler_variants import sample


@contextlib.contextmanager
def raises(exc):
    try:
        yield
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


def test_screen_is_full_cartesian_product():
    expected = {f"{i}{n}_{c}" for i, n, c in itertools.product(("euler", "midpoint", "heun"), (4, 8, 16, 32),
                                                                 ("cfg1", "cfg1.5", "cfg2", "icfg2"))}
    assert set(rp.SCREEN) == expected and len(rp.SCREEN) == 48
    for name, cfg in rp.PRIMARY.items():
        assert rp.SCREEN[name] == cfg


def test_ref_key_separates_interventions():
    keys = {rp.ref_key("dit630", 2.0, None, "shape_a", k) for k in (None, *rp.MU_VARIANTS)}
    assert len(keys) == 1 + len(rp.MU_VARIANTS)


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rp.FIELDS, restval="")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_raw_only_rows_are_not_done_for_refining_run(tmp_path):
    out = tmp_path / "x.csv"
    raw = {"set": "dev", "model": "m", "config": "euler16_cfg2", "shape": "s"}
    _write(out, [raw])
    assert rp.load_done(out, refine=False) == {("dev", "m", "euler16_cfg2", "s")}
    assert rp.load_done(out, refine=True) == set()
    _write(out, [dict(raw, **{rp.COMPLETE_MARKER: "0.1"})])
    assert rp.load_done(out, refine=True) == {("dev", "m", "euler16_cfg2", "s")}


def test_foreign_schema_is_refused(tmp_path):
    out = tmp_path / "old.csv"
    out.write_text("set,model,config,shape\ndev,m,c,s\n", encoding="utf-8")
    with raises(SystemExit):
        rp.load_done(out, refine=True)


def test_sample_rejects_distinct_clouds():
    model = torch.nn.Linear(2, 2)
    clouds = torch.rand(2, 8, 3)
    with raises(ValueError):
        sample(model, clouds, torch.zeros(2), n_samples=2, nfe=2)


def test_analysis_refuses_mixed_sets(tmp_path):
    out = tmp_path / "mixed.csv"
    _write(out, [{"set": "dev", "model": "m", "config": "c", "shape": "s"},
                 {"set": "confirm", "model": "m", "config": "c", "shape": "s"}])
    with raises(SystemExit):
        an.load(out, None)
    rows, *_ = an.load(out, "confirm")
    assert rows[("m", "c", "s")]["set"] == "confirm"


def _primary_rows(set_name, models, n_shapes=6, seed=0):
    """Synthetic rows with the primary metric for baseline and all primary contrasts."""
    import random
    rnd = random.Random(seed)
    rows = []
    for m in models:
        for cfg in (an.BASELINE, *an.PRIMARY_CONTRASTS.values()):
            for s in range(n_shapes):
                v = f"{0.1 * (1 + rnd.random()):.6f}"
                rows.append({"set": set_name, "model": m, "config": cfg, "shape": f"s{s}",
                             an.PRIMARY_METRIC: v, "raw_e_arc_sel": v, "p1_e_arc_it20": v,
                             "p1_e_arc_it50": v, rp.COMPLETE_MARKER: v})
    return rows


def test_holm_family_is_fixed_for_single_model(tmp_path):
    out = tmp_path / "single.csv"
    _write(out, _primary_rows("dev", ["dit630"]))
    rows, models, _c, shapes, _s = an.load(out, None)
    lines, primary = an.primary_section(rows, models, shapes)
    text = "\n".join(lines)
    assert "family of 8 tests" in text and "4 of 8 registered tests are unavailable" in text
    assert len(primary) == 4 and all(m == "dit630" for m, *_ in primary)
    # Holm over 8 (with 4 placeholders at p = 1) must be at least as strict as Holm over the 4 real tests
    real = [st["p"] for _m, _c, _cfg, st, _pa in primary]
    four = an.holm(real)
    for (_m, _c, _cfg, _st, pa), p4 in zip(primary, four):
        assert pa >= p4 - 1e-12


def test_tag_defaults_to_set_and_exploratory_model_plots(tmp_path):
    import subprocess
    import sys
    out = tmp_path / "confirm.csv"
    _write(out, _primary_rows("confirm", ["dit630", "unet630", "old500"]))
    res = subprocess.run([sys.executable, str(Path(an.__file__)), "--csv", str(out), "--out_dir", str(tmp_path)],
                         capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "stageA_confirm_summary.md").exists() and (tmp_path / "stageA_confirm_contrasts.png").exists()
    assert not (tmp_path / "stageA_dev_summary.md").exists()
    text = (tmp_path / "stageA_confirm_summary.md").read_text(encoding="utf-8")
    assert "evaluation set `confirm`" in text and "Exploratory models" in text and "family of 8 tests" in text
    # mixed CSV selected with --set confirm also writes confirm artifacts
    mixed = tmp_path / "mixed.csv"
    _write(mixed, _primary_rows("dev", ["dit630"]) + _primary_rows("confirm", ["dit630"]))
    sub = tmp_path / "mixed_out"
    res = subprocess.run([sys.executable, str(Path(an.__file__)), "--csv", str(mixed), "--set", "confirm",
                          "--out_dir", str(sub)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert res.returncode == 0, res.stderr
    assert (sub / "stageA_confirm_summary.md").exists() and not (sub / "stageA_dev_summary.md").exists()


if __name__ == "__main__":
    import inspect
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            if "tmp_path" in inspect.signature(fn).parameters:
                with tempfile.TemporaryDirectory() as d:
                    fn(Path(d))
            else:
                fn()
            print("ok  ", name)
