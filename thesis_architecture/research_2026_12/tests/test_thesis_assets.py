"""Unit tests for thesis asset auditing and Markdown link verification."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from research_2026_12.audit_thesis_assets import (
    audit_markdown_links,
    classify_category,
    extract_relative_links,
    inspect_png,
    main,
    run_audit,
)


def _save_png(path: Path, width: int, height: int, bg: tuple[int, int, int], draw_box: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :] = bg
    if draw_box:
        arr[height // 4 : (3 * height) // 4, width // 4 : (3 * width) // 4] = (21, 101, 192)
    Image.fromarray(arr, mode="RGB").save(path)


def test_inspect_png_white_bg_and_dark_bg(tmp_path: Path) -> None:
    good = tmp_path / "e1_9_conf" / "fig_good.png"
    dark = tmp_path / "e2_main" / "fig_dark.png"
    blank = tmp_path / "w8" / "fig_blank.png"
    small = tmp_path / "w6" / "fig_small.png"

    _save_png(good, 1200, 800, (255, 255, 255), draw_box=True)
    _save_png(dark, 1200, 800, (20, 20, 20), draw_box=True)
    _save_png(blank, 1200, 800, (255, 255, 255), draw_box=False)
    _save_png(small, 400, 300, (255, 255, 255), draw_box=True)

    r_good = inspect_png(good, tmp_path)
    assert r_good["all_checks_ok"] is True
    assert r_good["category"] == "rq1"
    assert r_good["border_mean_rgb"] >= 254.9

    r_dark = inspect_png(dark, tmp_path)
    assert r_dark["white_bg_ok"] is False
    assert r_dark["all_checks_ok"] is False

    r_blank = inspect_png(blank, tmp_path)
    assert r_blank["non_blank_ok"] is False
    assert r_blank["all_checks_ok"] is False

    r_small = inspect_png(small, tmp_path)
    assert r_small["resolution_ok"] is False
    assert r_small["all_checks_ok"] is False


def test_extract_relative_links_ignores_external_and_anchors() -> None:
    md = (
        "See [local](a/b.png), [csv](data/x.csv#L1), "
        "[web](https://example.org/test), [anchor](#sec-1), "
        "![img](a/b.png), and [mail](mailto:test@example.org)."
    )
    assert extract_relative_links(md) == ["a/b.png", "data/x.csv"]


def test_run_audit_and_strict_doc_cli(tmp_path: Path) -> None:
    root = tmp_path / "study"
    fig = root / "e1_9_conf" / "fig_ok.png"
    tbl = root / "e1_9_conf" / "summary.csv"
    _save_png(fig, 1200, 700, (255, 255, 255), draw_box=True)
    tbl.write_text("col\n1\n", encoding="utf-8")

    doc_ok = root / "12_thesis_asset_map.md"
    doc_ok.write_text("Figure: [fig](e1_9_conf/fig_ok.png), Table: [tbl](e1_9_conf/summary.csv)\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    rc = main(["--root", str(root), "--out_dir", str(out_dir), "--all_files", "--check_doc", str(doc_ok), "--strict_doc"])
    assert rc == 0

    with (out_dir / "asset_inventory.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["rel_path"] == "e1_9_conf/fig_ok.png"
    assert rows[0]["all_checks_ok"] == "True"

    doc_bad = root / "broken.md"
    doc_bad.write_text("Broken: [missing](does_not_exist/plot.png)\n", encoding="utf-8")
    rc_bad = main(["--root", str(root), "--out_dir", str(out_dir), "--all_files", "--check_doc", str(doc_bad), "--strict_doc"])
    assert rc_bad == 2

    res = audit_markdown_links(doc_bad, root, {})
    assert res["all_links_exist"] is False
    assert res["missing_links"] == ["does_not_exist/plot.png"]


def test_strict_png_exit_code(tmp_path: Path) -> None:
    root = tmp_path / "study"
    _save_png(root / "w8" / "fig_dark.png", 1200, 800, (20, 20, 20))
    args = ["--root", str(root), "--out_dir", str(tmp_path / "out"), "--all_files"]
    assert main(args) == 0
    assert main([*args, "--strict_png"]) == 3


def test_git_fallback_sets_tracked_only_false(tmp_path: Path, monkeypatch) -> None:
    import subprocess
    from research_2026_12 import audit_thesis_assets as ata

    root = tmp_path / "study"
    _save_png(root / "w8" / "fig_ok.png", 1200, 800, (255, 255, 255))

    def _boom(*args, **kwargs):
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(ata.subprocess, "run", _boom)
    summary = run_audit(root=root, out_dir=tmp_path / "out", tracked_only=True)
    assert summary["tracked_only_requested"] is True
    assert summary["tracked_only"] is False
    assert summary["total_pngs"] == 1


def test_classify_category_examples() -> None:
    assert classify_category("hold60/panel.png") == "datasets"
    assert classify_category("w8/axis_report/fig_w8_axis_overview.png") == "w8"
    assert classify_category("prior_advantages/fig_prior_evidence_map.png") == "prior_advantages"
    assert classify_category("section7a_nonfourier_panels/fig_panel25_rq2_val.png") == "section7a"
