"""Unit and end-to-end COM smoke tests for build_presentation.py."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from research_2026_12.build_presentation import (
    fit_box_points,
    hex_to_ole_rgb,
    main,
    render_deck,
    validate_deck,
)


def _make_sample_png(path: Path, width: int = 1200, height: int = 800) -> None:
    arr = np.full((height, width, 3), 255, dtype=np.uint8)
    arr[120:680, 140:1060] = (21, 101, 192)
    arr[250:550, 300:900] = (0, 200, 83)
    Image.fromarray(arr, mode="RGB").save(path)


def test_hex_to_ole_rgb_bgr_ordering() -> None:
    # #1565C0 -> R=0x15 (21), G=0x65 (101), B=0xC0 (192)
    assert hex_to_ole_rgb("#1565C0") == 21 + (101 << 8) + (192 << 16)
    assert hex_to_ole_rgb("#FFFFFF") == 0xFFFFFF
    with pytest.raises(ValueError):
        hex_to_ole_rgb("#123")


def test_fit_box_points_preserves_aspect_ratio() -> None:
    # Wide image inside square box -> constrained by width, vertically centered
    box = fit_box_points(2000, 1000, 40.0, 100.0, 400.0, 400.0)
    assert box["width"] == pytest.approx(400.0)
    assert box["height"] == pytest.approx(200.0)
    assert box["left"] == pytest.approx(40.0)
    assert box["top"] == pytest.approx(200.0)

    # Tall image inside wide box -> constrained by height, horizontally centered
    box_tall = fit_box_points(1000, 2000, 40.0, 100.0, 400.0, 300.0)
    assert box_tall["height"] == pytest.approx(300.0)
    assert box_tall["width"] == pytest.approx(150.0)
    assert box_tall["left"] == pytest.approx(165.0)
    assert box_tall["top"] == pytest.approx(100.0)


def test_validate_deck_catches_errors_and_strict_placeholders(tmp_path: Path) -> None:
    img = tmp_path / "plot.png"
    _make_sample_png(img)

    bad_spec = {
        "slides": [
            {
                "layout": "figure_split",
                "title": "Demo [OFFEN bis 09.01.]",
                "figure": {"path": "missing.png"},
                "bullets": ["a", "b", "c", "d", "e", "f", "g"],
                "notes": "",
            }
        ]
    }
    errs = validate_deck(bad_spec, base_dir=tmp_path, strict_final=True)
    joined = "\n".join(errs)
    assert "12-15 slides" in joined
    assert "missing speaker 'notes'" in joined
    assert "source" in joined
    assert "at most 6" in joined
    assert "missing figure file" in joined
    assert "[OFFEN" in joined

    ok_spec = {
        "slides": [
            {
                "layout": "title",
                "title": "Test Deck",
                "subtitle": "Subtitle",
                "notes": "Welcome.",
            },
            {
                "layout": "figure_split",
                "title": "One clean message",
                "figure": {"path": "plot.png", "caption": "Sample plot"},
                "bullets": ["Point 1", "Point 2"],
                "source": "Test source",
                "notes": "Explain figure.",
            },
        ]
    }
    assert validate_deck(ok_spec, base_dir=tmp_path, strict_final=False) == []


@pytest.mark.parametrize(
    "token",
    ["[LÄUFT / OFFEN bis 09.01.]", "[Ziel: fig.png]", "[Part B T1-T3 nach 09.01.]", "[W8 CONF25 nach 09.01.]"],
)
def test_strict_final_rejects_asset_map_placeholders(tmp_path: Path, token: str) -> None:
    spec = {"slides": [{"layout": "title", "title": f"Demo {token}", "notes": "n"}]}
    loose = "\n".join(validate_deck(spec, base_dir=tmp_path, strict_final=False))
    strict = "\n".join(validate_deck(spec, base_dir=tmp_path, strict_final=True))
    assert "placeholder" not in loose
    assert "unresolved placeholder token" in strict


def test_validate_only_cli(tmp_path: Path) -> None:
    spec_file = tmp_path / "deck.json"
    spec_file.write_text(
        json.dumps(
            {
                "slides": [
                    {
                        "layout": "title",
                        "title": "CLI Validation Test",
                        "notes": "Speaker note.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert main(["--spec", str(spec_file), "--validate_only"]) == 0
    assert main(["--spec", str(spec_file), "--validate_only", "--strict_final"]) == 2


@pytest.mark.skipif(shutil.which("pdftoppm") is None, reason="pdftoppm not available")
def test_end_to_end_com_render_all_layouts(tmp_path: Path) -> None:
    fig1 = tmp_path / "fig1.png"
    fig2 = tmp_path / "fig2.png"
    _make_sample_png(fig1, 1800, 1200)
    _make_sample_png(fig2, 1600, 900)

    spec = {
        "footer_left": "Unit test presentation",
        "slides": [
            {
                "layout": "title",
                "kicker": "SMOKE TEST",
                "title": "Ergodic Flow-Matching Smoke Deck",
                "subtitle": "Automated PowerPoint COM + PDF + PNG verification",
                "meta": "2027-01-02",
                "notes": "Title slide speaker notes.",
            },
            {
                "layout": "figure_split",
                "kicker": "RQ1 · ACTIVE SENSING",
                "title": "Figure split preserves exact aspect ratio",
                "figure": {"path": "fig1.png", "caption": "Synthetic 3:2 plot"},
                "bullets": [
                    "Clean white background",
                    "Consistent project palette",
                    "Zero image distortion",
                ],
                "callout": {
                    "title": "Takeaway",
                    "text": "Verified layout fits within 16:9 margins.",
                    "accent": "green",
                },
                "source": "Source: unit test",
                "notes": "Figure split notes.",
            },
            {
                "layout": "kpi_grid",
                "kicker": "SUMMARY",
                "title": "KPI grid and bullet block render cleanly",
                "cards": [
                    {"label": "Metric A", "value": "0.804x", "detail": "Stress-126 vs tours16", "accent": "green"},
                    {"label": "Metric B", "value": "96 %", "detail": "tours16 obstacle feasibility", "accent": "red"},
                    {"label": "Sources", "value": "138", "detail": "0 BibTeX warnings", "accent": "blue"},
                ],
                "bullets": ["Every slide has source attribution and speaker notes."],
                "source": "Source: unit test",
                "notes": "KPI notes.",
            },
            {
                "layout": "table",
                "kicker": "TABLE",
                "title": "Native PowerPoint table renders cleanly",
                "columns": ["Regime", "Factor", "Verdict"],
                "rows": [
                    ["Stress-126 @100", "0.827", "Passed"],
                    ["Obstacles @100", "Win 0.000", "Failed"],
                ],
                "callout": {"title": "Note", "text": "Honest reporting of both outcomes.", "accent": "blue"},
                "source": "Source: unit test",
                "notes": "Table notes.",
            },
            {
                "layout": "two_figures",
                "kicker": "SIDE BY SIDE",
                "title": "Two figures align symmetrically",
                "figures": [
                    {"path": "fig1.png", "caption": "Left plot (3:2)"},
                    {"path": "fig2.png", "caption": "Right plot (16:9)"},
                ],
                "takeaway": "Both figures keep their native aspect ratios without clipping.",
                "source": "Source: unit test",
                "notes": "Two-figure notes.",
            },
        ],
    }
    spec_path = tmp_path / "smoke_deck.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    out_pptx = tmp_path / "out" / "smoke.pptx"
    out_pdf = tmp_path / "out" / "smoke.pdf"
    render_dir = tmp_path / "out" / "pngs"

    res = render_deck(
        spec_path=spec_path,
        out_pptx=out_pptx,
        out_pdf=out_pdf,
        render_dir=render_dir,
        dpi=120,
    )
    assert out_pptx.is_file() and out_pptx.stat().st_size > 10_000
    assert out_pdf.is_file() and out_pdf.stat().st_size > 10_000
    assert res["visual_check"]["rendered_count"] == 5
    assert res["visual_check"]["all_ok"] is True
