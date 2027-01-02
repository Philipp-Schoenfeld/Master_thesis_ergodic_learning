"""Build and visually verify 16:9 thesis presentations via PowerPoint COM.

Validates a JSON slide-deck specification, computes distortion-free image
bounding boxes in PowerPoint points, renders .pptx and .pdf headlessly via
Windows PowerPoint COM, converts PDF pages to PNG via pdftoppm, and checks the
rendered slide PNGs for count, 16:9 aspect ratio, white background, and
non-empty content.

CPU-only (standard library + Pillow + NumPy; no PyTorch/JAX imports).
Visual palette follows CLAUDE.md (white background, #1A1A2E dark text,
#1565C0 deep blue accent, #00C853 green highlight, #C62828 warning/limit).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


SLIDE_W_PT = 960.0  # 13.333 in (standard 16:9 widescreen)
SLIDE_H_PT = 540.0  # 7.5 in

PALETTE_HEX = {
    "white": "#FFFFFF",
    "bg_card": "#F5F7FA",
    "bg_callout_blue": "#EEF4FC",
    "bg_callout_green": "#EAF8EF",
    "bg_callout_red": "#FDEDED",
    "text_dark": "#1A1A2E",
    "text_muted": "#555555",
    "border": "#CCCCCC",
    "blue": "#1565C0",
    "green": "#00C853",
    "green_dark": "#008B3A",
    "red": "#C62828",
}

VALID_LAYOUTS = {
    "title",
    "bullets",
    "figure_split",
    "two_figures",
    "table",
    "kpi_grid",
}

VALID_ACCENTS = {"blue", "green", "red"}


def hex_to_ole_rgb(hex_color: str) -> int:
    """Convert '#RRGGBB' to PowerPoint OLE/BGR color integer (R + 256*G + 65536*B)."""
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Expected 6-digit hex color, got: {hex_color!r}")
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    return r + (g << 8) + (b << 16)


def fit_box_points(
    img_w: int,
    img_h: int,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
) -> dict[str, float]:
    """Fit an image inside a target box while strictly preserving aspect ratio."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Invalid image size: {img_w}x{img_h}")
    if box_w <= 0 or box_h <= 0:
        raise ValueError(f"Invalid box size: {box_w}x{box_h}")
    scale = min(box_w / float(img_w), box_h / float(img_h))
    w = img_w * scale
    h = img_h * scale
    left = box_x + (box_w - w) * 0.5
    top = box_y + (box_h - h) * 0.5
    return {
        "left": round(left, 2),
        "top": round(top, 2),
        "width": round(w, 2),
        "height": round(h, 2),
    }


def resolve_image_path(raw_path: str, base_dir: Path) -> Path:
    """Resolve a slide image path relative to base_dir unless already absolute."""
    p = Path(raw_path)
    if p.is_absolute():
        return p.resolve()
    return (base_dir / p).resolve()


def validate_deck(
    spec: dict[str, Any],
    base_dir: Path,
    strict_final: bool = False,
) -> list[str]:
    """Validate a deck specification and return a list of human-readable errors."""
    errors: list[str] = []
    slides = spec.get("slides")
    if not isinstance(slides, list) or not slides:
        return ["Deck must contain a non-empty 'slides' list."]

    if strict_final and not (12 <= len(slides) <= 15):
        errors.append(f"Final deck must have 12-15 slides, got {len(slides)}.")

    # Upper case, because the slide text is upper-cased before matching.
    placeholder_tokens = (
        "[OFFEN",
        "OFFEN BIS",
        "[LÄUFT",
        "[ZIEL:",
        "[PART B",
        "[W8 CONF25",
        "TODO",
        "TBD",
        "PLACEHOLDER",
    )

    for idx, slide in enumerate(slides, start=1):
        prefix = f"Slide {idx}"
        if not isinstance(slide, dict):
            errors.append(f"{prefix}: slide entry must be an object.")
            continue
        layout = slide.get("layout", "")
        if layout not in VALID_LAYOUTS:
            errors.append(f"{prefix}: invalid layout {layout!r}; expected one of {sorted(VALID_LAYOUTS)}.")

        title = str(slide.get("title", "")).strip()
        if not title:
            errors.append(f"{prefix}: missing non-empty 'title'.")
        elif len(title) > 110:
            errors.append(f"{prefix}: title exceeds 110 characters ({len(title)}).")

        notes = str(slide.get("notes", "")).strip()
        if not notes:
            errors.append(f"{prefix}: missing speaker 'notes'.")

        if layout != "title":
            source = str(slide.get("source", "")).strip()
            if not source:
                errors.append(f"{prefix}: non-title slide must declare a 'source' attribution.")

        bullets = slide.get("bullets", [])
        if bullets:
            if not isinstance(bullets, list) or len(bullets) > 6:
                errors.append(f"{prefix}: 'bullets' must be a list of at most 6 items.")

        if layout == "figure_split":
            fig = slide.get("figure")
            if not isinstance(fig, dict) or not fig.get("path"):
                errors.append(f"{prefix}: 'figure_split' requires 'figure.path'.")
            else:
                img_path = resolve_image_path(str(fig["path"]), base_dir)
                if not img_path.is_file():
                    errors.append(f"{prefix}: missing figure file {img_path}.")

        elif layout == "two_figures":
            figs = slide.get("figures")
            if not isinstance(figs, list) or len(figs) != 2:
                errors.append(f"{prefix}: 'two_figures' requires exactly 2 items in 'figures'.")
            else:
                for f_i, fig in enumerate(figs, start=1):
                    if not isinstance(fig, dict) or not fig.get("path"):
                        errors.append(f"{prefix}: figures[{f_i}] missing 'path'.")
                        continue
                    img_path = resolve_image_path(str(fig["path"]), base_dir)
                    if not img_path.is_file():
                        errors.append(f"{prefix}: missing figure file {img_path}.")

        elif layout == "table":
            cols = slide.get("columns")
            rows = slide.get("rows")
            if not isinstance(cols, list) or not cols or len(cols) > 7:
                errors.append(f"{prefix}: 'table' requires 1-7 column headers.")
            if not isinstance(rows, list) or not rows or len(rows) > 9:
                errors.append(f"{prefix}: 'table' requires 1-9 data rows.")
            elif isinstance(cols, list):
                for r_i, row in enumerate(rows, start=1):
                    if not isinstance(row, list) or len(row) != len(cols):
                        errors.append(f"{prefix}: table row {r_i} length does not match columns.")

        elif layout == "kpi_grid":
            cards = slide.get("cards")
            if not isinstance(cards, list) or not (2 <= len(cards) <= 4):
                errors.append(f"{prefix}: 'kpi_grid' requires 2-4 items in 'cards'.")
            else:
                for c_i, card in enumerate(cards, start=1):
                    accent = str(card.get("accent", "blue"))
                    if accent not in VALID_ACCENTS:
                        errors.append(f"{prefix}: card {c_i} has invalid accent {accent!r}.")

        if strict_final:
            blob = json.dumps(slide, ensure_ascii=False).upper()
            for tok in placeholder_tokens:
                if tok in blob:
                    errors.append(f"{prefix}: contains unresolved placeholder token {tok!r}.")

    return errors


def _image_box_payload(raw_path: str, base_dir: Path, box: tuple[float, float, float, float]) -> dict[str, Any]:
    img_path = resolve_image_path(raw_path, base_dir)
    with Image.open(img_path) as im:
        w, h = im.size
    fitted = fit_box_points(w, h, *box)
    fitted["abs_path"] = str(img_path)
    return fitted


def prepare_render_payload(spec: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    """Resolve paths, compute exact image boxes, and encode OLE colors for COM."""
    palette_ole = {k: hex_to_ole_rgb(v) for k, v in PALETTE_HEX.items()}
    resolved_slides: list[dict[str, Any]] = []

    for idx, slide in enumerate(spec["slides"], start=1):
        out = dict(slide)
        out["slide_number"] = idx
        out["total_slides"] = len(spec["slides"])
        layout = slide["layout"]

        if layout == "figure_split":
            fig = dict(slide["figure"])
            # Left content zone: x=42, y=108, w=535, h=360 (caption below at y=472)
            fig["box"] = _image_box_payload(fig["path"], base_dir, (42.0, 108.0, 535.0, 355.0))
            out["figure"] = fig

        elif layout == "two_figures":
            figs_out = []
            boxes = [
                (42.0, 112.0, 428.0, 320.0),
                (490.0, 112.0, 428.0, 320.0),
            ]
            for fig, box in zip(slide["figures"], boxes):
                f_copy = dict(fig)
                f_copy["box"] = _image_box_payload(fig["path"], base_dir, box)
                figs_out.append(f_copy)
            out["figures"] = figs_out

        resolved_slides.append(out)

    return {
        "slide_width": SLIDE_W_PT,
        "slide_height": SLIDE_H_PT,
        "font_name": spec.get("font_name", "Segoe UI"),
        "footer_left": spec.get("footer_left", "Masterarbeit · Ergodic Flow-Matching Trajectory Generation"),
        "palette": palette_ole,
        "slides": resolved_slides,
    }


def _ps_render_script() -> str:
    """Return the Windows PowerShell PowerPoint COM renderer script."""
    return r"""
param(
    [Parameter(Mandatory=$true)][string]$PayloadJson,
    [Parameter(Mandatory=$true)][string]$OutPptx,
    [Parameter(Mandatory=$false)][string]$OutPdf = ""
)

$ErrorActionPreference = "Stop"
$data = Get-Content -LiteralPath $PayloadJson -Raw -Encoding UTF8 | ConvertFrom-Json
$pal = $data.palette
$font = [string]$data.font_name

function Set-TextStyle {
    param($Shape, [string]$Text, [double]$Size, [int]$Color, [bool]$Bold = $false, [int]$Align = 1)
    $tf = $Shape.TextFrame
    $tf.WordWrap = -1
    $tf.MarginLeft = 4
    $tf.MarginRight = 4
    $tf.MarginTop = 2
    $tf.MarginBottom = 2
    $tr = $tf.TextRange
    $tr.Text = $Text
    $tr.Font.Name = $font
    $tr.Font.Size = $Size
    $tr.Font.Color.RGB = $Color
    $tr.Font.Bold = $(if ($Bold) { -1 } else { 0 })
    $tr.ParagraphFormat.Alignment = $Align
}

function Add-Rect {
    param($Slide, [double]$L, [double]$T, [double]$W, [double]$H, [int]$FillColor, [int]$LineColor = -1, [double]$LineWeight = 0.75)
    $sh = $Slide.Shapes.AddShape(1, $L, $T, $W, $H)
    $sh.Fill.Visible = -1
    $sh.Fill.Solid()
    $sh.Fill.ForeColor.RGB = $FillColor
    if ($LineColor -ge 0) {
        $sh.Line.Visible = -1
        $sh.Line.ForeColor.RGB = $LineColor
        $sh.Line.Weight = $LineWeight
    } else {
        $sh.Line.Visible = 0
    }
    return $sh
}

function Add-HeaderAndFooter {
    param($Slide, $S)
    # Top accent bar
    [void](Add-Rect -Slide $Slide -L 0 -T 0 -W 960 -H 6 -FillColor $pal.blue)
    if ($S.kicker) {
        $k = $Slide.Shapes.AddTextbox(1, 42, 14, 700, 18)
        Set-TextStyle -Shape $k -Text ([string]$S.kicker).ToUpper() -Size 10 -Color $pal.blue -Bold $true
    }
    $t = $Slide.Shapes.AddTextbox(1, 42, 32, 876, 48)
    Set-TextStyle -Shape $t -Text ([string]$S.title) -Size 22 -Color $pal.text_dark -Bold $true
    [void](Add-Rect -Slide $Slide -L 42 -T 86 -W 876 -H 1.2 -FillColor $pal.border)

    # Bottom divider and traceability footer
    [void](Add-Rect -Slide $Slide -L 42 -T 502 -W 876 -H 0.8 -FillColor $pal.border)
    $src = if ($S.source) { [string]$S.source } else { [string]$data.footer_left }
    $fl = $Slide.Shapes.AddTextbox(1, 42, 506, 780, 24)
    Set-TextStyle -Shape $fl -Text $src -Size 9 -Color $pal.text_muted -Bold $false
    $fr = $Slide.Shapes.AddTextbox(1, 830, 506, 88, 24)
    Set-TextStyle -Shape $fr -Text ("$($S.slide_number) / $($S.total_slides)") -Size 9 -Color $pal.text_muted -Bold $true -Align 3
}

function Add-BulletBox {
    param($Slide, $Bullets, [double]$L, [double]$T, [double]$W, [double]$H, [double]$Size = 14)
    if (-not $Bullets -or $Bullets.Count -eq 0) { return }
    $tb = $Slide.Shapes.AddTextbox(1, $L, $T, $W, $H)
    $tf = $tb.TextFrame
    $tf.WordWrap = -1
    $tf.MarginLeft = 6
    $tf.MarginRight = 6
    $tf.MarginTop = 4
    $tf.MarginBottom = 4
    $lines = @()
    foreach ($b in $Bullets) {
        $lines += ([char]0x2022 + "  " + [string]$b)
    }
    $tr = $tf.TextRange
    $tr.Text = ($lines -join "`r`n")
    $tr.Font.Name = $font
    $tr.Font.Size = $Size
    $tr.Font.Color.RGB = $pal.text_dark
    for ($i = 1; $i -le $tr.Paragraphs().Count; $i++) {
        $p = $tr.Paragraphs($i)
        $p.ParagraphFormat.SpaceAfter = 8
        $p.ParagraphFormat.LineRuleWithin = -1
        $p.ParagraphFormat.SpaceWithin = 1.15
    }
}

function Add-Callout {
    param($Slide, $Callout, [double]$L, [double]$T, [double]$W, [double]$H)
    if (-not $Callout) { return }
    $accent = if ($Callout.accent) { [string]$Callout.accent } else { "blue" }
    $fill = $pal.bg_callout_blue
    $bar = $pal.blue
    if ($accent -eq "green") { $fill = $pal.bg_callout_green; $bar = $pal.green_dark }
    elseif ($accent -eq "red") { $fill = $pal.bg_callout_red; $bar = $pal.red }
    [void](Add-Rect -Slide $Slide -L $L -T $T -W $W -H $H -FillColor $fill -LineColor $pal.border -LineWeight 0.5)
    [void](Add-Rect -Slide $Slide -L $L -T $T -W 5 -H $H -FillColor $bar)
    $txt = $Slide.Shapes.AddTextbox(1, ($L + 12), ($T + 6), ($W - 18), ($H - 12))
    $head = if ($Callout.title) { [string]$Callout.title + "`r`n" } else { "" }
    Set-TextStyle -Shape $txt -Text ($head + [string]$Callout.text) -Size 12 -Color $pal.text_dark -Bold $false
    if ($Callout.title) {
        $txt.TextFrame.TextRange.Paragraphs(1).Font.Bold = -1
        $txt.TextFrame.TextRange.Paragraphs(1).Font.Color.RGB = $bar
    }
}

$ppt = $null
$pres = $null
$startedEmpty = $false
try {
    $ppt = New-Object -ComObject PowerPoint.Application
    $startedEmpty = ($ppt.Presentations.Count -eq 0)
    $pres = $ppt.Presentations.Add(0) # msoFalse = headless window
    $pres.PageSetup.SlideWidth = [double]$data.slide_width
    $pres.PageSetup.SlideHeight = [double]$data.slide_height

    foreach ($S in $data.slides) {
        $slide = $pres.Slides.Add($pres.Slides.Count + 1, 12) # ppLayoutBlank
        $slide.FollowMasterBackground = 0
        $slide.Background.Fill.Solid()
        $slide.Background.Fill.ForeColor.RGB = $pal.white

        $layout = [string]$S.layout

        if ($layout -eq "title") {
            [void](Add-Rect -Slide $slide -L 0 -T 0 -W 22 -H 540 -FillColor $pal.blue)
            [void](Add-Rect -Slide $slide -L 22 -T 0 -W 5 -H 540 -FillColor $pal.green)
            if ($S.kicker) {
                $k = $slide.Shapes.AddTextbox(1, 68, 92, 820, 24)
                Set-TextStyle -Shape $k -Text ([string]$S.kicker).ToUpper() -Size 12 -Color $pal.blue -Bold $true
            }
            $tb = $slide.Shapes.AddTextbox(1, 68, 124, 830, 120)
            Set-TextStyle -Shape $tb -Text ([string]$S.title) -Size 34 -Color $pal.text_dark -Bold $true
            if ($S.subtitle) {
                $sub = $slide.Shapes.AddTextbox(1, 68, 250, 810, 84)
                Set-TextStyle -Shape $sub -Text ([string]$S.subtitle) -Size 17 -Color $pal.text_muted -Bold $false
            }
            [void](Add-Rect -Slide $slide -L 68 -T 360 -W 220 -H 2.5 -FillColor $pal.blue)
            $metaLines = @()
            if ($S.meta) { $metaLines += [string]$S.meta }
            if ($S.source) { $metaLines += [string]$S.source }
            if ($metaLines.Count -gt 0) {
                $mb = $slide.Shapes.AddTextbox(1, 68, 380, 810, 70)
                Set-TextStyle -Shape $mb -Text ($metaLines -join "`r`n") -Size 12 -Color $pal.text_muted -Bold $false
            }
        }
        elseif ($layout -eq "bullets") {
            Add-HeaderAndFooter -Slide $slide -S $S
            $topY = 104
            if ($S.subtitle) {
                $st = $slide.Shapes.AddTextbox(1, 42, 98, 876, 30)
                Set-TextStyle -Shape $st -Text ([string]$S.subtitle) -Size 14 -Color $pal.blue -Bold $true
                $topY = 136
            }
            $bodyH = if ($S.callout) { 260 } else { 360 }
            Add-BulletBox -Slide $slide -Bullets $S.bullets -L 42 -T $topY -W 876 -H $bodyH -Size 15
            if ($S.callout) {
                Add-Callout -Slide $slide -Callout $S.callout -L 42 -T 406 -W 876 -H 82
            }
        }
        elseif ($layout -eq "figure_split") {
            Add-HeaderAndFooter -Slide $slide -S $S
            $box = $S.figure.box
            [void](Add-Rect -Slide $slide -L 40 -T 104 -W 540 -H 364 -FillColor $pal.white -LineColor $pal.border -LineWeight 0.6)
            [void]$slide.Shapes.AddPicture([string]$box.abs_path, 0, -1, [double]$box.left, [double]$box.top, [double]$box.width, [double]$box.height)
            if ($S.figure.caption) {
                $cap = $slide.Shapes.AddTextbox(1, 40, 470, 540, 26)
                Set-TextStyle -Shape $cap -Text ([string]$S.figure.caption) -Size 9.5 -Color $pal.text_muted -Bold $false
            }
            $bH = if ($S.callout) { 262 } else { 370 }
            Add-BulletBox -Slide $slide -Bullets $S.bullets -L 598 -T 106 -W 320 -H $bH -Size 13
            if ($S.callout) {
                Add-Callout -Slide $slide -Callout $S.callout -L 598 -T 380 -W 320 -H 106
            }
        }
        elseif ($layout -eq "two_figures") {
            Add-HeaderAndFooter -Slide $slide -S $S
            $frameXs = @(40, 488)
            for ($i = 0; $i -lt 2; $i++) {
                $f = $S.figures[$i]
                $b = $f.box
                [void](Add-Rect -Slide $slide -L $frameXs[$i] -T 108 -W 432 -H 328 -FillColor $pal.white -LineColor $pal.border -LineWeight 0.6)
                [void]$slide.Shapes.AddPicture([string]$b.abs_path, 0, -1, [double]$b.left, [double]$b.top, [double]$b.width, [double]$b.height)
                if ($f.caption) {
                    $c = $slide.Shapes.AddTextbox(1, $frameXs[$i], 438, 432, 22)
                    Set-TextStyle -Shape $c -Text ([string]$f.caption) -Size 9.5 -Color $pal.text_muted -Bold $false -Align 2
                }
            }
            if ($S.callout) {
                Add-Callout -Slide $slide -Callout $S.callout -L 40 -T 462 -W 880 -H 34
            } elseif ($S.takeaway) {
                $tk = $slide.Shapes.AddTextbox(1, 40, 464, 880, 32)
                Set-TextStyle -Shape $tk -Text ([string]$S.takeaway) -Size 12 -Color $pal.blue -Bold $true -Align 2
            }
        }
        elseif ($layout -eq "table") {
            Add-HeaderAndFooter -Slide $slide -S $S
            $nCols = $S.columns.Count
            $nRows = $S.rows.Count + 1
            $tblH = [math]::Min(315, [math]::Max(150, 34 * $nRows))
            $tblShape = $slide.Shapes.AddTable($nRows, $nCols, 42, 108, 876, $tblH)
            $tbl = $tblShape.Table
            for ($c = 1; $c -le $nCols; $c++) {
                $cell = $tbl.Cell(1, $c)
                $cell.Shape.Fill.Solid()
                $cell.Shape.Fill.ForeColor.RGB = $pal.blue
                $tr = $cell.Shape.TextFrame.TextRange
                $tr.Text = [string]$S.columns[$c - 1]
                $tr.Font.Name = $font
                $tr.Font.Size = 11.5
                $tr.Font.Bold = -1
                $tr.Font.Color.RGB = $pal.white
            }
            for ($r = 0; $r -lt $S.rows.Count; $r++) {
                $bg = if (($r % 2) -eq 1) { $pal.bg_card } else { $pal.white }
                for ($c = 1; $c -le $nCols; $c++) {
                    $cell = $tbl.Cell($r + 2, $c)
                    $cell.Shape.Fill.Solid()
                    $cell.Shape.Fill.ForeColor.RGB = $bg
                    $tr = $cell.Shape.TextFrame.TextRange
                    $tr.Text = [string]$S.rows[$r][$c - 1]
                    $tr.Font.Name = $font
                    $tr.Font.Size = 10.5
                    $tr.Font.Bold = 0
                    $tr.Font.Color.RGB = $pal.text_dark
                }
            }
            if ($S.callout) {
                Add-Callout -Slide $slide -Callout $S.callout -L 42 -T 434 -W 876 -H 60
            }
        }
        elseif ($layout -eq "kpi_grid") {
            Add-HeaderAndFooter -Slide $slide -S $S
            $cards = $S.cards
            $n = $cards.Count
            $gap = 16
            $cardW = (876 - $gap * ($n - 1)) / $n
            for ($i = 0; $i -lt $n; $i++) {
                $card = $cards[$i]
                $x = 42 + $i * ($cardW + $gap)
                $acc = if ($card.accent) { [string]$card.accent } else { "blue" }
                $bar = $pal.blue
                if ($acc -eq "green") { $bar = $pal.green_dark }
                elseif ($acc -eq "red") { $bar = $pal.red }
                [void](Add-Rect -Slide $slide -L $x -T 110 -W $cardW -H 168 -FillColor $pal.bg_card -LineColor $pal.border -LineWeight 0.6)
                [void](Add-Rect -Slide $slide -L $x -T 110 -W $cardW -H 6 -FillColor $bar)
                $lbl = $slide.Shapes.AddTextbox(1, ($x + 12), 124, ($cardW - 24), 28)
                Set-TextStyle -Shape $lbl -Text ([string]$card.label).ToUpper() -Size 10 -Color $pal.text_muted -Bold $true
                $val = $slide.Shapes.AddTextbox(1, ($x + 12), 152, ($cardW - 24), 48)
                Set-TextStyle -Shape $val -Text ([string]$card.value) -Size 26 -Color $bar -Bold $true
                if ($card.detail) {
                    $det = $slide.Shapes.AddTextbox(1, ($x + 12), 204, ($cardW - 24), 66)
                    Set-TextStyle -Shape $det -Text ([string]$card.detail) -Size 11 -Color $pal.text_dark -Bold $false
                }
            }
            if ($S.bullets) {
                Add-BulletBox -Slide $slide -Bullets $S.bullets -L 42 -T 296 -W 876 -H 194 -Size 14
            }
        }

        if ($S.notes) {
            $slide.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text = [string]$S.notes
        }
    }

    $outDir = Split-Path -Parent $OutPptx
    if ($outDir -and -not (Test-Path $outDir)) {
        New-Item -ItemType Directory -Path $outDir -Force | Out-Null
    }
    $pres.SaveAs($OutPptx, 24) # ppSaveAsOpenXMLPresentation
    if ($OutPdf) {
        $pdfDir = Split-Path -Parent $OutPdf
        if ($pdfDir -and -not (Test-Path $pdfDir)) {
            New-Item -ItemType Directory -Path $pdfDir -Force | Out-Null
        }
        $pres.SaveAs($OutPdf, 32) # ppSaveAsPDF
    }
}
finally {
    if ($pres -ne $null) {
        try { $pres.Close() } catch {}
    }
    if ($ppt -ne $null -and $startedEmpty) {
        try { $ppt.Quit() } catch {}
    }
    if ($pres -ne $null) { [void][System.Runtime.Interopservices.Marshal]::ReleaseComObject($pres) }
    if ($ppt -ne $null) { [void][System.Runtime.Interopservices.Marshal]::ReleaseComObject($ppt) }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
"""


def verify_rendered_slides(render_dir: Path, expected_count: int) -> dict[str, Any]:
    """Verify rendered slide PNGs for count, 16:9 ratio, white background, and non-blank content."""
    pngs = sorted(render_dir.glob("slide-*.png"))
    if not pngs:
        pngs = sorted(render_dir.glob("*.png"))
    slides_info: list[dict[str, Any]] = []
    all_ok = len(pngs) == expected_count

    for p in pngs:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            arr = np.asarray(rgb, dtype=np.float32)
        aspect = round(w / float(h), 3) if h > 0 else 0.0
        aspect_ok = abs(aspect - (16.0 / 9.0)) <= 0.05
        # Sample lower-right white margin (outside top/left accent bars)
        margin = arr[int(h * 0.85) : int(h * 0.92), int(w * 0.88) : int(w * 0.96), :]
        margin_mean = float(margin.mean()) if margin.size > 0 else 0.0
        white_bg_ok = margin_mean >= 240.0
        content_std = float(arr.std())
        non_blank_ok = content_std >= 3.0
        ok = aspect_ok and white_bg_ok and non_blank_ok
        if not ok:
            all_ok = False
        slides_info.append(
            {
                "file": p.name,
                "width_px": int(w),
                "height_px": int(h),
                "aspect_ratio": aspect,
                "aspect_ok": aspect_ok,
                "margin_mean_rgb": round(margin_mean, 2),
                "white_bg_ok": white_bg_ok,
                "content_std": round(content_std, 2),
                "non_blank_ok": non_blank_ok,
                "ok": ok,
            }
        )

    return {
        "expected_count": expected_count,
        "rendered_count": len(pngs),
        "all_ok": all_ok,
        "slides": slides_info,
    }


def render_deck(
    spec_path: Path,
    out_pptx: Path,
    out_pdf: Path | None = None,
    render_dir: Path | None = None,
    dpi: int = 150,
    strict_final: bool = False,
) -> dict[str, Any]:
    """Validate, build .pptx/.pdf via PowerPoint COM, and optionally render & check PNGs."""
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    base_dir = spec_path.parent
    errors = validate_deck(spec, base_dir=base_dir, strict_final=strict_final)
    if errors:
        raise ValueError("Deck validation failed:\n- " + "\n- ".join(errors))

    payload = prepare_render_payload(spec, base_dir=base_dir)
    out_pptx = out_pptx.resolve()
    pdf_resolved = out_pdf.resolve() if out_pdf is not None else None
    if render_dir is not None and pdf_resolved is None:
        pdf_resolved = out_pptx.with_suffix(".pdf")

    with tempfile.TemporaryDirectory(prefix="ppt_build_") as tmp:
        tmp_path = Path(tmp)
        payload_path = tmp_path / "payload.json"
        ps_path = tmp_path / "render.ps1"
        payload_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        ps_path.write_text(_ps_render_script(), encoding="utf-8")

        cmd = [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ps_path),
            "-PayloadJson",
            str(payload_path),
            "-OutPptx",
            str(out_pptx),
        ]
        if pdf_resolved is not None:
            cmd.extend(["-OutPdf", str(pdf_resolved)])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"PowerPoint COM rendering failed (exit {proc.returncode}):\n"
                f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
            )

    result: dict[str, Any] = {
        "spec_path": str(spec_path.resolve()),
        "pptx_path": str(out_pptx),
        "pdf_path": str(pdf_resolved) if pdf_resolved is not None else None,
        "slide_count": len(spec["slides"]),
    }

    if render_dir is not None:
        pdftoppm = shutil.which("pdftoppm")
        if not pdftoppm:
            raise RuntimeError("pdftoppm executable not found in PATH.")
        render_dir = render_dir.resolve()
        render_dir.mkdir(parents=True, exist_ok=True)
        for old in render_dir.glob("slide-*.png"):
            old.unlink()
        proc_pdf = subprocess.run(
            [pdftoppm, "-png", "-r", str(dpi), str(pdf_resolved), str(render_dir / "slide")],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc_pdf.returncode != 0:
            raise RuntimeError(f"pdftoppm failed (exit {proc_pdf.returncode}): {proc_pdf.stderr}")
        verification = verify_rendered_slides(render_dir, expected_count=len(spec["slides"]))
        result["render_dir"] = str(render_dir)
        result["visual_check"] = verification
        if not verification["all_ok"]:
            raise RuntimeError(f"Visual verification failed: {json.dumps(verification, indent=2)}")

    return result


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Validate and render a 16:9 thesis presentation (.pptx, .pdf, slide PNGs) via PowerPoint COM."
    )
    parser.add_argument("--spec", type=Path, required=True, help="Path to JSON slide-deck specification.")
    parser.add_argument("--out_pptx", type=Path, default=None, help="Output .pptx path (omit for --validate_only).")
    parser.add_argument("--out_pdf", type=Path, default=None, help="Optional output .pdf path.")
    parser.add_argument("--render_dir", type=Path, default=None, help="Optional directory for rendered slide PNGs.")
    parser.add_argument("--dpi", type=int, default=150, help="DPI for pdftoppm PNG rendering (default: 150).")
    parser.add_argument(
        "--strict_final",
        action="store_true",
        help="Enforce final-deck rules (12-15 slides, zero placeholder tokens).",
    )
    parser.add_argument(
        "--validate_only",
        action="store_true",
        help="Validate the JSON spec without invoking PowerPoint COM.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    if args.validate_only:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        errors = validate_deck(spec, base_dir=args.spec.parent, strict_final=args.strict_final)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 2
        print(f"Deck spec valid ({len(spec['slides'])} slides).")
        return 0

    if args.out_pptx is None:
        print("ERROR: --out_pptx is required unless --validate_only is set.", file=sys.stderr)
        return 2

    res = render_deck(
        spec_path=args.spec,
        out_pptx=args.out_pptx,
        out_pdf=args.out_pdf,
        render_dir=args.render_dir,
        dpi=args.dpi,
        strict_final=args.strict_final,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
