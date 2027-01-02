"""Audit thesis figures and verify asset links in thesis documentation.

Inspects PNG figures under a research output root for resolution, aspect ratio,
file size, and project visual style (white background per CLAUDE.md), and
optionally validates every relative Markdown link inside a thesis asset map.
CPU-only (standard library + Pillow + NumPy; no PyTorch/JAX imports).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


WHITE_BORDER_MIN_RGB = 245.0
MIN_CONTENT_STD = 1.0
MIN_WIDTH_PX = 900
MIN_HEIGHT_PX = 600
MAX_GIT_FILE_MB = 50.0

EXCLUDED_PATH_PARTS = (
    "smoke",
    "pytest",
    "tmp",
    "review",
    "check",
    "plot103_",
)

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def classify_category(rel_path: str) -> str:
    """Assign a high-level thesis category from a POSIX relative figure path."""
    p = rel_path.lower()
    if p.startswith(("conf25/", "hold60/")):
        return "datasets"
    if p.startswith(("e1_", "rq1_", "runs/e1_")):
        return "rq1"
    if p.startswith(("e2_", "runs/e2_")):
        return "rq2"
    if p.startswith(("rq3_", "teachers_c18_c30/", "plan_gaps_audit/")):
        return "rq3_audit"
    if p.startswith("w6/"):
        return "w6"
    if p.startswith(("w8/", "w8_")):
        return "w8"
    if p.startswith("prior_advantages/"):
        return "prior_advantages"
    if p.startswith("section7a_"):
        return "section7a"
    if p.startswith("bench/"):
        return "bench"
    return "other"


def inspect_png(path: Path, root: Path) -> dict[str, Any]:
    """Inspect a single PNG figure for dimensions and white-background style."""
    rel = path.relative_to(root).as_posix()
    size_bytes = path.stat().st_size
    size_kb = round(size_bytes / 1024.0, 2)
    with Image.open(path) as img:
        mode = img.mode
        rgb = img.convert("RGB")
        width, height = rgb.size
        arr = np.asarray(rgb, dtype=np.float32)

    bw = max(1, min(4, width // 50, height // 50))
    top = arr[:bw, :, :].reshape(-1, 3)
    bottom = arr[-bw:, :, :].reshape(-1, 3)
    left = arr[:, :bw, :].reshape(-1, 3)
    right = arr[:, -bw:, :].reshape(-1, 3)
    border = np.concatenate([top, bottom, left, right], axis=0)
    border_mean_rgb = float(border.mean())
    content_std = float(arr.std())

    white_bg_ok = border_mean_rgb >= WHITE_BORDER_MIN_RGB
    non_blank_ok = content_std >= MIN_CONTENT_STD
    resolution_ok = (width >= MIN_WIDTH_PX) or (height >= MIN_HEIGHT_PX)
    size_ok = (size_bytes / (1024.0 * 1024.0)) < MAX_GIT_FILE_MB

    return {
        "rel_path": rel,
        "category": classify_category(rel),
        "width_px": int(width),
        "height_px": int(height),
        "aspect_ratio": round(width / float(height), 3) if height > 0 else 0.0,
        "size_kb": size_kb,
        "mode": mode,
        "border_mean_rgb": round(border_mean_rgb, 2),
        "content_std": round(content_std, 2),
        "white_bg_ok": bool(white_bg_ok),
        "non_blank_ok": bool(non_blank_ok),
        "resolution_ok": bool(resolution_ok),
        "size_ok": bool(size_ok),
        "all_checks_ok": bool(white_bg_ok and non_blank_ok and resolution_ok and size_ok),
    }


def _list_png_files_with_mode(root: Path, tracked_only: bool = True) -> tuple[list[Path], bool]:
    """List PNG files under root and return (paths, used_git_tracked_only)."""
    if tracked_only:
        try:
            proc = subprocess.run(
                ["git", "ls-files", "--", "*.png"],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=True,
            )
            paths = []
            for line in proc.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                candidate = root / line
                if candidate.is_file():
                    paths.append(candidate)
            if paths:
                return sorted(paths, key=lambda p: p.relative_to(root).as_posix()), True
        except (subprocess.SubprocessError, FileNotFoundError) as exc:
            print(
                f"WARNING: git ls-files failed ({exc}); scanning all PNGs on disk instead.",
                file=sys.stderr,
            )

    found: list[Path] = []
    for p in root.rglob("*.png"):
        rel_low = p.relative_to(root).as_posix().lower()
        if any(tok in rel_low for tok in EXCLUDED_PATH_PARTS):
            continue
        found.append(p)
    return sorted(found, key=lambda p: p.relative_to(root).as_posix()), False


def list_png_files(root: Path, tracked_only: bool = True) -> list[Path]:
    """List PNG files under root, optionally restricted to git-tracked files."""
    paths, _ = _list_png_files_with_mode(root, tracked_only=tracked_only)
    return paths


def extract_relative_links(md_text: str) -> list[str]:
    """Extract unique relative Markdown link targets, preserving order."""
    seen: set[str] = set()
    targets: list[str] = []
    for match in MD_LINK_RE.finditer(md_text):
        raw = match.group(1).strip()
        if not raw or raw.startswith(("#", "http://", "https://", "mailto:", "file:")):
            continue
        target = raw.split("#", 1)[0].strip()
        if not target:
            continue
        if target not in seen:
            seen.add(target)
            targets.append(target)
    return targets


def audit_markdown_links(
    doc_path: Path,
    root: Path,
    inventory_by_rel: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Verify that every relative link in a Markdown document exists on disk."""
    text = doc_path.read_text(encoding="utf-8")
    targets = extract_relative_links(text)
    base_dir = doc_path.parent
    missing: list[str] = []
    existing: list[str] = []
    linked_pngs: list[str] = []
    linked_png_warnings: list[dict[str, Any]] = []
    linked_csvs: list[str] = []

    for target in targets:
        resolved = (base_dir / target).resolve()
        if not resolved.exists():
            missing.append(target)
            continue
        existing.append(target)
        suffix = resolved.suffix.lower()
        if suffix == ".png":
            linked_pngs.append(target)
            try:
                rel = resolved.relative_to(root.resolve()).as_posix()
            except ValueError:
                rel = target
            row = inventory_by_rel.get(rel)
            if row is None and resolved.is_file():
                row = inspect_png(resolved, resolved.parent)
            if row is not None and not row["all_checks_ok"]:
                linked_png_warnings.append(
                    {
                        "target": target,
                        "white_bg_ok": row["white_bg_ok"],
                        "resolution_ok": row["resolution_ok"],
                        "non_blank_ok": row["non_blank_ok"],
                        "border_mean_rgb": row["border_mean_rgb"],
                    }
                )
        elif suffix == ".csv":
            linked_csvs.append(target)

    return {
        "doc_path": str(doc_path),
        "total_relative_links": len(targets),
        "existing_links": len(existing),
        "missing_links": missing,
        "linked_png_count": len(linked_pngs),
        "linked_csv_count": len(linked_csvs),
        "linked_png_warnings": linked_png_warnings,
        "all_links_exist": len(missing) == 0,
    }


def write_inventory_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    """Write figure audit rows to CSV."""
    fieldnames = [
        "rel_path",
        "category",
        "width_px",
        "height_px",
        "aspect_ratio",
        "size_kb",
        "mode",
        "border_mean_rgb",
        "content_std",
        "white_bg_ok",
        "non_blank_ok",
        "resolution_ok",
        "size_ok",
        "all_checks_ok",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_audit(
    root: Path,
    out_dir: Path,
    tracked_only: bool = True,
    check_doc: Path | None = None,
) -> dict[str, Any]:
    """Run the full PNG inventory audit and optional Markdown link verification."""
    pngs, tracked_only_effective = _list_png_files_with_mode(root, tracked_only=tracked_only)
    rows = [inspect_png(p, root) for p in pngs]
    inv_map = {r["rel_path"]: r for r in rows}

    out_dir.mkdir(parents=True, exist_ok=True)
    write_inventory_csv(rows, out_dir / "asset_inventory.csv")

    by_category: dict[str, int] = {}
    for row in rows:
        cat = row["category"]
        by_category[cat] = by_category.get(cat, 0) + 1

    summary: dict[str, Any] = {
        "root": str(root),
        "tracked_only": bool(tracked_only_effective),
        "tracked_only_requested": bool(tracked_only),
        "total_pngs": len(rows),
        "all_checks_ok_count": sum(1 for r in rows if r["all_checks_ok"]),
        "white_bg_ok_count": sum(1 for r in rows if r["white_bg_ok"]),
        "resolution_ok_count": sum(1 for r in rows if r["resolution_ok"]),
        "non_blank_ok_count": sum(1 for r in rows if r["non_blank_ok"]),
        "failed_pngs": [r["rel_path"] for r in rows if not r["all_checks_ok"]],
        "by_category": dict(sorted(by_category.items())),
    }

    if check_doc is not None:
        doc_report = audit_markdown_links(check_doc, root, inv_map)
        summary["doc_audit"] = doc_report
        (out_dir / "doc_link_audit.json").write_text(
            json.dumps(doc_report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    (out_dir / "asset_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Audit thesis PNG figures (dimensions, white background) and verify Markdown asset links."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("Kontext/2026-12-19_autonome_forschung"),
        help="Research output directory containing figures and reports.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("Kontext/2026-12-19_autonome_forschung/thesis_assets"),
        help="Output directory for asset_inventory.csv and summary JSON.",
    )
    parser.add_argument(
        "--all_files",
        action="store_true",
        help="Scan all non-temp PNGs on disk instead of git-tracked PNGs only.",
    )
    parser.add_argument(
        "--check_doc",
        type=Path,
        default=None,
        help="Optional Markdown document whose relative links will be verified.",
    )
    parser.add_argument(
        "--strict_doc",
        action="store_true",
        help="Return exit code 2 if any relative link in --check_doc is missing.",
    )
    parser.add_argument(
        "--strict_png",
        action="store_true",
        help="Return exit code 3 if any PNG fails the style, size or content checks.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    summary = run_audit(
        root=args.root,
        out_dir=args.out_dir,
        tracked_only=not args.all_files,
        check_doc=args.check_doc,
    )
    print(
        f"Audited {summary['total_pngs']} PNGs: "
        f"{summary['all_checks_ok_count']}/{summary['total_pngs']} passed all checks "
        f"(white_bg={summary['white_bg_ok_count']}, res={summary['resolution_ok_count']})."
    )
    if summary["failed_pngs"]:
        print("Flagged PNGs:", ", ".join(summary["failed_pngs"]))
    doc_audit = summary.get("doc_audit")
    if doc_audit is not None:
        print(
            f"Doc links ({doc_audit['doc_path']}): "
            f"{doc_audit['existing_links']}/{doc_audit['total_relative_links']} exist "
            f"(PNG={doc_audit['linked_png_count']}, CSV={doc_audit['linked_csv_count']})."
        )
        if doc_audit["missing_links"]:
            print("Missing links:", ", ".join(doc_audit["missing_links"]))
            if args.strict_doc:
                return 2
    if args.strict_png and summary["failed_pngs"]:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
