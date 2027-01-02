"""Build and audit a unified, deduplicated, BibTeX-verified master thesis bibliography.

Merges (in strict priority order, read-only on all input files):
  1. Kontext/2026-12-19_autonome_forschung/13_literature.bib
  2. related_work/related_work.bib
  3. Kontext/2026-12-19_autonome_forschung/03_related_work_supplement.bib

Deduplicates cross-source duplicates by DOI, arXiv ID, or normalized title,
enriches kept entries with missing verified identifiers (DOI/arXiv/URL),
audits 100% DOI/arXiv coverage of 03_related_work.md and 13_literature_deep_dive.md,
and verifies zero errors/warnings via the local `bibtex` executable.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_DIR = REPO_ROOT / "Kontext" / "2026-12-19_autonome_forschung"

DEFAULT_SOURCES: Tuple[Tuple[str, Path], ...] = (
    ("lit13", RESEARCH_DIR / "13_literature.bib"),
    ("related_work", REPO_ROOT / "related_work" / "related_work.bib"),
    ("rw03_supp", RESEARCH_DIR / "03_related_work_supplement.bib"),
)
DEFAULT_DOCS: Tuple[Path, ...] = (
    RESEARCH_DIR / "03_related_work.md",
    RESEARCH_DIR / "13_literature_deep_dive.md",
)
DEFAULT_OUT_BIB = RESEARCH_DIR / "13_thesis_master.bib"
DEFAULT_OUT_DEDUP = RESEARCH_DIR / "thesis_assets" / "master_bib_dedup.csv"
DEFAULT_OUT_AUDIT = RESEARCH_DIR / "thesis_assets" / "master_bib_audit.json"

ARXIV_RE = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")
DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+")
TRUNC_AUTHOR_RE = re.compile(r"\bet\s+al\.|\band\s+others\b", re.IGNORECASE)


@dataclass
class BibEntry:
    entry_type: str
    key: str
    fields: Dict[str, str]
    source: str
    enriched_from: List[str] = field(default_factory=list)


def strip_outer_braces(val: str) -> str:
    s = val.strip()
    while len(s) >= 2 and ((s[0] == "{" and s[-1] == "}") or (s[0] == '"' and s[-1] == '"')):
        if s[0] == "{":
            depth = 0
            balanced = True
            for i, ch in enumerate(s):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0 and i < len(s) - 1:
                        balanced = False
                        break
            if not balanced or depth != 0:
                break
        s = s[1:-1].strip()
    return s


def norm_title(val: str) -> str:
    s = strip_outer_braces(val)
    # Remove LaTeX command accents/braces for matching
    s = re.sub(r"\\[a-zA-Z]+\s*", "", s)
    s = re.sub(r"[{}]", "", s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return s


def norm_doi(val: str) -> str:
    s = strip_outer_braces(val).strip()
    s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s, flags=re.IGNORECASE)
    s = s.rstrip(".,;)")
    return s.lower()


def first_author_surname(author_field: str) -> str:
    if not author_field:
        return ""
    first = re.split(r"\s+and\s+", strip_outer_braces(author_field), maxsplit=1, flags=re.IGNORECASE)[0].strip()
    if "," in first:
        surname = first.split(",", 1)[0].strip()
    else:
        parts = first.split()
        surname = parts[-1] if parts else ""
    surname = re.sub(r"\\[a-zA-Z]+\s*", "", surname)
    surname = re.sub(r"[{}]", "", surname)
    surname = unicodedata.normalize("NFKD", surname).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "", surname.lower())


def parse_year_int(val: str) -> Optional[int]:
    m = re.search(r"\b(19|20)\d{2}\b", val or "")
    return int(m.group(0)) if m else None


def title_jaccard(t1: str, t2: str) -> float:
    s1 = set(t1.split())
    s2 = set(t2.split())
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


def extract_arxiv_id(fields: Dict[str, str]) -> str:
    for k in ("eprint", "url", "journal", "note", "howpublished"):
        v = fields.get(k, "")
        if not v:
            continue
        if k == "eprint" or "arxiv" in v.lower():
            m = ARXIV_RE.search(v)
            if m:
                return m.group(1)
    return ""


def parse_bib_entries(text: str, source: str) -> List[BibEntry]:
    """Brace-balanced BibTeX parser that preserves nested braces inside values."""
    entries: List[BibEntry] = []
    n = len(text)
    i = 0
    while i < n:
        at = text.find("@", i)
        if at == -1:
            break
        m = re.match(r"@([A-Za-z]+)\s*\{", text[at:])
        if not m:
            i = at + 1
            continue
        etype = m.group(1).lower()
        body_start = at + m.end()
        if etype in ("comment", "preamble", "string"):
            # Skip block
            depth = 1
            j = body_start
            while j < n and depth > 0:
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                j += 1
            i = j
            continue

        # Find matching closing brace for the entry
        depth = 1
        j = body_start
        while j < n and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        raw_body = text[body_start : j - 1]
        i = j

        comma = raw_body.find(",")
        if comma == -1:
            continue
        key = raw_body[:comma].strip()
        rest = raw_body[comma + 1 :]
        fields = _parse_fields(rest)
        entries.append(BibEntry(entry_type=etype, key=key, fields=fields, source=source))
    return entries


def _parse_fields(rest: str) -> Dict[str, str]:
    fields: Dict[str, str] = {}
    n = len(rest)
    p = 0
    while p < n:
        while p < n and rest[p] in " \t\r\n,":
            p += 1
        if p >= n:
            break
        km = re.match(r"([A-Za-z0-9_\-]+)\s*=\s*", rest[p:])
        if not km:
            break
        fname = km.group(1).lower()
        p += km.end()
        if p >= n:
            break
        ch = rest[p]
        if ch == "{":
            depth = 1
            start = p + 1
            p += 1
            while p < n and depth > 0:
                if rest[p] == "{":
                    depth += 1
                elif rest[p] == "}":
                    depth -= 1
                p += 1
            val = rest[start : p - 1].strip()
        elif ch == '"':
            start = p + 1
            p += 1
            depth = 0
            while p < n:
                if rest[p] == "{":
                    depth += 1
                elif rest[p] == "}":
                    depth = max(0, depth - 1)
                elif rest[p] == '"' and depth == 0 and rest[p - 1] != "\\":
                    break
                p += 1
            val = rest[start:p].strip()
            p += 1
        else:
            start = p
            while p < n and rest[p] not in ",\r\n}":
                p += 1
            val = rest[start:p].strip()
        if val:
            fields[fname] = val
    return fields


def merge_bib_sources(
    sources: Sequence[Tuple[str, Path]],
) -> Tuple[List[BibEntry], List[Dict[str, str]]]:
    """Merge BibTeX sources in priority order with transparent deduplication & enrichment."""
    kept: List[BibEntry] = []
    dedup_rows: List[Dict[str, str]] = []

    by_doi: Dict[str, int] = {}
    by_arxiv: Dict[str, int] = {}
    by_title: Dict[str, List[int]] = {}
    used_keys: set[str] = set()

    for src_name, path in sources:
        text = path.read_text(encoding="utf-8", errors="replace")
        parsed = parse_bib_entries(text, src_name)
        for entry in parsed:
            doi = norm_doi(entry.fields.get("doi", ""))
            aid = extract_arxiv_id(entry.fields)
            ntitle = norm_title(entry.fields.get("title", ""))

            match_idx: Optional[int] = None
            match_reason = ""

            if doi and doi in by_doi:
                match_idx = by_doi[doi]
                match_reason = f"doi:{doi}"
            elif aid and aid in by_arxiv:
                match_idx = by_arxiv[aid]
                match_reason = f"arxiv:{aid}"
            elif ntitle and ntitle in by_title:
                for cand_idx in by_title[ntitle]:
                    existing = kept[cand_idx]
                    # Preserve distinct conference + journal pair within the same source (e.g., RSS 2023 & IJRR 2024)
                    if (
                        existing.source == entry.source
                        and existing.entry_type != entry.entry_type
                        and existing.fields.get("year", "") != entry.fields.get("year", "")
                    ):
                        continue
                    match_idx = cand_idx
                    match_reason = "title"
                    break

            # Cross-source near-title match (e.g., published title slightly shortened vs arXiv preprint)
            if match_idx is None and ntitle:
                ent_sur = first_author_surname(entry.fields.get("author", ""))
                ent_yr = parse_year_int(entry.fields.get("year", ""))
                if ent_sur and ent_yr is not None:
                    best_jac = 0.0
                    for cand_idx, existing in enumerate(kept):
                        if existing.source == entry.source:
                            continue
                        ex_sur = first_author_surname(existing.fields.get("author", ""))
                        ex_yr = parse_year_int(existing.fields.get("year", ""))
                        if ex_sur != ent_sur or ex_yr is None or abs(ex_yr - ent_yr) > 1:
                            continue
                        jac = title_jaccard(ntitle, norm_title(existing.fields.get("title", "")))
                        if jac >= 0.72 and jac > best_jac:
                            best_jac = jac
                            match_idx = cand_idx
                            match_reason = f"near_title:jac={jac:.2f}"

            if match_idx is not None:
                target = kept[match_idx]
                enriched: List[str] = []
                if doi and not norm_doi(target.fields.get("doi", "")):
                    target.fields["doi"] = doi
                    by_doi[doi] = match_idx
                    enriched.append("doi")
                if aid and not extract_arxiv_id(target.fields):
                    target.fields["eprint"] = aid
                    target.fields.setdefault("archiveprefix", "arXiv")
                    by_arxiv[aid] = match_idx
                    enriched.append("eprint")
                if entry.fields.get("url") and not target.fields.get("url"):
                    target.fields["url"] = entry.fields["url"]
                    enriched.append("url")
                if enriched:
                    target.enriched_from.append(f"{entry.source}:{entry.key}")
                dedup_rows.append(
                    {
                        "kept_key": target.key,
                        "dropped_key": entry.key,
                        "kept_source": target.source,
                        "dropped_source": entry.source,
                        "match_reason": match_reason,
                        "enriched_fields": ",".join(enriched),
                        "title": strip_outer_braces(target.fields.get("title", "")),
                    }
                )
                continue

            # Ensure unique BibTeX key
            key = entry.key
            if key in used_keys:
                base = f"{key}_{src_name}"
                key = base
                idx_s = 2
                while key in used_keys:
                    key = f"{base}_{idx_s}"
                    idx_s += 1
                entry.key = key
            used_keys.add(entry.key)

            idx = len(kept)
            kept.append(entry)
            if doi:
                by_doi[doi] = idx
            if aid:
                by_arxiv[aid] = idx
            if ntitle:
                by_title.setdefault(ntitle, []).append(idx)

    return kept, dedup_rows


FIELD_ORDER: Tuple[str, ...] = (
    "author",
    "editor",
    "title",
    "booktitle",
    "journal",
    "series",
    "volume",
    "number",
    "pages",
    "year",
    "month",
    "publisher",
    "organization",
    "institution",
    "school",
    "address",
    "edition",
    "isbn",
    "issn",
    "doi",
    "eprint",
    "archiveprefix",
    "primaryclass",
    "url",
    "howpublished",
    "note",
)

FIELD_DISPLAY: Dict[str, str] = {
    "archiveprefix": "archivePrefix",
    "primaryclass": "primaryClass",
}


def format_bib_entry(entry: BibEntry) -> str:
    ordered_keys = [k for k in FIELD_ORDER if k in entry.fields]
    extras = sorted(k for k in entry.fields if k not in FIELD_ORDER)
    lines = [f"@{entry.entry_type}{{{entry.key},"]
    all_keys = ordered_keys + extras
    for idx, k in enumerate(all_keys):
        disp = FIELD_DISPLAY.get(k, k)
        val = entry.fields[k].strip()
        # Normalize whitespace inside field value
        val = re.sub(r"\s+", " ", val)
        comma = "," if idx < len(all_keys) - 1 else ""
        lines.append(f"  {disp:<13} = {{{val}}}{comma}")
    lines.append("}")
    return "\n".join(lines)


def render_master_bib(entries: Sequence[BibEntry]) -> str:
    header = (
        "% Unified, deduplicated, BibTeX-verified Master Thesis bibliography\n"
        "% Priority order: 13_literature.bib > related_work/related_work.bib > 03_related_work_supplement.bib\n"
        "% Built deterministically by thesis_architecture/research_2026_12/build_master_bib.py\n"
        "% See thesis_assets/master_bib_dedup.csv for aliased keys and master_bib_audit.json for coverage/bibtex checks.\n\n"
    )
    by_src_counts: Dict[str, int] = {}
    for e in entries:
        by_src_counts[e.source] = by_src_counts.get(e.source, 0) + 1
    meta_comment = (
        f"% Total entries: {len(entries)} ("
        + ", ".join(f"{k}={v}" for k, v in by_src_counts.items())
        + ")\n\n"
    )
    return header + meta_comment + "\n\n".join(format_bib_entry(e) for e in entries) + "\n"


def check_bibtex_compile(bib_path: Path) -> Dict[str, object]:
    bibtex_bin = shutil.which("bibtex")
    if not bibtex_bin:
        return {"available": False, "returncode": None, "errors": [], "warnings": []}
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        aux = tdp / "master_check.aux"
        bib_stem = str(bib_path.resolve()).replace("\\", "/")
        if bib_stem.lower().endswith(".bib"):
            bib_stem = bib_stem[:-4]
        aux.write_text(
            f"\\citation{{*}}\n\\bibstyle{{plain}}\n\\bibdata{{{bib_stem}}}\n",
            encoding="utf-8",
        )
        res = subprocess.run(
            [bibtex_bin, "master_check"],
            cwd=td,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        out = res.stdout + "\n" + res.stderr
        errors = [
            ln.strip()
            for ln in out.splitlines()
            if "error message" in ln.lower() or ln.strip().startswith("I found no") or "syntax error" in ln.lower()
        ]
        warnings = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("Warning--")]
        return {
            "available": True,
            "returncode": res.returncode,
            "errors": errors,
            "warnings": warnings,
        }


def audit_master_bib(
    entries: Sequence[BibEntry],
    bib_text: str,
    docs: Sequence[Path],
    bib_path: Optional[Path] = None,
    run_bibtex: bool = True,
) -> Dict[str, object]:
    keys: set[str] = set()
    dup_keys: List[str] = []
    dois: set[str] = set()
    dup_dois: List[str] = []
    arxivs: set[str] = set()
    dup_arxivs: List[str] = []
    missing_core: List[str] = []
    missing_link: List[str] = []
    truncated_authors_by_source: Dict[str, List[str]] = {}
    counts_by_source: Dict[str, int] = {}

    for e in entries:
        counts_by_source[e.source] = counts_by_source.get(e.source, 0) + 1
        if e.key in keys:
            dup_keys.append(e.key)
        keys.add(e.key)

        for req in ("author", "title", "year"):
            if req == "author" and e.entry_type in ("book", "proceedings") and "editor" in e.fields:
                continue
            if not e.fields.get(req, "").strip():
                missing_core.append(f"{e.key}:{req}")

        if not any(e.fields.get(k, "").strip() for k in ("url", "doi", "eprint", "howpublished")):
            missing_link.append(e.key)

        auth = e.fields.get("author", "")
        if auth and TRUNC_AUTHOR_RE.search(auth):
            truncated_authors_by_source.setdefault(e.source, []).append(e.key)

        d = norm_doi(e.fields.get("doi", ""))
        if d:
            if d in dois:
                dup_dois.append(f"{e.key}:{d}")
            dois.add(d)
        a = extract_arxiv_id(e.fields)
        if a:
            if a in arxivs:
                dup_arxivs.append(f"{e.key}:{a}")
            arxivs.add(a)

    # Document coverage check (arXiv IDs & DOIs)
    bib_arxiv_all = set(ARXIV_RE.findall(bib_text))
    bib_doi_all = {d.rstrip(".,;)").lower() for d in DOI_RE.findall(bib_text)}

    doc_coverage: Dict[str, Dict[str, object]] = {}
    for dp in docs:
        if not dp.exists():
            continue
        txt = dp.read_text(encoding="utf-8", errors="replace")
        doc_arx = set(ARXIV_RE.findall(txt))
        doc_doi = {d.rstrip(".,;)").lower() for d in DOI_RE.findall(txt)}
        miss_arx = sorted(doc_arx - bib_arxiv_all)
        miss_doi = sorted(doc_doi - bib_doi_all)
        doc_coverage[dp.name] = {
            "arxiv_total": len(doc_arx),
            "arxiv_covered": len(doc_arx) - len(miss_arx),
            "arxiv_missing": miss_arx,
            "doi_total": len(doc_doi),
            "doi_covered": len(doc_doi) - len(miss_doi),
            "doi_missing": miss_doi,
        }

    bibtex_res = (
        check_bibtex_compile(bib_path)
        if (run_bibtex and bib_path is not None and bib_path.exists())
        else {"available": False, "returncode": None, "errors": [], "warnings": []}
    )

    return {
        "total_entries": len(entries),
        "counts_by_source": counts_by_source,
        "duplicate_keys": dup_keys,
        "duplicate_dois": dup_dois,
        "duplicate_arxivs": dup_arxivs,
        "missing_core_fields": missing_core,
        "missing_identifier_entries": missing_link,
        "truncated_authors_by_source": truncated_authors_by_source,
        "doc_coverage": doc_coverage,
        "bibtex": bibtex_res,
    }


def write_dedup_csv(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "kept_key",
        "dropped_key",
        "kept_source",
        "dropped_source",
        "match_reason",
        "enriched_fields",
        "title",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and verify the unified master thesis BibTeX file."
    )
    parser.add_argument(
        "--out_bib",
        type=Path,
        default=DEFAULT_OUT_BIB,
        help="Output path for unified master .bib file.",
    )
    parser.add_argument(
        "--out_dedup",
        type=Path,
        default=DEFAULT_OUT_DEDUP,
        help="Output CSV path logging deduplicated/aliased keys.",
    )
    parser.add_argument(
        "--out_audit",
        type=Path,
        default=DEFAULT_OUT_AUDIT,
        help="Output JSON path for coverage and BibTeX audit report.",
    )
    parser.add_argument(
        "--no_bibtex",
        action="store_true",
        help="Skip invoking the external bibtex compiler.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return non-zero if any duplicate ID, BibTeX warning/error, or missing doc citation exists.",
    )
    args = parser.parse_args(argv)

    entries, dedup_rows = merge_bib_sources(DEFAULT_SOURCES)
    bib_text = render_master_bib(entries)
    args.out_bib.parent.mkdir(parents=True, exist_ok=True)
    args.out_bib.write_text(bib_text, encoding="utf-8")
    write_dedup_csv(args.out_dedup, dedup_rows)

    audit = audit_master_bib(
        entries=entries,
        bib_text=bib_text,
        docs=DEFAULT_DOCS,
        bib_path=args.out_bib,
        run_bibtex=not args.no_bibtex,
    )
    audit["dedup_merges"] = len(dedup_rows)
    args.out_audit.parent.mkdir(parents=True, exist_ok=True)
    args.out_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"Built {args.out_bib.name}: {audit['total_entries']} entries "
        f"({audit['counts_by_source']}), {len(dedup_rows)} dedup merges"
    )
    for dname, cov in audit["doc_coverage"].items():
        print(
            f"  Coverage {dname}: arXiv {cov['arxiv_covered']}/{cov['arxiv_total']}, "
            f"DOI {cov['doi_covered']}/{cov['doi_total']}"
        )
    bt = audit["bibtex"]
    if bt["available"]:
        print(
            f"  bibtex: rc={bt['returncode']}, errors={len(bt['errors'])}, warnings={len(bt['warnings'])}"
        )

    if args.strict:
        bad = (
            bool(audit["duplicate_keys"])
            or bool(audit["duplicate_dois"])
            or bool(audit["duplicate_arxivs"])
            or bool(audit["missing_core_fields"])
            or any(
                cov["arxiv_missing"] or cov["doi_missing"]
                for cov in audit["doc_coverage"].values()
            )
            or (bt["available"] and (bt["returncode"] != 0 or bt["errors"] or bt["warnings"]))
        )
        if bad:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
