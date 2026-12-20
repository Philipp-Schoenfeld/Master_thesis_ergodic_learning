"""Check the references of a related-work markdown file against Crossref and arXiv.

For every reference chunk (a bullet item or a table row) that contains a quoted title
(German quotes or plain double quotes), a DOI link and/or an arXiv link, the script fetches
the bibliographic record (Crossref for DOIs, the arXiv API for arXiv IDs) and, for chunks
without any identifier, searches Crossref and arXiv by title. It writes one CSV row per
reference with the fetched title, authors, venue, year and a title similarity score, so that
mismatches can be reviewed by hand.

Only public bibliographic APIs are queried; no personal data is sent.

Example:
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/check_refs.py \
        --md Kontext/2026-12-19_autonome_forschung/03_related_work.md \
        --out Kontext/2026-12-19_autonome_forschung/related_work_check/refs_check.csv
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

USER_AGENT = "refcheck/0.1 (bibliographic lookup)"
DOI_RE = re.compile(r"https?://doi\.org/(10\.[^\s\]|,;]+)")
ARXIV_RE = re.compile(r"arxiv\.org/abs/(\d{4}\.\d{4,5})|arXiv[- ](?:ID )?(\d{4}\.\d{4,5})")
TITLE_RE = re.compile(r"\u201e([^\u201c\u201d]{8,250})[\u201c\u201d]|\"([^\"]{8,250})\"")
ATOM = "{http://www.w3.org/2005/Atom}"


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def similarity(a: str, b: str) -> float:
    """Title similarity in [0, 1]; prefix matches (subtitle omitted) count as 1."""
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return 0.0
    if na in nb or nb in na:
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def split_chunks(md: str) -> list[tuple[int, str]]:
    """Split markdown into reference chunks: table rows and bullet items (with continuations)."""
    chunks: list[tuple[int, str]] = []
    cur: list[str] = []
    start = 0
    for i, line in enumerate(md.splitlines(), start=1):
        s = line.strip()
        is_new = s.startswith("|") or re.match(r"^(- |\d+\. )", s) is not None or not s or s.startswith("#")
        nested = line.startswith("  ") and re.match(r"^\s+- ", line) is not None
        if is_new and not nested:
            if cur:
                chunks.append((start, " ".join(cur)))
            cur, start = ([s], i) if s and not s.startswith("#") else ([], i)
        else:
            if not cur:
                start = i
            cur.append(s)
    if cur:
        chunks.append((start, " ".join(cur)))
    return chunks


def http_get(url: str, timeout: float = 30.0, retries: int = 4) -> bytes:
    """GET with exponential backoff on HTTP 429/503 (arXiv rate limit: one request per 3 s)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 503) or attempt == retries:
                raise
            time.sleep(5.0 * 2 ** attempt)
    raise RuntimeError("unreachable")


def crossref_doi(doi: str) -> dict:
    msg = json.loads(http_get("https://api.crossref.org/works/" + urllib.parse.quote(doi)))["message"]
    return _crossref_record(msg)


def _crossref_record(msg: dict) -> dict:
    authors = "; ".join(f"{a.get('given', '')} {a.get('family', '')}".strip() for a in msg.get("author", []))
    year = (msg.get("issued", {}).get("date-parts") or [[None]])[0][0]
    return {
        "title": " ".join(msg.get("title") or [""]),
        "authors": authors,
        "venue": " ".join(msg.get("container-title") or [""]),
        "year": year,
        "doi": msg.get("DOI", ""),
    }


def crossref_search(title: str) -> dict | None:
    q = urllib.parse.urlencode({"query.bibliographic": title, "rows": 1})
    items = json.loads(http_get("https://api.crossref.org/works?" + q))["message"]["items"]
    return _crossref_record(items[0]) if items else None


def _arxiv_entries(url: str) -> list[dict]:
    root = ET.fromstring(http_get(url))
    out = []
    for e in root.findall(ATOM + "entry"):
        title = re.sub(r"\s+", " ", (e.findtext(ATOM + "title") or "")).strip()
        if title == "Error":
            continue
        authors = "; ".join(a.findtext(ATOM + "name") or "" for a in e.findall(ATOM + "author"))
        aid = (e.findtext(ATOM + "id") or "").rsplit("/", 1)[-1]
        out.append({"title": title, "authors": authors, "venue": "arXiv " + aid,
                    "year": (e.findtext(ATOM + "published") or "")[:4], "doi": ""})
    return out


def arxiv_id(aid: str) -> dict | None:
    entries = _arxiv_entries("http://export.arxiv.org/api/query?id_list=" + aid)
    return entries[0] if entries else None


STOPWORDS = {"a", "an", "and", "are", "as", "at", "by", "for", "from", "in", "is", "it", "of", "on", "or",
             "the", "to", "via", "with", "all", "you", "beyond", "into", "using"}


def clean_doi(doi: str) -> str:
    """Strip trailing punctuation and unbalanced closing parentheses from a DOI taken from text."""
    doi = doi.rstrip(".")
    while doi.endswith(")") and doi.count(")") > doi.count("("):
        doi = doi[:-1].rstrip(".")
    return doi


def doi_exists(doi: str) -> bool:
    """Check registration at the DOI handle server (covers DOIs not registered at Crossref)."""
    data = json.loads(http_get("https://doi.org/api/handles/" + urllib.parse.quote(doi)))
    return data.get("responseCode") == 1


def arxiv_search(title: str) -> dict | None:
    terms = [w for w in normalize(title).split() if w not in STOPWORDS and len(w) > 2][:8]
    words = " AND ".join(f"ti:{w}" for w in terms)
    q = urllib.parse.urlencode({"search_query": words, "max_results": 1})
    entries = _arxiv_entries("http://export.arxiv.org/api/query?" + q)
    return entries[0] if entries else None


def arxiv_query(query: str, max_results: int = 25) -> list[dict]:
    """Free arXiv query (arXiv API syntax, e.g. 'abs:ergodic AND abs:"flow matching"'), newest first."""
    q = urllib.parse.urlencode({"search_query": query, "max_results": max_results,
                                "sortBy": "submittedDate", "sortOrder": "descending"})
    root = ET.fromstring(http_get("http://export.arxiv.org/api/query?" + q))
    out = []
    for e in root.findall(ATOM + "entry"):
        out.append({
            "query": query,
            "arxiv_id": (e.findtext(ATOM + "id") or "").rsplit("/", 1)[-1],
            "published": (e.findtext(ATOM + "published") or "")[:10],
            "title": re.sub(r"\s+", " ", e.findtext(ATOM + "title") or "").strip(),
            "authors": "; ".join(a.findtext(ATOM + "name") or "" for a in e.findall(ATOM + "author"))[:200],
            "summary": re.sub(r"\s+", " ", e.findtext(ATOM + "summary") or "").strip()[:400],
        })
    return out


def search(queries: list[str], out_path: Path, pause: float, max_results: int) -> list[dict]:
    rows: list[dict] = []
    for q in queries:
        try:
            rows.extend(arxiv_query(q, max_results))
        except Exception as exc:  # keep going, record the failure
            rows.append({"query": q, "arxiv_id": "", "published": "", "title": "",
                         "authors": "", "summary": f"ERROR {type(exc).__name__}: {exc}"[:200]})
        time.sleep(pause)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["query", "arxiv_id", "published", "title", "authors", "summary"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def check(md_path: Path, out_path: Path, pause: float, lines: set[int] | None = None) -> list[dict]:
    rows = []
    for line_no, chunk in split_chunks(md_path.read_text(encoding="utf-8")):
        if lines is not None and line_no not in lines:
            continue
        dois = list(dict.fromkeys(clean_doi(d) for d in DOI_RE.findall(chunk)))
        aids = list(dict.fromkeys(a or b for a, b in ARXIV_RE.findall(chunk)))
        titles = [a or b for a, b in TITLE_RE.findall(chunk)]
        if not (dois or aids or titles):
            continue
        claimed = titles[0] if titles else ""
        lookups: list[tuple[str, str]] = [("doi", d) for d in dois] + [("arxiv", a) for a in aids]
        if not lookups and claimed:
            lookups = [("title", claimed)]
        for kind, key in lookups:
            rec, err = None, ""
            try:
                if kind == "doi":
                    try:
                        rec = crossref_doi(key)
                    except urllib.error.HTTPError as exc:
                        if exc.code != 404:
                            raise
                        if doi_exists(key):  # registered, but not at Crossref (e.g. DataCite)
                            rec = {"title": "(registered DOI, no Crossref record)", "authors": "",
                                   "venue": "doi.org handle", "year": "", "doi": key}
                elif kind == "arxiv":
                    rec = arxiv_id(key)
                else:
                    rec = crossref_search(key)
                    alt = arxiv_search(key)
                    if alt and (rec is None or similarity(key, alt["title"]) > similarity(key, rec["title"])):
                        rec = alt
            except Exception as exc:  # network or parse error: record and continue
                err = f"{type(exc).__name__}: {exc}"[:200]
            time.sleep(pause)
            rows.append({
                "line": line_no, "kind": kind, "key": key, "claimed_title": claimed,
                "fetched_title": rec["title"] if rec else "", "fetched_authors": (rec or {}).get("authors", "")[:300],
                "fetched_venue": (rec or {}).get("venue", ""), "fetched_year": (rec or {}).get("year", ""),
                "fetched_doi": (rec or {}).get("doi", ""),
                "title_sim": round(similarity(claimed, rec["title"]), 3) if rec and claimed else "",
                "error": err or ("not found" if rec is None else ""),
            })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["line"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--md", type=Path, help="markdown file with references (check mode)")
    ap.add_argument("--search", nargs="+", help="arXiv API queries (search mode, instead of --md)")
    ap.add_argument("--max_results", type=int, default=25, help="hits per query in search mode")
    ap.add_argument("--out", required=True, type=Path, help="output CSV")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between API requests")
    ap.add_argument("--lines", help="comma-separated start lines of the chunks to check (default: all)")
    ap.add_argument("--search_file", type=Path, help="text file with one arXiv query per line (search mode)")
    args = ap.parse_args()
    if args.search_file:
        lines = args.search_file.read_text(encoding="utf-8").splitlines()
        args.search = [s.strip() for s in lines if s.strip() and not s.startswith("#")]
    if args.search:
        hits = search(args.search, args.out, max(args.pause, 3.0), args.max_results)
        print(f"[refcheck] {len(hits)} arXiv hits for {len(args.search)} queries -> {args.out}")
        return
    if args.md is None:
        ap.error("either --md or --search is required")
    lines = {int(x) for x in args.lines.split(",")} if args.lines else None
    rows = check(args.md, args.out, args.pause, lines)
    bad = [r for r in rows if r["error"] or (r["title_sim"] != "" and r["title_sim"] < 0.8)]
    print(f"[refcheck] {len(rows)} lookups, {len(bad)} need manual review -> {args.out}")


if __name__ == "__main__":
    main()
