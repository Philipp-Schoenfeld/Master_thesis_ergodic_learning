"""Offline tests for lit_search.py, lit_compile.py, 13_literature.bib and core_papers_matrix.csv."""
import csv
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lit_compile  # noqa: E402
import lit_search  # noqa: E402

RESEARCH_DIR = Path(__file__).resolve().parents[3] / "Kontext" / "2026-12-19_autonome_forschung"

FEED = """<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
<entry><id>http://arxiv.org/abs/2601.00001v2</id><title>Ergodic
 Search</title><published>2026-01-01T00:00:00Z</published><summary>Text</summary>
<author><name>Ada Example</name></author><arxiv:comment>Accepted</arxiv:comment></entry>
<entry><id>http://arxiv.org/api/errors#x</id><title>Error</title></entry></feed>"""

FIRST = """% comment
@misc{a2026x,
  author = {Ada, A. and others},
  title  = {{Ergodic} Search},
  eprint = {2601.00001},
}

% section
@book{b,
  author = {Bo, B.},
  title = {No Identifier Here},
  year = {2015}
}
"""
SECOND = """@misc{b,
  author = {Ada, A. and Cy, C.},
  title  = {{Ergodic Search}},
  eprint = {2601.00001},
}

@misc{b,
  author = {Di, D.},
  title  = {{Another Paper}},
  eprint = {2601.00002},
}
"""


def test_query_format_and_title_normalisation():
    assert lit_search.parse_queries("# c\n\nt | a b AND c\n") == [("t", ["a b", "c"])]
    assert lit_search.arxiv_expression(["a b", "c"]) == 'abs:"a b" AND abs:c'
    assert lit_search.norm_title("Warm\u2010Starting: It\u00f4") == "warm starting ito"


def test_feed_skips_api_errors_and_strips_version():
    hits = lit_search.parse_arxiv_feed(FEED)
    assert [(h["arxiv"], h["title"], h["year"]) for h in hits] == [("2601.00001", "Ergodic Search", 2026)]


def test_hits_merge_by_title_and_fill_gaps(tmp_path):
    base = {"authors": ["A B"], "year": 2026, "kind": "query", "source": "s2"}
    rows = [{**base, "title": "Ergodic Search", "round": "r1", "arxiv": ""},
            {**base, "title": "Ergodic search!", "round": "r2", "arxiv": "2601.00001"}]
    path = tmp_path / "hits.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    hit = lit_compile.load_hits(path)["ergodic search"]
    assert hit["arxiv"] == "2601.00001" and hit["round"] == "r1" and len(hit["found"]) == 2
    assert "Semantic Scholar record checked" in lit_compile.bib_entry(hit, "today")
    assert "arXiv API checked" in lit_compile.bib_entry({**hit, "found": ["r1:arxiv:query"]}, "today")


def test_merge_keeps_first_completes_authors_and_makes_keys_unique(tmp_path):
    (tmp_path / "1.bib").write_text(FIRST, encoding="utf-8")
    (tmp_path / "2.bib").write_text(SECOND, encoding="utf-8")
    out = tmp_path / "out.bib"
    lit_compile.cmd_merge(SimpleNamespace(inputs=[tmp_path / "1.bib", tmp_path / "2.bib"], out=out))
    text = out.read_text(encoding="utf-8")
    assert set(lit_compile.bib_records(out)) == {"2601.00001", "2601.00002", "no identifier here"}
    assert "Cy, C." in text and "others" not in text and "% section" not in text
    assert "@book{b," in text and "@misc{bx," in text


def test_merged_bib_and_core_matrix_integrity():
    bib_path = RESEARCH_DIR / "13_literature.bib"
    matrix_path = RESEARCH_DIR / "literature_second_pass" / "core_papers_matrix.csv"
    bib = bib_path.read_text(encoding="utf-8")
    entries = [e for e in re.split(r"\n(?=@)", bib.strip()) if e.startswith("@")]
    assert len(entries) >= 138
    keys, dois, arxivs = set(), set(), set()
    for entry in entries:
        m = re.match(r"@(\w+)\{([^,]+),", entry)
        assert m is not None, f"Malformed BibTeX header: {entry[:60]}"
        key = m.group(2).strip()
        assert key not in keys, f"Duplicate BibTeX key: {key}"
        keys.add(key)
        for field in ("author", "title", "year"):
            assert re.search(rf"\b{field}\s*=", entry, re.I), f"Missing {field} in {key}"
        assert re.search(r"\b(url|doi|eprint)\s*=", entry, re.I), f"Missing link/id in {key}"
        am = re.search(r"\bauthor\s*=\s*\{([^\}]*)\}", entry, re.I | re.S)
        assert am is not None
        assert not re.search(r"\bet al\.|\band others\b", am.group(1), re.I), f"Truncated author in {key}"
        dm = re.search(r'\bdoi\s*=\s*[{"]([^}"]+)', entry, re.I)
        if dm:
            d = dm.group(1).strip().lower()
            assert d not in dois, f"Duplicate DOI {d} in {key}"
            dois.add(d)
        xm = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", entry, re.I)
        if xm:
            x = xm.group(1)
            assert x not in arxivs, f"Duplicate arXiv ID {x} in {key}"
            arxivs.add(x)

    required_cols = {
        "bib_key", "year", "venue", "cluster", "read_depth", "claim",
        "baselines", "metrics", "tests", "prior_benefit_evidence", "adopt_or_limit", "url",
    }
    valid_depths = {"full_text", "web_summary_plus_abstract", "abstract_only"}
    with matrix_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 25
    assert required_cols.issubset(rows[0].keys())
    seen_matrix_keys = set()
    for row in rows:
        bk = row["bib_key"].strip()
        assert bk in keys, f"Matrix bib_key missing from 13_literature.bib: {bk}"
        assert bk not in seen_matrix_keys, f"Duplicate bib_key in core_papers_matrix.csv: {bk}"
        seen_matrix_keys.add(bk)
        assert row["read_depth"] in valid_depths, f"Unexpected read_depth for {bk}"
        assert row["url"].startswith("https://"), f"Invalid URL for {bk}"
        for col in required_cols:
            assert row[col].strip(), f"Empty column {col} for {bk}"
    full_text_rows = [r for r in rows if r["read_depth"] == "full_text"]
    assert len(full_text_rows) >= 20, f"Expected >=20 full-text core papers, got {len(full_text_rows)}"
    unread_open = [
        r["bib_key"] for r in rows
        if r["read_depth"] != "full_text"
        and ("arxiv.org" in r["url"] or "rss.2026" in r["url"])
    ]
    assert not unread_open, f"Open-access core papers still unread: {unread_open}"
