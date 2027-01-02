"""Offline tests for lit_search.py and lit_compile.py (no network access)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lit_compile  # noqa: E402
import lit_search  # noqa: E402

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
