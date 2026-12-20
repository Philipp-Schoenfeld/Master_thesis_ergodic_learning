"""Offline tests for check_refs.py (no network access)."""
from pathlib import Path

from thesis_architecture.research_2026_12 import check_refs as cr

MD = """# Title

- Miller, Silverman, MacIver & Murphey, \u201eErgodic Exploration of Distributed Information\u201c, IEEE T-RO 32(1),
  2016, S. 36\u201352. [P] https://doi.org/10.1109/TRO.2015.2500441
- Li et al., \u201eStein Variational Ergodic Surface Coverage with SE(3) Constraints\u201c (TSVEC),
  arXiv 2603.09458, 2026. [P] https://arxiv.org/abs/2603.09458
  - nested note without reference

| Arbeit | Was |
|---|---|
| Ho & Salimans, \u201eClassifier-Free Diffusion Guidance\u201c, arXiv 2207.12598 | CFG |

Plain paragraph without a reference.
"""


def test_split_and_extract(tmp_path: Path, monkeypatch):
    calls = []
    monkeypatch.setattr(cr, "crossref_doi", lambda d: calls.append(("doi", d)) or
                        {"title": "Ergodic Exploration of Distributed Information", "authors": "L. Miller",
                         "venue": "IEEE Transactions on Robotics", "year": 2016, "doi": d})
    monkeypatch.setattr(cr, "arxiv_id", lambda a: calls.append(("arxiv", a)) or
                        {"title": "Something else entirely", "authors": "", "venue": "arXiv " + a,
                         "year": "2026", "doi": ""})
    md = tmp_path / "rw.md"
    md.write_text(MD, encoding="utf-8")
    rows = cr.check(md, tmp_path / "out.csv", pause=0.0)
    assert ("doi", "10.1109/TRO.2015.2500441") in calls
    assert ("arxiv", "2603.09458") in calls
    assert ("arxiv", "2207.12598") in calls
    by_key = {r["key"]: r for r in rows}
    assert by_key["10.1109/TRO.2015.2500441"]["title_sim"] == 1.0
    assert by_key["2603.09458"]["claimed_title"].startswith("Stein Variational")
    assert by_key["2603.09458"]["title_sim"] < 0.8  # mismatch is flagged for manual review
    assert (tmp_path / "out.csv").exists()


def test_similarity_prefix_and_accents():
    assert cr.similarity("Flow Matching Ergodic Coverage", "Flow matching ergodic coverage.") == 1.0
    assert cr.similarity("Diffusion Policy", "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion") == 1.0
    assert cr.similarity("abc def", "") == 0.0
    assert cr.normalize("Kynk\u00e4\u00e4nniemi") == "kynkaanniemi"
