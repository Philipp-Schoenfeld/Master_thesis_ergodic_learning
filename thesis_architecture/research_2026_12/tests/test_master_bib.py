"""CPU-only unit and integration tests for build_master_bib.py and 13_thesis_master.bib."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_master_bib as bmb  # noqa: E402


SYN_A = """@article{alpha2025test,
  author  = {Alice Alpha and Bob Beta},
  title   = {{Ergodic Warm Starts for Control}},
  journal = {Journal of Robotics},
  year    = {2025},
  doi     = {10.1000/test.1},
  url     = {https://doi.org/10.1000/test.1}
}
"""

SYN_B = """@misc{alpha2025preprint,
  author = {Alice Alpha and Bob Beta},
  title  = {{Ergodic Warm Starts for Control}},
  year   = {2025},
  eprint = {2501.00001},
  url    = {https://arxiv.org/abs/2501.00001}
}

@inproceedings{chi2023same,
  author    = {C. Chi},
  title     = {{Diffusion Policy}},
  booktitle = {RSS},
  year      = {2023}
}

@article{chi2024same,
  author  = {C. Chi},
  title   = {{Diffusion Policy}},
  journal = {IJRR},
  year    = {2024}
}
"""


def test_parse_and_merge_dedup_enriches_identifiers(tmp_path: Path):
    p_a = tmp_path / "a.bib"
    p_b = tmp_path / "b.bib"
    p_a.write_text(SYN_A, encoding="utf-8")
    p_b.write_text(SYN_B, encoding="utf-8")

    entries, dedup = bmb.merge_bib_sources([("srcA", p_a), ("srcB", p_b)])
    keys = [e.key for e in entries]
    # alpha2025preprint merges into alpha2025test, enriching eprint; chi2023/2024 both kept
    assert keys == ["alpha2025test", "chi2023same", "chi2024same"]
    assert entries[0].fields["eprint"] == "2501.00001"
    assert entries[0].fields["archiveprefix"] == "arXiv"
    assert len(dedup) == 1
    assert dedup[0]["kept_key"] == "alpha2025test"
    assert dedup[0]["dropped_key"] == "alpha2025preprint"
    assert "eprint" in dedup[0]["enriched_fields"]


def test_key_collision_disambiguation(tmp_path: Path):
    p1 = tmp_path / "1.bib"
    p2 = tmp_path / "2.bib"
    p1.write_text(
        "@misc{dupkey, author={A One}, title={{First Paper}}, year={2024}, url={https://example.org/1}}\n",
        encoding="utf-8",
    )
    p2.write_text(
        "@misc{dupkey, author={B Two}, title={{Second Paper}}, year={2025}, url={https://example.org/2}}\n",
        encoding="utf-8",
    )
    entries, dedup = bmb.merge_bib_sources([("s1", p1), ("s2", p2)])
    assert len(dedup) == 0
    assert [e.key for e in entries] == ["dupkey", "dupkey_s2"]


def test_cross_source_near_title_merge(tmp_path: Path):
    p1 = tmp_path / "rw.bib"
    p2 = tmp_path / "supp.bib"
    p1.write_text(
        "@inproceedings{cuturi2013sinkhorn, author={Cuturi, Marco}, "
        "title={{Sinkhorn Distances: Lightspeed Computation of Optimal Transport}}, "
        "booktitle={NeurIPS}, year={2013}}\n",
        encoding="utf-8",
    )
    p2.write_text(
        "@misc{cuturi2013sinkhorn, author={Marco Cuturi}, "
        "title={{Sinkhorn Distances: Lightspeed Computation of Optimal Transportation Distances}}, "
        "year={2013}, eprint={1306.0895}, url={https://arxiv.org/abs/1306.0895}}\n",
        encoding="utf-8",
    )
    entries, dedup = bmb.merge_bib_sources([("related_work", p1), ("rw03_supp", p2)])
    assert [e.key for e in entries] == ["cuturi2013sinkhorn"]
    assert entries[0].fields["eprint"] == "1306.0895"
    assert len(dedup) == 1
    assert dedup[0]["match_reason"].startswith("near_title:")


def test_real_master_bib_build_coverage_and_bibtex(tmp_path: Path):
    out_bib = tmp_path / "master.bib"
    out_dedup = tmp_path / "dedup.csv"
    out_audit = tmp_path / "audit.json"

    rc = bmb.main(
        [
            "--out_bib",
            str(out_bib),
            "--out_dedup",
            str(out_dedup),
            "--out_audit",
            str(out_audit),
            "--strict",
        ]
    )
    assert rc == 0
    audit = json.loads(out_audit.read_text(encoding="utf-8"))
    assert audit["total_entries"] >= 300
    assert audit["duplicate_keys"] == []
    assert audit["duplicate_dois"] == []
    assert audit["duplicate_arxivs"] == []
    assert audit["missing_core_fields"] == []
    # Zero truncated authors in our newly curated files (lit13 & rw03_supp)
    trunc = audit["truncated_authors_by_source"]
    assert trunc.get("lit13", []) == []
    assert trunc.get("rw03_supp", []) == []
    # 100% coverage of arXiv & DOI in 03_related_work.md and 13_literature_deep_dive.md
    for doc_name in ("03_related_work.md", "13_literature_deep_dive.md"):
        cov = audit["doc_coverage"][doc_name]
        assert cov["arxiv_missing"] == [], f"Missing arXiv in {doc_name}: {cov['arxiv_missing']}"
        assert cov["doi_missing"] == [], f"Missing DOI in {doc_name}: {cov['doi_missing']}"
    if audit["bibtex"]["available"]:
        assert audit["bibtex"]["returncode"] == 0
        assert audit["bibtex"]["errors"] == []
        assert audit["bibtex"]["warnings"] == []
