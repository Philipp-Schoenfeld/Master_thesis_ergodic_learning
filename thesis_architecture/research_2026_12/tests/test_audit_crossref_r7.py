"""Offline unit tests for audit_crossref_r7.py."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_crossref_r7 as acr  # noqa: E402


def test_parse_crossref_item_and_keyword_filter():
    item = {
        "title": ["Ergodic\n  Trajectory Optimization for   Mobile Robots"],
        "author": [
            {"given": "Ada", "family": "Lovelace"},
            {"given": "Alan", "family": "Turing"},
        ],
        "published-print": {"date-parts": [[2026, 4]]},
        "container-title": ["IEEE Robotics and Automation Letters"],
        "DOI": "10.1109/LRA.2026.0000001",
    }
    parsed = acr.parse_crossref_item(item)
    assert parsed["title"] == "Ergodic Trajectory Optimization for Mobile Robots"
    assert parsed["authors"] == "Ada Lovelace; Alan Turing"
    assert parsed["year"] == "2026"
    assert parsed["venue"] == "IEEE Robotics and Automation Letters"
    assert parsed["doi"] == "10.1109/LRA.2026.0000001"
    assert acr.is_keyword_match(parsed["title"], parsed["venue"]) is True
    assert acr.is_keyword_match("Protein Folding in Yeast", "Cell") is False


def test_dedup_flagged_rows_and_verify(tmp_path):
    hit_rows = [
        {
            "round": "r7_cr_sat_r5",
            "topic": "closest5",
            "query": "ergodic AND SE(3)",
            "rank": 1,
            "title": "Known Paper",
            "authors": "A B",
            "year": "2025",
            "venue": "ICRA",
            "doi": "10.1109/known",
            "in_master_bib": True,
            "in_hits_jsonl": False,
            "keyword_match": True,
        },
        {
            "round": "r7_cr_sat_r5",
            "topic": "closest5",
            "query": "ergodic AND SE(3)",
            "rank": 2,
            "title": "New Trajectory Paper",
            "authors": "C D",
            "year": "2026",
            "venue": "IEEE RA-L",
            "doi": "10.1109/NEW.1",
            "in_master_bib": False,
            "in_hits_jsonl": False,
            "keyword_match": True,
        },
        {
            "round": "r7_cr_sat_r6",
            "topic": "ipp6",
            "query": "active sensing AND flow matching",
            "rank": 4,
            "title": "New Trajectory Paper",
            "authors": "C D",
            "year": "2026",
            "venue": "IEEE RA-L",
            "doi": "10.1109/new.1",
            "in_master_bib": False,
            "in_hits_jsonl": False,
            "keyword_match": True,
        },
        {
            "round": "r7_cr_sat_r6",
            "topic": "ipp6",
            "query": "active sensing AND flow matching",
            "rank": 5,
            "title": "Unrelated Biology Study",
            "authors": "E F",
            "year": "2024",
            "venue": "Nature",
            "doi": "10.1038/bio",
            "in_master_bib": False,
            "in_hits_jsonl": False,
            "keyword_match": False,
        },
    ]
    flagged = acr.dedup_flagged_rows(hit_rows)
    assert len(flagged) == 1
    assert flagged[0]["hit_count"] == 2
    assert flagged[0]["best_rank"] == 2
    assert "r7_cr_sat_r5" in flagged[0]["rounds"]
    assert "r7_cr_sat_r6" in flagged[0]["rounds"]

    flagged_csv = tmp_path / "flagged.csv"
    fields = list(flagged[0].keys())
    acr.write_csv(flagged_csv, fields, flagged)
    # Missing verdict must fail verification
    assert acr.main(["verify", "--flagged", str(flagged_csv)]) == 1

    # Valid verdict + reason must pass
    flagged[0]["screening_verdict"] = "related_outside_scope"
    flagged[0]["screening_reason"] = "Different setting (no ergodic warm start)."
    acr.write_csv(flagged_csv, fields, flagged)
    assert acr.main(["verify", "--flagged", str(flagged_csv)]) == 0


def test_load_known_sets(tmp_path):
    bib = tmp_path / "m.bib"
    bib.write_text(
        "@article{k1,\n  author={A},\n  title={{Ergodic} Search},\n  doi={10.1109/ABC.1},\n  year={2026}\n}\n",
        encoding="utf-8",
    )
    hits = tmp_path / "h.jsonl"
    hits.write_text(
        json.dumps({"title": "Flow Warm Start", "doi": "10.1109/XYZ.2"}) + "\n",
        encoding="utf-8",
    )
    bt, bd, ht, hd = acr.load_known_sets(bib, hits)
    assert "ergodic search" in bt
    assert "10.1109/abc.1" in bd
    assert "flow warm start" in ht
    assert "10.1109/xyz.2" in hd


def test_classify_and_screen_cli(tmp_path):
    rows = [
        {
            "dedup_key": "doi:10.2139/ssrn.4798912",
            "hit_count": "1",
            "rounds": "r7_cr_oa18",
            "topics": "ipp2",
            "best_rank": "1",
            "year": "2024",
            "title": "Robotic Learning for Informative Path Planning",
            "authors": "Popovic",
            "venue": "",
            "doi": "10.2139/ssrn.4798912",
            "screening_verdict": "",
            "screening_reason": "",
        },
        {
            "dedup_key": "doi:10.1109/icra57385.2026.11695955",
            "hit_count": "1",
            "rounds": "r7_cr_sat_r5",
            "topics": "closest5",
            "best_rank": "7",
            "year": "2026",
            "title": "Adaptive Linear Path Model-Based Diffusion",
            "authors": "Shimizu; Tomizuka",
            "venue": "ICRA",
            "doi": "10.1109/icra57385.2026.11695955",
            "screening_verdict": "",
            "screening_reason": "",
        },
        {
            "dedup_key": "doi:10.1002/wea.2870",
            "hit_count": "1",
            "rounds": "r7_cr_sat_r6",
            "topics": "eval6",
            "best_rank": "2",
            "year": "2017",
            "title": "April 2017 Anticyclonic and very dry. A warm start, cold end.",
            "authors": "",
            "venue": "Weather",
            "doi": "10.1002/wea.2870",
            "screening_verdict": "",
            "screening_reason": "",
        },
    ]
    p = tmp_path / "flagged.csv"
    acr.write_csv(p, list(rows[0].keys()), rows)
    assert acr.main(["screen", "--flagged", str(p), "--summary", ""]) == 0
    assert acr.main(["verify", "--flagged", str(p)]) == 0
    with p.open(encoding="utf-8", newline="") as fh:
        screened = list(csv.DictReader(fh))
    assert [r["screening_verdict"] for r in screened] == [
        "already_known",
        "related_outside_scope",
        "off_topic",
    ]


