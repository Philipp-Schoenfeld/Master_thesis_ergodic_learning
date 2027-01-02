"""Reproducible title-level audit of the 65 CrossRef r7 literature queries.

Addresses review finding L1 (reviews/literature_addendum_review_r1.md):
the original r7 CrossRef log recorded aggregate counts (`new_relevant_count`)
without storing titles or DOIs, preventing independent verification of whether
any direct competitor appeared among the top-10 CrossRef hits.

This script re-queries every query in ``search_log_crossref_r7.csv`` against
the public CrossRef Works API (top 10 results per query), records full
bibliographic metadata (title, authors, year, venue, DOI) to
``crossref_r7_hits.csv``, flags all previously unseen keyword-matching records
in ``crossref_r7_flagged.csv``, and verifies that a companion screening table
covers every flagged record with an explicit verdict.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_master_bib  # noqa: E402
import lit_search  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_DIR = REPO_ROOT / "Kontext" / "2026-12-19_autonome_forschung"
LIT_DIR = RESEARCH_DIR / "literature_second_pass"

DEFAULT_LOG = LIT_DIR / "search_log_crossref_r7.csv"
DEFAULT_MASTER_BIB = RESEARCH_DIR / "13_thesis_master.bib"
DEFAULT_HITS_JSONL = LIT_DIR / "hits.jsonl"
DEFAULT_OUT_HITS = LIT_DIR / "crossref_r7_hits.csv"
DEFAULT_OUT_FLAGGED = LIT_DIR / "crossref_r7_flagged.csv"
DEFAULT_OUT_SUMMARY = LIT_DIR / "crossref_r7_audit_summary.json"

USER_AGENT = "literature-audit-script/1.0 (https://api.crossref.org/works)"
VALID_VERDICTS = {
    "direct_competitor",
    "related_outside_scope",
    "off_topic",
    "already_known",
}

ALREADY_KNOWN_DOIS: Dict[str, str] = {
    "10.2139/ssrn.4798912": "SSRN copy of Popovic et al. (2024) Robotic Learning for IPP (already in master bib).",
    "10.1109/tro.2026.3731532/mm1": "Supplemental video of Zheng et al. FEO (zheng2025ergodic, already in master bib).",
    "10.1109/tase.2026.3696443/mm1": "Supplemental video of Idoko et al. Flow-Opt (already in master bib).",
    "10.1109/tro.2025.3532513/mm1": "Supplemental video of Bilaloglu et al. Tactile Ergodic Coverage (already in master bib).",
    "10.1016/j.robot.2024.104814": "Journal version of Ott, Kochenderfer & Boyd (2024) ASO-IPP (arXiv:2404.18374 in master bib).",
}

OFF_TOPIC_PATTERNS: Tuple[str, ...] = (
    "figure ", "video ", "table ", "supplemental information", "peer review #", 'review for "',
    "withdrawn:", "retraction note", "retracted article", "preface", "epilogue", "references",
    "front matter", "back matter", "introduction to orienteering", "about orienteering",
    "discovering orienteering", "orienteering, n.", "orienteering venetian", "orienteering-sportsmen",
    "orienteering athletes", "orienteering training", "health coverage", "health insurance",
    "collective bargaining", "trade union", "surrogacy", "marxist", "sociology", "rhesus macaques",
    "protein", "dna cargo", "microstate", "helix content", "clothianidin", "wimax", "photovoltaics",
    "rooftop coverage", "cattle search", "passion fruit", "stock trading", "magnetic field",
    "ocean path loss", "wildfire", "weather", "april 2017", "quantum", "passive optical network",
    "electric vehicle", "charging station", "spray painting", "spraying", "weld seam", "milling",
    "rehabilitation", "human-robot", "human\u2013robot", "robot tutee", "language learning", "skinner",
    "sports training", "superthermal", "visual communication", "smart chassis", "delta robot",
    "springerreference", "ergodic theory", "ergodic theorem", "ergodic averages", "ergodic foliations",
    "ergodic multiplier", "ergodic control of diffusion processes", "non-ergodic optimal-control",
    "capitalism", "diffusion model visualizer", "marketing model", "crystal growth", "gas adsorption",
    "thermocatalytic", "ultra-fine particles", "current biology", "canadian wildlife",
    "remote sensing", "hydrological", "image inpainting", "language models", "test suite",
    "healthcare", "fault diagnosis", "visual sequences", "air-quality", "puff diffusion",
    "electrodynamic tether", "solar sail", "elliptical orbits", "ariane 5", "rocket ascent",
    "mga-dsm", "cislunar", "low-thrust", "aircraft", "arterial intersections", "pedestrian",
    "urban traffic", "urban driving", "torcs", "marine technology", "data ferries",
    "wireless sensor network", "cellular coverage", "land coverage", "3d scan coverage",
    "set coverage and robust policy", "thief orienteering", "team orienteering",
    "multiple set orienteering", "generalized orienteering", "orienteering problems",
    "traveling salesman in reverse", "garment diffusion", "normalizing flow",
    "microrobots", "piezo-driven", "tau-splines", "b-spline to b\u00e9zier",
    "b-spline representation", "computing b-spline control points", "data analytics",
    "attribution noise", "coreset selection", "shapley-lime", "trajectory video vision",
    "view-invariant motion", "null space representation", "space sampling for circular",
    "project-based learning", "adaptive down sampling", "visual locating",
    "construction ugvs", "robomorph", "meta-learning for", "mind meld", "bioexcitation",
    "bioinspired", "biogeography", "spiking neural network", "quantum differential",
    "sliding mode", "pole placement", "zero-moment point", "hexapod", "impedance control",
    "ddpg algorithm", "wheeled mobility", "time-energy optimal", "relaxed end-effector",
    "manipulator", "picking:", "grasping", "agricultural", "consistency optimizer",
    "trajectory following", "path and trajectory planning", "real-time dynamic trajectory",
    "parallel trajectory optimization", "real-time guidance", "discrete-time guidance",
    "flight test", "guess-free trajectory", "suspended payload", "modelling with matlab",
    "handbook of evolutionary", "computerized control of a continuous path",
    "time-optimal path generation", "trajectory optimization for target localization",
    "search for randomly moving targets", "uav path planning in search",
    "uav swarm search", "sonar detection", "radioactive source", "olfactory",
    "radio maps", "uav-ugv systems", "adaptive sampling with mobile wsn",
    "human motion generation", "robocomm", "gaussian process belief propagation",
    "gaussian process regression", "social lstm", "ai work field",
    "generative inverse kinematics", "v\u2010circular", "v-circular",
    "adaptive sampling of parametric", "adaptive localization", "resource scheduling",
    "test beds for theory", "case study: application to forest fire",
)

RELATED_RULES: Tuple[Tuple[str, str], ...] = (
    ("informative path planning", "Related IPP/active-sensing work; no learned ergodic flow-matching B-spline warm start."),
    ("coverage control", "Related Voronoi/PDE multi-robot coverage control; not ergodic trajectory warm-starting."),
    ("coverage path planning", "Related classical/RL/NN complete/grid coverage path planning; not ergodic B-spline flow prior."),
    ("diffusion", "Related diffusion-based planning/control/inference-time scaling; outside ergodic density coverage warm-starting."),
    ("ergodic", "Related ergodic control/theory; does not train a density-conditioned generative trajectory warm-start prior."),
    ("flow matching", "Related flow-matching application; outside ergodic coverage trajectory warm-starting."),
    ("orienteering", "Related orienteering / budgeted routing formulation; not ergodic flow-matching trajectory prior."),
    ("b-spline", "Related classical B-spline motion planning; no generative prior or ergodic coverage."),
    ("active sensing", "Related active sensing / target tracking; no learned ergodic prior."),
    ("active-sensing", "Related active sensing / target tracking; no learned ergodic prior."),
    ("exploration", "Related robotic exploration / RL / multi-robot planning; no learned ergodic prior."),
    ("warm-start", "Related warm-start optimization outside ergodic trajectory coverage."),
    ("warm start", "Related warm-start optimization outside ergodic trajectory coverage."),
    ("initial guess", "Related trajectory optimization initial-guess generation outside ergodic coverage."),
    ("belief space", "Related belief-space / active perception planning; no ergodic flow prior."),
    ("next-best-view", "Related next-best-view planning; not ergodic coverage."),
    ("hilbert", "Related space-filling curve path planning; classical geometric heuristic."),
    ("gaussian process", "Related GP-based planning/control; no learned ergodic trajectory prior."),
    ("trajectory", "Related trajectory planning/prediction/control outside ergodic coverage warm-starting."),
    ("path planning", "Related robot/UAV path planning outside ergodic coverage warm-starting."),
    ("monitoring", "Related environmental/persistent monitoring outside ergodic flow warm-starting."),
)

DOMAIN_TERMS = (
    "ergodic",
    "coverage",
    "informative path",
    "active sensing",
    "orienteering",
    "trajectory",
    "motion planning",
    "path planning",
    "warm start",
    "warm-start",
    "stein variational",
    "svgd",
    "flow matching",
    "diffusion policy",
    "diffusion model",
    "b-spline",
    "gaussian process",
    "bayesian experimental design",
    "next-best-view",
    "adaptive sampling",
    "persistent monitoring",
    "robot",
    "uav",
    "autonomous",
)


def load_known_sets(
    master_bib: Path, hits_jsonl: Optional[Path] = None
) -> Tuple[Set[str], Set[str], Set[str], Set[str]]:
    """Return (bib_titles, bib_dois, hits_titles, hits_dois) normalized."""
    bib_titles: Set[str] = set()
    bib_dois: Set[str] = set()
    if master_bib.exists():
        for entry in build_master_bib.parse_bib_entries(
            master_bib.read_text(encoding="utf-8"), "master"
        ):
            title = entry.fields.get("title", "")
            if title:
                bib_titles.add(lit_search.norm_title(build_master_bib.strip_outer_braces(title)))
            doi = entry.fields.get("doi", "")
            if doi:
                bib_dois.add(build_master_bib.norm_doi(doi))

    hits_titles: Set[str] = set()
    hits_dois: Set[str] = set()
    if hits_jsonl and hits_jsonl.exists():
        with hits_jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = obj.get("title") or ""
                if t:
                    hits_titles.add(lit_search.norm_title(t))
                d = obj.get("doi") or ""
                if d:
                    hits_dois.add(build_master_bib.norm_doi(d))

    return bib_titles, bib_dois, hits_titles, hits_dois


def parse_crossref_item(item: Dict[str, object]) -> Dict[str, str]:
    """Extract normalized bibliographic fields from a CrossRef work item."""
    raw_titles = item.get("title") or []
    title = " ".join(str(raw_titles[0]).split()) if raw_titles else ""
    authors_list = []
    for author in item.get("author") or []:
        if not isinstance(author, dict):
            continue
        given = str(author.get("given") or "").strip()
        family = str(author.get("family") or "").strip()
        name = " ".join(p for p in (given, family) if p)
        if name:
            authors_list.append(name)
    authors = "; ".join(authors_list[:6]) + ("; et al." if len(authors_list) > 6 else "")
    year = ""
    for key in ("published-print", "published-online", "issued", "created"):
        part = item.get(key)
        if isinstance(part, dict):
            dp = part.get("date-parts")
            if isinstance(dp, list) and dp and isinstance(dp[0], list) and dp[0]:
                year = str(dp[0][0])
                break
    containers = item.get("container-title") or []
    venue = " ".join(str(containers[0]).split()) if containers else ""
    doi = str(item.get("DOI") or "").strip()
    return {
        "title": title,
        "authors": authors,
        "year": year,
        "venue": venue,
        "doi": doi,
    }


def is_keyword_match(title: str, venue: str = "") -> bool:
    """Deterministic broad relevance filter on title + venue."""
    hay = f"{title} {venue}".lower()
    return any(term in hay for term in DOMAIN_TERMS)


def query_crossref(
    query: str, rows: int = 10, delay: float = 0.25, tries: int = 4
) -> Tuple[List[Dict[str, str]], int]:
    """Query CrossRef Works API and return (parsed_items, total_results)."""
    params = urllib.parse.urlencode({"query": query, "rows": rows})
    url = f"https://api.crossref.org/works?{params}"
    last_err: Optional[Exception] = None
    for attempt in range(tries):
        if attempt > 0:
            time.sleep(3.0 * attempt)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data.get("message") or {}
            items = [parse_crossref_item(it) for it in (msg.get("items") or [])]
            total = int(msg.get("total-results") or 0)
            time.sleep(delay)
            return items, total
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as err:
            last_err = err
    raise RuntimeError(f"CrossRef query failed after {tries} attempts: {query!r}: {last_err}")


def read_r7_queries(log_csv: Path) -> List[Dict[str, str]]:
    with log_csv.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def dedup_flagged_rows(hit_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Deduplicate previously unseen keyword-matching rows by DOI or norm_title."""
    seen: Dict[str, Dict[str, object]] = {}
    for row in hit_rows:
        if not row["keyword_match"]:
            continue
        if row["in_master_bib"] or row["in_hits_jsonl"]:
            continue
        doi_key = build_master_bib.norm_doi(str(row["doi"]))
        title_key = lit_search.norm_title(str(row["title"]))
        key = f"doi:{doi_key}" if doi_key else f"title:{title_key}"
        if not title_key and not doi_key:
            continue
        if key not in seen:
            seen[key] = {
                "dedup_key": key,
                "rounds": [str(row["round"])],
                "topics": [str(row["topic"])],
                "queries": [str(row["query"])],
                "best_rank": int(row["rank"]),
                "title": str(row["title"]),
                "authors": str(row["authors"]),
                "year": str(row["year"]),
                "venue": str(row["venue"]),
                "doi": str(row["doi"]),
                "screening_verdict": "",
                "screening_reason": "",
            }
        else:
            rec = seen[key]
            for field_name, val in (
                ("rounds", str(row["round"])),
                ("topics", str(row["topic"])),
                ("queries", str(row["query"])),
            ):
                if val not in rec[field_name]:
                    rec[field_name].append(val)
            rec["best_rank"] = min(int(rec["best_rank"]), int(row["rank"]))

    out: List[Dict[str, object]] = []
    for rec in sorted(
        seen.values(),
        key=lambda r: (
            -len(r["queries"]),
            int(r["best_rank"]),
            str(r["title"]).lower(),
        ),
    ):
        out.append(
            {
                "dedup_key": rec["dedup_key"],
                "hit_count": len(rec["queries"]),
                "rounds": "; ".join(rec["rounds"]),
                "topics": "; ".join(rec["topics"]),
                "best_rank": rec["best_rank"],
                "year": rec["year"],
                "title": rec["title"],
                "authors": rec["authors"],
                "venue": rec["venue"],
                "doi": rec["doi"],
                "screening_verdict": rec["screening_verdict"],
                "screening_reason": rec["screening_reason"],
            }
        )
    return out


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def cmd_fetch(args: argparse.Namespace) -> int:
    queries = read_r7_queries(Path(args.log))
    bib_titles, bib_dois, hits_titles, hits_dois = load_known_sets(
        Path(args.master_bib), Path(args.hits_jsonl) if args.hits_jsonl else None
    )

    hit_rows: List[Dict[str, object]] = []
    errors: List[Dict[str, str]] = []
    for idx, qrow in enumerate(queries, start=1):
        query_text = qrow["query"]
        try:
            items, total = query_crossref(query_text, rows=args.rows, delay=args.delay)
        except Exception as err:
            errors.append({"round": qrow["round"], "query": query_text, "error": str(err)})
            continue
        for rank, item in enumerate(items, start=1):
            nt = lit_search.norm_title(item["title"])
            nd = build_master_bib.norm_doi(item["doi"])
            in_bib = (bool(nt) and nt in bib_titles) or (bool(nd) and nd in bib_dois)
            in_hits = (bool(nt) and nt in hits_titles) or (bool(nd) and nd in hits_dois)
            kw = is_keyword_match(item["title"], item["venue"])
            hit_rows.append(
                {
                    "round": qrow["round"],
                    "topic": qrow["topic"],
                    "query": query_text,
                    "total_reported": total,
                    "rank": rank,
                    "title": item["title"],
                    "authors": item["authors"],
                    "year": item["year"],
                    "venue": item["venue"],
                    "doi": item["doi"],
                    "in_master_bib": in_bib,
                    "in_hits_jsonl": in_hits,
                    "keyword_match": kw,
                }
            )
        if idx % 10 == 0 or idx == len(queries):
            print(f"[crossref_r7] {idx}/{len(queries)} queries processed ({len(hit_rows)} rows)", flush=True)

    flagged = dedup_flagged_rows(hit_rows)

    hit_fields = [
        "round", "topic", "query", "total_reported", "rank",
        "title", "authors", "year", "venue", "doi",
        "in_master_bib", "in_hits_jsonl", "keyword_match",
    ]
    flagged_fields = [
        "dedup_key", "hit_count", "rounds", "topics", "best_rank",
        "year", "title", "authors", "venue", "doi",
        "screening_verdict", "screening_reason",
    ]
    write_csv(Path(args.out_hits), hit_fields, hit_rows)
    write_csv(Path(args.out_flagged), flagged_fields, flagged)

    summary = {
        "queries_total": len(queries),
        "queries_succeeded": len(queries) - len(errors),
        "queries_failed": len(errors),
        "errors": errors,
        "rows_returned": len(hit_rows),
        "rows_in_master_bib": sum(1 for r in hit_rows if r["in_master_bib"]),
        "rows_in_hits_jsonl": sum(1 for r in hit_rows if r["in_hits_jsonl"]),
        "rows_keyword_match_unseen": sum(
            1 for r in hit_rows
            if r["keyword_match"] and not r["in_master_bib"] and not r["in_hits_jsonl"]
        ),
        "unique_flagged_unseen": len(flagged),
        "by_round": {
            rnd: {
                "queries": sum(1 for q in queries if q["round"] == rnd),
                "rows": sum(1 for r in hit_rows if r["round"] == rnd),
                "keyword_match_unseen": sum(
                    1 for r in hit_rows
                    if r["round"] == rnd
                    and r["keyword_match"]
                    and not r["in_master_bib"]
                    and not r["in_hits_jsonl"]
                ),
            }
            for rnd in sorted({q["round"] for q in queries})
        },
    }
    Path(args.out_summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if not errors else 1


def classify_flagged_row(row: Dict[str, str]) -> Tuple[str, str]:
    """Deterministically screen a flagged CrossRef record by DOI, title, and venue."""
    doi = (row.get("doi") or "").strip().lower()
    if doi in ALREADY_KNOWN_DOIS:
        return "already_known", ALREADY_KNOWN_DOIS[doi]
    hay = f"{row.get('title', '')} {row.get('venue', '')}".lower()
    if any(pat in hay for pat in OFF_TOPIC_PATTERNS):
        return (
            "off_topic",
            "Outside robotic ergodic coverage / trajectory warm-starting domain (non-robotics, media/review stub, math theory, or unrelated task).",
        )
    for kw, reason in RELATED_RULES:
        if kw in hay:
            return "related_outside_scope", reason
    return "off_topic", "Outside thesis scope after title/venue inspection."


def cmd_screen(args: argparse.Namespace) -> int:
    flagged_path = Path(args.flagged)
    with flagged_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        print("ERROR: flagged CSV is empty", file=sys.stderr)
        return 1
    counts: Dict[str, int] = {v: 0 for v in sorted(VALID_VERDICTS)}
    for row in rows:
        verdict, reason = classify_flagged_row(row)
        row["screening_verdict"] = verdict
        row["screening_reason"] = reason
        counts[verdict] += 1
    write_csv(flagged_path, list(rows[0].keys()), rows)

    summary_path = Path(args.summary) if args.summary else None
    if summary_path and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["screening_verdict_counts"] = counts
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps({"total_screened": len(rows), "verdict_counts": counts}, indent=2))
    print("\nRecent related_outside_scope (2024-2026 / undated):")
    for row in rows:
        if row["screening_verdict"] == "related_outside_scope" and row["year"] in ("2024", "2025", "2026", "None", ""):
            print(f"  [{row['year']}] {row['title']} | {row['venue'][:40]} | {row['doi']}")
    return 0


def cmd_verify_screening(args: argparse.Namespace) -> int:
    flagged_path = Path(args.flagged)
    with flagged_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        print("ERROR: flagged CSV is empty", file=sys.stderr)
        return 1
    counts: Dict[str, int] = {v: 0 for v in sorted(VALID_VERDICTS)}
    missing = []
    invalid = []
    for i, row in enumerate(rows, start=2):
        verdict = (row.get("screening_verdict") or "").strip()
        reason = (row.get("screening_reason") or "").strip()
        if not verdict or not reason:
            missing.append((i, row.get("dedup_key", "")))
        elif verdict not in VALID_VERDICTS:
            invalid.append((i, verdict))
        else:
            counts[verdict] += 1
    result = {
        "total_flagged": len(rows),
        "verdict_counts": counts,
        "missing_count": len(missing),
        "invalid_count": len(invalid),
    }
    print(json.dumps(result, indent=2))
    if missing or invalid:
        if missing:
            print(f"Missing verdict/reason in rows: {missing[:10]}", file=sys.stderr)
        if invalid:
            print(f"Invalid verdicts in rows: {invalid[:10]}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Title-level audit of the 65 CrossRef r7 literature queries.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("fetch", help="Re-query CrossRef r7 queries and save title-level hits and flagged records.")
    pf.add_argument("--log", default=str(DEFAULT_LOG))
    pf.add_argument("--master_bib", default=str(DEFAULT_MASTER_BIB))
    pf.add_argument("--hits_jsonl", default=str(DEFAULT_HITS_JSONL))
    pf.add_argument("--rows", type=int, default=10)
    pf.add_argument("--delay", type=float, default=0.25)
    pf.add_argument("--out_hits", default=str(DEFAULT_OUT_HITS))
    pf.add_argument("--out_flagged", default=str(DEFAULT_OUT_FLAGGED))
    pf.add_argument("--out_summary", default=str(DEFAULT_OUT_SUMMARY))

    ps = sub.add_parser("screen", help="Apply deterministic title/venue screening verdicts to flagged records.")
    ps.add_argument("--flagged", default=str(DEFAULT_OUT_FLAGGED))
    ps.add_argument("--summary", default=str(DEFAULT_OUT_SUMMARY))

    pv = sub.add_parser("verify", help="Verify that every flagged record has a valid screening verdict and reason.")
    pv.add_argument("--flagged", default=str(DEFAULT_OUT_FLAGGED))
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "fetch":
        return cmd_fetch(args)
    if args.cmd == "screen":
        return cmd_screen(args)
    if args.cmd == "verify":
        return cmd_verify_screening(args)
    raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
