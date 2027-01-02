"""Documented literature search over public metadata APIs (W3-A2).

Sub-commands
  query   run a query file against arXiv, OpenAlex and/or Semantic Scholar
  chase   forward and backward citation chasing from seed arXiv IDs / DOIs
  verify  fetch title, authors, year and venue for a list of arXiv IDs

Every request is appended to ``search_log.csv`` and every hit to ``hits.jsonl``
in the output directory. Titles are normalised for de-duplication. No personal
data is sent: the User-Agent is generic.

Query file format (one per line): ``topic | phrase AND phrase ...``
Lines starting with # are ignored.
"""
import argparse
import csv
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

USER_AGENT = "literature-search-script/1.0"
ATOM = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
DELAY = {"arxiv": 3.1, "openalex": 0.3, "s2": 1.6}
S2_FIELDS = "title,year,venue,externalIds,authors"


def norm_title(title):
    """Lower-case ASCII title without punctuation, used as the de-dup key."""
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", title or "")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def parse_queries(text):
    """Return a list of (topic, [phrases]) from the query file format."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        topic, query = (part.strip() for part in line.split("|", 1))
        out.append((topic, [p.strip().strip('"') for p in query.split(" AND ")]))
    return out


def arxiv_expression(phrases):
    return " AND ".join(f'abs:"{p}"' if " " in p or "-" in p else f"abs:{p}" for p in phrases)


def parse_arxiv_feed(xml_text):
    hits = []
    for entry in ET.fromstring(xml_text).findall("a:entry", ATOM):
        link = entry.findtext("a:id", "", ATOM)
        if "/abs/" not in link:
            continue  # the API reports errors as entries
        comment = entry.findtext("x:comment", "", ATOM) or ""
        journal = entry.findtext("x:journal_ref", "", ATOM) or ""
        hits.append({
            "title": " ".join(entry.findtext("a:title", "", ATOM).split()),
            "authors": [a.findtext("a:name", "", ATOM) for a in entry.findall("a:author", ATOM)],
            "year": int(entry.findtext("a:published", "0000", ATOM)[:4]),
            "arxiv": re.sub(r"v\d+$", "", link.split("/abs/")[1]),
            "venue": " ".join((journal or comment).split()),
            "abstract": " ".join(entry.findtext("a:summary", "", ATOM).split()),
        })
    return hits


def openalex_hit(work):
    loc = work.get("primary_location") or {}
    source = (loc.get("source") or {}).get("display_name") or ""
    url = " ".join(str((x or {}).get("landing_page_url") or "") for x in work.get("locations") or [loc])
    match = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", url)
    index = work.get("abstract_inverted_index") or {}
    words = sorted((pos, word) for word, positions in index.items() for pos in positions)
    return {
        "title": work.get("title") or "",
        "authors": [a["author"].get("display_name") or "" for a in work.get("authorships", [])],
        "year": work.get("publication_year") or 0,
        "arxiv": match.group(1) if match else "",
        "doi": (work.get("doi") or "").replace("https://doi.org/", ""),
        "venue": source,
        "abstract": " ".join(w for _, w in words),
        "openalex": (work.get("id") or "").rsplit("/", 1)[-1],
    }


def s2_hit(paper):
    ids = paper.get("externalIds") or {}
    return {
        "title": paper.get("title") or "",
        "authors": [a.get("name") or "" for a in paper.get("authors") or []],
        "year": paper.get("year") or 0,
        "arxiv": ids.get("ArXiv", ""),
        "doi": ids.get("DOI", ""),
        "venue": paper.get("venue") or "",
        "abstract": "",
    }


class Client:
    def __init__(self, out_dir):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.last = {}

    def get(self, source, url, tries=4):
        """GET with per-source pacing and back-off; returns text or raises."""
        for attempt in range(tries):
            wait = DELAY[source] - (time.time() - self.last.get(source, 0))
            if wait > 0:
                time.sleep(wait)
            self.last[source] = time.time()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=40) as resp:
                    return resp.read().decode("utf-8")
            except urllib.error.HTTPError as err:
                if err.code not in (429, 500, 502, 503) or attempt == tries - 1:
                    raise
                time.sleep(6 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError):
                if attempt == tries - 1:
                    raise
                time.sleep(6 * (attempt + 1))

    def record(self, round_id, source, kind, topic, query, hits, total="", error=""):
        log = self.out / "search_log.csv"
        new = not log.exists()
        with log.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if new:
                writer.writerow(["time", "round", "source", "kind", "topic", "query",
                                 "returned", "total", "error"])
            writer.writerow([datetime.now().isoformat(timespec="seconds"), round_id, source,
                             kind, topic, query, len(hits), total, error])
        with (self.out / "hits.jsonl").open("a", encoding="utf-8") as handle:
            for hit in hits:
                handle.write(json.dumps({**hit, "round": round_id, "source": source, "kind": kind,
                                         "topic": topic, "query": query}, ensure_ascii=False) + "\n")
        print(f"[{source}] {kind} {topic}: {query[:80]} -> {len(hits)} / {total} {error}", flush=True)

    def arxiv(self, params):
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)
        text = self.get("arxiv", url)
        total = re.search(r"totalResults[^>]*>(\d+)<", text)
        return parse_arxiv_feed(text), total.group(1) if total else ""


def run_query(args):
    client = Client(args.out)
    for topic, phrases in parse_queries(Path(args.queries).read_text(encoding="utf-8")):
        for source in args.sources.split(","):
            query = " AND ".join(phrases)
            try:
                if source == "arxiv":
                    hits, total = client.arxiv({"search_query": arxiv_expression(phrases),
                                                "max_results": args.limit, "sortBy": "relevance"})
                elif source == "openalex":
                    expr = " AND ".join(f'"{p}"' for p in phrases)
                    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(
                        {"filter": f"title_and_abstract.search:{expr}", "per-page": args.limit})
                    data = json.loads(client.get("openalex", url))
                    hits, total = [openalex_hit(w) for w in data["results"]], data["meta"]["count"]
                else:
                    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(
                        {"query": " ".join(phrases), "limit": args.limit, "fields": S2_FIELDS})
                    data = json.loads(client.get("s2", url))
                    hits, total = [s2_hit(p) for p in data.get("data", [])], data.get("total", "")
                client.record(args.round, source, "query", topic, query, hits, total)
            except Exception as err:  # logged, the search goes on
                client.record(args.round, source, "query", topic, query, [], "", repr(err)[:160])


def run_chase(args):
    client = Client(args.out)
    for seed in args.seeds.split(","):
        ref = f"ARXIV:{seed}" if re.fullmatch(r"\d{4}\.\d{4,5}", seed) else f"DOI:{seed}"
        for kind, key in (("citations", "citingPaper"), ("references", "citedPaper")):
            url = (f"https://api.semanticscholar.org/graph/v1/paper/{urllib.parse.quote(ref)}/{kind}"
                   f"?limit=1000&fields={S2_FIELDS}")
            try:
                data = json.loads(client.get("s2", url, tries=6)).get("data") or []
                hits = [s2_hit(row[key]) for row in data if row.get(key)]
                client.record(args.round, "s2", kind, "chase", seed, hits, len(hits))
            except Exception as err:
                client.record(args.round, "s2", kind, "chase", seed, [], "", repr(err)[:160])


def run_verify(args):
    client = Client(args.out)
    ids = Path(args.ids).read_text(encoding="utf-8").split()
    found = []
    for start in range(0, len(ids), 50):
        hits, _ = client.arxiv({"id_list": ",".join(ids[start:start + 50]), "max_results": 50})
        found += hits
    (client.out / args.name).write_text(json.dumps(found, indent=1, ensure_ascii=False), encoding="utf-8")
    missing = sorted(set(ids) - {h["arxiv"] for h in found})
    print(f"verified {len(found)} of {len(ids)}; missing: {missing}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("query")
    p.add_argument("--queries", required=True)
    p.add_argument("--sources", default="arxiv,openalex")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--round", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_query)
    p = sub.add_parser("chase")
    p.add_argument("--seeds", required=True, help="comma-separated arXiv IDs or DOIs")
    p.add_argument("--round", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_chase)
    p = sub.add_parser("verify")
    p.add_argument("--ids", required=True, help="text file with arXiv IDs")
    p.add_argument("--name", default="verified.json")
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_verify)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
