"""De-duplicate lit_search.py hits, flag known papers and compare hit lists (W3-A2).

  list     print or write unique candidates, optionally filtered by round and regex
  overlap  compare two sets of selected papers (arXiv IDs or titles)
  bib      write BibTeX entries from API metadata
  merge    union of several .bib files without duplicates
"""
import argparse
import csv
import json
import re
from pathlib import Path

from lit_search import norm_title

ARXIV = re.compile(r"(?<![\d.])(\d{4}\.\d{4,5})(?!\d)")


def load_hits(path):
    """Merge hits with the same normalised title; earlier rounds win."""
    merged = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            hit = json.loads(line)
            key = norm_title(hit["title"])
            if len(key) < 8:
                continue
            old = merged.setdefault(key, {**hit, "found": []})
            for field in ("arxiv", "doi", "abstract", "venue"):
                if not old.get(field) and hit.get(field):
                    old[field] = hit[field]
            tag = f"{hit['round']}:{hit['source']}:{hit['kind']}"
            old["found"].append(tag)
    return merged


def known_index(paths):
    """Normalised full text plus arXiv IDs of the documents that count as known."""
    text = "\n".join(Path(p).read_text(encoding="utf-8") for p in paths)
    text = re.sub(r"[{}\\]", "", text)
    return " " + norm_title(text) + " ", set(ARXIV.findall(text))


def is_known(hit, index):
    text, ids = index
    return hit.get("arxiv") in ids or f" {norm_title(hit['title'])} " in text


def cmd_list(args):
    hits = load_hits(args.hits)
    index = known_index(args.known) if args.known else ("", set())
    include = re.compile(args.include, re.I) if args.include else None
    exclude = re.compile(args.exclude, re.I) if args.exclude else None
    seen_before = set()
    if args.only_new_in:
        for key, hit in hits.items():
            if not any(t.startswith(args.only_new_in + ":") for t in hit["found"][:1]):
                seen_before.add(key)
    rows = []
    for key, hit in hits.items():
        text = hit["title"] + (" " + hit.get("abstract", "") if args.abstracts else "")
        if key in seen_before or int(hit.get("year") or 0) < args.min_year:
            continue
        if include and not include.search(text) or exclude and exclude.search(hit["title"]):
            continue
        hit["known"] = is_known(hit, index)
        if hit["known"] and args.hide_known:
            continue
        rows.append(hit)
    rows.sort(key=lambda h: (-int(h.get("year") or 0), h["title"]))
    for hit in rows:
        first = (hit["authors"] or ["?"])[0].split()[-1:] or ["?"]
        print(f"{hit['year']}|{first[0]}|{hit['title'][:110]}|{hit.get('arxiv') or hit.get('doi', '')[:40]}"
              f"|x{len(set(hit['found']))}{'|KNOWN' if hit['known'] else ''}")
    print(f"{len(rows)} listed of {len(hits)} unique titles")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["year", "title", "authors", "arxiv", "doi", "venue", "known", "found_by"])
            for h in rows:
                writer.writerow([h["year"], h["title"], "; ".join(h["authors"]), h.get("arxiv", ""),
                                 h.get("doi", ""), h.get("venue", ""), h["known"],
                                 " ".join(sorted(set(h["found"])))])


def paper_keys(path):
    """Return {key: label} of papers in a .bib file; arXiv ID preferred, else title."""
    out = {}
    for entry in re.split(r"\n(?=@)", Path(path).read_text(encoding="utf-8")):
        title = re.search(r"\btitle\s*=\s*\{(.*?)\},?\s*\n", entry, re.S)
        if not entry.startswith("@") or not title:
            continue
        eprint = re.search(r"eprint\s*=\s*\{(\d{4}\.\d{4,5})\}", entry)
        clean = " ".join(re.sub(r"[{}\\]", "", title.group(1)).split())
        out[eprint.group(1) if eprint else norm_title(clean)] = clean
    return out


def cmd_overlap(args):
    first, second = paper_keys(args.first), paper_keys(args.second)
    titles_first = {norm_title(t): k for k, t in first.items()}
    both = {k for k in second if k in first or norm_title(second[k]) in titles_first}
    union = len(first) + len(second) - len(both)
    print(f"first {len(first)}, second {len(second)}, both {len(both)}, union {union}, "
          f"Jaccard {len(both) / max(union, 1):.2f}")
    if both:
        print(f"Chapman estimate of the population: "
              f"{(len(first) + 1) * (len(second) + 1) / (len(both) + 1) - 1:.0f}")
    both_first = {k for k in first if k in second or norm_title(first[k]) in
                  {norm_title(t) for t in second.values()}}
    for label, keys, names in (("BOTH", both, second), ("ONLY FIRST", set(first) - both_first, first),
                               ("ONLY SECOND", set(second) - both, second)):
        print(f"--- {label} ({len(keys)})")
        for key in sorted(keys):
            print(f"{key} | {names[key]}")


def bib_escape(text):
    return re.sub(r"(?<!\\)([&%_#])", r"\\\1", " ".join(text.split()))


def bib_entry(hit, checked):
    """One BibTeX entry built only from API metadata, never typed by hand."""
    surname = norm_title((hit["authors"] or ["anon"])[0].split()[-1]).replace(" ", "")
    words = [w for w in norm_title(hit["title"]).split() if len(w) > 3]
    lines = [f"@misc{{{surname}{hit['year']}{words[0] if words else 'x'},",
             f"  author = {{{' and '.join(bib_escape(a) for a in hit['authors'])}}},",
             f"  title  = {{{{{bib_escape(hit['title'])}}}}},",
             f"  year   = {{{hit['year']}}},"]
    if hit.get("arxiv"):
        lines += [f"  eprint = {{{hit['arxiv']}}},", "  archivePrefix = {arXiv},",
                  f"  url    = {{https://arxiv.org/abs/{hit['arxiv']}}},"]
        found = hit.get("found")  # only search hits carry it; verified records come from the arXiv API
        from_arxiv = not found or any(":arxiv:" in tag for tag in found)
        source = "arXiv API" if from_arxiv else "OpenAlex/Semantic Scholar record"
    else:
        lines += [f"  doi    = {{{hit['doi']}}},", f"  url    = {{https://doi.org/{hit['doi']}}},"] if hit.get("doi") else []
        source = "OpenAlex/Semantic Scholar record"
    venue = bib_escape(hit.get("venue") or "")[:160]
    note = (f"{source} checked {checked}; full text unread" + (f"; source states: {venue}" if venue else ""))
    return "\n".join(lines + [f"  note   = {{{note}}}", "}"])


def cmd_bib(args):
    hits = json.loads(Path(args.verified).read_text(encoding="utf-8"))
    extra = load_hits(args.hits)
    for prefix in Path(args.titles).read_text(encoding="utf-8").splitlines() if args.titles else []:
        key = norm_title(prefix)
        match = [h for k, h in extra.items() if key and k.startswith(key)]
        if key and len(match) != 1:
            raise SystemExit(f"{len(match)} matches for title prefix: {prefix}")
        hits += match
    used, entries = {}, []
    for hit in sorted(hits, key=lambda h: (h["authors"][0].split()[-1].lower(), h["year"])):
        text = bib_entry(hit, args.checked)
        key = text[6:text.index(",")]
        used[key] = used.get(key, 0) + 1
        entries.append(text.replace(key, key + "b" * (used[key] - 1), 1))
    Path(args.out).write_text("\n\n".join(entries) + "\n", encoding="utf-8")
    print(f"{len(entries)} entries written to {args.out}")


def bib_records(path):
    """Return {arXiv ID or normalised title: BibTeX text}."""
    out = {}
    for entry in re.split(r"\n(?=@)", Path(path).read_text(encoding="utf-8")):
        title = re.search(r"\btitle\s*=\s*\{(.*?)\},?\s*\n", entry, re.S)
        if not entry.startswith("@") or not title:
            continue
        eprint = re.search(r"eprint\s*=\s*\{(\d{4}\.\d{4,5})\}", entry)
        end = entry.rindex("\n}") + 2  # drop section comments after the entry
        out[eprint.group(1) if eprint else norm_title(re.sub(r"[{}\\]", "", title.group(1)))] = entry[:end]
    return out


def cmd_merge(args):
    """Union of .bib files; the first file wins, truncated author lists are completed from later files."""
    merged, used = {}, set()
    author = re.compile(r"(\bauthor\s*=\s*)\{(.*?)\}(?=,?\s*\n)", re.S)
    for path in args.inputs:
        for key, entry in bib_records(path).items():
            if key not in merged:
                merged[key] = entry
            elif "and others" in author.search(merged[key]).group(2):
                full = author.search(entry).group(2)
                merged[key] = author.sub(lambda m: f"{m.group(1)}{{{full}}}", merged[key], count=1)
    entries = []
    for entry in merged.values():
        key = re.match(r"@\w+\{([^,]+),", entry).group(1)
        new = key
        while new in used:
            new += "x"
        used.add(new)
        entries.append(entry.replace(key, new, 1))
    Path(args.out).write_text("\n\n".join(entries) + "\n", encoding="utf-8")
    print(f"{len(entries)} entries written to {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("list")
    p.add_argument("--hits", required=True)
    p.add_argument("--known", nargs="*", default=[])
    p.add_argument("--include", default="")
    p.add_argument("--exclude", default="")
    p.add_argument("--abstracts", action="store_true", help="match --include on abstracts too")
    p.add_argument("--min_year", type=int, default=0)
    p.add_argument("--hide_known", action="store_true")
    p.add_argument("--only_new_in", default="", help="only titles first seen in this round")
    p.add_argument("--csv", default="")
    p.set_defaults(func=cmd_list)
    p = sub.add_parser("overlap")
    p.add_argument("--first", required=True)
    p.add_argument("--second", required=True)
    p.set_defaults(func=cmd_overlap)
    p = sub.add_parser("bib")
    p.add_argument("--verified", required=True, help="JSON from lit_search.py verify")
    p.add_argument("--hits", required=True)
    p.add_argument("--titles", default="", help="text file with title prefixes of entries without arXiv ID")
    p.add_argument("--checked", required=True, help="date of the metadata check")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_bib)
    p = sub.add_parser("merge")
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_merge)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
