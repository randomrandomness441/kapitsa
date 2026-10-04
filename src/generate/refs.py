"""
refs.py — mine a Wikipedia article's CITATIONS for the source we actually want.

Tier 1/1.5 find a Wikipedia article; often it is too shallow to carry the funda's
hook (Queen Victoria's page will not explain how Cubbon Park got named). But the
article CITES its sources, and those citations are precisely the off-Wikipedia
material — news pieces, blogs, books — that a quizmaster reads.

So Wikipedia stops being the destination and becomes an index of the deeper web.
Free, keyless, no search API.

A page can carry 200+ external links, and fetching them all would be absurd, so
they are RANKED before anything is fetched: score each URL by how many of the
question's distinctive clue terms appear in its path/slug, drop known-junk hosts
(archive stubs, DOI resolvers, ISBN lookups, the Wayback rewriter), and open only
the top few.

Usage (repo root):
    python3 -m src.generate.refs --pilot 12     # try on the weakest rows
    python3 -m src.generate.refs --pilot 12 --hard-only
"""

import argparse
import json
import re
import sqlite3
import urllib.parse
import urllib.request

from src.generate.store import BANK_DB, SOURCES_DB, get_conn, save
from src.generate.tier1 import (COVERAGE_OK, GROUNDING_OK, MODEL, _api,
                                _frac_present, _terms, coverage_terms, write_context)
from src.generate.tier2 import fetch, page_text, MIN_PAGE

# Hosts that appear in citations but never carry article prose.
JUNK_HOSTS = ("doi.org", "worldcat.org", "isbnsearch", "books.google", "jstor.org",
              "archive.org/details", "web.archive.org/web/*/http", "ghostarchive.org",
              "wikidata.org", "commons.wikimedia", "openlibrary.org", "semanticscholar",
              "ncbi.nlm.nih.gov", "pubmed", "arxiv.org", "researchgate")
TOP_N = 6          # citations actually fetched per record


def external_links(title: str) -> list[str]:
    """All external URLs cited by an article (paged; some articles have hundreds)."""
    out, cont = [], {}
    for _ in range(4):
        r = _api(action="query", prop="extlinks", titles=title, ellimit=500, **cont)
        for page in r.get("query", {}).get("pages", {}).values():
            out += [e.get("*", "") for e in page.get("extlinks", [])]
        if "continue" not in r:
            break
        cont = r["continue"]
    return [u for u in out if u.startswith("http")]


def rank_links(urls: list[str], clue_terms: list[str]) -> list[tuple[float, str]]:
    """Score each citation by clue-term presence in its slug. No fetching yet —
    this is the whole point: 200 links become a handful before any network cost.

    Scoring single WORDS was useless on long articles: 3 Idiots cites 442
    sources and half of them incidentally contained one common word, so 245
    scored as 'relevant' and picking 4 of those was close to random. Whole
    PHRASES are what discriminate — a URL containing 'ramesh-sippy' is about
    Ramesh Sippy; one containing 'india' is about nothing in particular."""
    phrases = [t.lower() for t in clue_terms if len(t) > 4]
    if not phrases:
        return []
    scored = []
    for u in dict.fromkeys(urls):
        if any(j in u for j in JUNK_HOSTS):
            continue
        slug = re.sub(r"[^a-z0-9]+", " ", urllib.parse.unquote(u).lower())
        # a multiword phrase hit is worth far more than a lone token
        score = 0.0
        for p in phrases:
            if p in slug:
                score += 2.0 if " " in p else 1.0
        if score >= 1.0:                      # any real match; ranking does the rest
            scored.append((score, u))
    scored.sort(reverse=True)
    return scored


def pilot(n: int = 12, hard_only: bool = False, offset: int = 0) -> None:
    conn = get_conn()
    sql = ("SELECT question_id, question_text, answer, composite_key, context, "
           "coverage, source_title FROM seeds "
           "WHERE tier IN (1, 15) AND source_title IS NOT NULL "
           "AND coverage IS NOT NULL AND coverage < 0.45 ORDER BY coverage")
    rows = conn.execute(sql).fetchall()
    conn.close()

    if hard_only:
        bank = sqlite3.connect(BANK_DB)
        hard = {r[0] for r in bank.execute(
            "SELECT question_id FROM measurements WHERE difficulty = 'hard'")}
        bank.close()
        rows = [r for r in rows if r[0] in hard]

    if offset:
        rows = rows[offset:]
    rows = rows[:n]
    if not rows:
        print("No candidate rows.")
        return
    print(f"Pilot: mining citations for {len(rows)} weak record(s)"
          f"{' (hard only)' if hard_only else ''}\n", flush=True)

    improved = tried = 0
    conn = get_conn()
    for qid, qtext, answer, ck, old_ctx, old_cov, title in rows:
        tried += 1
        cterms = coverage_terms(qtext, answer)
        try:
            links = external_links(title)
        except Exception as e:
            print(f"  #{qid} extlinks failed ({type(e).__name__})", flush=True)
            continue
        ranked = rank_links(links, cterms)
        print(f"  #{qid} [{title[:34]}] cov={old_cov:.2f}  "
              f"{len(links)} citations -> {len(ranked)} relevant", flush=True)
        if not ranked:
            continue

        best = None
        for score, url in ranked[:TOP_N]:
            raw, eff = fetch(url)
            text = page_text(raw)
            if len(text) < MIN_PAGE:
                continue
            cov = _frac_present(cterms, text)
            if cov > (best[0] if best else old_cov):
                best = (cov, text, eff)
        if not best:
            print(f"        no citation beat the article", flush=True)
            continue

        cov, text, eff = best
        try:
            ctx = write_context(text, answer)
        except Exception:
            continue
        if not ctx:
            continue
        g = _frac_present(_terms(ctx), text)
        save(qid, answer, ck, ctx, eff, qtext, tier=3, model=MODEL,
             grounding=g, coverage=cov, source_title=urllib.parse.urlparse(eff).netloc,
             conn=conn)
        improved += 1
        print(f"        UPGRADED {old_cov:.2f} -> {cov:.2f} via {urllib.parse.urlparse(eff).netloc}",
              flush=True)
    conn.close()
    print(f"\nPILOT RESULT: {improved}/{tried} records improved by mining citations.")


def main():
    p = argparse.ArgumentParser(description="Mine Wikipedia citations for better sources.")
    p.add_argument("--pilot", type=int, default=12, help="how many weak records to try")
    p.add_argument("--offset", type=int, default=0,
                   help="skip N rows — use a fresh sample, not the tuning set")
    p.add_argument("--hard-only", action="store_true",
                   help="restrict to questions the bank marks difficulty=hard")
    a = p.parse_args()
    pilot(a.pilot, a.hard_only, a.offset)


if __name__ == "__main__":
    main()
