"""
tier2.py — the slice Wikipedia cannot reach.

Tier 1 resolved the answer to an article; tier 1.5 full-text-searched the
question's clue terms. What is left are fundas whose source lives off Wikipedia
entirely — scroll.in, cinemaazi, Medium, koimoi, club and company histories.
Finding those needs real web search, which is a session tool, so the URL is
supplied from outside. Everything after the URL is automated here.

    fetch(url) -> strip -> qwen3:8b writes context -> grounding/coverage -> save

Bot-blocked hosts (scroll.in returns 403 to any script) fall back to the
Internet Archive, which serves the same article to plain HTTP with no key.

Usage (repo root):
    python3 -m src.generate.tier2 --from-json /tmp/urls.json
    # urls.json: [{"id": 123, "url": "https://..."}, ...]
"""

import argparse
import html
import json
import re
import sqlite3
import time
import urllib.parse
import urllib.request

from src.generate.netutil import fetch_page
from src.generate.store import BANK_DB, MIN_Q_LEN, get_conn, save
from src.generate.tier1 import (COVERAGE_OK, GROUNDING_OK, MODEL, SYS,
                                _frac_present, _terms, coverage_terms, write_context)

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) FundaQuiz/1.0 (research)"}
MIN_PAGE = 500          # chars of extracted text; less means the fetch failed


def fetch(url: str) -> tuple[str, str]:
    """Kept as the module's public name; the work now lives in netutil so the
    timeout and total budget are defined once (see the RCA in that module)."""
    return fetch_page(url)


def page_text(raw: str) -> str:
    """Retained for callers holding raw HTML; netutil.fetch_page already
    returns extracted text."""
    from src.generate.netutil import strip_html
    return strip_html(raw)


def bank_rows(ids: list[int]) -> dict:
    bank = sqlite3.connect(BANK_DB)
    qmarks = ",".join("?" * len(ids))
    rows = bank.execute(f"""
        SELECT q.id, q.question_text, q.answer, t.composite_key
        FROM questions q
        JOIN question_types t ON t.question_id = q.id AND t.rank = 1
        WHERE q.id IN ({qmarks})""", ids).fetchall()
    bank.close()
    return {r[0]: r for r in rows}


def ingest(pairs: list[dict]) -> None:
    """pairs: [{"id": int, "url": str}]"""
    info = bank_rows([p["id"] for p in pairs])
    conn = get_conn()
    ok = weak = failed = 0
    for p in pairs:
        row = info.get(p["id"])
        if not row:
            print(f"  #{p['id']} not in bank — skipped", flush=True)
            continue
        qid, qtext, answer, ck = row
        text, eff = fetch(p["url"])
        if len(text) < MIN_PAGE:
            print(f"  #{qid} FETCH FAILED  {p['url'][:70]}", flush=True)
            failed += 1
            continue
        try:
            ctx = write_context(text, answer)
        except Exception as e:
            print(f"  #{qid} LLM FAILED {type(e).__name__}", flush=True)
            failed += 1
            continue
        grounding = _frac_present(_terms(ctx), text)
        cterms = coverage_terms(qtext, answer)
        coverage = _frac_present(cterms, text) if cterms else None
        save(qid, answer, ck, ctx, eff, qtext, tier=2, model=MODEL,
             grounding=grounding, coverage=coverage,
             source_title=urllib.parse.urlparse(eff).netloc, conn=conn)
        good = grounding >= GROUNDING_OK and (coverage is None or coverage >= COVERAGE_OK)
        ok += good
        weak += (not good)
        print(f"  #{qid} {'ok  ' if good else 'weak'} g={grounding:.2f} "
              f"c={'n/a' if coverage is None else format(coverage, '.2f')}  "
              f"{answer[:40]}", flush=True)
        time.sleep(0.3)
    conn.close()
    print(f"\ntier-2 batch: {ok} passed, {weak} weak, {failed} failed")


def main():
    p = argparse.ArgumentParser(description="Tier-2 ingest from supplied URLs.")
    p.add_argument("--from-json", required=True, metavar="PATH",
                   help='JSON file: [{"id": 123, "url": "https://..."}]')
    a = p.parse_args()
    ingest(json.load(open(a.from_json)))


if __name__ == "__main__":
    main()
