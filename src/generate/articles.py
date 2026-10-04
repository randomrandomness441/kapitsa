"""
articles.py — cache the cleaned source text behind every seed's URL.

WHY, given we deliberately did NOT store page text earlier: the reference store
only needed a URL, but Stage A of the generator ("read a long article, find the
hook") needs the article itself as its INPUT half. Re-fetching on every training
experiment would mean paying link rot repeatedly, and pages we can reach today
will not all be reachable later — tribune.pk and telegraph.co.uk already fail.

Extraction is netutil.fetch_page (justext primary, trafilatura fallback), which
strips nav, ads, cookie banners, related-story rails and comments. Measured on 11
corpus pages, justext keeps the funda's hook as well as the alternatives (60% vs
62%) for 26% fewer tokens. Storing raw HTML would be ~10x larger and every
consumer would have to redo the extraction.

Chunking is delegated to netutil.chunks_for_window — deliberately NOT
reimplemented here. It splits only when an article does not fit the window (83%
of them do fit, median 1,160 tokens), and it counts REAL tokens rather than
characters, because chars-per-token swings 2.99-4.51 on this corpus.

RCA — 34% FETCH FAILURE ON THE FIRST FULL RUN (2026-07-28)
----------------------------------------------------------
Symptom: 506 of 1,498 URLs returned empty, including Wikipedia pages that had
been fetched successfully hours earlier by the same codebase.

Immediate cause — TWO factors, neither sufficient alone:

  1. The downloader was swapped out by accident. netutil had a single function
     `_trafilatura(url, timeout)` that did BOTH download and extract. On deciding
     justext was the better EXTRACTOR, the whole function was replaced — which
     silently discarded trafilatura's DOWNLOADER, whose retry logic and
     browser-like headers were doing real work. Plain urllib replaced it: one
     attempt, no retry, minimal headers.

  2. Concurrency was set without looking at the host distribution. Six workers
     read as harmless ("network-bound, widening is safe"), but ~54% of this
     corpus is Wikipedia — so six workers meant six simultaneous requests to ONE
     host, not six spread across six. Wikipedia rate-limited us into empty
     responses, which look identical to a dead link.

Why the tests missed it: the extractor comparison ran 11 pages SEQUENTIALLY, and
the smoke test ran 12 URLs — too few and too slow to trigger rate limiting. More
to the point, the benchmark measured extraction QUALITY, which is what was
deliberately changed. Nothing measured fetch SUCCESS, which is what changed by
accident.

Systemic cause: one function owned two responsibilities, and its name and
signature hid that. `_trafilatura(url) -> str` gives no hint it performs I/O and
parsing. Had the boundary been `download(url) -> bytes` and `extract(html) ->
str`, swapping the extractor could not have touched the fetcher. Same class of
failure as the timeout RCA in netutil: no single place owned the concern, so
changing one thing silently changed another.

Third bug, found while fixing: `pending_urls` skipped every URL already present
in `articles` — including FAILED ones. A transient rate-limit would have become
permanent, and the 506 would never have been retried even after the cause was
fixed. Failures are now retried; only successes are skipped.

Fixes: download and extraction split (netutil._download / _extract_best),
workers 6 -> 2 with a politeness pause, failures retryable.

Usage (repo root):
    python3 -m src.generate.articles --fetch          # cache all article text
    python3 -m src.generate.articles --fetch --limit 50
    python3 -m src.generate.articles --stats
"""

import argparse
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

from src.generate.netutil import chunks_for_window, fetch_page, looks_like_prose, n_tokens
from src.generate.store import SOURCES_DB, get_conn

# 6 workers rate-limited Wikipedia into empty responses (34% failure). Most
# URLs in this corpus are one of a handful of hosts, so concurrency here is
# concentrated, not spread — keep it low and add a pause.
FETCH_WORKERS = 4        # safe now that Wikipedia (78% of URLs) uses its API
FETCH_PAUSE = 0.25       # per-request politeness
MIN_TEXT = 600           # shorter than this is a stub, not an article

_SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    url         TEXT PRIMARY KEY,
    text        TEXT NOT NULL,
    n_chars     INTEGER,
    fetched_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    status      TEXT               -- 'ok' | 'failed' | 'not_prose'
);
CREATE INDEX IF NOT EXISTS idx_articles_status ON articles(status);
"""


def get_articles_conn():
    conn = get_conn()                 # same file, same busy_timeout
    conn.executescript(_SCHEMA)
    conn.commit()
    return conn


def chunk_text(text: str) -> list[str]:
    """Article -> chunks. Thin alias; the logic lives in netutil so there is
    exactly one chunking implementation in the package."""
    return chunks_for_window(text)


def pending_urls(limit: int | None = None) -> list[str]:
    conn = get_articles_conn()
    # only skip SUCCESSES — failed rows must be retried, since a failure is
    # usually about the fetcher or rate limiting, not the URL
    have = {r[0] for r in conn.execute("SELECT url FROM articles WHERE status='ok'")}
    rows = conn.execute("SELECT urls, url FROM seeds").fetchall()
    conn.close()
    urls: list[str] = []
    for arr, single in rows:
        try:
            cand = json.loads(arr) if arr else []
        except Exception:
            cand = []
        if single:
            cand.append(single)
        for u in cand:
            if u and u.startswith("http") and u not in have and u not in urls:
                urls.append(u)
    return urls[:limit] if limit else urls


def fetch_all(limit: int | None = None) -> None:
    urls = pending_urls(limit)
    if not urls:
        print("Every seed URL already cached.")
        return
    print(f"Caching article text for {len(urls)} URL(s), {FETCH_WORKERS} workers...", flush=True)

    def one(u: str):
        time.sleep(FETCH_PAUSE)
        text, _ = fetch_page(u)
        if len(text) < MIN_TEXT:
            return u, "", "failed"
        if not looks_like_prose(text):
            return u, text, "not_prose"
        return u, text, "ok"

    conn = get_articles_conn()
    ok = failed = 0
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as ex:
        for i, (u, text, status) in enumerate(ex.map(one, urls), 1):
            conn.execute(
                "INSERT OR REPLACE INTO articles (url, text, n_chars, status) VALUES (?,?,?,?)",
                (u, text, len(text), status))
            ok += status == "ok"
            failed += status != "ok"
            if i % 50 == 0:
                conn.commit()
                print(f"  {i}/{len(urls)}  cached {ok}  failed {failed}", flush=True)
    conn.commit()
    conn.close()
    print(f"\nDONE. {ok} cached, {failed} failed (dead, paywalled or blocked).")


def stats() -> None:
    conn = get_articles_conn()
    rows = conn.execute("SELECT status, COUNT(*), SUM(n_chars) FROM articles GROUP BY status").fetchall()
    total = conn.execute("SELECT COUNT(*), SUM(n_chars) FROM articles WHERE status='ok'").fetchone()
    print("cached articles:")
    for st, n, chars in rows:
        print(f"   {st:10} {n:5}   {(chars or 0)/1e6:.1f} MB")
    if total[0]:
        texts = conn.execute("SELECT text FROM articles WHERE status='ok' LIMIT 200").fetchall()
        counts = [len(chunk_text(t[0])) for t in texts]
        toks = [n_tokens(t[0]) for t in texts]
        one = sum(1 for c in counts if c == 1)
        print(f"\n   avg {total[1]/total[0]:,.0f} chars/article, median {sorted(toks)[len(toks)//2]:,} tokens")
        print(f"   fit whole in one window: {one}/{len(counts)} ({one/len(counts):.0%})")
        print(f"   chunked: avg {sum(counts)/len(counts):.1f} chunks, max {max(counts)}")
    conn.close()


def main():
    p = argparse.ArgumentParser(description="Cache cleaned article text for Stage A.")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--stats", action="store_true")
    a = p.parse_args()
    if a.stats:
        stats()
    elif a.fetch:
        fetch_all(a.limit)
    else:
        p.error("give --fetch or --stats")


if __name__ == "__main__":
    main()
