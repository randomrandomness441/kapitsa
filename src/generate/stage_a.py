"""
stage_a.py — locate each known hook inside its article, and check for position bias.

Stage A of the generator is: read a long article, find the funda-worthy fact.
Before training anything, one question has to be answered, because a bad answer
invalidates the design:

    WHERE in the article does the hook actually live?

If hooks cluster in the opening paragraphs, a model can learn "summarise the
lede" and score well on every metric while having learned nothing about finding
hooks. It would then fail on exactly the articles that matter — the ones where
the interesting detail is buried.

The measurement needs no LLM. Each seed already stores the hook (`context`,
written by qwen3 while it could see the answer) and the article it came from, so
locating the context's distinctive terms inside the article gives the position
directly.

Usage (repo root):
    python3 -m src.generate.stage_a --position     # measure position bias
    python3 -m src.generate.stage_a --position --by-type
"""

import argparse
import json
import re
import sqlite3
import statistics
from collections import Counter, defaultdict

from src.generate.netutil import chunks_for_window, n_tokens
from src.generate.store import get_conn
from src.generate.tier1 import _terms

MIN_TERMS = 3          # fewer than this and a position estimate is noise


def hook_position(article: str, context: str) -> float | None:
    """Where in the article the hook sits, as a fraction 0.0 (start) - 1.0 (end).

    Measured by DENSITY, not by first occurrence. A first attempt used
    str.find() per term and reported 87% of hooks in the opening 30% — but that
    was an artifact: an entity is named in the lede AND again where the story is
    told, and find() always returns the lede. Every term was front-biased before
    any averaging.

    So instead: slide a window over the article, count how many distinct context
    terms fall inside it, and return the centre of the densest window. That
    finds where the hook is DISCUSSED rather than where its subject is first
    mentioned."""
    terms = [t.lower() for t in _terms(context) if len(t) > 3]
    if len(terms) < MIN_TERMS or not article:
        return None
    low = article.lower()

    # all occurrences of every term, not just the first
    hits: list[tuple[int, str]] = []
    for t in set(terms):
        start = low.find(t)
        while start >= 0:
            hits.append((start, t))
            start = low.find(t, start + 1)
    if len({t for _, t in hits}) < MIN_TERMS:
        return None

    hits.sort()
    win = max(800, len(article) // 10)          # ~a tenth of the article
    best_count, best_centre = 0, hits[0][0]
    for i, (pos, _) in enumerate(hits):
        inside = {t for p, t in hits[i:] if p < pos + win}
        if len(inside) > best_count:
            best_count = len(inside)
            span = [p for p, _ in hits[i:] if p < pos + win]
            best_centre = (span[0] + span[-1]) / 2 if span else pos
    return best_centre / max(1, len(article))


def measure(by_type: bool = False) -> None:
    conn = get_conn()
    rows = conn.execute("""
        SELECT s.question_id, s.composite_key, s.context, a.text
        FROM seeds s JOIN articles a ON a.url = s.url
        WHERE a.status = 'ok' AND s.grounding >= 0.6 AND LENGTH(a.text) > 2000
    """).fetchall()
    conn.close()
    if not rows:
        print("No usable (seed, article) pairs.")
        return

    positions, per_type = [], defaultdict(list)
    long_only = []
    for qid, ck, ctx, art in rows:
        p = hook_position(art, ctx)
        if p is None:
            continue
        positions.append(p)
        per_type[(ck or "?").split("+")[0]].append(p)
        if n_tokens(art) > 7000:          # articles that must be chunked
            long_only.append(p)

    n = len(positions)
    print(f"hook position within the article  (n={n} of {len(rows)} pairs)\n")
    deciles = Counter(min(9, int(p * 10)) for p in positions)
    for d in range(10):
        c = deciles.get(d, 0)
        bar = "#" * round(40 * c / max(1, max(deciles.values())))
        print(f"  {d*10:3}-{d*10+10:3}%  {c:4}  {bar}")

    print(f"\n  median position : {statistics.median(positions):.2f}")
    print(f"  mean position   : {statistics.mean(positions):.2f}")
    first_30 = sum(1 for p in positions if p < 0.30) / n
    print(f"  in first 30%    : {first_30:.0%}   "
          f"({'FRONT-LOADED — truncation would cheat' if first_30 > 0.55 else 'well spread'})")
    if long_only:
        f30 = sum(1 for p in long_only if p < 0.30) / len(long_only)
        print(f"\n  articles needing chunking (n={len(long_only)}): "
              f"{f30:.0%} in first 30%")

    if by_type:
        print("\n  by primary type:")
        for t, ps in sorted(per_type.items(), key=lambda kv: -len(kv[1])):
            if len(ps) >= 15:
                print(f"    {t:18} n={len(ps):4}  median {statistics.median(ps):.2f}")


def main():
    p = argparse.ArgumentParser(description="Stage A prep and diagnostics.")
    p.add_argument("--position", action="store_true", help="measure hook position bias")
    p.add_argument("--by-type", action="store_true")
    a = p.parse_args()
    if a.position:
        measure(a.by_type)
    else:
        p.error("give --position")


if __name__ == "__main__":
    main()
