"""
types.py — Label each question's CONSTRUCTION MECHANISM (the generator's knob).

The generator is trained on (Q_direct + answer + type + difficulty + domain) → Q.
`type` is what tells it *how* to hide the answer: the same fact becomes a
different question as a name-wordplay vs a connect vs a misleading-frame. Without
it the model collapses to one default style.

The vocabulary (tagging.TYPE_VOCAB) was DISCOVERED, not invented: 200 questions
were described free-text by the LLM, embedded, and clustered. Asking for specific
descriptions gave 107 clusters / 93 singletons (unusable); asking for coarse
families gave 7 covering 88% with none above 18% — enough examples per type to
train on.

Multi-label and ranked, like question_domains: a story that ends in an acronym
reveal is genuinely both origin-story and name-wordplay.

Usage (repo root):
    python3 -m src.measure.types              # label the queue
    python3 -m src.measure.types --limit 24   # small run (eyeball first)
    python3 -m src.measure.types --refresh    # re-label everything at this version
"""

import argparse
import time

from src.llm.tagging import TYPE_VERSION, classify_types_batch
from src.measure.db import get_conn, set_types

LLM_BATCH  = 8    # questions per call — types need more reasoning than domains
THROTTLE_S = 1    # z.ai has no rate cap; small pause keeps it polite


def types_from_db(limit: int | None = None, refresh: bool = False) -> None:
    conn = get_conn()
    sql = ("SELECT id, question_text, answer FROM questions "
           "WHERE (valid IS NULL OR valid = 1) AND (label IS NULL OR label != 'trivia')")
    if not refresh:
        sql += " AND (types_version IS NULL OR types_version < ?)"
        rows = conn.execute(sql, (TYPE_VERSION,)).fetchall()
    else:
        rows = conn.execute(sql).fetchall()
    if limit:
        rows = rows[:limit]
    if not rows:
        print(f"Nothing to label — every question is at type vocab {TYPE_VERSION}.")
        conn.close()
        return

    print(f"Labelling {len(rows)} question(s) with construction mechanism "
          f"(vocab {TYPE_VERSION})...")
    n_fail = 0
    for start in range(0, len(rows), LLM_BATCH):
        chunk = rows[start:start + LLM_BATCH]
        if start:
            time.sleep(THROTTLE_S)
        # classify first, write after — never hold a write lock across API calls
        results = classify_types_batch([(q, a) for _, q, a in chunk])
        # A single question can poison a whole batch — z.ai returns HTTP 400 on
        # politically moderated content, and one such row nulled all 8 of its
        # batch-mates. Retry the failures individually so one bad apple costs
        # one question, not the chunk.
        if any(r is None for r in results) and len(chunk) > 1:
            for i, (_, q, a) in enumerate(chunk):
                if results[i] is None:
                    results[i] = classify_types_batch([(q, a)])[0]
        good = [(qid, ts) for (qid, _, _), ts in zip(chunk, results) if ts]
        n_fail += len(chunk) - len(good)
        for qid, ts in good:
            set_types(conn, qid, ts, TYPE_VERSION)
        conn.commit()
        print(f"  {min(start + LLM_BATCH, len(rows))}/{len(rows)}")

    dist = conn.execute(
        "SELECT type, COUNT(*) FROM question_types WHERE rank = 1 "
        "GROUP BY type ORDER BY COUNT(*) DESC").fetchall()
    conn.close()
    print(f"Done ({n_fail} failures). Primary-type distribution:")
    for t, c in dist:
        print(f"    {t:18} {c}")


def main():
    parser = argparse.ArgumentParser(description="Label question construction mechanisms.")
    parser.add_argument("--limit", type=int, default=None, help="cap rows (small run)")
    parser.add_argument("--refresh", action="store_true", help="re-label already-labelled rows")
    args = parser.parse_args()
    types_from_db(args.limit, refresh=args.refresh)


if __name__ == "__main__":
    main()
