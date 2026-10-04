"""
tag.py — Tag questions in the table (qwen3:8b) and store tags for fetch.

Reads questions not yet tagged (no rows in question_tags), tags each with
src.llm.tagging (theme concepts + proper nouns named in the question), canonicalizes
surface variants, merges in the domain, and writes the result to question_tags — the
index behind "make a quiz on Mozart / Bangalore / cricket".

Only meaningful once the questions table is populated; run AFTER extraction (they
both write the DB, so don't run concurrently).

Usage (repo root):
    python3 -m src.measure.tag              # tag every untagged question
    python3 -m src.measure.tag --limit 50   # small run
"""

import argparse

from embedding import get_embedder
from src.llm.tagging import canonicalize_records, tag_batch
from src.measure.db import get_conn, set_tags

BATCH = 20   # DB-commit granularity (tag_batch itself is 1 LLM call per question)


def tag_from_db(limit: int | None = None) -> None:
    conn = get_conn()
    sql = ("SELECT id, question_text, answer FROM questions q "
           "WHERE NOT EXISTS (SELECT 1 FROM question_tags t WHERE t.question_id = q.id)")
    if limit:
        sql += f" LIMIT {int(limit)}"
    rows = conn.execute(sql).fetchall()
    if not rows:
        print("Nothing to tag — every question already has tags.")
        conn.close()
        return

    print(f"Tagging {len(rows)} question(s) via qwen3:8b...")
    embedder = get_embedder()
    for start in range(0, len(rows), BATCH):
        chunk = rows[start:start + BATCH]
        pairs = [(q, a) for _, q, a in chunk]
        recs = canonicalize_records(tag_batch(pairs), embedder)
        for (qid, _, _), rec in zip(chunk, recs):
            # merge domain into the tag set so domain filtering is a tag lookup too
            tags = list(dict.fromkeys((rec.get("tags") or []) + [rec.get("domain", "general")]))
            set_tags(conn, qid, tags)
        conn.commit()
        print(f"  {min(start + BATCH, len(rows))}/{len(rows)}")

    conn.close()
    print("Done. Fetch with db.questions_by_tags(conn, ['mozart', ...]).")


def main():
    parser = argparse.ArgumentParser(description="Tag questions into the question_tags fetch index.")
    parser.add_argument("--limit", type=int, default=None, help="cap rows (small run)")
    args = parser.parse_args()
    tag_from_db(args.limit)


if __name__ == "__main__":
    main()
