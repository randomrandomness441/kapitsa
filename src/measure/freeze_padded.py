"""
freeze_padded.py — regenerate and pin the padded-trivia arm of the judge benchmark.

Known trivia, dressed in the prose of a funda. Each is a real recall question from
the bank with an inferential clue chain prepended by `enrich.generate_clues_batch`
— the same generator the enrichment-lift gate signal uses. The clues describe the
answer at length; they do not build a chain the solver can reason along. The
MECHANISM is untouched: you either know that Ricciardo won at Monaco or you don't.

WHY THIS SET EXISTS
The construction judge scored 92.3% where a rule counting characters scored 91.5%
on the same balanced set. Padding these questions from ~70 to ~350 characters
flipped its verdict from 4% constructed to 76% — proof it was reading length. Any
replacement judge must call them TRIVIA.

It is the FLOOR of the benchmark, and Major's extracted questions are the ceiling:

    50 padded trivia   long, prose-heavy, known trivia   must score LOW
    48 Major fundas    long, real fundas                 must score HIGH

Both arms are long on purpose. Length is held constant across them, so a judge
that separates them cannot be separating them by length — which is exactly the
control the old judge never had.

    python3 -m src.measure.freeze_padded
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from src.generate.store import BANK_DB
from src.llm.enrich import generate_clues_batch

BATCH = 10


def build(target: int, seed: int = 17) -> list[dict]:
    """-> [{qid, original, padded, answer}] — over-samples, since the leak guard
    in generate_clues_batch rejects any chain naming its own answer."""
    import random

    bank = sqlite3.connect(BANK_DB)
    rows = bank.execute(
        "SELECT id, question_text, answer FROM questions WHERE label='trivia' "
        "AND length(question_text) BETWEEN 25 AND 200 AND answer IS NOT NULL"
    ).fetchall()
    random.Random(seed).shuffle(rows)

    out: list[dict] = []
    for start in range(0, len(rows), BATCH):
        chunk = rows[start:start + BATCH]
        items = [{"q": q.strip(), "answer": (a or "").strip()} for _, q, a in chunk]
        for (qid, q, a), clues in zip(chunk, generate_clues_batch(items, temperature=0.3)):
            if not clues:
                continue                     # leaked its own answer — dropped
            out.append({"qid": qid, "answer": (a or "").strip(),
                        "original": " ".join(q.split()),
                        "padded": " ".join((clues + " " + q).split())})
        print(f"    {len(out)}/{target}", flush=True)
        if len(out) >= target:
            break
    return out[:target]


def main() -> None:
    ap = argparse.ArgumentParser(description="Regenerate the padded-trivia benchmark arm.")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default="data_gold/padded_trivia.json")
    args = ap.parse_args()

    pairs = build(args.n)
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(pairs, indent=2, ensure_ascii=False))

    import statistics as st
    o = [len(p["original"]) for p in pairs]
    d = [len(p["padded"]) for p in pairs]
    print(f"\n  {len(pairs)} padded trivia -> {dest}")
    print(f"    original length : median {int(st.median(o))} chars")
    print(f"    padded length   : median {int(st.median(d))} chars")
    print(f"    (Major fundas   : median 514 chars — the arms are length-comparable)")


if __name__ == "__main__":
    main()
