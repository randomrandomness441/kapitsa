"""
freeze_described.py — the negative arm the benchmark actually needs.

WHY THE EXISTING PADDED ARM CANNOT WORK
`padded_trivia.json` was built with `enrich.generate_clues_batch`, whose own
prompt asks for clues "that let a solver INFER the answer by reasoning through
the latent connections". It was written for the enrichment-lift gate signal,
where making the answer inferable is the entire point.

So it does not hold mechanism constant, and the judge run proved it: of the
padded items called EXPLAINS, the ones inspected were genuinely derivable —

    MP5N          "the 'N' in its designation stands for naval adaptations"
    1729          "sum of two cubes, one involving ten and another nine"
    7 (Tetris)    "four square segments connected edge-to-edge" — enumerable
    Buckethead    "wore a silver bucket on his head" — the name follows

Those are correct verdicts. Padding had converted trivia into workable-out
questions, so the padding test measured the generator rather than the judge.

WHAT THIS BUILDS INSTEAD
Description-only padding. Attributes, labels, coordinates, dates, categories —
facts ABOUT the answer, with no chain leading TO it. The prose grows; the
mechanism does not move. A solver still either knows the answer or does not.

The prompt therefore forbids the machinery of explanation outright: no because,
therefore, which is why, so that, derives from, named after, refers to. Those
words are how a description becomes a derivation.

The output is checked, not trusted — any clue containing a causal connective is
rejected and the item dropped, because a generator asked to avoid explaining will
sometimes explain anyway.

    python3 -m src.measure.freeze_described
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
from pathlib import Path

from src.generate.store import BANK_DB
from src.llm.enrich import _answer_tokens, _leaks_answer
from src.llm.llm_client import LLMError, call_zai, parse_json

MODEL = "glm-4.5-air"
BATCH = 10

# The vocabulary of explanation. A clue containing any of these is doing the thing
# this arm exists to exclude, whatever the prompt asked for.
CAUSAL = re.compile(
    r"\b(because|therefore|thus|hence|so that|which is why|the reason|due to|"
    r"owing to|derives? from|derived from|named after|comes? from|originates?|"
    r"refers? to|stems? from|resulting in|leads? to|explains?|hints? at|"
    r"alludes? to|wordplay|pun|anagram)\b", re.I)

SYSTEM = (
    "You write DESCRIPTIONS of quiz answers. For each numbered item, write 2-4 "
    "sentences of factual detail ABOUT the answer.\n\n"
    "Write only attributes: what category it belongs to, where it is, when it "
    "happened, who was involved, what it looks like, what it is associated with.\n\n"
    "CRITICAL — you must NOT explain anything. Never say why something is called "
    "what it is called, never trace a name to its origin, never give a chain of "
    "reasoning that leads to the answer, never point out a pun, anagram or hidden "
    "connection. A reader who does not already know the answer must NOT be able to "
    "work it out from what you write. They should only recognise it if they "
    "already know it.\n\n"
    "Do not use: because, therefore, which is why, so that, the reason, due to, "
    "derives from, named after, refers to, comes from.\n\n"
    "DO NOT name the answer or use any of its forbidden words.\n"
    "Return ONLY a JSON array of strings, one description per item, in order."
)


def describe(items: list[dict]) -> list[str | None]:
    blocks = []
    for i, it in enumerate(items, 1):
        toks = _answer_tokens(it["answer"])
        blocks.append(f"{i}. Question: {it['q']}\n   Answer: {it['answer']}\n"
                      f"   Forbidden words: {', '.join(toks)}")
    user = "\n\n".join(blocks) + "\n\nReturn ONLY the JSON array now."
    try:
        raw = call_zai(SYSTEM, user, max_tokens=max(700, len(items) * 200),
                       temperature=0.3, model=MODEL)
        arr = parse_json(raw)
    except (LLMError, ValueError):
        return [None] * len(items)
    out = [str(x) for x in arr] if isinstance(arr, list) else []
    out = (out + [""] * len(items))[:len(items)]
    checked = []
    for text, it in zip(out, items):
        if not text or _leaks_answer(text, it["answer"]):
            checked.append(None)          # named its own answer
        elif CAUSAL.search(text):
            checked.append(None)          # explained despite being told not to
        else:
            checked.append(text)
    return checked


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the description-only negative arm.")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default="data_gold/described_trivia.json")
    a = ap.parse_args()

    bank = sqlite3.connect(BANK_DB)
    rows = bank.execute(
        "SELECT id, question_text, answer FROM questions WHERE label='trivia' "
        "AND length(question_text) BETWEEN 25 AND 200 AND answer IS NOT NULL"
    ).fetchall()
    random.Random(17).shuffle(rows)         # same seed as the padded arm

    out, rejected = [], 0
    for start in range(0, len(rows), BATCH):
        chunk = rows[start:start + BATCH]
        items = [{"q": q.strip(), "answer": (ans or "").strip()} for _, q, ans in chunk]
        for (qid, q, ans), text in zip(chunk, describe(items)):
            if text is None:
                rejected += 1
                continue
            out.append({"qid": qid, "answer": (ans or "").strip(),
                        "original": " ".join(q.split()),
                        "described": " ".join((text + " " + q).split())})
        print(f"    {len(out)}/{a.n}  (rejected {rejected})", flush=True)
        if len(out) >= a.n:
            break

    out = out[:a.n]
    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    import statistics as st
    lo = [len(x["original"]) for x in out]
    ld = [len(x["described"]) for x in out]
    print(f"\n  {len(out)} description-only trivia -> {dest}")
    print(f"    rejected for explaining anyway : {rejected}")
    print(f"    original  median {int(st.median(lo))} chars")
    print(f"    described median {int(st.median(ld))} chars")
    print(f"    (padded arm was 359, Major fundas 514)")


if __name__ == "__main__":
    main()
