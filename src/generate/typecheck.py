"""
typecheck.py — is the sparse-type problem real, or imaginary?

The bank has 504 clue-chain records but only 27 quote-excerpt and 40
misleading-frame. That is a training risk ONLY IF the model needs those
examples to learn what the type is. If an untrained model already follows a
type instruction — because "write a question where the answer is hidden in a
pun" is ordinary instruction-following, not obscure knowledge — then the thin
types cost nothing and type control can live at generation time instead.

So: hand base qwen3:8b a real source context plus a requested type, let it
write a question, then classify that question with the SAME labeller that
tagged all 1,858 bank questions. Count how often produced type == requested.

    ~80%+  the model knows types; sparsity is a non-issue
    ~30%   it is guessing; training must teach them, and 27 examples will not

Usage (repo root):
    python3 -m src.generate.typecheck              # 3 contexts x 7 types
    python3 -m src.generate.typecheck --per-type 5
"""

import argparse
import json
import random
import sqlite3
import urllib.request
from collections import Counter

from src.generate.store import SOURCES_DB
from src.generate.tier1 import MODEL, OLLAMA
from src.llm.tagging import TYPE_VOCAB, classify_types_batch

# 'other' is a catch-all, not a mechanism the generator would ever be asked for.
TESTED_TYPES = [t for t in TYPE_VOCAB if t != "other"]

GEN_SYS = (
    "You are a quizmaster writing a FUNDA question — one where the solver REASONS to "
    "the answer from clues, rather than simply recalling a fact.\n"
    "You are given SOURCE material, the ANSWER, and a required question TYPE.\n"
    "Write ONE question of that exact type whose answer is the given answer.\n"
    "Never state the answer in the question. Output only the question text."
)


def generate(context: str, answer: str, qtype: str) -> str:
    user = (f"SOURCE:\n{context}\n\nANSWER: {answer}\n\n"
            f"REQUIRED TYPE: {qtype} — {TYPE_VOCAB[qtype]}\n\n"
            f"Write one {qtype} question.")
    body = json.dumps({
        "model": MODEL, "stream": False, "think": False,
        "options": {"temperature": 0.7, "num_ctx": 8192},
        "messages": [{"role": "system", "content": GEN_SYS},
                     {"role": "user", "content": user}],
    }).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.load(r)["message"]["content"].strip()


def run(per_type: int = 3) -> None:
    """Ask each context for the type a HUMAN already built from it.

    A first version cycled all 7 types across randomly sampled contexts and
    scored 33% — but it had demanded a name-wordplay question from a source
    about The Graduate's soundtrack, where no wordplay exists. Misses conflated
    'the model cannot follow the instruction' with 'the type was impossible
    here', and the substitutions (masked-blank -> clue-chain, connect ->
    clue-chain) show it was sensibly writing what the material afforded.

    Pairing each context with its own stored composite_key removes that: the
    quizmaster already proved the type is achievable from exactly this source,
    so a miss is a genuine type-following failure."""
    conn = sqlite3.connect(SOURCES_DB)
    rows = conn.execute(
        "SELECT context, answer, composite_key FROM seeds "
        "WHERE tier IS NOT NULL AND grounding >= 0.8 AND length(context) > 400 "
        "AND composite_key IS NOT NULL").fetchall()
    conn.close()
    random.seed(23)

    # bucket by PRIMARY type — composite keys are too sparse to sample from
    by_type: dict[str, list] = {}
    for ctx, ans, ck in rows:
        primary = ck.split("+")[0]
        if primary in TESTED_TYPES:
            by_type.setdefault(primary, []).append((ctx, ans))

    jobs = []          # (requested_type, context, answer)
    for qtype in TESTED_TYPES:
        pool = by_type.get(qtype, [])
        if not pool:
            print(f"  (no contexts available for {qtype})")
            continue
        for ctx, ans in random.sample(pool, min(per_type, len(pool))):
            jobs.append((qtype, ctx, ans))

    print(f"Generating {len(jobs)} questions ({per_type} per type x {len(TESTED_TYPES)} types) "
          f"with base {MODEL}...\n", flush=True)

    produced = []
    for i, (qtype, ctx, ans) in enumerate(jobs, 1):
        try:
            q = generate(ctx, ans, qtype)
        except Exception as e:
            print(f"  [{i}/{len(jobs)}] GEN FAILED {type(e).__name__}", flush=True)
            produced.append((qtype, None, ans))
            continue
        produced.append((qtype, q, ans))
        if i % 7 == 0:
            print(f"  generated {i}/{len(jobs)}", flush=True)

    ok = [(t, q, a) for t, q, a in produced if q]
    print(f"\nClassifying {len(ok)} generated questions with the bank's own labeller...",
          flush=True)
    labels = classify_types_batch([(q, a) for _, q, a in ok])

    hits, total = 0, 0
    confusion = Counter()
    per_type_score = Counter()
    per_type_n = Counter()
    for (requested, q, _), got in zip(ok, labels):
        if not got:
            continue
        total += 1
        per_type_n[requested] += 1
        if requested in got:
            hits += 1
            per_type_score[requested] += 1
        else:
            confusion[(requested, got[0])] += 1

    print(f"\n{'='*62}\nTYPE-FOLLOWING ACCURACY: {hits}/{total} = "
          f"{hits/max(total,1):.0%}\n{'='*62}")
    for t in TESTED_TYPES:
        n = per_type_n[t]
        if n:
            print(f"  {t:18} {per_type_score[t]}/{n}")
    if confusion:
        print("\n  most common substitutions (requested -> produced):")
        for (req, got), c in confusion.most_common(6):
            print(f"    {req:18} -> {got:18} x{c}")
    print("\n  READING: ~80%+ means the model already knows these types and the "
          "thin ones\n           (quote-excerpt n=27) are not a training risk. "
          "~30% means it is\n           guessing and training must teach them.")


def main():
    p = argparse.ArgumentParser(description="Test whether a base model follows type instructions.")
    p.add_argument("--per-type", type=int, default=3, help="contexts per type (default 3)")
    a = p.parse_args()
    run(a.per_type)


if __name__ == "__main__":
    main()
