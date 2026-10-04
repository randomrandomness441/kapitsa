"""
pad_bank_trivia.py — pad bank trivia with NEUTRAL facts, at a SPREAD of
lengths matched to the funda bank's own length distribution.

DESIGN (2026-09-15): v1 padded every item uniformly (2-3 sentences), which
puts the whole arm in one ~300-char band — a length test at a single point.
v2 draws, per item, a target length sampled at random from the actual funda
bank lengths (empirical quantile match), so the padded trivia histogram
approximates the funda histogram: some stay short (unpadded), some get one
sentence, some three or four. If the judge is length-blind its EXPLAINS rate
should be flat across the resulting length bands.

WHY NOT enrich.py: its prompt asks for clues "that let a solver INFER the
answer" — the leak source in the gold padded arm (see docs/EXPERIMENTS.md).
This script asks for a descriptive profile (what/where/stats/founded) with no
path to the answer. Residual leak class: originals that are already reasoning
questions (hex-code, arithmetic) — counted via the judge run's derivation
review, not engineered around.

Tier-0 items (target ≈ original) are written unpadded with no API call.

Output: data_gold/bank_trivia_padded_v2.jsonl — {qid, original, padded,
answer, target, sents} per line, append-per-item, re-runs skip done qids.
The questions table is opened READ-ONLY.

    python3 -m scripts.pad_bank_trivia [--limit 20]
"""

import argparse
import json
import random
import sqlite3
from pathlib import Path

from config import ENRICH_MODEL
from src.llm.llm_client import call_zai, parse_json, with_retry

OUT = Path("data_gold/bank_trivia_padded_v2.jsonl")
BATCH = 8
SEED = 20260915
SENT_CHARS = 110          # ≈ chars one neutral profile sentence adds
RO = "file:data/measurements.sqlite?mode=ro"

SYSTEM = (
    "You pad a trivia question with neutral descriptive facts about its answer, "
    "so the question gets longer without becoming easier to derive.\n"
    "For each Q/A you are told HOW MANY sentences to write. Write exactly that "
    "many short factual sentences profiling the answer entity: what it is, "
    "where it is located, basic statistics (area, population, year founded), "
    "category membership. Then output the profile followed by the original "
    "question, completely unchanged, on the end.\n"
    "RULES: only established descriptive facts; never include a fact that "
    "answers the question or lets a solver deduce the answer from the "
    "question's ask; avoid superlatives and unique identifiers tied to the "
    "ask; never state anything overlapping the answer's name or its origin; "
    "do not restate or expand the question's own clues.\n"
    'Example (2 sentences) — Q: "What is the largest island of Canada?" '
    'A: "Baffin Island" -> "This island lies in the Canadian Arctic '
    'Archipelago and is administered as part of the territory of Nunavut. It '
    'has a population of about 13,000 concentrated in a few small coastal '
    'settlements. What is the largest island of Canada?"\n'
    "You will get several numbered Q/A pairs, each with its own sentence "
    "count. Emit EXACTLY one object per number. Output ONLY a bare JSON "
    'array: [{"i": N, "padded": "<profile + original question>"}]. '
    "No prose, no fences."
)


def load() -> tuple[list[dict], list[int]]:
    conn = sqlite3.connect(RO, uri=True)
    trivia = conn.execute(
        "SELECT id, question_text, answer FROM questions "
        "WHERE label='trivia' AND has_image=0 AND answer != '' ORDER BY id"
    ).fetchall()
    funda_lens = [n for (n,) in conn.execute(
        "SELECT length(question_text) FROM questions "
        "WHERE label='unknown' AND has_image=0")]
    conn.close()
    return ([{"qid": r[0], "original": r[1], "answer": r[2]} for r in trivia],
            funda_lens)


def plan_tiers(items: list[dict], funda_lens: list[int]) -> None:
    """Assign each item a target length drawn from the funda distribution."""
    rng = random.Random(SEED)
    for x in items:
        x["target"] = rng.choice(funda_lens)
        need = x["target"] - len(x["original"])
        x["sents"] = 0 if need < 60 else min(4, max(1, round(need / SENT_CHARS)))


def pad_batch(items: list[dict]) -> list[str | None]:
    user = "\n".join(
        f"--- {i} --- (write exactly {x['sents']} sentence"
        f"{'s' if x['sents'] != 1 else ''})\n"
        f"Q: {x['original'][:400]}\nA: {x['answer'][:120]}"
        for i, x in enumerate(items, 1))
    try:
        raw = with_retry(
            lambda: call_zai(SYSTEM, user, max_tokens=2600, temperature=0.0,
                             model=ENRICH_MODEL),
            retries=3, label=f"pad batch qid {items[0]['qid']}")
        got = parse_json(raw)
    except Exception as e:
        print(f"  batch failed ({type(e).__name__}: {str(e)[:60]}) — "
              f"{len(items)} items stay retryable", flush=True)
        return [None] * len(items)
    out: list[str | None] = [None] * len(items)
    for pos, it in enumerate(got if isinstance(got, list) else []):
        if not isinstance(it, dict):
            continue
        i = it.get("i")
        idx = i - 1 if isinstance(i, int) and 1 <= i <= len(items) else pos
        p = str(it.get("padded", "")).strip()
        # the original question must survive verbatim at the end
        if 0 <= idx < len(items) and items[idx]["original"][-40:] in p:
            out[idx] = p
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="pilot: only first N")
    a = ap.parse_args()

    items, funda_lens = load()
    plan_tiers(items, funda_lens)
    if a.limit:
        items = items[:a.limit]

    done: set[int] = set()
    if OUT.exists():
        with OUT.open() as f:
            for line in f:
                try:
                    done.add(json.loads(line)["qid"])
                except (json.JSONDecodeError, KeyError):
                    pass
    todo = [x for x in items if x["qid"] not in done]
    tiers = [x["sents"] for x in todo]
    print(f"{len(done)} already padded, {len(todo)} to do "
          f"(sents 0/1/2/3/4: "
          f"{tiers.count(0)}/{tiers.count(1)}/{tiers.count(2)}/"
          f"{tiers.count(3)}/{tiers.count(4)})", flush=True)

    # tier-0: write through with no API call
    with OUT.open("a") as f:
        for x in todo:
            if x["sents"] == 0:
                f.write(json.dumps({"qid": x["qid"], "original": x["original"],
                                    "padded": x["original"], "answer": x["answer"],
                                    "target": x["target"], "sents": 0},
                                   ensure_ascii=False) + "\n")
                done.add(x["qid"])
    todo = [x for x in todo if x["sents"] > 0]

    fails = 0
    for k in range(0, len(todo), BATCH):
        chunk = todo[k:k + BATCH]
        pads = pad_batch(chunk)
        with OUT.open("a") as f:
            for x, p in zip(chunk, pads):
                if p:
                    f.write(json.dumps({"qid": x["qid"], "original": x["original"],
                                        "padded": p, "answer": x["answer"],
                                        "target": x["target"], "sents": x["sents"]},
                                       ensure_ascii=False) + "\n")
        fails += sum(1 for p in pads if p is None)
        n = k + len(chunk)
        print(f"  {n}/{len(todo)}  ok={sum(1 for p in pads if p)} "
              f"fail={sum(1 for p in pads if p is None)}", flush=True)
    print(f"\ndone: {len(todo) - fails} padded, {fails} failed "
          f"(re-run to retry) -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
