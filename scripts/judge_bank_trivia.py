"""
judge_bank_trivia.py — run the explanation judge over the NEUTRALLY padded
bank trivia (output of scripts/pad_bank_trivia.py).

The measurement: what EXPLAINS rate does the judge give padded trivia? The
gold-set expectation is ~0-11% (described arm). A materially higher rate means
either padding leaked mechanism or the judge reads length — the two are
separated by reading the derivations of every EXPLAINS item (printed at the
end for exactly that). Per-item cache under data_gold/bank_pilot/; resumable;
nothing written to any table.

    python3 -m scripts.judge_bank_trivia [--limit 200]
"""

import argparse
import json
from pathlib import Path

from src.llm.explanation_judge import rate, score_all

PADDED = Path("data_gold/bank_trivia_padded_v2.jsonl")
CACHE = Path("data_gold/bank_pilot/trivia_padded.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="pilot: only first N")
    a = ap.parse_args()

    items, meta = [], {}
    with PADDED.open() as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            items.append((r["padded"], r["answer"]))
            meta[(r["padded"], r["answer"])] = r
    if a.limit:
        items = items[:a.limit]
    print(f"{len(items)} padded trivia to judge", flush=True)

    rows = score_all(items, cache=CACHE, label="trivia_padded_bank")
    print(f"\n  padded trivia n={len(rows)}  EXPLAINS {rate(rows):.0%}")

    # by length band — flat across bands is the length-blindness evidence
    def band(n):
        return ("<100" if n < 100 else "100-139" if n < 140 else
                "140-199" if n < 200 else "200-299" if n < 300 else "300+")
    # join verdicts back to full padded text for the band count
    by_band: dict[str, list[int]] = {}
    for r in rows:
        m = next((mm for (p, ans), mm in meta.items()
                  if p[:110] == r["question"] and ans[:60] == r["answer"]), None)
        if m:
            b = band(len(m["padded"]))
            by_band.setdefault(b, [0, 0])
            by_band[b][0] += 1 if r["explains"] else 0
            by_band[b][1] += 1
    print("\n  band       n   EXPLAINS")
    for b in ["<100", "100-139", "140-199", "200-299", "300+"]:
        ex, n = by_band.get(b, [0, 0])
        if n:
            print(f"  {b:9} {n:4}   {ex} ({ex / n:.0%})")

    print("\n--- every EXPLAINS verdict, derivation printed for leak review ---")
    # the cache stores 110-char snippets; join back to the JSONL for full text
    for r in rows:
        if r["explains"]:
            full = next((m for (p, ans), m in meta.items()
                         if p[:110] == r["question"] and ans[:60] == r["answer"]), None)
            print(f"\n  A: {r['answer']}")
            if full:
                print(f"  PADDED: {full['padded'][:400]}")
            print(f"  derivation: {r['derivation'][:300]}")


if __name__ == "__main__":
    main()
