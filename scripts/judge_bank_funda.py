"""
judge_bank_funda.py — run the explanation judge over a random 200 of the
funda bank (label='unknown'), as the first bank-side measurement of the fitted
judge (issue #20 pilot).

NO STRATIFICATION, by decision (2026-09-15): the length bands and the old
`constructed` label are near-collinear (the old label IS the 140-char rule),
and the gold-set arms already cover the length question. This run answers one
thing: what EXPLAINS rate does the judge give the bank's funda population?
Manifest + per-item cache under data_gold/bank_pilot/ — the questions table
is opened READ-ONLY and nothing is written back.

    python3 -m scripts.judge_bank_funda [--n 200]
"""

import argparse
import json
import random
import sqlite3
from pathlib import Path

from src.llm.explanation_judge import cache_key, legacy_key, rate, score_all

SEED = 20260915
OUT_DIR = Path("data_gold/bank_pilot")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect("file:data/measurements.sqlite?mode=ro", uri=True)
    rows = conn.execute(
        "SELECT q.id, q.question_text, q.answer, c.constructed "
        "FROM questions q LEFT JOIN construction c ON c.question_id = q.id "
        "WHERE q.label='unknown' AND q.has_image=0 AND q.answer != ''"
    ).fetchall()
    conn.close()

    rng = random.Random(SEED)
    sample = rng.sample(rows, a.n)
    manifest = [{"id": r[0], "constructed": r[3], "len": len(r[1]),
                 "question": r[1], "answer": r[2]} for r in sample]
    (OUT_DIR / "funda_200_manifest.json").write_text(
        json.dumps({"seed": SEED, "items": manifest}, ensure_ascii=False, indent=1))
    print(f"sampled {len(sample)} of {len(rows)} funda rows "
          f"(seed {SEED}); manifest written", flush=True)

    items = [(r[1], r[2]) for r in sample]
    rows_out = score_all(items, cache=OUT_DIR / "funda_200.json", label="funda_200")

    print(f"\n  funda bank n={len(rows_out)}  EXPLAINS {rate(rows_out):.0%}")

    # join verdicts back to the old construction label — the disagreement view
    # new versioned key first; the 2026-09-15 cache on disk is under the old key
    cache = json.loads((OUT_DIR / "funda_200.json").read_text())
    def key(q, ans):
        return cache_key(q, ans) if cache_key(q, ans) in cache else legacy_key(q, ans)
    by_old: dict = {0: [0, 0], 1: [0, 0], None: [0, 0]}
    for m in manifest:
        c = cache.get(key(m["question"], m["answer"]))
        if c:
            by_old[m["constructed"]][0 if c["explains"] else 1] += 1
    for old, (ex, sat) in by_old.items():
        n = ex + sat
        if n:
            print(f"  old constructed={old}: n={n}  EXPLAINS {ex}  SATISFIES {sat}"
                  f"  ({ex / n:.0%})")


if __name__ == "__main__":
    main()
