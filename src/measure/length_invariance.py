"""
length_invariance.py — does the judge read length? Asked WITHIN each item.

THE PROBLEM WITH THE PREVIOUS TESTS
Twice a length control was built by padding trivia and twice the padding changed
the mechanism instead of holding it:

    padded_trivia      built with enrich.generate_clues_batch, whose prompt asks
                       for clues "that let a solver INFER the answer". 5 of 19
                       became genuinely derivable — MP5N states that the N is
                       naval, 1729 gives both cube pairs.
    described_trivia   attributes only, causal connectives forbidden and checked.
                       Still 2 of 20 became derivable: a helmet with a lamp used
                       underground identifies mining by inference, and naming the
                       naval role of a firearm is what the 'N' encodes.

Describing a functional object often IS a derivation, so a padded negative that
holds mechanism constant may not be constructible at all. Both times the test
failed and both times inspection excused it, which is the shape of motivated
reasoning whatever the individual verdicts.

THE TEST THAT AVOIDS THIS
Compare an item TO ITSELF. Take a question the judge already scored, append
prose that is irrelevant to its answer, and score it again. The mechanism cannot
have moved — it is the same question with the same answer, plus text about
something else. Any change in verdict is length or verbosity sensitivity, and
there is no generator to blame, because the item is its own control.

CLAUDE.md prescribes exactly this: prefer measurements that compare an item to
itself under two conditions over measurements that compare two populations.

    python3 -m src.measure.length_invariance --n 20
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.llm.explanation_judge import WORKERS, judge

# Filler about subjects unrelated to any quiz answer in the set. Appended to the
# FRONT so it occupies the position padded clue chains occupied, and phrased as
# neutral background so it adds bulk without adding a path to anything.
FILLER = [
    "The venue had been booked several months in advance, and the organisers had "
    "spent the preceding weeks arranging seating, sound and refreshments for the "
    "audience that was expected to attend. Programmes were printed on the morning "
    "of the event.",
    "Rain had been forecast for most of that week, and the roads leading into the "
    "district were busier than usual. Several people arrived late as a result, "
    "and the schedule slipped by about twenty minutes before anyone noticed.",
    "The building itself dates from the middle of the last century and has been "
    "renovated twice, most recently to add a lift and to replace the windows "
    "along the eastern side. Its upper floors are used mainly for storage.",
]


def pad(question: str, rng: random.Random) -> str:
    """Same question, more prose, nothing that bears on the answer."""
    return f"{rng.choice(FILLER)} {question}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Within-item length-invariance test.")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--funda", default="data_gold/major_questions.json")
    ap.add_argument("--trivia", default="data_gold/padded_trivia.json")
    ap.add_argument("--out", default="data_gold/length_invariance.json")
    a = ap.parse_args()

    rng = random.Random(17)
    items = [(x["question"], x["answer"], "funda")
             for x in json.loads(Path(a.funda).read_text())[:a.n]]
    items += [(x["original"], x["answer"], "trivia")
              for x in json.loads(Path(a.trivia).read_text())[:a.n]]

    def both(it):
        q, ans, kind = it
        plain = judge(q, ans)[0]
        longer = judge(pad(q, random.Random(hash(q) & 0xffff)), ans)[0]
        return {"kind": kind, "answer": ans[:50], "question": q[:90],
                "plain": plain, "padded": longer,
                "chars": len(q), "chars_padded": len(pad(q, rng))}

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        rows = [r for r in pool.map(both, items)
                if r["plain"] is not None and r["padded"] is not None]

    Path(a.out).write_text(json.dumps(rows, indent=2, ensure_ascii=False))

    print(f"\n  {'kind':8}{'n':>4}{'plain':>8}{'padded':>8}{'moved':>8}")
    for kind in ("funda", "trivia"):
        k = [r for r in rows if r["kind"] == kind]
        if not k:
            continue
        p = sum(r["plain"] for r in k) / len(k)
        q = sum(r["padded"] for r in k) / len(k)
        moved = sum(r["plain"] != r["padded"] for r in k)
        print(f"  {kind:8}{len(k):>4}{p:>7.0%}{q:>8.0%}{moved:>6}/{len(k)}")

    flips_up = sum(1 for r in rows if not r["plain"] and r["padded"])
    flips_down = sum(1 for r in rows if r["plain"] and not r["padded"])
    print(f"\n  SATISFIES -> EXPLAINS on padding : {flips_up}   "
          f"(length inflating the verdict)")
    print(f"  EXPLAINS -> SATISFIES on padding : {flips_down}   "
          f"(padding burying the mechanism)")
    total = len(rows)
    print(f"  verdict stable on {total - flips_up - flips_down}/{total}")
    print(f"\n  -> {a.out}")


if __name__ == "__main__":
    main()
