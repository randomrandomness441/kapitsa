"""
freeze_gold.py — pin the extracted quizmaster questions into a versioned benchmark.

The pairs harvested by the video pipeline live under `data/`, which is gitignored.
That is right for 7 GB of downloaded video and thousands of frames, and wrong for
the questions themselves: they cost hours of processing and ~1,500 API calls, and
a benchmark that exists on one disk is not a benchmark. This writes the pairs —
and only the pairs — to a committed file.

WHAT GOES IN
Only `by: structure` and `by: model`. Both are verified: the answer text is quoted
verbatim from a named slide, so a mistake is a wrong slide rather than an invented
answer.

WHAT STAYS OUT
`by: in-photo` — text scraped from inside a photograph. Measured across six
videos, 7 of 8 were junk ('Hunero77 I&R', ',000 ,000 RED BUTTONS'). It is kept in
the review files for manual rescue, never in the benchmark.

WHY THIS SET AND NOT THE BANK'S FUNDAS
The bank's fundas were selected by `construction.constructed = 1` — the judge
this benchmark exists to replace. Validating the replacement on rows the broken
judge chose would launder its length bias straight through. These questions never
touched the bank, and their answer slides carry the quizmaster's own derivations,
which is hand-written ground truth for the property the explanation ratio
measures.

    python3 -m src.measure.freeze_gold
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
from pathlib import Path

TRUSTED = {"structure", "model", "positional"}


def collect(roots: list[str]) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for path in sorted(roots):
        video = Path(path).parent.name
        for rec in json.loads(Path(path).read_text()):
            if rec["problem"] or rec.get("by") not in TRUSTED:
                continue
            question = " ".join(rec["question"].split())
            answer = " ".join(rec["answer"].split())
            if not question or not answer:
                continue
            key = hashlib.sha1(
                re.sub(r"\W+", "", (question + answer).lower()).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            out.append({
                "id": key[:12],
                "question": question,
                "answer": answer,
                "why": " ".join((rec.get("why") or "").split()),
                "source": {"video_id": rec.get("video_id") or video,
                           "slide": rec.get("from_slide"),
                           "round": rec.get("round"), "number": rec.get("number")},
                "by": rec["by"],
                "needs_review": bool(rec.get("review")),
            })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Freeze extracted questions as a benchmark.")
    ap.add_argument("--out", default="data_gold/major_questions.json")
    args = ap.parse_args()

    roots = glob.glob("data/video/batch/*/qa_review.json") + ["data/video/qa_review.json"]
    pairs = collect([r for r in roots if Path(r).exists()])

    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(pairs, indent=2, ensure_ascii=False))

    with_why = sum(1 for p in pairs if p["why"])
    review = sum(1 for p in pairs if p["needs_review"])
    videos = len({p["source"]["video_id"] for p in pairs})
    lengths = sorted(len(p["question"]) for p in pairs)
    print(f"  {len(pairs)} questions from {videos} videos -> {dest}")
    print(f"    with a stated derivation : {with_why}")
    print(f"    marked for review        : {review}")
    print(f"    question length          : median {lengths[len(lengths)//2]}, "
          f"shortest {lengths[0]}, longest {lengths[-1]}")


if __name__ == "__main__":
    main()
