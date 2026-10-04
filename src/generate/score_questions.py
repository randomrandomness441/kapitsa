"""
score_questions.py — STAGE B: given a GOOD hook, can it write a funda?

    known hook + answer + type + difficulty  ->  question  ->  is it a funda?

The hook fed in is the REAL one a quizmaster used, not a generated one. That is
the whole point: if we only judged questions built from generated hooks, a bad
score would be ambiguous — bad hook, or bad question-writer? Holding the hook
fixed at ground truth isolates the second stage.

The human question written from that same hook is, by definition, a funda. So the
human pass rate is 100% and the model's pass rate is directly comparable.

THREE CHECKS
  funda       the construction judge calls it CONSTRUCTED
  no leak     the question does not contain its own answer. A question that
              states the answer is broken regardless of how good it reads, and
              it is the failure a fluent model makes most easily.
  non-empty   it produced a question at all

    python3 -m src.generate.score_questions --questions q_ckpt300.jsonl
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from src.llm.judge import judge_questions


def _leaks(question: str, answer: str) -> bool:
    """Does the question hand over its own answer?

    Substring matching on the whole answer only, and only for answers long enough
    to be meaningful — a one-word answer like 'Zoom' can appear innocently, and
    flagging that would drown the real cases."""
    a = re.sub(r"^[XY]\s*[-–:]\s*", "", (answer or "")).split(",")[0].strip()
    if len(a) < 5:
        return False
    return a.lower() in (question or "").lower()


def score(path: Path) -> dict:
    rows = [json.loads(l) for l in path.open() if l.strip().startswith("{")]
    items = []
    for r in rows:
        for it in r.get("items", []):
            items.append((r, it))
    if not items:
        print(f"  {path.name}: nothing to score"); return {}

    empty = sum(1 for _, it in items if not it.get("question"))
    live = [(r, it) for r, it in items if it.get("question")]
    verdicts = judge_questions([(it["question"], r.get("answer")) for r, it in live])

    funda = leak = judged = 0
    per_type = defaultdict(lambda: [0, 0])
    for (r, it), v in zip(live, verdicts):
        if _leaks(it["question"], r.get("answer", "")):
            leak += 1
        if v is None:
            continue
        judged += 1
        funda += v
        t = r["type"].split("+")[0]
        per_type[t][0] += v
        per_type[t][1] += 1

    # YIELD and HIT RATE, per article. They answer different questions and a
    # model can win one while losing the other:
    #   yield    = funda questions / hooks tried  -> generation cost per usable question
    #   hit rate = % of articles giving >=1 funda -> can this article be used at all
    # In production the judge discards the failures, so an article with 1 funda and
    # 4 trivia is still a usable article — it just cost 5 generations.
    by_art = defaultdict(lambda: [0, 0])
    for (r, it), v in zip(live, verdicts):
        by_art[r["qid"]][1] += 1
        if v == 1:
            by_art[r["qid"]][0] += 1
    arts = len(by_art)
    hit = sum(1 for f, _ in by_art.values() if f > 0)
    per_art = sum(f for f, _ in by_art.values()) / max(arts, 1)

    n = len(items)
    print(f"\n  {path.name}")
    print(f"  articles            : {arts}   questions {n} (empty {empty})")
    print(f"  YIELD               : {funda/max(judged,1):6.1%}   ({per_art:.2f} fundas per article)")
    print(f"  HIT RATE            : {hit/max(arts,1):6.1%}   ({hit}/{arts} articles gave >=1 funda)")
    print(f"  answer leaked       : {leak/max(len(live),1):6.1%}   ({leak} questions)")
    print(f"\n  {'type':18}{'n':>4}{'funda':>9}")
    for t, (f, c) in sorted(per_type.items(), key=lambda kv: -kv[1][1]):
        print(f"  {t:18}{c:4}{f/c:9.0%}")
    return {"yield": funda/max(judged,1), "hit": hit/max(arts,1),
            "per_art": per_art, "leak": leak/max(len(live),1), "n": arts}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--questions", nargs="+", required=True)
    a = p.parse_args()
    out = {}
    for q in a.questions:
        out[q] = score(Path(q))
    if len(out) > 1:
        print(f"\n  {'run':30}{'yield':>8}{'hit rate':>10}{'per art':>9}{'leak':>7}")
        for k, v in out.items():
            if v:
                print(f"  {Path(k).name:30}{v['yield']:8.0%}{v['hit']:10.0%}"
                      f"{v['per_art']:9.2f}{v['leak']:7.0%}")


if __name__ == "__main__":
    main()
