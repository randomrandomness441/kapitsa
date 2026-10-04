"""
judge.py — the construction judge: does a question HIDE its answer, or ask directly?

This verdict gates the product. app/search.py serves only `construction.constructed
= 1`, and the generator corpus was built from those rows. The table holds 3,507
verdicts but the script that produced them lived in /tmp and was never committed —
it survived only inside a chat transcript, which is where this prompt was recovered
from.

THE PROMPT AND THE CALLING CONVENTION ARE VERBATIM FROM THE ORIGINAL. That matters
more than it looks: the original judged in BATCHES OF 10 with the question capped
at 300 chars and the answer at 70. A judge shown ten questions at once, truncated,
makes measurably different calls than one shown a single full question — so a
"cleaner" reimplementation would silently disagree with the labels that built the
corpus, and every new number would be measured against a different standard.

Known wart, preserved deliberately for comparability: on a z.ai failure the
original fell back to Groq llama-3.3-70b but still stamped the row `glm-4.5-air`.
Some existing verdicts therefore come from a model the label does not name.

    from src.llm.judge import judge_batch
    python3 -m src.llm.judge --validate 120
"""

import argparse
import random
import sqlite3
from datetime import datetime, timezone

from src.llm.llm_client import call_groq, call_zai, parse_json

JUDGE_MODEL = "glm-4.5-air"      # matches construction.judge_model
BATCH = 10                       # original batch size — part of the contract
Q_CAP, A_CAP = 300, 70           # original truncation — part of the contract

SYS = ("You judge whether a quiz question HIDES its answer behind construction, "
       "or just asks for a fact directly.\n"
       "CONSTRUCTED: indirect clues, misdirection, wordplay, a story that circles the "
       "answer, 'connect these', a masked blank. The solver must REASON to the answer.\n"
       "DIRECT: plainly asks for a fact. The solver either knows it or doesn't — even if "
       "the question describes the thing at length, if it just wants you to NAME what is "
       "described, that is DIRECT.\n"
       "You are given the ANSWER too — use it to see the mechanism.\n"
       "For each numbered Q/A output {\"i\":N,\"c\":true|false}. ONLY a JSON array.")


def _one_batch(chunk: list[tuple]) -> dict[int, bool]:
    """chunk = [(key, question, answer), ...] -> {key: constructed}."""
    user = "\n".join(f"--- {i} ---\nQ: {q[:Q_CAP]}\nA: {(a or '')[:A_CAP]}"
                     for i, (_, q, a) in enumerate(chunk, 1))
    out: dict[int, bool] = {}
    max_tok = 30 * len(chunk) + 80

    def _parse(raw):
        for it in parse_json(raw):
            if isinstance(it, dict):
                i = it.get("i")
                if isinstance(i, int) and 1 <= i <= len(chunk):
                    out[chunk[i - 1][0]] = bool(it.get("c"))

    try:
        _parse(call_zai(SYS, user, max_tokens=max_tok))
    except Exception:
        try:
            _parse(call_groq(SYS, user, model="llama-3.3-70b-versatile",
                             max_tokens=max_tok))
        except Exception:
            pass                 # a missing verdict is not a 'DIRECT' verdict
    return out


def judge_batch(items: list[tuple]) -> dict:
    """items = [(key, question, answer), ...] -> {key: 1|0}.

    Keys absent from the result FAILED — deliberately distinct from 0, because a
    provider error is not evidence that a question is trivia, and collapsing the
    two would quietly bias any rate computed from these verdicts."""
    res = {}
    for s in range(0, len(items), BATCH):
        for k, v in _one_batch(items[s:s + BATCH]).items():
            res[k] = int(v)
    return res


def judge_questions(qas: list[tuple[str, str]]) -> list[int | None]:
    """Convenience for callers holding plain (question, answer) pairs."""
    items = [(i, q, a) for i, (q, a) in enumerate(qas)]
    got = judge_batch(items)
    return [got.get(i) for i in range(len(qas))]


def validate(n: int) -> None:
    """Re-judge stored rows; report agreement with the verdicts already on record."""
    bank = sqlite3.connect("data/measurements.sqlite")
    rows = bank.execute(
        "SELECT q.id, q.question_text, q.answer, c.constructed FROM construction c "
        "JOIN questions q ON q.id = c.question_id "
        "WHERE q.question_text IS NOT NULL AND length(q.question_text) > 20").fetchall()
    bank.close()

    # Balanced on purpose: on an all-funda sample, a judge that answers
    # CONSTRUCTED to everything scores 100% and looks perfect.
    pos = [r for r in rows if r[3] == 1]
    neg = [r for r in rows if r[3] == 0]
    rng = random.Random(17)
    rng.shuffle(pos); rng.shuffle(neg)
    sample = pos[: n // 2] + neg[: n // 2]
    rng.shuffle(sample)
    stored = {r[0]: r[3] for r in sample}

    got = judge_batch([(r[0], r[1], r[2]) for r in sample])
    conf = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0}
    for qid, v in got.items():
        conf[(stored[qid], v)] += 1
    ok = sum(conf.values())
    agree = conf[(0, 0)] + conf[(1, 1)]

    print(f"\n  sampled {len(sample)}  judged {ok}  failed {len(sample) - ok}")
    print(f"  agreement with stored verdicts: {agree / max(ok, 1):.1%}")
    print(f"\n  {'':16}{'new=DIRECT':>12}{'new=CONSTR':>12}")
    print(f"  {'stored=DIRECT':16}{conf[(0,0)]:12}{conf[(0,1)]:12}")
    print(f"  {'stored=CONSTR':16}{conf[(1,0)]:12}{conf[(1,1)]:12}")
    if ok and agree / ok < 0.85:
        print("\n  WARNING: does NOT reproduce the judge that labelled the bank — "
              "numbers from it are not comparable with the existing corpus.")
    else:
        print("\n  OK — reproduces the judge that labelled the bank.")


def main():
    p = argparse.ArgumentParser(description="Construction judge (funda vs trivia).")
    p.add_argument("--validate", type=int, metavar="N")
    a = p.parse_args()
    if a.validate:
        validate(a.validate)
    else:
        p.error("give --validate N")


if __name__ == "__main__":
    main()
