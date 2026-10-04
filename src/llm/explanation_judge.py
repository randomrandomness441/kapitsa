"""
explanation_judge.py — funda or trivia, by asking whether the answer EXPLAINS the
question or merely SATISFIES it.

THE MEASURE
One question, asked about the whole question:

    EXPLAINS   the answer accounts for why the question's details are as they are.
               Knowing it, the setup makes sense in a way it did not before.
    SATISFIES  the answer is simply the thing being asked for. The details point
               at it; the answer accounts for none of them.

    "Groundlings paid a penny... the money was gathered in a particular manner
     and kept safe. What term originated from this?"        -> Box Office
     EXPLAINS: the money went into a box, the room where it was kept became the
     box office, so the term follows from the practice described.

    "This Australian driver, known for his red helmet, won at Monaco in 2018.
     Who won the 2018 Monaco Grand Prix?"                   -> Ricciardo
     SATISFIES: he IS the winner. Nothing in the setup is accounted for by him.

WHY THE WHOLE QUESTION AND NOT ITS CLAUSES
The first build scored each clause separately and averaged them. That aggregation
was wrong and the data said so: background clauses — where a town is, when it was
founded — appear in every funda and identify by construction, so averaging them in
dragged real fundas down and six of twenty scored zero. The property wanted is
whether the answer explains what the question TURNS ON, and a per-clause ratio
answers a different question.

    per-clause mean   funda 0.34   trivia 0.20    AUC 0.65
    any clause        funda 0.70   trivia 0.40    AUC 0.65

WHY THE PADDING TEST IS BUILT IN
`judge.py` reports 92.3% agreement while a rule containing no model — "constructed
if length >= 140 characters" — scores 91.5% on the same balanced set of 3,380.
Padding 50 trivia questions with clue prose, mechanism untouched, flipped it from
4% constructed to 76%.

So this run scores the SAME trivia twice, padded and unpadded. If padding raises
the score, this judge reads length too and the result is void. That check is the
point of the run rather than a footnote to it.

MODEL
glm-4.7 with thinking ENABLED. On the canonical negative — "known for his
distinctive red helmet" / "Daniel Ricciardo" — glm-4.5-air answers EXPLAINED and
glm-4.7 answers IDENTIFIES. Air gets worse when allowed to think: given room it
rationalises a description into an explanation, which is the hindsight trap this
measure has to survive.

    python3 -m src.llm.explanation_judge --n 20
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.llm.llm_client import LLMError, call_zai, parse_json
from src.measure.text_integrity import check as integrity

MODEL = "glm-5.3"
THINK = True
# Thinking is drawn from THIS allowance, and glm-4.7 spends it freely: at 1500 the
# hardest questions returned zero visible characters — the whole budget gone to
# reasoning before a word was written. Those items were then dropped as failures,
# so a rate was reported over only the questions easy enough to finish quickly.
# The Bartimaeus/Barty Crouch funda scores SATISFIES at 1500 and EXPLAINS at 4000,
# deriving the biblical name correctly. Truncation was reading as ignorance.
BUDGET = 6000
WORKERS = 2            # glm-4.7's measured concurrency cap

SYSTEM = (
    "You are given a quiz question and its answer. Decide which of two "
    "relationships holds.\n\n"
    "EXPLAINS — the answer ACCOUNTS FOR the details in the question. Once you know "
    "it, the setup makes sense: the odd facts were odd because of the answer. A "
    "solver who did not know the answer could have reasoned to it from what is "
    "described.\n"
    "SATISFIES — the answer is simply the thing being asked for. The details "
    "DESCRIBE or LOCATE the answer; they are not accounted for by it. A solver "
    "either knows it or does not, and no amount of thought about the setup gets "
    "them there.\n\n"
    "Ignore length and detail. A long question full of description still "
    "SATISFIES; a short question can EXPLAIN.\n\n"
    "Examples:\n"
    'Q "Groundlings paid a penny... the money was gathered in a particular manner '
    'and kept safe. What term originated from this?" A "Box Office" -> EXPLAINS. '
    "The money went into a box; the room where the box was kept became the box "
    "office. The practice described produces the term.\n"
    'Q "This Australian driver, known for his distinctive red helmet, secured a '
    'memorable victory... Who won the 2018 Monaco Grand Prix?" A "Daniel '
    'Ricciardo" -> SATISFIES. He IS the winner. The helmet and the nationality '
    "describe him; being Ricciardo accounts for neither.\n\n"
    "Give the DERIVATION: the steps a solver could take from the question to the "
    "answer. If no such steps exist, if the answer can only be recalled, say "
    "SATISFIES and leave the derivation empty.\n"
    'Output ONLY JSON: {"verdict":"EXPLAINS"|"SATISFIES","derivation":"<steps or empty>"}'
)


def judge(question: str, answer: str) -> tuple[bool | None, str]:
    """See below. Damaged input is refused before it is scored."""
    """-> (explains, derivation). None when the call failed.

    EXPLAINS is granted only when steps are actually present. Asking the model to
    withhold the verdict itself does not work: the earlier clause-level prompt
    returned EXPLAINED with an empty derivation on 67-79% of items, scoring every
    question in both arms at exactly 1.00. A guard a model is asked to apply to
    itself is not a guard."""
    # INTEGRITY FIRST. A question whose text is damaged cannot be reasoned about,
    # and scoring it produces a failure that looks like a judgement. 42% of the
    # gold set arrived clipped mid-word — "the son of the director g", "the away
    # kit s d" — and the resulting 60% was read as the judge underperforming.
    # Damaged input is refused here so it is counted as damage, never as SATISFIES.
    intact = integrity(question)
    if not intact:
        return None, "DAMAGED: " + "; ".join(intact.problems)

    user = f"QUESTION:\n{question[:1800]}\n\nANSWER:\n{answer[:200]}\n\nWhich holds?"
    try:
        got = parse_json(call_zai(SYSTEM, user, max_tokens=BUDGET,
                                  model=MODEL, thinking=THINK))
    except (LLMError, ValueError):
        return None, ""
    verdict = str(got.get("verdict", "")).upper()
    deriv = str(got.get("derivation", "")).strip()
    if "EXPLAIN" in verdict and deriv:
        return True, deriv
    if "SATISF" in verdict or "EXPLAIN" in verdict:
        return False, deriv
    return None, ""


def score_all(items: list[tuple[str, str]], workers: int = WORKERS,
              cache: Path | None = None, label: str = "") -> list[dict]:
    """Score every item, printing per item and persisting per item.

    A run of this size took over half an hour with no output and no way to
    resume, three times, after the rule requiring both was written down. The
    cache is keyed on the question so a re-run costs only what is new."""
    import hashlib

    store: dict[str, dict] = {}
    if cache and cache.exists():
        store = json.loads(cache.read_text())

    def key(q: str, a: str) -> str:
        return hashlib.sha1(f"{q}|{a}".encode()).hexdigest()[:16]

    todo = [(q, a) for q, a in items if key(q, a) not in store]
    print(f"    {label}: {len(items) - len(todo)} cached, {len(todo)} to score",
          flush=True)
    done = 0
    lock = __import__("threading").Lock()

    def one(qa):
        nonlocal done
        q, a = qa
        v, d = judge(q, a)
        with lock:
            done += 1
            if v is not None:
                store[key(q, a)] = {"explains": v, "derivation": d,
                                    "question": q[:110], "answer": a[:60]}
                if cache:
                    cache.write_text(json.dumps(store, ensure_ascii=False))
            print(f"      {done}/{len(todo)}  {'FAILED' if v is None else ('EXPLAINS' if v else 'satisfies')}"
                  f"  {a[:40]!r}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))

    rows = [store[key(q, a)] for q, a in items if key(q, a) in store]
    dropped = len(items) - len(rows)
    if dropped:
        # Never silent: dropped items are the ones the model laboured over, so a
        # rate computed without them is measured on the easy remainder.
        print(f"    WARNING {dropped}/{len(items)} could not be scored — the rate "
              f"below excludes them and is biased toward easier items", flush=True)
    return rows


def rate(rows: list[dict]) -> float:
    return sum(1 for r in rows if r["explains"]) / len(rows) if rows else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description="Explanation judge: funda vs trivia.")
    ap.add_argument("--n", type=int, default=20, help="questions per arm")
    ap.add_argument("--funda", default="data_gold/major_questions.json")
    ap.add_argument("--trivia", default="data_gold/padded_trivia.json")
    ap.add_argument("--described", default="data_gold/described_trivia.json",
                    help="description-only arm — the valid mechanism control")
    ap.add_argument("--out", default="data_gold/judge_verdicts.json")
    a = ap.parse_args()

    funda = json.loads(Path(a.funda).read_text())[:a.n]
    trivia = json.loads(Path(a.trivia).read_text())[:a.n]

    arms = {
        "funda": [(x["question"], x["answer"]) for x in funda],
        "trivia_padded": [(x["padded"], x["answer"]) for x in trivia],
        "trivia_original": [(x["original"], x["answer"]) for x in trivia],
    }
    desc_path = Path(a.described)
    if desc_path.exists():
        desc = json.loads(desc_path.read_text())[:a.n]
        arms["trivia_described"] = [(x["described"], x["answer"]) for x in desc]
    results = {}
    cache_dir = Path(a.out).parent / "judge_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name, items in arms.items():
        print(f"\n  scoring {name} ({len(items)}) ...", flush=True)
        results[name] = score_all(items, cache=cache_dir / f"{name}.json", label=name)
        print(f"    EXPLAINS {rate(results[name]):.0%}", flush=True)

    Path(a.out).write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print(f"\n  {'arm':20}{'n':>4}{'EXPLAINS':>10}")
    for k, rows in results.items():
        print(f"  {k:20}{len(rows):>4}{rate(rows):>9.0%}")

    f = rate(results["funda"])
    to = rate(results["trivia_original"])
    if "trivia_described" in results:
        td = rate(results["trivia_described"])
        # THE VALID CONTROL. Description-only padding adds prose without adding a
        # path to the answer, so the mechanism is genuinely unchanged and any
        # movement here IS length sensitivity. The `padded` arm cannot serve this
        # purpose: enrich.py writes clues designed to make the answer inferable,
        # so items it converts into workable-out questions SHOULD score higher.
        print(f"\n  SEPARATION    funda {f:.0%} vs described trivia {td:.0%}"
              f"   {f - td:+.0%}")
        print(f"  LENGTH TEST   described {td:.0%} vs original {to:.0%}"
              f"   {td - to:+.0%}")
        print("     prose alone did NOT inflate the score — mechanism is what moves it."
              if td <= to + 0.05 else
              "     PROSE ALONE INFLATES THE SCORE — this judge reads length. Void.")
    tp = rate(results["trivia_padded"])
    print(f"\n  (padded arm {tp:.0%} — not a length control: those clues were "
          f"written to be inferable, so some are correctly EXPLAINS)")
    print(f"\n  -> {a.out}")


if __name__ == "__main__":
    main()
