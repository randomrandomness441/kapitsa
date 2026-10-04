"""
judge_bridge_test.py — validate the BRIDGE criterion before it touches the real
judge.

THE CHANGE UNDER TEST
The current prompt grants EXPLAINS when any path from question to answer
exists ("a solver could have reasoned to it"). That credits spoon-fed paths:
Pascal's row 5 with the construction rule stated in the text scores EXPLAINS
because the path exists — but there is nothing to SOLVE. The circuit's
standard (user, 2026-09-17): a funda has an aha — the solver must supply at
least one step. Operationalised: the derivation must contain a BRIDGE — a
step the question does not state. Stated rule / stated definition / named
list → SATISFIES regardless of path.

GUARD IN CODE, not the model (the empty-derivation lesson): EXPLAINS requires
verdict + derivation + bridge, and the bridge must not be lifted verbatim
from the question.

POPULATIONS (user-scoped, no full re-run):
  1. data_gold/major_questions.json  — must HOLD ~82% EXPLAINS
  2. the 86 padded-trivia EXPLAINS   — must COLLAPSE toward ~0
Caches are new files; the v1 caches are untouched (different measure).

    python3 -m scripts.judge_bridge_test
"""

import json
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.llm.llm_client import LLMError, call_zai, parse_json
from src.measure.text_integrity import check as integrity

MODEL = "glm-5.3"
THINK = True
BUDGET = 6000
WORKERS = 2

OUT_DIR = Path("data_gold/bank_pilot")

SYSTEM = (
    "You are given a quiz question and its answer. Decide which of two "
    "relationships holds.\n\n"
    "EXPLAINS — the answer ACCOUNTS FOR the details in the question, AND the "
    "path from question to answer crosses a BRIDGE: at least one step the "
    "solver supplies that the question does not state — an inference, an "
    "association, a mechanism not given in the text. That unstated step is "
    "the aha.\n"
    "SATISFIES — the answer is simply the thing being asked for, OR a path "
    "exists but every step of it is explicitly present in the question: a "
    "rule stated, a definition given, a list named, a computation applying a "
    "stated rule. A spoon-fed path is not an aha.\n\n"
    "Ignore length and detail. A long question full of description still "
    "SATISFIES; a short question can EXPLAIN.\n"
    "Examples:\n"
    'Q "Groundlings paid a penny... the money was gathered in a particular '
    'manner and kept safe. What term originated from this?" A "Box Office" '
    '-> EXPLAINS. Bridge: the money box was kept in a room, and the room '
    "took the box's name — the question never says 'box'.\n"
    'Q "Pascal\'s Triangle: each row begins and ends with 1, interior entries '
    'formed by adding adjacent numbers from the row above. What numbers are '
    'in the 5th row?" A "1 4 6 4 1" -> SATISFIES. A path exists, but the '
    "construction rule is stated; applying it is arithmetic, not a bridge.\n"
    'Q "This Australian driver, known for his distinctive red helmet... Who '
    'won the 2018 Monaco Grand Prix?" A "Daniel Ricciardo" -> SATISFIES. He '
    "IS the winner; the details describe him.\n\n"
    "Give the DERIVATION: the steps from question to answer. Then name the "
    "BRIDGE: the single step the solver supplies that the question does not "
    "state. If every step is stated in the question, or the answer can only "
    "be recalled, say SATISFIES and leave both empty.\n"
    'Output ONLY JSON: {"verdict":"EXPLAINS"|"SATISFIES","derivation":"<steps '
    'or empty>","bridge":"<the unstated step, or empty>"}'
)


def _norm(t: str) -> str:
    return re.sub(r"\W+", " ", t.lower()).strip()


def judge_bridge(question: str, answer: str) -> tuple[bool | None, str, str]:
    """-> (explains, derivation, bridge). None verdict = call failed."""
    if not integrity(question):
        return None, "", ""
    user = f"QUESTION:\n{question[:1800]}\n\nANSWER:\n{answer[:200]}\n\nWhich holds?"
    try:
        got = parse_json(call_zai(SYSTEM, user, max_tokens=BUDGET,
                                  model=MODEL, thinking=THINK))
    except (LLMError, ValueError):
        return None, "", ""
    verdict = str(got.get("verdict", "")).upper()
    deriv = str(got.get("derivation", "")).strip()
    bridge = str(got.get("bridge", "")).strip()
    if "EXPLAIN" in verdict and deriv and bridge and _norm(bridge) not in _norm(question):
        return True, deriv, bridge
    if "SATISF" in verdict or "EXPLAIN" in verdict:
        return False, deriv, bridge
    return None, "", ""


def score(items: list[tuple[str, str]], cache_path: Path, label: str) -> list[dict]:
    store: dict[str, dict] = {}
    if cache_path.exists():
        store = json.loads(cache_path.read_text())
    def key(q, a):
        return hashlib.sha1(f"{q}|{a}".encode()).hexdigest()[:16]
    todo = [(q, a) for q, a in items if key(q, a) not in store]
    print(f"  {label}: {len(items) - len(todo)} cached, {len(todo)} to score", flush=True)
    done, lock = 0, __import__("threading").Lock()

    def one(qa):
        nonlocal done
        q, a = qa
        v, d, b = judge_bridge(q, a)
        with lock:
            done += 1
            if v is not None:
                store[key(q, a)] = {"explains": v, "derivation": d, "bridge": b,
                                    "question": q[:110], "answer": a[:60]}
                cache_path.write_text(json.dumps(store, ensure_ascii=False))
            print(f"    {done}/{len(todo)}  "
                  f"{'FAILED' if v is None else ('EXPLAINS' if v else 'satisfies')}"
                  f"  {a[:40]!r}", flush=True)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(one, todo))
    return [store[key(q, a)] for q, a in items if key(q, a) in store]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. gold Major's fundas — must HOLD
    major = json.loads(Path("data_gold/major_questions.json").read_text())
    items = [(x["question"], x["answer"]) for x in major]
    rows = score(items, OUT_DIR / "bridge_major.json", "major_42")
    n = len(rows)
    ex = [r for r in rows if r["explains"]]
    print(f"\n  MAJOR  n={n}  EXPLAINS {len(ex)} ({len(ex)/max(n,1):.0%})   [v1 was 82%]")
    print("  fundas that FLIPPED to satisfies (the failures to read):")
    for r in rows:
        if not r["explains"] and r["derivation"]:
            print(f"    {r['answer'][:40]!r}")

    # 2. the 86 padded EXPLAINS — must COLLAPSE
    c = json.loads((OUT_DIR / "trivia_padded.json").read_text())
    pads = [json.loads(l) for l in open("data_gold/bank_trivia_padded_v2.jsonl")]
    def key(q, a):
        return hashlib.sha1(f"{q}|{a}".encode()).hexdigest()[:16]
    was_ex = [p for p in pads
              if key(p["padded"], p["answer"]) in c
              and c[key(p["padded"], p["answer"])]["explains"]]
    items = [(p["padded"], p["answer"]) for p in was_ex]
    rows = score(items, OUT_DIR / "bridge_padded86.json", "padded_was_explains")
    n = len(rows)
    ex = [r for r in rows if r["explains"]]
    print(f"\n  PADDED(was EXPLAINS)  n={n}  still EXPLAINS {len(ex)} "
          f"({len(ex)/max(n,1):.0%})   [must collapse toward 0]")
    print("  survivors, with their claimed bridges (read these):")
    for r in ex:
        print(f"    A: {r['answer'][:35]!r}")
        print(f"       bridge: {r['bridge'][:160]}")


if __name__ == "__main__":
    main()
