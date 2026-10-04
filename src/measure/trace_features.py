"""
trace_features.py — measure HOW a model reasons toward an answer, not whether it
gets there.

The premise, from the insight-problem literature and from NazoNazo's finding that
models often generate the right answer inside a trace and then fail to endorse
it: solving by RETRIEVAL and solving by DERIVATION should leave different
footprints in the reasoning, even when both arrive at the same answer.

Five features per trace:

  1. first_hit     normalised position of the first correct-answer mention.
                   0 = named immediately (retrieval), 1 = only at the very end.
  2. candidates    how many distinct answers were floated before settling.
  3. markers       impasse / backtrack / warmth / rejection counts.
  4. length        trace length in characters.
  5. requote       how much of the question text is quoted back — does the trace
                   return to the clues to re-check them?

Sampling follows the design: n=20 at temperature 0.7 to see the spread of
candidates, plus one deterministic run at temperature 0.

WHY KEYWORDS FIRST AND NOT AN LLM CLASSIFIER
Keyword counting is crude but it is mechanical, identical across conditions, and
cannot invent what it did not see. Every measurement in this project that
delegated judgement to a model has needed re-doing. If the keyword lists prove
too brittle the fallback is a classifier — but only after the crude version has
shown the effect exists.

THIS IS NOT A JUDGE. It produces features. Whether they separate funda from
trivia is the open question, and it needs a control: the same measurement over
known trivia, or the comparison is meaningless.

    python3 -m src.measure.trace_features --n 20
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from src.llm.llm_client import LLMError, call_zai

MODEL = "glm-4.5-air"

SYSTEM = (
    "You are solving a quiz question. Think aloud, step by step, showing the "
    "reasoning you actually use — including guesses you consider and reject. "
    "Then end with a final line 'ANSWER: <your answer>'."
)

MARKERS = {
    "impasse":   ["hmm", "not sure", "unclear", "tricky", "difficult", "stuck",
                  "hard to say", "i don't know", "no idea", "puzzling"],
    "backtrack": ["wait", "actually", "on second thought", "reconsider", "但",
                  "however", "but no", "scratch that", "let me rethink", "hold on"],
    "warmth":    ["that fits", "makes sense", "aha", "of course", "that would explain",
                  "this matches", "consistent with", "that's it", "clicks"],
    "rejection": ["doesn't fit", "does not fit", "can't be", "cannot be", "rule out",
                  "unlikely", "not it", "that's wrong", "doesn't work"],
}
HEDGE = ["could be", "might be", "maybe", "perhaps", "possibly", "i think",
         "my guess", "candidate", "one option", "another option"]


@dataclass
class Trace:
    first_hit: float | None      # None = the answer never appears in the trace
    candidates: int
    impasse: int
    backtrack: int
    warmth: int
    rejection: int
    length: int
    requote: float
    correct: bool


def _ngrams(text: str, n: int = 5) -> set[str]:
    w = re.findall(r"[a-z]{3,}", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def features(trace: str, question: str, answer: str) -> Trace:
    low = trace.lower()
    key = answer.lower().strip()
    # first mention of the answer, as a fraction of the way through the trace
    pos = low.find(key[:28]) if key else -1
    first_hit = (pos / len(trace)) if pos >= 0 and trace else None

    q_grams = _ngrams(question)
    requote = (len(q_grams & _ngrams(trace)) / len(q_grams)) if q_grams else 0.0

    counts = {k: sum(low.count(w) for w in words) for k, words in MARKERS.items()}
    final = re.search(r"ANSWER:\s*(.+)", trace, re.I)
    said = (final.group(1).strip().lower() if final else "")

    return Trace(
        first_hit=first_hit,
        candidates=sum(low.count(h) for h in HEDGE),
        impasse=counts["impasse"], backtrack=counts["backtrack"],
        warmth=counts["warmth"], rejection=counts["rejection"],
        length=len(trace),
        requote=requote,
        correct=bool(key) and key[:22] in said,
    )


def run_one(question: str, answer: str, temperature: float) -> Trace | None:
    try:
        trace = call_zai(SYSTEM, question, max_tokens=900,
                         temperature=temperature, model=MODEL)
    except LLMError:
        return None
    return features(trace, question, answer)


def profile(question: str, answer: str, n: int) -> dict:
    """n samples at 0.7 for the candidate spread, plus one deterministic run."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        hot = [t for t in pool.map(lambda _: run_one(question, answer, 0.7), range(n)) if t]
    cold = run_one(question, answer, 0.0)
    if not hot:
        return {}

    def avg(f):
        vals = [getattr(t, f) for t in hot if getattr(t, f) is not None]
        return st.mean(vals) if vals else None

    return {
        "hit_rate":    st.mean([t.correct for t in hot]),
        "first_hit":   avg("first_hit"),
        "never_named": st.mean([t.first_hit is None for t in hot]),
        "candidates":  avg("candidates"),
        "impasse":     avg("impasse"),
        "backtrack":   avg("backtrack"),
        "warmth":      avg("warmth"),
        "rejection":   avg("rejection"),
        "length":      avg("length"),
        "requote":     avg("requote"),
        "cold_correct": bool(cold and cold.correct),
        "n": len(hot),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Reasoning-trace features, funda vs trivia.")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--qa", default="data/video/qa_review.json")
    ap.add_argument("--out", default="data/video/trace_features.json")
    args = ap.parse_args()

    funda = [(r["question"], r["answer"]) for r in
             json.loads(Path(args.qa).read_text()) if not r["problem"]]

    stress = Path("/private/tmp/claude-501/-Users-sourav-Documents-fundaquiz/"
                  "f7f9de7c-9488-4ec5-8faf-dea9fa64071c/scratchpad/stress.json")
    trivia = []
    if stress.exists():
        import sqlite3
        from src.generate.store import BANK_DB
        b = sqlite3.connect(BANK_DB)
        qids = [p["qid"] for p in json.loads(stress.read_text())["padded"]][:len(funda)]
        trivia = b.execute(
            f"SELECT question_text, answer FROM questions WHERE id IN "
            f"({','.join(map(str, qids))})").fetchall()

    out = {}
    for label, items in (("funda", funda), ("trivia", trivia)):
        rows = []
        for q, a in items:
            p = profile(q, a, args.n)
            if p:
                p["question"] = q[:70]
                rows.append(p)
                print(f"  {label:6} hit={p['hit_rate']:.2f} "
                      f"first_hit={p['first_hit'] if p['first_hit'] is None else round(p['first_hit'],2)} "
                      f"cand={p['candidates']:.1f} back={p['backtrack']:.1f} "
                      f"{q[:44]!r}", flush=True)
        out[label] = rows

    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print()
    fields = ["hit_rate", "first_hit", "never_named", "candidates", "impasse",
              "backtrack", "warmth", "rejection", "length", "requote"]
    print(f"  {'feature':12} {'FUNDA':>10} {'TRIVIA':>10}")
    for f in fields:
        def m(rows):
            v = [r[f] for r in rows if r.get(f) is not None]
            return st.mean(v) if v else float("nan")
        print(f"  {f:12} {m(out['funda']):10.2f} {m(out.get('trivia', [])):10.2f}")
    print(f"\n  n={args.n} at T=0.7 plus 1 at T=0   ->  {args.out}")


if __name__ == "__main__":
    main()
