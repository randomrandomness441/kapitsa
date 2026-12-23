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
glm-5.3 with thinking ENABLED (MODEL below; the first fit was done on glm-4.7). On the canonical negative — "known for his
distinctive red helmet" / "Daniel Ricciardo" — glm-4.5-air answers EXPLAINED and
glm-4.7 answers IDENTIFIES. Air gets worse when allowed to think: given room it
rationalises a description into an explanation, which is the hindsight trap this
measure has to survive.

    python3 -m src.llm.explanation_judge --n 20

HARDENING (audit, 2026-10-13) — none of this changes SYSTEM, so every gold number
stays comparable:
  * Verdict parse is EXACT. It used to be a substring test, so "NOT EXPLAINS" with
    a derivation scored True. Anything but the tokens EXPLAINS / SATISFIES is a
    failure (UNPARSEABLE), never a verdict.
  * EXPLAINS with an empty derivation is its own status, `downgraded_no_derivation`,
    not SATISFIES. It still scores False (the guard is unchanged) but "the code
    overruled the model" is now separable from "the model said satisfies".
  * The cache key includes model, a hash of SYSTEM, BUDGET and THINK. Rejected
    alternative: keep sha1(q|a) — then changing the prompt or model silently serves
    verdicts from the old measure. Old-format caches in data_gold/judge_cache/ stay
    readable through `legacy_key`, but score_all never reuses them for a new key.
  * The cache is written to a temp file and os.replace'd, so an interrupted write
    leaves the previous file intact instead of a truncated JSON.

PROMPT v3 (2026-10-13) — this DOES change SYSTEM, so earlier numbers (82% on gold, the
51% bank pilot) belong to the previous prompt and must be re-measured before they are
quoted next to v3 results (scripts/judge_prompt_eval.py does it). Owner's rule: a
question whose answer comes from the meaning, translation, origin, acronym, pun or
structure of a NAME is always a funda; a plain lookup never is. Evidence: in the 152
scored bank-pilot rows, only 20 of the 37 name-wordplay-tagged questions were EXPLAINS.
Alcheringa ("X is an Australian Aboriginal word meaning the eternal dreamtime") and the
Panaji question were rejected, because SATISFIES was defined as "a solver either knows
it or does not" and a name's meaning needs language knowledge. The model could already
do it when the pattern was obvious (ANUSAT, the "Switzerland" bonus, Lava -> Lahore).
  * The change: an explicit NAME DERIVATIONS clause under EXPLAINS, SATISFIES redefined
    as a LOOKUP test, and four generic worked examples (none is a bank, gold or pilot
    row, so the evaluation sets stay untouched by the prompt).
  * Rejected: a second model call to classify the mechanism first (twice the calls and
    a second unverifiable opinion); using question_types as ground truth (the label is
    noisy: Mary Kom's "Unbreakable" is tagged name-wordplay and is a lookup).
  * The guards are unchanged: the verdict still needs a non-empty derivation.

PROMPT v3.1 (2026-10-15) — owner's refinement after v3 flagged 5 of 100 plain trivia
questions. A name derivation counts only if everyday English or Hindi is enough to crack
it. v3's own derivations had leaned on Greek roots (eukaryotic = "true nucleus", Socrates'
*apologia* = defence), which assumes the audience reads Greek. Added to the NAME clause:
specialist etymology is recall; a definition that asks for its term is a lookup; counting
or listing items from stated facts is a lookup. Not hand-edited per item: the same four
checks (gold, plain trivia, padded trivia, the frozen blind set) are re-run on the new
prompt hash and the numbers are what decide.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from src.llm.llm_client import LLMError, call_zai, parse_json
from src.measure.text_integrity import check as integrity, check_deck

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
    "This includes NAME DERIVATIONS, but only those a solver can crack with everyday "
    "English or Hindi: the question gives the meaning, translation, acronym, pun or "
    "structure of a well-known name, term or title in plain words (or the name is "
    "built from ordinary English or Hindi words), and the answer is the name that "
    "carries it. Specialist etymology does NOT count: knowing that Greek karyon means "
    "nucleus or that apologia means defence is recall of a word's origin, not "
    "reasoning, so that question is SATISFIES. A definition that asks for the term it "
    "defines is also a lookup, and so is counting or listing items from facts the "
    "question already states. Put the link from the meaning to the name in the "
    "derivation.\n"
    "SATISFIES — the answer is a LOOKUP: one fact the solver retrieves, with details "
    "that only DESCRIBE, LOCATE or list attributes of it. They are not accounted for "
    "by the answer, and thinking about the setup does not connect them to it. A long "
    "description around a single retrievable fact is still a lookup.\n\n"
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
    "describe him; being Ricciardo accounts for neither.\n"
    'Q "This Himalayan kingdom\'s name means \'Land of the Thunder Dragon\' in its own '
    'language. Which country is it?" A "Bhutan" -> EXPLAINS. The question gives the '
    "meaning of the name; the name carries it (Druk Yul, thunder dragon, Bhutan's "
    "own name for itself).\n"
    'Q "Which device\'s name is the acronym of \'RAdio Detection And Ranging\'?" '
    'A "Radar" -> EXPLAINS. The name is built from the phrase given.\n'
    'Q "Which element has atomic number 79 and is the metal most associated with '
    'jewellery and the Gold Rush?" A "Gold" -> SATISFIES. A lookup: every detail '
    "describes it and none is accounted for by the answer.\n"
    'Q "Who wrote the novel Midnight\'s Children, which won the Booker Prize in '
    '1981?" A "Salman Rushdie" -> SATISFIES. A lookup of one fact.\n\n'
    "Give the DERIVATION: the steps a solver could take from the question to the "
    "answer. If no such steps exist, if the answer can only be recalled, say "
    "SATISFIES and leave the derivation empty.\n"
    'Output ONLY JSON: {"verdict":"EXPLAINS"|"SATISFIES","derivation":"<steps or empty>"}'
)


STATUSES = ("explains", "satisfies", "downgraded_no_derivation", "damaged", "media", "failed")

# Everything that defines the measure. Stored with each relabel row and mixed into
# every cache key: a changed prompt, model or budget is a different measurement.
def prompt_hash() -> str:
    return hashlib.sha1(SYSTEM.encode()).hexdigest()[:12]


def judge_version() -> str:
    """Read live (not frozen at import) so a changed constant changes the key."""
    return hashlib.sha1(
        f"{MODEL}|{prompt_hash()}|{BUDGET}|{THINK}".encode()).hexdigest()[:16]


@dataclass
class Verdict:
    explains: bool | None          # None when not scored (damaged / failed)
    status: str                    # one of STATUSES
    derivation: str = ""
    problems: list[str] = field(default_factory=list)


def judge_full(question: str, answer: str, gate: str = "video") -> Verdict:
    """Score one item and say WHY it got the score. Damaged input is refused
    before it is scored.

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
    # gate="video" (default) is the strict transcript gate every gold number was measured
    # with; gate="deck" is for PDF/PPTX bank rows (text_integrity.check_deck).
    intact = check_deck(question) if gate == "deck" else integrity(question)
    if not intact:
        if any(p.startswith("media-dependent") for p in intact.problems):
            return Verdict(None, "media", problems=list(intact.problems))   # cannot be judged from text
        return Verdict(None, "damaged", problems=list(intact.problems))

    user = f"QUESTION:\n{question[:1800]}\n\nANSWER:\n{answer[:200]}\n\nWhich holds?"
    try:
        got = parse_json(call_zai(SYSTEM, user, max_tokens=BUDGET,
                                  model=MODEL, thinking=THINK))
    except (LLMError, ValueError) as e:
        # Keep the provider's own words. A failure recorded with no reason cannot be
        # told from a flaky call, a truncation or a moderation block (2026-10-15: four
        # items failed on every batch retry yet judged fine one at a time).
        return Verdict(None, "failed", problems=[f"{type(e).__name__}: {str(e)[:200]}"])
    if not isinstance(got, dict):
        return Verdict(None, "failed", problems=["UNPARSEABLE: not a JSON object"])
    verdict = str(got.get("verdict", "")).strip().upper()
    deriv = str(got.get("derivation", "") or "").strip()
    if verdict == "EXPLAINS":
        if deriv:
            return Verdict(True, "explains", deriv)
        return Verdict(False, "downgraded_no_derivation")
    if verdict == "SATISFIES":
        return Verdict(False, "satisfies", deriv)
    return Verdict(None, "failed", problems=[f"UNPARSEABLE verdict: {verdict[:40]!r}"])


def judge(question: str, answer: str) -> tuple[bool | None, str]:
    """-> (explains, derivation). None when not scored. Kept for existing callers;
    use judge_full when the reason matters."""
    v = judge_full(question, answer)
    if v.status == "damaged":
        return None, "DAMAGED: " + "; ".join(v.problems)
    return v.explains, v.derivation


def cache_key(q: str, a: str) -> str:
    """Versioned: model, prompt hash, budget and THINK are part of the identity."""
    return hashlib.sha1(f"{judge_version()}|{q}|{a}".encode()).hexdigest()[:16]


def legacy_key(q: str, a: str) -> str:
    """The pre-hardening key. For READING old caches (data_gold/judge_cache/*,
    data_gold/bank_pilot/*) only — score_all never serves these for a new key."""
    return hashlib.sha1(f"{q}|{a}".encode()).hexdigest()[:16]


def _atomic_write(path: Path, text: str) -> None:
    """Temp file in the same directory, then os.replace: readers and an
    interrupted write see the old file or the new one, never half of either."""
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def score_all(items: list[tuple[str, str]], workers: int = WORKERS,
              cache: Path | None = None, label: str = "") -> list[dict]:
    """Score every item, printing per item and persisting per item.

    A run of this size took over half an hour with no output and no way to
    resume, three times, after the rule requiring both was written down. The
    cache is keyed on question, answer AND the judge version (see cache_key), so a
    re-run costs only what is new under the CURRENT prompt/model/budget."""
    store: dict[str, dict] = {}
    if cache and cache.exists():
        store = json.loads(cache.read_text())

    key = cache_key

    todo = [(q, a) for q, a in items if key(q, a) not in store]
    print(f"    {label}: {len(items) - len(todo)} cached, {len(todo)} to score",
          flush=True)
    done = 0
    lock = threading.Lock()

    def one(qa):
        nonlocal done
        q, a = qa
        r = judge_full(q, a)
        v = r.explains
        with lock:
            done += 1
            if v is not None:
                store[key(q, a)] = {"explains": v, "derivation": r.derivation,
                                    "status": r.status,
                                    "question": q[:110], "answer": a[:60]}
                if cache:
                    _atomic_write(cache, json.dumps(store, ensure_ascii=False))
            tag = ((r.status.upper() + (": " + r.problems[0][:90] if r.problems else ""))
                   if v is None else ('EXPLAINS' if v else r.status))
            print(f"      {done}/{len(todo)}  {tag}  {a[:40]!r}", flush=True)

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
