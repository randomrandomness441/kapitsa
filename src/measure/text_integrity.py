"""
text_integrity.py — is this question text intact enough to reason about?

WHY THIS EXISTS
The explanation judge scored 60% on the gold fundas, and the shortfall was not
the judge. The questions it failed carried 9x the transcription damage of the
ones it passed (mean damage 1.8 vs 0.2). It was being handed text like:

    "This institution ... do permit photography within its confines"
        the slide says does NOT permit — the meaning is inverted
    "What was the away kit's d"
        truncated mid-word; the question has no ask left
    "a researcher in Basic Medical Sciences in a with 3 million people"
        "in a nation with 3 million people" — Jamaica, the entire clue, is gone

No judge can derive an answer from a question whose key clause is missing or
negated, so those items fail by construction and the score measures transcript
quality rather than question quality.

THE RULE THAT FOLLOWS
Check integrity BEFORE evaluating, and report a damaged item as damaged rather
than as a failed evaluation. A benchmark that silently includes broken text
produces numbers that look like measurements and are not.

WHAT IS CHECKED
Only mechanical signals — no model, no judgement:
  * a dangling single letter ("the away kit's d", "in a with", "am Indians")
  * text that stops without terminal punctuation
  * an interrogative that never arrives — no '?' and no imperative ask
  * a truncation flag carried over from the transcriber
  * absurdly short text for a question slide

These catch damage, not meaning. A question can pass every check and still be
poorly transcribed; the checks establish a floor, not correctness.

    python3 -m src.measure.text_integrity --file data_gold/major_questions.json
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from src.llm.llm_client import LLMError, call_zai, parse_json

# Single letters that are real words. Anything else standing alone is the
# wreckage of a word the transcriber dropped.
REAL_SINGLE = {"a", "i"}

# UPPERCASE single letters are the quiz convention for a masked subject or an
# option label ("X is a town...", "1. X – 1983", "shot at D"), not damage.
# Before this distinction the letter rule refused 704 of 1,860 bank fundas —
# the bank's house style, read as clipping. Lowercase singles remain wreckage
# ("the director g of"). Stated blind spot: a clipped word whose surviving
# fragment happens to be uppercase now passes this rule.

# Fragments seen in the damaged gold questions: a word cut to its first letters.
KNOWN_STUBS = re.compile(
    r"\b(am|wh|inve|measurem|inclu|becau|throu|govern|repres|particip)\b(?!\w)", re.I)

ASK = re.compile(r"\?|\b(name the|identify|what|which|who|why|how|where|when)\b", re.I)

# glm-4.5-air, and NOT a stronger model. Measured on six real damaged questions
# and six clean ones from the gold set:
#
#     glm-4.5-air   caught 5/6   0/6 false alarms    43s
#     glm-5.3       caught 1/6   0/6 false alarms   118s
#
# Reasoning is a LIABILITY here. Asked whether text is intact, glm-5.3 with
# thinking reconstructs what the sentence must have meant and reports on the
# reconstruction; glm-4.5-air reads the surface and sees that the English is
# broken. The mirror of the judge, where glm-4.5-air rationalises a description
# into an explanation and glm-5.3 does not. Noticing an ABSENCE and reasoning
# about a MEANING want different models.
# glm-5.3-flash. Multimodal, and measured to catch 6/6 real damaged questions
# with a proofreading prompt. An earlier pin to glm-4.5-air rested on a wrong
# conclusion: with a READABILITY prompt glm-5.3 caught only 1/6, which was read as
# incapacity. It was obedience — that prompt said "even if the wording is odd" and
# "quiz questions are deliberately indirect, that is not damage", excusing the
# exact signal. The stronger model followed the bad instruction more faithfully.
READS_MODEL = "glm-5.3-flash"

# Asks for SPECIFIC broken spans, not a verdict. A verdict is unfalsifiable; a
# quoted span can be checked against the text. Severity is graded because the
# proofreader otherwise reports style — a missing article before "early 16th
# century" is not damage, a missing verb in "What in the human body?" is.
READS_SYSTEM = (
    "You proofread text transcribed from slide images. Transcription drops words "
    "and cuts lines off mid-word.\n\n"
    "Find every place a WORD IS MISSING OR CUT OFF:\n"
    "  - a word reduced to a fragment ('the director g of', 'a Lond where')\n"
    "  - a missing verb or auxiliary ('What in the human body?', 'after it "
    "completely renovated')\n"
    "  - subject-verb disagreement caused by a dropped word ('this institution do "
    "permit')\n"
    "  - a sentence that stops mid-thought\n\n"
    "IGNORE entirely: missing articles, comma placement, capitalisation, unusual "
    "phrasing, obscure subject matter, blanks like ______ (deliberate), and "
    "anything that is merely stylistic. Quiz questions are written indirectly on "
    "purpose; that is not damage.\n\n"
    'Output ONLY JSON: {"errors":[{"quote":"<the exact broken span>",'
    '"problem":"<the missing or cut word>"}]}'
)


@dataclass
class Integrity:
    ok: bool
    problems: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.ok


def reads_as_a_question(text: str) -> Integrity:
    """The check the mechanical rules cannot make: does this text HOLD TOGETHER?

    Every rule above looks for a trace — a stranded letter, a missing full stop.
    A word deleted cleanly leaves no trace: "the son of the director of the
    Nigerian Broadcasting Corporation" is missing "general" and passes all six.
    Only reading it catches that, so this runs LAST, over text already known to be
    mechanically sound, and asks whether the sentences hold and the question asks
    for something identifiable.

    Deliberately NOT asked: is this a good question, is it hard, do you know the
    answer. Quiz questions withhold their subject on purpose and a model asked to
    judge quality will call obscurity damage.

    A failed call returns intact — an unreachable provider is not evidence that a
    question is broken, and treating it as such would quietly delete data."""
    try:
        got = parse_json(call_zai(READS_SYSTEM, f"QUESTION:\n{text[:1800]}",
                                  max_tokens=2000, model=READS_MODEL))
    except (LLMError, ValueError):
        return Integrity(ok=True)
    errors = [e for e in got.get("errors", []) if isinstance(e, dict) and e.get("quote")]
    if errors:
        first = f"{errors[0].get('quote','')[:40]!r} — {errors[0].get('problem','')[:60]}"
        return Integrity(False, [f"missing words ({len(errors)}): {first}"])
    return Integrity(ok=True)


def check(text: str, *, truncated: bool = False, min_chars: int = 60,
          read: bool = False) -> Integrity:
    """Mechanical integrity check on a question's text.

    `read=True` adds the LLM pass, which only runs when the mechanical checks are
    already clean — no point asking a model to read text we know is clipped."""
    t = " ".join((text or "").split())
    problems: list[str] = []

    if len(t) < min_chars:
        problems.append(f"too short ({len(t)} chars)")

    # NOT preceded by an apostrophe. \b treats an apostrophe as a word boundary, so
    # a plain scan matches the s in "Gandhi's" and "the band's" — 8 of 20 flags on
    # the gold set were possessives, not damage, inflating the measured damage
    # rate from 25% to 42% and with it a correlation reported off the back of it.
    strays = [w for w in re.findall(r"(?<![\w'’])\b[A-Za-z]\b", t)
              if w.lower() not in REAL_SINGLE and not w.isupper()]
    if strays:
        problems.append(f"dangling letters: {', '.join(strays[:5])}")

    stubs = KNOWN_STUBS.findall(t)
    if stubs:
        problems.append(f"word stubs: {', '.join(sorted(set(s.lower() for s in stubs))[:5])}")

    if t and not re.search(r"[.?!]$", t):
        problems.append("ends without terminal punctuation")

    if not ASK.search(t):
        problems.append("no interrogative — the question never asks anything")

    if truncated:
        problems.append("transcriber reported truncation")

    if problems:
        return Integrity(False, problems)
    return reads_as_a_question(t) if read else Integrity(ok=True)


# ── the DECK gate ────────────────────────────────────────────────────────────
# `check` above was built for VIDEO transcripts: a hardcoded crop clipped slide text
# mid-word, so it refuses anything that looks cut (no '?', no final full stop, a stray
# letter, the stub "am"). Deck text (PDF/PPTX) fails differently, and on the bank that
# gate refused 574 of 1,848 questions (31%) that were intact (2026-10-15, read by hand):
#   303 "no interrogative"   plot one-liners ("Wife cheats on and with her husband.") whose
#                            round header is missing, and imperatives the regex lacks (ID, Give)
#   241 "no terminal punct." ends in ")", a closing quote, a list item
#    66 stub "am"            the English word: "What am I talking about?"
#    60 dangling letters     list markers a. b) v., "i.e.", "e-book", "y-axis"
# So the deck gate refuses ONLY evident damage and names media dependence honestly.
# Blind spot, stated: a question truncated at its END with no marker passes this gate.
_DECK_STUBS = re.compile(
    r"\b(wh|inve|inclu|becau|throu|govern|repres|particip|measurem)\b(?!\w)", re.I)
_MEDIA = re.compile(
    r"\b(audio|listen(?:ing)? to|the following (?:song|clip|tune|sound|video|image|picture|photo)s?|"
    r"(?:image|images|picture|pictures|photo|photos) follow|next slide|this (?:clip|audio))\b", re.I)
_DECK_LETTER_OK = {"a", "i", "x"}          # x: "5 x 3"


def check_deck(text: str) -> Integrity:
    """Integrity gate for DECK-extracted questions. Refuses: fewer than 3 words; a lone
    lowercase letter between spaces ("the director g of"); a known word stub (not "am");
    and media dependence (audio / "the following song" / "image follows"), reported as
    `media-dependent` so the caller records it as such, never as a failed judgement."""
    t = " ".join((text or "").split())
    problems: list[str] = []
    if len(t.split()) < 3:
        problems.append(f"too short ({len(t.split())} words)")
    # a WHOLE whitespace-delimited token that is one lowercase letter. Letters with
    # punctuation attached (a. b) i.e.) or a hyphen (e-book, y-axis) are not matched.
    strays = [m.group(1) for m in re.finditer(r"(?<!\S)([a-z])(?!\S)", t)
              if m.group(1) not in _DECK_LETTER_OK]
    if strays:
        problems.append(f"dangling letters: {', '.join(strays[:5])}")
    stubs = _DECK_STUBS.findall(t)
    if stubs:
        problems.append(f"word stubs: {', '.join(sorted(set(s.lower() for s in stubs))[:5])}")
    media = _MEDIA.search(t)
    if media:
        problems.append(f"media-dependent: {media.group(0).lower()}")
    return Integrity(False, problems) if problems else Integrity(ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Check question text integrity.")
    ap.add_argument("--file", default="data_gold/major_questions.json")
    ap.add_argument("--field", default="question")
    ap.add_argument("--read", action="store_true",
                    help="also ask an LLM whether each question holds together")
    ap.add_argument("--out", default="", help="write a filtered clean set here")
    a = ap.parse_args()

    rows = json.loads(Path(a.file).read_text())
    clean, damaged = [], []
    for r in rows:
        res = check(r.get(a.field, ""), truncated=bool(r.get("truncated")),
                    read=a.read)
        print(f"    {len(clean) + len(damaged) + 1}/{len(rows)}", flush=True)
        (clean if res.ok else damaged).append((r, res))

    print(f"  {len(rows)} items: {len(clean)} intact, {len(damaged)} damaged "
          f"({len(damaged)/max(len(rows),1):.0%})\n")
    for r, res in damaged[:12]:
        print(f"  [{r.get('id', '?')}] {'; '.join(res.problems)}")
        print(f"      {' '.join(r[a.field].split())[:110]}")
    if len(damaged) > 12:
        print(f"  ... and {len(damaged) - 12} more")

    if a.out:
        Path(a.out).write_text(json.dumps([r for r, _ in clean], indent=2,
                                          ensure_ascii=False))
        print(f"\n  -> {a.out}  ({len(clean)} intact items)")


if __name__ == "__main__":
    main()
