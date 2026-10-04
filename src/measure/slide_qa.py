"""
slide_qa.py — turn slide transcripts into (question, answer) pairs.

Input: `slide_read.py` transcripts. Output: a review file of Q/A pairs, each one
traceable to the slide it was read off.

THE STRUCTURE
Question slides carry a printed number and a question mark; measured on this
deck, all 24 of them do. They are the anchors. Everything shown between one
question and the next belongs to that question: clue images, the answer slide,
sometimes a round title. So a block is:

    [question slide] [pictures / clues] ... [answer slide] ... [next question]

ROUNDS come from the numbers, with one refinement that a bare "did it decrease?"
rule misses:

    number decreases              -> new round
    same number, DIFFERENT text   -> new round   (two questions both numbered 1)
    same number, same text        -> a revisit or a build-up draft, not new

WHY THE MODEL SELECTS AND NEVER WRITES
Asked to produce the answer, an LLM given a block with no answer slide will
supply one from its own knowledge. That is not hypothetical: an earlier build
invented 3 answers out of 15, and TWICE the invention was CORRECT — "Broccoli",
"The Berlin Wall" — read off no slide at all. A correct fabrication passes every
downstream check, which makes it the most expensive error available.

So the model is handed numbered candidates and returns an INDEX. Then the
answer text is taken from that slide by us, not by it. The failure mode changes
from "invented an answer" to "picked the wrong slide", which is visible in the
output and checkable against the PDF.

VALIDATION, in order:
  1. the returned index must exist in the block
  2. the quoted answer must appear VERBATIM in that slide's transcript
  3. a block with no answer is reported as missing, never filled

    python3 -m src.measure.slide_qa --out data/video/qa_review.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from src.llm.llm_client import LLMError, call_zai, parse_json

# glm-5.3: outperforms glm-4.7 on the judge's discriminating cases at 2.6x
# the speed. Selection here is the same kind of careful reading.
MODEL = "glm-5.3"
SIMILAR = 0.60          # text overlap above which two anchors are the same question

SYSTEM = (
    "You are reading the slides of a recorded quiz, in the order they appeared "
    "on screen.\n"
    "You are given one QUESTION slide, then the slides shown after it and before "
    "the next question. Exactly one of those may be the answer reveal. The others "
    "are clue images, round titles, or repeats of the question.\n"
    "Your job is to SELECT which slide is the answer. You never write an answer "
    "yourself.\n"
    "The answer you quote MUST appear word for word in the slide you select. If "
    "you cannot quote it from the slide, that slide is not the answer.\n"
    "An answer slide often also explains WHY the answer follows — capture that "
    "separately if present.\n"
    "If none of the slides reveals the answer, return index null. Do NOT supply "
    "the answer from your own knowledge: a missing answer is a useful result, an "
    "invented one is worse than nothing.\n"
    'Output ONLY JSON: {"index": <int or null>, "answer": "<verbatim>", '
    '"why": "<verbatim explanation or empty>"}'
)


PLAUSIBLE_SYSTEM = (
    "You are shown a quiz question and a piece of text taken from a slide that "
    "followed it. Decide whether that text is the KIND OF THING the question asks "
    "for.\n\n"
    "This is NOT about whether the answer is correct. You may not know the fact, "
    "and the answer may look wrong to you — say PLAUSIBLE anyway if it is the "
    "right kind of thing. A question asking for a nickname is answered by a name, "
    "even a surprising one.\n\n"
    "Say IMPLAUSIBLE only when the text could not answer ANY question of this "
    "shape: a conference title card, a round header, a sponsor credit, 'End of "
    "slide show', a page number, or text about a completely unrelated subject.\n"
    'Output ONLY JSON: {"verdict":"PLAUSIBLE"|"IMPLAUSIBLE","why":"<one line>"}'
)


def plausible(question: str, answer: str) -> tuple[bool, str]:
    """Is this text the right KIND of thing to answer this question?

    A SHAPE check, deliberately not a correctness check. Asked whether an answer
    was RIGHT, the model refused "Berlin Wall" for the Haldeman/Ehrlichman
    nickname question — a knowledge test it could not pass without knowing both
    men had German surnames. So this asks only whether the text could answer a
    question of this shape, and says so in the prompt twice.

    It exists because the verbatim guard cannot do this job. That guard confirms
    the answer text really is on the slide it names — provenance — and a
    conference title card genuinely was: "INDUSTRY AND ALUMNI RELATIONS QuNITe
    MONTY QUIZ 3.0" was accepted as the answer to a question about motion capture.
    Provenance and plausibility are different questions and need different checks.

    Failures return PLAUSIBLE. An unreachable provider is not evidence that an
    answer is furniture, and treating it as such would silently delete pairs."""
    user = (f"QUESTION:\n{question[:900]}\n\nTEXT FROM THE FOLLOWING SLIDE:\n"
            f"{answer[:400]}\n\nIs this the kind of thing the question asks for?")
    try:
        got = parse_json(call_zai(PLAUSIBLE_SYSTEM, user, max_tokens=600,
                                  model=MODEL, thinking=True))
    except (LLMError, ValueError):
        return True, ""
    if "IMPLAUSIBLE" in str(got.get("verdict", "")).upper():
        return False, str(got.get("why", "")).strip()
    return True, ""


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", s.lower())}


def same_question(a: dict, b: dict) -> bool:
    """Two anchors showing the same question — a revisit or a build-up draft."""
    if a["number"] != b["number"]:
        return False
    wa, wb = _words(a["text"]), _words(b["text"])
    if not wa or not wb:
        return False
    return len(wa & wb) / min(len(wa), len(wb)) >= SIMILAR


def pair_batched(blocks: list[dict], slides: list[dict]) -> None:
    """Handle decks that show ALL questions, then ALL answers.

    A masterclass alternates question and answer, so a block is "everything until
    the next question". A finals round often does not: it reads out every question
    first and reveals the answers together afterwards. That layout produces a
    shape nothing else does —

        Q1 Q2 Q3 A1 A2 A3
        block(Q1) empty · block(Q2) empty · block(Q3) holds ALL THREE answers

    — so the leading questions report "no answer" and the last one is handed
    answers belonging to its predecessors. Left alone the multi-part rule could
    fire on that and concatenate other questions' answers into one, which is a
    silent mispairing rather than a visible gap.

    Pairing is POSITIONAL, and that is weaker than the rest of this module: the
    answers appearing in question order is a convention, not a structural fact.
    So it applies only when the counts match exactly, the answer text is still
    taken verbatim off its slide, and the result is marked `by: "positional"` so a
    reader can see which pairs rest on an assumption. Counts that disagree are
    left flagged rather than guessed at."""
    i = 0
    while i < len(blocks):
        run = i
        while run < len(blocks) and not blocks[run]["candidates"]:
            run += 1
        # a run of answerless questions, then one block holding the answers
        if run > i and run < len(blocks):
            answers = [j for j in blocks[run]["candidates"]
                       if slides[j]["text"].strip() and not _is_section(slides[j])]
            questions = blocks[i:run + 1]
            if len(answers) == len(questions):
                for block, j in zip(questions, answers):
                    block["batched_answer"] = j
        i = max(run + 1, i + 1)


def build_blocks(slides: list[dict]) -> list[dict]:
    """-> [{question, number, round, anchors, candidates}]"""
    anchors = [i for i, s in enumerate(slides)
               if s["number"] is not None and "?" in s["text"]]
    # group consecutive anchors that show the same question
    groups: list[list[int]] = []
    for i in anchors:
        if groups and same_question(slides[groups[-1][-1]], slides[i]):
            groups[-1].append(i)
        else:
            groups.append([i])

    blocks, rnd = [], 1
    for gi, group in enumerate(groups):
        first, last = group[0], group[-1]
        if gi:
            prev = slides[groups[gi - 1][-1]]
            cur = slides[first]
            if cur["number"] < prev["number"] or (
                    cur["number"] == prev["number"] and not same_question(prev, cur)):
                rnd += 1
        stop = groups[gi + 1][0] if gi + 1 < len(groups) else len(slides)
        # the fullest version of the question — build-up drafts are supersed
        question = max((slides[i]["text"] for i in group), key=len)
        # A NUMBERED slide is a question slide even without a question mark — some
        # are captured mid-render, before the interrogative line appears. Leaving
        # them in the candidate pool let one be chosen as an ANSWER: "10 - When
        # this sporting venue opened in the 1970s..." was quoted verbatim, so the
        # guard passed it, and a question entered the corpus as another question's
        # answer. Answer slides in these decks are never numbered.
        candidates = [j for j in range(first + 1, stop)
                      if j not in group and slides[j]["number"] is None]
        blocks.append({"round": rnd, "number": slides[first]["number"],
                       "question": question.strip(), "anchors": group,
                       "candidates": candidates})
    return blocks


def _candidate_text(s: dict) -> str:
    parts = []
    if s["text"].strip():
        parts.append(s["text"].strip())
    if s["image"]:
        parts.append(f"[picture] {s['image']}")
    if s.get("in_photo", "").strip():
        parts.append(f"[text inside the picture] {s['in_photo'].strip()}")
    return "\n".join(parts) or "(blank slide)"


def _is_section(s: dict) -> bool:
    """A round title — short, shouted, no sentence. Never an answer."""
    t = s["text"].strip()
    return bool(t) and t.isupper() and len(t) < 40


def choose_answer(block: dict, slides: list[dict]) -> dict:
    """Pick the answer slide: structurally when that is unambiguous, otherwise by
    asking the model — and always verifying the quote came from the slide named.

    THE STRUCTURAL CASE. If exactly one slide in the block carries text and is not
    a round title, it IS the reveal. Everything else between two questions is a
    clue image. Measured against the model's own picks on this deck: 9 agreements,
    0 disagreements — and it recovers a block the model refused.

    That refusal is why the rule exists. Asked which slide was the answer to
    "what nickname did Haldeman and Ehrlichman have?", with the single candidate
    reading "Berlin Wall", the model returned null and explained: "the slide does
    not explicitly state the nickname". It was checking whether the answer was
    RIGHT — a knowledge test it cannot pass without knowing both men had German
    surnames — instead of which slide was the reveal. This deck's answers are
    captions, not assertions: "The Oreos", "Broccoli", "Christmas Trees". Where
    structure already determines the answer, no judgement should be invited."""
    if "batched_answer" in block:
        j = block["batched_answer"]
        ok, why_not = plausible(block["question"], slides[j]["text"])
        if not ok:
            return {"index": j, "answer": "", "why": "", "by": "positional",
                    "problem": f"not the kind of thing the question asks for: {why_not}"}
        return {"index": j, "answer": slides[j]["text"].strip(), "why": "",
                "problem": None, "by": "positional",
                "review": [{"slide": slides[j]["name"],
                            "text": "paired by position — answers were revealed "
                                    "together, in question order"}]}

    if not block["candidates"]:
        return {"index": None, "answer": "", "why": "", "problem": "no slides after this question"}

    texted = [j for j in block["candidates"]
              if slides[j]["text"].strip() and not _is_section(slides[j])]

    # TEXT INSIDE A PHOTOGRAPH is offered as a CANDIDATE, never as a verified
    # answer. Some reveals genuinely live inside the image — "TALE of TWO CITIES /
    # HIROSHIMA / NAGASAKI" is set across a photograph — but that case was
    # validated on exactly one example and then failed badly at scale: across six
    # videos, 7 of 8 in-photo answers were junk scraped off a picture.
    #
    #     '1829 2'                             ',000 ,000 RED BUTTONS I&P'
    #     'Hunero77 I&R'                       'Karl @Karl If you look closely...'
    #
    # One hit in eight. So it surfaces the text with a problem attached rather
    # than counting as a pair: the reader can rescue the real one, and the other
    # seven never enter the corpus as answers. A weak signal promoted to a verdict
    # is how a count improves while the data gets worse.
    if not texted:
        photo = [j for j in block["candidates"]
                 if slides[j].get("in_photo", "").strip()]
        if not photo:
            return {"index": None, "answer": "", "why": "", "by": None,
                    "problem": "no answer slide in this block"}
        j = photo[0]
        return {"index": j, "answer": "", "why": "", "by": "in-photo",
                "problem": "only text inside a photo is available — "
                           f"{slides[j]['in_photo'].strip()[:80]!r} — verify by hand"}

    if len(texted) == 1:
        j = texted[0]
        ok, why_not = plausible(block["question"], slides[j]["text"])
        if not ok:
            return {"index": j, "answer": "", "why": "", "by": "structure",
                    "problem": f"not the kind of thing the question asks for: {why_not}"}
        return {"index": j, "answer": slides[j]["text"].strip(), "why": "",
                "problem": None, "by": "structure"}

    # MULTI-PART QUESTIONS have one answer slide per part, and the answer is all
    # of them — not a choice between them. The Vallarpadam church question asks
    # "What ritual? Who were these people?" and is answered across two slides:
    # "Cleaning the church courtyard with brooms" and an Anita Pratap reveal.
    # Asked to pick one, the model picked the second and was marked wrong; it was
    # not wrong, it was incomplete.
    #
    # The question's own '?' count says how many parts to expect, so when that
    # matches the number of answer slides, take them all in order.
    parts = block["question"].count("?")
    if parts > 1 and len(texted) == parts:
        return {"index": texted[0], "by": "structure", "problem": None,
                "answer": "\n".join(slides[j]["text"].strip() for j in texted),
                "why": "", "spans": [slides[j]["name"] for j in texted]}

    #
    # Asked to choose, the model picked the LATER one and quoted it faithfully,
    # so the verbatim guard passed it — a silent wrong answer. Refusing to choose
    # keeps it visible. Do not hand an ambiguous block to a model whose mistake
    # the downstream checks cannot see.
    # More than one text slide does NOT mean two answers. Measured over this deck's
    # six such blocks, four of the extras were text the VLM read INSIDE a photo — a
    # tweet screenshot, a "©2015 Disney/Pixar" watermark, the brand "Petzl" on
    # climbing gear — or deck chrome ("End of slide show", "Credits"). The model
    # picked correctly in all four. Only two blocks held genuinely competing
    # answers, and refusing all six to catch those two threw away four good pairs.
    #
    # So the model still chooses, but the block is marked for review with its
    # alternatives recorded. Silent acceptance is the thing to avoid, not the
    # model's involvement.
    review = ([{"slide": slides[j]["name"], "text": slides[j]["text"][:120]}
               for j in texted] if len(texted) > 1 else None)
    listing = "\n\n".join(
        f"--- slide {j} ---\n{_candidate_text(slides[j])[:700]}"
        for j in block["candidates"])
    user = (f"QUESTION (slide is numbered {block['number']}):\n{block['question'][:1200]}\n\n"
            f"SLIDES SHOWN AFTER IT:\n{listing}\n\nWhich slide is the answer?")
    try:
        got = parse_json(call_zai(SYSTEM, user, max_tokens=700, model=MODEL))
    except (LLMError, ValueError) as e:
        return {"index": None, "answer": "", "why": "", "problem": f"model call failed: {e}"}

    idx, answer = got.get("index"), (got.get("answer") or "").strip()
    if idx is None:
        return {"index": None, "answer": "", "why": "", "problem": "no answer slide in this block"}
    if idx not in block["candidates"]:
        return {"index": idx, "answer": answer, "why": "", "problem": "picked a slide outside the block"}

    # THE GUARD: the quote must actually be on the slide it named.
    haystack = re.sub(r"\s+", " ", _candidate_text(slides[idx])).lower()
    needle = re.sub(r"\s+", " ", answer).lower()
    if not needle or needle[:40] not in haystack:
        return {"index": idx, "answer": answer, "why": "",
                "problem": "quoted text is not on the slide it named"}
    ok, why_not = plausible(block["question"], answer)
    if not ok:
        return {"index": idx, "answer": "", "why": "", "by": "model", "review": review,
                "problem": f"not the kind of thing the question asks for: {why_not}"}
    return {"index": idx, "answer": answer, "why": (got.get("why") or "").strip(),
            "problem": None, "by": "model", "review": review}


def main() -> None:
    ap = argparse.ArgumentParser(description="Pair questions with answers from slide transcripts.")
    ap.add_argument("--transcripts", default="data/video/transcripts.json")
    ap.add_argument("--out", default="data/video/qa_review.json")
    args = ap.parse_args()

    slides = json.loads(Path(args.transcripts).read_text())
    blocks = build_blocks(slides)
    pair_batched(blocks, slides)
    print(f"  {len(blocks)} question blocks across "
          f"{max(b['round'] for b in blocks)} rounds\n", flush=True)

    out = []
    for b in blocks:
        res = choose_answer(b, slides)
        rec = {"round": b["round"], "number": b["number"], "question": b["question"],
               "answer": res["answer"], "why": res["why"],
               "from_slide": slides[res["index"]]["name"] if res["index"] is not None else None,
               "by": res.get("by"), "review": res.get("review"),
               "spans": res.get("spans"), "problem": res["problem"]}
        out.append(rec)
        flag = ("FLAG" if res["problem"] else
                "CHECK" if res.get("review") else "OK   ")
        print(f"  {flag} r{b['round']} q{b['number']:<2} "
              f"{(res['answer'] or res['problem'])[:56]!r}", flush=True)

    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    ok = [r for r in out if not r["problem"]]
    check = [r for r in ok if r.get("review")]
    print(f"\n  {len(ok)}/{len(out)} pairs verified against their slide")
    if check:
        print(f"  {len(check)} of those had more than one text slide — worth an eye:")
        for r in check:
            alts = ", ".join(a["slide"] for a in r["review"])
            print(f"    CHECK r{r['round']} q{r['number']}: chose {r['from_slide']} from {alts}")
    for r in out:
        if r["problem"]:
            print(f"    FLAG r{r['round']} q{r['number']}: {r['problem']}")
    print(f"  -> {args.out}   nothing written to the bank")


if __name__ == "__main__":
    main()
