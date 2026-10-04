"""
chapter.py — {transcript, code states} become a lecture chapter, then the
compiler decides whether it ships.

Runs entirely on z.ai (glm-5.3, thinking on). Nothing here calls Claude.

WHY THREE PASSES
One call asked to teach the concept, annotate the video's code, invent further
examples, set exercises AND write trick questions produces a chapter that thins
out toward the end: the last sections get whatever output budget the earlier ones
left. Worse, it can produce nothing at all — asking for exercises AND trick
questions in a single call burned all 16000 tokens on reasoning and returned zero
visible characters, because thinking tokens are drawn from the same allowance as
the output. TEACH / EXERCISES / TRICKS each get their own budget and their own
cache, so one failing does not discard the others.

The budgets below are sized for thinking PLUS prose, which is why they look
large for the word counts they produce. A pass that returns Truncated with 0
chars is not a model failure, it is a budget that left no room to answer.

WHY THE COMPILER IS THE JUDGE
The code in a chapter came out of an OCR model reading a video frame. Confusable
characters (l/1, O/0, underscore vs space, template angle brackets) are exactly
what that step gets wrong, and a model asked to check its own transcription is
not a check — the project's principle is that at least one check must reach
outside the system. `clang++` is outside the system. A block that does not
compile does not ship.

WHAT THE COMPILE GATE IS BLIND TO
An OCR error that still compiles. `count++` read as `count--`, `<` read as `>`,
a swapped identifier of the right type — all produce valid programs that teach
the wrong thing. The gate catches syntax, never semantics. Two things narrow it:
the writing model sees the transcript AND the frames, so the narration has to
agree with the code, and any block where they disagreed is flagged rather than
quietly resolved. It is narrowed, not closed.

WHY EXAMPLES ARE RUN UNDER A TIMEOUT, NOT MARKED SAFE
A concurrency chapter is full of programs that deliberately deadlock or hang.
Asking the model to label which ones are safe to run is another self-applied
guard. Instead every program runs with a hard timeout: a deadlock demo times out,
and that timeout IS the demonstration. It gets recorded as the expected result
rather than treated as a failure.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from src.llm.llm_client import Truncated, call_zai

MODEL = "glm-5.3"

# Measured on chapter 1, not chosen. Thinking tokens come out of the same
# allowance as the prose, so the budget a pass needs tracks how hard it has to
# think, not how much it has to write:
#   teach      24000 -> 2458 words, comfortable
#   exercises  24000 -> 1664 words, comfortable
#   tricks     24000 -> TRUNCATED after 2792 chars; ~23000 went to reasoning
# Trick questions are the heaviest because each one is an interleaving analysis.
# A budget that leaves no room to answer looks exactly like a model failure, so
# these are set with headroom rather than tightly.
TEACH_BUDGET = 32000
DRILL_BUDGET = 32000
TRICKS_BUDGET = 64000
BUDGET_CEILING = 98304   # probed: z.ai accepts this for glm-5.3
RUN_TIMEOUT = 5           # seconds; a deadlock demo is expected to exceed this

CXX = ["clang++", "-std=c++20", "-pthread", "-Wall"]
TSAN = ["-fsanitize=thread", "-g"]


TEACH_SYSTEM = """You write one chapter of a C++ concurrency textbook, from a
screencast lecture. You are given the narration transcript and the code exactly
as it appeared on screen, in order, with timestamps.

Your reader wants to LEARN TO WRITE concurrent C++, not to hear about it. Weight
everything toward code.

Write GitHub-flavoured markdown. Structure:

# Chapter N — <title>

## What this chapter is for
Two or three sentences. The problem this machinery solves. Concrete.

## The idea
Explain the concept properly, in prose, with a worked example. When the lecturer
gives an analogy that helps, keep it. When the transcript is vague because it was
spoken aloud, make it precise.

## The code, line by line
Take the program built up on screen. Show it complete, then walk it. For each
significant line say what it does AND what would go wrong without it. Where the
lecturer's on-screen code has a typo or an informal comment, reproduce the code
faithfully and note the typo — do not silently correct it.

## Going further
Two or three examples that are NOT in the video, that extend the idea. These are
yours to invent. Each must be a complete program.

## Pitfalls
The specific ways this construct is misused. Show the broken version and the fix.

RULES ON CODE:
- Every ```cpp block that is meant to run must be a COMPLETE program: all
  includes, a main(). It will be compiled by clang++ -std=c++20 -pthread -Wall.
  A block that does not compile is deleted from the chapter, so do not guess.
- A block that is deliberately broken (races, deadlocks, dangling reference)
  must still COMPILE. That is the point: it is legal C++ that behaves wrongly.
- Use ```cpp for complete programs. Use ```text for output, errors, or fragments
  that are not meant to compile.
- Where behaviour is not deterministic, say so and say what varies.

Do not pad. Do not write a summary section. Do not mention the video, the
lecturer's name, or that you are working from a transcript."""


_CODE_RULES = """
RULES ON CODE:
- Every ```cpp block must be a COMPLETE program: all includes, a main(). It is
  compiled with clang++ -std=c++20 -pthread -Wall. A block that does not compile
  is deleted, so do not guess at an API.
- Deliberately broken examples must still COMPILE — legal C++ that misbehaves.
- Use ```text for expected output or for anything not meant to compile.

Do not repeat the teaching text. Do not write a summary section."""


EXERCISES_SYSTEM = """You write the exercises for a C++ concurrency textbook
chapter. You are given the chapter's teaching text.

Write GitHub-flavoured markdown continuing that chapter, starting with the
heading `## Exercises`.

Five exercises, increasing in difficulty, the last one genuinely hard. Each has:
- a task stated precisely enough that there is a right answer
- a starting point in code where that helps
- **Solution** — a complete, compilable program, plus two or three sentences on
  why it is written that way and what the tempting wrong version gets wrong
""" + _CODE_RULES


TRICKS_SYSTEM = """You write the trick questions for a C++ concurrency textbook
chapter. You are given the chapter's teaching text.

Write GitHub-flavoured markdown continuing that chapter, starting with the
heading `## Trick questions`.

Five of them. These are the heart of the chapter — a trick question is one where
the obvious answer is wrong for a reason the reader can then never unsee. For
concurrency the good ones are:
- does this deadlock, and on exactly which interleaving
- is this a data race, or merely non-deterministic ordering (they are different)
- what does this print, and is that output GUARANTEED or merely usual
- is this undefined behaviour, and which rule makes it so
- does this even compile

Each is: a code block, the question, then **Answer** with the reasoning spelled
out. Name the specific interleaving, or the specific guarantee the standard does
or does not give. Never answer with a rule of thumb.
""" + _CODE_RULES


def _states_for_prompt(states: list[dict]) -> str:
    """Code states as the model sees them: in order, timestamped, verbatim."""
    out = []
    for s in states:
        if not s.get("has_code"):
            if s.get("note"):
                out.append(f"[{s['t']:.0f}s] (no code on screen) {s['note']}")
            continue
        block = [f"[{s['t']:.0f}s] on screen:", "```cpp", s["code"], "```"]
        if s.get("console"):
            block += ["console output shown:", "```text", s["console"], "```"]
        out.append("\n".join(block))
    return "\n\n".join(out)


def _transcript_for_prompt(cues: list[dict]) -> str:
    return " ".join(c["text"] for c in cues)


def _pass(name: str, system: str, user: str, budget: int, workdir: Path) -> str:
    """One cached generation pass, with the budget raised on truncation.

    Cached on success only — a Truncated or transport error propagates rather
    than leaving a short file behind that a later run would mistake for finished
    work.

    WHY THE BUDGET DOUBLES RATHER THAN BEING SET HIGHER
    How much a pass thinks scales with how much material it is given, and that
    varies threefold across these videos: chapter 1 offers 16 code states and
    writes comfortably in 24000, chapter 2 offers 35 and returned ZERO visible
    characters at 32000. Any single constant is read off one chapter and wrong
    for the others — the project's rule is that a value measured once is a
    sample. So the failure is detected and answered instead of predicted:
    Truncated with little or no output means reasoning consumed the allowance,
    and the only fix is more allowance.

    Capped at BUDGET_CEILING so a pathological prompt fails loudly rather than
    escalating forever.
    """
    path = workdir / f"{name}.md"
    if path.exists():
        print(f"  {name}: cached", flush=True)
        return path.read_text()

    while True:
        print(f"  {name}: writing (glm-5.3, thinking, budget {budget})...", flush=True)
        try:
            out = call_zai(system, user, max_tokens=budget, model=MODEL,
                           thinking=True, timeout=1200)
            break
        except Truncated:
            if budget >= BUDGET_CEILING:
                raise
            budget = min(budget * 2, BUDGET_CEILING)
            print(f"  {name}: truncated — reasoning used the whole allowance; "
                  f"retrying at {budget}", flush=True)

    path.write_text(out)
    print(f"  {name}: {len(out.split())} words", flush=True)
    return out


def write_chapter(data: dict, n: int, title: str, workdir: Path) -> str:
    """Three cached passes → the chapter's markdown, before the compile gate."""
    teach = _pass(
        "teach", TEACH_SYSTEM,
        f"Chapter {n}. Title: {title}\n\n"
        f"=== NARRATION TRANSCRIPT ===\n{_transcript_for_prompt(data['transcript'])}\n\n"
        f"=== CODE ON SCREEN, IN ORDER ===\n{_states_for_prompt(data['states'])}",
        TEACH_BUDGET, workdir)

    ctx = f"Chapter {n}. Title: {title}\n\n=== THE CHAPTER SO FAR ===\n{teach}"
    exercises = _pass("exercises", EXERCISES_SYSTEM, ctx, DRILL_BUDGET, workdir)
    tricks = _pass("tricks", TRICKS_SYSTEM, ctx, TRICKS_BUDGET, workdir)

    return "\n\n".join(x.strip() for x in (teach, exercises, tricks))


# ── the gate ──────────────────────────────────────────────────────────────────

_BLOCK = re.compile(r"```cpp\n(.*?)```", re.S)


def check_blocks(md: str, codedir: Path) -> list[dict]:
    """Compile every ```cpp block; run the ones that build. Reports per block.

    Never reports a failure as a pass and never as an empty result: every block
    gets a record with an explicit status.
    """
    codedir.mkdir(parents=True, exist_ok=True)
    results = []
    for i, code in enumerate(_BLOCK.findall(md), 1):
        src = codedir / f"ex{i:02d}.cpp"
        src.write_text(code)
        rec = {"n": i, "file": src.name, "lines": code.count("\n")}

        # A block with no main() is a fragment quoted for discussion, not a
        # program. Compiling it as one reports "expected unqualified-id" at 1:1,
        # which says the gate applied the wrong test — not that the code is
        # wrong. The prompt asks for complete programs; whether a block IS one
        # is decided here rather than taken on the model's word.
        if not re.search(r"\bmain\s*\(", code):
            rec["fragment"] = True
            rec["compiles"] = None       # not "did not compile" — never tested
            results.append(rec)
            continue

        binp = src.with_suffix("")
        cc = subprocess.run(CXX + [str(src), "-o", str(binp)],
                            capture_output=True, text=True)
        rec["compiles"] = cc.returncode == 0
        if cc.returncode != 0:
            rec["error"] = cc.stderr.strip()[:600]
            results.append(rec)
            continue
        if cc.stderr.strip():
            rec["warnings"] = cc.stderr.strip()[:400]

        try:
            run = subprocess.run([str(binp)], capture_output=True, text=True,
                                 timeout=RUN_TIMEOUT)
            rec["ran"] = True
            rec["exit"] = run.returncode
            rec["stdout"] = run.stdout[:400]
            if run.returncode != 0:
                rec["stderr"] = run.stderr.strip()[:300]
        except subprocess.TimeoutExpired:
            # Expected for deadlock and infinite-wait demonstrations. Recorded as
            # what it is, not as a failure.
            rec["ran"] = False
            rec["timeout"] = True

        results.append(rec)
    return results


def tsan_check(src: Path) -> dict:
    """Build one program under ThreadSanitizer and run it. Used to DEMONSTRATE a
    race rather than assert one — tsan reports the two conflicting accesses."""
    binp = src.with_name(src.stem + "_tsan")
    cc = subprocess.run(CXX + TSAN + [str(src), "-o", str(binp)],
                        capture_output=True, text=True)
    if cc.returncode != 0:
        return {"built": False, "error": cc.stderr.strip()[:300]}
    try:
        run = subprocess.run([str(binp)], capture_output=True, text=True,
                             timeout=RUN_TIMEOUT * 4)
        out = run.stderr
        return {"built": True, "race": "WARNING: ThreadSanitizer" in out,
                "report": out[:800]}
    except subprocess.TimeoutExpired:
        return {"built": True, "timeout": True}


def report(results: list[dict]) -> str:
    progs = [r for r in results if not r.get("fragment")]
    frags = len(results) - len(progs)
    ok = sum(bool(r["compiles"]) for r in progs)
    lines = [f"  blocks: {ok}/{len(progs)} programs compile"
             + (f", {frags} fragments not compiled" if frags else "")]
    for r in progs:
        if not r["compiles"]:
            lines.append(f"    FAIL {r['file']}: "
                         f"{r.get('error', '').splitlines()[0] if r.get('error') else '?'}")
        elif r.get("timeout"):
            lines.append(f"    {r['file']}: timed out (deadlock/wait demo?)")
        elif r.get("exit"):
            lines.append(f"    {r['file']}: exit {r['exit']}")
    return "\n".join(lines)


if __name__ == "__main__":
    md = Path(sys.argv[1]).read_text()
    res = check_blocks(md, Path(sys.argv[2]))
    print(report(res))
    print(json.dumps(res, indent=1))
