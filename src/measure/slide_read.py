"""
slide_read.py — turn each slide image into a transcript.

Input: the slide frames written by `video_frames.py`.
Output: one record per slide — verbatim text, a one-line description of any
picture, and the question number if the slide carries one.

WHY A VLM RATHER THAN GLM-OCR
GLM-OCR reads text well but marks pictures only as `![](bbox=...)`. That is fine
for a question slide, whose content is its text, and useless for an answer slide
whose reveal IS the picture — "Gandhi's Three Monkeys" is sometimes just the
sculpture. A VLM gives text and description in one pass.

WHY TEXT AND DESCRIPTION ARE KEPT APART
They have different trustworthiness, and downstream must be able to prefer one.
Transcribed text is checkable character by character against the image.
A description is the model's account of a picture and cannot be verified so
cheaply. So the answer-selection step later prefers text and only falls back to a
description when no slide in a block carries any — and flags that block.

WHY IT DESCRIBES BUT NEVER INFERS
Asked "what is the answer here?", a VLM answers confidently for a decorative
photo too. That is the failure that has cost this project the most: `enrich.py`
fabricated 2 of 8 facts, and an LLM asked to pair questions with answers invented
3 of 15 — twice producing a CORRECT answer that appeared on no slide, which no
output-only check can catch. So the prompt asks only for what is literally
visible. Deciding which of those is the answer is a separate, auditable step.

    python3 -m src.measure.slide_read --slides data/video/frames-run/slides
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from src.llm.llm_client import LLMError, Truncated, call_zai_vision

SYSTEM = (
    "You transcribe slides from a quiz presentation. You report only what is "
    "literally on the slide. You never answer the question, never guess, and "
    "never add facts that are not printed or shown."
)

PROMPT = (
    "A quiz slide has the presenter's OWN text — a title, caption or bullets they "
    "typed in — and it may also contain PHOTOGRAPHS, which often have text inside "
    "them: signs, screenshots, book pages, watermarks, brand names.\n"
    "Output exactly three sections:\n"
    "SLIDE: the presenter's own typed text, verbatim, preserving line breaks and "
    "any leading number. Write none if there is none.\n"
    "IMAGE: one plain sentence describing what the photograph depicts — what is "
    "literally shown, not what it means. Write none if there is no photograph.\n"
    "INPHOTO: any text appearing INSIDE the photograph, verbatim. Write none if "
    "there is none."
)

WORKERS = 2          # glm-4.5v has no measured cap; DEFAULT_CONCURRENCY in the client is 2
# Escalating budgets. The first covers every slide in this deck with headroom;
# the rest exist so a denser slide widens the budget instead of losing its tail.
TOKEN_BUDGETS = (1500, 3000, 6000)


@dataclass
class Slide:
    name: str
    text: str
    image: str
    number: int | None      # the printed question number, when there is one
    in_photo: str = ""      # text INSIDE a photograph — never the presenter's own
    truncated: bool = False # the transcript is PARTIAL — text ends mid-thought

    @property
    def has_text(self) -> bool:
        return bool(self.text.strip())


_NONE = {"none", "no text", "no picture", "(none)", "n/a"}


def _split(raw: str) -> tuple[str, str, str]:
    """-> (slide text, image description, text inside the photo).

    THE THREE-WAY SPLIT IS THE POINT. An earlier version asked for "all text on
    the slide" and got the presenter's caption glued to whatever text happened to
    be inside a photograph — a tweet screenshot, "(c)2015 Disney/Pixar", the brand
    "Petzl" on climbing gear, a whole photographed textbook page. Downstream that
    is indistinguishable from a second answer slide, and it made five blocks look
    ambiguous when only the caption ever mattered. The clearest case: a slide whose
    caption read "Evolution of life from water to land" — the answer — arrived as a
    wall of encyclopedia prose, and the selector could not find the answer in it."""
    out = {"SLIDE": "", "IMAGE": "", "INPHOTO": ""}
    parts = re.split(r"^(SLIDE|IMAGE|INPHOTO):\s*", raw.strip(), flags=re.M)
    for label, body in zip(parts[1::2], parts[2::2]):
        out[label] = body.strip()
    for k, v in out.items():
        if v.lower().strip(". ") in _NONE:
            out[k] = ""
    return out["SLIDE"], out["IMAGE"], out["INPHOTO"]


def _number(text: str) -> int | None:
    """The printed question number, if the slide opens with one.

    Anchored to the FIRST line: a bare numeral at the top is the slide's own
    number, whereas '1912' inside a sentence is a fact in the question."""
    first = text.strip().splitlines()[0] if text.strip() else ""
    m = re.match(r"^\s*#*\s*(\d{1,2})\s*[.)]?\s*$", first)
    return int(m.group(1)) if m else None


def read_slide(path: Path, cache: Path) -> Slide:
    """Transcribe one slide. Cached on disk — re-runs cost nothing.

    A truncated transcript is retried at a larger budget rather than accepted:
    the whole point is a COMPLETE parse, and a slide cut off mid-sentence loses
    exactly the part that matters (the closing question). If it still truncates
    at the ceiling the record is marked `truncated`, so downstream can see that
    the text is partial instead of treating it as a short slide."""
    hit = cache / f"{path.stem}.json"
    if hit.exists():
        return Slide(**json.loads(hit.read_text()))

    raw, truncated = "", False
    for budget in TOKEN_BUDGETS:
        try:
            raw = call_zai_vision(SYSTEM, PROMPT, path, max_tokens=budget)
            break
        except Truncated as t:
            raw, truncated = t.text, True      # keep the partial, try more room
            print(f"    {path.stem}: truncated at {budget} tokens, retrying larger",
                  flush=True)
        except LLMError as e:
            # NEVER cache a failure. An earlier version turned a failed call into
            # raw = "" and wrote that to the cache, which made it permanent: eight
            # slides became blank records, two of them a question slide, and a
            # blank record is indistinguishable from a genuinely blank transition
            # frame — so nothing downstream could tell the read had failed. The
            # block that lost its anchor then swallowed the next question's
            # material. Re-raise so the caller decides, and leave no cache entry
            # behind to be trusted later.
            raise
    else:
        print(f"    {path.stem}: STILL truncated at {TOKEN_BUDGETS[-1]} tokens",
              flush=True)

    text, image, in_photo = _split(raw)
    slide = Slide(name=path.stem, text=text, image=image, number=_number(text),
                  in_photo=in_photo,
                  truncated=truncated and not raw.endswith(("none", ".", "?", "!")))
    hit.write_text(json.dumps(asdict(slide), indent=2, ensure_ascii=False))
    return slide


def read_all(slides_dir: Path, cache: Path, workers: int = WORKERS) -> list[Slide]:
    cache.mkdir(parents=True, exist_ok=True)
    paths = sorted(slides_dir.glob("*.jpg"))
    done = 0

    failed: list[str] = []

    def one(p: Path) -> Slide | None:
        nonlocal done
        try:
            s = read_slide(p, cache)
        except LLMError as e:
            failed.append(p.stem)
            print(f"    {p.stem}: FAILED — {e}", flush=True)
            s = None
        done += 1
        if done % 10 == 0:
            print(f"    read {done}/{len(paths)}", flush=True)
        return s

    with ThreadPoolExecutor(max_workers=workers) as pool:
        out = [s for s in pool.map(one, paths) if s is not None]
    if failed:
        # Loud, and NOT written to the cache — a re-run retries exactly these.
        print(f"\n  {len(failed)} slide(s) could not be read: {', '.join(failed)}")
        print("  Re-run to retry them. They are absent from the output, not blank.")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Transcribe slide images with a VLM.")
    ap.add_argument("--slides", default="data/video/frames-run/slides")
    ap.add_argument("--cache", default="data/video/frames-run/transcripts")
    ap.add_argument("--out", default="data/video/transcripts.json")
    args = ap.parse_args()

    slides = read_all(Path(args.slides), Path(args.cache))
    Path(args.out).write_text(
        json.dumps([asdict(s) for s in slides], indent=2, ensure_ascii=False))

    numbered = [s for s in slides if s.number is not None]
    with_text = [s for s in slides if s.has_text]
    with_pic = [s for s in slides if s.image]
    print(f"\n  {len(slides)} slides read")
    print(f"    carry text        {len(with_text):3}")
    print(f"    carry a picture   {len(with_pic):3}")
    print(f"    numbered          {len(numbered):3}   "
          f"sequence: {', '.join(str(s.number) for s in numbered)}")
    print(f"  -> {args.out}")


if __name__ == "__main__":
    main()
