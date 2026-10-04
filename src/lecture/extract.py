"""
extract.py — a screencast lecture video becomes {transcript, code states}.

Runs entirely on z.ai (glm). Nothing here calls Claude.

WHY SAMPLING AND NOT SCENE DETECTION
The quiz pipeline uses PySceneDetect because quiz slides CUT: one slide replaces
another and the frame difference spikes. A coding screencast does the opposite —
the instructor types, and the screen changes one character at a time. Scene
detection sees no cut and reports one long scene for a whole build-up, which is
precisely the failure that lost a deck's first question: content that arrives
gradually is invisible to a detector that watches for discontinuity.

So: sample at a fixed interval and decide what to keep by comparing frames, not
by trusting a detector's notion of a boundary.

WHY THE LAST FRAME OF A STABLE RUN
A frame grabbed mid-typing shows half a statement, which will not compile and is
not what was taught. The interesting frame is the one where the editor has gone
quiet — the settled state. A run of near-identical consecutive samples IS that
quiet period, and its last frame is the most complete version of it.

WHY THE FRAME IS NEVER CROPPED
`CROP = (0, 0, 1020, 720)` was read off a single frame of a single video and
written as a module constant. Videos are wider than that. Slide text past x=1020
was silently clipped on 88% of one video's questions and six checking stages
passed it, because every check compared a clipped artifact to another clipped
artifact. Frames are stored WHOLE here. Cropping, if it ever returns, applies to
comparison only and never to what is kept.

WHY THE THRESHOLD IS MEASURED PER VIDEO
"Thresholds are read off measured distributions, never chosen." The quiz
pipeline's MAE cutoff of 3.5 was measured on quiz slides — flat backgrounds,
large text, hard cuts. An IDE screencast has a different noise floor entirely
(video compression on a dark syntax-highlighted background, a blinking cursor, a
scrolling minimap). `noise_floor()` measures this video's own distribution and
derives the cutoff from it; nothing is inherited from the quiz work.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from src.llm.llm_client import LLMError, call_zai_vision

SAMPLE_EVERY = 3.0          # seconds between samples
VLM_MODEL = "glm-4.5v"
OCR_BUDGET = 3000

# A blinking text cursor, video compression shimmer and an anti-aliased glyph
# edge all move a few pixel values. A single new CHARACTER of code moves far
# more. The gap between those two populations is what noise_floor() measures;
# this multiplier says how far above the noise a change must sit to count as
# content rather than shimmer. It is a margin on a measured value, not a
# threshold in its own right.
NOISE_MARGIN = 6.0


# ── frames ────────────────────────────────────────────────────────────────────

def sample_frames(video: Path, dest: Path) -> list[tuple[float, Path]]:
    """Every SAMPLE_EVERY seconds, one WHOLE frame. Resumable: skips what exists."""
    dest.mkdir(parents=True, exist_ok=True)
    existing = sorted(dest.glob("f_*.jpg"))
    if existing:
        print(f"  frames: {len(existing)} already extracted", flush=True)
    else:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(video),
             "-vf", f"fps=1/{SAMPLE_EVERY}", "-q:v", "2",
             str(dest / "f_%05d.jpg"), "-y"],
            check=True)
        existing = sorted(dest.glob("f_*.jpg"))
        print(f"  frames: {len(existing)} extracted", flush=True)
    # ffmpeg numbers from 1; frame N covers the sample at (N-1)*SAMPLE_EVERY.
    return [(i * SAMPLE_EVERY, p) for i, p in enumerate(existing)]


def _gray(path: Path) -> np.ndarray:
    """Whole frame, greyscale. Downscaled 2x for speed only — the comparison is
    still over the entire image, so nothing outside a crop box can be missed."""
    img = Image.open(path).convert("L")
    return np.asarray(img.resize((img.width // 2, img.height // 2)), dtype=np.float32)


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


def noise_floor(diffs: list[float]) -> float:
    """This video's own still-frame noise, read off its distribution.

    In a screencast most consecutive sample pairs show nothing happening — the
    instructor is talking over unchanged code. Those pairs are the noise
    population and they dominate, so the median of all consecutive diffs IS the
    noise level. Frames where something happened sit in the upper tail.

    Returns the median. The caller scales it by NOISE_MARGIN.

    BLIND TO: a video where the screen genuinely changes on most samples (a
    continuous animation, a fast scroll throughout). There the median is not
    noise and this over-estimates the floor, dropping real states. calibrate()
    prints the distribution so that case is visible rather than silent.
    """
    return float(np.median(diffs)) if diffs else 0.0


def settled_states(frames: list[tuple[float, Path]]) -> tuple[list[tuple[float, Path]], dict]:
    """Keep the last frame of each visually-quiet run that differs from the
    previous keeper by more than the measured noise floor.

    Returns (kept, stats) — stats carries the measured distribution so a run can
    be inspected rather than trusted.
    """
    if len(frames) < 2:
        return frames, {"n_frames": len(frames), "note": "too few to measure"}

    grays = [_gray(p) for _, p in frames]
    diffs = [mae(grays[i - 1], grays[i]) for i in range(1, len(grays))]
    floor = noise_floor(diffs)
    cutoff = floor * NOISE_MARGIN

    stats = {
        "n_frames": len(frames),
        "noise_floor_median": round(floor, 3),
        "cutoff": round(cutoff, 3),
        "diff_p50": round(float(np.percentile(diffs, 50)), 3),
        "diff_p90": round(float(np.percentile(diffs, 90)), 3),
        "diff_p99": round(float(np.percentile(diffs, 99)), 3),
        "diff_max": round(max(diffs), 3),
        "frac_above_cutoff": round(sum(d > cutoff for d in diffs) / len(diffs), 3),
    }

    # Walk forward. A frame ends a quiet run when the NEXT sample differs by more
    # than the cutoff; that last-quiet frame is the settled state worth keeping.
    kept: list[tuple[float, Path]] = []
    last_kept_gray = None
    for i in range(len(frames)):
        moving_next = i + 1 < len(frames) and diffs[i] > cutoff
        if moving_next:
            continue                      # still typing; wait for it to settle
        if last_kept_gray is None or mae(last_kept_gray, grays[i]) > cutoff:
            kept.append(frames[i])
            last_kept_gray = grays[i]

    stats["n_kept"] = len(kept)
    return kept, stats


# ── transcript ────────────────────────────────────────────────────────────────

_TS = re.compile(r"(\d\d):(\d\d):(\d\d)\.(\d\d\d) --> ")
_TAG = re.compile(r"<[^>]+>")


def parse_vtt(path: Path) -> list[tuple[float, str]]:
    """YouTube auto-caption VTT → [(start_seconds, line)], rolling repeats removed.

    Auto-captions repeat each line across cues as the caption scrolls, so a naive
    parse yields every sentence three or four times. Keeping a line only the
    first time it is seen collapses that back to what was actually said.
    """
    out: list[tuple[float, str]] = []
    seen: set[str] = set()
    start = 0.0
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _TS.match(raw)
        if m:
            h, mi, s, ms = (int(g) for g in m.groups())
            start = h * 3600 + mi * 60 + s + ms / 1000
            continue
        line = _TAG.sub("", raw).strip()
        if not line or line.startswith(("WEBVTT", "Kind:", "Language:")):
            continue
        if line in seen:
            continue
        seen.add(line)
        out.append((start, line))
    return out


def transcript_window(cues: list[tuple[float, str]], t0: float, t1: float) -> str:
    return " ".join(txt for ts, txt in cues if t0 <= ts < t1)


# ── OCR ───────────────────────────────────────────────────────────────────────

# NOT JSON. The payload IS source code, so it contains literal newlines, quotes
# and backslashes — exactly the characters a JSON string must escape. Asking the
# model to escape them is a guard the model applies to itself, and it failed on
# the fifth frame of the first video: a raw newline inside "code" broke the
# parse. Delimited blocks cannot be broken by their own contents, so the
# constraint is enforced by the parser instead of requested in the prompt.
OCR_SYSTEM = (
    "You transcribe a frame from a C++ programming screencast.\n\n"
    "Return the code on screen EXACTLY as written — same identifiers, same "
    "spacing, same punctuation, same line breaks. Do not fix bugs, do not "
    "complete unfinished lines, do not reformat, do not add includes that are "
    "not visible. The code may be deliberately wrong; that is usually the "
    "lesson.\n\n"
    "Watch the characters that are easy to confuse: underscore vs space, l vs "
    "1, O vs 0, and the direction of angle brackets in templates.\n\n"
    "Answer in EXACTLY this form, with these marker lines alone on their own "
    "lines. Write nothing before or after it:\n\n"
    "HAS_CODE: yes|no\n"
    "###CODE\n"
    "<the source code verbatim, or empty if none>\n"
    "###CONSOLE\n"
    "<terminal or output-pane text, or empty>\n"
    "###NOTE\n"
    "<anything else visible: a slide title, a diagram, an arrow, a highlight>\n\n"
    "HAS_CODE is no when the frame shows a title card, a talking head, a slide "
    "with only prose, or an empty editor."
)


def _parse_blocks(raw: str, label: str) -> dict:
    """Delimited response → dict. Raises rather than guessing at a broken shape."""
    if "###CODE" not in raw or "HAS_CODE:" not in raw:
        raise LLMError(f"{label}: response missing markers | {raw[:120]!r}")
    head, _, rest = raw.partition("###CODE")
    code, _, rest = rest.partition("###CONSOLE")
    console, _, note = rest.partition("###NOTE")
    has = re.search(r"HAS_CODE:\s*(yes|no)", head, re.I)
    if not has:
        raise LLMError(f"{label}: HAS_CODE unreadable | {head[:80]!r}")
    return {
        "has_code": has.group(1).lower() == "yes",
        "code": code.strip("\n"),
        "console": console.strip(),
        "note": note.strip(),
    }


def read_frame(path: Path) -> dict:
    """One frame → its code. NEVER caches a failure: an exception propagates.

    An earlier version of the quiz reader turned a failed call into raw = "" and
    wrote that to the cache. Eight slides became blank records that looked like
    legitimately empty slides, and two of them were question anchors. A failure
    must stay distinguishable from an empty result.
    """
    raw = call_zai_vision(OCR_SYSTEM, "Transcribe this frame.", path,
                          max_tokens=OCR_BUDGET, model=VLM_MODEL)
    return _parse_blocks(raw, path.name)


# ── per-video driver ──────────────────────────────────────────────────────────

def extract(video: Path, vtt: Path, workdir: Path) -> dict:
    """video + captions → {transcript, states}. Resumable per frame."""
    workdir.mkdir(parents=True, exist_ok=True)
    out_path = workdir / "extract.json"
    if out_path.exists():
        print(f"  {workdir.name}: already extracted", flush=True)
        return json.loads(out_path.read_text())

    frames = sample_frames(video, workdir / "frames")
    kept, stats = settled_states(frames)
    print(f"  settled states: {stats['n_kept']} of {stats['n_frames']} "
          f"(noise floor {stats['noise_floor_median']}, cutoff {stats['cutoff']})",
          flush=True)

    cues = parse_vtt(vtt)
    print(f"  transcript: {len(cues)} lines", flush=True)

    cache = workdir / "ocr"
    cache.mkdir(exist_ok=True)
    states = []
    for i, (ts, path) in enumerate(kept, 1):
        cached = cache / f"{path.stem}.json"
        if cached.exists():
            got = json.loads(cached.read_text())
        else:
            print(f"  [{i}/{len(kept)}] reading {path.name} @ {ts:.0f}s", flush=True)
            got = read_frame(path)
            cached.write_text(json.dumps(got, indent=1))
        got["t"] = ts
        got["frame"] = path.name
        states.append(got)

    with_code = [s for s in states if s.get("has_code")]
    print(f"  {len(with_code)} of {len(states)} states contain code", flush=True)

    result = {
        "video": video.name,
        "stats": stats,
        "transcript": [{"t": t, "text": x} for t, x in cues],
        "states": states,
    }
    out_path.write_text(json.dumps(result, indent=1))
    return result


def calibrate(video: Path, workdir: Path) -> None:
    """Print the measured diff distribution without running any OCR.

    Exists so the threshold can be READ off this video rather than assumed. If
    frac_above_cutoff is near 1.0 the median is not measuring noise and the
    keeper rule does not apply to this footage — see noise_floor()'s BLIND TO.
    """
    frames = sample_frames(video, workdir / "frames")
    _, stats = settled_states(frames)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    calibrate(Path(sys.argv[1]), Path(sys.argv[2]))
