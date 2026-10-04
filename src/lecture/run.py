"""
run.py — the whole playlist, one video at a time, resumable at every stage.

    python3 -m src.lecture.run              # all 10
    python3 -m src.lecture.run 3            # just chapter 3
    python3 -m src.lecture.run 3 7          # chapters 3 through 7

Runs entirely on z.ai (glm). Nothing here calls Claude.

ONE VIDEO AT A TIME, DELIBERATELY. The concurrency semaphore in llm_client is
per-PROCESS while the z.ai quota is per-ACCOUNT, so two of these running at once
would exceed a limit neither process can see (issue #30). The work is
embarrassingly parallel and still runs serially until that is fixed.

RESUMABLE AT EVERY STAGE because this takes hours. Each stage writes a file and
skips itself if that file exists: the download, each sampled frame, each frame's
OCR, each of the three writing passes, and the finished chapter. Re-running after
a failure costs only what did not finish.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from src.lecture.chapter import check_blocks, report, write_chapter
from src.lecture.extract import extract

PLAYLIST = "https://www.youtube.com/playlist?list=PL5jc9xFGsL8E12so1wlMS0r0hTQoJL74M"
RAW = Path("data_lecture/raw")
WORK = Path("data_lecture/work")
OUT = Path("docs/cpp_concurrency")

# Chapter titles. The video titles are terse ("Thread Management"); these say
# what the chapter actually covers, which is what the writing model is steered by.
TITLES = {
    1:  "Introduction — Threads, join and detach",
    2:  "Thread Management — ownership, moving, and how many to run",
    3:  "Data Race and Mutex — protecting shared state",
    4:  "Deadlock — how it happens and how to avoid it",
    5:  "unique_lock and Lazy Initialization — deferred and once-only locking",
    6:  "Condition Variable — waiting without spinning",
    7:  "future, promise and async() — getting a value back from a thread",
    8:  "Using Callable Objects — what a thread can actually run",
    9:  "packaged_task — binding work to a future",
    10: "Review and Time Constraints — timeouts across the whole library",
}


def fetch(n: int) -> tuple[Path, Path]:
    """Download video n and its captions if not already present."""
    video = RAW / f"{n:02d}.mkv"
    vtts = sorted(RAW.glob(f"{n:02d}.en*.vtt"))
    if video.exists() and vtts:
        return video, vtts[0]
    RAW.mkdir(parents=True, exist_ok=True)
    print(f"  downloading video {n}...", flush=True)
    subprocess.run(
        ["yt-dlp", "-f", "bv*[height<=1080]+ba/b",
         "--write-auto-subs", "--sub-langs", "en-orig,en", "--sub-format", "vtt",
         "--merge-output-format", "mkv", "-q",
         "-o", str(RAW / "%(playlist_index)02d.%(ext)s"),
         "--playlist-items", str(n), PLAYLIST],
        check=True)
    vtts = sorted(RAW.glob(f"{n:02d}.en*.vtt"))
    if not video.exists() or not vtts:
        raise RuntimeError(f"video {n}: download produced no {video.name} or no captions")
    return video, vtts[0]


def slug(n: int) -> str:
    title = TITLES[n].split("—")[0].strip().lower()
    return f"{n:02d}_" + "".join(c if c.isalnum() else "_" for c in title).strip("_")


def build(n: int) -> dict:
    """One chapter, end to end. Returns its gate summary."""
    t0 = time.time()
    print(f"\n=== chapter {n}: {TITLES[n]} ===", flush=True)
    work = WORK / f"{n:02d}"
    dest = OUT / f"{slug(n)}.md"

    video, vtt = fetch(n)
    data = extract(video, vtt, work)
    md = write_chapter(data, n, TITLES[n], work)

    results = check_blocks(md, work / "code")
    print(report(results), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    dest.write_text(md)
    (work / "gate.json").write_text(json.dumps(results, indent=1))

    ok = sum(r["compiles"] for r in results)
    print(f"  wrote {dest} ({len(md.split())} words) in {time.time() - t0:.0f}s",
          flush=True)
    return {"chapter": n, "words": len(md.split()),
            "blocks": len(results), "compile": ok, "path": str(dest)}


def main() -> None:
    args = [int(a) for a in sys.argv[1:]]
    if not args:
        chapters = list(TITLES)
    elif len(args) == 1:
        chapters = [args[0]]
    else:
        chapters = list(range(args[0], args[1] + 1))

    summary = []
    for n in chapters:
        try:
            summary.append(build(n))
        except Exception as e:
            # Loud, recorded as a failure, and the run continues. A chapter that
            # died must never be indistinguishable from one that produced nothing
            # to say.
            print(f"  chapter {n} FAILED: {type(e).__name__}: {e}", flush=True)
            summary.append({"chapter": n, "error": f"{type(e).__name__}: {e}"})

    print("\n=== summary ===", flush=True)
    for s in summary:
        if "error" in s:
            print(f"  {s['chapter']:2d}  FAILED  {s['error'][:80]}", flush=True)
        else:
            print(f"  {s['chapter']:2d}  {s['words']:5d} words  "
                  f"{s['compile']}/{s['blocks']} blocks compile", flush=True)
    Path("data_lecture/summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
