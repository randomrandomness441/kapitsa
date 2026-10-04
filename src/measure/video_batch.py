"""
video_batch.py — run the slide-video pipeline over a playlist.

Each video is independent: its own work directory, its own review file, its own
failures. One video that breaks does not stop the run, and a completed video is
never redone — the whole thing is resumable, which matters because a full
playlist is hours of work.

    python3 -m src.measure.video_batch --playlist URL --from 3 --to 37
    python3 -m src.measure.video_batch --playlist URL --from 3 --to 5 --dry-run

WHAT TO WATCH
`anchors` is the number that says whether the pipeline understood the deck. Every
rule here was fitted to one quiz's conventions — questions numbered on the slide,
a question mark on the anchor, answers as captions. A deck that numbers
differently produces slides but no anchors, and therefore no pairs. A run with
many slides and few anchors is not a quiet failure to be averaged away; it means
the deck's conventions differ and its rules need looking at.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from src.llm.llm_client import LLMError
from src.measure.slide_qa import build_blocks, choose_answer, pair_batched
from src.measure.slide_read import read_all
from src.measure.video_frames import (dedupe, detect_scenes, download, grab_frame,
                                      slides, write_pdf)


def playlist(url: str, tries: int = 3) -> list[tuple[int, str, str, int]]:
    """-> [(index, video_id, title, duration_seconds)]

    Retried: YouTube refuses this intermittently under load, and a single
    transient refusal here would abandon a run measured in hours."""
    for attempt in range(tries):
        try:
            out = subprocess.run(
                ["yt-dlp", "--no-update", "--flat-playlist",
                 "--print", "%(playlist_index)s|%(id)s|%(duration)s|%(title)s", url],
                capture_output=True, text=True, check=True).stdout
            break
        except subprocess.CalledProcessError:
            if attempt == tries - 1:
                raise
            time.sleep(20 * (attempt + 1))
    rows = []
    for line in out.strip().splitlines():
        parts = line.split("|", 3)
        if len(parts) == 4 and parts[0].isdigit():
            rows.append((int(parts[0]), parts[1], parts[3],
                         int(float(parts[2])) if parts[2] not in ("NA", "") else 0))
    return rows


def run_one(video_id: str, work_root: Path) -> dict:
    """Whole pipeline for one video. -> summary dict. Resumable at every stage."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    work = work_root / video_id
    done_file = work / "summary.json"
    if done_file.exists():
        return json.loads(done_file.read_text()) | {"skipped": True}

    started = time.time()
    video = download(url, work / "video.mp4")
    scenes = detect_scenes(video)
    kept = slides(scenes)

    frames_dir = work / "slides"
    frames_dir.mkdir(parents=True, exist_ok=True)
    pages = [(s, grab_frame(video, s, frames_dir / f"s{s.number:04d}.jpg"))
             for s in kept]
    pages, repeats = dedupe(pages)
    if repeats:
        away = frames_dir / "repeats"
        away.mkdir(exist_ok=True)
        for _, path in repeats:
            if path.exists():
                path.rename(away / path.name)
    write_pdf(pages, work / "deck.pdf")

    transcripts = read_all(frames_dir, work / "transcripts")
    slide_dicts = [asdict(s) for s in transcripts]
    (work / "transcripts.json").write_text(
        json.dumps(slide_dicts, indent=2, ensure_ascii=False))

    blocks = build_blocks(slide_dicts)
    pair_batched(blocks, slide_dicts)
    pairs = []
    for b in blocks:
        res = choose_answer(b, slide_dicts)
        pairs.append({
            "video_id": video_id, "round": b["round"], "number": b["number"],
            "question": b["question"], "answer": res["answer"], "why": res["why"],
            "from_slide": (slide_dicts[res["index"]]["name"]
                           if res["index"] is not None else None),
            "by": res.get("by"), "review": res.get("review"),
            "spans": res.get("spans"), "problem": res["problem"],
        })
    (work / "qa_review.json").write_text(
        json.dumps(pairs, indent=2, ensure_ascii=False))

    summary = {
        "video_id": video_id, "url": url,
        "scenes": len(scenes), "slides": len(kept), "distinct": len(pages),
        "anchors": sum(1 for s in slide_dicts
                       if s["number"] is not None and "?" in s["text"]),
        "blocks": len(blocks),
        "pairs": sum(1 for p in pairs if not p["problem"]),
        "flagged": sum(1 for p in pairs if p["problem"]),
        "minutes": round((time.time() - started) / 60, 1),
    }
    done_file.write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the video pipeline over a playlist.")
    ap.add_argument("--playlist", required=True)
    ap.add_argument("--from", dest="lo", type=int, default=1)
    ap.add_argument("--to", dest="hi", type=int, default=9999)
    ap.add_argument("--work", default="data/video/batch")
    ap.add_argument("--out", default="data/video/batch/all_pairs.json")
    ap.add_argument("--only", default="", help="comma-separated playlist indices")
    ap.add_argument("--dry-run", action="store_true", help="list what would run")
    args = ap.parse_args()

    if args.only:
        want = {int(x) for x in args.only.split(",") if x.strip()}
        items = [r for r in playlist(args.playlist) if r[0] in want]
    else:
        items = [r for r in playlist(args.playlist) if args.lo <= r[0] <= args.hi]
    total_h = sum(d for *_, d in items) / 3600
    print(f"  {len(items)} videos, {total_h:.1f} hours of footage\n")
    if args.dry_run:
        for i, vid, title, dur in items:
            print(f"    {i:>2}  {vid}  {dur//60:>4}min  {title[:62]}")
        return

    work_root = Path(args.work)
    done, failed = [], []
    for i, vid, title, dur in items:
        print(f"\n  [{i}] {title[:58]}  ({dur//60} min)", flush=True)
        try:
            s = run_one(vid, work_root)
        except (LLMError, subprocess.CalledProcessError, OSError) as e:
            failed.append({"index": i, "video_id": vid, "error": str(e)[:200]})
            print(f"      FAILED: {type(e).__name__}: {str(e)[:120]}", flush=True)
            continue
        done.append(s | {"index": i, "title": title})
        tag = " (cached)" if s.get("skipped") else f"  {s['minutes']}min"
        print(f"      {s['distinct']:>3} slides  {s['anchors']:>3} anchors  "
              f"{s['pairs']:>3} pairs  {s['flagged']} flagged{tag}", flush=True)
        if s["anchors"] == 0 and s["distinct"] > 10:
            print("      ^ NO ANCHORS — look before believing it. Either this is not "
                  "a quiz (an interview or podcast, where zero is correct), or the "
                  "deck numbers its questions differently and its rules need "
                  "extending. The transcripts say which in about a minute.", flush=True)

    every = []
    for s in done:
        f = work_root / s["video_id"] / "qa_review.json"
        if f.exists():
            every.extend(json.loads(f.read_text()))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(every, indent=2, ensure_ascii=False))

    ok = sum(1 for p in every if not p["problem"])
    print(f"\n  {len(done)} videos processed, {len(failed)} failed")
    print(f"  {ok} verified pairs  ({len(every) - ok} flagged)  -> {args.out}")
    for f in failed:
        print(f"    FAILED [{f['index']}] {f['video_id']}: {f['error'][:90]}")


if __name__ == "__main__":
    main()
