"""
video_sweep.py — an independent second opinion on which slides a video contains.

Samples the video on a clock, ignoring scene detection entirely, dedups with the
same full-resolution MAE rule, and diffs the result against the slides the
pipeline actually produced. Anything the sweep finds that the pipeline lacks is a
MISSED SLIDE — the only failure in this pipeline that cannot be seen in its own
output.

WHY A SECOND METHOD AT ALL
PySceneDetect works by comparing adjacent frames, so it is blind to a cut hidden
inside high motion. That blind spot cost a real answer: "Keanu Reeves shooting
for the Bullet-Time sequence in The Matrix" is a static caption over a playing
clip, the footage beneath it changed every frame, and the whole 36-scene run was
discarded as playback. The sweep compares nothing — it grabs frames on a clock —
so that blind spot does not exist for it.

The sweep has the opposite weakness: a slide shown for less than the sample
interval can fall between samples. The grenade reveal was on screen 0.96s. So
neither method dominates, and the diff between them is the useful artefact.

READING THE OUTPUT
It over-reports wherever the screen is MOVING, because MAE dedup cannot collapse
frames whose pixels genuinely differ. Run over the full 55 minutes it flagged 25
frames in two clusters, and neither was a missed slide:

    00:08-00:58   the pre-quiz webcam gallery, people shifting in frame
    40:38-40:56   one Matrix clip, the SAME caption over different footage

So a cluster of consecutive flagged frames means motion; an ISOLATED flagged
frame is the one to look at. Every flagged frame is written out, so deciding
which it is takes a glance rather than an argument.

    python3 -m src.measure.video_sweep --every 2
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.measure.video_frames import COMPARE_CROP, SAME_SLIDE_MAE


def _grey(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def sweep(video: Path, out_dir: Path, every: int,
          threshold: float = SAME_SLIDE_MAE) -> list[tuple[float, Path, np.ndarray]]:
    """Every `every` seconds, deduped. -> [(seconds, frame path, greyscale)]"""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not any(out_dir.glob("*.jpg")):
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(video),
             # cropped ONLY because these frames are compared, never kept
             "-vf", f"crop={COMPARE_CROP[2]}:{COMPARE_CROP[3]}:"
                    f"{COMPARE_CROP[0]}:{COMPARE_CROP[1]},fps=1/{every}",
             "-q:v", "3", str(out_dir / "w%05d.jpg"), "-y"], check=True,
            capture_output=True)

    distinct: list[tuple[float, Path, np.ndarray]] = []
    for i, path in enumerate(sorted(out_dir.glob("*.jpg"))):
        img = _grey(path)
        if not any(prev.shape == img.shape
                   and float(np.abs(prev - img).mean()) < threshold
                   for _, _, prev in distinct):
            distinct.append((i * every, path, img))
    return distinct


def missing(distinct, slides_dir: Path, threshold: float = SAME_SLIDE_MAE):
    """Sweep slides the pipeline does not have. Repeats count as 'have' — they
    were seen and deliberately collapsed, not missed."""
    have = [_grey(p) for p in sorted(slides_dir.glob("*.jpg"))]
    have += [_grey(p) for p in sorted((slides_dir / "repeats").glob("*.jpg"))]
    out = []
    for seconds, path, img in distinct:
        best = min((float(np.abs(h - img).mean()) for h in have
                    if h.shape == img.shape), default=float("inf"))
        if best >= threshold:
            out.append((seconds, path, best))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify no slides were missed.")
    ap.add_argument("--video", default="data/video/frames-run/video.mp4")
    ap.add_argument("--slides", default="data/video/frames-run/slides")
    ap.add_argument("--every", type=int, default=2, help="seconds between samples")
    ap.add_argument("--keep", default="", help="dir to write sweep frames to (default: temp)")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(args.keep) if args.keep else Path(tmp) / "sweep"
        distinct = sweep(Path(args.video), out_dir, args.every)
        gaps = missing(distinct, Path(args.slides))

        print(f"  sampled every {args.every}s  ->  {len(distinct)} distinct slides")
        print(f"  pipeline has                    "
              f"{len(list(Path(args.slides).glob('*.jpg')))} slides "
              f"(+ repeats)")
        if not gaps:
            print("\n  NOTHING MISSED — every slide the sweep found is in the pipeline.")
            return
        print(f"\n  {len(gaps)} slide(s) the pipeline does NOT have:")
        for seconds, path, best in gaps:
            print(f"    {int(seconds)//60:02d}:{int(seconds)%60:02d}  "
                  f"closest pipeline slide is {best:6.1f} MAE away   {path.name}")
        if not args.keep:
            print("\n  (re-run with --keep DIR to write these frames out and look at them)")


if __name__ == "__main__":
    main()
