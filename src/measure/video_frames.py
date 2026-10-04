"""
video_frames.py — a slide video in, an ordered PDF of its distinct slides out.

    download(url)        -> the video file
    detect_scenes(video) -> where the screen changes, with durations
    grab_frame(scene)    -> the settled frame from each scene
    write_pdf(frames)    -> one page per slide, in order, timestamped

WHY PySceneDetect AND NOT A HAND-ROLLED HASH
Two earlier attempts failed for opposite reasons, and both failed SILENTLY:

  ffmpeg `select=gt(scene,0.25)` missed slides that build up in place. A deck
  shows the empty white panel first and then fills it with text; the frame delta
  when text arrives is tiny, so the filter never fired. It cost us the deck's
  first question, whose ANSWER slide was captured — output that still looks
  plausible is the worst kind of loss.

  A 12x12 perceptual hash could not tell two DIFFERENT question slides apart:
  measured at 9 differing bits out of 144 (6.2%) against a tolerance of 6.
  Downsampling a page of black text on a white panel destroys the only thing
  that distinguishes it. Which slides survived was luck.

PySceneDetect's AdaptiveDetector compares full-resolution HSV frame differences
against a ROLLING AVERAGE rather than a fixed threshold. During a video clip the
local baseline is high, so playback stops looking like a cut on every frame;
during a still slide the baseline is near zero, so a text change stands out.
Parameters follow the PreMind paper's settings for presentation-style video.

It runs as an external binary out of tools/.venv-scenedetect, like ffmpeg and
yt-dlp — it is a tool, not an importable dependency, so it stays out of the
project's Python environment entirely.

WHAT THIS DOES NOT DO
Deduplicate. PySceneDetect has no memory across the video: it knows a change
happened at 20:48, not that the same slide already appeared at 07:38. The deck
revisits questions constantly. Identity is a separate problem and pixels are the
wrong key for it — the same slide with a different webcam thumbnail has different
pixels and identical text.

    python3 -m src.measure.video_frames "https://youtube.com/watch?v=..." \
        --out data/video/deck.pdf
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import fitz
import numpy as np
from PIL import Image

SCENEDETECT = Path("tools/.venv-scenedetect/bin/scenedetect")
VIDEO_FORMAT = "136"          # 1280x720 video-only; 360p is too coarse for slide text
# CROP IS FOR COMPARISON ONLY, NEVER FOR WHAT WE KEEP. Cropping the saved frame
# cost real content: at 1020 wide on a 1280 video, a deck whose text ran to the
# right edge was clipped mid-word — "the son of the director g|", "such as a
# Lond|" — and 42% of the extracted gold questions carried damage the transcriber
# was blamed for. The webcam strip only needs excluding when frames are COMPARED,
# so that a speaker shifting in their seat does not read as a slide change.
COMPARE_CROP = (0, 0, 1020, 720)
ADAPTIVE_THRESHOLD = 1        # cut when a frame scores 1x the local rolling average
MIN_CONTENT_VAL = 10          # floor, so sensor noise in a static shot can't trigger
MIN_SCENE_SECONDS = 1.5       # a scene shorter than this is "brief" — see slides()
BURST_RUN = 3                 # brief scenes in a run this long are playback, not slides
SETTLE_BACK = 0.25            # grab this far BEFORE a scene ends — see grab_frame
SAME_SLIDE_MAE = 3.5          # full-res mean abs difference below this = same slide


@dataclass(frozen=True)
class Scene:
    number: int
    start: float
    end: float

    @property
    def length(self) -> float:
        return self.end - self.start

    @property
    def stamp(self) -> str:
        return f"{int(self.start) // 60:02d}:{int(self.start) % 60:02d}"


def _run(cmd: list[str]) -> None:
    subprocess.run([str(c) for c in cmd], check=True, capture_output=True)


def download(url: str, dest: Path) -> Path:
    """Fetch video-only (no audio track). Cached — skips if already present."""
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        _run(["yt-dlp", "--no-playlist", "--no-update",
              "-f", VIDEO_FORMAT, "-o", dest, url])
    return dest


def detect_scenes(video: Path) -> list[Scene]:
    """Every point where the screen changes. Full resolution, no downscaling —
    downscaling is precisely what blinded the previous attempt to text."""
    with tempfile.TemporaryDirectory() as tmp:
        _run([SCENEDETECT, "--input", video, "--crop", *COMPARE_CROP, "-d", 1,
              "detect-adaptive",
              "--threshold", ADAPTIVE_THRESHOLD,
              "--min-content-val", MIN_CONTENT_VAL,
              "list-scenes", "--filename", "scenes", "--output", tmp,
              "--skip-cuts"])
        csv_path = next(Path(tmp).rglob("scenes.csv"))
        rows = list(csv.reader(csv_path.open()))
    return [Scene(int(r[0]), float(r[3]), float(r[6]))
            for r in rows[1:] if r and r[0].isdigit()]


def slides(scenes: list[Scene], min_seconds: float = MIN_SCENE_SECONDS,
           burst: int = BURST_RUN) -> list[Scene]:
    """Scenes that are slides rather than frames of a playing video.

    DURATION ALONE IS THE WRONG TEST, and assuming otherwise lost real content:
    a 1.5s floor discarded the answer slide "A grenade (with its pin removed)",
    which was on screen for 0.96s. Quizmasters flash reveals.

    What actually separates them is BURSTINESS. A playing clip makes the detector
    cut continuously, so its brief scenes arrive in a long consecutive run; a
    flashed slide is one brief scene between two long ones. Measured on this deck:

        run of 36   40:38 -> 41:00    playback
        run of  7   18:16 -> 18:21    playback
        run of  4   18:48 -> 18:51    playback
        13 isolated brief scenes      real slides, every one

    So a brief scene is dropped only when it sits in a run of `burst` or more."""
    brief = [s.length < min_seconds for s in scenes]
    keep, i = [], 0
    while i < len(scenes):
        if not brief[i]:
            keep.append(scenes[i])
            i += 1
            continue
        run_end = i
        while run_end < len(scenes) and brief[run_end]:
            run_end += 1
        if run_end - i < burst:            # isolated flash — a real slide
            keep.extend(scenes[i:run_end])
        else:
            # A burst IS video playback — but a clip can carry a static caption
            # over it, and that caption can be the answer. Dropping the whole run
            # lost "Keanu Reeves shooting for the Bullet-Time sequence in The
            # Matrix": 36 consecutive brief scenes, because the footage beneath
            # the caption changed every frame, and the reveal went with them.
            #
            # So keep the LAST scene of the run rather than none. If the clip
            # carried no caption this costs one junk slide, which dedup or the
            # reader discards; a missed slide cannot be recovered at all.
            keep.append(scenes[run_end - 1])
        i = run_end
    return keep


def dedupe(pages: list[tuple[Scene, Path]],
           threshold: float = SAME_SLIDE_MAE) -> tuple[list, list]:
    """Drop repeat showings of a slide. -> (kept, dropped)

    A quizmaster revisits a question while discussing it, so the same slide
    appears several times. Collapsing repeats makes the deck strictly linear —
    question, clues, answer, next question — which is what lets the Q/A mapping
    be structural instead of a guess.

    FULL-RESOLUTION MEAN ABSOLUTE DIFFERENCE, not a perceptual hash. Measured on
    this deck against transcript-derived labels:

        same slide       n=  17   mean MAE  0.348   worst   0.804
        different slide  n=2128   mean MAE 56.788   closest 6.238

    A 7.8x gap with no overlap, so any threshold between them is exact.
    Perceptual hashes fail here and it is worth saying why: aHash/dHash/pHash
    downsample to 8x8-32x32 to be invariant to compression and resizing, and the
    only thing separating two question slides is the TEXT — which that
    downsampling averages away. Measured, 156 pairs of completely different
    questions collapsed to identical hashes at every size tried. The tools were
    built for "same image after re-encoding"; two frames of one slide are the
    same SOURCE PIXELS, which subtraction settles more cheaply than any hash.

    KEEP THE FIRST occurrence. The deck runs question, answer, question-again —
    so keeping the last would place a question after its own answer.
    """
    kept: list[tuple[Scene, Path]] = []
    seen: list[np.ndarray] = []
    dropped: list[tuple[Scene, Path]] = []
    for scene, path in pages:
        img = _comparable(path)
        match = next((i for i, prev in enumerate(seen)
                      if prev.shape == img.shape
                      and float(np.abs(prev - img).mean()) < threshold), None)
        if match is None:
            seen.append(img)
            kept.append((scene, path))
        else:
            dropped.append((scene, path))
    return kept, dropped


def grab_frame(video: Path, scene: Scene, dest: Path) -> Path:
    """One frame from near the END of the scene.

    The end, not the start: a slide that builds up in place is least complete at
    the moment it appears and fully rendered just before it is replaced. Backing
    off SETTLE_BACK avoids landing on the first frame of the following cut."""
    at = max(scene.start, scene.end - SETTLE_BACK)
    if not dest.exists():
        # FULL FRAME. Whatever is on screen is kept; nothing is thrown away here.
        _run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{at:.2f}",
              "-i", video, "-frames:v", 1, "-q:v", 2, dest, "-y"])
    return dest


def _comparable(path: Path) -> np.ndarray:
    """The part of a frame worth comparing: the shared screen, not the webcams.

    Frames are stored whole and compared cropped. Storing them cropped is what
    clipped slide text off the right edge; comparing them whole would let a
    speaker shifting in their chair register as a new slide."""
    img = Image.open(path).convert("L")
    x0, y0, w, h = COMPARE_CROP
    box = (x0, y0, min(x0 + w, img.width), min(y0 + h, img.height))
    return np.asarray(img.crop(box), dtype=np.float32)


def write_pdf(pages: list[tuple[Scene, Path]], dest: Path) -> Path:
    """One page per slide, in order, each footed with its timestamp so a page you
    disagree with is one click from the moment in the video."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    try:
        for scene, image_path in pages:
            with fitz.open(image_path) as image:
                rect = image[0].rect
                page = doc.new_page(width=rect.width, height=rect.height + 16)
                page.insert_image(rect, filename=str(image_path))
                page.insert_text(
                    (6, rect.height + 12),
                    f"{scene.stamp}   scene {scene.number}   {scene.length:.0f}s",
                    fontsize=8, color=(0.45, 0.45, 0.45))
        doc.save(dest)
    finally:
        doc.close()
    return dest


def build(url: str, work: Path, out: Path,
          min_seconds: float = MIN_SCENE_SECONDS) -> list[Scene]:
    video = download(url, work / "video.mp4")
    scenes = detect_scenes(video)
    kept = slides(scenes, min_seconds)
    frames_dir = work / "slides"
    frames_dir.mkdir(parents=True, exist_ok=True)
    pages = [(s, grab_frame(video, s, frames_dir / f"s{s.number:04d}.jpg")) for s in kept]
    write_pdf(pages, out)
    return kept


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Turn a slide video into an ordered PDF of its distinct slides.")
    ap.add_argument("url")
    ap.add_argument("--work", default="data/video/frames-run")
    ap.add_argument("--out", default="data/video/deck.pdf")
    ap.add_argument("--min-seconds", type=float, default=MIN_SCENE_SECONDS,
                    help="scenes shorter than this are transitions, not slides")
    args = ap.parse_args()

    work, out = Path(args.work), Path(args.out)
    video = download(args.url, work / "video.mp4")
    scenes = detect_scenes(video)
    kept = slides(scenes, args.min_seconds)
    dropped = [s for s in scenes if s.length < args.min_seconds]

    frames_dir = work / "slides"
    frames_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    for s in kept:
        pages.append((s, grab_frame(video, s, frames_dir / f"s{s.number:04d}.jpg")))
    pages, repeats = dedupe(pages)
    if repeats:
        away = frames_dir / "repeats"
        away.mkdir(exist_ok=True)
        for _, path in repeats:
            path.rename(away / path.name)
    pdf = write_pdf(pages, out)

    print(f"  scenes detected  {len(scenes):4}")
    print(f"  kept as slides   {len(kept):4}  (>= {args.min_seconds}s)")
    print(f"  dropped as playback {len(dropped):4}  (runs of >= {BURST_RUN} brief scenes)")
    brief_kept = [s for s in kept if s.length < args.min_seconds]
    print(f"  brief but KEPT   {len(brief_kept):4}  isolated flashes, e.g. "
          + ", ".join(f"{s.stamp}({s.length:.1f}s)" for s in brief_kept[:4]))
    print(f"  repeat showings  {len(repeats):4}  moved to slides/repeats/")
    print(f"  distinct slides  {len(pages):4}")
    print(f"  pdf              {pdf}  ({pdf.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
