"""
gemini_youtube_prototype.py — Extract Q/A pairs from a YouTube quiz video using Gemini.

Approach: fetch the transcript text via youtube-transcript-api, then send to Gemini.
This is more reliable than passing the YouTube URL directly (that feature is still preview/flaky).

Usage:
    export GEMINI_API_KEY="your-key-here"
    python gemini_youtube_prototype.py --url "https://youtube.com/watch?v=VIDEO_ID"

Install:
    pip install google-genai youtube-transcript-api pandas
"""

import argparse
import json
import os
import re
import sys

import pandas as pd
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()   # repo-root .env -> GEMINI_API_KEY (never hardcode it)


# ── Prompt ──────────────────────────────────────────────────────────────────

EXTRACT_PROMPT = """
This is a transcript from a YouTube quiz video. A quizmaster presents funda-style questions and reveals correct answers.

A funda question gives clues that lead to a well-known answer without naming it directly.
Example clue: "King Genseric cancelled a peace treaty... his tribe's name became synonymous with deliberate destruction"
Example answer: Vandalism

Your task: extract ALL question-answer pairs from this transcript.

Rules:
1. question_text: the full clue text — keep everything, do not summarise
2. answer: the CONFIRMED correct answer revealed by the quizmaster — not a wrong audience guess
3. Confirmation signals: "the answer is", "correct", "yes", "that's right", "well done"
4. Skip purely image/visual questions ("look at the image", "identify this person on screen") — no text clues
5. Skip intro, sponsor messages, and outro
6. For connect rounds (multiple clues → one answer), treat all clues as one question_text
7. The transcript has no punctuation and is lowercase — read for meaning, not formatting
8. confidence: 0.0–1.0 — how certain both the clue AND confirmed answer are present

Return ONLY a JSON array:
[
  {"question_text": "...", "answer": "...", "confidence": 0.90},
  {"question_text": "...", "answer": "...", "confidence": 0.85}
]

If nothing found: []

Transcript:
"""


# ── Transcript fetch ─────────────────────────────────────────────────────────

def get_video_id(url: str) -> str:
    match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    if not match:
        print(f"ERROR: Could not parse video ID from: {url}")
        sys.exit(1)
    return match.group(1)


def fetch_transcript(video_id: str) -> str:
    """Fetch transcript and return as a single clean text block.
    Compatible with youtube-transcript-api v1.x (instance-based API).
    """
    from youtube_transcript_api import YouTubeTranscriptApi, NoTranscriptFound

    print(f"Fetching transcript for video: {video_id}")

    def seg_text(s) -> str:
        # v1.x returns Snippet objects (s.text); v0.x returned dicts (s["text"])
        return (s.text if hasattr(s, "text") else s["text"]).strip()

    ytt = YouTubeTranscriptApi()
    try:
        segments = ytt.fetch(video_id, languages=["en", "en-IN", "en-GB"])
    except NoTranscriptFound:
        try:
            tl = ytt.list(video_id)
            auto = tl.find_generated_transcript(["en", "en-IN", "en-GB"])
            segments = auto.fetch()
        except Exception as e:
            print(f"ERROR: No transcript available for this video: {e}")
            print("The video may not have captions, or they may be disabled.")
            sys.exit(1)

    # Merge all segments into one readable text block
    text = " ".join(seg_text(s) for s in segments if seg_text(s))
    word_count = len(text.split())
    print(f"  Got {len(segments)} segments, ~{word_count} words")
    return text


# ── Extraction ───────────────────────────────────────────────────────────────

def extract_qa(client: genai.Client, transcript: str, model: str) -> list[dict]:
    """Send transcript text to Gemini and extract Q/A pairs."""
    print(f"Extracting with {model}...")

    # Gemini has a large context window — send the full transcript in one shot
    # Truncate only for extremely long videos (2h+)
    MAX_CHARS = 120_000
    if len(transcript) > MAX_CHARS:
        print(f"  Long transcript ({len(transcript)} chars) — truncating to {MAX_CHARS}")
        transcript = transcript[:MAX_CHARS]

    response = client.models.generate_content(
        model=model,
        contents=EXTRACT_PROMPT + transcript,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )

    raw = response.text.strip()

    try:
        pairs = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("["), raw.rfind("]") + 1
        if start == -1:
            print("No JSON found in response. Raw output:")
            print(raw[:500])
            return []
        pairs = json.loads(raw[start:end])

    return [
        {
            "question_text": p["question_text"].strip(),
            "answer":        p["answer"].strip(),
            "confidence":    float(p.get("confidence", 0.8)),
        }
        for p in pairs
        if isinstance(p, dict)
        and p.get("question_text", "").strip()
        and p.get("answer", "").strip()
        and float(p.get("confidence", 0)) >= 0.65
    ]


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url",   required=True, help="YouTube video URL (must be public)")
    parser.add_argument("--out",   default="",    help="Output CSV path (optional)")
    parser.add_argument("--model", default="gemini-3.1-flash-lite",
                        help="Gemini model (default: gemini-3.1-flash-lite)")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: Set your API key first:")
        print("  export GEMINI_API_KEY='your-key-here'")
        sys.exit(1)

    client = genai.Client(api_key=api_key)
    vid_id = get_video_id(args.url)

    # Step 1: fetch transcript
    transcript = fetch_transcript(vid_id)

    # Step 2: extract Q/A
    pairs = extract_qa(client, transcript, args.model)

    # Step 3: print results
    print(f"\n{'='*50}")
    print(f"Extracted {len(pairs)} Q/A pairs")
    print(f"{'='*50}\n")

    for i, p in enumerate(pairs, 1):
        print(f"[{i}] Answer: {p['answer']}  (conf={p['confidence']:.2f})")
        print(f"     Q: {p['question_text'][:120]}{'...' if len(p['question_text']) > 120 else ''}")
        print()

    if not pairs:
        print("No pairs extracted. Things to check:")
        print("  - Does the video actually reveal answers?")
        print("  - Are answers spoken aloud (not just shown on screen)?")
        print("  - Try --model gemini-3.5-flash for better quality")
        sys.exit(0)

    # Step 4: save
    out_path = args.out or f"yt_{vid_id}.csv"
    df = pd.DataFrame(pairs)
    df["source"]    = vid_id
    df["has_image"] = False
    df = df[["question_text", "answer", "source", "confidence", "has_image"]]
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} pairs → {out_path}")
    print(f"Next: python review.py {out_path}")


if __name__ == "__main__":
    main()
