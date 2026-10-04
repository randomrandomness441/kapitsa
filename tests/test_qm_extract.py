"""
test_qm_extract.py — Verify QM name extraction from the first slide of a quiz PDF.

Run this on ONE PDF first to confirm QM detection works before running batch_extract.py.

Usage:
    python test_qm_extract.py --pdf quiz_data/india_quiz_finals.pdf
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()   # repo-root .env -> GEMINI_API_KEY (never hardcode it)

API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL   = "gemini-3.1-flash-lite"

QM_EXTRACT_PROMPT = """
Look at the FIRST 1-2 slides of this quiz presentation PDF.

Find the quiz club name, college name, quizmaster name, or event attribution.
It is usually on the cover/title slide as one of:
  - A club logo with text (e.g. "Quiz Club IIT Jodhpur")
  - "Quiz by: <name>" or "QM: <name>"
  - A college or event name
  - A team or society name

Return ONLY valid JSON:
{
  "qm_name": "the detected name exactly as written",
  "found_on_slide": 1,
  "confidence": 0.95,
  "raw_text_seen": "paste the relevant text you found on that slide"
}

If you cannot find any attribution: {"qm_name": null, "found_on_slide": null, "confidence": 0.0, "raw_text_seen": ""}
"""


def upload_pdf(client, pdf_path):
    print(f"Uploading {pdf_path.name}...")
    f = client.files.upload(file=str(pdf_path), config={"mime_type": "application/pdf"})
    while f.state.name == "PROCESSING":
        print("  Waiting...")
        time.sleep(2)
        f = client.files.get(name=f.name)
    if f.state.name == "FAILED":
        raise RuntimeError(f"Upload failed: {f.state}")
    print(f"  Uploaded OK")
    return f


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Path to a single quiz PDF")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"ERROR: File not found: {args.pdf}")
        sys.exit(1)

    client = genai.Client(api_key=API_KEY)
    pdf_file = upload_pdf(client, pdf_path)

    print(f"\nAsking Gemini to find QM name on first slide...")
    response = client.models.generate_content(
        model=MODEL,
        contents=[pdf_file, QM_EXTRACT_PROMPT],
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )

    raw = response.text.strip()
    print(f"\nRaw response:\n{raw}\n")

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        print("ERROR: Could not parse JSON response")
        sys.exit(1)

    print("=" * 50)
    qm = result.get("qm_name")
    if qm:
        print(f"✓ QM name found    : {qm}")
        print(f"  Found on slide   : {result.get('found_on_slide')}")
        print(f"  Confidence       : {result.get('confidence')}")
        print(f"  Text seen        : {result.get('raw_text_seen', '')[:200]}")
    else:
        print("✗ QM name NOT detected — batch_extract.py will use --qm fallback")
        print(f"  Raw text seen    : {result.get('raw_text_seen', '')[:200]}")
    print("=" * 50)


if __name__ == "__main__":
    main()
