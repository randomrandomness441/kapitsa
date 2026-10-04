"""
gemini_pdf_prototype.py — Proof of concept: extract Q/A pairs from a quiz PDF using Gemini.

Usage:
    export GEMINI_API_KEY="your-key-here"
    python gemini_pdf_prototype.py --pdf kqa_april.pdf

Install:
    pip install google-genai pandas

What this does:
    1. Uploads the PDF to Gemini Files API (Gemini reads it natively — no pdfplumber/OCR)
    2. Asks Gemini to extract funda-style Q/A pairs as JSON
    3. Prints results and saves to CSV

Model: gemini-3.1-flash-lite (cheapest, good for structured extraction)
Cost:  ~$0.002 per 20-page PDF on paid tier. Free on free tier.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types


# ── Prompt ──────────────────────────────────────────────────────────────────

EXTRACT_PROMPT = """
This is a quiz paper containing funda-style quiz questions.

A funda question gives clues that lead to a well-known answer without naming it directly.
Example: "King Genseric cancelled a peace treaty... his tribe's name became synonymous with deliberate destruction"
Answer: Vandalism

Your task: extract ALL question-answer pairs from this document.

Rules:
1. question_text: the full clue text — do not summarise, keep everything
2. answer: the confirmed correct answer (a name, word, company, place, etc.)
3. Skip purely visual/image questions ("identify this person", "look at the image") — no text clues to extract
4. Skip round headers, point values, page numbers, and instructions
5. For connect rounds (multiple clues → one answer), treat all clues as one question_text
6. Remove question numbering (Q1., 1., etc.) from question_text
7. confidence: 0.0–1.0 — how certain you are both the clue AND answer are correct and complete

Return ONLY a JSON array:
[
  {"question_text": "...", "answer": "...", "confidence": 0.95},
  {"question_text": "...", "answer": "...", "confidence": 0.90}
]

If the document contains no extractable Q/A pairs, return: []
"""


# ── Core extraction ──────────────────────────────────────────────────────────

def upload_pdf(client: genai.Client, pdf_path: str) -> types.File:
    """Upload PDF to Gemini Files API. File stays for 48 hours."""
    print(f"Uploading {Path(pdf_path).name} to Gemini...")
    pdf_file = client.files.upload(
        file=pdf_path,
        config={"mime_type": "application/pdf"},
    )

    # Wait for processing (usually instant for PDFs, but be safe)
    while pdf_file.state.name == "PROCESSING":
        print("  Waiting for file to process...")
        time.sleep(2)
        pdf_file = client.files.get(name=pdf_file.name)

    if pdf_file.state.name == "FAILED":
        raise RuntimeError(f"File processing failed: {pdf_file.state}")

    print(f"  Uploaded. URI: {pdf_file.uri}")
    return pdf_file


def extract_qa(client: genai.Client, pdf_file: types.File, model: str) -> list[dict]:
    """Send PDF to Gemini and extract Q/A pairs."""
    print(f"Extracting Q/A pairs with {model}...")

    response = client.models.generate_content(
        model=model,
        contents=[pdf_file, EXTRACT_PROMPT],
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",  # forces JSON output
        ),
    )

    raw = response.text.strip()

    # Parse JSON — response_mime_type means it should be clean, but be safe
    try:
        pairs = json.loads(raw)
    except json.JSONDecodeError:
        # Find the array manually
        start, end = raw.find("["), raw.rfind("]") + 1
        if start == -1:
            print("  No JSON array found in response.")
            return []
        pairs = json.loads(raw[start:end])

    # Filter and clean
    result = []
    for p in pairs:
        if not isinstance(p, dict):
            continue
        q = p.get("question_text", "").strip()
        a = p.get("answer", "").strip()
        conf = float(p.get("confidence", 0))
        if q and a and conf >= 0.65:
            result.append({"question_text": q, "answer": a, "confidence": conf})

    return result


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf",   required=True, help="Path to PDF file")
    parser.add_argument("--out",   default="",    help="Output CSV path (optional)")
    parser.add_argument("--model", default="gemini-3.1-flash-lite",
                        help="Gemini model (default: gemini-3.1-flash-lite)")
    args = parser.parse_args()

    # API key
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: Set your API key first:")
        print("  export GEMINI_API_KEY='your-key-here'")
        sys.exit(1)

    # File check
    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"ERROR: File not found: {args.pdf}")
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    # Step 1: Upload
    pdf_file = upload_pdf(client, str(pdf_path))

    # Step 2: Extract
    pairs = extract_qa(client, pdf_file, args.model)

    # Step 3: Print results
    print(f"\n{'='*50}")
    print(f"Extracted {len(pairs)} Q/A pairs from {pdf_path.name}")
    print(f"{'='*50}\n")

    for i, p in enumerate(pairs, 1):
        print(f"[{i}] Answer: {p['answer']}  (conf={p['confidence']:.2f})")
        print(f"     Q: {p['question_text'][:120]}{'...' if len(p['question_text']) > 120 else ''}")
        print()

    if not pairs:
        print("No pairs extracted. Things to check:")
        print("  - Is this a quiz paper with both questions AND answers?")
        print("  - Are all questions image-based? (those are skipped)")
        print("  - Try printing the raw response by adding --debug flag")
        sys.exit(0)

    # Step 4: Save to CSV
    out_path = args.out or str(pdf_path.with_suffix(".csv"))
    df = pd.DataFrame(pairs)
    df["source"] = pdf_path.stem
    df["has_image"] = False
    df = df[["question_text", "answer", "source", "confidence", "has_image"]]
    df.to_csv(out_path, index=False)
    print(f"Saved to: {out_path}")
    print(f"Next: python review.py {out_path}")

    # Step 5: Cleanup (optional — files expire after 48h anyway)
    # client.files.delete(name=pdf_file.name)


if __name__ == "__main__":
    main()
