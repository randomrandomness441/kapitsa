"""
batch_extract.py — Batch extract Q/A pairs from all PDFs in quiz_data/.

Usage:
    python batch_extract.py
    python batch_extract.py --qm "Quiz Society IIT Jodhpur"
    python batch_extract.py --dir quiz_data/kqa/ --qm "KQA"
    python batch_extract.py --force   # re-process even if CSV already exists

Output:
    seed_data/{pdf_stem}.csv  — one file per PDF

CSV columns:
    question_text, answer, confidence, has_image, qm_name, source

Rules:
    - has_image=True pairs are EXCLUDED (image-dependent questions, not usable as text Q/A)
    - qm_name: auto-detected from first 2 slides; falls back to --qm flag value
    - Already-processed PDFs are skipped (seed_data/ CSV exists) unless --force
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
from dotenv import load_dotenv

load_dotenv()   # repo-root .env -> GEMINI_API_KEY (never hardcode it)


# ── API key ───────────────────────────────────────────────────────────────────
API_KEY = os.environ.get("GEMINI_API_KEY", "")

# ── Directories ───────────────────────────────────────────────────────────────
DEFAULT_QUIZ_DIR  = Path("quiz_data")
DEFAULT_SEED_DIR  = Path("seed_data")
DEFAULT_MODEL     = "gemini-3.1-flash-lite"


# ── Prompt ────────────────────────────────────────────────────────────────────
EXTRACT_PROMPT = """
This is a quiz presentation PDF. It contains funda-style quiz questions followed by answer slides.

A funda question gives indirect clues that lead to a well-known answer without naming it directly.
Example clue: "King Genseric cancelled a peace treaty... his tribe's name became synonymous with deliberate destruction"
Example answer: Vandalism

Step 1 — Read slides 1-2 and find the QM/club name.
It's usually the club logo text, "Quiz by: X", "QM: X", or the organising society name on the cover.

Step 2 — Extract every question-answer pair from the rest of the PDF.

Rules:
- question_text : full clue text, do not summarise. Remove numbering (Q1., 1. etc.)
- answer        : confirmed correct answer from the answer slide, not an audience guess
- qm_name       : the name you found in Step 1 — repeat it on every pair. Use null if not found.
- has_image     : true ONLY if answering the question requires seeing a photo/image/diagram
                  (e.g. "identify this person", "what logo is shown"). False if text-only.
- confidence    : 0.0–1.0 — certainty that both the clue and answer are correct and complete
- Skip round headers, point values, page numbers, format instructions
- Connect rounds (multiple clues → one answer): join all clues into one question_text

Return ONLY a JSON array — no wrapper object:
[
  {"question_text": "...", "answer": "...", "qm_name": "Quiz Society IIT Jodhpur", "has_image": false, "confidence": 0.90},
  {"question_text": "...", "answer": "...", "qm_name": "Quiz Society IIT Jodhpur", "has_image": true,  "confidence": 0.80}
]

If nothing found: []
"""


# ── Gemini helpers ─────────────────────────────────────────────────────────────

MIME_TYPES = {
    ".pdf":  "application/pdf",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}


def upload_pdf(client: genai.Client, pdf_path: Path) -> types.File:
    """Upload PDF or PPTX to Gemini Files API (stays 48h)."""
    mime = MIME_TYPES.get(pdf_path.suffix.lower(), "application/pdf")
    print(f"  Uploading {pdf_path.name} ({mime})...")
    pdf_file = client.files.upload(
        file=str(pdf_path),
        config={"mime_type": mime},
    )
    while pdf_file.state.name == "PROCESSING":
        print("  Waiting for file processing...")
        time.sleep(2)
        pdf_file = client.files.get(name=pdf_file.name)

    if pdf_file.state.name == "FAILED":
        raise RuntimeError(f"Gemini file upload failed: {pdf_file.state}")

    return pdf_file


def extract_from_pdf(client: genai.Client, pdf_file: types.File, model: str) -> list[dict]:
    """
    Send PDF to Gemini and return list of pairs.
    Each pair: {question_text, answer, qm_name, has_image, confidence}
    """
    response = client.models.generate_content(
        model=model,
        contents=[pdf_file, EXTRACT_PROMPT],
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )

    raw = response.text.strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("["), raw.rfind("]") + 1
        if start == -1:
            print(f"  WARNING: No JSON array in response. Raw: {raw[:200]}")
            return []
        return json.loads(raw[start:end])


# ── Processing one PDF ────────────────────────────────────────────────────────

def process_pdf(pdf_path: Path, client: genai.Client, model: str,
                qm_fallback: str, seed_dir: Path, force: bool) -> dict:
    """
    Full pipeline for one PDF.
    Returns summary dict: {file, total, kept, skipped_image, qm_name}
    """
    out_path = seed_dir / f"{pdf_path.stem}.csv"

    if out_path.exists() and not force:
        print(f"  SKIP (already processed): {out_path.name}")
        return {"file": pdf_path.name, "status": "skipped"}

    # Upload
    try:
        pdf_file = upload_pdf(client, pdf_path)
    except Exception as e:
        print(f"  ERROR uploading: {e}")
        return {"file": pdf_path.name, "status": "error", "error": str(e)}

    # Extract
    print(f"  Extracting with {model}...")
    try:
        raw_pairs = extract_from_pdf(client, pdf_file, model)
    except Exception as e:
        print(f"  ERROR extracting: {e}")
        return {"file": pdf_path.name, "status": "error", "error": str(e)}

    total = len(raw_pairs)
    kept = []
    skipped_image = 0
    detected_qm = ""

    for p in raw_pairs:
        if not isinstance(p, dict):
            continue

        question = p.get("question_text", "").strip()
        answer   = p.get("answer", "").strip()
        conf     = float(p.get("confidence", 0))
        has_img  = bool(p.get("has_image", False))
        qm_raw   = (p.get("qm_name") or "").strip()

        # Grab the first non-null qm_name we see
        if qm_raw and not detected_qm:
            detected_qm = qm_raw

        if not question or not answer:
            continue
        if conf < 0.65:
            continue
        if has_img:
            skipped_image += 1
            continue

        kept.append({
            "question_text": question,
            "answer":        answer,
            "confidence":    conf,
            "qm_name":       qm_raw or qm_fallback,
            "source":        pdf_path.stem,
        })

    # Report QM
    qm_name = detected_qm if detected_qm else qm_fallback
    print(f"  QM detected: '{detected_qm or '(none)'}' → using '{qm_name}'")

    print(f"  Total pairs: {total}  |  kept: {len(kept)}  |  image-skipped: {skipped_image}")

    # Save
    if kept:
        df = pd.DataFrame(kept)
        df = df[["question_text", "answer", "qm_name", "confidence", "source"]]
        df.to_csv(out_path, index=False)
        print(f"  Saved → {out_path}")
    else:
        print(f"  WARNING: No valid pairs extracted from {pdf_path.name}")

    return {
        "file":          pdf_path.name,
        "status":        "done",
        "total":         total,
        "kept":          len(kept),
        "skipped_image": skipped_image,
        "qm_name":       qm_name,
        "out":           str(out_path),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Batch extract Q/A from quiz PDFs using Gemini.")
    parser.add_argument("--dir",   default=str(DEFAULT_QUIZ_DIR),
                        help=f"Folder containing PDFs (default: {DEFAULT_QUIZ_DIR})")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Gemini model (default: {DEFAULT_MODEL})")
    parser.add_argument("--force", action="store_true",
                        help="Re-process PDFs even if output CSV already exists")
    args = parser.parse_args()

    quiz_dir    = Path(args.dir)
    seed_dir    = DEFAULT_SEED_DIR
    qm_fallback = "ozymandias"

    # Create directories
    quiz_dir.mkdir(parents=True, exist_ok=True)
    seed_dir.mkdir(parents=True, exist_ok=True)

    # Find PDFs and PPTXs
    pdfs = sorted(quiz_dir.glob("*.pdf")) + sorted(quiz_dir.glob("*.pptx"))
    if not pdfs:
        print(f"No PDF/PPTX files found in {quiz_dir}/")
        print(f"Drop quiz files (PDF or PPTX) into {quiz_dir}/ and re-run.")
        sys.exit(0)

    print(f"\nFound {len(pdfs)} file(s) in {quiz_dir}/")
    print(f"Model: {args.model}")
    print(f"QM fallback: 'ozymandias'")
    print(f"Output dir: {seed_dir}/")
    print("=" * 55)

    client = genai.Client(api_key=API_KEY)

    results = []
    for i, pdf_path in enumerate(pdfs, 1):
        print(f"\n[{i}/{len(pdfs)}] {pdf_path.name}")
        r = process_pdf(pdf_path, client, args.model, qm_fallback, seed_dir, args.force)
        results.append(r)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("BATCH SUMMARY")
    print("=" * 55)

    done    = [r for r in results if r.get("status") == "done"]
    skipped = [r for r in results if r.get("status") == "skipped"]
    errors  = [r for r in results if r.get("status") == "error"]

    total_kept  = sum(r.get("kept", 0) for r in done)
    total_img   = sum(r.get("skipped_image", 0) for r in done)

    print(f"  Processed : {len(done)}")
    print(f"  Skipped   : {len(skipped)} (already done — use --force to redo)")
    print(f"  Errors    : {len(errors)}")
    print(f"  Q/A pairs kept      : {total_kept}")
    print(f"  Image Qs skipped    : {total_img}")

    if done:
        print(f"\nFiles saved to {seed_dir}/:")
        for r in done:
            if r.get("kept", 0) > 0:
                print(f"  {r['out']}  ({r['kept']} pairs, QM: {r['qm_name']})")

    if errors:
        print(f"\nErrors:")
        for r in errors:
            print(f"  {r['file']}: {r.get('error', '?')}")

    print(f"\nNext step: python review.py seed_data/<file>_verified.csv")


if __name__ == "__main__":
    main()
