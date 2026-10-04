"""
extract.py — Extract Q/A pairs from quiz decks (PDF/PPTX) into the questions table.

Reads decks from a directory (default quiz_data/), sends each to Gemini for
funda-aware Q/A extraction, DROPS anything that isn't a self-contained text
question, and inserts survivors into the questions table (src.measure.db) with
label='unknown' — decks are unlabeled; the judge/measurements decide funda vs
trivia later. The tagger and the signal measurements then run on this table.

A question is DROPPED (not stored) if ANY holds:
    - Gemini flags has_image=True (answering needs a photo / diagram / slide), OR
    - confidence < MIN_CONFIDENCE, OR
    - the text points at an image it doesn't contain (is_self_contained check) —
      a second guard for image questions Gemini mislabels as text.

Idempotent: questions dedupe on (question_text, answer), so re-running skips
already-stored pairs (but re-uploads the deck to Gemini, which costs a call).

API key: reads GEMINI_API_KEY from .env. NEVER hardcode it.

Usage (repo root):
    python3 -m src.measure.extract                      # all decks in quiz_data/
    python3 -m src.measure.extract --dir quiz_data/ --model gemini-3.1-flash-lite
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from datetime import date
from pathlib import Path

from constants import IMAGE_DIR_NAME, LABEL_UNKNOWN
from dotenv import load_dotenv

from src.measure.db import (deck_processed, get_conn, insert_question, record_deck,
                            set_question_image)

load_dotenv()   # repo-root .env → GEMINI_API_KEY

MIN_CONFIDENCE = 0.65
DEFAULT_MODEL  = "gemini-3.1-flash-lite"
DEFAULT_DIR    = Path("quiz_data")
PROCESSED_DIR  = Path("processed")     # parsed decks move to processed/<YYYY-MM-DD>/


def _deck_hash(path: Path) -> str:
    """SHA-256 of the file — deck identity that survives renames/re-copies."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _move_to_processed(path: Path) -> Path:
    """Move a parsed deck into processed/<today>/ ."""
    dest_dir = PROCESSED_DIR / date.today().isoformat()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / path.name
    shutil.move(str(path), str(dest))
    return dest

# The Gemini Files API rejects .pptx ("Unsupported MIME type"). Preferred path:
# convert PPTX -> PDF with LibreOffice (headless) and let Gemini read it natively
# (so it can SEE slide images to flag image questions). Fallback when LibreOffice
# is absent: pull slide text with python-pptx and send it as text.
_PDF_MIME = "application/pdf"
_SOFFICE_CANDIDATES = (
    "soffice", "libreoffice",
    "/Applications/LibreOffice.app/Contents/MacOS/soffice",
)


def _find_soffice() -> str | None:
    for c in _SOFFICE_CANDIDATES:
        if shutil.which(c) or Path(c).exists():
            return c
    return None


def _pptx_to_pdf(path: Path, soffice: str) -> Path:
    """Convert one PPTX to PDF via headless LibreOffice; return the PDF path."""
    out_dir = Path(tempfile.mkdtemp(prefix="pptx2pdf_"))
    subprocess.run(
        [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(out_dir), str(path)],
        check=True, capture_output=True, timeout=300,
    )
    pdf = out_dir / (path.stem + ".pdf")
    if not pdf.exists():
        raise RuntimeError(f"LibreOffice produced no PDF for {path.name}")
    return pdf

# Even when Gemini's has_image is False, a text-only question must not lean on
# MEDIA it doesn't include. These phrases mark such questions — they are
# unanswerable when served as plain text ("Song from the latest album of the
# singer. Name him." has no content to reason from).
_IMAGE_REFS = (
    # visual
    "this image", "this photo", "this picture", "this logo", "this poster",
    "this screenshot", "this painting", "the image above", "the picture above",
    "shown here", "shown above", "shown below", "seen here", "pictured",
    "identify this", "who is this", "name this person", "the following image",
    "in the picture", "in the image", "given picture", "given image",
    # audio / video — the same problem in a different medium. Deliberately NOT
    # bare "this song": "This hit song from the 2000s is based on a semi-classical
    # genre called X" describes the song in words and is perfectly answerable.
    # Only phrases that REQUIRE hearing/watching the media belong here.
    "this audio", "this clip", "following audio", "following song",
    "following clip", "following video", "listen to", "audio clip",
    "video clip", "hear this", "heard here", "play the clip", "the tune played",
    "identify the song from", "name the song from the following",
)

IMAGE_DIR = Path(IMAGE_DIR_NAME)
IMAGE_DPI = 110          # legible on a phone without bloating the file


def render_page(pdf_path: Path, page_no: int, out_path: Path) -> bool:
    """Render one 1-based PDF page to PNG. Returns False if the page doesn't
    exist or rendering fails — the caller then keeps the question text-only
    rather than storing a broken image reference."""
    try:
        import fitz                                   # PyMuPDF
    except ImportError:
        print("  [render_page] PyMuPDF not installed — cannot render slides")
        return False
    try:
        with fitz.open(pdf_path) as doc:
            if not (1 <= page_no <= doc.page_count):
                return False
            pix = doc[page_no - 1].get_pixmap(dpi=IMAGE_DPI)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            pix.save(out_path)
        return out_path.exists() and out_path.stat().st_size > 0
    except Exception as e:
        print(f"  [render_page] {pdf_path.name} p{page_no}: {type(e).__name__}")
        return False


_EXTRACT_PROMPT = """
This is a quiz presentation (PDF or slides). It has funda-style questions followed by answer slides.
A funda question gives indirect clues that lead to a well-known answer without naming it directly.

Extract every question-answer pair.

Rules:
- question_text  : the full clue text, verbatim. Do NOT summarise. Remove numbering (Q1., 1., etc.).
- answer         : the confirmed correct answer from the answer slide (not an audience guess).
- image_required : true ONLY if the question CANNOT be answered from the text alone — the image
                   is essential to solve it (e.g. "identify this person", "which logo is shown",
                   "connect these pictures"). false if the text poses a complete, answerable
                   question ON ITS OWN — EVEN IF a photo/logo also appears on the slide. A
                   decorative or merely supporting image does NOT make it image_required; keep those.
- confidence     : 0.0-1.0 — certainty that both clue and answer are correct and complete.
- page           : the 1-based page/slide number the QUESTION appears on (not the answer slide).
                   Required whenever image_required is true — it is what lets us render and
                   serve the picture.
- Skip round headers, point values, page numbers, and format instructions.
- Connect rounds (several clues -> one answer): join all clues into one question_text.

Return ONLY a JSON array, no wrapper object:
[{"question_text": "...", "answer": "...", "image_required": false, "confidence": 0.9, "page": 12}]
If nothing found: []
"""


def is_self_contained(question: str) -> bool:
    """False if the question text depends on an image it doesn't include."""
    q = question.lower()
    return not any(phrase in q for phrase in _IMAGE_REFS)


def _pptx_text(path: Path) -> str:
    """Pull all slide text (paragraphs + tables) from a PPTX, slide by slide."""
    from pptx import Presentation

    prs = Presentation(str(path))
    slides = []
    for i, slide in enumerate(prs.slides, 1):
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    txt = "".join(run.text for run in para.runs).strip()
                    if txt:
                        parts.append(txt)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells]
                    if any(cells):
                        parts.append(" | ".join(cells))
        if parts:
            slides.append(f"--- Slide {i} ---\n" + "\n".join(parts))
    return "\n\n".join(slides)


def _gemini_json(client, contents, model: str) -> list[dict]:
    from google.genai import types

    resp = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(temperature=0.1, response_mime_type="application/json"),
    )
    raw = (resp.text or "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("["), raw.rfind("]") + 1
        return json.loads(raw[start:end]) if start != -1 else []


def _upload_and_extract(client, pdf_path: Path, model: str) -> list[dict]:
    """Upload a PDF to Gemini (native reading) and return raw pair dicts."""
    f = client.files.upload(file=str(pdf_path), config={"mime_type": _PDF_MIME})
    while f.state.name == "PROCESSING":
        time.sleep(2)
        f = client.files.get(name=f.name)
    if f.state.name == "FAILED":
        raise RuntimeError(f"Gemini file processing failed: {f.state}")
    return _gemini_json(client, [f, _EXTRACT_PROMPT], model)


def _extract_deck(client, path: Path, model: str,
                  soffice: str | None) -> tuple[list[dict], Path | None]:
    """Extract raw pair dicts from one deck. PDF → native Gemini read. PPTX →
    convert to PDF via LibreOffice then native read (preferred); if LibreOffice
    is absent, fall back to python-pptx slide text.

    Also returns the PDF the pages refer to (None for the text-only fallback),
    so image questions can have their slide rendered."""
    if path.suffix.lower() == ".pptx":
        if soffice:
            pdf = _pptx_to_pdf(path, soffice)
            return _upload_and_extract(client, pdf, model), pdf
        text = _pptx_text(path)   # fallback: no LibreOffice, no renderable pages
        if not text.strip():
            return [], None
        return _gemini_json(
            client, [f"{_EXTRACT_PROMPT}\n\nDECK TEXT (slides):\n{text}"], model), None

    return _upload_and_extract(client, path, model), path


def _ocr_fallback_pairs(client, path: Path, model: str, soffice: str | None) -> list[dict]:
    """When Gemini can't read a deck (too large), OCR it to markdown with GLM-OCR
    (z.ai) and extract Q/A from that small text instead."""
    from src.measure.ocr_fallback import ocr_chunks_markdown

    pdf = path
    if path.suffix.lower() == ".pptx":
        if not soffice:
            raise RuntimeError("PPTX OCR fallback needs LibreOffice")
        pdf = _pptx_to_pdf(path, soffice)

    pairs: list[dict] = []
    for md in ocr_chunks_markdown(pdf):     # extract per chunk → small LLM calls
        prompt = (f"{_EXTRACT_PROMPT}\n\nDECK TEXT (OCR markdown). `![](...)` marks an image "
                  f"PRESENT on the slide — that alone does NOT make a question image_required; "
                  f"only set image_required if the text can't be answered without seeing it.\n{md}")
        pairs.extend(_gemini_json(client, [prompt], model))
    return pairs


def extract_dir(deck_dir: Path, model: str, limit: int | None = None) -> dict:
    from google import genai

    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise EnvironmentError(
            "GEMINI_API_KEY not set. Rotate the old (leaked) key and put the new one in .env.")
    client = genai.Client(api_key=key)

    decks = sorted(deck_dir.glob("*.pdf")) + sorted(deck_dir.glob("*.pptx"))
    if limit:
        decks = decks[:limit]
    if not decks:
        print(f"No PDF/PPTX in {deck_dir}/")
        return {"kept": 0}

    soffice = _find_soffice()
    has_pptx = any(p.suffix.lower() == ".pptx" for p in decks)
    if has_pptx:
        print("PPTX mode:", "LibreOffice -> PDF (native read)" if soffice
              else "python-pptx text fallback (install LibreOffice for image-aware parsing)")
    print(f"Found {len(decks)} deck(s) in {deck_dir}/  (model: {model})\n")

    conn = get_conn()
    kept = kept_img = drop_imgreq = drop_conf = drop_ref = skipped = 0
    for i, path in enumerate(decks, 1):
        print(f"[{i}/{len(decks)}] {path.name}")
        h = _deck_hash(path)
        if deck_processed(conn, h):
            print("  skip — already parsed (same content hash)")
            skipped += 1
            continue
        pdf_src = None
        try:
            pairs, pdf_src = _extract_deck(client, path, model, soffice)
        except Exception as e:
            print(f"  Gemini failed ({type(e).__name__}: {str(e)[:70]}) → GLM-OCR fallback...")
            try:
                pairs = _ocr_fallback_pairs(client, path, model, soffice)
                print(f"  OCR fallback returned {len(pairs)} pairs")
            except Exception as e2:
                print(f"  OCR fallback ERROR: {str(e2)[:100]} (left in place for retry)")
                continue

        deck_kept = 0
        for p in pairs:
            if not isinstance(p, dict):
                continue
            q = str(p.get("question_text", "")).strip()
            a = str(p.get("answer", "")).strip()
            if not q or not a:
                continue
            if float(p.get("confidence", 0)) < MIN_CONFIDENCE:
                drop_conf += 1; continue

            needs_img = bool(p.get("image_required", False)) or not is_self_contained(q)
            if needs_img:
                # KEEP it — but only if we can actually render the slide. An image
                # question without its picture is unanswerable (that is what the
                # old code was avoiding by dropping them wholesale).
                page = p.get("page")
                if not (pdf_src and isinstance(page, int)):
                    drop_imgreq += 1; continue
                qid = insert_question(conn, q, a, LABEL_UNKNOWN)
                out = IMAGE_DIR / f"{qid}.png"
                if render_page(pdf_src, page, out):
                    set_question_image(conn, qid, str(out), page)
                    kept_img += 1; kept += 1; deck_kept += 1
                else:
                    drop_imgreq += 1
                continue

            insert_question(conn, q, a, LABEL_UNKNOWN)
            kept += 1; deck_kept += 1
        conn.commit()
        record_deck(conn, h, path.name, deck_kept)
        conn.commit()
        dest = _move_to_processed(path)
        print(f"  kept {deck_kept}/{len(pairs)} → moved to {dest.parent}/")

    conn.close()
    print(f"\nDONE. kept={kept} (of which {kept_img} image questions)  skipped={skipped}  "
          f"dropped(unrenderable_image={drop_imgreq}, low_conf={drop_conf}, text_ref={drop_ref})")
    print("Questions stored with label='unknown' → run tagger + measurements next.")
    return {"kept": kept, "kept_img": kept_img, "skipped": skipped, "drop_imgreq": drop_imgreq,
            "drop_conf": drop_conf, "drop_ref": drop_ref}


def index_existing(deck_dir: Path) -> None:
    """One-time: mark decks already in `deck_dir` as processed (record hash) WITHOUT
    re-parsing OR moving them. Use after a full run done by older code that didn't
    record hashes, so the next run skips them but they stay put (left as-is)."""
    decks = sorted(deck_dir.glob("*.pdf")) + sorted(deck_dir.glob("*.pptx"))
    conn = get_conn()
    marked = 0
    for path in decks:
        h = _deck_hash(path)
        if deck_processed(conn, h):
            continue
        record_deck(conn, h, path.name, None)
        marked += 1
    conn.commit()
    conn.close()
    print(f"Marked {marked} existing deck(s) as processed (left in place).")


def main():
    parser = argparse.ArgumentParser(description="Extract Q/A from quiz decks into the questions table.")
    parser.add_argument("--dir",   default=str(DEFAULT_DIR), help=f"Deck folder (default {DEFAULT_DIR})")
    parser.add_argument("--model", default=DEFAULT_MODEL,    help=f"Gemini model (default {DEFAULT_MODEL})")
    parser.add_argument("--limit", type=int, default=None,   help="process only the first N decks")
    parser.add_argument("--index-existing", action="store_true",
                        help="mark decks in --dir as processed + move them, WITHOUT re-parsing")
    args = parser.parse_args()
    if args.index_existing:
        index_existing(Path(args.dir))
    else:
        extract_dir(Path(args.dir), args.model, args.limit)


if __name__ == "__main__":
    main()
