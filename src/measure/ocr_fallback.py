"""
ocr_fallback.py — GLM-OCR retry path for decks Gemini can't handle.

Gemini rejects very large image-heavy decks (400 INVALID_ARGUMENT, or truncated
JSON). This falls back to z.ai GLM-OCR: split the PDF into <=80-page / <=45MB
chunks, OCR each chunk to markdown (the `layout_parsing` endpoint, base64 data
URI), and concatenate. The caller then extracts Q/A from that (small) markdown.

Image regions come back as `![](...)` markers in the markdown, so image-dependent
questions still surface downstream (has_image / is_self_contained).

GLM-OCR limits (per z.ai): PDF <= 50MB, <= 100 pages; image <= 10MB.
"""

import base64
import json
import os
import urllib.request
from pathlib import Path

import fitz

from config import OCR_MODEL, ZAI_OCR_URL

_MAX_PAGES = 80                     # under the 100-page cap
_MAX_BYTES = 45 * 1024 * 1024       # under the 50MB cap


def _pdf_chunks(doc) -> list[bytes]:
    """Split a PDF into chunks each <= _MAX_PAGES and <= _MAX_BYTES."""
    chunks: list[bytes] = []
    start, n = 0, doc.page_count
    while start < n:
        end = min(start + _MAX_PAGES, n) - 1
        while True:
            sub = fitz.open()
            sub.insert_pdf(doc, from_page=start, to_page=end)
            data = sub.tobytes()
            sub.close()
            if len(data) <= _MAX_BYTES or end == start:
                chunks.append(data)
                break
            end = start + (end - start) // 2      # too big → halve the range
        start = end + 1
    return chunks


def _ocr_chunk(pdf_bytes: bytes, key: str) -> str:
    b64 = base64.b64encode(pdf_bytes).decode()
    body = json.dumps({"model": OCR_MODEL, "file": f"data:application/pdf;base64,{b64}"}).encode()
    req = urllib.request.Request(
        ZAI_OCR_URL, data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r).get("md_results", "")


def ocr_image(image_path) -> str:
    """OCR a single image to markdown. Same endpoint, image data URI instead of PDF.

    Per-image (rather than per-PDF) because a caller that needs to know WHICH
    slide a line of text came from cannot recover that from a whole-deck markdown
    blob — the endpoint only marks pages for image regions, not for text."""
    key = os.environ.get("ZAI_API_KEY")
    if not key:
        raise EnvironmentError("ZAI_API_KEY not set — GLM-OCR unavailable.")
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
    body = json.dumps({"model": OCR_MODEL,
                       "file": f"data:image/jpeg;base64,{b64}"}).encode()
    req = urllib.request.Request(
        ZAI_OCR_URL, data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r).get("md_results", "")


def ocr_chunks_markdown(pdf_path) -> list[str]:
    """OCR a PDF to markdown via GLM-OCR, returned as one string PER chunk.

    Per-chunk (not concatenated) so the caller can extract Q/A from each chunk
    separately — a whole large deck's markdown in one LLM call would truncate the
    JSON response, the same failure that sent the deck to this fallback."""
    key = os.environ.get("ZAI_API_KEY")
    if not key:
        raise EnvironmentError("ZAI_API_KEY not set — GLM-OCR fallback unavailable.")
    doc = fitz.open(str(pdf_path))
    try:
        return [md for chunk in _pdf_chunks(doc)
                if (md := _ocr_chunk(chunk, key)).strip()]
    finally:
        doc.close()
