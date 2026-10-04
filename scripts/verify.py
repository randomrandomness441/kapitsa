"""
verify.py — Verify extracted Q/A pairs against the original source.

Usage:
    # Verify PDF extraction:
    python verify.py --csv kqa.csv --source kqa_april.pdf --type pdf

    # Verify YouTube extraction:
    python verify.py --csv yt_VIDEO_ID.csv --source "https://youtube.com/watch?v=VIDEO_ID" --type youtube

    # Skip LLM verification (rule-based only, free):
    python verify.py --csv kqa.csv --source kqa_april.pdf --type pdf --no-llm

Output columns added to CSV:
    rule_status     — pass / check / fail  (fast, free)
    rule_notes      — why it was flagged
    llm_status      — pass / check / fail  (Gemini, only for rule=check/fail)
    llm_notes       — Gemini's verdict
    final_status    — combined verdict to act on
"""

import argparse
import json
import os
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()   # repo-root .env -> GEMINI_API_KEY (never hardcode it)


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE TEXT LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_pdf_text(pdf_path: str) -> str:
    """Extract all text from a PDF (text-based). Falls back to OCR if needed."""
    try:
        import pdfplumber
        texts = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    texts.append(t)
        text = " ".join(texts)
        if len(text.strip()) > 100:
            return text
    except ImportError:
        pass

    # Fallback: tell the user to install pdfplumber
    print("WARNING: pdfplumber not installed — PDF text check skipped.")
    print("  pip install pdfplumber")
    return ""


def load_youtube_transcript(url: str) -> str:
    """Fetch YouTube transcript as plain text."""
    match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    if not match:
        print(f"ERROR: Could not parse video ID from: {url}")
        return ""

    video_id = match.group(1)

    try:
        from youtube_transcript_api import YouTubeTranscriptApi, NoTranscriptFound

        def seg_text(s) -> str:
            return (s.text if hasattr(s, "text") else s["text"]).strip()

        ytt = YouTubeTranscriptApi()
        try:
            segments = ytt.fetch(video_id, languages=["en", "en-IN", "en-GB"])
        except NoTranscriptFound:
            tl = ytt.list(video_id)
            auto = tl.find_generated_transcript(["en", "en-IN", "en-GB"])
            segments = auto.fetch()

        return " ".join(seg_text(s) for s in segments if seg_text(s))

    except Exception as e:
        print(f"WARNING: Could not fetch transcript: {e}")
        return ""


# ─────────────────────────────────────────────────────────────────────────────
# RULE-BASED VERIFICATION
# ─────────────────────────────────────────────────────────────────────────────

def fuzzy_in(needle: str, haystack: str, threshold: float = 0.80) -> bool:
    """Check if needle appears anywhere in haystack using a sliding window."""
    needle = needle.lower().strip()
    haystack = haystack.lower()

    # Exact check first (fast)
    if needle in haystack:
        return True

    # Fuzzy sliding window — window = len(needle) + small buffer
    n = len(needle)
    step = max(1, n // 4)
    for i in range(0, len(haystack) - n + 1, step):
        window = haystack[i:i + n + 10]
        score = SequenceMatcher(None, needle, window[:n]).ratio()
        if score >= threshold:
            return True

    return False


def rule_verify(row: pd.Series, source_text: str) -> dict:
    """
    Fast rule-based checks. Returns {status, notes}.

    Checks:
    1. Answer appears in source text (main hallucination guard)
    2. At least one key phrase from question appears in source
    3. Sanity: answer is not empty or suspiciously long
    4. Sanity: question is not suspiciously short
    """
    answer   = str(row["answer"]).strip()
    question = str(row["question_text"]).strip()
    notes    = []

    # ── Sanity checks (no source text needed) ────────────────────────────────
    if not answer or answer.lower() in ("none", "n/a", "unknown"):
        return {"rule_status": "fail", "rule_notes": "empty or placeholder answer"}

    if len(answer.split()) > 12:
        notes.append(f"answer unusually long ({len(answer.split())} words)")

    if len(question) < 25:
        return {"rule_status": "fail", "rule_notes": "question too short — likely a header or label"}

    # ── Source text checks ───────────────────────────────────────────────────
    if not source_text:
        # No source text available — can't verify, mark for review
        return {"rule_status": "check", "rule_notes": "no source text available for verification"}

    # Check 1: answer in source
    answer_found = fuzzy_in(answer, source_text)
    if not answer_found:
        notes.append("answer NOT found in source text — possible hallucination")

    # Check 2: at least 3 words from question appear in source
    q_words = [w for w in question.lower().split() if len(w) > 4]  # skip short words
    if q_words:
        matches = sum(1 for w in q_words if w in source_text.lower())
        coverage = matches / len(q_words)
        if coverage < 0.40:
            notes.append(f"only {coverage:.0%} of question words found in source")

    # Determine status
    if not answer_found:
        status = "fail"
    elif notes:
        status = "check"
    else:
        status = "pass"

    return {"rule_status": status, "rule_notes": "; ".join(notes) if notes else ""}


# ─────────────────────────────────────────────────────────────────────────────
# LLM VERIFICATION (Gemini — only for check/fail pairs)
# ─────────────────────────────────────────────────────────────────────────────

LLM_VERIFY_PROMPT = """You are verifying whether a quiz question-answer pair was correctly extracted from a source text.

Question: {question}
Answer: {answer}

Relevant source excerpt:
---
{excerpt}
---

Answer these two questions:
1. Does the question text appear to come from this source? (yes/no/partial)
2. Is "{answer}" confirmed as the correct answer in this source? (yes/no/unclear)

Return JSON only:
{{"q_in_source": "yes/no/partial", "answer_confirmed": "yes/no/unclear", "verdict": "pass/check/fail", "reason": "one sentence"}}
"""


def find_relevant_excerpt(answer: str, source_text: str, window: int = 800) -> str:
    """Find the part of source_text most likely to contain the answer."""
    idx = source_text.lower().find(answer.lower())
    if idx == -1:
        # Answer not found — return beginning of source as context
        return source_text[:window]
    start = max(0, idx - window // 2)
    end   = min(len(source_text), idx + window // 2)
    return source_text[start:end]


def llm_verify(row: pd.Series, source_text: str, client: genai.Client, model: str) -> dict:
    """Ask Gemini to verify a single Q/A pair against source text."""
    answer   = str(row["answer"]).strip()
    question = str(row["question_text"]).strip()
    excerpt  = find_relevant_excerpt(answer, source_text)

    prompt = LLM_VERIFY_PROMPT.format(
        question=question,
        answer=answer,
        excerpt=excerpt,
    )

    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        raw = response.text.strip()
        result = json.loads(raw)
        return {
            "llm_status": result.get("verdict", "check"),
            "llm_notes":  result.get("reason", ""),
        }
    except Exception as e:
        return {"llm_status": "check", "llm_notes": f"LLM verification error: {e}"}


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",    required=True, help="Extracted CSV file to verify")
    parser.add_argument("--source", required=True, help="Original source: PDF path or YouTube URL")
    parser.add_argument("--type",   required=True, choices=["pdf", "youtube"])
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM verification (rule-based only)")
    parser.add_argument("--model",  default="gemini-3.1-flash-lite", help="Gemini model for LLM verification")
    args = parser.parse_args()

    # Load CSV
    df = pd.read_csv(args.csv)
    print(f"\nLoaded {len(df)} pairs from {args.csv}")

    # Load source text
    print("Loading source text...")
    if args.type == "pdf":
        source_text = load_pdf_text(args.source)
    else:
        source_text = load_youtube_transcript(args.source)

    if source_text:
        print(f"  Source text: {len(source_text):,} chars")
    else:
        print("  WARNING: could not load source text — rule checks will be limited")

    # ── Pass 1: Rule-based verification (all rows) ───────────────────────────
    print("\nRunning rule-based verification...")
    rule_results = [rule_verify(row, source_text) for _, row in df.iterrows()]
    df["rule_status"] = [r["rule_status"] for r in rule_results]
    df["rule_notes"]  = [r["rule_notes"]  for r in rule_results]

    pass_count  = (df["rule_status"] == "pass").sum()
    check_count = (df["rule_status"] == "check").sum()
    fail_count  = (df["rule_status"] == "fail").sum()
    print(f"  pass={pass_count}  check={check_count}  fail={fail_count}")

    # ── Pass 2: LLM verification (only check + fail rows) ────────────────────
    df["llm_status"] = ""
    df["llm_notes"]  = ""

    needs_llm = df[df["rule_status"].isin(["check", "fail"])].index.tolist()

    if args.no_llm or not needs_llm:
        if not needs_llm:
            print("\nAll pairs passed rule check — no LLM verification needed.")
        else:
            print(f"\nSkipping LLM verification (--no-llm). {len(needs_llm)} pairs marked for manual review.")
    else:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            print("\nWARNING: GEMINI_API_KEY not set — skipping LLM verification")
            print("  Put it in .env (GEMINI_API_KEY=...) to enable the LLM pass")
        else:
            client = genai.Client(api_key=api_key)
            print(f"\nRunning LLM verification on {len(needs_llm)} uncertain pairs ({args.model})...")

            for i, idx in enumerate(needs_llm):
                row = df.loc[idx]
                result = llm_verify(row, source_text, client, args.model)
                df.at[idx, "llm_status"] = result["llm_status"]
                df.at[idx, "llm_notes"]  = result["llm_notes"]
                print(f"  [{i+1}/{len(needs_llm)}] '{row['answer']}' → {result['llm_status']}: {result['llm_notes']}")

    # ── Final status ─────────────────────────────────────────────────────────
    def final_status(row):
        if row["llm_status"] in ("pass", "check", "fail"):
            # LLM result takes precedence for uncertain cases
            return row["llm_status"]
        return row["rule_status"]

    df["final_status"] = df.apply(final_status, axis=1)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*50}")
    print("VERIFICATION SUMMARY")
    print(f"{'='*50}")
    total = len(df)
    for status in ["pass", "check", "fail"]:
        count = (df["final_status"] == status).sum()
        pct = count / total * 100
        print(f"  {status:5}: {count:3} ({pct:.0f}%)")

    fails = df[df["final_status"] == "fail"]
    if not fails.empty:
        print(f"\nFailed pairs (likely hallucinated or wrong):")
        for _, row in fails.head(5).iterrows():
            print(f"  Answer: '{row['answer']}'")
            print(f"  Reason: {row['rule_notes'] or row['llm_notes']}")

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = Path(args.csv).with_stem(Path(args.csv).stem + "_verified")
    df.to_csv(out_path, index=False)
    print(f"\nSaved → {out_path}")

    # Recommended next step
    safe = df[df["final_status"] == "pass"]
    risky = df[df["final_status"].isin(["check", "fail"])]
    print(f"\nRecommendation:")
    print(f"  {len(safe)} pairs ready for ingest (final_status=pass)")
    print(f"  {len(risky)} pairs need human review (final_status=check/fail)")
    print(f"\nNext: python review.py {out_path}")


if __name__ == "__main__":
    main()
