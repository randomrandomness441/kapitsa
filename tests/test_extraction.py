"""
test_extraction.py — Validate Qwen3:8b extraction accuracy against ground truth.

Setup:
    1. Create tests/ground_truth.csv (manually labelled Q/A pairs)
    2. Run: python test_extraction.py

Ground truth CSV format:
    source_file,question_text,answer,type
    kqa_april.pdf,"King Genseric cancelled a peace treaty...","Vandalism",pdf
    kqa_april.pdf,"The Roy Farrell Export Import Company...","Cathay Pacific",pdf
    yt_VIDEO_ID,"this airline was founded in shanghai by two american pilots","Cathay Pacific",youtube

Target before extracting full bank:
    Precision ≥ 0.80 | Recall ≥ 0.70 | F1 ≥ 0.75
"""

import subprocess
import sys
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

GROUND_TRUTH_CSV = "tests/ground_truth.csv"

# Map source_file → (extractor --type, --source) for each test file
TEST_SOURCES = {
    # Fill these in with your actual test files
    "kqa_april.pdf": ("pdf",     "tests/kqa_april.pdf"),
    "yt_VIDEO_ID":   ("youtube", "https://youtube.com/watch?v=VIDEO_ID"),
}


def fuzzy_match(a: str, b: str, threshold: float = 0.80) -> bool:
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio() >= threshold


def score(extracted: list[dict], ground_truth: list[dict]) -> dict:
    gt_answers = [g["answer"] for g in ground_truth]

    tp = sum(
        1 for e in extracted
        if any(fuzzy_match(e["answer"], gt_a) for gt_a in gt_answers)
    )
    precision = tp / len(extracted)    if extracted    else 0.0
    recall    = tp / len(ground_truth) if ground_truth else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "extracted":  len(extracted),
        "gt":         len(ground_truth),
        "tp":         tp,
        "precision":  round(precision, 3),
        "recall":     round(recall, 3),
        "f1":         round(f1, 3),
    }


def test_source(source_key: str, gt_df: pd.DataFrame) -> dict:
    if source_key not in TEST_SOURCES:
        print(f"  SKIP: {source_key} not in TEST_SOURCES map")
        return {}

    src_type, src_path = TEST_SOURCES[source_key]
    out_file = f"/tmp/test_{source_key.replace('.', '_').replace('/', '_')}.csv"

    print(f"\n{'='*50}")
    print(f"Testing: {source_key} ({src_type})")

    # Run extractor
    result = subprocess.run([
        sys.executable, "extractor.py",
        "--source", src_path,
        "--type",   src_type,
        "--out",    out_file,
        "--source-name", "test",
    ], capture_output=True, text=True)

    if result.returncode != 0:
        print(f"  EXTRACTOR ERROR:\n{result.stderr}")
        return {}

    # Load results
    try:
        extracted_df = pd.read_csv(out_file)
        extracted = extracted_df.to_dict("records")
    except Exception as e:
        print(f"  Could not read output CSV: {e}")
        return {}

    # Ground truth for this file
    gt = gt_df[gt_df["source_file"] == source_key].to_dict("records")
    if not gt:
        print(f"  No ground truth entries found for {source_key}")
        return {}

    metrics = score(extracted, gt)

    # ── Print results ────────────────────────────────
    status = "✓ PASS" if metrics["f1"] >= 0.75 else "✗ FAIL"
    print(f"  {status}")
    print(f"  Extracted: {metrics['extracted']} | GT: {metrics['gt']} | TP: {metrics['tp']}")
    print(f"  Precision: {metrics['precision']} | Recall: {metrics['recall']} | F1: {metrics['f1']}")

    # Show false positives (extracted but not in GT) — possible hallucinations
    gt_answers = [g["answer"] for g in gt]
    false_positives = [
        e for e in extracted
        if not any(fuzzy_match(e["answer"], a) for a in gt_answers)
    ]
    if false_positives:
        print(f"\n  False positives ({len(false_positives)}) — check for hallucinations:")
        for fp in false_positives[:5]:
            risk = "⚠ HALLUCINATION RISK" if fp.get("hallucination_risk") else ""
            print(f"    Answer: '{fp['answer']}' conf={fp['confidence']:.2f} {risk}")
            print(f"    Q: {fp['question_text'][:80]}...")

    # Show missed ground truth (in GT but not extracted) — recall failures
    extracted_answers = [e["answer"] for e in extracted]
    missed = [
        g for g in gt
        if not any(fuzzy_match(g["answer"], e_a) for e_a in extracted_answers)
    ]
    if missed:
        print(f"\n  Missed ({len(missed)}) — these were in GT but not extracted:")
        for m in missed[:5]:
            print(f"    Answer: '{m['answer']}'")
            print(f"    Q: {m['question_text'][:80]}...")

    # Hallucination rate
    hall_count = sum(1 for e in extracted if e.get("hallucination_risk"))
    hall_rate = hall_count / len(extracted) if extracted else 0
    print(f"\n  Hallucination rate: {hall_rate:.1%} ({hall_count}/{len(extracted)})")
    if hall_rate > 0.05:
        print("  ⚠ Hallucination rate > 5% — tighten the prompt")

    return metrics


def diagnose(metrics_by_source: dict):
    """Print diagnosis and tuning suggestions based on results."""
    print(f"\n{'='*50}")
    print("DIAGNOSIS")

    all_precision = [m["precision"] for m in metrics_by_source.values() if m]
    all_recall    = [m["recall"]    for m in metrics_by_source.values() if m]
    all_f1        = [m["f1"]        for m in metrics_by_source.values() if m]

    if not all_f1:
        print("  No results to diagnose.")
        return

    avg_p  = sum(all_precision) / len(all_precision)
    avg_r  = sum(all_recall)    / len(all_recall)
    avg_f1 = sum(all_f1)        / len(all_f1)

    print(f"  Average — Precision: {avg_p:.3f} | Recall: {avg_r:.3f} | F1: {avg_f1:.3f}")

    if avg_f1 >= 0.75:
        print("\n  ✓ Extraction is good enough. Proceed to full bank.")
    else:
        print("\n  ✗ Not ready for full bank. Suggested fixes:")

        if avg_p < 0.80:
            print("""
  Low precision — LLM is extracting garbage or hallucinating:
  → Add to prompt: "Only extract if confidence ≥ 0.85. If answer is not in text, confidence=0."
  → Raise confidence filter in llm_extract() from 0.70 to 0.80
  → Check if round headers are being extracted as questions
            """)

        if avg_r < 0.70:
            print("""
  Low recall — LLM is missing real questions:
  → PDF: increase chunk from 2 pages to 3 pages
  → YouTube: increase window from 80 to 100 segments, overlap from 20 to 30
  → Check if questions span more than one chunk (structure detection wrong?)
            """)


if __name__ == "__main__":
    gt_path = Path(GROUND_TRUTH_CSV)
    if not gt_path.exists():
        print(f"ERROR: Ground truth file not found: {GROUND_TRUTH_CSV}")
        print("Create it manually with this format:")
        print("  source_file,question_text,answer,type")
        print('  kqa_april.pdf,"King Genseric...","Vandalism",pdf')
        sys.exit(1)

    gt_df = pd.read_csv(gt_path)
    source_keys = gt_df["source_file"].unique()

    metrics_by_source = {}
    for key in source_keys:
        metrics_by_source[key] = test_source(key, gt_df)

    diagnose(metrics_by_source)
