"""
review.py — Interactive terminal review of extracted Q/A pairs before ingest.

Usage:
    python -m scripts.review seed_data/combined.csv

Review order:
    1. hallucination_risk=True  (answer not found in source text)
    2. confidence < 0.80        (LLM was uncertain)
    3. Done — save and exit

Output: seed_data/combined_reviewed.csv (skipped rows removed)
"""

import sys
from pathlib import Path

import pandas as pd

def main():
    if len(sys.argv) < 2:
        print("Usage: python review.py <csv_file>")
        sys.exit(1)

    csv_path = Path(sys.argv[1])
    if not csv_path.exists():
        print(f"File not found: {csv_path}")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    if "review_status" not in df.columns:
        df["review_status"] = ""

    # Priority 1: hallucination risk
    risky = df[df.get("hallucination_risk", False) == True].index.tolist()
    # Priority 2: low confidence (not already in risky)
    low_conf = df[(df.confidence < 0.80) & (~df.index.isin(risky))].index.tolist()

    to_review = risky + low_conf
    total = len(df)

    print(f"\nTotal pairs: {total}")
    print(f"Need review: {len(to_review)} ({len(risky)} hallucination risk + {len(low_conf)} low confidence)")
    print(f"Auto-accept: {total - len(to_review)} (high confidence, no risk)\n")
    print("Controls: [Enter]=accept  [e]=edit answer  [s]=skip  [q]=quit\n")

    reviewed = 0
    for idx in to_review:
        row = df.loc[idx]
        print(f"{'─'*55}")
        print(f"Source: {row['source']} | Conf: {row.get('confidence', '?'):.2f}", end="")
        if row.get("hallucination_risk"):
            print("  ⚠ ANSWER NOT FOUND IN SOURCE", end="")
        print()
        print(f"\nQ: {row['question_text']}")
        print(f"A: {row['answer']}")

        choice = input("\n[Enter]=accept  [e]=edit  [s]=skip  [q]=quit: ").strip().lower()

        if choice == "q":
            print(f"\nStopped at {reviewed}/{len(to_review)} reviewed.")
            break
        elif choice == "e":
            new_a = input(f"New answer [{row['answer']}]: ").strip()
            if new_a:
                df.at[idx, "answer"] = new_a
            df.at[idx, "review_status"] = "edited"
        elif choice == "s":
            df.at[idx, "review_status"] = "skip"
        else:
            df.at[idx, "review_status"] = "ok"

        reviewed += 1

    # Save — drop skipped rows
    out_path = csv_path.with_stem(csv_path.stem + "_reviewed")
    kept = df[df["review_status"] != "skip"]
    kept.to_csv(out_path, index=False)

    skipped = len(df) - len(kept)
    print(f"\nSaved {len(kept)} pairs → {out_path}")
    print(f"Skipped: {skipped}")
    print(f"\nNext: python ingest.py --file {out_path} --skip-measurement")


if __name__ == "__main__":
    main()
