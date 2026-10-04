"""
test_pipeline.py — End-to-end accuracy test on labeled questions.

Runs: reduce → blind_guess (N samples) → gate → verdict
Compares against known expected labels where available.

Usage:
    python test_pipeline.py --csv yt_2Y6QPcx96VI.csv --n 5
    python test_pipeline.py --csv yt_2Y6QPcx96VI.csv --n 10 --verbose
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from src.llm.blind_guess import measure_three_signals
from src.signals.gate import full_classify
from src.signals.kb_cache import KBCache
from src.signals.knowness import get_ar_both
from src.llm.reduce import reduce_question

# ── Known expected verdicts (from the §7 regression cases in src/signals/gate.py) ─
# Keyed on answer (lowercased). Only what we have ground truth for.
EXPECTED = {
    "oxygen":                  "FUNDA",   # prior_lift path (Oxygen Express)
    "east bengal":             "FUNDA",   # construction
    "quattro":                 "FUNDA",   # guided-guess (clue_lift)
    "son of man":              "FUNDA",   # construction (audience-relative)
    "vogue":                   "FUNDA",   # guided-guess (clue_lift)
    "sanjay gandhi national park": "TRIVIA",  # reduces, known, no lift
    "the beatles":             "FUNDA",   # borderline — guided-guess
    "la grande jatte":         "FUNDA",   # construction (low AR, hard)
    "albanian":                "FUNDA",   # construction (Q_direct meaningless)
    "bahubali":                "FUNDA",   # construction (domain/audience)
    "gettysburg":              "FUNDA",   # construction (temporal arithmetic)
    "ussr and red wedding":    "FUNDA",   # construction (Internationale→USSR)
}


def run_pipeline(
    question: str,
    answer: str,
    n_samples: int,
    kb: KBCache,
    verbose: bool = False,
) -> dict:
    """Run reduce + blind_guess + gate for one question. Returns full result dict."""

    # Step 1: generate Q_direct
    t0 = time.time()
    q_direct = reduce_question(question)
    t_reduce = time.time() - t0

    if verbose:
        print(f"  Q_direct : {q_direct}")

    # Step 2: measure three signals
    t0 = time.time()
    signals = measure_three_signals(
        question_full=question,
        question_direct=q_direct,
        answer=answer,
        n=n_samples,
        verbose=verbose,
    )
    t_guess = time.time() - t0

    # Step 3: real AR from Wikidata/Wikipedia
    answer_qid = kb.link(answer) or ""
    ar_en, ar_in, ar = get_ar_both(answer_qid, kb) if answer_qid else (2, 2, 2)
    AR_en, AR_in = ar_en, ar_in

    # Step 4: gate
    result = full_classify(
        P_full   = signals["P_full"],
        P_direct = signals["P_direct"],
        P_bare   = signals["P_bare"],
        AR_en    = AR_en,
        AR_in    = AR_in,
    )

    return {
        "question":      question[:80],
        "answer":        answer,
        "answer_qid":    answer_qid,
        "q_direct":      q_direct,
        "P_full":        signals["P_full"],
        "P_direct":      signals["P_direct"],
        "P_bare":        signals["P_bare"],
        "reducibility":  signals["reducibility"],
        "clue_lift":     signals["clue_lift"],
        "prior_lift":    signals["prior_lift"],
        "AR_en":         AR_en,
        "AR_in":         AR_in,
        "verdict":       result["verdict"],
        "ES":            result.get("ES"),
        "FS":            result.get("FS"),
        "india_blindspot": result.get("india_blindspot", False),
        "t_reduce_s":    round(t_reduce, 1),
        "t_guess_s":     round(t_guess, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",     default="yt_2Y6QPcx96VI.csv")
    parser.add_argument("--n",       type=int, default=5,   help="Guesser samples per prompt (default 5)")
    parser.add_argument("--limit",   type=int, default=None, help="Max questions to process")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    if args.limit:
        df = df.head(args.limit)

    print(f"\nPipeline test: {args.csv}  ({len(df)} questions, N={args.n} guesser samples)")
    print(f"AR: live from Wikidata/Wikipedia via kb_cache\n")
    print("=" * 80)

    rows = []
    correct = wrong = unknown = 0

    with KBCache() as kb:
        for i, row in df.iterrows():
            question = str(row["question_text"]).strip()
            answer   = str(row["answer"]).strip()

            print(f"\n[{i+1:02d}/{len(df)}] A: {answer}")
            print(f"      Q: {question[:100]}...")

            try:
                result = run_pipeline(question, answer, args.n, kb, args.verbose)
            except Exception as e:
                print(f"      ERROR: {e}")
                continue


            verdict   = result["verdict"]
            expected  = EXPECTED.get(answer.lower())

            if expected:
                match = "✓" if verdict == expected else "✗ FAIL"
                if verdict == expected:
                    correct += 1
                else:
                    wrong += 1
            else:
                match = "?"
                unknown += 1

            print(f"      Verdict : {verdict}  {match}  (expected: {expected or 'unknown'})")
            print(f"      Q_direct: {result['q_direct']}")
            print(f"      P_full={result['P_full']:.2f}  P_direct={result['P_direct']:.2f}  P_bare={result['P_bare']:.2f}")
            print(f"      AR_en={result['AR_en']}  AR_in={result['AR_in']}  AR_qid={result.get('answer_qid','?')}")
            print(f"      reduc={result['reducibility']:.2f}  clue_lift={result['clue_lift']:.2f}  prior_lift={result['prior_lift']:.2f}")
            if verdict == "FUNDA":
                print(f"      ES={result['ES']}  FS={result['FS']}  india_blindspot={result['india_blindspot']}")
            print(f"      Time: reduce={result['t_reduce_s']}s  guess={result['t_guess_s']}s")

            rows.append(result)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("ACCURACY SUMMARY")
    print("=" * 80)

    labeled = correct + wrong
    if labeled:
        accuracy = correct / labeled
        print(f"  Labeled questions : {labeled}")
        print(f"  Correct           : {correct}  ({accuracy:.0%})")
        print(f"  Wrong             : {wrong}")
    print(f"  Unknown labels    : {unknown}")

    # Signal distribution
    if rows:
        fundas  = [r for r in rows if r["verdict"] == "FUNDA"]
        trivias = [r for r in rows if r["verdict"] == "TRIVIA"]
        print(f"\n  FUNDA : {len(fundas)}  TRIVIA : {len(trivias)}")

        if fundas:
            avg_p_full   = sum(r["P_full"]  for r in fundas) / len(fundas)
            avg_red      = sum(r["reducibility"] for r in fundas) / len(fundas)
            print(f"  FUNDA avg P_full={avg_p_full:.2f}  avg_reducibility={avg_red:.2f}")
        if trivias:
            avg_p_full   = sum(r["P_full"]  for r in trivias) / len(trivias)
            avg_red      = sum(r["reducibility"] for r in trivias) / len(trivias)
            print(f"  TRIVIA avg P_full={avg_p_full:.2f}  avg_reducibility={avg_red:.2f}")

    # Save results
    out = Path(args.csv).stem + "_pipeline_results.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nResults saved → {out}")


if __name__ == "__main__":
    main()
