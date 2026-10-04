"""
classify.py — Measure the funda/trivia gate signals over the bank (z.ai only).

Signals per question:
  Q_direct                 — the reducer, answer-blind (z.ai glm-4.5-air)
  P_full, P_direct, P_bare — measure_three_signals, 3 closed-book guesser arms
  → full_classify → verdict + reducibility / clue_lift / prior_lift

AR is deliberately NOT measured (see the note in classify_from_db): it mis-scores
Indian-context answers and fed only 5 of 201 verdicts. Its real use is as a
GENERATOR precondition, computed at generation time.

Provider: z.ai for everything (no Groq). The A/B measured the weak Groq guesser
as the better CLASSIFIER (74% vs 56%), but Groq's free tier capped throughput at
~12h/1,284 questions. Rows are stamped `glm-4.5-air` so the two measurement
regimes are never conflated.

Writes one row per question to `classifications`. Resumable: skips questions
already classified unless --refresh.

Usage (repo root):
    python3 -m src.measure.classify              # measured questions only
    python3 -m src.measure.classify --refresh    # also redo stale rows
    python3 -m src.measure.classify --all        # include unmeasured questions
    python3 -m src.measure.classify --limit 20   # small run (eyeball first)
"""

import argparse

import os

# Route the guesser to z.ai. blind_guess reads this at import time, so it must be
# set BEFORE that import. Groq's free tier was the throughput ceiling (12 guesser
# calls/question at ~28/min ⇒ ~12h for 1,284 questions); z.ai has no rate cap.
# Trade-off recorded: the A/B measured the weak Groq guesser as the better
# CLASSIFIER (74% vs 56% — GLM cracks 32% of fundas cold). Classifications made
# with GLM are stamped with its model name so the two are never conflated.
os.environ.setdefault("GUESSER_PROVIDER", "zai")

from config import GUESSER_ZAI_MODEL
from src.llm.blind_guess import _ZAI_GUESSER_MODEL, measure_three_signals

# Stamp rows with the model ACTUALLY used, so a re-measure under a different
# guesser never gets mixed with the old one when fitting thresholds.
ACTIVE_GUESSER = _ZAI_GUESSER_MODEL
from src.llm.reduce import reduce_question
from src.measure.db import _now, get_conn
from src.signals.gate import full_classify

CHUNK = 6        # commit granularity (1 reduce + 3 guesser arms per question)
AR_NEUTRAL = 3   # AR is not measured here — see the note in classify_from_db.
                 # 3 == the gate's AR_HIGH threshold, so branch 2 never fires and
                 # the verdict rests on reducibility / clue_lift / prior_lift.


def classify_from_db(limit: int | None = None, measured_only: bool = True,
                     refresh: bool = False, min_id: int | None = None) -> None:
    """measured_only: restrict to questions that already have a difficulty
    measurement — those are the ones with a complete generator training row.
    refresh: also re-do already-classified questions (their Q_direct predates the
    reducer fix, so their reducibility/clue_lift are unreliable). Rewrites via
    INSERT OR REPLACE — nothing is deleted.
    min_id: only questions with id >= this. The trivia negatives were appended
    after the funda bank (ids 1829+), so --min-id 1829 targets them directly."""
    conn = get_conn()
    sql = ("SELECT id, question_text, answer FROM questions q "
           "WHERE (q.valid IS NULL OR q.valid = 1)")
    params: list = []
    if min_id is not None:
        sql += " AND q.id >= ?"
        params.append(min_id)
    if measured_only:
        sql += " AND EXISTS (SELECT 1 FROM measurements m WHERE m.question_id = q.id)"
    if not refresh:
        # keyed on the ACTIVE guesser: a re-measure under a new model must not be
        # skipped just because the old model already classified that question
        sql += (" AND NOT EXISTS (SELECT 1 FROM classifications c "
                "WHERE c.question_id = q.id AND c.guesser_model = ?)")
        params.append(ACTIVE_GUESSER)
    rows = conn.execute(sql, params).fetchall()
    if limit:
        rows = rows[:limit]
    if not rows:
        print("Nothing to classify — every question already has a verdict.")
        conn.close()
        return

    print(f"Classifying {len(rows)} question(s) via z.ai {ACTIVE_GUESSER} "
          f"(3 guesser signals, no AR)...")
    n_fail = 0
    for start in range(0, len(rows), CHUNK):
        chunk = rows[start:start + CHUNK]
        # CLASSIFY FIRST (no transaction open): API calls take seconds each,
        # and holding a write lock across them starves the server + parallel
        # runs (the long-transaction bug). Collect, then write+commit fast.
        done = []
        for qid, q, a in chunk:
            try:
                q_direct = reduce_question(q)
                sig = measure_three_signals(q, q_direct, a)
                # AR is NOT measured here. Wikipedia pageviews measure global
                # English attention, which mis-scores Indian-context answers,
                # and the lookup cost bought little: AR only fed the gate's
                # branch-2 (5 of 201 verdicts). Its real use is as a GENERATOR
                # precondition ("is this seed answer reachable?"), computed at
                # generation time. Passing AR=3 keeps branch 2 neutral so the
                # verdict rests on the guesser signals alone.
                ar_en = ar_in = AR_NEUTRAL
                result = full_classify(sig["P_full"], sig["P_direct"], sig["P_bare"],
                                       ar_en, ar_in)
                done.append((qid, result, sig))
            except Exception as e:
                n_fail += 1
                print(f"  [classify] qid {qid} failed: {type(e).__name__}: {str(e)[:60]}")
        # WRITE+COMMIT in milliseconds — transaction open only for this.
        for qid, result, sig in done:
            conn.execute(
                "INSERT OR REPLACE INTO classifications "
                "(question_id, verdict, p_full, p_direct, p_bare, reducibility, "
                " clue_lift, prior_lift, ar_en, ar_in, es, fs, in_funda_bank, "
                " guesser_model, classified_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (qid, result["verdict"], sig["P_full"], sig["P_direct"], sig["P_bare"],
                 result["reducibility"], result["clue_lift"], result["prior_lift"],
                 result["AR_en"], result["AR_in"], result.get("ES"), result.get("FS"),
                 int(result.get("in_funda_bank", False)), ACTIVE_GUESSER, _now()))
        conn.commit()
        print(f"  {min(start + CHUNK, len(rows))}/{len(rows)}")
    conn.commit()
    conn.close()
    # distribution
    conn = get_conn()
    dist = {r[0]: r[1] for r in conn.execute(
        "SELECT verdict, COUNT(*) FROM classifications GROUP BY verdict")}
    bank = conn.execute("SELECT COUNT(*) FROM classifications WHERE in_funda_bank = 1").fetchone()[0]
    conn.close()
    print(f"Done ({n_fail} failures). Verdicts: {dist}. In funda bank: {bank}.")


# timestamp comes from db._now — one definition, not a second copy here


def main():
    parser = argparse.ArgumentParser(description="Run the frozen §2 gate over the bank.")
    parser.add_argument("--limit", type=int, default=None, help="cap rows (small run)")
    parser.add_argument("--all", action="store_true",
                        help="include questions with no difficulty measurement yet")
    parser.add_argument("--refresh", action="store_true",
                        help="re-classify rows already done (stale Q_direct from the old reducer)")
    parser.add_argument("--min-id", type=int, default=None,
                        help="only questions with id >= N (trivia negatives start at 1829)")
    args = parser.parse_args()
    classify_from_db(args.limit, measured_only=not args.all, refresh=args.refresh,
                     min_id=args.min_id)


if __name__ == "__main__":
    main()
