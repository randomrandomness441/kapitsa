"""
run.py — Measure the cheap funda signals and store them in the measurements table.

Two entry points, both writing to the same table (src.measure.db):
    --input <csv> --label <l>   inserts a labeled dump (question_text, answer) into
                                the questions table AND measures it.
    --from-db                   measures questions already in the table that have no
                                measurement yet for this guesser (e.g. deck extractions
                                from src.measure.extract, which land as label='unknown').

Cascade per question (answer is NEVER in the prompt — it only scores the guess):
    Q_direct     = reduce(Q)                       # 1 reducer call (Groq)
    P_full       = P(A | Q)          (guesser, N)  # batched across questions
    P_direct     = P(A | Q_direct)                 # batched
    reducibility = P_direct / max(P_full, 1e-3)
    clue_lift    = P_full - P_direct
    if P_full < DEGENERATE_THR:                    # ~0 → r=0/0, clue_lift=0, both blind
        hook = generate_clues(Q, A)                # answer withheld + leak-guarded (z.ai)
        t    = P(A | hook + Q)                      # the oxygen fix / recoverability

Everything above the degenerate branch is Groq free-tier; only the P_full≈0 rows
pay for hook generation.

Usage (repo root):
    python3 -m src.measure.run --input funda_dump.csv  --label funda
    python3 -m src.measure.run --input trivia_dump.csv --label trivia --n 10
    python3 -m src.measure.run --from-db                 # measure extracted decks
    python3 -m src.measure.run --from-db --limit 20      # cap rows (testing)
"""

import argparse
import os
from pathlib import Path

import pandas as pd

from config import GUESSER_GROQ_MODEL, GUESSER_ZAI_MODEL
from src.llm.blind_guess import blind_guess_batch
from src.llm.enrich import generate_clues_batch
from src.llm.reduce import reduce_batch
from src.measure.db import get_conn, insert_question, upsert_measurement

# Which guesser the measurements are labelled with — must match the router's
# actual provider (see blind_guess._FORCE_ZAI). GUESSER_PROVIDER=zai re-measures
# under glm-4.5-air as a distinct key, leaving the Groq rows intact.
ACTIVE_GUESSER = (GUESSER_ZAI_MODEL
                  if os.environ.get("GUESSER_PROVIDER", "").lower() == "zai"
                  else GUESSER_GROQ_MODEL)

# P_full below this → the cheap signals are degenerate (r = 0/0), so measure t.
DEGENERATE_THR = 0.1

# Chunk size for --from-db: the guesser packs each batch into one prompt, so keep
# it small enough to fit context and to commit progress often (resumable).
DB_CHUNK = 12


def _measure_batch(questions: list[str], answers: list[str], n: int,
                   with_reduction: bool = False):
    """Run the cascade over aligned questions/answers. Returns
    (q_directs, p_fulls, p_directs, hooks{i:str}, ts{i:float}).

    `with_reduction` (default OFF) controls the Q_direct + P_direct arms. They
    exist only to feed reducibility / clue_lift, which the frozen §2 gate used —
    and that gate is superseded by the construction judge (92.3% on one call vs
    72% on twelve). What difficulty actually needs is P_full and t, so skipping
    the reduction arms cuts a reduce call plus a whole guesser arm per question.
    Pass with_reduction=True to reproduce the historical 4-signal measurement."""
    if with_reduction:
        print("  reducing (Q -> Q_direct)...")
        q_directs = reduce_batch(questions)
    else:
        q_directs = [None] * len(questions)
    print("  measuring P_full = P(A | Q)...")
    p_fulls = blind_guess_batch(questions, answers, n=n)
    if with_reduction:
        print("  measuring P_direct = P(A | Q_direct)...")
        p_directs = blind_guess_batch(q_directs, answers, n=n)
    else:
        p_directs = [None] * len(questions)

    deg = [i for i, pf in enumerate(p_fulls) if pf < DEGENERATE_THR]
    hooks: dict[int, str] = {}
    ts: dict[int, float] = {}
    if deg:
        print(f"  {len(deg)} degenerate rows (P_full < {DEGENERATE_THR}) -> hook + t...")
        chains = generate_clues_batch([{"q": questions[i], "answer": answers[i]}
                                       for i in deg])          # aligned to `deg`
        prompts, hook_answers, hook_idx = [], [], []
        for local_j, i in enumerate(deg):
            chain = chains[local_j]
            if chain:                                          # None = leaked / gen failed
                hooks[i] = chain
                prompts.append(f"Context: {chain}\n\n{questions[i]}")
                hook_answers.append(answers[i])
                hook_idx.append(i)
        if prompts:
            for i, tv in zip(hook_idx, blind_guess_batch(prompts, hook_answers, n=n)):
                ts[i] = tv
    return q_directs, p_fulls, p_directs, hooks, ts


def _write(conn, ids, q_directs, p_fulls, p_directs, hooks, ts, n, guesser_model):
    for i, qid in enumerate(ids):
        pf, pdir = p_fulls[i], p_directs[i]
        # reducibility / clue_lift only exist when the reduction arms ran; they
        # are historical gate signals, so None is a correct value now, not a gap.
        upsert_measurement(
            conn, qid, q_directs[i],
            p_full=pf, p_direct=pdir,
            reducibility=(pdir / max(pf, 1e-3)) if pdir is not None else None,
            clue_lift=(pf - pdir) if pdir is not None else None,
            t=ts.get(i), hook=hooks.get(i),
            n_samples=n, guesser_model=guesser_model,
        )
    conn.commit()


def measure_file(csv_path: Path, label: str, n: int,
                 guesser_model: str = ACTIVE_GUESSER,
                 with_reduction: bool = False) -> dict:
    df = pd.read_csv(csv_path)
    rows = [(str(r.get("question_text", "")).strip(), str(r.get("answer", "")).strip())
            for _, r in df.iterrows()]
    rows = [(q, a) for q, a in rows if q and a]
    if not rows:
        print(f"[{csv_path.name}] no usable rows (need question_text + answer)")
        return {"measured": 0, "degenerate": 0}

    questions = [q for q, _ in rows]
    answers   = [a for _, a in rows]
    print(f"[{csv_path.name}] {len(rows)} questions, label={label}, N={n}")

    conn = get_conn()
    ids = [insert_question(conn, q, a, label) for q, a in rows]
    conn.commit()
    q_directs, p_fulls, p_directs, hooks, ts = _measure_batch(questions, answers, n, with_reduction)
    _write(conn, ids, q_directs, p_fulls, p_directs, hooks, ts, n, guesser_model)
    conn.close()
    print(f"  wrote {len(rows)} measurements ({len(ts)} with t)")
    return {"measured": len(rows), "degenerate": len(ts)}


def measure_from_db(n: int, guesser_model: str = ACTIVE_GUESSER,
                    label: str | None = None, limit: int | None = None,
                    with_reduction: bool = False, funda_only: bool = False,
                    min_n: int | None = None) -> dict:
    """Measure questions already in the table that lack a measurement for this guesser.

    `min_n` also re-measures rows recorded with FEWER samples than that. P_full is
    hits/n, so n fixes the granularity — n=4 admits only {0,.25,.5,.75,1} while n=7
    admits 8 values. That makes the bucket thresholds behave differently: at n=7
    'easy' (>=0.85) is reachable at 6/7, but at n=4 it demands a perfect 4/4. Rows
    measured at different n are therefore judged on different rulers and cannot be
    ranked against each other, which is the whole point of the buckets."""
    conn = get_conn()
    sql = ("SELECT q.id, q.question_text, q.answer FROM questions q "
           "LEFT JOIN measurements m ON m.question_id = q.id AND m.guesser_model = ? "
           "WHERE (q.valid IS NULL OR q.valid = 1) AND ")   # skip flagged-bad rows
    sql += ("(m.id IS NULL OR m.n_samples < %d)" % int(min_n)) if min_n else "m.id IS NULL"
    if funda_only:
        # The bank also holds ~1,817 OpenTDB rows kept as the classifier's negative
        # class. The app no longer serves them (app/search.py:_OK), so measuring
        # them is 4x the API spend on questions nobody will ever be dealt.
        sql += (" AND EXISTS (SELECT 1 FROM construction c "
                "WHERE c.question_id = q.id AND c.constructed = 1)")
    params: list = [guesser_model]
    if label:
        sql += " AND q.label = ?"; params.append(label)
    if limit:
        sql += " LIMIT ?"; params.append(int(limit))
    rows = conn.execute(sql, params).fetchall()

    if not rows:
        print(f"Nothing to measure — all questions already measured for '{guesser_model}'.")
        conn.close()
        return {"measured": 0, "degenerate": 0}

    # Chunk: the guesser packs a whole batch into ONE prompt, so keep batches small.
    print(f"Measuring {len(rows)} question(s) from the table in chunks of {DB_CHUNK}, N={n}")
    n_deg = 0
    for start in range(0, len(rows), DB_CHUNK):
        chunk = rows[start:start + DB_CHUNK]
        ids       = [r[0] for r in chunk]
        questions = [r[1] for r in chunk]
        answers   = [r[2] for r in chunk]
        q_directs, p_fulls, p_directs, hooks, ts = _measure_batch(questions, answers, n, with_reduction)
        _write(conn, ids, q_directs, p_fulls, p_directs, hooks, ts, n, guesser_model)
        n_deg += len(ts)
        print(f"  {min(start + DB_CHUNK, len(rows))}/{len(rows)}")
    conn.close()
    print(f"  wrote {len(rows)} measurements ({n_deg} with t)")
    return {"measured": len(rows), "degenerate": n_deg}


def main():
    parser = argparse.ArgumentParser(description="Measure funda signals into the SQLite store.")
    parser.add_argument("--input", nargs="+", help="CSV dump(s): question_text, answer (inserts + measures)")
    parser.add_argument("--from-db", action="store_true",
                        help="measure questions already in the table that lack a measurement")
    parser.add_argument("--label", choices=["funda", "trivia", "unknown"],
                        help="label for --input; or a filter for --from-db")
    # 4 = the frozen N_SAMPLES the gate was calibrated on. Test-retest showed the
    # extra samples at N=7 didn't buy reliability in the noisy mid-band, so the
    # higher count was ~40% more API calls for no measurable gain.
    parser.add_argument("--n", type=int, default=4, help="guesser samples per measurement (default 4)")
    parser.add_argument("--limit", type=int, default=None, help="cap rows for --from-db (testing)")
    parser.add_argument("--min-n", type=int, default=None,
                        help="also RE-measure rows recorded with fewer samples than this "
                             "(p_full granularity is 1/n, so mixed n is not comparable)")
    parser.add_argument("--funda-only", action="store_true",
                        help="measure only questions the construction judge called funda "
                             "(the app serves nothing else)")
    parser.add_argument("--with-reduction", action="store_true",
                        help="also compute Q_direct/P_direct (historical gate signals; "
                             "difficulty does not need them)")
    args = parser.parse_args()

    if args.from_db:
        measure_from_db(args.n, label=args.label, limit=args.limit,
                        with_reduction=args.with_reduction,
                        funda_only=args.funda_only, min_n=args.min_n)
    elif args.input:
        if not args.label:
            parser.error("--input requires --label")
        total = 0
        for pattern in args.input:
            paths = sorted(Path(".").glob(pattern)) if "*" in pattern else [Path(pattern)]
            for path in paths:
                total += measure_file(path, args.label, args.n,
                                      with_reduction=args.with_reduction)["measured"]
        print(f"\nTOTAL: {total} measured. DB: config.MEASURE_DB_PATH")
    else:
        parser.error("give --input <csv> --label <l>  OR  --from-db")


if __name__ == "__main__":
    main()
