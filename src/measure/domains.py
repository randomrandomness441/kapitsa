"""
domains.py — Fill/refresh the question_domains membership matrix (closed vocab).

Classifies questions against the FIXED DOMAIN_VOCAB checklist (multi-label —
a Dangal question is bollywood AND other-sport; Groq llama-3.3-70b batched with
Gemini fallback, or --local qwen3:8b) and writes the engaged subset to
question_domains, stamping questions.domains_version.

Three modes:
  normal        work queue = rows stamped below VOCAB_VERSION.
                  - stamp NULL (never classified) → FULL checklist, batched.
                  - stamp in FULL_RERUN_FROM (distorted, e.g. v1's fantasy→
                    mythology) → VERIFY: candidates = current claims ∪
                    genre-mapped tags (tag_genre_map), ONE focused call per
                    question confirms/rejects each — removes wrong old rows
                    without re-asking all 21 shelves.
                  - stamp known & clean → DELTA sweep: ask ONLY about the
                    domains added since that stamp; old decisions stay frozen.
                    ([] = none apply is a valid outcome; the stamp advances.)
  --union       recall booster after a full migration: re-classify rows already
                AT the current version in SHUFFLED order and union-merge any
                extra domains found (batching makes single passes conservative;
                what one pass misses, a differently-ordered pass often catches).
  --local       solo qwen3:8b calls instead of the cloud (offline fallback).

Safe to cron nightly: `python3 -m src.measure.domains` no-ops (free) when the
queue is empty, classifies new questions, and delta-sweeps stale stamps.

Usage (repo root):
    python3 -m src.measure.domains              # drain the work queue
    python3 -m src.measure.domains --union      # post-migration recall pass
    python3 -m src.measure.domains --limit 5    # small run (eyeball first)
"""

import argparse
import time

from src.llm.tagging import (
    FULL_RERUN_FROM,
    VOCAB_VERSION,
    classify_domains,
    classify_domains_batch,
    classify_domains_delta,
    verify_domains,
    vocab_delta,
)
from src.measure.db import add_domains, get_conn, set_domains

# Measured curve (20-Q A/B vs solo): rank-1 holds ~90-95% at every batch size,
# but secondary domains thin out linearly (solo 2.35/q, b5 1.90, b10 1.40,
# b20 1.00). Batch 5 + a shuffled union pass recaptures ~89% of solo's
# secondary shelves at ~1s/q; batch 20 collapses to single-label — rejected.
DECISION_BUDGET = 100   # ~yes/no decisions per cloud call (validated: 5 Q x 21 shelves)
FULL_BATCH      = 5     # questions per call for full-checklist passes
THROTTLE_S      = 4     # ~15 calls/min — polite to free tiers + the measure run's reducer


def _delta_qbatch(n_new: int) -> int:
    """Questions per delta call: spend the decision budget over the new shelves.
    Cap 10 — larger question counts are untested for the small-checklist case."""
    return max(5, min(10, DECISION_BUDGET // max(n_new, 1)))


def _run_chunks(conn, rows, batch, classify, write, label):
    """Classify `rows` in chunks (classify FIRST, then write+commit in
    milliseconds — a write lock held across LLM calls starves the measure run)."""
    n_fail = 0
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        if start:
            time.sleep(THROTTLE_S)
        results = classify(chunk)
        good = [(qid, doms) for (qid, _, _), doms in zip(chunk, results) if doms is not None]
        n_fail += len(chunk) - len(good)          # failures stay in the work queue
        for qid, domains in good:
            write(conn, qid, domains, VOCAB_VERSION)
        conn.commit()
        print(f"  [{label}] {min(start + batch, len(rows))}/{len(rows)}")
    return n_fail


def _verify_pass(conn, rows) -> int:
    """Verify-migrate rows with distorted stamps. Per question: candidates =
    current claimed domains ∪ genres its tags map to (tag_genre_map); ONE
    focused Gemini call confirms/rejects each candidate. No candidates → no
    call, straight to 'general'. Confirmed subset replaces the old rows."""
    qids = [r[0] for r in rows]
    ph = ",".join("?" * len(qids))
    claims: dict[int, list] = {}
    for qid, dom in conn.execute(
            f"SELECT question_id, domain FROM question_domains "
            f"WHERE question_id IN ({ph}) ORDER BY question_id, rank", qids):
        claims.setdefault(qid, []).append(dom)
    mapped: dict[int, list] = {}
    for qid, genre in conn.execute(
            f"SELECT DISTINCT t.question_id, m.genre FROM question_tags t "
            f"JOIN tag_genre_map m ON m.tag = t.tag AND m.genre IS NOT NULL "
            f"WHERE t.question_id IN ({ph})", qids):
        mapped.setdefault(qid, []).append(genre)

    print(f"Verify pass: {len(rows)} question(s), 1 focused call each...")
    n_fail = n_free = 0
    for i, (qid, q, a) in enumerate(rows, 1):
        cand = list(dict.fromkeys(
            [d for d in claims.get(qid, []) if d != "general"] + sorted(mapped.get(qid, []))))
        if not cand:                                  # nothing claimed or hinted
            set_domains(conn, qid, ["general"], VOCAB_VERSION)
            conn.commit()
            n_free += 1
            continue
        time.sleep(THROTTLE_S)
        res = verify_domains(q, a, cand)
        if res is None:                               # stays in the work queue
            n_fail += 1
            continue
        set_domains(conn, qid, res or ["general"], VOCAB_VERSION)
        conn.commit()
        if i % 25 == 0:
            print(f"  [verify] {i}/{len(rows)}")
    print(f"  [verify] {len(rows)}/{len(rows)} ({n_free} call-free 'general')")
    return n_fail


def domains_from_db(limit: int | None = None, local: bool = False,
                    union: bool = False) -> None:
    conn = get_conn()
    if union:
        sql = ("SELECT id, question_text, answer, domains_version FROM questions "
               "WHERE domains_version = ? ORDER BY RANDOM()")
    else:
        sql = ("SELECT id, question_text, answer, domains_version FROM questions "
               "WHERE domains_version IS NULL OR domains_version < ?")
    if limit:
        sql += f" LIMIT {int(limit)}"
    rows = conn.execute(sql, (VOCAB_VERSION,)).fetchall()
    if not rows:
        print(f"Nothing to do — queue empty for vocab {VOCAB_VERSION}.")
        conn.close()
        return

    n_fail = 0
    if union:
        # Union-merge pass: full checklist, shuffled order, additions only.
        print(f"Union pass over {len(rows)} question(s) at vocab {VOCAB_VERSION}...")
        n_fail = _run_chunks(
            conn, [(r[0], r[1], r[2]) for r in rows], FULL_BATCH,
            lambda c: classify_domains_batch([(q, a) for _, q, a in c]),
            add_domains, "union")
    else:
        # Split the queue three ways:
        #   never-classified (stamp NULL)          → FULL checklist (batched)
        #   distorted stamp (FULL_RERUN_FROM, e.g. v1) → VERIFY: candidates =
        #       current claims ∪ genre-mapped tags, ONE focused call/question —
        #       confirms/removes wrong old rows and adds tag-suggested genres
        #       without re-asking all 21 shelves
        #   clean older stamp                      → DELTA sweep (new shelves only)
        full_rows = [(r[0], r[1], r[2]) for r in rows if r[3] is None]
        verify_rows = [(r[0], r[1], r[2]) for r in rows if r[3] in FULL_RERUN_FROM]
        delta_rows: dict[str, list] = {}
        for r in rows:
            if r[3] and r[3] not in FULL_RERUN_FROM and vocab_delta(r[3]):
                delta_rows.setdefault(r[3], []).append((r[0], r[1], r[2]))

        if full_rows:
            engine = "qwen3:8b solo" if local else "cloud batched"
            print(f"Full classify (new questions): {len(full_rows)} via {engine}...")
            if local:
                n_fail += _run_chunks(conn, full_rows, FULL_BATCH,
                                      lambda c: [classify_domains(q, a) for _, q, a in c],
                                      set_domains, "full")
            else:
                n_fail += _run_chunks(conn, full_rows, FULL_BATCH,
                                      lambda c: classify_domains_batch([(q, a) for _, q, a in c]),
                                      set_domains, "full")
        if verify_rows:
            n_fail += _verify_pass(conn, verify_rows)
        for stamp, srows in delta_rows.items():
            new = vocab_delta(stamp)
            qb = _delta_qbatch(len(new))
            print(f"Delta sweep {stamp}→{VOCAB_VERSION}: {len(srows)} question(s), "
                  f"{len(new)} new domain(s) ({', '.join(sorted(new))}), {qb}/call...")
            n_fail += _run_chunks(conn, srows, qb,
                                  lambda c, nd=new: classify_domains_delta(
                                      [(q, a) for _, q, a in c], nd),
                                  add_domains, f"delta {stamp}")

    conn.close()
    print(f"Done ({n_fail} failures left in queue)." if n_fail
          else "Done — matrix up to date for this vocab.")


def main():
    parser = argparse.ArgumentParser(description="Fill/refresh the question_domains membership matrix.")
    parser.add_argument("--limit", type=int, default=None, help="cap rows (small run)")
    parser.add_argument("--local", action="store_true",
                        help="use local qwen3:8b solo calls instead of cloud batch")
    parser.add_argument("--union", action="store_true",
                        help="recall pass: union-merge a shuffled re-classify of current-version rows")
    args = parser.parse_args()
    domains_from_db(args.limit, local=args.local, union=args.union)


if __name__ == "__main__":
    main()
