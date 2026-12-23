"""
relabel_bank.py — relabel the funda bank with the explanation judge, into
`construction_v2`.

APPROACH
`construction` (3,507 rows, glm-4.5-air, judge saw q[:300]) is a length detector:
'constructed=1' tracks the 140-char rule, not construction. The validated
replacement is src/llm/explanation_judge.py (glm-5.3 + thinking, EXPLAINS needs a
non-empty derivation, damaged text refused first by text_integrity). This script
runs it over every bank row with label='unknown', no image and a non-empty answer.

Rejected alternatives:
  * UPDATE `construction` in place — destroys the only record of what the old
    label said and breaks the "never overwrite derived data" rule; a versioned
    sibling table lets the two be compared per row.
  * Loosen the integrity gate so short fundas get scored — the gate refuses
    <60 chars, no interrogative, or no terminal punctuation, and those refusals
    skew short. Loosening it silently would change what "scored" means. Instead
    every refused row is stored as status 'damaged' with the gate's problem list,
    and the summary reports counts per reason, so the short-row loss is visible
    and a later, deliberate decision can be made on evidence.
  * Keying rows on question text — identity is `questions.id`, never a slice.

RESUME: rows are upserted one at a time; a re-run skips every question_id already
present for the current judge version (model + SYSTEM hash + budget). 'failed'
rows are retried. Only construction_v2 is written; the bank is opened read-only.

    python3 -m scripts.relabel_bank --limit 20
    python3 -m scripts.relabel_bank                  # the full run
    python3 -m scripts.relabel_bank --ids 12,40,77
"""

from __future__ import annotations

import argparse
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from config import MEASURE_DB_PATH
from src.llm import explanation_judge as ej
from src.measure.db import construction_v2_done, funda_bank_v2_counts, get_conn, upsert_construction_v2
from src.measure.text_integrity import check as integrity, check_deck

SHORT = 140        # the old construction rule's threshold; reported, not used to filter
REASONS = ("too short", "dangling letters", "word stubs", "media-dependent",
           "ends without terminal punctuation", "no interrogative")


def reason_of(problem: str) -> str:
    return next((r for r in REASONS if problem.startswith(r)), problem[:40])


def select(ids: list[int] | None) -> list[tuple[int, str, str]]:
    ro = sqlite3.connect(f"file:{MEASURE_DB_PATH}?mode=ro", uri=True)
    try:
        sql = ("SELECT id, question_text, answer FROM questions "
               "WHERE label='unknown' AND has_image=0 AND answer != ''")
        rows = ro.execute(sql + " ORDER BY id").fetchall()
    finally:
        ro.close()
    if ids is not None:
        want = set(ids)
        rows = [r for r in rows if r[0] in want]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Relabel the bank into construction_v2.")
    ap.add_argument("--limit", type=int, default=0, help="judge at most N pending rows")
    ap.add_argument("--ids", default="", help="comma-separated question ids")
    ap.add_argument("--short-first", action="store_true",
                    help="order pending rows by question length, shortest first")
    ap.add_argument("--gate", choices=["video", "deck"], default="deck",
                    help="integrity gate: 'deck' (default here: bank rows are PDF/PPTX text) or the "
                         "strict 'video' transcript gate the gold numbers used")
    ap.add_argument("--redo", default="",
                    help="comma-separated statuses to re-judge, e.g. damaged,failed (the upsert "
                         "replaces the old row)")
    ap.add_argument("--budget", type=int, default=0,
                    help="thinking-token budget for THIS pass only (e.g. 12000 for rows that hit "
                         "the 6000 limit). The version key stays the default-budget one, so the "
                         "rows join the same measurement and funda_bank_v2 does not change version; "
                         "the real budget is recorded in the `budget` column.")
    a = ap.parse_args()
    gate_fn = check_deck if a.gate == "deck" else integrity

    ids = [int(x) for x in a.ids.split(",") if x.strip()] if a.ids else None
    rows = select(ids)
    conn = get_conn()
    version = ej.judge_version()          # computed BEFORE any budget override, on purpose
    if a.budget:
        ej.BUDGET = a.budget
    redo = tuple(s.strip() for s in a.redo.split(",") if s.strip())
    done = construction_v2_done(conn, version, redo=redo)
    pending = [r for r in rows if r[0] not in done]
    if a.short_first:
        pending.sort(key=lambda r: len(r[1]))
    if a.limit:
        pending = pending[:a.limit]
    print(f"relabel: {len(rows)} candidate rows, {len(done & {r[0] for r in rows})} "
          f"already done for judge {version}, {len(pending)} to do "
          f"({ej.MODEL}, budget {ej.BUDGET}, workers {ej.WORKERS}, gate {a.gate}, "
          f"redo {list(redo) or 'none'})", flush=True)

    seen = 0
    api_secs: list[float] = []      # wall time of items that reached the API

    def judge_one(row):
        t0 = time.time()
        return row, ej.judge_full(row[1], row[2], gate=a.gate), time.time() - t0

    # Workers only judge; the sqlite connection belongs to this thread, so every
    # result is persisted here, the moment it completes.
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=ej.WORKERS) as pool:
        for fut in as_completed([pool.submit(judge_one, r) for r in pending]):
            (qid, q, ans), v, dt = fut.result()
            seen += 1
            if v.status not in ("damaged", "media"):
                api_secs.append(dt)
            upsert_construction_v2(
                conn, qid, explains=v.explains, status=v.status,
                derivation=v.derivation, problems="; ".join(v.problems),
                model=ej.MODEL, prompt_hash=version, budget=ej.BUDGET)
            print(f"  {seen}/{len(pending)}  id={qid}  len={len(q)}  {v.status}"
                  f"  {dt:.0f}s  {ans[:30]!r}", flush=True)
    wall = time.time() - t_start

    # ---- summary, from the table (covers earlier runs of this version too) ----
    qlen = {r[0]: len(r[1]) for r in rows}
    got = conn.execute(
        "SELECT question_id, explains, status, problems FROM construction_v2 "
        "WHERE prompt_hash = ?", (version,)).fetchall()
    got = [g for g in got if g[0] in qlen]
    by_status = Counter(g[2] for g in got)
    print(f"\n  judge {version}: {len(got)} rows in construction_v2")
    for st in ej.STATUSES:
        print(f"    {st:26}{by_status.get(st, 0):>6}")
    scored = [g for g in got if g[1] is not None]
    if scored:
        ex = sum(g[1] for g in scored)
        print(f"  EXPLAINS rate over scored: {ex}/{len(scored)} = {ex / len(scored):.0%}")
    reasons = Counter(reason_of(p.strip()) for g in got if g[2] in ("damaged", "media")
                      for p in g[3].split(";") if p.strip())
    if reasons:
        print("  damaged, by reason (a row can carry several):")
        for r, n in reasons.most_common():
            print(f"    {r:36}{n:>6}")
    short = [g for g in got if qlen[g[0]] < SHORT]
    short_scored = [g for g in short if g[1] is not None]
    print(f"  short (<{SHORT} chars): {len(short)} rows, {len(short_scored)} scored", end="")
    if short_scored:
        e = sum(g[1] for g in short_scored)
        print(f", EXPLAINS {e}/{len(short_scored)} = {e / len(short_scored):.0%}")
    else:
        print()

    print("  funda_bank_v2 by reason:", funda_bank_v2_counts(conn) or "{}")
    wp_sat = conn.execute(
        "SELECT COUNT(*) FROM construction_v2 c WHERE c.prompt_hash = ? "
        "AND c.status IN ('satisfies','downgraded_no_derivation') AND c.question_id IN "
        "(SELECT question_id FROM question_types WHERE type='name-wordplay')",
        (version,)).fetchone()[0]
    print(f"  name-wordplay-typed rows the judge said SATISFIES: {wp_sat}")

    # ---- projection: integrity is mechanical and free, so count what will cost ----
    if api_secs:
        remaining = [r for r in rows if r[0] not in {g[0] for g in got if g[2] != "failed"}]
        will_call = sum(1 for r in remaining if gate_fn(r[1]))
        per_item = wall / max(len(api_secs), 1)          # wall seconds, WORKERS in parallel
        print(f"  measured {per_item:.1f}s/item wall ({ej.WORKERS} workers, "
              f"{len(api_secs)} API items in {wall:.0f}s)")
        print(f"  remaining {len(remaining)} rows, {will_call} pass the gate and need "
              f"the API -> ~{will_call * per_item / 3600:.1f} h")


if __name__ == "__main__":
    main()
