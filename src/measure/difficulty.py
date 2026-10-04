"""
difficulty.py — Backfill the coarse difficulty bucket on measurement rows.

The bucket (db.bucket_difficulty) is computed at write time for new measurements,
but rows written before the column existed — or by a measure process still
running the old code — need a one-shot fill. Idempotent and re-runnable: it only
touches rows whose stored difficulty disagrees with the current bucket function,
so run it any time (e.g. after the measure run finishes).

Usage (repo root):
    python3 -m src.measure.difficulty
"""

from src.measure.db import bucket_difficulty, get_conn


def backfill() -> None:
    conn = get_conn()
    rows = conn.execute(
        "SELECT id, p_full, t, difficulty FROM measurements").fetchall()
    updated = 0
    for mid, p_full, t, stored in rows:
        want = bucket_difficulty(p_full, t)
        if want != stored:
            conn.execute("UPDATE measurements SET difficulty = ? WHERE id = ?", (want, mid))
            updated += 1
    conn.commit()
    from collections import Counter
    dist = Counter(r[0] for r in conn.execute(
        "SELECT difficulty FROM measurements WHERE difficulty IS NOT NULL"))
    conn.close()
    print(f"Backfilled {updated} row(s). Distribution: "
          + ", ".join(f"{k}={v}" for k, v in sorted(dist.items())))


if __name__ == "__main__":
    backfill()
