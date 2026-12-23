"""store.py — training-record store for the generator's INPUT.

One record = (context a quizmaster could have read) + (the funda it produced).
Separate DB file from measurements.sqlite ON PURPOSE: the questions table is the
product's source of truth and nothing here should be able to touch it.

    python3 -m src.generate.store --next 8      # print the next batch to search
    python3 -m src.generate.store --stats       # progress
"""
import argparse, json, re, sqlite3
from pathlib import Path

SOURCES_DB = Path("data/sources.sqlite")
BANK_DB    = Path("data/measurements.sqlite")

# Floor only, and deliberately low. It was 100, on the reasoning that short
# questions carry too little clue material to search on — wrong. That blocked 47
# genuine fundas of the terse connect/list kind:
#   "Types of what? 1. 101  2. Zero  3. Due  4. Yun  5. Leonardo  6. Uno" -> Arduino
#   "Connect: Shaurya, Sasha, Uday, Daksha, Tejas..." -> cheetahs died at Kanha
# They are searchable because build_query anchors on the ANSWER, not the question
# alone. 40 drops only degenerate rows.
#
# There is deliberately NO upper bound: an earlier 600-char cap silently dropped
# 381 of the longest fundas, which are the elaborate narrative-reveal ones the
# generator most needs to learn from.
MIN_Q_LEN = 40

_SCHEMA = """
CREATE TABLE IF NOT EXISTS seeds (
    question_id   INTEGER PRIMARY KEY,   -- FK to measurements.questions.id
    answer        TEXT NOT NULL,
    composite_key TEXT,                  -- e.g. "name-wordplay+origin-story"
    context       TEXT NOT NULL,
    url           TEXT,                  -- provenance; sources disagree, keep it
    question_text TEXT NOT NULL,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_seeds_ck ON seeds(composite_key);

-- VERBATIM training hooks (rebuild_hooks.py). A NEW table, not a column on seeds:
-- seeds.context holds the LLM summaries and is left untouched. Every span in
-- spans_json satisfies article[start:end] == its text; passage_text is those
-- spans joined by a blank line. Refreshed by upsert, never by wiping.
CREATE TABLE IF NOT EXISTS hooks_v2 (
    qid             INTEGER PRIMARY KEY,   -- FK to measurements.questions.id
    passage_text    TEXT NOT NULL,
    spans_json      TEXT NOT NULL,         -- [[start, end], ...] offsets into the article
    source_url      TEXT,
    retriever_score REAL,
    method          TEXT,
    built_at        TEXT
);
"""

# Added by migration, not drop-and-recreate (CLAUDE.md: never wipe, always ALTER).
_MIGRATIONS = [
    "ALTER TABLE seeds ADD COLUMN tier INTEGER",       # 1 = auto (wiki+qwen3), 2 = search-assisted
    "ALTER TABLE seeds ADD COLUMN model TEXT",         # who wrote the context
    "ALTER TABLE seeds ADD COLUMN grounding REAL",     # frac of context terms present in the SOURCE
    "ALTER TABLE seeds ADD COLUMN coverage REAL",      # frac of question clue terms present in context
    "ALTER TABLE seeds ADD COLUMN source_title TEXT",
    # Every source this record has ever used, as a JSON array. `url` holds the
    # CURRENT best one; this keeps the rest. Re-sourcing passes (--upgrade,
    # --resource-bad, autoseek retries) overwrite the row via INSERT OR REPLACE,
    # which silently discarded the previous URL — losing perfectly good second
    # references that the generator can use as additional material later.
    "ALTER TABLE seeds ADD COLUMN urls TEXT",
]

# capitalised sentence-openers pollute the query; drop them
COMMON = set("""the this that with from were been have which their also what name when where
would could there here film movie made known first some they after though because why complete
fill during while these those about into over under before between his her its one two three
four five many most more much such then than them thus very will who whom whose identify give
clue answer question hint note both each other another later still even only india indian""".split())


def get_conn():
    SOURCES_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(SOURCES_DB)
    # Wait on a held lock instead of erroring — the tier runners, --validate and
    # ad-hoc queries all touch this file concurrently. Same reason measure/db.py
    # sets it; omitting it here cost a whole revalidation pass to "database is
    # locked".
    conn.execute("PRAGMA busy_timeout=30000")
    conn.executescript(_SCHEMA)
    for stmt in _MIGRATIONS:                     # idempotent: skip if column exists
        try:
            conn.execute(stmt)
        except sqlite3.OperationalError:
            pass
    conn.commit()
    return conn


def upsert_hook(conn, qid: int, passage_text: str, spans: list, source_url: str | None,
                retriever_score: float | None, method: str) -> None:
    """Insert or replace one verbatim hook (versioned refresh, never a delete)."""
    conn.execute(
        "INSERT OR REPLACE INTO hooks_v2 (qid, passage_text, spans_json, source_url, "
        "retriever_score, method, built_at) VALUES (?,?,?,?,?,?,datetime('now'))",
        (qid, passage_text, json.dumps(spans), source_url, retriever_score, method))
    conn.commit()


def built_hook_qids(conn) -> set[int]:
    return {r[0] for r in conn.execute("SELECT qid FROM hooks_v2")}


def build_query(question: str, answer: str) -> str:
    """Search query = answer + the question's distinctive proper nouns."""
    ans = re.sub(r"^[XY]\s*[-–:]\s*", "", answer).split(",")[0].strip()
    keep = []
    for phrase in dict.fromkeys(re.findall(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*", question)):
        words = [w for w in phrase.split() if w.lower() not in COMMON]
        if words:
            keep.append(" ".join(words))
    seed = [ans] if 0 < len(ans) < 60 else []
    return " ".join(dict.fromkeys(seed + keep))[:170]


def next_batch(n: int) -> list[dict]:
    """Fundas with no record yet — resumable across sessions."""
    conn = get_conn()
    done = {r[0] for r in conn.execute("SELECT question_id FROM seeds")}
    conn.close()

    bank = sqlite3.connect(BANK_DB)
    rows = bank.execute("""
        SELECT q.id, q.question_text, q.answer, t.composite_key
        FROM questions q
        JOIN question_types t ON t.question_id = q.id AND t.rank = 1
        JOIN construction cn ON cn.question_id = q.id AND cn.constructed = 1
        WHERE q.id < 1829 AND (q.valid IS NULL OR q.valid = 1)
          AND (q.label IS NULL OR q.label != 'trivia')
          AND length(q.question_text) >= MIN_Q_LEN
        ORDER BY q.id""".replace("MIN_Q_LEN", str(MIN_Q_LEN))).fetchall()
    bank.close()

    out = []
    for qid, q, a, ck in rows:
        if qid in done:
            continue
        out.append({"id": qid, "q": q, "a": a, "ck": ck, "query": build_query(q, a)})
        if len(out) >= n:
            break
    return out


def save(question_id: int, answer: str, composite_key: str, context: str,
         url: str, question_text: str, tier: int = 2, model: str = "claude",
         grounding: float | None = None, coverage: float | None = None,
         source_title: str | None = None, conn=None) -> None:
    own = conn is None
    conn = conn or get_conn()

    # Accumulate sources rather than replacing them: a record re-sourced three
    # times has three usable references, and the generator can draw on all of
    # them. Newest first, deduplicated, empty strings dropped.
    prev = conn.execute("SELECT urls, url FROM seeds WHERE question_id = ?",
                        (question_id,)).fetchone()
    seen: list[str] = []
    if prev:
        try:
            seen = json.loads(prev[0]) if prev[0] else []
        except Exception:
            seen = []
        if prev[1] and prev[1] not in seen:
            seen.append(prev[1])
    all_urls = [u for u in dict.fromkeys([url] + seen) if u]

    conn.execute(
        "INSERT OR REPLACE INTO seeds (question_id, answer, composite_key, context, "
        "url, question_text, tier, model, grounding, coverage, source_title, urls) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (question_id, answer, composite_key, context, url, question_text,
         tier, model, grounding, coverage, source_title, json.dumps(all_urls)))
    conn.commit()
    if own:
        conn.close()


def stats() -> None:
    conn = get_conn()
    n = conn.execute("SELECT COUNT(*) FROM seeds").fetchone()[0]
    by = conn.execute("SELECT composite_key, COUNT(*) c FROM seeds "
                      "GROUP BY composite_key ORDER BY c DESC LIMIT 10").fetchall()
    tiers = conn.execute("SELECT tier, COUNT(*), ROUND(AVG(grounding),2), "
                         "ROUND(AVG(coverage),2) FROM seeds GROUP BY tier").fetchall()
    conn.close()
    bank = sqlite3.connect(BANK_DB)
    tot = bank.execute(f"""SELECT COUNT(*) FROM questions q
        JOIN question_types t ON t.question_id=q.id AND t.rank=1
        JOIN construction cn ON cn.question_id=q.id AND cn.constructed=1
        WHERE q.id<1829 AND (q.valid IS NULL OR q.valid=1)
          AND length(q.question_text) >= {MIN_Q_LEN}""").fetchone()[0]
    bank.close()
    print(f"records: {n}/{tot}  ({n/max(tot,1):.1%})")
    for t, c, g, cov in tiers:
        print(f"   tier {t if t is not None else '-'}: {c:5}  avg grounding {g}  avg coverage {cov}")
    for ck, c in by:
        print(f"   {ck:34} {c}")


def main():
    p = argparse.ArgumentParser(description="Generator training-record store.")
    p.add_argument("--next", type=int, metavar="N", help="print next N unrecorded fundas")
    p.add_argument("--stats", action="store_true")
    a = p.parse_args()
    if a.stats:
        stats()
    elif a.next:
        print(json.dumps(next_batch(a.next), indent=1, ensure_ascii=False))
    else:
        p.error("give --next N or --stats")


if __name__ == "__main__":
    main()
