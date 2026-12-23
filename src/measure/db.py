"""
db.py — SQLite store for questions and their measured signals.

Two tables (config.MEASURE_DB_PATH):
    questions     (id, question_text, answer, label, created_at)
    measurements  (id, question_id, q_direct, p_full, p_direct, reducibility,
                   clue_lift, t, hook, n_samples, guesser_model, measured_at)

Join on questions.id = measurements.question_id to get "question + its measurement".

One measurement per (question, guesser_model): re-measuring with the SAME guesser
overwrites; a DIFFERENT guesser adds a row — the numbers only mean something
relative to the specific guesser that produced them, so the model is provenance.
"""

import hashlib
import hmac
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from config import MEASURE_DB_PATH
from constants import DIFF_EASY, DIFF_HARD, DIFF_MEDIUM

_SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    id              INTEGER PRIMARY KEY,
    question_text   TEXT NOT NULL,
    answer          TEXT NOT NULL,
    label           TEXT,
    valid           INTEGER,   -- 1 ok / 0 flagged / NULL not yet validated
    validation_note TEXT,      -- "" | malformed | mismatch | empty
    created_at      TEXT,
    UNIQUE(question_text, answer)
);

CREATE TABLE IF NOT EXISTS measurements (
    id            INTEGER PRIMARY KEY,
    question_id   INTEGER NOT NULL REFERENCES questions(id),
    q_direct      TEXT,
    p_full        REAL,
    p_direct      REAL,
    reducibility  REAL,
    clue_lift     REAL,
    t             REAL,
    hook          TEXT,
    n_samples     INTEGER,
    guesser_model TEXT,
    measured_at   TEXT,
    UNIQUE(question_id, guesser_model)
);

-- Fetch index: one row per (question, tag). Tags = theme concepts + proper nouns
-- + domain, so "make a quiz on Mozart / Bangalore / cricket" is a tag lookup.
CREATE TABLE IF NOT EXISTS question_tags (
    question_id INTEGER NOT NULL REFERENCES questions(id),
    tag         TEXT NOT NULL,
    PRIMARY KEY (question_id, tag)
);
CREATE INDEX IF NOT EXISTS idx_question_tags_tag ON question_tags(tag);

-- Membership matrix (closed vocabulary): one row per engaged (question, domain),
-- multi-label — a Dangal question is BOTH bollywood AND other-sport. Completeness
-- is by construction: the classifier decides every domain for every question, and
-- questions.domains_version records which vocab version that decision was made
-- under, so "needs (back)fill" is just: domains_version IS NULL or < current.
CREATE TABLE IF NOT EXISTS question_domains (
    question_id   INTEGER NOT NULL REFERENCES questions(id),
    domain        TEXT NOT NULL,
    rank          INTEGER NOT NULL,  -- 1 = most central (LLM order); tail ranks are noisier
    vocab_version TEXT NOT NULL,
    PRIMARY KEY (question_id, domain)
);
CREATE INDEX IF NOT EXISTS idx_question_domains_domain ON question_domains(domain);

-- Accounts: username (unique via PK) + salted PBKDF2 password hash (never
-- plaintext). Login mints a random session token; the client sends the token,
-- not the username, so identity can't be spoofed by naming someone else.
CREATE TABLE IF NOT EXISTS users (
    username   TEXT PRIMARY KEY,
    pw_hash    TEXT NOT NULL,
    pw_salt    TEXT NOT NULL,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS sessions (
    token      TEXT PRIMARY KEY,
    username   TEXT NOT NULL REFERENCES users(username),
    created_at TEXT
);

-- Per-user serve history: which questions each user (by username) has been
-- dealt. The serving layer excludes these so nobody sees the same question
-- twice; also the future difficulty ground truth (solve/skip analytics).
CREATE TABLE IF NOT EXISTS user_seen (
    user_id     TEXT NOT NULL,
    question_id INTEGER NOT NULL REFERENCES questions(id),
    seen_at     TEXT,
    PRIMARY KEY (user_id, question_id)
);

-- Construction mechanism per question — the GENERATOR's conditioning knob
-- ("write a name-wordplay funda about X"). Multi-label + ranked like
-- question_domains: a story ending in an acronym reveal is genuinely both
-- origin-story and name-wordplay. Vocabulary discovered by clustering, see
-- tagging.TYPE_VOCAB. type_version stamps which vocabulary was used so a
-- taxonomy change re-queues cleanly.
-- One row per (question, mechanism) for filtering, PLUS a composite_key that is
-- the same on every row of a question: the ORDER-NORMALISED (sorted) join of all
-- its mechanisms. Real fundas stack mechanisms and the STACK is the unit the
-- generator should be conditioned on — "a story that ends in a pun" is its own
-- construction, not origin-story and name-wordplay scored separately. Sorting
-- matters: without it 'origin-story+clue-chain' and 'clue-chain+origin-story'
-- split one bucket into two half-sized ones. `rank` still records which
-- mechanism was primary.
CREATE TABLE IF NOT EXISTS question_types (
    question_id   INTEGER NOT NULL REFERENCES questions(id),
    type          TEXT NOT NULL,
    rank          INTEGER NOT NULL,   -- 1 = primary mechanism
    composite_key TEXT NOT NULL,      -- sorted '+'-join of this question's types
    type_version  TEXT NOT NULL,
    PRIMARY KEY (question_id, type)
);
CREATE INDEX IF NOT EXISTS idx_question_types_type ON question_types(type);
CREATE INDEX IF NOT EXISTS idx_question_types_composite ON question_types(composite_key);

-- Tag→genre translation: one row per distinct open tag; genre NULL = maps to no
-- genre (proper nouns land here). Built locally (MiniLM vs genre aliases) by
-- src/measure/genre_map.py; joined at verify time to turn a question's tags
-- into its genre CANDIDATES without any LLM call.
CREATE TABLE IF NOT EXISTS tag_genre_map (
    tag         TEXT PRIMARY KEY,
    genre       TEXT,
    score       REAL,
    map_version TEXT NOT NULL
);

-- Funda/trivia classification (the frozen §2 gate). Measured with the WEAK
-- router (the A/B proved GLM cracks fundas cold and mislabels them trivia), so
-- this is a SEPARATE signal from the GLM difficulty measurements. One verdict
-- per question; re-running the gate overwrites.
CREATE TABLE IF NOT EXISTS classifications (
    question_id   INTEGER PRIMARY KEY REFERENCES questions(id),
    verdict       TEXT,      -- FUNDA | TRIVIA
    p_full        REAL,
    p_direct      REAL,
    p_bare        REAL,
    reducibility  REAL,
    clue_lift     REAL,
    prior_lift    REAL,
    ar_en         INTEGER,
    ar_in         INTEGER,
    es            REAL,
    fs            REAL,
    in_funda_bank INTEGER,
    guesser_model TEXT,
    classified_at TEXT
);

-- Deck-level dedup: content hash of every deck already parsed, so re-dropping the
-- same file (even renamed) is skipped instead of re-uploaded to Gemini/OCR.
CREATE TABLE IF NOT EXISTS processed_decks (
    hash         TEXT PRIMARY KEY,
    filename     TEXT,
    n_questions  INTEGER,
    processed_at TEXT
);

-- Explanation-judge relabel of the bank. Supersedes nothing: `construction` (a
-- length detector) is left untouched. One row per (question, judge version);
-- explains is NULL when the row was not scored (damaged / failed), and `status`
-- says why. prompt_hash holds the judge version (model + SYSTEM hash + budget).
CREATE TABLE IF NOT EXISTS construction_v2 (
    question_id INTEGER NOT NULL,
    explains    INTEGER,
    status      TEXT NOT NULL,
    derivation  TEXT,
    problems    TEXT,
    model       TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    budget      INTEGER,
    judged_at   TEXT NOT NULL,
    PRIMARY KEY (question_id, prompt_hash)
);

-- The funda bank as currently defined. 'judge' = the explanation judge's latest
-- run said EXPLAINS. 'wordplay' = typed name-wordplay (any rank) and not already
-- 'judge'; owner policy keeps these in for now, and the reason column lets them be
-- dropped later without a rebuild. "Latest run" = the prompt_hash of the most
-- recently judged row (note: that is the judge VERSION, not the bare SYSTEM hash).
CREATE VIEW IF NOT EXISTS funda_bank_v2 AS
SELECT q.id AS question_id, 'judge' AS reason, q.question_text, q.answer
FROM questions q JOIN construction_v2 c ON c.question_id = q.id
WHERE c.status = 'explains' AND c.prompt_hash =
      (SELECT prompt_hash FROM construction_v2 ORDER BY judged_at DESC LIMIT 1)
UNION ALL
SELECT q.id, 'wordplay', q.question_text, q.answer
FROM questions q
WHERE q.id IN (SELECT question_id FROM question_types WHERE type = 'name-wordplay')
  AND q.id NOT IN (
      SELECT question_id FROM construction_v2
      WHERE status = 'explains' AND prompt_hash =
            (SELECT prompt_hash FROM construction_v2 ORDER BY judged_at DESC LIMIT 1));
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def bucket_difficulty(p_full, t) -> str | None:
    """Coarse difficulty from the measured signals — buckets, not a precise score,
    because per-question P_full is only reliable at the extremes (test-retest:
    0 and >=0.85 stable, the middle swings ~0.4). So confident labels come ONLY
    from the stable zones; everything uncertain is 'medium'.
        easy   = guesser reliably answers cold        (P_full >= 0.85)
        hard   = not cold AND the hook can't rescue    (P_full <= 0.10, t<=0.30/None)
        medium = the noisy middle + hook-rescuable fundas
    Single source of truth: used at write time and by the backfill."""
    if p_full is None:
        return None
    if p_full >= 0.85:
        return DIFF_EASY
    if p_full <= 0.10 and (t is None or t <= 0.30):
        return DIFF_HARD
    return DIFF_MEDIUM


def _migrate(conn: sqlite3.Connection) -> None:
    """Add columns to pre-existing tables (idempotent). Runs both before and
    after the schema script, so it must tolerate tables that don't exist yet —
    PRAGMA table_info returns empty for those and every check is skipped."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(questions)")}
    if cols:
        if "valid" not in cols:
            conn.execute("ALTER TABLE questions ADD COLUMN valid INTEGER")
        if "validation_note" not in cols:
            conn.execute("ALTER TABLE questions ADD COLUMN validation_note TEXT")
        if "domains_version" not in cols:
            conn.execute("ALTER TABLE questions ADD COLUMN domains_version TEXT")
        if "types_version" not in cols:
            conn.execute("ALTER TABLE questions ADD COLUMN types_version TEXT")
        # Image questions: previously DROPPED at extraction because a text-only
        # pipeline can't measure them. Now kept, with the slide rendered to
        # data/images/<qid>.png so the app can show it. has_image gates serving
        # (a question whose image is missing must not be dealt).
        if "has_image" not in cols:
            conn.execute("ALTER TABLE questions ADD COLUMN has_image INTEGER DEFAULT 0")
        if "image_path" not in cols:
            conn.execute("ALTER TABLE questions ADD COLUMN image_path TEXT")
        if "source_page" not in cols:
            conn.execute("ALTER TABLE questions ADD COLUMN source_page INTEGER")
    tcols = {r[1] for r in conn.execute("PRAGMA table_info(question_types)")}
    if tcols and "composite_key" not in tcols:      # table predates the stack key
        conn.execute("ALTER TABLE question_types ADD COLUMN composite_key TEXT NOT NULL DEFAULT ''")
    mcols = {r[1] for r in conn.execute("PRAGMA table_info(measurements)")}
    if mcols and "difficulty" not in mcols:
        conn.execute("ALTER TABLE measurements ADD COLUMN difficulty TEXT")
    conn.commit()


def get_conn(path: Path = MEASURE_DB_PATH) -> sqlite3.Connection:
    """Open the DB (creating the file + tables if missing)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    # WAL: lets concurrent readers + one writer coexist (multiplayer, parallel
    # measurement jobs) without the 'database is locked' collisions rollback
    # journal mode caused. Persistent in the DB header — set once, sticks.
    # Best-effort: switching modes needs exclusive access, so during a parallel
    # run it may fail — that's fine, rollback + busy_timeout stays correct.
    try:
        conn.execute("PRAGMA journal_mode=WAL")
    except sqlite3.OperationalError:
        pass
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")   # wait up to 30s on a lock, don't error out
    # Migrate BEFORE the schema script: CREATE TABLE IF NOT EXISTS won't add a
    # column to an existing table, so an index over a new column would fail
    # unless the ALTER has already run.
    _migrate(conn)
    conn.executescript(_SCHEMA)
    _migrate(conn)                                # again, for freshly-created tables
    return conn


def update_validation(conn: sqlite3.Connection, question_id: int,
                      valid: int, note: str) -> None:
    """Record a Q/A validation result on the questions row."""
    conn.execute(
        "UPDATE questions SET valid = ?, validation_note = ? WHERE id = ?",
        (int(valid), note, question_id),
    )


def deck_processed(conn: sqlite3.Connection, deck_hash: str) -> bool:
    """True if a deck with this content hash was already parsed."""
    return conn.execute("SELECT 1 FROM processed_decks WHERE hash = ?", (deck_hash,)).fetchone() is not None


def record_deck(conn: sqlite3.Connection, deck_hash: str, filename: str, n_questions) -> None:
    """Mark a deck (by content hash) as parsed."""
    conn.execute(
        "INSERT OR IGNORE INTO processed_decks (hash, filename, n_questions, processed_at) "
        "VALUES (?, ?, ?, ?)",
        (deck_hash, filename, n_questions, _now()),
    )


def upsert_construction_v2(conn: sqlite3.Connection, question_id: int, *,
                           explains, status: str, derivation: str, problems: str,
                           model: str, prompt_hash: str, budget: int) -> None:
    """Record one explanation-judge verdict. Versioned upsert, never a wipe."""
    conn.execute(
        "INSERT OR REPLACE INTO construction_v2 (question_id, explains, status, "
        "derivation, problems, model, prompt_hash, budget, judged_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (question_id, None if explains is None else int(explains), status,
         derivation, problems, model, prompt_hash, budget, _now()),
    )
    conn.commit()


def construction_v2_done(conn: sqlite3.Connection, prompt_hash: str,
                         redo: tuple[str, ...] = ()) -> set[int]:
    """question_ids already judged under this judge version (the resume set).
    'failed' rows are excluded: a transient provider error must stay retryable.
    `redo` lists further statuses to treat as not done (e.g. ('damaged',) after the integrity
    gate changed), so a rerun picks those rows up and the upsert replaces them."""
    skip = ("failed",) + tuple(redo)
    marks = ",".join("?" * len(skip))
    return {r[0] for r in conn.execute(
        f"SELECT question_id FROM construction_v2 WHERE prompt_hash = ? "
        f"AND status NOT IN ({marks})", (prompt_hash, *skip))}


def funda_bank_v2_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """Rows in the funda_bank_v2 view, by reason."""
    return dict(conn.execute(
        "SELECT reason, COUNT(*) FROM funda_bank_v2 GROUP BY reason"))


def set_tags(conn: sqlite3.Connection, question_id: int, tags) -> None:
    """Replace a question's tags in the fetch index."""
    conn.execute("DELETE FROM question_tags WHERE question_id = ?", (question_id,))
    conn.executemany(
        "INSERT OR IGNORE INTO question_tags (question_id, tag) VALUES (?, ?)",
        [(question_id, str(t).strip().lower()) for t in tags if str(t).strip()],
    )


def set_domains(conn: sqlite3.Connection, question_id: int, domains,
                vocab_version: str) -> None:
    """Replace a question's rows in the membership matrix and stamp the vocab
    version on the question (the row-level 'was classified' marker)."""
    conn.execute("DELETE FROM question_domains WHERE question_id = ?", (question_id,))
    conn.executemany(
        "INSERT OR IGNORE INTO question_domains (question_id, domain, rank, vocab_version) "
        "VALUES (?, ?, ?, ?)",
        [(question_id, d, rank, vocab_version) for rank, d in enumerate(domains, 1)],
    )
    conn.execute("UPDATE questions SET domains_version = ? WHERE id = ?",
                 (vocab_version, question_id))


# ── Accounts / sessions ───────────────────────────────────────────────────────

_PBKDF2_ITERS = 200_000


def _hash_pw(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _PBKDF2_ITERS).hex()


def create_user(conn: sqlite3.Connection, username: str, password: str) -> bool:
    """Create an account. Returns False if the username is already taken.
    Caller validates username/password rules; the salted hash is stored, never
    the password."""
    salt = secrets.token_bytes(16)
    try:
        conn.execute(
            "INSERT INTO users (username, pw_hash, pw_salt, created_at) VALUES (?, ?, ?, ?)",
            (username, _hash_pw(password, salt), salt.hex(), _now()))
        conn.commit()
    except sqlite3.IntegrityError:
        return False
    return True


def authenticate(conn: sqlite3.Connection, username: str, password: str) -> bool:
    """True if username exists and the password matches (constant-time compare)."""
    row = conn.execute(
        "SELECT pw_hash, pw_salt FROM users WHERE username = ?", (username,)).fetchone()
    if not row:
        return False
    return hmac.compare_digest(row[0], _hash_pw(password, bytes.fromhex(row[1])))


def create_session(conn: sqlite3.Connection, username: str) -> str:
    """Mint a random session token for a logged-in user."""
    token = secrets.token_urlsafe(32)
    conn.execute(
        "INSERT INTO sessions (token, username, created_at) VALUES (?, ?, ?)",
        (token, username, _now()))
    conn.commit()
    return token


def session_username(conn: sqlite3.Connection, token: str) -> str | None:
    """Username behind a session token, or None if the token is unknown."""
    row = conn.execute(
        "SELECT username FROM sessions WHERE token = ?", (token,)).fetchone()
    return row[0] if row else None


def seen_ids(conn: sqlite3.Connection, user_id: str) -> set[int]:
    """Question ids this user has already been dealt."""
    return {r[0] for r in conn.execute(
        "SELECT question_id FROM user_seen WHERE user_id = ?", (user_id,))}


def record_seen(conn: sqlite3.Connection, user_id: str, question_ids) -> None:
    """Mark questions as dealt to this user (idempotent)."""
    conn.executemany(
        "INSERT OR IGNORE INTO user_seen (user_id, question_id, seen_at) VALUES (?, ?, ?)",
        [(user_id, qid, _now()) for qid in question_ids])
    conn.commit()


def add_domains(conn: sqlite3.Connection, question_id: int, domains,
                vocab_version: str) -> None:
    """Delta-merge: append newly engaged domains AFTER the existing ranks and
    advance the question's vocab stamp — old decisions stay frozen. `domains`
    may be empty (none of the new shelves apply); the stamp still advances.
    'general' is only a nothing-specific placeholder, so it is cleared the
    moment a real domain lands."""
    if domains:
        conn.execute("DELETE FROM question_domains WHERE question_id = ? AND domain = 'general'",
                     (question_id,))
        base = conn.execute("SELECT COALESCE(MAX(rank), 0) FROM question_domains "
                            "WHERE question_id = ?", (question_id,)).fetchone()[0]
        conn.executemany(
            "INSERT OR IGNORE INTO question_domains (question_id, domain, rank, vocab_version) "
            "VALUES (?, ?, ?, ?)",
            [(question_id, d, base + i, vocab_version) for i, d in enumerate(domains, 1)],
        )
    conn.execute("UPDATE questions SET domains_version = ? WHERE id = ?",
                 (vocab_version, question_id))


def composite_key(types) -> str:
    """The order-normalised stack — the unit the generator is conditioned on.
    Sorted so 'origin-story+clue-chain' and 'clue-chain+origin-story' land in
    the SAME bucket instead of splitting one construction across two."""
    return "+".join(sorted(dict.fromkeys(types)))


def set_types(conn: sqlite3.Connection, question_id: int, types,
              type_version: str) -> None:
    """Replace a question's construction-mechanism labels. `types` is ranked
    (primary first); the composite key is stored on every row so grouping by the
    whole stack is a single indexed lookup."""
    key = composite_key(types)
    conn.execute("DELETE FROM question_types WHERE question_id = ?", (question_id,))
    conn.executemany(
        "INSERT OR IGNORE INTO question_types "
        "(question_id, type, rank, composite_key, type_version) VALUES (?, ?, ?, ?, ?)",
        [(question_id, t, rank, key, type_version) for rank, t in enumerate(types, 1)])
    conn.execute("UPDATE questions SET types_version = ? WHERE id = ?",
                 (type_version, question_id))


def questions_by_tags(conn: sqlite3.Connection, tags: list[str]) -> list[tuple]:
    """Fetch questions matching ANY of `tags`, ranked by how many matched.
    The primitive behind "make a quiz on X" — the AI maps the request to tags,
    this returns the candidate questions (id, question_text, answer, hits)."""
    tags = [t.strip().lower() for t in tags if t.strip()]
    if not tags:
        return []
    placeholders = ",".join("?" * len(tags))
    return conn.execute(
        f"SELECT q.id, q.question_text, q.answer, COUNT(*) AS hits "
        f"FROM questions q JOIN question_tags t ON t.question_id = q.id "
        f"WHERE t.tag IN ({placeholders}) GROUP BY q.id ORDER BY hits DESC",
        tags,
    ).fetchall()


def insert_question(conn: sqlite3.Connection, question_text: str, answer: str,
                    label: str) -> int:
    """Insert a question (idempotent on (question_text, answer)); return its id."""
    conn.execute(
        "INSERT OR IGNORE INTO questions (question_text, answer, label, created_at) "
        "VALUES (?, ?, ?, ?)",
        (question_text, answer, label, _now()),
    )
    row = conn.execute(
        "SELECT id FROM questions WHERE question_text = ? AND answer = ?",
        (question_text, answer),
    ).fetchone()
    return row[0]


def set_question_image(conn: sqlite3.Connection, question_id: int,
                       image_path: str, source_page: int | None = None) -> None:
    """Attach a rendered slide image to a question. has_image=1 makes it eligible
    for image rounds; serving must check the file still exists."""
    conn.execute(
        "UPDATE questions SET has_image = 1, image_path = ?, source_page = ? WHERE id = ?",
        (image_path, source_page, question_id))


def upsert_measurement(conn: sqlite3.Connection, question_id: int, q_direct: str,
                       p_full: float, p_direct: float, reducibility: float,
                       clue_lift: float, t, hook, n_samples: int,
                       guesser_model: str) -> None:
    """Insert or replace the measurement for (question_id, guesser_model). t/hook
    are None on non-degenerate rows (P_full >= threshold)."""
    conn.execute(
        "INSERT OR REPLACE INTO measurements "
        "(question_id, q_direct, p_full, p_direct, reducibility, clue_lift, t, hook, "
        " n_samples, guesser_model, difficulty, measured_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (question_id, q_direct, p_full, p_direct, reducibility, clue_lift, t, hook,
         n_samples, guesser_model, bucket_difficulty(p_full, t), _now()),
    )
