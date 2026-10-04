"""
search.py — FundaQuiz search engine.

The product guarantees (PM spec):
  1. Never empty   — a query always yields a round (closest-comes fallback).
  2. Precise-first — when a genre/tag match is rich, those questions OWN the
                     result; semantic neighbours only RANK within that set.
                     (Stops 'food' returning a Bangladesh program at #1.)
  3. Fuzzy-when-thin — no/weak precision match → semantic backfills, so a
                     nonsense or rare query still returns the closest questions.

Pure pipeline, no HTTP — app/server.py calls search(). CLI-testable via main:

    python3 -m app.search "game of thrones" -n 6
    python3 -m app.search "food" --debug
"""

from __future__ import annotations

import argparse
import random
import re
import sqlite3
from typing import Iterable

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from config import GUESSER_ZAI_MODEL, QDRANT_URL
from constants import (DIFFICULTIES, IMAGE_URL_PREFIX, INTENT_CHAT, INTENT_GENERAL,
                       INTENT_IMAGES, INTENT_SEARCH, LABEL_TRIVIA, STATUS_EXHAUSTED,
                       STATUS_FRESH, STATUS_WIDENED)
from embedding import get_embedder
from src.llm.tagging import GENRE_ALIASES
from src.measure.index import BANK_COLLECTION

# ── Config ────────────────────────────────────────────────────────────────────
# Fusion weights: precision sources outweigh semantic (semantic is recall/backup).
WEIGHTS        = {"tag": 1.7, "genre": 1.6, "semantic": 1.0}
RRF_K          = 60          # reciprocal-rank-fusion constant
RICH_THRESHOLD = 12          # ≥ this many precision hits → precision owns the round
RECALL_LIMIT   = 30          # candidates pulled per source
SAMPLE_POOL    = 24          # how many top candidates to sample a round from
# When every candidate has been seen, widen the net before recycling: a user who
# played 10 rounds of "tom cruise" had seen all 30 candidates, so the sampler
# fell straight through to repeats. Deeper recall gives the seen-filter room.
DEEP_RECALL    = 120         # semantic candidates fetched once the shallow pool is exhausted

# FundaQuiz serves FUNDAS. The questions table also holds ~1,817 OpenTDB trivia
# rows, fetched only as the NEGATIVE class so the construction judge and the §7
# gate had something to validate against. They were never meant to be playable,
# but the serving filter used to check `valid` alone — which only catches bad
# extractions — so 52% of everything the app could deal was recall-not-reasoning.
# It surfaced as "Which driver won 7 F1 titles?" priced at 60 points: trivia,
# and unmeasured, so it also sorted to the hardest slot.
#
# Every pool (semantic, tag, genre, keyword, image) routes through _OK, so the
# construction verdict is enforced here once rather than at five call sites.
# Nothing is deleted; the trivia stays in the table for the classifier.
#
# TWO conditions, because one is not enough:
#   label != 'trivia'  PROVENANCE. We fetched 1,649 rows from OpenTDB as the
#                      classifier's negative class and stamped them label='trivia'.
#                      We KNOW what they are — no inference required.
#   constructed = 1    JUDGEMENT. The deck itself contains ~216 trivia questions
#                      that provenance alone cannot spot.
#
# Filtering on the judge alone let 48 OpenTDB rows through, because the judge is
# 92.3% overall but errs far worse on that style — it passed "Which of the
# following was not one of The Magnificent Seven?" as constructed. Provenance is
# certain where the judge is probabilistic; use each for what it actually knows.
_OK = ("(q.valid IS NULL OR q.valid = 1) AND (q.label IS NULL OR q.label != 'trivia') "
       "AND EXISTS (SELECT 1 FROM construction c "
       "WHERE c.question_id = q.id AND c.constructed = 1)")
_STOP = {"a", "an", "the", "of", "on", "in", "about", "around", "for", "and",
         "quiz", "round", "question", "questions", "some", "me", "give", "want"}
_GENERAL = {"general", "anything", "any", "random", "mixed", "everything",
            "surprise me", "all", "misc"}
_GREETINGS = {"hi", "hii", "hiii", "hello", "hey", "heya", "yo", "sup", "hola",
              "namaste", "howdy", "thanks", "thank you", "ok", "okay",
              "who are you", "help"}

_CHAT_REPLY = ("Hey! Name a topic and I'll deal you a round — a genre "
               "(bollywood, cricket, history…), a person (tom cruise), a thing "
               "(game of thrones), or just say 'anything'.")

# genre name + aliases + each hyphen-word → genre ("food"→food-drink, "business"→business-brands)
_GENRE_PART_SKIP = {"other"}
_GENRE_LOOKUP: dict[str, str] = {}
for _g, _al in GENRE_ALIASES.items():
    if _g == "general":
        continue
    _GENRE_LOOKUP[_g] = _g
    _GENRE_LOOKUP[_g.replace("-", " ")] = _g
    for _a in _al:
        _GENRE_LOOKUP[_a] = _g
    for _part in _g.split("-"):
        if _part not in _GENRE_PART_SKIP:
            _GENRE_LOOKUP.setdefault(_part, _g)

# ── Shared clients (lazy singletons) ──────────────────────────────────────────
_client: QdrantClient | None = None
_embedder = None


def _qdrant() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(url=QDRANT_URL)
    return _client


def _embed(text: str) -> list[float]:
    global _embedder
    if _embedder is None:
        _embedder = get_embedder()
    return _embedder.encode(text, normalize_embeddings=True).tolist()


# ── 1. Normalize + 2. Intent ──────────────────────────────────────────────────
def normalize(raw: str) -> str:
    """Strip 'a quiz about …' / '… quiz' framing down to the actual theme."""
    t = raw.lower().strip()
    t = re.sub(r"^(a |an |the )?(quiz|round|questions?)( about| on| around| for)?\s+", "", t)
    t = re.sub(r"\s+(quiz|round|questions?)$", "", t)
    return t.strip()


# "images"/"picture round" is its own intent: the user wants questions that SHOW
# something, regardless of topic. Those are the questions extraction used to drop.
_IMAGE_INTENT = {"images", "image", "picture", "pictures", "picture round",
                 "image round", "visual", "visuals", "photo", "photos"}


def intent(cleaned: str) -> str:
    """'chat' | 'general' | 'images' | 'search'."""
    if not cleaned or len(cleaned) <= 2 or cleaned in _GREETINGS:
        return INTENT_CHAT
    if cleaned in _IMAGE_INTENT:
        return INTENT_IMAGES
    return INTENT_GENERAL if cleaned in _GENERAL else INTENT_SEARCH


# ── 3. Retrieval — each source returns [(id, question, answer), …] ─────────────
def resolve_genres(cleaned: str) -> list[str]:
    out: list[str] = []
    if cleaned in _GENRE_LOOKUP:
        out.append(_GENRE_LOOKUP[cleaned])
    for w in re.findall(r"[a-z0-9']+", cleaned):
        if w not in _STOP and w in _GENRE_LOOKUP and _GENRE_LOOKUP[w] not in out:
            out.append(_GENRE_LOOKUP[w])
    return out


def resolve_tags(cleaned: str, conn) -> list[str]:
    """Stored tag surface forms matching the phrase: exact + hyphen/space
    variants, then a LIKE match on the full phrase, and only then single words.

    Word-splitting is the last resort on purpose: 'tom cruise' has no exact tag,
    and splitting it matched the generic tag 'tom' — which pulled in unrelated
    questions (a Bertrand Russell teapot funda) that had nothing to do with the
    actor. A multi-word phrase must match as a phrase, or not at all."""
    tags: list[str] = []
    for v in {cleaned, cleaned.replace(" ", "-"), cleaned.replace("-", " ")}:
        if conn.execute("SELECT 1 FROM question_tags WHERE tag = ? LIMIT 1", (v,)).fetchone():
            if v not in tags:
                tags.append(v)
    if tags:
        return tags

    words = [w for w in re.findall(r"[a-z0-9']+", cleaned) if w not in _STOP]
    if not words:
        return []

    # phrase-contained tags: 'tom cruise' -> 'tom cruise films', 'cruise-ship'? no —
    # requires the WHOLE phrase inside the tag, so single generic words can't win
    if len(words) > 1:
        like = f"%{cleaned}%"
        phrase_tags = [r[0] for r in conn.execute(
            "SELECT DISTINCT tag FROM question_tags WHERE tag LIKE ? LIMIT 10", (like,))]
        if phrase_tags:
            return phrase_tags
        # multi-word query with no phrase match → let semantic handle it rather
        # than matching a stray common word
        return []

    ph = ",".join("?" * len(words))
    return [r[0] for r in conn.execute(
        f"SELECT DISTINCT tag FROM question_tags WHERE tag IN ({ph})", words)]


def genre_pool(conn, genres: list[str]) -> list[tuple]:
    if not genres:
        return []
    ph = ",".join("?" * len(genres))
    return conn.execute(
        f"SELECT q.id, q.question_text, q.answer FROM questions q "
        f"JOIN question_domains d ON d.question_id = q.id "
        f"WHERE d.domain IN ({ph}) AND {_OK} GROUP BY q.id", genres).fetchall()


def tag_pool(conn, tags: list[str]) -> list[tuple]:
    if not tags:
        return []
    ph = ",".join("?" * len(tags))
    return conn.execute(
        f"SELECT q.id, q.question_text, q.answer FROM questions q "
        f"JOIN question_tags t ON t.question_id = q.id "
        f"WHERE t.tag IN ({ph}) AND {_OK} GROUP BY q.id", tags).fetchall()


_FUNDA_IDS: set[int] | None = None


def _funda_ids(conn) -> set[int]:
    """Ids the construction judge called funda. Cached for the process — the
    verdicts are a batch output that only changes when the judge is re-run, and
    the alternative is this query on every semantic search. Restart to refresh."""
    global _FUNDA_IDS
    if _FUNDA_IDS is None:
        _FUNDA_IDS = {r[0] for r in conn.execute(
            "SELECT question_id FROM construction WHERE constructed = 1")}
    return _FUNDA_IDS


def semantic_pool(conn, query: str, limit: int | None = None) -> list[tuple]:
    """Qdrant hybrid: vector recall fused (RRF) with an exact-tag arm. This is the
    closest-comes engine — the only source that returns something for any query.
    `limit` widens recall when the shallow pool has been exhausted by seen-history."""
    limit = limit or RECALL_LIMIT
    qvec = _embed(query)
    ok = FieldCondition(key="ok", match=MatchValue(value=True))
    semantic = _qdrant().query_points(BANK_COLLECTION, query=qvec,
                                      query_filter=Filter(must=[ok]),
                                      limit=limit).points
    keyword = _qdrant().query_points(
        BANK_COLLECTION, query=qvec,
        query_filter=Filter(must=[ok, FieldCondition(key="tags", match=MatchAny(any=[query]))]),
        limit=limit).points
    scores, payload = {}, {}
    for weight, hits in ((1.5, keyword), (1.0, semantic)):
        for rank, p in enumerate(hits):
            scores[p.id] = scores.get(p.id, 0.0) + weight / (RRF_K + rank + 1)
            payload[p.id] = p.payload
    # Qdrant knows nothing about the construction verdict — its payload filter is
    # `ok` (valid extraction) only, so _OK cannot reach this path and trivia would
    # leak in through semantic recall even after the SQL pools were filtered.
    # Filtering by id here keeps the funda-only guarantee true for EVERY source.
    fundas = _funda_ids(conn)
    return [(i, payload[i]["question"], payload[i]["answer"])
            for i in scores if i in fundas]


# ── 4. Ranking — precision-first fuse ─────────────────────────────────────────
def _rrf(pools: dict[str, list], weights: dict[str, float]) -> list[tuple]:
    """Reciprocal Rank Fusion across sources. Returns [(id, q, a, score)]."""
    scores: dict = {}
    meta: dict = {}
    for src, rows in pools.items():
        w = weights.get(src, 1.0)
        for rank, r in enumerate(rows):
            qid = r[0]
            scores[qid] = scores.get(qid, 0.0) + w / (RRF_K + rank + 1)
            meta[qid] = (r[1], r[2])
    return [(qid, meta[qid][0], meta[qid][1], scores[qid])
            for qid in sorted(scores, key=scores.get, reverse=True)]


def rank(pools: dict[str, list], n_target: int) -> list[tuple]:
    """Precision-first: if genre+tag are rich (≥ RICH_THRESHOLD), they OWN the
    result and semantic only orders them (no noise leaking in). Otherwise full
    fusion so semantic backfills thin/absent precision → closest always comes."""
    fused = _rrf(pools, WEIGHTS)
    precision_ids = {r[0] for r in pools.get("genre", []) + pools.get("tag", [])}
    if len(precision_ids) >= RICH_THRESHOLD:
        return [r for r in fused if r[0] in precision_ids] or fused
    return fused


# ── 5. Constraints + 6. Selection ─────────────────────────────────────────────
def apply_difficulty(ranked, conn, difficulty: str | None) -> tuple[list, str | None]:
    if difficulty not in DIFFICULTIES:
        return ranked, None
    ids = {r[0] for r in conn.execute(
        "SELECT question_id FROM measurements WHERE guesser_model = ? AND difficulty = ?",
        (GUESSER_ZAI_MODEL, difficulty))}
    filtered = [r for r in ranked if r[0] in ids]
    return filtered, (None if filtered else f"no {difficulty} questions on this topic yet")


def _weighted_sample(rows: list[tuple], n: int) -> list[tuple]:
    """Sample n without replacement, weighted by fused score (variety)."""
    pool, picked = list(rows), []
    while pool and len(picked) < n:
        total = sum(r[3] for r in pool)
        x, acc = random.uniform(0, total or 1), 0.0
        for j, r in enumerate(pool):
            acc += r[3]
            if x <= acc:
                picked.append(pool.pop(j)); break
    return picked


def select(ranked, n: int, seen: set[int]) -> tuple[list[tuple], str | None]:
    """Seen-exclusion (sampling without replacement) + graceful topup when a user
    clears the fresh pool. Returns (picked rows, user-facing note)."""
    if not ranked:
        return [], None
    unseen = [r for r in ranked if r[0] not in seen]
    if len(unseen) >= n:
        return _weighted_sample(unseen[:SAMPLE_POOL], n), None
    if unseen:
        note = f"only {len(unseen)} fresh left on this topic — added repeats"
        repeats = _weighted_sample([r for r in ranked if r[0] in seen], n - len(unseen))
        return unseen + repeats, note
    return _weighted_sample(ranked[:SAMPLE_POOL], n), "you've cleared this topic — dealing repeats"


# ── 7. Orchestration ──────────────────────────────────────────────────────────
def suggest(conn, prefix: str) -> list[dict]:
    """Autocomplete the search box from the real search space — genres + tags
    that actually have questions — so a round can't be built on an empty keyword.
    Ranked by question count."""
    p = prefix.strip().lower()
    if len(p) < 2:
        return []
    out, seen = [], set()
    for key, genre in _GENRE_LOOKUP.items():
        if key.startswith(p) and genre not in seen:
            cnt = conn.execute("SELECT COUNT(DISTINCT question_id) FROM question_domains "
                               "WHERE domain = ?", (genre,)).fetchone()[0]
            out.append({"label": genre, "count": cnt, "kind": "genre"}); seen.add(genre)
    for tag, cnt in conn.execute(
            "SELECT tag, COUNT(DISTINCT question_id) c FROM question_tags "
            "WHERE tag LIKE ? GROUP BY tag HAVING c >= 2 ORDER BY c DESC LIMIT 20", (p + "%",)):
        if tag not in seen:
            out.append({"label": tag, "count": cnt, "kind": "tag"}); seen.add(tag)
    out.sort(key=lambda x: -x["count"])
    return out[:8]


def candidate_pool(conn, topic: str) -> list[tuple]:
    """Fused, ranked candidate list for a topic (used by the Round Creator board)."""
    cleaned = normalize(topic)
    if intent(cleaned) != INTENT_SEARCH:
        return []
    pools = _gather(conn, cleaned)
    return rank(pools, RECALL_LIMIT) if pools else []


def keyword_pool(conn, cleaned: str) -> list[tuple]:
    """SQL LIKE fallback over question text + answer. Not clever, but it needs no
    Qdrant — this is what keeps 'never empty' true during a vector-store outage."""
    words = [w for w in re.findall(r"[a-z0-9']+", cleaned) if w not in _STOP and len(w) > 2]
    if not words:
        return []
    clause = " OR ".join(["q.question_text LIKE ? OR q.answer LIKE ?"] * len(words))
    params = [x for w in words for x in (f"%{w}%", f"%{w}%")]
    return conn.execute(
        f"SELECT q.id, q.question_text, q.answer FROM questions q "
        f"WHERE ({clause}) AND {_OK} LIMIT {RECALL_LIMIT}", params).fetchall()


def _gather(conn, cleaned: str, deep: bool = False) -> dict[str, list]:
    """Collect candidates from every available source. Semantic is best-effort:
    if Qdrant is down we still return genre/tag/keyword hits rather than nothing."""
    pools: dict[str, list] = {}
    try:
        sem = semantic_pool(conn, cleaned, DEEP_RECALL if deep else None)
        if sem:
            pools["semantic"] = sem
    except Exception:
        pass                                   # vector store unavailable — degrade
    g = genre_pool(conn, resolve_genres(cleaned))
    if g:
        pools["genre"] = g
    t = tag_pool(conn, resolve_tags(cleaned, conn))
    if t:
        pools["tag"] = t
    if not pools:                              # last resort: substring match
        kw = keyword_pool(conn, cleaned)
        if kw:
            pools["semantic"] = kw             # ranked like a recall source
    return pools


def _with_images(conn, picked: list[tuple]) -> list[dict]:
    """Shape picked rows for the client, flagging which carry a slide image so
    the viewer can render it (served by GET /img/<id>)."""
    if not picked:
        return []
    ids = [r[0] for r in picked]
    ph = ",".join("?" * len(ids))
    with_img = {r[0] for r in conn.execute(
        f"SELECT id FROM questions WHERE id IN ({ph}) AND has_image = 1", ids)}
    return [{"id": r[0], "question": r[1], "answer": r[2],
             "image": f"{IMAGE_URL_PREFIX}/{r[0]}" if r[0] in with_img else None}
            for r in picked]


def search(conn, topic: str, n: int, uid: str | None,
           difficulty: str | None = None, debug: bool = False,
           widen: bool = False) -> dict:
    """The single entrypoint. Returns the client response dict."""
    cleaned = normalize(topic)
    kind = intent(cleaned)
    if kind == INTENT_CHAT:
        return {"message": _CHAT_REPLY}
    if kind == INTENT_IMAGES:
        ranked = [(r[0], r[1], r[2], 1.0) for r in conn.execute(
            f"SELECT q.id, q.question_text, q.answer FROM questions q "
            f"WHERE q.has_image = 1 AND {_OK}")]
        mode = INTENT_IMAGES
    elif kind == INTENT_GENERAL:
        ranked = [(r[0], r[1], r[2], 1.0) for r in conn.execute(
            f"SELECT q.id, q.question_text, q.answer FROM questions q WHERE {_OK}")]
        mode = INTENT_GENERAL
    else:
        pools = _gather(conn, cleaned)
        ranked = rank(pools, n) if pools else []
        mode = INTENT_SEARCH

    ranked, note = apply_difficulty(ranked, conn, difficulty)
    if not ranked:
        return {"topic": topic, "mode": mode, "difficulty": difficulty,
                "note": note or "nothing found", "questions": []}

    from src.measure.db import seen_ids
    seen = seen_ids(conn, uid) if uid else set()
    fresh = [r for r in ranked if r[0] not in seen]
    status = STATUS_FRESH

    # Exhaustion is a PRODUCT state, not something to paper over. Strong matches
    # for a topic are finite; when they run out we stop and ASK rather than
    # silently serving progressively weaker semantic neighbours (which is how a
    # Bertrand Russell teapot ended up in a "tom cruise" round).
    if uid and mode in (INTENT_SEARCH, INTENT_IMAGES) and len(fresh) < n:
        if not widen:
            return {"topic": topic, "mode": mode, "difficulty": difficulty,
                    "status": STATUS_EXHAUSTED, "questions": [],
                    "fresh_left": len(fresh),
                    "message": (f"You've played all the {topic} questions we have."
                                if not fresh else
                                f"Only {len(fresh)} fresh {topic} question(s) left."),
                    "can_widen": True}
        # user opted in: widen recall, and LABEL what they're getting
        deep = rank(_gather(conn, cleaned, deep=True), n)
        deep, _ = apply_difficulty(deep, conn, difficulty)
        if len(deep) > len(ranked):
            ranked, status = deep, STATUS_WIDENED
            fresh = [r for r in ranked if r[0] not in seen]

    picked, sel_note = select(ranked, n, seen)
    if uid and picked:
        from src.measure.db import record_seen
        record_seen(conn, uid, [r[0] for r in picked])

    resp = {"topic": topic, "mode": mode, "difficulty": difficulty,
            "status": status, "note": sel_note or note,
            "questions": _with_images(conn, picked)}
    if status == STATUS_WIDENED:
        resp["message"] = f"Related picks — loosely connected to {topic}."
    if debug:
        resp["debug"] = {"cleaned": cleaned, "seen": len(seen),
                         "candidates": len(ranked), "fresh": len(fresh)}
    return resp


# ── CLI ───────────────────────────────────────────────────────────────────────
def _cli():
    from config import MEASURE_DB_PATH
    p = argparse.ArgumentParser(description="FundaQuiz search — test without the server.")
    p.add_argument("topic")
    p.add_argument("-n", type=int, default=6)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    conn = sqlite3.connect(MEASURE_DB_PATH)
    for q in search(conn, args.topic, args.n, uid=None, debug=args.debug)["questions"]:
        print(f"  • {q['question'][:72]}")
        print(f"      → {q['answer'][:48]}")
    conn.close()


if __name__ == "__main__":
    _cli()
