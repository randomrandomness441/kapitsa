"""
server.py — FundaQuiz round server (zero-dependency, stdlib http.server).

Serves the slide-viewer UI (app/static/) and JSON endpoints:

    POST /api/signup  {username, password}  → { token, username } | { error }
    POST /api/login   {username, password}  → { token, username } | { error }
    GET  /api/round?topic=<text>&n=<int>&token=<session-token>&difficulty=easy|medium|hard
        → { "topic", "mode", "questions": [...], "note"? }   — a round
        (difficulty is optional; it filters to that coarse bucket — measured
         questions only, since unmeasured ones have no difficulty yet)
        → { "message": ... }                                  — chat reply (not a topic)
        → { "error": "auth", ... }                            — token missing/expired

Fetch is a resolution CASCADE, precision-first (the verified closed-vocabulary
question_domains matrix beats embeddings, which quiz misdirection actively
fools — a troll review naming Cillian Murphy IS a bollywood question):

    1. chat      "hi", "help", one-letter noise → conversational reply, no round
    2. general   "general/anything/random"     → the WHOLE bank (general = universe,
                 no domain filter — untagged questions included)
    3. genre     topic (or its words) names a genre or alias → HARD filter on
                 question_domains (weight 1/rank: primary claims trusted most)
    4. tag       exact open-tag match ("tom cruise")          → question_tags lookup
    5. semantic  everything else ("GOT", "underdog stories")  → Qdrant hybrid (RRF)

Every mode excludes questions the uid has already been dealt (user_seen) and
SAMPLES from the candidate pool (weighted, without replacement) instead of a
deterministic top-n — same query twice gives different rounds. Pool exhausted →
repeats are dealt (flagged in "note") rather than deleting history.

Run (from repo root, Qdrant up for semantic mode):
    python3 -m app.server           # → http://localhost:8000
"""

import argparse
import json
import re
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rapidfuzz import fuzz

from app import search
from config import GUESSER_ZAI_MODEL
from constants import DIFF_EASY, DIFF_HARD, DIFF_MEDIUM, IMAGE_URL_PREFIX
from src.measure.db import (
    authenticate,
    create_session,
    create_user,
    get_conn,
    record_seen,
    seen_ids,
    session_username,
)

STATIC = Path(__file__).parent / "static"

# Search/ranking lives in app/search.py — this module is HTTP + auth only.

# ── Round Creator board ───────────────────────────────────────────────────────

def _topic_pool(conn, topic: str) -> list[tuple]:
    """Candidate pool for one board column — the search engine's ranked fusion."""
    return search.candidate_pool(conn, topic)


def _pick_spread(ranked: list, n: int) -> list:
    """n items evenly spanning an easy→hard-ranked list (so tiles ramp in difficulty)."""
    if len(ranked) <= n:
        return ranked
    step = (len(ranked) - 1) / (n - 1)
    return [ranked[round(i * step)] for i in range(n)]


def _diff_label(p_full) -> str:
    if p_full is None:
        return "unrated"
    if p_full >= 0.7:
        return DIFF_EASY
    if p_full >= 0.3:
        return DIFF_MEDIUM
    return DIFF_HARD


def board_data(topics: list[str], n: int, uid: str) -> dict:
    """One column per topic, each filled with n questions ranked easy→hard by
    P_full (glm-4.5-air) and priced 10..10n. Answers are NOT sent — /api/check
    verifies server-side so the board can't be cheated."""
    conn = get_conn()
    try:
        seen = seen_ids(conn, uid)
        pf = {r[0]: r[1] for r in conn.execute(
            "SELECT question_id, p_full FROM measurements WHERE guesser_model = ?",
            (GUESSER_ZAI_MODEL,))}
        rounds = []
        dealt: list[int] = []
        for topic in topics[:6]:
            pool = [r for r in _topic_pool(conn, topic) if r[0] not in seen]
            # easy first: measured by P_full desc, unmeasured (no difficulty) last
            ranked = sorted(pool, key=lambda r: (r[0] not in pf, -pf.get(r[0], -1)))
            cells = _pick_spread(ranked, n)
            dealt.extend(r[0] for r in cells)
            rounds.append({"topic": topic, "cells": [
                {"id": r[0], "question": r[1], "score": (i + 1) * 10,
                 "difficulty": _diff_label(pf.get(r[0]))}
                for i, r in enumerate(cells)]})
        # Record on DEAL, not only on answer. /api/check records too, but it only
        # fires when a player submits — so re-dealing a board without answering
        # used to return the identical questions every time.
        if dealt:
            record_seen(conn, uid, dealt)
        return {"rounds": rounds, "n": n}
    finally:
        conn.close()


def suggest(prefix: str) -> dict:
    """Autocomplete — delegates to the search engine."""
    conn = get_conn()
    try:
        return {"suggestions": search.suggest(conn, prefix)}
    finally:
        conn.close()


_ARTICLE = re.compile(r"^(the|a|an) ")


def _norm(s: str) -> str:
    """Lowercase, strip punctuation + a leading article, collapse spaces."""
    s = re.sub(r"[^a-z0-9 ]", "", s.lower().strip())
    return re.sub(r"\s+", " ", _ARTICLE.sub("", s)).strip()


def check_answer(qid: int, guess: str, uid: str) -> dict:
    """Layer-1 fuzzy check: normalized token-set ratio, no model call — scales
    to any number of players. Records the question as seen (played)."""
    conn = get_conn()
    try:
        row = conn.execute("SELECT answer FROM questions WHERE id = ?", (qid,)).fetchone()
        if not row:
            return {"error": "unknown question"}
        answer = row[0]
        correct = fuzz.token_set_ratio(_norm(guess), _norm(answer)) >= 82 if guess.strip() else False
        record_seen(conn, uid, [qid])
        return {"correct": correct, "answer": answer}
    finally:
        conn.close()


def reveal_answer(qid: int, uid: str) -> dict:
    """Give up on a question and show the answer.

    Separate from check_answer because the board never ships answers to the
    browser — board_data sends only id/question/score/difficulty, so revealing
    has to be a server round-trip. Records the question as seen, exactly like a
    real attempt would, so a revealed question is not dealt again."""
    conn = get_conn()
    try:
        row = conn.execute("SELECT answer FROM questions WHERE id = ?", (qid,)).fetchone()
        if not row:
            return {"error": "unknown question"}
        record_seen(conn, uid, [qid])
        return {"answer": row[0]}
    finally:
        conn.close()


def build_round(topic: str, n: int, uid: str | None,
                difficulty: str | None = None, widen: bool = False) -> dict:
    """Deal a round — delegates the whole pipeline to the search engine."""
    conn = get_conn()
    try:
        return search.search(conn, topic, n, uid, difficulty, widen=widen)
    finally:
        conn.close()


# ── Auth: validation + handlers ───────────────────────────────────────────────

MIN_PW = 8
MAX_USERNAME = 32


def _validate_credentials(username: str, password: str) -> str | None:
    """Return an error message if invalid, else None."""
    if not username:
        return "Username can't be empty."
    if len(username) > MAX_USERNAME:
        return f"Username must be at most {MAX_USERNAME} characters."
    if len(password) < MIN_PW:
        return f"Password must be at least {MIN_PW} characters."
    return None


def do_signup(username: str, password: str) -> dict:
    username = username.strip()
    err = _validate_credentials(username, password)
    if err:
        return {"error": err}
    conn = get_conn()
    try:
        if not create_user(conn, username, password):
            return {"error": "That username is taken."}
        return {"token": create_session(conn, username), "username": username}
    finally:
        conn.close()


def do_login(username: str, password: str) -> dict:
    username = username.strip()
    conn = get_conn()
    try:
        if not authenticate(conn, username, password):
            return {"error": "Wrong username or password."}
        return {"token": create_session(conn, username), "username": username}
    finally:
        conn.close()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(STATIC), **k)

    def _uid_from_token(self, token: str | None) -> str | None:
        if not token:
            return None
        conn = get_conn()
        try:
            return session_username(conn, token)
        finally:
            conn.close()

    def do_GET(self):
        if self.path.startswith("/api/round"):
            params = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            topic = (params.get("topic", [""])[0]).strip()
            uid = self._uid_from_token((params.get("token", [""])[0]).strip())
            if uid is None:
                return self._json({"error": "auth", "message": "Please log in to play."})
            try:
                n = max(1, min(20, int(params.get("n", ["6"])[0])))
            except ValueError:
                n = 6
            difficulty = (params.get("difficulty", [""])[0]).strip().lower() or None
            widen = (params.get("widen", [""])[0]).strip() == "1"
            self._json(build_round(topic, n, uid, difficulty, widen) if topic
                       else {"message": _CHAT_REPLY})
        elif self.path.startswith("/api/board"):
            params = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            uid = self._uid_from_token((params.get("token", [""])[0]).strip())
            if uid is None:
                return self._json({"error": "auth", "message": "Please log in to play."})
            topics = [t.strip() for t in (params.get("topics", [""])[0]).split(",") if t.strip()]
            try:
                n = max(3, min(6, int(params.get("n", ["6"])[0])))
            except ValueError:
                n = 6
            self._json(board_data(topics, n, uid) if topics else {"rounds": [], "n": n})
        elif self.path.startswith(IMAGE_URL_PREFIX + "/"):
            # Serve a question's rendered slide. Path traversal is impossible:
            # the id is parsed as an int and the path comes from the DB.
            try:
                qid = int(self.path.rsplit("/", 1)[-1].split(".")[0])
            except ValueError:
                return self._json({"error": "bad id"}, status=400)
            conn = get_conn()
            try:
                row = conn.execute(
                    "SELECT image_path FROM questions WHERE id = ? AND has_image = 1",
                    (qid,)).fetchone()
            finally:
                conn.close()
            img = Path(row[0]) if row and row[0] else None
            if not img or not img.exists():
                return self._json({"error": "no image"}, status=404)
            data = img.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            self.wfile.write(data)
        elif self.path.startswith("/api/suggest"):
            params = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            self._json(suggest((params.get("q", [""])[0])))
        else:
            super().do_GET()

    def do_POST(self):
        if self.path not in ("/api/signup", "/api/login", "/api/check", "/api/reveal"):
            return self._json({"error": "not found"}, status=404)
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or "{}")
        except (ValueError, json.JSONDecodeError):
            return self._json({"error": "Bad request."}, status=400)
        if self.path == "/api/check":
            uid = self._uid_from_token(str(body.get("token", "")))
            if uid is None:
                return self._json({"error": "auth"}, status=401)
            try:
                qid = int(body.get("id"))
            except (TypeError, ValueError):
                return self._json({"error": "bad id"}, status=400)
            return self._json(check_answer(qid, str(body.get("guess", "")), uid))
        if self.path == "/api/reveal":
            uid = self._uid_from_token(str(body.get("token", "")))
            if uid is None:
                return self._json({"error": "auth"}, status=401)
            try:
                qid = int(body.get("id"))
            except (TypeError, ValueError):
                return self._json({"error": "bad id"}, status=400)
            return self._json(reveal_answer(qid, uid))
        result = (do_signup if self.path == "/api/signup" else do_login)(
            str(body.get("username", "")), str(body.get("password", "")))
        self._json(result, status=200 if "token" in result else 400)

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):        # quiet
        pass


def main():
    parser = argparse.ArgumentParser(description="FundaQuiz round server + UI.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with ThreadingHTTPServer(("", args.port), Handler) as httpd:
        print(f"FundaQuiz → http://localhost:{args.port}")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
