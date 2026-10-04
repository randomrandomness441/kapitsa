"""
fetch_trivia.py — Pull TRIVIA questions from OpenTDB into the questions table.

Why: the bank is ~98% funda and every row is `label='unknown'`, so a funda/trivia
judge trained on it degenerates to "always FUNDA" at ~97% accuracy. OpenTDB gives
the missing NEGATIVE class — direct-recall questions ("When was Tesla founded?")
with no hidden construction, which is exactly what a funda is not.

These land with `label='trivia'` (the bank's own rows stay 'unknown'), so the two
classes are separable downstream.

API notes (opentdb.com):
  * max 50 questions per request
  * ~1 request / 5s, else RESPONSE_CODE 5 (rate limit)
  * a session token prevents the same question coming back twice

Usage (repo root):
    python3 -m src.measure.fetch_trivia              # 500 (default)
    python3 -m src.measure.fetch_trivia --n 1000
"""

import argparse
import html
import json
import time
import urllib.parse
import urllib.request

from constants import LABEL_TRIVIA
from src.measure.db import get_conn, insert_question

API      = "https://opentdb.com/api.php"
TOKEN_API = "https://opentdb.com/api_token.php"
PER_CALL = 50      # API maximum
DELAY    = 5.5     # API allows ~1 request / 5s


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "FundaQuiz/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def _session_token() -> str | None:
    """A token makes OpenTDB never repeat a question within the session."""
    try:
        return _get(f"{TOKEN_API}?command=request").get("token")
    except Exception:
        return None                                   # fall back to untokened


def _clean(text: str) -> str:
    """OpenTDB HTML-escapes everything (&quot;, &#039;)."""
    return html.unescape(text or "").strip()


def fetch_trivia(n: int = 500, mix: bool = True) -> None:
    """mix: rotate easy/medium/hard so the negative class spans the difficulty
    range. Without it OpenTDB's default skews to whatever its pool returns, and
    a judge could learn 'easy phrasing = trivia' instead of the real
    construction difference."""
    token = _session_token()
    conn = get_conn()
    added = dupes = 0
    fetched = 0
    levels = ["easy", "medium", "hard"]
    li = 0

    print(f"Fetching {n} trivia question(s) from OpenTDB "
          f"({'tokened' if token else 'no token'}"
          f"{', easy/medium/hard mix' if mix else ''})...")
    while fetched < n:
        want = min(PER_CALL, n - fetched)
        params = {"amount": want, "type": "multiple"}
        if mix:
            params["difficulty"] = levels[li % len(levels)]
            li += 1
        if token:
            params["token"] = token
        try:
            data = _get(f"{API}?{urllib.parse.urlencode(params)}")
        except Exception as e:
            print(f"  request failed ({type(e).__name__}); retrying in {DELAY}s")
            time.sleep(DELAY)
            continue

        code = data.get("response_code")
        if code == 4:                                 # this slice is exhausted
            if mix and li % len(levels) != 0:         # try the next difficulty
                continue
            print("  OpenTDB has no more unseen questions for this token — stopping.")
            break
        if code == 5:                                 # rate limited
            time.sleep(DELAY)
            continue
        if code != 0:
            print(f"  response_code={code}; stopping.")
            break

        for item in data.get("results", []):
            q = _clean(item.get("question"))
            a = _clean(item.get("correct_answer"))
            if not q or not a:
                continue
            before = conn.execute("SELECT COUNT(*) FROM questions").fetchone()[0]
            insert_question(conn, q, a, LABEL_TRIVIA)
            after = conn.execute("SELECT COUNT(*) FROM questions").fetchone()[0]
            added += (after > before)
            dupes += (after == before)
            fetched += 1
        conn.commit()
        print(f"  {fetched}/{n}")
        time.sleep(DELAY)

    total = conn.execute("SELECT COUNT(*) FROM questions WHERE label = ?",
                         (LABEL_TRIVIA,)).fetchone()[0]
    conn.close()
    print(f"Done. added={added} duplicates_skipped={dupes} | "
          f"trivia rows in bank: {total}")


def main():
    parser = argparse.ArgumentParser(description="Fetch trivia negatives from OpenTDB.")
    parser.add_argument("--n", type=int, default=500, help="how many to fetch (default 500)")
    parser.add_argument("--no-mix", action="store_true",
                        help="don't rotate easy/medium/hard difficulties")
    args = parser.parse_args()
    fetch_trivia(args.n, mix=not args.no_mix)


if __name__ == "__main__":
    main()
