"""
validate_qa.py — Basic quality validation of extracted Q/A pairs.

Extraction (Gemini / GLM-OCR) can garble question text, truncate it, or attach a
wrong answer. This flags such rows so measurement + training use clean data only.

Per question it judges (Groq `llama-3.3-70b-versatile`, free tier):
  1. is the QUESTION grammatical + coherent — a complete, sensible question, not
     garbled / truncated / a fragment?
  2. is the ANSWER a plausible, connected answer to THAT question (not unrelated
     or obviously wrong)?
Cheap heuristics (empty / too-short) run first. Results go to the questions table:
`valid` (1 ok / 0 flagged) + `validation_note`. It FLAGS, never deletes — filter
`valid = 1` for clean data.

NOTE: this is a coherence + obvious-mismatch check, not deep fact verification — a
model can't confirm an obscure funda answer, only that the pair holds together.

Usage (repo root):
    python3 -m src.measure.validate_qa               # validate the not-yet-validated
    python3 -m src.measure.validate_qa --revalidate  # re-check everything
    python3 -m src.measure.validate_qa --limit 30    # small run (calibration)
"""

import argparse
import json
import os
import re
import time
from collections import Counter

from dotenv import load_dotenv
from groq import Groq

from config import REDUCER_MODEL
from src.measure.db import get_conn, update_validation

load_dotenv()

BATCH_SIZE = 15
_MIN_Q_LEN = 15   # chars — shorter question text is almost certainly a fragment

_SYS = (
    "You validate quiz question/answer pairs extracted from slide decks (extraction "
    "can garble text, truncate it, or attach a wrong answer). For EACH numbered item "
    "judge TWO things: (1) is the QUESTION grammatical and coherent — a complete, "
    "sensible question, not garbled/truncated/a fragment? (2) is the ANSWER a "
    "plausible, connected answer to THAT question (not unrelated or obviously wrong)? "
    "A funda question may be long and indirect — that is fine as long as it reads as a "
    "real question with a fitting answer. Output ONLY a JSON array, one object per item: "
    '[{"i":N,"ok":true|false,"issue":""|"malformed"|"mismatch"}]. '
    "ok=true only if BOTH hold; set issue only when ok=false. No prose."
)


def _client() -> Groq:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise EnvironmentError("GROQ_API_KEY not set")
    return Groq(api_key=key)


def _parse(raw: str) -> dict[int, dict]:
    m = re.search(r"\[.*\]", raw.strip(), re.DOTALL)
    try:
        arr = json.loads(m.group(0) if m else raw)
    except Exception:
        return {}
    return {o["i"]: o for o in arr if isinstance(o, dict) and isinstance(o.get("i"), int)}


def _validate_batch(client: Groq, rows: list[tuple], retries: int = 4) -> list[tuple]:
    """rows: [(id, question, answer)] → [(id, valid:int, note:str)]."""
    lines = [f"{j}. Q: {q}\n   A: {a}" for j, (_, q, a) in enumerate(rows, 1)]
    parsed: dict = {}
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=REDUCER_MODEL, temperature=0.0, max_tokens=40 * len(rows) + 200,
                messages=[{"role": "system", "content": _SYS},
                          {"role": "user", "content": "\n\n".join(lines)}],
            )
            parsed = _parse(resp.choices[0].message.content or "")
            break
        except Exception as e:                       # rate limit / transient → back off
            if attempt == retries - 1:
                print(f"  batch failed after {retries} tries ({type(e).__name__}) — keeping rows")
            else:
                time.sleep(3 * (attempt + 1))
    out = []
    for j, (qid, _, _) in enumerate(rows, 1):
        o = parsed.get(j, {})
        ok = bool(o.get("ok", True))    # default to keep if the model skipped it
        note = "" if ok else (str(o.get("issue", "")).strip() or "flagged")
        out.append((qid, 1 if ok else 0, note))
    return out


def validate(revalidate: bool = False, limit: int | None = None) -> None:
    conn = get_conn()
    sql = "SELECT id, question_text, answer FROM questions"
    if not revalidate:
        sql += " WHERE valid IS NULL"
    if limit:
        sql += f" LIMIT {int(limit)}"
    rows = conn.execute(sql).fetchall()
    if not rows:
        print("Nothing to validate (all rows already have a validation).")
        conn.close()
        return

    print(f"Validating {len(rows)} question(s) via {REDUCER_MODEL}...")
    client = _client()
    issues: Counter = Counter()
    n_bad = 0

    for start in range(0, len(rows), BATCH_SIZE):
        chunk = rows[start:start + BATCH_SIZE]
        llm_rows = []
        for qid, q, a in chunk:
            q, a = (q or "").strip(), (a or "").strip()
            if not q or not a:                       # heuristic: empty
                update_validation(conn, qid, 0, "empty"); n_bad += 1; issues["empty"] += 1
            elif len(q) < _MIN_Q_LEN:                # heuristic: fragment
                update_validation(conn, qid, 0, "malformed"); n_bad += 1; issues["malformed"] += 1
            else:
                llm_rows.append((qid, q, a))
        for qid, valid, note in _validate_batch(client, llm_rows) if llm_rows else []:
            update_validation(conn, qid, valid, note)
            if not valid:
                n_bad += 1; issues[note] += 1
        conn.commit()
        print(f"  {min(start + BATCH_SIZE, len(rows))}/{len(rows)}")

    conn.close()
    print(f"\nDONE. flagged {n_bad}/{len(rows)} invalid  |  by issue: {dict(issues)}")
    print("Filter clean data with `WHERE valid = 1`.")


def main():
    parser = argparse.ArgumentParser(description="Validate extracted Q/A quality into the questions table.")
    parser.add_argument("--revalidate", action="store_true", help="re-check every row (not just NULL)")
    parser.add_argument("--limit", type=int, default=None, help="cap rows (calibration run)")
    args = parser.parse_args()
    validate(args.revalidate, args.limit)


if __name__ == "__main__":
    main()
