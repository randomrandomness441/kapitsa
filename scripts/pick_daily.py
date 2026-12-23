"""
pick_daily.py - choose questions from the funda bank for the daily public quiz.

Reads data/measurements.sqlite READ-ONLY. Candidates are funda_bank_v2 rows with
reason='judge' (the name-wordplay tag alone was never judged, so it is left out).

Two stages:
  1. code    - drop what cannot be served as a typed, text-only question
               (image, length, multi-part answer, answer printed in the question).
  2. editor  - one glm-5.3 call per survivor: is it solvable by a worldwide
               audience, self-contained, single answer; and write accepted
               spellings, two clues and the explanation.

What is checked in code after the model (it is not trusted to police itself):
  - the served answer uses only words of the banked answer (no new answers)
  - a cleaned question must stay near-identical to the banked one
  - neither question nor clues may contain the answer
What nothing here checks: whether the banked answer is factually right, and the
"worldwide" verdict, which is a judgement and needs a human to spot-read.

    python -m scripts.pick_daily [--limit N]

Resumable: one JSON line per decided question in data/daily_pick.jsonl. Failed
calls are not written, so a re-run retries them.
"""

import argparse
import difflib
import json
import random
import re
import sqlite3
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.llm.llm_client import ProviderExhausted, call_zai, parse_json

DB = Path("data/measurements.sqlite")
OUT = Path("data/daily_pick.jsonl")
MODEL = "glm-5.3"

SYSTEM = """You edit questions for a daily quiz played by a WORLDWIDE general audience on phones. Players type the answer.

Decide whether to keep the question. Reject (keep=false) if ANY of these hold:
- region_specific: solving it mainly needs knowledge of one country or region (its cinema, politicians, history, sport, brands, TV, local language or customs). Things famous across the world are fine wherever they come from. "What is the India/US connect" style questions are region specific.
- not_self_contained: it refers to a picture, video, audio, an earlier question, a quiz round, or something not in the text.
- several_answers: it asks for two or more things, or the answer is a sentence or description that a player could not type in recognisably the same words.
- broken: garbled text, the answer does not fit the question, or you believe the answer is wrong.
- dated: the truth depends on when it is asked ("current", "recently").
- unsuitable: sexual, hateful or graphic.

When you keep it, write:
- question: the question unchanged except for fixing typos, spacing and removing numbering or quizmaster instructions. Do not rephrase, shorten or add facts.
- answer: the shortest natural form of the given answer, using only words that appear in the given answer. At most 40 characters.
- accept: other spellings or names a fair player might type for exactly the same thing.
- clues: exactly two short hints, the first gentle, the second stronger. Neither may contain the answer, any word of it, or its initials.
- why: one or two plain sentences telling the player how the question leads to the answer. Only facts you are sure of.

Reply with JSON only:
{"keep": true|false, "reason": "ok|region_specific|not_self_contained|several_answers|broken|dated|unsuitable", "note": "short", "question": "", "answer": "", "accept": [], "clues": ["", ""], "why": ""}"""

MEDIA = re.compile(r"\b(images?|pictures?|photo(graph)?s? (shown|above|below)|videos?|audio|clip|slides?|shown (here|above|below)|previous question)\b", re.I)
STOP = {"the", "a", "an", "of", "and", "in", "on", "to"}


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def words(text: str) -> set[str]:
    return {w for w in norm(text).split() if w not in STOP}


def tidy(question: str) -> str:
    return re.sub(r"^\s*(Q\.?\s*)?\d{1,3}\s*[.)]\s+", "", " ".join(question.split()))


def leaks(text: str, answers: list[str]) -> bool:
    have = norm(text).split()
    joined = f" {' '.join(have)} "
    for a in answers:
        if norm(a) and f" {norm(a)} " in joined:
            return True
    return any(w in have for w in words(answers[0]) if len(w) >= 4)


def prefilter(row) -> str:
    q, a = tidy(row["question_text"]), row["answer"].strip()
    if row["has_image"]:
        return "image"
    if not 60 <= len(q) <= 600:
        return "question length"
    if not 2 <= len(a) <= 60 or re.search(r"[;\n]| and |&", a, re.I):
        return "answer shape"
    if not norm(a):
        return "answer not typeable"
    if MEDIA.search(q):
        return "refers to media"
    if f" {norm(a)} " in f" {norm(q)} ":
        return "answer in question"
    return ""


def check(row, v) -> str:
    """Code checks on a keep verdict; returns why it fails, or ''."""
    q, answer = str(v.get("question", "")).strip(), str(v.get("answer", "")).strip()
    clues, why = v.get("clues"), str(v.get("why", "")).strip()
    if not 2 <= len(answer) <= 40 or not norm(answer):
        return "answer length"
    if not words(answer) <= words(row["answer"]):
        return "answer changed"
    if difflib.SequenceMatcher(None, norm(tidy(row["question_text"])), norm(q), autojunk=False).ratio() < 0.9:
        return "question rewritten"
    if not (isinstance(clues, list) and len(clues) == 2 and all(isinstance(c, str) and 3 <= len(c) <= 200 for c in clues)):
        return "clues malformed"
    if leaks(q, [answer]):
        return "question leaks answer"
    if any(leaks(c, [answer]) for c in clues):
        return "clue leaks answer"
    if not 10 <= len(why) <= 600:
        return "explanation missing"
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT q.id, q.question_text, q.answer, q.has_image FROM funda_bank_v2 f "
        "JOIN questions q ON q.id = f.question_id WHERE f.reason = 'judge' ORDER BY q.id").fetchall()
    conn.close()

    dropped: dict[str, int] = {}
    candidates, seen = [], set()
    for r in rows:
        why = prefilter(r) or ("duplicate answer" if norm(r["answer"]) in seen else "")
        if why:
            dropped[why] = dropped.get(why, 0) + 1
        else:
            seen.add(norm(r["answer"]))
            candidates.append(r)
    done = {json.loads(line)["id"] for line in OUT.read_text().splitlines()} if OUT.exists() else set()
    todo = [r for r in candidates if r["id"] not in done]
    random.Random(7).shuffle(todo)
    if args.limit:
        todo = todo[:args.limit]
    print(f"bank {len(rows)} | dropped by code {dropped} | candidates {len(candidates)} | "
          f"already decided {len(done)} | to do now {len(todo)}", flush=True)

    lock, count, stop = threading.Lock(), [0, 0], threading.Event()

    def one(r):
        if stop.is_set():
            return
        try:
            raw = call_zai(SYSTEM, f"QUESTION: {tidy(r['question_text'])}\nGIVEN ANSWER: {r['answer'].strip()}",
                           max_tokens=1200, model=MODEL)
            v = parse_json(raw)
            if not isinstance(v, dict) or not isinstance(v.get("keep"), bool):
                raise ValueError(f"unusable reply: {raw[:80]!r}")
        except ProviderExhausted as e:
            stop.set()
            print(f"STOPPING, provider exhausted: {e}", flush=True)
            return
        except Exception as e:                      # not written, so a re-run retries it
            with lock:
                count[1] += 1
                print(f"  FAILED {r['id']}: {str(e)[:120]}", flush=True)
            return
        rec = {"id": r["id"], "banked_answer": r["answer"], "reason": v.get("reason"), "note": v.get("note"), "kept": False}
        if v["keep"]:
            problem = check(r, v)
            if problem:
                rec["reason"] = f"code: {problem}"
            else:
                accept = [s.strip() for s in v.get("accept", []) if isinstance(s, str) and 2 <= len(s.strip()) <= 60 and norm(s)]
                rec.update(kept=True, reason="ok", q=v["question"].strip(), answer=v["answer"].strip(),
                           accept=sorted(set(accept + ([r["answer"].strip()] if len(r["answer"].strip()) <= 60 else [])))[:20],
                           clues=[c.strip() for c in v["clues"]], why=v["why"].strip())
        with lock:
            with OUT.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count[0] += 1
            print(f"  {count[0]}/{len(todo)} {'KEEP' if rec['kept'] else rec['reason']:<28} {r['answer'][:40]!r}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, todo))
    kept = sum(json.loads(line)["kept"] for line in OUT.read_text().splitlines()) if OUT.exists() else 0
    print(f"decided this run {count[0]}, failed {count[1]}, kept in total {kept}", flush=True)


if __name__ == "__main__":
    main()
