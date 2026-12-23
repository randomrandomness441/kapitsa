"""
tier1.py — unattended generator-input builder for the auto-resolvable slice.

For every funda whose ANSWER resolves to a Wikipedia article, fetch the FULL
article and have local ollama qwen3:8b write the source context. No API cost,
no session tool, no rate limit — it runs to completion on its own.

Why the local model is trusted here but not for the funda signals: this is
EXTRACTION from supplied text, not recall from weights. Measured on the same
answers, recall-from-weights scored 47-49% (see memory: generator-context
retrieval); reading a provided article is a different and far easier task.

VALIDATION (both stored on the row, so bad records are filterable, not silent):
    grounding = frac of the context's distinctive terms found in the SOURCE
                article. The model was handed one article and told to use only
                it, so a term absent from the source is invention. Unlike the
                earlier cross-entity grounding check, this one is sound because
                there is exactly one source.
    coverage  = frac of the QUESTION's (plus answer's) distinctive terms found
                in the ARTICLE, computed before the context is written. Low
                coverage means the article resolved but does not carry the
                funda's hook.
    Neither compares the written context to the question, so a context can pass
    both while omitting facts the question needs; that check lives in
    hook_completeness.py.

Rows below either threshold are still written (with the scores) so nothing is
lost, but they are excluded by --good.

Usage (repo root):
    python3 -m src.generate.tier1                # run the whole queue
    python3 -m src.generate.tier1 --limit 20     # small run
    python3 -m src.generate.tier1 --validate     # re-score existing tier-1 rows
"""

import argparse
import json
import os
import re
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from src.generate.store import (BANK_DB, MIN_Q_LEN, get_conn, save)
from src.signals.kb_cache import _clean_answer, _title_matches

# Wikipedia asks API clients for a contact. Set CONTACT_EMAIL in .env; never commit one.
UA = {"User-Agent": f"FundaQuiz/1.0 (research; {os.environ.get('CONTACT_EMAIL', 'contact-not-set')})"}
OLLAMA = "http://localhost:11434/api/chat"
MODEL = "qwen3:8b"

MIN_ARTICLE = 600      # chars; shorter than this is a stub, not a source
GROUNDING_OK = 0.60    # below this the model drifted off the article
COVERAGE_OK = 0.25     # below this the article lacks the funda's hook
FETCH_WORKERS = 4      # Wikipedia politeness; the LLM stage is serial anyway

# Fuzzy title search returns confident wrong entities — "Milk Bar, Lakeview,
# Ulsoor Lake" resolved to the article on Australian suburban general stores,
# which qwen3 then summarised faithfully (grounding 0.6) and uselessly. Checking
# the QUESTION's clue terms against the ARTICLE before spending ~14s of model
# time both catches the mis-resolution and skips articles missing the hook.
ARTICLE_COVERAGE_OK = 0.25

SYS = (
    "You extract SOURCE CONTEXT for a quiz question from an article. Given the ARTICLE "
    "and the ANSWER, write the factual background that makes the answer quiz-worthy: "
    "origins, the non-obvious detail, names, dates, numbers.\n"
    "Use ONLY facts stated in the article. Do not add outside knowledge. If the article "
    "lacks the key detail, end with '[GAP: what is missing]'.\n"
    "4-6 factual sentences. No preamble, no bullet points, no commentary."
)

STOP = set("""the this that with from were been have which their also what name when where would
could there here film movie made known first some they after though because why complete fill
during while these those about into over under before between his her its one two three four five
many most much such then than them thus very will who whom whose identify give clue answer
question hint note both each other another later still even only india indian""".split())

# Capitalised-but-empty single words that survive STOP because they only appear
# at the start of a sentence. Never entities, so they can only depress a score.
_WEAK_SINGLES = set("""talk stupendous unofficially interestingly incidentally however
moreover meanwhile besides although despite whilst whereas therefore thus hence
today yesterday tomorrow recently currently later earlier finally initially
apparently reportedly allegedly supposedly presumably arguably notably
according considering regarding despite unlike among amongst having being
several many various numerous certain particular specific especially
one two three four five six seven eight nine ten""".split())


def _terms(text: str) -> list[str]:
    """Distinctive material: multiword proper nouns and rare capitalised tokens.

    Sentence-initial words are capitalised too, so a naive pass collects
    "Unofficially", "Stupendous", "Interestingly", "Talk" as if they were
    entities. They can never match a source, so every one of them drags the
    score down — real hooks were being scored against noise. Single-word terms
    that are adverbs or common openers are dropped; multiword phrases are kept
    because "Operation Hindustan" is a genuine entity even though "Operation"
    alone is not."""
    # ALL-CAPS text matches nothing, because the pattern wants Capital+lowercase.
    # Some deck questions are typed entirely in caps ("X WAS FOUNDED BY AN ALUMNUS
    # OF IIMA") and some answers are ("PANAJI GOA"), so they yielded ZERO terms —
    # which made coverage unmeasurable and, in autoseek, meant no source could
    # ever be accepted for them however good it was. Title-case first when the
    # text is mostly upper, so the same pattern finds the same entities.
    letters = [ch for ch in text if ch.isalpha()]
    titled = bool(letters) and sum(ch.isupper() for ch in letters) / len(letters) > 0.6
    if titled:
        text = text.title()

    out = []
    for phrase in dict.fromkeys(re.findall(r"\b[A-Z][a-zà-öø-ÿ]{2,}(?:\s+[A-Z][a-zà-öø-ÿ]{2,})*", text)):
        words = [w for w in phrase.split() if w.lower() not in STOP]
        if not words:
            continue
        # In title-cased text every word is capitalised, so adjacency carries NO
        # entity information and the multiword rule below manufactures phrases
        # that cannot match anything: "PANAJI GOA" became the single term
        # "Panaji Goa", which appears contiguously in no article on earth, so
        # coverage was 0.00 for every candidate and the record was unsourceable.
        # Emit the components separately instead — "Panaji" and "Goa" both match.
        parts = words if titled else [" ".join(words)]
        for term in parts:
            if " " not in term:
                w = term.lower()
                if w.endswith("ly") or w in _WEAK_SINGLES:
                    continue
            out.append(term)
    return list(dict.fromkeys(out))


def _frac_present(terms: list[str], haystack: str) -> float:
    if not terms:
        return 0.0
    low = haystack.lower()
    return sum(1 for t in terms if t.lower() in low) / len(terms)


PAIR_CONSISTENT = 0.34      # keeps 89% of genuine (context, answer) pairs


def pair_consistency(answer: str, context: str) -> float:
    """Is this question actually derivable from the context it claims to use?

    Needed for the verify-and-expand loop: the model can propose hook A, then
    write a question about something else entirely from its own weights. The
    judge would still approve it (the question IS funda-shaped) and we would
    store an unrelated (hook, question) pair as training data.

    The obvious check — overlap between QUESTION and CONTEXT — does not work,
    and measuring it is what revealed why. On 1,140 genuine pairs the median
    overlap is 0.23 and a quarter score exactly 0.00, because a good funda
    DELIBERATELY avoids its source's vocabulary: the question describes Alpine
    herdsmen while the context discusses Kishore Kumar. A 0.20 gate would have
    rejected 43% of real, human-written fundas.

    The ANSWER is the right anchor. A funda hides the answer from the solver,
    but the source material is squarely about it — median 1.00 on the same
    pairs, and PAIR_CONSISTENT keeps 89% of them."""
    a = re.sub(r"^[XY]\s*[-–:]\s*", "", answer or "")
    terms = _terms(a) or [w for w in re.findall(r"[A-Za-z]{4,}", a)][:6]
    if not terms or not context:
        return -1.0                  # unmeasurable, not failed
    return _frac_present(terms, context)


def coverage_terms(question: str, answer: str) -> list[str]:
    """Terms to score hook-presence against.

    Three common funda shapes name almost no entities, so scoring the question
    alone gave them ~0 no matter how good the source was:

        quote-excerpt     the entities belong to the quoted author, not the answer
        list-completion   "whose name fits the missing slot?" names nobody
        X/Y placeholders  "a character in movie X" deliberately withholds them

    So the ANSWER's terms are always included, not merely used as a fallback:
    a Koshy's question quotes "Ramachandra Guha" and "Patriots and Partisans",
    which no article about the cafe will ever contain, while "Koshy's Parade
    Cafe" appears throughout. This does not make the gate permissive — a
    mis-resolved article contains the answer's terms no more than the
    question's.

    Returns [] when neither side yields anything, which callers store as NULL:
    unmeasurable, not failed."""
    return list(dict.fromkeys(_terms(question) + _terms(answer)))


# ── Wikipedia ────────────────────────────────────────────────────────────────

def _api(**params):
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({**params, "format": "json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                time.sleep(0.25)
                return json.load(r)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def _extract(title: str) -> tuple[str, str]:
    pages = _api(action="query", prop="extracts", explaintext=1, redirects=1,
                 titles=title)["query"]["pages"]
    page = next(iter(pages.values()))
    return page.get("title", ""), (page.get("extract") or "")


def resolve(answer: str) -> tuple[str | None, str]:
    """Answer string -> (title, full article text). Same ladder as kb_cache:
    cleaned surface, then bare title, then fuzzy search behind an overlap guard
    (fuzzy search will happily return a plausible wrong article)."""
    surface = _clean_answer(answer)
    for cand in (surface, answer.split("(")[0].split(",")[0].strip()):
        if cand:
            try:
                title, text = _extract(cand)
                if len(text) > MIN_ARTICLE:
                    return title, text
            except Exception:
                pass
    try:
        hits = _api(action="query", list="search", srsearch=surface, srlimit=1)["query"]["search"]
        if hits and _title_matches(surface, hits[0]["title"]):
            title, text = _extract(hits[0]["title"])
            if len(text) > MIN_ARTICLE:
                return title, text
    except Exception:
        pass
    return None, ""


# ── local model ──────────────────────────────────────────────────────────────

def write_context(article: str, answer: str) -> str:
    body = json.dumps({
        "model": MODEL, "stream": False, "think": False,
        "options": {"temperature": 0.2, "num_ctx": 16384},
        "messages": [{"role": "system", "content": SYS},
                     {"role": "user", "content": f"ANSWER: {answer}\n\nARTICLE:\n{article[:14000]}"}],
    }).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["message"]["content"].strip()


# ── queue ────────────────────────────────────────────────────────────────────

def resolve_deep(question: str, answer: str) -> tuple[str | None, str, float]:
    """Second pass for fundas whose ANSWER has no article of its own.

    The source often exists on Wikipedia under a different title: the material
    for the Jinnah/Alam Ara funda lives in the article on the FILM, not the man.
    So full-text search the QUESTION's distinctive clue terms and keep whichever
    of the top hits actually carries the most of them. Nothing here needs a
    search API — it is Wikipedia's own index."""
    terms = _terms(question)
    if not terms:
        return None, "", 0.0
    query = " ".join(dict.fromkeys([_clean_answer(answer)] + terms))[:290]
    try:
        hits = _api(action="query", list="search", srsearch=query, srlimit=4)["query"]["search"]
    except Exception:
        return None, "", 0.0
    best = (None, "", 0.0)
    for hit in hits:
        try:
            title, text = _extract(hit["title"])
        except Exception:
            continue
        if len(text) <= MIN_ARTICLE:
            continue
        cov = _frac_present(terms, text)
        if cov > best[2]:
            best = (title, text, cov)
    return best


def queue(limit: int | None = None) -> list[tuple]:
    conn = get_conn()
    done = {r[0] for r in conn.execute("SELECT question_id FROM seeds")}
    conn.close()
    bank = sqlite3.connect(BANK_DB)
    rows = bank.execute(f"""
        SELECT q.id, q.question_text, q.answer, t.composite_key
        FROM questions q
        JOIN question_types t ON t.question_id = q.id AND t.rank = 1
        JOIN construction cn ON cn.question_id = q.id AND cn.constructed = 1
        WHERE q.id < 1829 AND (q.valid IS NULL OR q.valid = 1)
          AND length(q.question_text) >= {MIN_Q_LEN}
        ORDER BY q.id""").fetchall()
    bank.close()
    out = [r for r in rows if r[0] not in done]
    return out[:limit] if limit else out


def run(limit: int | None = None, deep: bool = False) -> None:
    rows = queue(limit)
    if not rows:
        print("Nothing queued — every eligible funda already has a record.")
        return
    mode = "deep (full-text search on question clues)" if deep else "direct (answer -> title)"
    print(f"tier-{'1.5' if deep else '1'} queue: {len(rows)} funda(s). "
          f"Mode: {mode}. Resolving ({FETCH_WORKERS} workers)...", flush=True)

    # Stage 1: resolve + fetch in parallel (network-bound, safe to widen).
    def _res(row):
        try:
            if deep:
                title, art, _ = resolve_deep(row[1], row[2])
            else:
                title, art = resolve(row[2])
        except Exception as e:
            return row, None, "", f"{type(e).__name__}"
        return row, title, art, None

    resolved, misresolved = [], 0
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as ex:
        for i, (row, title, art, err) in enumerate(ex.map(_res, rows), 1):
            if title and art:
                # gate BEFORE the model: wrong entity or missing hook -> tier 2
                cterms = coverage_terms(row[1], row[2])
                art_cov = _frac_present(cterms, art) if cterms else None
                # unmeasurable (no entities either side) -> let it through,
                # the grounding gate still applies
                if art_cov is None:
                    resolved.append((row, title, art, None)); continue
                if art_cov >= ARTICLE_COVERAGE_OK:
                    resolved.append((row, title, art, art_cov))
                else:
                    misresolved += 1
            if i % 50 == 0:
                print(f"  resolved {i}/{len(rows)}  (usable {len(resolved)}, "
                      f"rejected {misresolved})", flush=True)

    print(f"\n{len(resolved)}/{len(rows)} usable articles "
          f"({misresolved} resolved but rejected as wrong-entity/no-hook).\n"
          f"{len(rows) - len(resolved)} go to tier 2.\n"
          f"Writing contexts with {MODEL} (serial, ~14s each, "
          f"~{len(resolved) * 14 / 3600:.1f}h)...\n", flush=True)

    # Stage 2: the local model is serial — one GPU, batching it just queues.
    conn = get_conn()
    kept = weak = 0
    for i, (row, title, art, art_cov) in enumerate(resolved, 1):
        qid, qtext, answer, ck = row
        try:
            ctx = write_context(art, answer)
        except Exception as e:
            print(f"  #{qid} LLM FAILED {type(e).__name__}", flush=True)
            continue
        if not ctx:
            continue
        grounding = _frac_present(_terms(ctx), art)
        # hook-presence is measured against the ARTICLE, not the generated text:
        # scoring the context was unstable (the same record swung 0.33 -> 0.0
        # across two runs) because it only tracked which nouns the model reused.
        coverage = art_cov
        save(qid, answer, ck, ctx, f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title)}",
             qtext, tier=(15 if deep else 1), model=MODEL, grounding=grounding,
             coverage=coverage, source_title=title, conn=conn)
        ok = grounding >= GROUNDING_OK and (coverage is None or coverage >= COVERAGE_OK)
        kept += ok
        weak += (not ok)
        if i % 25 == 0 or i == len(resolved):
            print(f"  {i}/{len(resolved)}  passing {kept}  weak {weak}", flush=True)
    conn.close()
    print(f"\nDONE. {kept} passed both gates, {weak} written but flagged weak.")


def validate() -> None:
    """Re-score existing auto-tier rows without re-running the model.

    Reads the queue, closes the connection, then does the network work and
    reopens only to write. Holding a write connection across ~1,000 Wikipedia
    fetches starves every other process on the file (and did — a whole pass
    died on 'database is locked')."""
    conn = get_conn()
    rows = conn.execute("SELECT question_id, question_text, answer, context, source_title "
                        "FROM seeds WHERE tier IN (1, 15)").fetchall()
    conn.close()
    if not rows:
        print("No auto-tier rows to validate.")
        return

    scored = []
    for i, (qid, qtext, answer, ctx, title) in enumerate(rows, 1):
        try:
            _, art = _extract(title)
        except Exception:
            continue
        g = _frac_present(_terms(ctx), art)
        ct = coverage_terms(qtext, answer)
        scored.append((g, _frac_present(ct, art) if ct else None, qid))
        if i % 100 == 0:
            print(f"  scored {i}/{len(rows)}", flush=True)

    conn = get_conn()
    conn.executemany("UPDATE seeds SET grounding=?, coverage=? WHERE question_id=?", scored)
    conn.commit()
    conn.close()
    n_ok = sum(1 for g, c, _ in scored
               if g >= GROUNDING_OK and (c is None or c >= COVERAGE_OK))
    print(f"revalidated {len(scored)} rows; {n_ok} pass both gates")


def upgrade(max_coverage: float = 0.50, limit: int | None = None) -> None:
    """Re-source tier-1 rows whose article turned out to be a poor source.

    A funda is written FROM a piece of writing that tells a story — an article,
    a chapter, a video. The answer's encyclopedia entry is a different kind of
    text: it says what the entity IS, not what happened to it. So direct
    resolution optimises for the wrong thing, and worse, it is greedy — the
    moment it finds any page over MIN_ARTICLE it stops, and the better source
    is never sought. Answer 'Queen Victoria' resolved to her own article and
    scored 0.07, because the funda was about how Cubbon Park got its name.

    Measured: direct produces weak sources at 13%, deep at 6%.

    So for the low-coverage rows, run the deep search and keep whichever
    article actually carries more of the question's clue terms. Replaces the
    row only on a strict improvement, so this can never make a record worse."""
    conn = get_conn()
    rows = conn.execute(
        "SELECT question_id, question_text, answer, composite_key, coverage, source_title "
        "FROM seeds WHERE tier = 1 AND coverage IS NOT NULL AND coverage < ? "
        "ORDER BY coverage", (max_coverage,)).fetchall()
    conn.close()
    if limit:
        rows = rows[:limit]
    if not rows:
        print(f"No tier-1 rows below coverage {max_coverage}.")
        return
    print(f"Re-sourcing {len(rows)} weak tier-1 row(s) via deep search...", flush=True)

    upgraded = kept = 0
    conn = get_conn()
    for i, (qid, qtext, answer, ck, old_cov, old_title) in enumerate(rows, 1):
        try:
            title, art, new_cov = resolve_deep(qtext, answer)
        except Exception:
            continue
        if not title or new_cov <= (old_cov or 0):
            kept += 1
            continue
        try:
            ctx = write_context(art, answer)
        except Exception:
            continue
        if not ctx:
            continue
        save(qid, answer, ck, ctx,
             f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title)}", qtext,
             tier=15, model=MODEL, grounding=_frac_present(_terms(ctx), art),
             coverage=new_cov, source_title=title, conn=conn)
        upgraded += 1
        print(f"  #{qid} {old_cov:.2f} -> {new_cov:.2f}   {old_title[:28]} -> {title[:28]}",
              flush=True)
        if i % 25 == 0:
            print(f"  ...{i}/{len(rows)}  upgraded {upgraded}, kept {kept}", flush=True)
    conn.close()
    print(f"\nDONE. {upgraded} re-sourced to a better article, {kept} left as-is.")


def main():
    p = argparse.ArgumentParser(description="Tier-1 unattended generator-input builder.")
    p.add_argument("--limit", type=int, default=None, help="cap the queue (small run)")
    p.add_argument("--validate", action="store_true", help="re-score existing tier-1 rows")
    p.add_argument("--deep", action="store_true",
                   help="tier 1.5: full-text search the question's clue terms instead of "
                        "resolving the answer to a title (catches sources filed under "
                        "another entity, e.g. Alam Ara rather than Jinnah)")
    p.add_argument("--upgrade", action="store_true",
                   help="re-source weak tier-1 rows via deep search, keeping the better article")
    p.add_argument("--max-coverage", type=float, default=0.50,
                   help="with --upgrade: only retry rows below this coverage (default 0.50)")
    a = p.parse_args()
    if a.validate:
        validate()
    elif a.upgrade:
        upgrade(a.max_coverage, a.limit)
    else:
        run(a.limit, deep=a.deep)


if __name__ == "__main__":
    main()
