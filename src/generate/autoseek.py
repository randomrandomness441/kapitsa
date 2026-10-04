"""
autoseek.py — the local model does the whole job: search, judge, fetch, write.

Everything before this needed a human in the loop for one step: web search was a
session tool, so Claude had to supply URLs. With a keyless search backend (ddgs)
the local 8B can drive the entire pipeline unattended:

    qwen3 writes a query -> ddgs searches -> qwen3 picks the result
      -> trafilatura extracts -> score -> retry with a NEW angle if weak
      -> qwen3 writes the context -> save

The retry is the point. Tier 1/1.5 got one mechanical attempt each; this gets
several, and each new query is informed by what the last one returned. That is
what the difficulty analysis asked for: the fundas we cannot source skew 80%
hard versus 51% overall, because hard fundas are built from material that does
not surface on the first obvious search.

Usage (repo root):
    python3 -m src.generate.autoseek --limit 10          # pilot
    python3 -m src.generate.autoseek --hard-first        # prioritise hard questions
    python3 -m src.generate.autoseek --retry-weak        # re-source weak existing rows
"""

import argparse
import json
import os
import re
import sqlite3
import time
import urllib.parse
import urllib.request

try:                       # key lives in .env, never in source
    from dotenv import load_dotenv
    load_dotenv("/Users/sourav/Documents/fundaquiz/.env")
except Exception:
    pass

from src.generate.netutil import (Deadline, fetch_page, http_json,
                                  is_paywalled, looks_like_prose)
from src.generate.store import BANK_DB, MIN_Q_LEN, get_conn, save
from src.generate.tier1 import (COVERAGE_OK, GROUNDING_OK, MODEL, OLLAMA,
                                _frac_present, _terms, coverage_terms, write_context)

MAX_ATTEMPTS = 3        # distinct search angles per record
RESULTS_PER = 8         # search results shown to the model
FETCH_PER_ATTEMPT = 3   # pages opened per attempt
GOOD_ENOUGH = 0.50      # coverage at which we stop looking
SEARCH_PAUSE = 2.0      # politeness pause for the FREE backends only

# Serper fronts real Google and is built for programmatic access, so it needs no
# pacing, no rotation and no cooldowns. The free ddgs rotation stays behind it as
# a fallback, so a missing key or spent credits degrades the run rather than
# halting it.
SERPER_URL = "https://google.serper.dev/search"
FETCH_BUDGET_PER_PAGE = 15   # total per page INCLUDING fallbacks (netutil.Deadline)
MIN_ARTICLE_CHARS = 1200     # below this it is a teaser/index, not an article
MIN_GROUNDING_TO_SAVE = 0.25 # below this the context shares nothing with its source
RECORD_BUDGET = 90      # hard ceiling per record, so nothing can wedge the queue

# ddgs fronts several independent indexes. Rotating them spreads load (a single
# backend throttles after ~25 records) AND widens coverage, since these are
# genuinely different crawls rather than one index behind several skins.
BACKENDS = ["yandex", "yahoo", "duckduckgo", "brave", "mojeek", "startpage", "google"]

# A throttled backend raises "No results found" — WORD FOR WORD what a genuine
# empty result set raises. Believing it would mark hundreds of records
# unsourceable when the search never ran. So a record is only ever declared
# searched-and-empty if at least one backend actually answered.
COOLDOWN_S = 90         # rest a backend that looks throttled
ALL_DEAD_PAUSE = 300    # every backend refusing = wait it out, do not burn the queue

class SearchUnavailable(RuntimeError):
    """Raised when no backend answered — a run-level problem, not a record-level one."""


_cooldown: dict[str, float] = {}


def _healthy_backends() -> list[str]:
    now = time.time()
    return [b for b in BACKENDS if _cooldown.get(b, 0) < now]


def _serper(query: str, want: int) -> list[dict] | None:
    """Google results via Serper. Returns None if unavailable/exhausted so the
    caller falls through to the free rotation — a missing key or spent credits
    must degrade, never halt."""
    key = os.environ.get("SERPER_API_KEY")
    if not key:
        return None
    data = http_json(SERPER_URL, data={"q": query, "num": want},
                     headers={"X-API-KEY": key}, timeout=20)
    if not data:
        return None
    # normalise to the ddgs shape so everything downstream is unchanged
    return [{"title": o.get("title", ""), "href": o.get("link", ""),
             "body": o.get("snippet", "")} for o in data.get("organic", []) if o.get("link")]


def web_search(query: str, want: int = RESULTS_PER) -> tuple[list[dict], bool]:
    """Return (results, searched_ok). searched_ok=False means NO backend answered,
    so the caller must not treat an empty list as evidence of absence."""
    hits = _serper(query, want)
    if hits:
        return hits, True

    from ddgs import DDGS
    from ddgs.exceptions import RatelimitException, TimeoutException
    for backend in _healthy_backends():
        try:
            res = DDGS().text(query, backend=backend, max_results=want)
            time.sleep(SEARCH_PAUSE)
            if res:
                return res, True
            _cooldown[backend] = time.time() + COOLDOWN_S      # empty == likely throttled
        except (RatelimitException, TimeoutException):
            _cooldown[backend] = time.time() + COOLDOWN_S * 3
        except Exception as e:
            if "no results" in str(e).lower() or "ratelimit" in str(e).lower():
                _cooldown[backend] = time.time() + COOLDOWN_S
            else:
                _cooldown[backend] = time.time() + COOLDOWN_S
    return [], False

BLOCK_HOSTS = ("youtube.com", "facebook.com", "instagram.com", "twitter.com", "x.com",
               "pinterest.", "quora.com", "reddit.com", "amazon.", "flipkart.",
               "snapchat.com", "tiktok.com", "threads.net", "tumblr.com", "medium.com/@?",

               "justdial.com", "indiamart.com", "tripadvisor.", "linkedin.com",
               # pirate-streaming and scraper mirrors surfaced junk text
               "filmizle", "123movies", "fmovies", "putlocker", "dailymotion.com",
               "imdb.com/title/tt0000", "wikiwand.com", "alchetron.com",
               # AI-GENERATED encyclopedias. The grounding check cannot catch
               # these: it measures fidelity to the page, not truth of the page,
               # so a fabricated fact faithfully summarised scores a perfect 1.00.
               # Training the generator on model-written text is contamination.
               "grokipedia.com", "perplexity.ai/page", "kiddle.co", "detailedpedia",
               "dbpedia.org", "everybodywiki.com", "bharatpedia.org",
               # QUIZ DECKS. Sourcing a funda from another quiz deck is circular:
               # the deck contains the question, so coverage scores 1.00 by
               # construction and the "context" describes round formats.
               "slideshare.net", "scribd.com", "slideplayer", "docslib", "vdocuments",
               "studylib.net", "coursehero.com", "quizlet.com", "sporcle.com",
               "funtrivia.com", "triviaplaza", "quizizz.com", "kahoot.", "proprofs.com",
               "jetpunk.com", "quiz-maker", "playbuzz.com", "pdfslide", "dokumen.pub",
               "fdocuments", "pdfcoffee.com", "idoc.pub", "quizbowl")


# A URL filed under /quiz/ or ending -quiz is a question set, not a source.
# These are the pages that already CONTAIN the question, so they score a
# perfect 1.00 on coverage while teaching the generator nothing.
_QUIZ_URL = re.compile(r"(?i)(^|[/._-])(quiz|quizz|trivia|question-bank|qanda|q-and-a)([/._-]|$)")


def _chat(system: str, user: str, max_tokens: int = 300, temp: float = 0.3) -> str:
    body = json.dumps({
        "model": MODEL, "stream": False, "think": False,
        "options": {"temperature": temp, "num_ctx": 8192, "num_predict": max_tokens},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
    }).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.load(r)["message"]["content"].strip()


_Q_SYS = (
    "You write web search queries to find the ARTICLE a quizmaster read before writing "
    "a quiz question. Not an encyclopedia entry about the answer — the piece that tells "
    "the specific story.\n"
    "Output ONE search query, 4-10 words, no quotes, no explanation. Use the distinctive "
    "names and specifics; drop generic words."
)


def make_query(question: str, answer: str, previous: list[str], attempt: int) -> str:
    hint = ""
    if previous:
        hint = ("\nThese queries already failed to find the right article — try a "
                "genuinely DIFFERENT angle (other entities in the question, the event "
                "rather than the person, or the story rather than the fact):\n"
                + "\n".join(f"- {p}" for p in previous))
    # Hand it the distinctive terms explicitly. Left to itself the model anchors
    # on the ANSWER and writes "zippergate scandal article 1990s news", which
    # returns encyclopedia pages; the facts that find the real source were
    # "40 rap songs Beyonce Eminem Lil Wayne". Subject anchor + those facts found
    # the exact article as the top three results.
    facts = ", ".join(question_terms(question, answer)[:8])
    raw = _chat(_Q_SYS,
                f"QUESTION: {question[:700]}\nANSWER: {answer[:120]}\n"
                f"DISTINCTIVE DETAILS (use these, not just the answer): {facts}{hint}",
                max_tokens=60, temp=0.2 + 0.25 * attempt)
    q = raw.split("\n")[0].strip().strip('"').strip()
    return re.sub(r"^(query|search)\s*[:\-]\s*", "", q, flags=re.I)[:220]


_PICK_SYS = (
    "You choose which search result most likely contains the SPECIFIC story behind a "
    "quiz question — the detailed article, not a generic profile, listing, or shop page.\n"
    "Reply with the numbers of the best results, most promising first, comma separated "
    "(e.g. '3,1,5'). Numbers only."
)


def pick_results(results: list[dict], question: str, answer: str) -> list[str]:
    """Rank candidates by how much of the QUESTION their SNIPPET already covers,
    before spending a fetch on any of them.

    The snippet is free and it discriminates sharply — on the Lewinsky question
    the three articles carrying the fact scored 1.00 and a YouTube page scored
    0.20, all visible without a single page load. Previously every candidate was
    fetched and only then scored, which is slower and picks worse: an LLM ranking
    titles cannot see whether the page contains the fact, but the snippet often
    shows it outright."""
    if not results:
        return []
    qt = question_terms(question, answer)
    if qt:
        scored = sorted(
            results,
            key=lambda r: _frac_present(qt, f"{r.get('title','')} {r.get('body','')}"),
            reverse=True)
        top = _frac_present(qt, f"{scored[0].get('title','')} {scored[0].get('body','')}")
        # A snippet that already shows the fact needs no second opinion; only
        # fall through to the LLM when nothing stands out.
        if top >= 0.5:
            return [r.get("href", "") for r in scored]
    listing = "\n".join(
        f"{i+1}. {r.get('title','')[:110]} — {r.get('body','')[:130]}\n   {r.get('href','')[:100]}"
        for i, r in enumerate(results))
    try:
        raw = _chat(_PICK_SYS,
                    f"QUESTION: {question[:500]}\nANSWER: {answer[:100]}\n\nRESULTS:\n{listing}",
                    max_tokens=40, temp=0.1)
        order = [int(x) for x in re.findall(r"\d+", raw) if 1 <= int(x) <= len(results)]
    except Exception:
        order = []
    order += [i + 1 for i in range(len(results)) if i + 1 not in order]   # fallback: original order
    return [results[i - 1].get("href", "") for i in dict.fromkeys(order)]


_HYDE_SYS = (
    "You are shown a quiz question. Write the PARAGRAPH from the source article the "
    "quizmaster most likely read — as it would actually appear in an encyclopedia or "
    "news piece.\n"
    "Name the subject plainly in the first sentence, even if the question hides it. "
    "State the facts directly. Do not ask anything, do not mention the quiz.\n"
    "3-4 sentences of plain encyclopedic prose. No preamble."
)


_HOP_SYS = (
    "You are given a quiz question and ONE entity from its answer. Write the "
    "encyclopedia paragraph about THAT ENTITY specifically — not about the "
    "question's main subject, not about the other entities.\n"
    "Open with the entity's name. Cover only what the question says about it. "
    "State facts directly; do not mention the quiz or ask anything.\n"
    "2-3 sentences of plain encyclopedic prose. No preamble."
)


def hop_query(question: str, entity: str) -> str:
    """One hop of a multi-hop retrieval: the paragraph about ONE answer entity.

    hyde_query() cannot do this. Handed 'Abebe Bikila' as the answer for the
    tilapia question it wrote 'The fish in question is the tilapia...' — it
    latches onto whatever dominates the question, because its prompt asks for
    'the article the quizmaster read' and that article is about the fish. A hop
    needs the entity named as the subject of the instruction, not merely
    supplied as context."""
    doc = _chat(_HOP_SYS,
                f"QUESTION: {question[:700]}\nENTITY: {entity[:80]}",
                max_tokens=160, temp=0.2).strip()
    if not doc:
        return entity
    sents = re.split(r"(?<=[.!?])\s+", doc)
    return " ".join(sents[:2])[:220]


def answer_parts(answer: str) -> list[str]:
    """Split a multi-part answer into its entities.

    Only meaningful when the answer IS the subject of the sources (connect,
    clue-chain). For name-wordplay and misleading-frame the answer is a
    reference rather than a subject — qid 1340 answers 'Voldemort, Horcrux' but
    its source is about the Yasukuni shrine, and searching for Voldemort finds
    Harry Potter. Callers must check the type before splitting."""
    a = re.sub(r"\b[XYZ]\s*[:\-–>]+\s*", "", answer or "")
    a = re.sub(r"\b(Movie|Song|Film|Book|Person|Answer)\s*[:\-–>]+\s*", "", a, flags=re.I)
    parts = re.split(r"\s*(?:&|;|,| and )\s*", a)
    return [p.strip() for p in parts if len(p.strip()) > 2][:3]


_THREADS_SYS = (
    "Break a quiz question into its distinct FACTUAL THREADS — the separate "
    "claims a solver would have to verify, each of which likely came from a "
    "different part of a source, or from a different source entirely.\n"
    "One short line per thread, stating the claim plainly with the answer named. "
    "Do not restate the whole question in each. 3-6 threads.\n"
    "Output ONLY the lines, no numbering, no preamble."
)


def clue_threads(question: str, answer: str) -> list[str]:
    """The question's separate factual claims, each a retrieval target.

    ONE hypothetical document can only chase one thread. The tilapia question
    carries five — Egyptian rebirth symbolism, the Sea of Galilee, African food
    value, Bengali households, and Abebe Bikila's medals — and a single query
    found a source for four of them. The fifth was never searched for, so
    'common in Bengali households' stayed unsourced and the question capped at
    0.86 for want of a query nobody issued.

    Each thread becomes its own search; the union of their sources covers the
    question. This is what makes the retrieved contexts OVERLAP: several
    documents each supporting part of the claim, rather than one document
    expected to carry all of it."""
    raw = _chat(_THREADS_SYS, f"QUESTION: {question[:700]}\nANSWER: {answer[:120]}",
                max_tokens=220, temp=0.2)
    out = []
    for line in raw.splitlines():
        line = re.sub(r"^\s*[-*\d.)\s]+", "", line).strip()
        if 15 < len(line) < 200:
            out.append(line)
    return out[:6]


def hyde_query(question: str, answer: str, attempt: int = 0) -> str:
    """HyDE — Hypothetical Document Embeddings, adapted to web search.

    Keyword queries fail when the question never NAMES its subject. qid 314 asks
    about "the symbol of rebirth in Egyptian art ... St Peter's fish" and our
    keyword query became "Egyptian symbol rebirth hieroglyphs Sea Galilee Peter
    African Bengali", which returns Egyptian-symbology pages and Facebook posts.

    HyDE inverts it: have the model WRITE the paragraph it expects to find, then
    search with that. The generated text names the subject plainly ("Tilapia is a
    freshwater cichlid...") because the model knows the answer, so the query
    carries the word the question deliberately withheld. The paper's finding is
    that even a factually wrong hypothetical retrieves well — it is the SHAPE of
    the prose that matches, not its truth.

    Returns a search string, not an embedding: we query the live web rather than
    a local index, so the hypothetical is condensed to its most distinctive
    sentence."""
    doc = _chat(_HYDE_SYS,
                f"QUESTION: {question[:700]}\nANSWER: {answer[:120]}",
                max_tokens=200, temp=0.3 + 0.2 * attempt).strip()
    if not doc:
        return ""
    # the first sentence names the subject; keep it plus the next, capped for the
    # search box
    sents = re.split(r"(?<=[.!?])\s+", doc)
    return " ".join(sents[:2])[:220]


def question_terms(question: str, answer: str) -> list[str]:
    """The question's distinctive terms MINUS anything already in the answer.

    Scoring on question+answer terms was the core sourcing defect. Measured over
    200 records: answer terms alone are covered at median 1.00 by any article
    about that entity, so they saturate the score and drown out the question's
    actual facts (median 0.60). The result was pages ABOUT the answer rather than
    pages CONTAINING the story — Wikipedia's Lagaan instead of the interview with
    the raag anecdote, the TED transcript instead of the article naming the
    rappers. The answer still matters, but as a GATE (is this even the right
    subject?), never as a score."""
    at = {t.lower() for t in _terms(answer or "")}
    qt = [t for t in _terms(question) if t.lower() not in at]
    return qt or coverage_terms(question, answer)      # fall back if nothing left


def is_circular(page_text: str, question: str) -> bool:
    """True if the page appears to CONTAIN the question — i.e. it is another quiz
    deck rather than a source.

    This is the nastiest contamination route found, because both metrics score it
    perfectly. A deck holding the same question holds every clue term, so
    coverage is 1.00 by construction; grounding is 1.00 because the model
    faithfully summarised what it was handed. The result was a 'context' about
    quiz round formats — Mixed Bag, Infinite Bounce + Pounce, 10-point flat
    scoring — with nothing of the actual fact in it.

    Training on this reintroduces exactly the question-leakage the whole sourcing
    pipeline exists to avoid, so it is checked by content, not just by host."""
    q = re.sub(r"[^a-z0-9 ]+", " ", question.lower())
    q_words = [w for w in q.split() if len(w) > 3]
    if len(q_words) < 8:
        return False
    low = re.sub(r"[^a-z0-9 ]+", " ", page_text.lower())
    # consecutive 8-word runs of the question appearing verbatim in the page
    for i in range(0, len(q_words) - 7, 4):
        if " ".join(q_words[i:i + 8]) in low:
            return True
    return False


def extract(url: str) -> str:
    """All fetching goes through netutil so the timeout and the total budget are
    defined in exactly one place — see the RCA at the top of that module."""
    text, _ = fetch_page(url, budget=FETCH_BUDGET_PER_PAGE)
    return text


def seek(qid: int, question: str, answer: str, ck: str, conn, floor: float = 0.0) -> bool:
    """Search, judge, fetch and write for one record. Returns True if saved."""
    cterms = question_terms(question, answer)
    tried_queries, best, searched_any = [], None, False
    unscored = None            # first viable page when coverage can't be scored
    deadline = time.time() + RECORD_BUDGET

    for attempt in range(MAX_ATTEMPTS):
        if time.time() > deadline:
            print('      budget spent, moving on', flush=True)
            break
        try:
            query = make_query(question, answer, tried_queries, attempt)
        except Exception:
            break
        if not query or query in tried_queries:
            break
        tried_queries.append(query)
        results, searched_ok = web_search(query)
        if not searched_ok:
            # every backend is refusing — wait rather than burning through the
            # queue marking perfectly findable records as unsourceable
            print(f"      all backends throttled; pausing {ALL_DEAD_PAUSE}s", flush=True)
            time.sleep(ALL_DEAD_PAUSE)
            results, searched_ok = web_search(query)
            if not searched_ok:
                raise SearchUnavailable("no search backend responding")
        searched_any = True
        results = [r for r in results
                   if not any(b in (r.get("href") or "") for b in BLOCK_HOSTS)
                   and not _QUIZ_URL.search(r.get("href") or "")]
        if not results:
            continue
        print(f"      q{attempt+1}: {query[:78]}  ({len(results)} results)", flush=True)

        for url in pick_results(results, question, answer)[:FETCH_PER_ATTEMPT]:
            if not url or time.time() > deadline:
                continue
            text = extract(url)
            # A real article extracts to a few thousand characters. Anything under
            # MIN_ARTICLE_CHARS is a paywall teaser, a section index, or a stub —
            # all of which still carry enough entity names to score on coverage
            # while omitting the buried detail the funda needs. Measured: FT
            # section page 717 chars, Economist section 1,955, versus scroll.in
            # article 5,580 and Wikipedia 27,068.
            if len(text) < MIN_ARTICLE_CHARS:
                continue
            if is_paywalled(text):
                print(f"        skipped (paywalled teaser): "
                      f"{urllib.parse.urlparse(url).netloc}", flush=True)
                continue
            if not looks_like_prose(text):
                print(f"        skipped (page furniture, not an article): "
                      f"{urllib.parse.urlparse(url).netloc}", flush=True)
                continue
            if is_circular(text, question):
                print(f"        skipped (contains the question verbatim): "
                      f"{urllib.parse.urlparse(url).netloc}", flush=True)
                continue
            cov = _frac_present(cterms, text) if cterms else None
            if cov is None:
                # Coverage is UNMEASURABLE here, not zero. `cterms` comes back
                # empty for a handful of rows — deck questions typed in all
                # caps, or answers with no proper noun at all ("a bit of a
                # baguette", "xkcd") — and scoring those 0.00 rejected EVERY
                # source however good: search returned the right Wikipedia page
                # for MakeMyTrip and it was discarded for "low coverage", so
                # those rows could never be sourced at all. Keep the first page
                # that cleared the guards and let GROUNDING judge it, the same
                # way unmeasurable grounding below is skipped rather than
                # counted as a failure.
                if unscored is None:
                    unscored = (None, text, url)
                continue
            if cov > (best[0] if best else floor):
                best = (cov, text, url)
            if cov >= GOOD_ENOUGH:
                break
        if best and best[0] >= GOOD_ENOUGH:
            break

    best = best or unscored
    if not best:
        return False
    cov, text, url = best
    try:
        ctx = write_context(text, answer)
    except Exception:
        return False
    if not ctx:
        return False
    ctx_terms = _terms(ctx)
    # No Latin proper nouns at all means the model answered in another script
    # (a Bengali source produced a Bengali context). Grounding is UNMEASURABLE
    # there, not zero — storing 0.0 would libel a possibly fine record.
    g = _frac_present(ctx_terms, text) if ctx_terms else None

    # Grounding at or near zero is not a weak record, it is an invented one. A
    # paywalled Telegraph page extracted to nothing and the model produced
    # "the peto diet, developed by Dr. Peter Peto, a British epidemiologist" —
    # a person who does not exist. Refusing to store that is the whole point of
    # the check; a missing record is recoverable, a fabricated one poisons
    # training silently.
    if g is not None and g < MIN_GROUNDING_TO_SAVE:
        print(f"      DISCARDED g={g:.2f} (fabricated — context not in source): "
              f"{urllib.parse.urlparse(url).netloc}", flush=True)
        return False

    save(qid, answer, ck, ctx, url, question, tier=4, model=MODEL,
         grounding=g, coverage=cov, source_title=urllib.parse.urlparse(url).netloc, conn=conn)
    gs = "n/a" if g is None else f"{g:.2f}"
    cs = "n/a" if cov is None else f"{cov:.2f}"
    print(f"      SAVED cov={cs} g={gs}  {urllib.parse.urlparse(url).netloc}", flush=True)
    return True


def bad_rows(limit: int | None = None) -> list[tuple]:
    """Rows whose stored context is not grounded in its source. Re-sourced by
    overwriting via INSERT OR REPLACE — no DELETE, so nothing is destroyed if the
    retry fails; the old row simply stands until a better one replaces it."""
    conn = get_conn()
    rows = conn.execute(
        "SELECT question_id, question_text, answer, composite_key "
        "FROM seeds WHERE grounding IS NOT NULL AND grounding < ? "
        "ORDER BY grounding", (MIN_GROUNDING_TO_SAVE,)).fetchall()
    conn.close()
    return [(r[0], r[1], r[2], r[3], "resource") for r in (rows[:limit] if limit else rows)]


def queue(limit: int, hard_first: bool) -> list[tuple]:
    """Fundas with no source yet.

    There used to be an `id < 1829` cut here, standing in for "came from the funda
    deck" — the OpenTDB rows above that were assumed to be trivia. That proxy is
    wrong: the construction judge found 69 genuine fundas in the OpenTDB set, and
    the cutoff hid every one of them from sourcing.

    But `constructed = 1` alone is NOT the right replacement. The judge is 92.3%
    overall and much worse on OpenTDB-style questions — it passed 48 of them as
    constructed, including "Which of the following was not one of The Magnificent
    Seven?". So provenance gates first: label='trivia' marks the 1,649 rows we
    fetched as the classifier's negative class, and we know what those are with
    certainty. The judge then removes the deck's own ~216 trivia, which
    provenance cannot see. Two signals, each doing what only it can."""
    conn = get_conn()
    done = {r[0] for r in conn.execute("SELECT question_id FROM seeds")}
    conn.close()
    bank = sqlite3.connect(BANK_DB)
    rows = bank.execute(f"""
        SELECT q.id, q.question_text, q.answer, t.composite_key,
               COALESCE(MAX(m.difficulty), 'unknown')
        FROM questions q
        JOIN question_types t ON t.question_id = q.id AND t.rank = 1
        JOIN construction cn ON cn.question_id = q.id AND cn.constructed = 1
        LEFT JOIN measurements m ON m.question_id = q.id
        WHERE (q.valid IS NULL OR q.valid = 1)
          AND (q.label IS NULL OR q.label != 'trivia')
          AND length(q.question_text) >= {MIN_Q_LEN}
        GROUP BY q.id
        ORDER BY q.id""").fetchall()
    bank.close()
    out = [r for r in rows if r[0] not in done]
    if hard_first:
        out.sort(key=lambda r: 0 if r[4] == "hard" else 1)
    return out[:limit]


def run(limit: int = 10, hard_first: bool = False, resource_bad: bool = False) -> None:
    rows = bad_rows(limit) if resource_bad else queue(limit, hard_first)
    if not rows:
        print("Nothing queued.")
        return
    print(f"autoseek: {len(rows)} record(s), up to {MAX_ATTEMPTS} search angles each"
          f"{' (hard first)' if hard_first else ''}\n", flush=True)
    conn = get_conn()
    saved = 0
    for i, (qid, qtext, answer, ck, diff) in enumerate(rows, 1):
        print(f"  [{i}/{len(rows)}] #{qid} ({diff}) {answer[:46]}", flush=True)
        try:
            saved += seek(qid, qtext, answer, ck, conn)
        except SearchUnavailable:
            print("\n  HALTED: no search backend is responding. Nothing was marked\n"
                  "  unsourceable — re-run later and the queue resumes here.", flush=True)
            break
        except Exception as e:
            print(f"      ERROR {type(e).__name__}: {str(e)[:90]}", flush=True)
    conn.close()
    print(f"\nDONE. {saved}/{len(rows)} sourced autonomously.")


def main():
    p = argparse.ArgumentParser(description="Fully local search-and-source loop.")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--hard-first", action="store_true",
                   help="prioritise questions the bank marks difficulty=hard")
    p.add_argument("--resource-bad", action="store_true",
                   help="re-source rows whose context is not grounded in its source "
                        "(overwrites in place; no DELETE)")
    a = p.parse_args()
    run(a.limit, a.hard_first, a.resource_bad)


if __name__ == "__main__":
    main()
