"""
retrieve_sources.py — given a funda (question, answer), fetch the articles whose text is
ENOUGH to write it, and say exactly which claim each passage supports.

WHY THIS EXISTS (measured 2026-10-15 on five known failures)
Sourcing was answer-first: tier1.resolve(answer) chose the page from the answer string
alone, and tier1.coverage_terms always added the answer's own terms, so the "is this the
right article" gate passed any page that merely contained the answer's name. The galaxy
question "Cosmos Redshift 7 ... whom is it named after?" resolved to the page
"Cristiano Ronaldo" and scored coverage 0.6 on the strength of "Cristiano" and "Ronaldo".
Other defects found while fixing it: one long conjunctive query that usually returns zero
hits; loose matching (first+last token anywhere, raw substrings); homonyms counted as
support ("Ved Pal", a Haryana politician, on a page about someone else); disambiguation
stubs chosen over the real page ("Flying Sikh", 309 chars, instead of Milkha Singh); and
one article per question although a question's facts can live in several.

WHAT IT DOES
  1. CLAIMS  hook_completeness.needed_facts (answer EXCLUDED), kept to <=5 tokens, common
     words dropped, negated ones dropped ("(not the USSR)"), nested duplicates merged. A
     question that is quoted dialogue is UNSOURCEABLE up front: no encyclopaedia supports it.
  2. SEARCH  one Wikipedia search PER CLAIM (free), top 5; a stub (<1000 chars) is followed
     through its links to the real page. The stored answer-first article is kept as one
     candidate, never trusted on the old gate. A paid/web fallback exists but is OFF unless
     --web-cap N is given.
  3. STRICT EVIDENCE  a claim is SUPPORTED by a page only if its exact normalised phrase is
     there (spelling variants allowed on long names) AND it is anchored: another claim of
     the same question, or the answer's terms, within 1200 characters; or it sits in the
     page lead; or the page title names it. Passages are verbatim slices of the page.
  4. COVER  greedy, at most 3 articles, fewest that support the most claims.
  5. VERDICT  SUFFICIENT (every claim supported) / PARTIAL (unsupported claims listed) /
     UNSOURCEABLE. Training uses SUFFICIENT only. Nothing is padded.

REJECTED ALTERNATIVES
  * One query with every term: returns nothing, and long exact-phrase queries are fragile.
  * Accepting a page on term overlap (the old gate): measures the answer, not the question.
  * Letting an LLM decide "this page is enough": a decision we cannot verify from its
    output, and a guard a model applies to itself is not a guard. The strict test is code.
  * Counting a fact present when any window mentions it: homonyms and common words pass.

V2 (retrieve_web, 2026-10-16) — only source clues that are NEEDED, search Google properly
  v1 sourced every claim, so a decorative one ("12.9 billion", which cannot lead anyone to
  Ronaldo) dragged a good question to PARTIAL and spent calls. v1 also pasted the claim into
  Wikipedia's own box, which finds the page only when it is titled like the claim.
  NEEDED is decided by two mechanical checks, never an LLM opinion; a claim is needed if
  EITHER holds (conservative: we would rather source one clue too many than too few):
    A1  its words appear in the judge's stored derivation (the clues the solver used).
        Blind spot: it is the judge's account, and it is absent for SATISFIES rows.
    A2  Google, searching the claim (with its neighbouring words), returns the ANSWER in a
        result title/snippet: the clue points at the answer. Blind spot: a clue that only
        works in combination looks decorative alone, so all not-needed claims are also
        searched TOGETHER once; if the answer then appears they are marked needed.
  Queries per needed claim, tried in order until its evidence is found: (1) claim + the
  content words around it in the question, (2) the claim in quotes + two of them,
  (3) query 2 + site:wikipedia.org. Search PROPOSES pages; acceptance is still support()
  above, so a bad query wastes a call and can never create a false SUFFICIENT. Google goes
  through autoseek.web_search (Serper, free fallback); a failed search makes the verdict
  INCOMPLETE, it is never read as "found nothing".
  Rejected: an LLM that labels clues needed/decorative (unverifiable decision); Wikipedia
  search alone (the page holding the fact is often titled differently).
  The operator recipe in (1)-(3) is a hypothesis, not a finding: no paper found shows a best
  recipe for trivia clues; the pilot compares them on the same questions.

STORAGE (new tables only; seeds and articles are never touched):
  source_evidence(qid, claim, ...) and source_verdict(qid, ...), both versioned.

    python3 -m src.generate.retrieve_sources --qids 1655,1389,1707,1174,795 [--store]
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
import unicodedata
import urllib.parse
from collections import defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache

from src.generate import hook_completeness as hc

VERSION = "retrieve_v1"
VERSION_WEB = "retrieve_v2"
WEB_SEARCH_CAP = 60   # Google searches per question (pilot cap; Serper is paid)
A2_LEAD = 1500       # chars of a Wikipedia hit's lead read by the A2 need test
DERIV_MIN = 0.75      # share of a claim's words that must appear in the derivation (A1)
WIN = 1200            # a claim and its anchor must lie this close together
LEAD = 300            # only the FIRST SENTENCE names the page's subject. (v1 trusted 1500 chars and
                      # accepted "Ved Pal vs Govt." in the lead of a metro-station page: a homonym.)
MIN_PAGE = 1000       # shorter pages are disambiguation stubs / navigation lists
MAX_ARTICLES = 3
SEARCH_TOP = 5
LINKS_FOLLOW = 6
CALL_CAP = 60         # Wikipedia API calls per question
_TOK = re.compile(r"[^\W_]+", re.U)


# ── text helpers ─────────────────────────────────────────────────────────────

def fold(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def tokens_of(text: str) -> list[tuple[str, int, int]]:
    """[(folded token, char start, char end)] with offsets into the ORIGINAL text."""
    out = []
    for m in _TOK.finditer(text):
        t = fold(m.group())
        if t:
            out.append((t, m.start(), m.end()))
    return out


@lru_cache(maxsize=200000)
def tok_eq(a: str, b: str) -> bool:
    """Equal, or a spelling variant of a LONG token (Vishakhapatnam / Visakhapatnam)."""
    if a == b:
        return True
    return (len(a) >= 8 and len(b) >= 8 and abs(len(a) - len(b)) <= 2
            and SequenceMatcher(None, a, b).ratio() >= 0.9)


_REFS = re.compile(r"\b(?:See also|References|External links|Further reading|Bibliography)\b\s*(?:[*↑^]|\d+\s*[.\^])")


class Page:
    def __init__(self, title: str, url: str, text: str):
        self.title, self.url, self.text = title, url, text
        # A mention inside the reference list ("Remembering Abdul Khaliq, The Flying Bird Of Asia ...
        # India Times, 2019") is a citation title, not a statement of the fact: occurrences from the
        # first reference-list heading (in the back 70% of the page) onward do not count as support.
        m = next((m for m in _REFS.finditer(text) if m.start() > 0.3 * len(text)), None)
        self.cut = m.start() if m else len(text)
        self.toks = tokens_of(text)
        self.index: dict[str, list[int]] = defaultdict(list)
        for i, (t, _, _) in enumerate(self.toks):
            self.index[t].append(i)

    def occurrences(self, ctoks: list[str]) -> list[tuple[int, int]]:
        """Char spans where the phrase occurs as consecutive tokens (variants allowed)."""
        if not ctoks:
            return []
        starts = set(self.index.get(ctoks[0], []))
        if len(ctoks[0]) >= 8:
            for t, pos in self.index.items():
                if t != ctoks[0] and tok_eq(ctoks[0], t):
                    starts.update(pos)
        out = []
        for i in sorted(starts):
            if i + len(ctoks) > len(self.toks):
                continue
            if all(tok_eq(ctoks[j], self.toks[i + j][0]) for j in range(1, len(ctoks))):
                out.append((self.toks[i][1], self.toks[i + len(ctoks) - 1][2]))
        return out


# ── claims ───────────────────────────────────────────────────────────────────

def extract_claims(question: str, answer: str) -> tuple[list[str], str | None]:
    """-> (claims, unsourceable_reason). Answer's own terms are excluded by needed_facts."""
    toks_q = [t for t, _, _ in tokens_of(question)]
    first_person = sum(1 for t in toks_q if t in {"i", "you", "we", "me", "my", "your", "our"})
    letters = [c for c in question if c.isalpha()]
    upper = sum(1 for c in letters if c.isupper()) / max(len(letters), 1)
    # Quoted lines of speech: several questions inside one prompt AND either speaker pronouns
    # or an all-caps transcript. (v1 required 10% pronouns and missed the Jurassic Park lines.)
    if question.count("?") >= 2 and toks_q and (first_person / len(toks_q) >= 0.05 or upper > 0.8):
        return [], "dialogue"          # nothing encyclopaedic to support
    negated = [fold(x).strip() for x in re.findall(r"\(\s*not\s+(?:the\s+)?([^)]{2,40})\)", question, re.I)]
    kept: list[tuple[str, list[str]]] = []
    for f in hc.needed_facts(question, answer):
        toks = [t for t, _, _ in tokens_of(f.text)]
        if not toks or len(toks) > 5 or all(t in hc._COMMON for t in toks):
            continue
        joined = " ".join(toks)
        if any(n and (n in joined or joined in n) for n in negated):
            continue
        kept.append((f.text, toks))
    claims = []
    for text, toks in kept:                # merge nested duplicates ("Scott" inside "Robert Falcon Scott")
        nested = any(t2 != toks and len(t2) > len(toks) and any(
            t2[i:i + len(toks)] == toks for i in range(len(t2) - len(toks) + 1)) for _, t2 in kept)
        if not nested and text not in claims:
            claims.append(text)
    return claims, (None if claims else "no_claims")


def answer_phrases(answer: str) -> list[list[str]]:
    a = re.sub(r"^[XYN]\s*[-–:]\s*", "", answer or "")
    parts = [p.strip() for p in re.split(r"[;,()/&]| and ", a) if len(p.strip()) >= 4]
    return [[t for t, _, _ in tokens_of(p)] for p in parts if tokens_of(p)]


# ── strict evidence ──────────────────────────────────────────────────────────

def _snap(text: str, s: int, e: int) -> tuple[int, int]:
    """A verbatim passage around [s, e): back to a sentence start, forward to a sentence end."""
    a = max(0, s - 350)
    b = min(len(text), e + 650)
    k = max(text.rfind(". ", a, s), text.rfind("\n", a, s))
    a = k + 1 if k >= 0 else a
    k = min([x for x in (text.find(". ", e, b), text.find("\n", e, b)) if x >= 0], default=-1)
    b = k + 1 if k >= 0 else b
    if b - a < 150:                       # snapped at an abbreviation ("P.V.G. Raju"): take a plain window
        a, b = max(0, s - 350), min(len(text), e + 650)
    return a, b


def _merged_occurrences(page: Page, ctoks: list[str]) -> list[tuple[int, int]]:
    """'Ved Pal' is written 'VedPal' on some pages: also look for each pair of adjacent claim words
    joined into one token (only when the joined word is >= 6 letters, so 'a'+'b' cannot collide)."""
    out = []
    for k in range(len(ctoks) - 1):
        joined = ctoks[k] + ctoks[k + 1]
        if len(joined) >= 6:
            out += page.occurrences(ctoks[:k] + [joined] + ctoks[k + 2:])
    return out


def support(page: Page, claims: list[str], ans: list[list[str]]) -> dict[int, tuple[int, int]]:
    """{claim index: (start, end) of a verbatim passage} for the claims this page SUPPORTS."""
    ctoks = [[t for t, _, _ in tokens_of(c)] for c in claims]
    occ = {i: [o for o in page.occurrences(ct) + _merged_occurrences(page, ct) if o[0] < page.cut]
           for i, ct in enumerate(ctoks)}
    ans_pos = [s for ph in ans for s, _ in page.occurrences(ph) if s < page.cut]
    title = [t for t, _, _ in tokens_of(page.title)]
    out = {}
    page.anchored = {}
    for i, lst in occ.items():
        best, best_score = None, 0
        best_anchored = False
        titled = bool(ctoks[i]) and any(title[k:k + len(ctoks[i])] == ctoks[i]
                                        for k in range(len(title) - len(ctoks[i]) + 1))
        for s, e in lst:
            near = sum(1 for j, l2 in occ.items() if j != i and any(abs(s - s2) <= WIN for s2, _ in l2))
            near_ans = any(abs(s - p) <= WIN for p in ans_pos)
            lead = s < LEAD
            if not (near or near_ans or lead or titled):
                continue                                   # a bare mention: homonym risk
            score = 2 * near + near_ans + lead + titled
            if score > best_score:
                best, best_score, best_anchored = (s, e), score, bool(near or near_ans)
        if best:
            out[i] = _snap(page.text, *best)
            page.anchored[i] = best_anchored
    return out


# ── Wikipedia (thin wrappers so tests can stub them) ─────────────────────────

class Budget:
    def __init__(self, n):
        self.n = n

    def take(self) -> bool:
        self.n -= 1
        return self.n >= 0


def _wiki_search(query: str, n: int) -> list[str]:
    from src.generate.tier1 import _api
    return [h["title"] for h in _api(action="query", list="search", srsearch=query, srlimit=n)["query"]["search"]]


def _wiki_page(title: str) -> tuple[str, str]:
    from src.generate.tier1 import _extract
    return _extract(title)


def _wiki_links(title: str) -> list[str]:
    from src.generate.tier1 import _api
    pages = _api(action="query", prop="links", titles=title, pllimit=50, plnamespace=0, redirects=1)["query"]["pages"]
    return [l["title"] for p in pages.values() for l in p.get("links", [])]


def _seed_pages(qid) -> list[tuple[str, str, str]]:
    """The stored answer-first article(s): kept as candidates, never trusted on the old gate."""
    if qid is None:
        return []
    try:
        conn = sqlite3.connect("file:data/sources.sqlite?mode=ro", uri=True)
        row = conn.execute("SELECT url, source_title FROM seeds WHERE question_id=?", (qid,)).fetchone()
        if not row:
            return []
        art = conn.execute("SELECT text FROM articles WHERE url=? AND status='ok'", (row[0],)).fetchone()
        conn.close()
        return [(row[1] or row[0], row[0], art[0])] if art else []
    except sqlite3.Error:
        return []


def _why(e: Exception) -> str:
    """The error's own words: HTTP status for HTTPError, never just the class name."""
    return f"{type(e).__name__} {getattr(e, 'code', '')} {str(e)[:60]}".strip()


def _wiki_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))


# ── the agent ────────────────────────────────────────────────────────────────

@dataclass
class Evidence:
    claim: str
    title: str
    url: str
    start: int
    end: int
    passage: str
    anchored: bool = True      # False: the page is ABOUT the claim (lead/title) but never links it to the
                               # question's other facts or the answer: identity evidence only


@dataclass
class Result:
    status: str
    claims: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    articles: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    not_needed: list[tuple[str, str]] = field(default_factory=list)   # (claim, why), v2 only
    searches: int = 0                                                  # Google searches spent, v2 only
    version: str = "retrieve_v1"


def _cover(pages: dict, sup: dict, claims: list[str], needed: set[int] | None = None):
    """Greedy cover, at most MAX_ARTICLES, wikipedia preferred on ties.
    -> (chosen urls, evidence list, set of supported claim indices). `needed` limits what must be covered."""
    want = set(range(len(claims))) if needed is None else set(needed)
    chosen: list[str] = []
    have: set[int] = set()
    while len(chosen) < MAX_ARTICLES:
        pick = max((u for u in sup if u not in chosen and (set(sup[u]) & want) - have),
                   key=lambda u: (len((set(sup[u]) & want) - have), len(set(sup[u]) & want),
                                  "wikipedia.org" in u), default=None)
        if not pick:
            break
        chosen.append(pick)
        have |= set(sup[pick]) & want
    evidence = []
    for u in chosen:
        for i, (a, b) in sorted(sup[u].items()):
            if i not in want or any(e.claim == claims[i] for e in evidence):
                continue
            evidence.append(Evidence(claims[i], pages[u].title, u, a, b, pages[u].text[a:b],
                                     getattr(pages[u], 'anchored', {}).get(i, True)))
    return chosen, evidence, have


def retrieve(question: str, answer: str, qid=None, web_cap: int = 0, call_cap: int = CALL_CAP) -> Result:
    claims, reason = extract_claims(question, answer)
    if reason:
        return Result("UNSOURCEABLE", claims, notes=[reason])
    ans = answer_phrases(answer)
    budget = Budget(call_cap)
    pages: dict[str, Page] = {}
    sup: dict[str, dict[int, tuple[int, int]]] = {}

    def add(title, url, text):
        if url in pages or len(text) < MIN_PAGE:
            return
        pages[url] = Page(title, url, text)
        sup[url] = support(pages[url], claims, ans)

    for title, url, text in _seed_pages(qid):
        add(title, url, text)
    covered = lambda: set().union(*[set(s) for s in sup.values()]) if sup else set()

    def fetch(title):
        if not budget.take():
            return None
        try:
            # tier1._api already paces calls (0.25 s) and retries with backoff: reuse it,
            # do not stack a second limiter on top.
            return _wiki_page(title)
        except Exception as e:                               # recorded, never swallowed silently
            failures.append(title)
            result_notes.append(f"fetch failed {title!r}: {_why(e)}")
            return None

    result_notes: list[str] = []
    failures: list[str] = []          # calls that FAILED (not "found nothing"): they make a verdict incomplete
    for i, claim in enumerate(claims):
        if i in covered():
            continue
        if not budget.take():
            result_notes.append("wikipedia call cap reached")
            break
        try:
            titles = _wiki_search(claim, SEARCH_TOP)
        except Exception as e:
            failures.append(claim)
            result_notes.append(f"search failed {claim!r}: {_why(e)}")
            continue
        for title in titles:
            got = fetch(title)
            if not got:
                continue
            t, text = got
            if len(text) >= MIN_PAGE:
                add(t, _wiki_url(t), text)
            else:                                             # stub / list: follow to the real page
                try:
                    links = _wiki_links(t)[:LINKS_FOLLOW] if budget.take() else []
                except Exception:
                    links = []
                for lt in links:
                    g2 = fetch(lt)
                    if g2 and len(g2[1]) >= MIN_PAGE:
                        add(g2[0], _wiki_url(g2[0]), g2[1])
    # Pass 2: a claim still unsupported is searched TOGETHER with a claim that already is. The page
    # that holds "12.9 billion" is "Cosmos Redshift 7"; neither claim alone surfaces it.
    for i, claim in enumerate(claims):
        if i in covered():
            continue
        anchors = [claims[j] for j in sorted(covered()) if j != i][:2]
        for anchor in anchors:
            if not budget.take():
                result_notes.append("wikipedia call cap reached")
                break
            try:
                titles = _wiki_search(f"{claim} {anchor}", SEARCH_TOP)
            except Exception as e:
                failures.append(claim)
                result_notes.append(f"pair search failed {claim!r}: {_why(e)}")
                continue
            for title in titles[:3]:
                got = fetch(title)
                if got and len(got[1]) >= MIN_PAGE:
                    add(got[0], _wiki_url(got[0]), got[1])
            if i in covered():
                break
    if web_cap > 0:
        result_notes.append("web fallback requested but not enabled in v1")

    # greedy cover, at most MAX_ARTICLES, wikipedia preferred on ties
    chosen, evidence, have = _cover(pages, sup, claims)
    unsupported = [c for i, c in enumerate(claims) if i not in have]
    status = "SUFFICIENT" if not unsupported else ("PARTIAL" if evidence else "UNSOURCEABLE")
    if failures and status != "SUFFICIENT":
        # a call FAILED (rate limit, network): "nothing found" cannot be told from "could not look".
        # Never persist a failure as a finding; retry these later.
        result_notes.append(f"incomplete: {len(failures)} call(s) failed, rerun to retry")
        status = "INCOMPLETE"
    return Result(status, claims, evidence, unsupported, [pages[u].title for u in chosen], result_notes)


# ── v2: need filter + Google ─────────────────────────────────────────────────

_STOP = {"this", "that", "these", "those", "which", "what", "who", "whom", "whose", "where", "when",
         "the", "and", "for", "with", "from", "into", "his", "her", "its", "their", "was", "were",
         "has", "have", "had", "been", "being", "are", "is", "of", "in", "on", "at", "by", "to",
         "an", "a", "he", "she", "it", "they", "after", "before", "named", "called", "known", "about", "also", "than", "then", "there"}


def _words(text: str) -> list[str]:
    return [t for t, _, _ in tokens_of(text)]


def claim_in_derivation(claim: str, derivation: str | None) -> bool:
    """A1: the judge's stored derivation uses this clue (>= DERIV_MIN of its words appear)."""
    if not derivation:
        return False
    ct, dt = _words(claim), set(_words(derivation))
    return bool(ct) and sum(1 for t in ct if t in dt) / len(ct) >= DERIV_MIN


def _specific(ph: list[str]) -> bool:
    """A phrase that can identify something: two or more words in order, or one uncommon word."""
    return len(ph) >= 2 or (len(ph) == 1 and ph[0] not in hc._COMMON)


def _has_phrase(tokens: list[str], ph: list[str]) -> bool:
    return bool(ph) and any(tokens[i:i + len(ph)] == ph for i in range(len(tokens) - len(ph) + 1))


def answer_in_text(ans: list[list[str]], text: str) -> bool:
    """Some phrase of the answer (not made only of common words) appears, in order, in `text`."""
    toks = _words(text)
    return any(_specific(ph) and _has_phrase(toks, ph) for ph in ans)


def answer_parts_missing(answer: str, evidence: list) -> list[str]:
    """An answer with several independent parts ('Abdul Khaliq, Jawaharlal Nehru') is SUFFICIENT
    only if every part shows in some evidence passage; else the unsupported half passes silently
    (measured on qid 1707). Aliases in brackets are not parts. Returns the parts with no evidence."""
    from src.generate.autoseek import answer_parts
    parts = answer_parts(re.sub(r"\([^)]*\)", "", answer or ""))
    if len(parts) < 2:
        return []
    blob = [_words(e.passage) for e in evidence]
    return [p for p in parts if not any(_has_phrase(b, _words(p)) for b in blob)]


def answer_in_hits(ans: list[list[str]], hits: list[dict]) -> str | None:
    """A2: some phrase of the answer appears, words in order and adjacent, in a result's
    title/snippet (a bag of its words is not enough: 'Cristiano scored' is not Ronaldo).
    Returns the hit's url as the reason, else None."""
    for h in hits:
        ht = _words((h.get("title") or "") + " " + (h.get("body") or ""))
        for ph in ans:
            if _specific(ph) and _has_phrase(ht, ph):
                return h.get("href") or h.get("title") or "hit"
    return None


def build_queries(claim: str, question: str, answer: str = "") -> list[str]:
    """Queries for one claim, tried in order: claim + neighbouring content words; the claim + the
    ANSWER's words (finds a page that links the two, which is the evidence we want; acceptance
    still needs the claim's own phrase on the page); the claim quoted + two neighbours; that plus
    site:wikipedia.org. Plain strings, no LLM."""
    ctoks = _words(claim)
    qtoks = tokens_of(question)
    ws = [t for t, _, _ in qtoks]
    near: list[str] = []
    for i in range(len(ws) - len(ctoks) + 1):
        if ws[i:i + len(ctoks)] == ctoks:
            window = ws[max(0, i - 4):i] + ws[i + len(ctoks):i + len(ctoks) + 4]
            near = [t for t in window if t not in _STOP and len(t) >= 4
                    and t not in ctoks and not t.isdigit()]
            break
    plain = " ".join(ctoks + near[:3])
    quoted = f'"{claim}" ' + " ".join(near[:2])
    aw = [t for t in _words(re.sub(r"\([^)]*\)", "", answer or "")) if t not in _STOP][:4]
    out = [plain.strip()]
    if aw:
        out.append(" ".join(ctoks + aw))
    return out + [quoted.strip(), quoted.strip() + " site:wikipedia.org"]


def _web_search(query: str, want: int):
    from src.generate.autoseek import web_search
    return web_search(query, want)


def _fetch_url(url: str) -> tuple[str, str]:
    """(title, text) for a search hit: Wikipedia through the free API, else netutil.fetch_page."""
    if "wikipedia.org/wiki/" in url:
        title = urllib.parse.unquote(url.split("/wiki/", 1)[1].split("#")[0]).replace("_", " ")
        return _wiki_page(title)
    from src.generate.netutil import fetch_page
    text, _ = fetch_page(url, budget=15)
    return url, text


def retrieve_web(question: str, answer: str, qid=None, derivation: str | None = None,
                 cap: int = WEB_SEARCH_CAP) -> Result:
    claims, reason = extract_claims(question, answer)
    if reason:
        return Result("UNSOURCEABLE", claims, notes=[reason], version=VERSION_WEB)
    from src.generate.autoseek import BLOCK_HOSTS
    ans = answer_phrases(answer)
    notes: list[str] = []
    failures: list[str] = []
    searches = 0
    why_needed: dict[int, str] = {}
    hits_of: dict[int, list[dict]] = {}
    queries = {i: build_queries(c, question, answer) for i, c in enumerate(claims)}

    def search(q: str):
        nonlocal searches
        if searches >= cap:
            notes.append("google search cap reached")
            return None
        searches += 1
        hits, ok = _web_search(q, 8)
        if not ok:
            failures.append(q)
            notes.append(f"search failed {q!r}")
            return None
        return [h for h in hits if not any(b in (h.get("href") or "") for b in BLOCK_HOSTS)]

    fetched: dict[str, tuple[str, str]] = {}

    def get(url: str):
        if url not in fetched:
            try:
                fetched[url] = _fetch_url(url)
            except Exception as e:
                failures.append(url)
                notes.append(f"fetch failed {url!r}: {_why(e)}")
                fetched[url] = ("", "")
        return fetched[url]

    # ---- need: A1 (derivation) or A2 (Google returns the answer for this clue)
    # A2 reads the snippets, and, since snippets are short and cut mid-phrase ("the composer of the
    # ..."), also the LEAD of the top two Wikipedia hits (free): an encyclopaedia lead names what the
    # subject is best known for.
    for i, c in enumerate(claims):
        if claim_in_derivation(c, derivation):
            why_needed[i] = "A1 used in the judge's derivation"
        hits = search(queries[i][0])
        if hits is not None:
            hits_of[i] = hits
            u = answer_in_hits(ans, hits)
            if u and i not in why_needed:
                why_needed[i] = f"A2 Google snippet for this clue returns the answer ({u})"
            if i not in why_needed:
                for h in [h for h in hits if "wikipedia.org/wiki/" in (h.get("href") or "")][:2]:
                    t, text = get(h["href"])
                    if answer_in_text(ans, text[:A2_LEAD]):
                        why_needed[i] = f"A2 lead of Wikipedia '{t}' names the answer ({h['href']})"
                        break
    rest = [i for i in range(len(claims)) if i not in why_needed and i in hits_of]
    if len(rest) >= 2:                                    # combination test, once
        hits = search(" ".join(claims[i] for i in rest[:4]))
        if hits is not None and (u := answer_in_hits(ans, hits)):
            for i in rest:
                why_needed[i] = f"A2 only together with the other unneeded clues ({u})"
    needed = set(why_needed)
    not_needed = [(claims[i], "decorative: not in the derivation and Google for it alone or "
                   "together does not return the answer") for i in range(len(claims)) if i not in needed]
    if not needed:
        return Result("UNSOURCEABLE", claims, notes=notes + ["no needed clue found"],
                      not_needed=not_needed, searches=searches, version=VERSION_WEB)

    # ---- evidence for the needed clues
    pages: dict[str, Page] = {}
    sup: dict[str, dict[int, tuple[int, int]]] = {}

    def add(title, url, text):
        if url in pages or len(text) < MIN_PAGE:
            return
        pages[url] = Page(title, url, text)
        sup[url] = support(pages[url], claims, ans)

    for title, url, text in _seed_pages(qid):
        add(title, url, text)
    done = lambda i: any(i in s for s in sup.values())

    def open_hits(hits):
        for h in sorted(hits, key=lambda h: "wikipedia.org" not in (h.get("href") or ""))[:3]:
            url = h.get("href") or ""
            t, text = get(url)
            if text:
                add(t, url, text)

    for i in sorted(needed):
        if i in hits_of:
            open_hits(hits_of[i])
        for q in queries[i][1:]:
            if done(i):
                break
            hits = search(q)
            if hits:
                open_hits(hits)
    chosen, evidence, have = _cover(pages, sup, claims, needed)
    unsupported = [claims[i] for i in sorted(needed) if i not in have]
    status = "SUFFICIENT" if not unsupported else ("PARTIAL" if evidence else "UNSOURCEABLE")
    weak = [e.claim for e in evidence if not e.anchored] if status == "SUFFICIENT" else []
    if weak:                               # identity-only evidence cannot make a verdict SUFFICIENT
        status = "PARTIAL"
        unsupported += [f"{c} (identity only: page never links it to the question)" for c in weak]
    missing = answer_parts_missing(answer, evidence) if status == "SUFFICIENT" else []
    if missing:
        status = "PARTIAL"
        unsupported += [f"answer part: {m}" for m in missing]
    if failures and status != "SUFFICIENT":
        notes.append(f"incomplete: {len(failures)} call(s) failed, rerun to retry")
        status = "INCOMPLETE"
    notes += [f"needed {claims[i]!r}: {why_needed[i]}" for i in sorted(needed)]
    return Result(status, claims, evidence, unsupported, [pages[u].title for u in chosen], notes,
                  not_needed, searches, VERSION_WEB)


# ── storage (new tables only) ────────────────────────────────────────────────

def ensure_tables(conn) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS source_evidence(
        qid INTEGER NOT NULL, claim TEXT NOT NULL, title TEXT, url TEXT, span_start INTEGER,
        span_end INTEGER, passage TEXT, version TEXT NOT NULL, built_at TEXT NOT NULL,
        PRIMARY KEY (qid, claim, version))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS source_verdict(
        qid INTEGER NOT NULL, version TEXT NOT NULL, status TEXT NOT NULL, n_articles INTEGER,
        supported INTEGER, total INTEGER, unsupported_json TEXT, notes TEXT, built_at TEXT NOT NULL,
        PRIMARY KEY (qid, version))""")


def store(conn, qid: int, r: Result) -> None:
    ensure_tables(conn)
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    with conn:
        for e in r.evidence:
            conn.execute("INSERT OR REPLACE INTO source_evidence VALUES (?,?,?,?,?,?,?,?,?)",
                         (qid, e.claim, e.title, e.url, e.start, e.end, e.passage, r.version, now))
        conn.execute("INSERT OR REPLACE INTO source_verdict VALUES (?,?,?,?,?,?,?,?,?)",
                     (qid, r.version, r.status, len(r.articles), len(r.evidence), len(r.claims),
                      json.dumps(r.unsupported), "; ".join(r.notes), now))


# ── CLI ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qids", required=True, help="comma-separated question ids")
    ap.add_argument("--store", action="store_true", help="write source_evidence / source_verdict")
    ap.add_argument("--web-cap", type=int, default=0)
    ap.add_argument("--web", action="store_true",
                    help="v2: need filter + Google queries (Serper); --web-cap N caps searches per question")
    a = ap.parse_args()
    bank = sqlite3.connect("file:data/measurements.sqlite?mode=ro", uri=True)
    conn = None
    if a.store:
        from src.generate.store import get_conn
        conn = get_conn()
    for qid in [int(x) for x in a.qids.split(",")]:
        q, ans = bank.execute("SELECT question_text, answer FROM questions WHERE id=?", (qid,)).fetchone()
        if a.web:
            d = bank.execute("SELECT derivation FROM construction_v2 WHERE question_id=? "
                             "ORDER BY judged_at DESC LIMIT 1", (qid,)).fetchone()
            r = retrieve_web(q, ans, qid=qid, derivation=d[0] if d else None,
                             cap=a.web_cap or WEB_SEARCH_CAP)
        else:
            r = retrieve(q, ans, qid=qid, web_cap=a.web_cap)
        print(f"\n=== qid {qid}  {r.status}  {r.version}  evidence {len(r.evidence)}/{len(r.claims)}"
              f"  articles: {r.articles}  google searches: {r.searches}", flush=True)
        print(f"    question: {' '.join(q.split())}")
        print(f"    answer: {ans}   claims: {r.claims}")
        for c, why in r.not_needed:
            print(f"    SKIP {c!r:28} {why}")
        for e in r.evidence:
            print(f"    OK  {e.claim!r:28} <- {e.title!r} [{e.start}:{e.end}, {len(e.passage)} chars]\n"
                  f"        {' '.join(e.passage.split())}")
        for c in r.unsupported:
            print(f"    NO  {c!r:28} no supporting article found")
        for n in r.notes:
            print(f"    note: {n}")
        if conn:
            store(conn, qid, r)


if __name__ == "__main__":
    main()
