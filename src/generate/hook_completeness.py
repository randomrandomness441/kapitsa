"""
hook_completeness.py — does the hook hold every fact the question needs?

APPROACH
    The generator is trained on (hook -> question) pairs. If the question uses a
    fact the hook never states, the model is taught to write from its weights:
    invention, learned as a habit. Audit of the 1,402 write_question rows found
    the hook holds a median ~0.25 of the question's facts (the cached article
    holds ~0.65), and e.g. qid 1389 asks "What connects Karsanbhai Patel's
    daughter Nirupama and music composer Ved Pal?" from a hook that names none
    of them.

    Existing gates cannot see this. grounding (tier1) asks "are the hook's terms
    in the article?" (the hook is not invented). coverage (tier1) asks "are the
    question's terms in the ARTICLE?", computed before the hook exists. Neither
    ever compares the HOOK to the QUESTION. This module does, deterministically:

        needed_facts(question, answer)  -> the checkable facts the question uses
        hook_contains(hook, fact)       -> is that fact stated in the hook?
        check_hook(...)                 -> strict: EVERY needed fact present

    Facts are the things a string match can verify without judgement:
    capitalised names, years/numbers, short quoted strings. The ANSWER's own terms
    are excluded (a hook need not state what the question hides). Interrogatives
    and instruction verbs ("What", "Give", "Identify") are excluded, as are
    sentence-initial function words.

    Name-match rule (hook_contains): a 1-token name needs that token. A longer
    name matches if its full token sequence appears contiguously, OR its first
    and last tokens both appear anywhere in the hook ("Karsanbhai Patel" ~
    "Patel ... Karsanbhai", "Queen Victoria" ~ "Victoria's ... Queen"). The last
    token alone is never enough: "Patel" must not satisfy "Karsanbhai Patel".
    Normalisation: case, accents, apostrophes/possessives, simple plural (s),
    punctuation, thousands separators, ordinals ("5th"), number words 0-20.

    Numbers match on the number only; a trailing unit is kept for display but not
    required (units paraphrase: "10 km" / "ten kilometres").

    Tuning rules (each from a false positive read off real failing rows):
    * Sentence-initial single capitalised words that are ordinary English
      ("Born", "Located", "Logo", "Taking") are not entities. "Ordinary" =
      word in the committed list src/generate/common_words.txt (words seen lowercase
      in the corpus and in a dictionary, so names like "Tagore" are not excluded).
      A missing list raises at import; it never silently excludes nothing. Possessive ("Nirma's")
      always keeps a word. Generic role words (Chief, Officer...) are never facts.
    * Nested names: if one name's tokens are a subset of a longer name's tokens
      ("Scott" in "Robert Falcon Scott", "Drug" in "Drug Policy") only the longest
      is required. The longer name is held to the full name rule above.
    * Aliases are canonicalised on both sides: United Kingdom/U.K. -> uk, United
      States (of America)/U.S./USA -> us, United Nations -> un, month
      abbreviations -> full month. NOT aliased: Britain/England/British for UK
      (not synonyms; "England" is a part of the UK, a hook saying England does not
      state Britain).
    * A month name is a fact only when attached to a day or year in the question
      ("January 25, 2017", "5th February"); a bare "June" is not extracted.

REJECTED ALTERNATIVES
    * tier1._terms / coverage_terms: built to score a SOURCE against a question.
      Capitalised words only (no years or numbers), does not drop sentence-initial
      interrogatives ("How", "Who"), and coverage_terms deliberately INCLUDES the
      answer's terms, the opposite of what is wanted here. Its STOP / weak-word
      lists ARE reused.
    * Lowercase content nouns as facts: "jingle" vs "advertising song" is a
      paraphrase, not a missing fact. Counting them would fail correct hooks for
      a reason string matching cannot adjudicate. Not extracted; see limits.
    * Asking an LLM "is the hook sufficient?": a guard a model applies is not a
      guard, and the verdict would be unverifiable. The verdict here is code only.

STATUS (never silently pass or fail)
    pass          every needed fact present, no [GAP marker
    fail          at least one fact missing and/or '[GAP' in the hook
    unmeasurable  no extractable fact (e.g. an all-lowercase question) and no
                  [GAP; reported as its own count, neither pass nor fail

KNOWN LIMITS (what string matching cannot see)
    paraphrase and pronoun-only references ("the singer" for a named person); a
    fact the hook states in different words; facts lowercase in the question;
    long quoted passages (>6 tokens, treated as supplied material, not facts);
    answer-adjacent facts (a name in both question and answer is exempt, so a
    hook missing it still passes on that fact); a name matched on first+last token
    may be two different people in one hook.

Usage (repo root):
    python3 -m src.generate.hook_completeness --train data/train/train.jsonl
    python3 -m src.generate.hook_completeness --train data/train/train.jsonl --hooks both --verbose
"""

import argparse
import json
import re
import sqlite3
import statistics
import unicodedata
from pathlib import Path
from collections import Counter, namedtuple

from src.generate.tier1 import STOP, _WEAK_SINGLES

# Committed word list (see its header): deterministic across machines. Missing = hard error,
# because silently excluding nothing would change which facts are required.
_WORDS_FILE = Path(__file__).with_name("common_words.txt")
_COMMON = {l.strip() for l in _WORDS_FILE.read_text().splitlines() if l.strip() and not l.startswith("#")}
if not _COMMON:
    raise RuntimeError(f"{_WORDS_FILE} is empty")

Fact = namedtuple("Fact", "kind text tokens")          # tokens: normalised match tokens
Result = namedtuple("Result", "ok status facts missing coverage reasons")

# Interrogatives, instruction verbs and function words that open sentences. A
# capitalised single word from this set is never an entity.
_OPENERS = set("""what which who whom whose when where why how whats whos give name identify
fill complete guess find explain describe tell consider observe look read note recall imagine
match sort decode state list mention spot figure deduce connect link relate you your yours
we our they their he she it its his her him is are was were be been do does did can could
will would shall should may might must has have had if in on at by for to of from with as
an a the and or but not no yes so then this that these those there here after before during
while although though because since until unless once also just only both either neither
each every all any some such other another one two three four five six seven eight nine ten
first second third last next another according apart besides despite instead into onto over
under between among through within without around about above below up down out off""".split())
# Format words of the question deck itself ("ID the movie", "FITB"), not facts.
_OPENERS |= set("id fitb tv people due clue clues hint round question questions answer".split())
_OPENERS |= STOP | _WEAK_SINGLES

_MONTHS = "january february march april may june july august september october november december".split()
_MONTH_ABBR = {"jan": "january", "feb": "february", "mar": "march", "apr": "april", "jun": "june",
               "jul": "july", "aug": "august", "sep": "september", "sept": "september",
               "oct": "october", "nov": "november", "dec": "december"}
_MONTH_RE = "|".join(sorted(set(_MONTHS) | set(_MONTH_ABBR), key=len, reverse=True))
_DATE_RE = re.compile(
    rf"(?:\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MONTH_RE})\b"
    rf"|(?:{_MONTH_RE})\.?\s+\d{{1,2}}\b|(?:{_MONTH_RE})\.?,?\s+\d{{4}}\b)", re.I)
# Generic role words: never facts on their own.
_ROLES = set("chief officer director minister president secretary chairman governor general commissioner "
             "judge justice professor captain colonel major deputy senior junior head member".split())
_OPENERS |= _ROLES
_TITLES = {"captain", "colonel", "major", "general", "professor", "president", "minister", "justice",
           "king", "queen", "sir", "dr", "mr", "mrs", "ms", "lord", "lady", "prince", "princess",
           "saint", "st", "sri", "shri", "pandit", "maharaja", "maharani", "emperor", "mahatma"}
_CONNECTORS = {"of", "the", "de", "von", "van", "al", "bin", "ibn", "la", "le", "del", "da", "di", "and", "&"}

_NUM_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}
_ORD_WORDS = {w: str(i + 1) for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth".split())}

_UNITS = (r"km|kms|kg|kgs|cm|mm|m|metres|meters|miles|mile|years|year|percent|%|crore|crores|lakh|lakhs|"
          r"million|billion|thousand|hours|hour|days|day|months|month|feet|ft|tonnes|tons|rupees|dollars")
_NUM_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?:st|nd|rd|th)?(?:\s*(%|" + _UNITS + r")\b)?", re.I)
_QUOTE_RE = re.compile(r"[\"“]([^\"”“]{3,80})[\"”]")
# Capitalised word, ALLCAPS/roman token (VII), or initial; hyphen and apostrophe inside.
_CAP_TOKEN = r"(?:[A-Z][a-zà-öø-ÿ]+(?:[A-Z][a-zà-öø-ÿ]+)*(?:[-'’][A-Za-zà-öø-ÿ]+)*|[A-Z]{2,5})"
_NAME_RE = re.compile(
    rf"{_CAP_TOKEN}(?:\s+(?:(?:of|the|de|von|van|al|bin|ibn|la|le|del|da|di)\s+)*{_CAP_TOKEN})*")


def _is_common(w: str) -> bool:
    """Ordinary English word, allowing regular inflection (located -> locate)."""
    if w in _COMMON:
        return True
    for suf in ("ing", "ed", "es", "s", "d"):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            base = w[:-len(suf)]
            if base in _COMMON or base + "e" in _COMMON or (len(base) > 2 and base[-1] == base[-2] and base[:-1] in _COMMON):
                return True
    return False


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def _stem(tok: str) -> str:
    return tok[:-1] if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss") else tok


def normalize_tokens(text: str) -> list[str]:
    """Case, accents, possessives, punctuation, plurals, numbers -> flat token list."""
    t = _strip_accents(text).lower()
    t = re.sub(r"\bu\.\s?s\.(?:\s?a\.)?", " us ", t)           # U.S., U.S.A.
    t = re.sub(r"\bu\.\s?k\.", " uk ", t)
    t = re.sub(r"\bunited states(?: of america)?\b|\busa\b", " us ", t)
    t = re.sub(r"\bunited kingdom\b", " uk ", t)
    t = re.sub(r"\bunited nations\b", " un ", t)
    t = re.sub(r"['’`]s\b", "", t)                      # Patel's -> patel
    t = re.sub(r"s['’`](?=\s|$|[^\w])", "s", t)          # Pals' -> pals
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)            # 1,000 -> 1000
    t = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", t)    # 5th -> 5
    t = re.sub(r"['’`]", "", t)
    toks = re.findall(r"[a-z0-9]+(?:\.\d+)?", t)
    out = []
    for w in toks:
        w = _NUM_WORDS.get(w) or _ORD_WORDS.get(w) or _MONTH_ABBR.get(w) or w
        out.append(w if w.isdigit() else _stem(w))
    return out


def _sentence_start(text: str, pos: int) -> bool:
    before = text[:pos].rstrip()
    return not before or before[-1] in ".?!:;\n\"“(" or before.endswith("—")


def needed_facts(question: str, answer: str) -> list[Fact]:
    """Checkable facts the question uses, minus anything the answer owns."""
    ans_toks = set(normalize_tokens(answer or ""))
    q = question or ""
    letters = [c for c in q if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.6:
        q = q.title()                                    # ALL-CAPS question: same entities as title case
    facts: list[Fact] = []
    seen = set()

    def add(kind, text, toks):
        key = tuple(toks)                                # a quoted name and the same bare name are one fact
        if toks and key not in seen:
            seen.add(key)
            facts.append(Fact(kind, text, tuple(toks)))

    for m in _QUOTE_RE.finditer(q):
        toks = normalize_tokens(m.group(1))
        if 0 < len(toks) <= 6 and not set(toks) <= ans_toks:
            add("quote", m.group(1), toks)

    for m in _NUM_RE.finditer(q):
        toks = normalize_tokens(m.group(1))
        # Bare integers 0-10 with no unit are overwhelmingly format ("3 words", "Round 2",
        # list markers "1. Ishar Singh"), not facts; measured as the top missing "facts".
        if toks and toks[0].isdigit() and int(toks[0]) <= 10 and not m.group(2):
            continue
        if re.match(r"\s*[.)]\s+\S", q[m.end():]) and len(m.group(1)) <= 2:
            continue                                     # numbered list marker
        if toks and not set(toks) <= ans_toks:
            add("number", m.group(0).strip(), toks[:1])

    for m in _NAME_RE.finditer(q):
        words = m.group(0).split()
        # strip leading openers/titles and trailing openers
        at_start = _sentence_start(q, m.start())
        while words and (words[0].lower() in _OPENERS or words[0].lower() in _TITLES):
            words = words[1:]
            at_start = False                     # the word is no longer sentence-initial
        while words and words[-1].lower() in _OPENERS:
            words = words[:-1]
        if not words:
            continue
        # leading participle at a sentence start ("Located Bangalore") is not part of the name
        if len(words) > 1 and at_start and re.search(r"(?:ed|ing)$", words[0].lower()) \
                and _is_common(words[0].lower()):
            words = words[1:]
        if len(words) == 1:
            w1 = words[0].lower()
            if w1 in _MONTHS or w1 in _MONTH_ABBR:
                # only when the month is part of a date in the question
                if not any(d.start() <= m.start() < d.end() for d in _DATE_RE.finditer(q)):
                    continue
            if at_start and _is_common(w1) and not re.search(r"['’]s$", words[0]):
                continue
            w = re.sub(r"['’]s$", "", words[0].lower())
            if (w in _OPENERS or w.endswith("ly")) or (len(words[0]) < 3 and not words[0].isupper()):
                continue
            # Capital letter at a sentence start carries no entity evidence for common words;
            # the stoplist above is the only defence, so a stoplist miss costs a false "missing".
        toks = [t for t in normalize_tokens(" ".join(words))]
        if not toks or set(toks) <= ans_toks:
            continue
        add("name", re.sub(r"['’]s\b", "", " ".join(words)), toks)
    # nested names: keep only the longest ("Scott" is covered by "Robert Falcon Scott")
    longer = [set(f.tokens) for f in facts if f.kind == "name"]
    return [f for f in facts if f.kind != "name" or not any(set(f.tokens) < o for o in longer)]


def _contiguous(hay: list[str], needle: list[str]) -> bool:
    n = len(needle)
    return any(hay[i:i + n] == needle for i in range(len(hay) - n + 1))


def hook_contains(hook: str, fact: Fact) -> bool:
    """Name rule: contiguous full sequence, or first AND last token both present."""
    hay = normalize_tokens(hook)
    toks = list(fact.tokens)
    if fact.kind == "number":
        return toks[0] in hay
    if fact.kind == "quote":
        return _contiguous(hay, toks)
    if len(toks) == 1:
        return toks[0] in hay
    if _contiguous(hay, toks):
        return True
    return toks[0] in hay and toks[-1] in hay


def check_hook(hook: str, question: str, answer: str) -> Result:
    facts = needed_facts(question, answer)
    reasons = []
    gap = "[GAP" in (hook or "").upper()
    if gap:
        reasons.append("gap_marker")
    missing = [f for f in facts if not hook_contains(hook or "", f)]
    if missing:
        reasons.append("missing_facts")
    coverage = (len(facts) - len(missing)) / len(facts) if facts else 0.0
    if not facts and not gap:
        return Result(False, "unmeasurable", facts, missing, coverage, ["no_extractable_facts"])
    ok = not missing and not gap
    return Result(ok, "pass" if ok else "fail", facts, missing, coverage, reasons)


# -- audit CLI ---------------------------------------------------------------

_ROW = re.compile(r"\[WRITE_QUESTION\] type=(\S+) difficulty=(\S+)\s*\n\s*CONTEXT:\n(.*?)\n\s*ANSWER: (.*)\Z", re.S)


def parse_row(row: dict):
    m = _ROW.match(row["input"])
    return (m.group(1), m.group(2), m.group(3).strip(), m.group(4).strip()) if m else None


def _v2_hooks(db="data/sources.sqlite") -> dict | None:
    try:
        c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            return dict(c.execute("SELECT qid, passage_text FROM hooks_v2"))
        finally:
            c.close()
    except sqlite3.Error:
        return None


def _summarise(label, results, meta, n_unparsed):
    n = len(results)
    st = Counter(r.status for r in results)
    meas = [r for r in results if r.status != "unmeasurable"]
    covs = [r.coverage for r in meas]
    zero = sum(1 for r in meas if r.facts and r.coverage == 0)
    print(f"\n=== hook source: {label} ===")
    if not n:
        print("no rows (table empty or no qids in common)")
        return
    print(f"rows {n}  (unparsed rows skipped: {n_unparsed})")
    print(f"pass {st['pass']}  fail {st['fail']}  unmeasurable {st['unmeasurable']}")
    print(f"[GAP in hook: {sum('gap_marker' in r.reasons for r in results)}")
    if covs:
        under = sum(c < 0.5 for c in covs) / len(covs)
        print(f"median fact coverage {statistics.median(covs):.2f}  (measurable rows {len(meas)})  "
              f"under half {under:.1%}  zero facts present {zero / len(meas):.1%}")
    for idx, name in ((0, "type"), (1, "difficulty")):
        by = {}
        for r, m in zip(results, meta):
            by.setdefault(m[idx], []).append(r.status)
        print(f"pass rate by {name}:")
        for k, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
            print(f"  {k:<14} n={len(v):<5} pass={v.count('pass') / len(v):.1%}")
    miss = Counter(f.kind for r in results for f in r.missing)
    print("missing facts by kind:", dict(miss))
    top = Counter((f.kind, " ".join(f.tokens)) for r in results for f in r.missing)
    print("top missing facts:", top.most_common(10))


def audit_train(path, hooks="old", verbose=False):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    wq = [r for r in rows if r.get("task") == "write_question"]
    parsed = [(r, parse_row(r)) for r in wq]
    unparsed = sum(p is None for _, p in parsed)
    parsed = [(r, p) for r, p in parsed if p]
    v2 = _v2_hooks() if hooks in ("v2", "both") else None
    if hooks in ("v2", "both") and v2 is None:
        print("hooks_v2 table not found in data/sources.sqlite: skipping the v2 column")
    for label in (["old"] if hooks in ("old", "both") else []) + (["v2"] if v2 is not None else []):
        results, meta = [], []
        for r, (typ, diff, hook, ans) in parsed:
            if label == "v2":
                if r["qid"] not in v2:
                    continue
                hook = v2[r["qid"]] or ""
            res = check_hook(hook, r["output"], ans)
            results.append(res)
            meta.append((typ, diff))
            if verbose:
                print(f"qid {r['qid']} {res.status} cov={res.coverage:.2f} "
                      f"missing={[f.text for f in res.missing]} {res.reasons}", flush=True)
        _summarise(label, results, meta, unparsed)


def main():
    p = argparse.ArgumentParser(description="Audit hook completeness over a training set.")
    p.add_argument("--train", default="data/train/train.jsonl")
    p.add_argument("--hooks", choices=["old", "v2", "both"], default="old")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    audit_train(a.train, a.hooks, a.verbose)


if __name__ == "__main__":
    main()
