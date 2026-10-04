"""
tagging.py — Batched LLM concept/theme extraction (the live tagging path).

One local-LLM (qwen3:8b) call per question produces that question's theme tags,
domain, blurb and resolved flag. The tagger SEES the answer, so the theme reflects
both the question framing and the answer. TAG_BATCH_SIZE=1 (one question per call,
temp 0) keeps tagging reproducible run-to-run: greedy tags are conditioned on the
whole prompt, so batch-mates would act as neighbor context and a different batch
would yield different tags for the SAME question. canonicalize_records() then
collapses surface variants (sport/sports, cricket/crickets) via all-MiniLM-L6-v2
cosine at threshold 0.85 plus a synonym override, first-writer-wins.

The original per-entity Wikidata two-layer path is preserved verbatim in
src/llm/tagging_legacy.py (tag_question) for reference; it is NOT in use here —
ingest links the answer QID itself.

Usage:
    from src.llm.tagging import tag_batch, canonicalize_records
    records = tag_batch([("Q text ...", "answer")])
    records = canonicalize_records(records, embedder)
"""

import json
import os
import re
import time
import urllib.request
from typing import Optional

import numpy as np
from dotenv import load_dotenv

load_dotenv()   # repo-root .env → GROQ_API_KEY / GEMINI_API_KEY for the cloud classifier

from config import (
    CONTENT_RATINGS,
    DEFAULT_CONTENT_RATING,
    OLLAMA_URL,
    TAG_MODEL,
    TAG_REGISTRY_PATH,
)
from src.llm.llm_client import LLMError, call_groq, call_zai as zai_chat, parse_json

# ── Controlled domain vocabulary ──────────────────────────────────────────────
# v2: + fiction, television — the v1 checklist had no home for fantasy universes
# and TV series, so the classifier dumped them into mythology (measured: 510
# mythology rows, Thoros of Myr / St Mungo's / Citizen Khan). A closed checklist
# FORCES a wrong answer when the right domain is missing; version bumps re-queue
# every question (domains_version < VOCAB_VERSION) for re-classification.
VOCAB_VERSION = "v2"
DOMAIN_VOCAB = {
    "cricket", "football", "other-sport", "bollywood", "hollywood",
    "music", "literature", "history", "geography", "science",
    "technology", "business-brands", "mythology", "politics", "art",
    "food-drink", "wordplay-language", "current-affairs", "general",
    "fiction", "television",
}

# What each vocab version contained — lets a delta sweep compute exactly which
# shelves a stale question has never been asked about.
_VOCAB_LOG = {
    "v1": frozenset(DOMAIN_VOCAB - {"fiction", "television"}),
    "v2": frozenset(DOMAIN_VOCAB),
}

# Versions whose decisions were DISTORTED by a then-missing domain (fantasy/TV
# were being forced into mythology under v1) — questions stamped with these need
# a full re-classify; a delta sweep would freeze the pollution in place.
FULL_RERUN_FROM = {"v1"}


def vocab_delta(from_version) -> set[str]:
    """Domains added since `from_version` (whole vocab if the version is unknown)."""
    return set(DOMAIN_VOCAB) - _VOCAB_LOG.get(from_version or "", frozenset())


# Aliases for the tag→genre map: an open tag becomes a genre CANDIDATE when its
# MiniLM embedding is close to a genre name or one of these aliases. Entity tags
# ('thoros of myr', 'bangalore') match nothing and fall through to ∅ — that is
# how proper nouns are kept out of the verify calls, no NER needed.
GENRE_ALIASES = {
    "bollywood":         ["hindi cinema", "hindi films", "indian cinema"],
    "hollywood":         ["american movies", "western cinema"],
    "television":        ["tv series", "tv show", "sitcom", "web series", "streaming series"],
    "fiction":           ["fantasy", "novel", "fictional", "comics", "superheroes", "anime"],
    "cricket":           ["ipl", "test match"],
    "football":          ["soccer", "fifa"],
    "other-sport":       ["sports", "olympics", "athletics", "wrestling", "tennis", "hockey"],
    "music":             ["songs", "singer", "classical music", "band"],
    "literature":        ["books", "poetry", "authors", "novels"],
    "history":           ["historical", "ancient", "colonial", "empire"],
    "geography":         ["places", "cities", "countries", "rivers", "maps"],
    "science":           ["physics", "chemistry", "biology", "astronomy", "medicine"],
    "technology":        ["computers", "internet", "software", "gadgets", "engineering"],
    "business-brands":   ["companies", "brands", "advertising", "startups", "economy"],
    "mythology":         ["myths", "epics", "ramayana", "mahabharata", "folklore", "gods"],
    "politics":          ["elections", "government", "parliament", "leaders"],
    "art":               ["painting", "sculpture", "artists", "architecture", "design"],
    "food-drink":        ["cuisine", "restaurants", "dishes", "beverages", "cooking"],
    "wordplay-language": ["etymology", "words", "language", "phrases", "grammar"],
    "current-affairs":   ["news", "recent events"],
    "general":           [],   # never a candidate — it's the fallback, not a genre
}

# 1 question per call (was 10): at temp 0 a question's greedy tags are conditioned on
# the whole prompt, so batch-mates become neighbor context — a different batch yields
# different tags for the SAME question. 1/call removes that drift so tagging is
# reproducible run-to-run (local ollama; the extra calls are cheap).
TAG_BATCH_SIZE = 1

# Tag canonicalization — collapse surface-form variants (sport/sports,
# cricket/crickets) via all-MiniLM-L6-v2 cosine, plus a synonym override for the
# true synonyms cosine still misses (association-football↔football ~0.77).
# Threshold 0.85 sits in the measured empty band (0.752 < t < 0.845): catches
# plural/polysemous short words, keeps football/sport (0.752) separate.
# First-writer-wins: once a cluster's canonical label is chosen it never changes,
# so the same variant maps to the same canonical across every batch.
TAG_CLUSTER_THRESHOLD = 0.85
# Synonym override applied BEFORE clustering. Seed from observed LLM variants;
# grow as the registry reveals real synonym collisions. Surface variants are NOT
# listed here — cosine handles them.
_TAG_SYNONYMS = {
    "soccer": "football",
    "association football": "football",
}

# Legacy heuristic type vocabulary (_question_type). Kept for the existing tag
# record contract; NOT the generator's conditioning label — see TYPE_VOCAB.
QUESTION_TYPES = {"construction", "guided-guess", "wordplay", "visual", "direct"}

# ── Construction-mechanism vocabulary (the generator's conditioning knob) ──────
# DISCOVERED bottom-up, not invented: 200 questions were described free-text by
# the LLM, the descriptions embedded and clustered. A first pass asking for
# specific descriptions produced 107 clusters / 93 singletons — unusable. Asking
# for COARSE families instead produced these 7, covering 88% of the sample with
# no family above 18%, so every type has enough examples to train on.
TYPE_VERSION = "t1"
TYPE_VOCAB = {
    "clue-chain":        "descriptive clues accumulate until one answer fits",
    "name-wordplay":     "the answer is IN the name — acronym, pun, etymology, literal meaning",
    "masked-blank":      "a blank or X marks the answer inside a descriptive passage",
    "origin-story":      "how a thing came to be / got its name / was invented",
    "connect":           "several items are named; the answer is what links them",
    "misleading-frame":  "the surface reading points the wrong way; misdirection is the point",
    "quote-excerpt":     "built around a quotation, review, or excerpt",
    "other":             "none of the above",
}


# ── Batched LLM tag extraction (primary path) ────────────────────────────────────

_TAG_SYS = (
    "You label Indian quiz (funda/trivia) questions so a reader can tell what each is about AND "
    "so questions can be fetched by theme OR by the entities they name. For each numbered Q/A, "
    "produce a 'tags' list mixing TWO kinds of label:\n"
    "1) THEME labels — the field, genre, culture, era or form the question is ABOUT. Tag at TWO "
    "levels (broad category AND sub-genre) and tag every field the question ENGAGES, not only the "
    "answer's: a question naming a composer and an opera gets BOTH 'music' and 'opera' even if the "
    "answer is a play; one naming the Pope or a church gets BOTH 'religion' and 'church'.\n"
    "2) PROPER NOUNS named in the question — people, places, works, brands (e.g. 'mozart', "
    "'bangalore', 'india', 'vienna'). Use the COMMON SHORT form: 'mozart', not 'wolfgang amadeus "
    "mozart'. These let someone fetch every question about Mozart, or set in Bangalore.\n"
    "THEME tags are ONE lowercase word (never hyphen-fused: 'classical' and 'music', never "
    "'classical-music'). PROPER-NOUN tags are the entity's short common NAME, lowercased (may be "
    "more than one word, e.g. 'peaky blinders', 'guru arjan') — the NAME ONLY, never a description "
    "or phrase about it (NOT 'first indian feature film', NOT 'kingsley's play'). Never repeat a "
    "tag. Up to 15 tags total (themes + proper nouns), most salient first. "
    "GOOD: [\"music\",\"opera\",\"classical\",\"salieri\",\"schubert\",\"vienna\"]. "
    "Emit EXACTLY one object per numbered Q/A — never skip a number. For anything you cannot "
    "resolve, set resolved:false, domain:\"general\", and empty blurb/tags. 'domain' MUST be "
    "EXACTLY one of: " + ", ".join(sorted(DOMAIN_VOCAB)) + ". 'blurb' = one short line about what "
    "the answer is. Output ONLY a bare JSON array: "
    "[{\"i\":N,\"domain\":...,\"tags\":[...],\"blurb\":...,\"resolved\":bool}]. No prose, no "
    "fences. /no_think"
)

_WH_WORDS = ("what", "which", "who", "where", "when", "why", "how", "name")


def _ollama_chat(model: str, messages: list[dict], num_predict: int) -> str:
    """Chat call with thinking suppressed at request level (raw HTTP — /no_think in
    completion mode is ignored, so this is required to avoid ~40 reasoning tokens/call)."""
    body = json.dumps({
        "model": model, "stream": False, "think": False, "messages": messages,
        "options": {"temperature": 0.0, "num_predict": num_predict},
    }).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["message"]["content"]


def _quote_bare_domain(s: str) -> str:
    """qwen3:8b emits unquoted 'domain' values (e.g. "domain":science) on 10-Q batches;
    quote a bare word after "domain": so json.loads succeeds. Idempotent on already-quoted
    values; bounded by , or } so blurb text is never touched."""
    return re.sub(r'("domain":\s*)([A-Za-z_][\w\- ]*?)(\s*[,\}])', r'\1"\2"\3', s)


def _parse_tag_items(raw: str) -> list[dict]:
    """LLM may emit a bare array [...], {items:[...]}, or a single object — accept all."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-z]*|```$", "", raw, flags=re.MULTILINE).strip()
    m = re.search(r"(\[.*\]|\{.*\})", raw, re.DOTALL)
    src = _quote_bare_domain(m.group(0) if m else raw)
    obj = json.loads(src)
    if isinstance(obj, dict) and "items" in obj:
        return obj["items"]
    if isinstance(obj, list):
        return obj
    return [obj]


def _canonical_domain(raw) -> str:
    dom = re.sub(r"\s+", "-", str(raw).strip().lower())
    if dom in DOMAIN_VOCAB:
        return dom
    for v in DOMAIN_VOCAB:
        if v in dom or dom in v:
            return v
    return "general"


def _question_type(question: str, domain: str) -> str:
    q = question.lower()
    if any(w in q for w in ("aptly named", "fittingly called", "whose name",
                            "name means", "name meaning")):
        return "wordplay"
    if any(w in q for w in ("identify", "id the", "what is shown", "picture",
                            "poster", "logo", "screenshot")):
        return "visual"
    if domain != "general" and not any(w in q for w in _WH_WORDS):
        return "construction"
    return "guided-guess"


def _record_from_item(question: str, answer: str, item: dict) -> dict:
    """Shape one LLM item into the record contract validate_record/payload expect."""
    domain = _canonical_domain(item.get("domain", "general"))
    tags = [str(t).lower().strip() for t in item.get("tags", []) if t][:15]
    rating = str(item.get("content_rating", DEFAULT_CONTENT_RATING)).strip().lower()
    if rating not in CONTENT_RATINGS:
        rating = DEFAULT_CONTENT_RATING
    return {
        "domain":         domain,
        "subdomain":      "",
        "domains":        [domain],
        "concepts":       tags,
        "tags":           tags,
        "question_type":  _question_type(question, domain),
        "answer_entity":  answer,
        "content_rating": rating,
        "blurb":          str(item.get("blurb", "")).strip(),
        "resolved":       bool(item.get("resolved", True)),
        "vocab_version":  VOCAB_VERSION,
    }


def _empty_record(question: str, answer: str) -> dict:
    rec = _record_from_item(question, answer, {"domain": "general", "tags": [], "resolved": False})
    return rec


def tag_batch(pairs: list[tuple[str, str]], model: str = TAG_MODEL) -> list[dict]:
    """
    Batched LLM tag extraction. One chat call per TAG_BATCH_SIZE questions.

    Args:
        pairs: list of (question, answer).
    Returns:
        list[dict] aligned to input, same shape as the legacy tag_question() (in
        tagging_legacy.py) so validate_record / ingest payload / embedding all keep
        working. 'resolved'=False marks rows the LLM could not place — the
        wiki-fallback layer targets exactly those.
    """
    results: list[Optional[dict]] = [None] * len(pairs)
    for start in range(0, len(pairs), TAG_BATCH_SIZE):
        chunk = pairs[start:start + TAG_BATCH_SIZE]
        lines = ["For each numbered Q/A below emit its object with the matching i. /no_think"]
        for i, (q, a) in enumerate(chunk, 1):
            lines.append(f"--- {i} ---\nQ: {q}\nA: {a}")
        raw = ""
        try:
            raw = _ollama_chat(model, [{"role": "system", "content": _TAG_SYS},
                                       {"role": "user", "content": "\n".join(lines)}],
                               num_predict=200 * len(chunk) + 300)
            items = _parse_tag_items(raw)
        except Exception as e:
            head = raw[:120].replace("\n", " ") if raw else "(no response)"
            print(f"  [tag_batch] row {start+1} batch failed: {type(e).__name__} "
                  f"| raw_len={len(raw)} | head: {head}")
            items = []
        # map by 'i' if every item carries a valid index, else positional
        positional = not all(isinstance(it.get("i"), int) and 1 <= it.get("i") <= len(chunk)
                             for it in items)
        for pos, it in enumerate(items):
            idx = pos if positional else (it.get("i") - 1)
            if 0 <= idx < len(chunk):
                results[start + idx] = _record_from_item(chunk[idx][0], chunk[idx][1], it)

    return [rec if rec is not None else _empty_record(pairs[i][0], pairs[i][1])
            for i, rec in enumerate(results)]


# ── Closed-vocabulary domain checklist (multi-label membership) ────────────────
# Unlike open tag generation (which can silently skip a topic), this is
# classification against the FIXED DOMAIN_VOCAB checklist: every domain gets a
# yes/no decision, so the question_domains membership matrix is complete by
# construction. Multi-label: a Dangal question is bollywood AND other-sport.

_DOMAIN_RULES = (
    "You classify Indian quiz (funda/trivia) questions against a FIXED checklist of "
    "domains. Go through EVERY domain on the checklist and decide yes/no: does this "
    "Q/A GENUINELY engage that domain — through the question's text OR its answer? "
    "Most questions engage 1-2 domains; include one ONLY if it is clearly present, "
    "never because it is merely adjacent. When the question's subject and its answer "
    "come from different fields (e.g. a film about an athlete), include both fields. "
    "'fiction' = fictional universes, characters and works (fantasy, novels, comics); "
    "'television' = TV and web series; 'mythology' = real-world mythic/religious "
    "tradition ONLY — Game of Thrones is fiction, NOT mythology. Include 'general' "
    "ONLY when nothing else fits. Checklist: " + ", ".join(sorted(DOMAIN_VOCAB)) + ". "
    "A domain entry is {\"d\": <domain from the checklist>, \"why\": <the words in "
    "the Q/A that prove it, max 6 words>}; if you cannot quote proof from the Q/A, "
    "the domain does not belong. List domains most central first. "
)

_DOMAIN_SYS = (
    _DOMAIN_RULES +
    "Output ONLY a bare JSON array of domain entries. No prose, no fences. /no_think"
)

_DOMAIN_BATCH_SYS = (
    _DOMAIN_RULES +
    "You will get several numbered Q/A pairs. Emit EXACTLY one object per number — "
    "never skip one. Output ONLY a bare JSON array: "
    "[{\"i\": N, \"domains\": [<domain entries>]}]. No prose, no fences."
)


def _domains_from_labels(labels) -> list[str]:
    """Canonicalize raw label strings against DOMAIN_VOCAB; unknowns (which
    _canonical_domain maps to 'general') are dropped rather than kept as noise."""
    domains = [d for d in (_canonical_domain(x) for x in labels if isinstance(x, str))
               if d != "general"]
    return list(dict.fromkeys(domains)) or ["general"]   # dedupe, keep LLM order


def classify_domains(question: str, answer: str, model: str = TAG_MODEL) -> Optional[list[str]]:
    """One checklist call (local qwen): the subset of DOMAIN_VOCAB this Q/A engages.
    Returns None on LLM/parse failure (caller leaves the row in the work queue)."""
    try:
        raw = _ollama_chat(model, [{"role": "system", "content": _DOMAIN_SYS},
                                   {"role": "user", "content": f"Q: {question}\nA: {answer}"}],
                           num_predict=250)
        m = re.search(r"\[.*\]", raw, re.DOTALL)
        src = (m.group(0) if m else raw).replace('{"{"d":', '{"d":')  # qwen3 stray {" glitch
        items = json.loads(src)
    except Exception as e:
        print(f"  [classify_domains] failed: {type(e).__name__}")
        return None
    return _domains_from_labels([x.get("d") if isinstance(x, dict) else x for x in items])


# The fetch-side classifier is NOT a gate signal, so unlike the frozen guesser /
# reducer it may use a big cloud model: Groq llama-3.3-70b batched (accuracy +
# speed), Gemini flash as fallback when Groq is exhausted. Same checklist, same
# justification contract.
CLASSIFY_MODEL        = "llama-3.3-70b-versatile"
CLASSIFY_GEMINI_MODEL = "gemini-3.1-flash-lite"


def _gemini_classify(user_prompt: str, sys_prompt: str) -> str:
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    resp = client.models.generate_content(
        model=CLASSIFY_GEMINI_MODEL,
        contents=f"{sys_prompt}\n\n{user_prompt}",
        config=types.GenerateContentConfig(temperature=0.0,
                                           response_mime_type="application/json"),
    )
    return (resp.text or "").strip()


def _zai_classify(user_prompt: str, sys_prompt: str) -> str:
    """z.ai glm-4.5-air — the reliable domain-classifier provider (proven working
    where Gemini's token expires and Groq's daily cap trips)."""
    return zai_chat(system=sys_prompt, user=user_prompt, max_tokens=800,
                    temperature=0.0, timeout=120)


def _delta_batch_sys(new_domains: set[str]) -> str:
    """Batch prompt for a DELTA sweep: only the newly added shelves are asked;
    existing decisions are frozen. An empty answer is valid (none apply)."""
    return (
        "You check Indian quiz (funda/trivia) questions against a SHORT checklist of "
        "NEWLY ADDED domains only. For each numbered Q/A decide yes/no for EVERY "
        "listed domain: does the Q/A GENUINELY engage it — through the question's "
        "text OR its answer? Include a domain ONLY with quoted proof from the Q/A; "
        "for most questions NONE of these new domains apply and the correct answer "
        "is an empty list. Checklist: " + ", ".join(sorted(new_domains)) + ". "
        "A domain entry is {\"d\": <domain>, \"why\": <proof words, max 6>}. "
        "Emit EXACTLY one object per numbered Q/A — never skip a number. Output "
        "ONLY a bare JSON array: [{\"i\": N, \"domains\": [<entries or empty>]}]. "
        "No prose, no fences."
    )


def classify_domains_batch(pairs: list[tuple[str, str]], model: str = CLASSIFY_MODEL,
                           max_retries: int = 3,
                           system: str | None = None,
                           allow_empty: bool = False) -> list[Optional[list[str]]]:
    """Checklist-classify a batch of (question, answer) in ONE cloud call.
    Returns a list aligned to `pairs`; None entries failed (stay in work queue).
    With `system`/`allow_empty` (delta sweeps): [] means "none of the new
    domains apply" and is a valid, storable outcome — not mapped to 'general'."""
    lines = [f"--- {i} ---\nQ: {q}\nA: {a}" for i, (q, a) in enumerate(pairs, 1)]
    user = "\n".join(lines)
    sys_prompt = system or _DOMAIN_BATCH_SYS

    def _groq(u, s):
        return call_groq(system=s, user=u, model=model,
                         max_tokens=120 * len(pairs) + 100,
                         temperature=0.0, retries=max_retries)

    # z.ai primary (reliable), Groq then Gemini as fallbacks. Try each until one
    # returns; no process-permanent circuit breaker (that mislabeled transient
    # 429s as dead and stranded everything on an expired Gemini token).
    raw = None
    for provider in (_zai_classify, _groq, _gemini_classify):
        try:
            raw = provider(user, sys_prompt)
            if raw:
                break
        except Exception:                          # try the next provider
            continue
    if raw is None:
        print("  [classify_domains_batch] all providers failed")
        return [None] * len(pairs)

    try:
        items = parse_json(raw)                    # tolerant shared parser
    except LLMError as e:
        print(f"  [classify_domains_batch] {e}")
        return [None] * len(pairs)

    out: list[Optional[list[str]]] = [None] * len(pairs)
    for pos, it in enumerate(items):
        if not isinstance(it, dict):
            continue
        i = it.get("i")
        idx = i - 1 if isinstance(i, int) and 1 <= i <= len(pairs) else pos
        entries = it.get("domains", [])
        labels = [e.get("d") if isinstance(e, dict) else e for e in entries]
        if 0 <= idx < len(pairs):
            if allow_empty:                        # delta sweep: [] is a real answer
                doms = [d for d in (_canonical_domain(x) for x in labels
                                    if isinstance(x, str)) if d != "general"]
                out[idx] = list(dict.fromkeys(doms))
            else:
                out[idx] = _domains_from_labels(labels)
    return out


_TYPE_SYS = (
    "You classify HOW an Indian quiz question hides its answer — the construction "
    "mechanism, never the topic. Go through EVERY type on the checklist and decide "
    "yes/no.\n"
    "IMPORTANT: real fundas usually STACK mechanisms, and the stack is the point. "
    "Report EVERY mechanism the question genuinely uses, most central first — "
    "typically 2, sometimes 3. Only return a single type when the question truly "
    "uses one mechanism alone.\n"
    "Worked example — 'Jack Cover worked at NASA, diverted funds… → Taser (Tom A "
    "Swift's Electric Rifle)' uses THREE: origin-story (how it was invented), "
    "name-wordplay (the acronym), clue-chain (details accumulate).\n"
    "Checklist:\n" + "\n".join(f"  {k} — {v}" for k, v in TYPE_VOCAB.items()) + "\n"
    "Include a type ONLY with proof quoted from the Q/A; if you cannot quote "
    "proof, it does not apply. Use 'other' only when nothing else fits.\n"
    "You will get several numbered Q/A pairs. Emit EXACTLY one object per number. "
    "Output ONLY a bare JSON array: "
    "[{\"i\": N, \"types\": [{\"t\": <type>, \"why\": <proof words, max 6>}]}]. "
    "No prose, no fences."
)


def classify_types_batch(pairs: list[tuple[str, str]]) -> list[Optional[list[str]]]:
    """Label each (question, answer) with its construction mechanism(s), ranked.
    Answer-aware: the mechanism is often invisible without the answer (a review
    naming the wrong actor only reads as misleading-frame once you see it
    resolves to a Bollywood film). Returns a list aligned to `pairs`; None
    entries failed and stay in the work queue."""
    lines = [f"--- {i} ---\nQ: {q[:400]}\nA: {a[:90]}"
             for i, (q, a) in enumerate(pairs, 1)]
    user = "\n".join(lines)
    max_tok = 90 * len(pairs) + 120
    try:
        raw = zai_chat(system=_TYPE_SYS, user=user, max_tokens=max_tok, temperature=0.0)
    except Exception:
        # z.ai content-moderates politically sensitive material and returns HTTP
        # 400 — verified: a question whose answer mentions Tiananmen Square fails
        # on z.ai but succeeds on Groq. One such question poisoned its whole batch
        # of 8. Falling back keeps those questions in the dataset instead of
        # silently dropping them.
        try:
            raw = call_groq(system=_TYPE_SYS, user=user, model=CLASSIFY_MODEL,
                            max_tokens=max_tok, temperature=0.0)
        except Exception as e:
            print(f"  [classify_types_batch] zai+groq failed: {type(e).__name__}")
            return [None] * len(pairs)
    try:
        items = parse_json(raw)
    except LLMError as e:
        print(f"  [classify_types_batch] parse: {str(e)[:70]}")
        return [None] * len(pairs)

    out: list[Optional[list[str]]] = [None] * len(pairs)
    for pos, it in enumerate(items):
        if not isinstance(it, dict):
            continue
        i = it.get("i")
        idx = i - 1 if isinstance(i, int) and 1 <= i <= len(pairs) else pos
        labels = [e.get("t") if isinstance(e, dict) else e for e in it.get("types", [])]
        types = [t for t in (str(x).strip().lower().replace(" ", "-")
                             for x in labels if x) if t in TYPE_VOCAB]
        if 0 <= idx < len(pairs):
            out[idx] = list(dict.fromkeys(types)) or ["other"]
    return out


def classify_domains_delta(pairs: list[tuple[str, str]],
                           new_domains: set[str]) -> list[Optional[list[str]]]:
    """Delta sweep: ask ONLY about `new_domains` for each (question, answer).
    Aligned result per pair: list of engaged new domains ([] = none apply, a
    valid outcome), or None on failure (row stays in the work queue)."""
    return classify_domains_batch(pairs, system=_delta_batch_sys(new_domains),
                                  allow_empty=True)


def _verify_sys(candidates: list[str]) -> str:
    """Prompt for verifying ONE question against its CANDIDATE genres (current
    claims + genre-mapped tags). Confirms or rejects each; [] is valid."""
    return (
        "You verify which candidate genres an Indian quiz (funda/trivia) question "
        "truly belongs to. For the given Q/A decide yes/no for EVERY candidate: "
        "does the Q/A GENUINELY engage it — through the question's text OR its "
        "answer? Reject candidates that are merely adjacent (a fantasy-series "
        "question is fiction, NOT mythology; mythology means real-world "
        "myth/epic tradition). Keep a genre ONLY with quoted proof from the Q/A; "
        "rejecting all candidates is a valid answer. Candidates: "
        + ", ".join(candidates) + ". Output ONLY a bare JSON array of the "
        "confirmed genres as {\"d\": <genre>, \"why\": <proof words, max 6>}, "
        "most central first. No prose, no fences."
    )


def verify_domains(question: str, answer: str,
                   candidates: list[str]) -> Optional[list[str]]:
    """One focused call: verify a single question against its candidate genres.
    Returns the confirmed subset in order ([] = none), or None on failure."""
    return classify_domains_batch([(question, answer)],
                                  system=_verify_sys(candidates),
                                  allow_empty=True)[0]


def _load_tag_registry() -> dict[str, list[str]]:
    """{canonical: [variants]}. Fresh dict if missing/corrupt."""
    try:
        return json.loads(TAG_REGISTRY_PATH.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_tag_registry(registry: dict[str, list[str]]) -> None:
    TAG_REGISTRY_PATH.write_text(json.dumps(registry, indent=2, sort_keys=True))


def canonicalize_records(records: list[dict], embedder) -> list[dict]:
    """
    Rewrite each record's tags (and concepts — same list in the batched path) to
    canonical forms, in place.

    Loads tag_registry.json, extends it with any new variants/clusters found in
    this batch, and saves once. Vectors are unit-normalized so cosine = dot.
    Monotonic by construction: an existing canonical label is never relabeled,
    so the same variant resolves identically across batches.
    """
    if embedder is None:
        return records

    registry = _load_tag_registry()
    variant_to_canonical: dict[str, str] = {
        v: c for c, variants in registry.items() for v in (variants + [c])
    }
    # Embed each canonical label once for cosine comparison; new clusters extend.
    canonical_vecs: dict[str, object] = {
        c: embedder.encode(c, normalize_embeddings=True) for c in registry
    }

    for rec in records:
        canonicalized: list[str] = []
        for tag in (rec.get("tags") or []):
            tag = _TAG_SYNONYMS.get(str(tag).lower().strip(), str(tag).lower().strip())
            if not tag:
                continue
            if tag in variant_to_canonical:
                canon = variant_to_canonical[tag]
            else:
                vec = embedder.encode(tag, normalize_embeddings=True)
                best_c, best_sim = None, -1.0
                for c, cv in canonical_vecs.items():
                    sim = float(np.dot(vec, cv))
                    if sim > best_sim:
                        best_sim, best_c = sim, c
                if best_c is not None and best_sim >= TAG_CLUSTER_THRESHOLD:
                    canon = best_c
                    registry[canon].append(tag)         # merge into existing cluster
                else:
                    canon = tag                          # new cluster — frozen here
                    registry[canon] = [canon]
                    canonical_vecs[canon] = vec
                variant_to_canonical[tag] = canon
            if canon not in canonicalized:
                canonicalized.append(canon)
        rec["tags"] = canonicalized
        rec["concepts"] = canonicalized

    _save_tag_registry(registry)
    return records


# ── CLI smoke-test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    question = sys.argv[1] if len(sys.argv) > 1 else \
        "What very aptly named car was the first 4WD rally car, winning four WRC titles?"
    answer = sys.argv[2] if len(sys.argv) > 2 else "Audi Quattro"

    records = tag_batch([(question, answer)])
    print(json.dumps(records[0], indent=2))
