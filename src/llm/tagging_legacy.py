"""
tagging_legacy.py — Original two-layer Wikidata tagging (PRESERVED, NOT in use).

This is the PRE-batch tagging path, kept verbatim for reference. The live tagger
(src.llm.tagging.tag_batch) replaced it: it does one batched local-LLM call per
question instead of a per-entity Wikidata fan-out (link → fetch properties → walk
KB classes → constrained-LLM fallback). ingest.py never calls anything here and
nothing imports tag_question from production code.

Kept (not deleted) so the older "Tags are Wikidata QIDs" design history noted in
CLAUDE.md still traces to real code, and so the path can be revived intact if
Wikidata-grounded QID tags are ever wanted again. It still imports the
shared DOMAIN_VOCAB / VOCAB_VERSION / TAG_MODEL so it tracks the live vocab.

Usage (if revived):
    from src.llm.tagging_legacy import tag_question
    with KBCache() as kb:
        result = tag_question("What very aptly named car was the first 4WD rally car?",
                              "Audi Quattro", kb)
"""

import re
from typing import Optional

import ollama

from config import TAG_MODEL
from src.signals.kb_cache import KBCache
from src.llm.tagging import DOMAIN_VOCAB, VOCAB_VERSION

# Wikidata property IDs
P_INSTANCE_OF  = "P31"
P_SUBCLASS_OF  = "P279"
P_OCCUPATION   = "P106"
P_SPORT        = "P641"

# KB class → domain mapping (QIDs of common Wikidata classes)
_KB_CLASS_TO_DOMAIN: dict[str, str] = {
    # Sports
    "Q5": "general",              # human — too broad, let occupation decide
    "Q847017": "other-sport",     # sports club
    "Q2736": "football",          # association football
    "Q5371": "cricket",           # cricket
    "Q5372": "cricket",
    "Q5371781": "cricket",
    "Q11463": "other-sport",      # swimming
    "Q11299": "other-sport",      # athletics
    "Q36908": "other-sport",      # tennis
    "Q5386": "other-sport",       # basketball
    "Q11339": "other-sport",      # motorsport / rally
    "Q66705513": "other-sport",
    # Occupations → domains
    "Q33999": "bollywood",        # actor (broad; refined below)
    "Q10800557": "bollywood",     # film actor
    "Q2526255": "bollywood",      # film director
    "Q488205": "music",           # singer-songwriter
    "Q177220": "music",           # singer
    "Q36834": "music",            # composer
    "Q639669": "music",           # musician
    "Q13382533": "bollywood",     # Bollywood actor — specific
    "Q3282637": "bollywood",      # film producer
    # Content
    "Q11424": "hollywood",        # film
    "Q24856": "hollywood",        # film series
    "Q15416": "hollywood",        # TV series
    "Q134307": "music",           # music album
    "Q482994": "music",           # album
    "Q7725634": "literature",     # literary work
    "Q571": "literature",         # book
    "Q55915575": "literature",
    # Geography/places
    "Q6256": "geography",         # country
    "Q515": "geography",          # city
    "Q23442": "geography",        # island
    "Q8502": "geography",         # mountain
    "Q4022": "geography",         # river
    "Q34221": "geography",        # state/province
    # Science/tech
    "Q11173": "science",          # chemical compound
    "Q7187": "science",           # gene
    "Q12136": "science",          # disease
    "Q35120": "science",          # entity (fallback)
    "Q811979": "technology",      # architectural structure
    "Q15089": "technology",       # technology
    # Business/brands
    "Q4830453": "business-brands",  # business
    "Q783794": "business-brands",   # company
    "Q431289": "business-brands",   # brand
    # History/politics
    "Q8436": "history",           # war
    "Q7209777": "history",        # political party (historical)
    "Q7278": "politics",          # political party
    "Q82955": "politics",         # politician
    # Mythology/religion
    "Q11266439": "mythology",     # mythological figure
    "Q12827256": "mythology",
}

# Occupation QIDs that indicate Bollywood specifically (Indian context)
_BOLLYWOOD_INDICATOR_WORDS = {"bollywood", "hindi film", "indian film", "indian cinema"}


def _qid_to_domain(qid: str, label: str, kb: KBCache) -> Optional[str]:
    """Walk KB properties for a QID and return the best matching domain."""
    props = kb.get_properties(qid)
    if not props:
        return None

    all_class_qids = (
        props.get(P_INSTANCE_OF, []) +
        props.get(P_SUBCLASS_OF, []) +
        props.get(P_OCCUPATION,  []) +
        props.get(P_SPORT,       [])
    )

    for class_qid in all_class_qids:
        domain = _KB_CLASS_TO_DOMAIN.get(class_qid)
        if domain and domain != "general":
            # Refine actor → bollywood vs hollywood by label heuristics
            if domain in ("bollywood", "hollywood"):
                label_lower = label.lower()
                if any(w in label_lower for w in _BOLLYWOOD_INDICATOR_WORDS):
                    return "bollywood"
            return domain

    return None


def _llm_classify_domain(question: str, answer: str, model: str = TAG_MODEL) -> str:
    """
    Constrained LLM fallback: classify into the closed domain vocab only.
    Used when no linkable entity carries the domain.
    """
    vocab_list = ", ".join(sorted(DOMAIN_VOCAB))
    prompt = (
        f"Classify this quiz question into exactly one domain from this list:\n"
        f"{vocab_list}\n\n"
        f"Question: {question}\n"
        f"Answer: {answer}\n\n"
        f"Reply with ONLY the domain name from the list above. No explanation."
    )

    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt + " /no_think"}],
            options={"temperature": 0.0, "num_predict": 10},
        )
        raw = response.message.content or ""
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip().lower()

        # Match against vocab
        for domain in DOMAIN_VOCAB:
            if domain in raw:
                return domain
    except Exception:
        pass

    return "general"


def _extract_entities_from_text(text: str) -> list[str]:
    """
    Simple heuristic entity extraction: capitalized multi-word spans and quoted phrases.
    Returns candidate surface forms to attempt linking.
    """
    candidates = set()

    # Quoted phrases
    for m in re.finditer(r'"([^"]+)"', text):
        candidates.add(m.group(1).strip())

    # Capitalized runs (2+ words, skip sentence starts naively)
    for m in re.finditer(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', text):
        candidates.add(m.group(1).strip())

    # Single capitalized words (likely proper nouns, skip common words)
    _SKIP = {"The", "A", "An", "In", "On", "At", "Of", "For", "And", "But",
             "Or", "To", "With", "From", "That", "This", "Which", "What",
             "Who", "How", "When", "Where", "Why", "Is", "Was", "Are", "Were"}
    for m in re.finditer(r'\b([A-Z][a-zA-Z]{2,})\b', text):
        word = m.group(1)
        if word not in _SKIP:
            candidates.add(word)

    return list(candidates)


def tag_question(
    question: str,
    answer: str,
    kb: KBCache,
    model: str = TAG_MODEL,
) -> dict:
    """
    Full two-layer tagging for one question.

    Returns:
        domain:           str  — primary domain (controlled vocab)
        subdomain:        str  — secondary domain or ""
        domains:          list — 1-3 domains
        concepts:         list — free-form texture tags
        tags:             list — Wikidata QIDs, ranked, ≤10
        question_type:    str  — construction|guided-guess|wordplay|visual|direct
        answer_entity:    str  — canonical answer surface form
        answer_wikidata_id: str — QID of answer entity (or "")
        vocab_version:    str
    """
    # ── Layer 1: entity extraction + linking ─────────────────────────────────

    # Answer entity is the primary anchor — link it first
    answer_qid  = kb.link(answer) or ""
    answer_label = answer

    # Extract candidates from question + answer text
    q_candidates = _extract_entities_from_text(question)
    a_candidates = _extract_entities_from_text(answer)
    all_candidates = list(dict.fromkeys([answer] + a_candidates + q_candidates))

    # Link all candidates (uses cache; batched internally)
    linked: list[tuple[str, str, dict]] = []  # (surface, qid, props)

    for surface in all_candidates:
        qid = kb.link(surface)
        if qid:
            props = kb.get_properties(qid)
            label = kb.get_label(qid)
            linked.append((surface, qid, props, label))

    # ── Layer 2: derive domains from KB properties ────────────────────────────

    domains_found: list[str] = []
    tags: list[str] = []

    # Answer entity gets highest priority
    answer_domain = None
    if answer_qid:
        answer_label_kb = kb.get_label(answer_qid)
        answer_domain = _qid_to_domain(answer_qid, answer_label_kb, kb)
        tags.append(answer_qid)
        if answer_domain and answer_domain not in domains_found:
            domains_found.append(answer_domain)

    # Question entities ranked by pageviews (more notable → higher priority)
    q_linked_with_views = []
    for surface, qid, props, label in linked:
        if qid == answer_qid:
            continue
        views = kb.get_pageviews(qid)
        en_views = views.get("en", 0)
        q_linked_with_views.append((en_views, qid, label, props))

    q_linked_with_views.sort(reverse=True)

    for _, qid, label, props in q_linked_with_views:
        domain = _qid_to_domain(qid, label, kb)
        if domain and domain not in domains_found and len(domains_found) < 3:
            domains_found.append(domain)
        if qid not in tags:
            tags.append(qid)

    # Fallback: constrained LLM if no domain found
    if not domains_found:
        fallback_domain = _llm_classify_domain(question, answer, model)
        domains_found.append(fallback_domain)

    # ── Enforce caps in code ──────────────────────────────────────────────────
    domains_found = domains_found[:3]
    tags = tags[:10]  # hard cap — never trust LLM to count

    primary_domain   = domains_found[0] if domains_found else "general"
    secondary_domain = domains_found[1] if len(domains_found) > 1 else ""

    # ── Question type heuristic ───────────────────────────────────────────────
    q_lower = question.lower()
    if any(w in q_lower for w in ("aptly named", "fittingly called", "whose name", "name means", "name meaning")):
        question_type = "wordplay"
    elif any(w in q_lower for w in ("identify", "id the", "what is shown", "picture")):
        question_type = "visual"
    elif answer_domain and answer_qid and not any(
        w in q_lower for w in ("what", "which", "who", "where", "when")
    ):
        question_type = "construction"
    else:
        question_type = "guided-guess"

    # ── Concepts (free-form texture) ──────────────────────────────────────────
    concepts = [kb.get_label(qid) for qid in tags if qid != answer_qid][:5]

    return {
        "domain":             primary_domain,
        "subdomain":          secondary_domain,
        "domains":            domains_found,
        "concepts":           concepts,
        "tags":               tags,
        "question_type":      question_type,
        "answer_entity":      answer_label,
        "answer_wikidata_id": answer_qid,
        "vocab_version":      VOCAB_VERSION,
    }


# ── CLI smoke-test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json, sys
    question = sys.argv[1] if len(sys.argv) > 1 else \
        "What very aptly named car was the first 4WD rally car, winning four WRC titles?"
    answer   = sys.argv[2] if len(sys.argv) > 2 else "Audi Quattro"

    with KBCache() as kb:
        result = tag_question(question, answer, kb)
        print(json.dumps(result, indent=2))
