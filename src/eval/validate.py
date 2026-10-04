"""
validate.py — Post-extraction validation layer (§4.6).

Entity-linking fails silently and poisons the bank.
This module flags bad records with review_flag=True.
It NEVER drops records — every question enters the bank, flagged or not.

Checks:
    1. Wrong-sense link — entity domain contradicts other entities in question
    2. Domain off-vocab — hard reject, force to "general"
    3. Count bounds — 1 <= domains <= 3, len(tags) <= 10
    4. Answer-link failure — answer didn't canonicalize (corrupts both AR and theme)
    5. Empty extraction — zero entities AND no domain found

Usage:
    from src.eval.validate import validate_record
    record, flags = validate_record(record)
"""

from src.llm.tagging import DOMAIN_VOCAB

# ── Domain contradiction detection ────────────────────────────────────────────
# Pairs that are suspicious if they co-occur (first domain is the suspect sense)
_CONTRADICTION_PAIRS: set[frozenset] = {
    frozenset({"science", "music"}),
    frozenset({"geography", "music"}),
    frozenset({"science", "bollywood"}),
    frozenset({"geography", "bollywood"}),
    frozenset({"mythology", "technology"}),
}


def validate_record(record: dict) -> tuple[dict, list[str]]:
    """
    Validate a tagged record. Returns (record_with_flags, list_of_flag_reasons).

    Modifies record in-place:
        review_flag: bool
        validation_notes: list of strings describing issues found
    """
    flags: list[str] = []

    answer_qid  = record.get("answer_wikidata_id", "")
    domains     = record.get("domains", [])
    tags        = record.get("tags", [])
    domain      = record.get("domain", "")

    # ── Check 1: Answer-link failure ─────────────────────────────────────────
    if not answer_qid:
        flags.append("answer_link_failed: answer entity did not canonicalize — AR and theme unreliable")

    # ── Check 2: Off-vocab domains ────────────────────────────────────────────
    cleaned_domains = []
    for d in domains:
        if d not in DOMAIN_VOCAB:
            flags.append(f"domain_off_vocab: '{d}' not in controlled vocab — replaced with 'general'")
            cleaned_domains.append("general")
        else:
            cleaned_domains.append(d)

    record["domains"] = cleaned_domains
    if cleaned_domains:
        record["domain"] = cleaned_domains[0]
    if len(cleaned_domains) > 1:
        record["subdomain"] = cleaned_domains[1]

    # ── Check 3: Count bounds ────────────────────────────────────────────────
    if not (1 <= len(cleaned_domains) <= 3):
        flags.append(f"domain_count_oob: {len(cleaned_domains)} domains (must be 1–3)")

    if len(tags) > 10:
        flags.append(f"tag_count_oob: {len(tags)} tags (must be ≤10) — truncating")
        record["tags"] = tags[:10]

    # ── Check 4: Domain contradiction (wrong-sense link heuristic) ───────────
    domain_set = set(cleaned_domains)
    for pair in _CONTRADICTION_PAIRS:
        if pair.issubset(domain_set):
            flags.append(
                f"domain_contradiction: {sorted(pair)} co-occur — possible wrong-sense entity link"
            )

    # ── Check 5: Empty extraction ────────────────────────────────────────────
    if not tags and (not cleaned_domains or cleaned_domains == ["general"]):
        flags.append("empty_extraction: no entities linked and no specific domain found")
        record["domain"] = "general"

    # ── Apply review_flag ────────────────────────────────────────────────────
    record["review_flag"]       = bool(flags) or record.get("review_flag", False)
    record["validation_notes"]  = flags

    return record, flags


def validate_batch(records: list[dict]) -> list[dict]:
    """Validate a list of records. Returns all records with review_flag set."""
    result = []
    flagged = 0
    for rec in records:
        rec, flags = validate_record(rec)
        if flags:
            flagged += 1
        result.append(rec)
    print(f"Validation: {len(result)} records, {flagged} flagged for review")
    return result


# ── CLI smoke-test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json

    test_cases = [
        # Good record
        {
            "answer_wikidata_id": "Q47900",
            "domains": ["music"],
            "tags": ["Q47900", "Q15"],
            "domain": "music",
            "subdomain": "",
        },
        # Answer link failed
        {
            "answer_wikidata_id": "",
            "domains": ["cricket"],
            "tags": [],
            "domain": "cricket",
            "subdomain": "",
        },
        # Off-vocab domain
        {
            "answer_wikidata_id": "Q123",
            "domains": ["the beautiful game"],
            "tags": ["Q123"],
            "domain": "the beautiful game",
            "subdomain": "",
        },
        # Too many tags
        {
            "answer_wikidata_id": "Q456",
            "domains": ["history"],
            "tags": [f"Q{i}" for i in range(15)],
            "domain": "history",
            "subdomain": "",
        },
        # Invalid content_rating
        {
            "answer_wikidata_id": "Q789",
            "domains": ["art"],
            "tags": ["Q789"],
            "domain": "art",
            "subdomain": "",
            "content_rating": "explicit",
        },
    ]

    for i, rec in enumerate(test_cases):
        rec, flags = validate_record(rec)
        print(f"\n[{i+1}] review_flag={rec['review_flag']}")
        for f in flags:
            print(f"     ⚠ {f}")
