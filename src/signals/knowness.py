"""
knowness.py — AR (Answer Recognizability) bucket 1–5 from Wikipedia pageviews.

Uses kb_cache for all lookups. AR = max(AR_en, AR_in) where AR_in = max(hi, ta).

Bucket thresholds (monthly avg pageviews):
    5: >= 500,000   (global icon — Beatles, Messi, India)
    4: >= 50,000    (widely known — Vogue, Quattro, Titanic)
    3: >= 10,000    (moderately known)
    2: >= 1,000     (niche but findable)
    1: < 1,000      (obscure)

Usage:
    from src.signals.knowness import get_ar, get_ar_both
    ar_en, ar_in, ar = get_ar_both(wikidata_id, kb)
"""

from src.signals.kb_cache import KBCache

from config import AR_THRESHOLDS as _THRESHOLDS   # frozen pageview→bucket map (5..1)


def _views_to_bucket(views: int) -> int:
    for threshold, bucket in _THRESHOLDS:
        if views >= threshold:
            return bucket
    return 1


def get_ar(wikidata_id: str, lang: str, kb: KBCache) -> int:
    """AR bucket 1–5 for a single language."""
    if not wikidata_id:
        return 1
    views = kb.get_pageviews(wikidata_id)
    return _views_to_bucket(views.get(lang, 0))


def get_ar_both(wikidata_id: str, kb: KBCache) -> tuple[int, int, int]:
    """
    Returns (AR_en, AR_in, AR) where:
        AR_en = bucket for English Wikipedia
        AR_in = max(bucket for Hindi, bucket for Tamil)
        AR    = max(AR_en, AR_in)
    """
    if not wikidata_id:
        return 1, 1, 1

    views = kb.get_pageviews(wikidata_id)
    ar_en = _views_to_bucket(views.get("en", 0))
    ar_hi = _views_to_bucket(views.get("hi", 0))
    ar_ta = _views_to_bucket(views.get("ta", 0))
    ar_in = max(ar_hi, ar_ta)
    ar    = max(ar_en, ar_in)
    return ar_en, ar_in, ar


# ── CLI smoke-test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    surface = sys.argv[1] if len(sys.argv) > 1 else "Vogue (magazine)"

    with KBCache() as kb:
        qid = kb.link(surface)
        print(f"Surface : {surface}")
        print(f"QID     : {qid}")
        if qid:
            views = kb.get_pageviews(qid)
            ar_en, ar_in, ar = get_ar_both(qid, kb)
            print(f"Views   : {views}")
            print(f"AR_en={ar_en}  AR_in={ar_in}  AR={ar}")
