"""
kb_cache.py — Wikidata entity linking, property traversal, Wikipedia pageviews.

Shared by tagging.py (domain derivation) and knowness.py (AR buckets).
All KB/pageview lookups go through this module — nothing calls Wikidata/Wikipedia directly.

Architecture:
    - SQLite cache keyed by Wikidata ID (entities never expire — KB facts are stable)
    - Pageview cache keyed by (wikidata_id, lang, year_month) with 30-day TTL
    - Wikidata wbgetentities: batched 50 IDs/call
    - MediaWiki search: surface form → canonical title → Wikidata ID
    - Wikipedia pageviews API: batched multi-title calls

Usage:
    from src.signals.kb_cache import KBCache
    kb = KBCache()                          # opens/creates fundaquiz_kb.sqlite
    eid = kb.link("Lionel Messi")           # → "Q615"
    props = kb.get_properties("Q615")       # → {instance_of: [...], occupation: [...], ...}
    views = kb.get_pageviews("Q615")        # → {en: 1234567, hi: 89012, ta: 3456}
"""

import json
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import requests

# ── Config (frozen values from config.py; tuning constants stay local) ────────
from config import (
    KB_DB_PATH as DB_PATH,
    WIKIDATA_API,
    WIKIPEDIA_API,
    PAGEVIEW_API,
)
BATCH_SIZE      = 50          # wbgetentities max per call
REQUEST_TIMEOUT = 15
REQUEST_DELAY   = 0.5         # seconds between API calls (Wikidata rate limiting)
PAGEVIEW_MONTHS = 3           # average over last N months
PAGEVIEW_TTL    = 30          # days before re-fetching pageviews (when caching is on)
# Pageview caching is OFF: recognizability drifts with real-world attention, and
# a failed fetch cached as 0 is indistinguishable from a real reading — it pins a
# well-known answer at AR=1 for the whole TTL. Entity/sitelink caching stays ON
# (those are stable KB facts). Revisit once AR's role in the gate/generator is settled.
PAGEVIEW_CACHE_ENABLED = False

HEADERS = {"User-Agent": "FundaQuizBot/1.0 (fundaquiz research project)"}

# Wikidata property IDs we care about
PROP_INSTANCE_OF   = "P31"
PROP_SUBCLASS_OF   = "P279"
PROP_OCCUPATION    = "P106"
PROP_SPORT         = "P641"
PROP_COUNTRY       = "P17"
PROP_PART_OF       = "P361"

PROPERTIES_TO_FETCH = [
    PROP_INSTANCE_OF, PROP_SUBCLASS_OF, PROP_OCCUPATION,
    PROP_SPORT, PROP_COUNTRY, PROP_PART_OF,
]

# ── Answer-string cleaning (quiz answers are prose, not entity names) ─────────
import re as _re

# "X - Foo", "X: Foo", "1. Foo" — slot labels quiz decks prefix answers with
_SLOT_PREFIX = _re.compile(r"^\s*(?:[A-Z]\s*[-–:.)]|\d+\s*[-–:.)])\s*")
# trailing gloss: "Raja Harishchandra, first indian feature film"
_TRAILING_GLOSS = _re.compile(
    r",\s*(?:the\s+|a\s+|an\s+)?(?:first|second|last|only|also|which|who|where|"
    r"what|it|he|she|they|his|her|its|their)\b.*$", _re.I)


def _clean_answer(answer: str) -> str:
    """Reduce a quiz answer to its most likely entity name for lookup.
    Conservative: strips slot labels, parentheticals and descriptive tails, then
    takes the first comma-separated entity of a multi-answer string."""
    if not answer:
        return ""
    text = _SLOT_PREFIX.sub("", answer.strip())
    text = _re.sub(r"\s*\([^)]*\)", "", text)          # drop parentheticals
    text = _TRAILING_GLOSS.sub("", text)
    # multi-answer ("Teppan, Benjarong, Ente Keralam") → first entity
    first = text.split(",")[0].strip()
    # a very short fragment is a worse query than the whole string
    return (first if len(first) >= 3 else text.strip()).strip(" .;:-–")


def _title_matches(surface: str, title: str, min_overlap: float = 0.5) -> bool:
    """Guard against fuzzy search returning a plausible-but-wrong article.
    Requires the title to share enough significant tokens with the query."""
    def toks(s):
        return {w for w in _re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 2}
    q, t = toks(surface), toks(title)
    if not q or not t:
        return False
    return len(q & t) / len(q) >= min_overlap


class KBCache:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)   # sqlite won't create dirs
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._setup_schema()

    def _setup_schema(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS entities (
                wikidata_id   TEXT PRIMARY KEY,
                label         TEXT,
                description   TEXT,
                properties    TEXT,   -- JSON: {P31: ["Q5", ...], P106: [...], ...}
                aliases       TEXT,   -- JSON list
                sitelinks     TEXT,   -- JSON: {"en": "Vogue (magazine)", "hi": "...", ...}
                cached_at     TEXT
            );

            CREATE TABLE IF NOT EXISTS surface_links (
                surface       TEXT PRIMARY KEY,   -- lowercased surface form
                wikidata_id   TEXT,               -- null = known miss
                confidence    REAL DEFAULT 1.0,
                cached_at     TEXT
            );

            CREATE TABLE IF NOT EXISTS pageviews (
                wikidata_id   TEXT,
                lang          TEXT,
                avg_monthly   INTEGER,
                cached_at     TEXT,
                PRIMARY KEY (wikidata_id, lang)
            );
        """)
        self._conn.commit()

    # ── Surface form → Wikidata ID ────────────────────────────────────────────

    def link(self, surface: str, lang: str = "en") -> Optional[str]:
        """
        Map a surface form to its Wikidata ID.
        Returns QID string or None if not found.

        Three stages, cheapest first:
          1. Wikidata exact search on the raw surface (fast path, unchanged)
          2. Same, on a CLEANED surface — quiz answers are prose, not entity
             names ("Raja Harishchandra, first indian feature film")
          3. Wikipedia full-text search, which is fuzzy where Wikidata is exact,
             and returns the QID via pageprops in the same lookup
        Stage 2+3 exist because ~85% of real answers failed stage 1, and a failed
        link silently becomes AR=1 — indistinguishable from a genuinely obscure
        answer, and mathematically locked out of the funda bank (FS <= 2.24).
        """
        key = surface.lower().strip()

        # Check cache — only treat as a hit if we have a real QID (not a failed lookup)
        row = self._conn.execute(
            "SELECT wikidata_id FROM surface_links WHERE surface = ? AND wikidata_id IS NOT NULL",
            (key,)
        ).fetchone()
        if row is not None:
            return row["wikidata_id"]

        # 1. MediaWiki wbsearchentities on the raw surface
        qid = self._search_wikidata(surface, lang)

        # 2. retry on the cleaned answer string
        if not qid:
            cleaned = _clean_answer(surface)
            if cleaned and cleaned.lower() != surface.lower().strip():
                qid = self._search_wikidata(cleaned, lang)

        # 3. Wikipedia full-text search (fuzzy) → title + QID
        if not qid:
            qid = self._search_wikipedia(_clean_answer(surface) or surface, lang)

        if qid:
            # Only cache successful links — failures get retried next call
            self._conn.execute(
                "INSERT OR REPLACE INTO surface_links (surface, wikidata_id, cached_at) VALUES (?,?,?)",
                (key, qid, datetime.utcnow().isoformat()),
            )
            self._conn.commit()
        time.sleep(REQUEST_DELAY)
        return qid

    def link_batch(self, surfaces: list[str], lang: str = "en") -> dict[str, Optional[str]]:
        """Link multiple surface forms. Returns {surface: qid_or_None}."""
        result = {}
        for surface in surfaces:
            result[surface] = self.link(surface, lang)
        return result

    def _search_wikipedia(self, surface: str, lang: str = "en") -> Optional[str]:
        """Wikipedia full-text search → the article's Wikidata QID.

        Wikipedia's search is FUZZY where wbsearchentities is exact, so it
        resolves the messy answer strings quiz decks contain. Guarded by a
        token-overlap check: fuzzy search will happily return a plausible but
        wrong article for a person with no page ("T.P. Issar" -> "Vidhana
        Soudha"), and a wrong QID is worse than no QID.
        """
        try:
            resp = requests.get(
                f"https://{lang}.wikipedia.org/w/api.php",
                params={"action": "query", "list": "search", "srsearch": surface,
                        "srlimit": 1, "format": "json"},
                headers=HEADERS, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            hits = resp.json().get("query", {}).get("search", [])
            if not hits:
                return None
            title = hits[0]["title"]
            if not _title_matches(surface, title):
                return None
            time.sleep(REQUEST_DELAY)
            # title → QID (pageprops.wikibase_item)
            resp = requests.get(
                f"https://{lang}.wikipedia.org/w/api.php",
                params={"action": "query", "prop": "pageprops", "titles": title,
                        "format": "json"},
                headers=HEADERS, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            page = next(iter(pages.values()), {})
            return page.get("pageprops", {}).get("wikibase_item")
        except Exception:
            return None

    def _search_wikidata(self, surface: str, lang: str) -> Optional[str]:
        # Try multiple surface variants: original, Title Case, UPPER first letter
        variants = dict.fromkeys([surface, surface.title(), surface.capitalize()])
        for variant in variants:
            try:
                resp = requests.get(
                    WIKIDATA_API,
                    params={
                        "action": "wbsearchentities",
                        "search": variant,
                        "language": lang,
                        "format": "json",
                        "limit": 1,
                    },
                    headers=HEADERS,
                    timeout=REQUEST_TIMEOUT,
                )
                resp.raise_for_status()
                data = resp.json()
                results = data.get("search", [])
                if results:
                    return results[0]["id"]
                time.sleep(REQUEST_DELAY)
            except Exception:
                pass
        return None

    # ── Wikidata properties ───────────────────────────────────────────────────

    def get_properties(self, wikidata_id: str) -> dict[str, list[str]]:
        """
        Return property dict for a Wikidata entity.
        Keys: P31, P279, P106, P641, P17, P361
        Values: list of QIDs
        """
        row = self._conn.execute(
            "SELECT properties FROM entities WHERE wikidata_id = ?", (wikidata_id,)
        ).fetchone()
        if row and row["properties"]:
            return json.loads(row["properties"])

        # Fetch from Wikidata
        props = self._fetch_properties([wikidata_id])
        return props.get(wikidata_id, {})

    def get_properties_batch(self, wikidata_ids: list[str]) -> dict[str, dict]:
        """Fetch properties for multiple IDs, batched 50/call."""
        result = {}
        missing = []

        for qid in wikidata_ids:
            row = self._conn.execute(
                "SELECT properties FROM entities WHERE wikidata_id = ?", (qid,)
            ).fetchone()
            if row and row["properties"]:
                result[qid] = json.loads(row["properties"])
            else:
                missing.append(qid)

        # Batch-fetch missing
        for i in range(0, len(missing), BATCH_SIZE):
            batch = missing[i:i + BATCH_SIZE]
            fetched = self._fetch_properties(batch)
            result.update(fetched)
            time.sleep(REQUEST_DELAY)

        return result

    def _fetch_properties(self, qids: list[str]) -> dict[str, dict]:
        """Call wbgetentities for a batch of QIDs, cache results."""
        if not qids:
            return {}

        try:
            resp = requests.get(
                WIKIDATA_API,
                params={
                    "action": "wbgetentities",
                    "ids": "|".join(qids),
                    "props": "claims|labels|descriptions|aliases|sitelinks",
                    "languages": "en",
                    "format": "json",
                },
                headers=HEADERS,
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception:
            return {}

        result = {}
        for qid, entity in data.get("entities", {}).items():
            if "missing" in entity:
                result[qid] = {}
                continue

            claims = entity.get("claims", {})
            props = {}
            for pid in PROPERTIES_TO_FETCH:
                vals = []
                for claim in claims.get(pid, []):
                    snak = claim.get("mainsnak", {})
                    if snak.get("snaktype") == "value":
                        dv = snak.get("datavalue", {})
                        if dv.get("type") == "wikibase-entityid":
                            vals.append(dv["value"]["id"])
                if vals:
                    props[pid] = vals

            label = (entity.get("labels", {}).get("en", {}) or {}).get("value", "")
            desc  = (entity.get("descriptions", {}).get("en", {}) or {}).get("value", "")
            aliases = [
                a.get("value", "")
                for a in (entity.get("aliases", {}).get("en") or [])
            ]
            # sitelinks give the CORRECT Wikipedia article title (e.g. "Vogue (magazine)")
            sitelinks_raw = entity.get("sitelinks", {})
            sitelinks = {}
            for site, sl in sitelinks_raw.items():
                if site.endswith("wiki") and site != "commonswiki":
                    lang_code = site.replace("wiki", "") or "en"
                    sitelinks[lang_code] = sl.get("title", "")

            self._conn.execute(
                """INSERT OR REPLACE INTO entities
                   (wikidata_id, label, description, properties, aliases, sitelinks, cached_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (qid, label, desc, json.dumps(props), json.dumps(aliases),
                 json.dumps(sitelinks), datetime.utcnow().isoformat()),
            )
            result[qid] = props

        self._conn.commit()
        return result

    # ── Wikipedia pageviews ───────────────────────────────────────────────────

    def get_pageviews(self, wikidata_id: str) -> dict[str, int]:
        """
        Return avg monthly pageviews for the entity across EN and IN languages.
        Returns {en: N, hi: N, ta: N} — missing langs return 0.

        NOT CACHED (PAGEVIEW_CACHE_ENABLED = False). Recognizability is a moving
        target: a film releases, a person trends, and an answer's AR genuinely
        rises — a cached value freezes it at fetch-day. Worse, a failed fetch
        cached as 0 is indistinguishable from a real reading and pins a
        well-known answer at AR=1 (Jab We Met sat at AR=1 this way; a live
        refetch gave 32,529 views → AR=3). Read live for now; revisit caching
        deliberately once AR's role is settled.
        """
        results = {}
        langs_needed = []

        if PAGEVIEW_CACHE_ENABLED:
            cutoff = (datetime.utcnow() - timedelta(days=PAGEVIEW_TTL)).isoformat()
            for lang in ("en", "hi", "ta"):
                row = self._conn.execute(
                    "SELECT avg_monthly, cached_at FROM pageviews WHERE wikidata_id=? AND lang=?",
                    (wikidata_id, lang),
                ).fetchone()
                if row and row["cached_at"] > cutoff:
                    results[lang] = row["avg_monthly"]
                else:
                    langs_needed.append(lang)
        else:
            langs_needed = ["en", "hi", "ta"]

        if not langs_needed:
            return results

        # Resolve Wikidata ID → correct Wikipedia article title via sitelinks
        entity_row = self._conn.execute(
            "SELECT label, sitelinks FROM entities WHERE wikidata_id = ?", (wikidata_id,)
        ).fetchone()

        if not entity_row or not entity_row["sitelinks"]:
            # Fetch from Wikidata (will populate sitelinks)
            self._fetch_properties([wikidata_id])
            entity_row = self._conn.execute(
                "SELECT label, sitelinks FROM entities WHERE wikidata_id = ?", (wikidata_id,)
            ).fetchone()

        sitelinks = json.loads(entity_row["sitelinks"] or "{}") if entity_row else {}
        label     = entity_row["label"] if entity_row else ""

        if not sitelinks and not label:
            for lang in langs_needed:
                results[lang] = 0
                self._store_pageview(wikidata_id, lang, 0)
            return results

        for lang in langs_needed:
            # Use sitelink title for this language, fall back to EN sitelink, then label
            wiki_key = lang if lang != "en" else "en"
            title = sitelinks.get(wiki_key) or sitelinks.get("en") or label
            views = self._fetch_pageviews(title, lang)
            results[lang] = views
            self._store_pageview(wikidata_id, lang, views)
            time.sleep(REQUEST_DELAY)

        return results

    def _fetch_pageviews(self, title: str, lang: str) -> int:
        """Fetch avg monthly pageviews for a Wikipedia article title."""
        wiki_lang = {"hi": "hi", "ta": "ta"}.get(lang, "en")
        end   = datetime.utcnow()
        start = end - timedelta(days=30 * PAGEVIEW_MONTHS)

        url = (
            f"{PAGEVIEW_API}/{wiki_lang}.wikipedia/all-access/all-agents/"
            f"{requests.utils.quote(title.replace(' ', '_'), safe='')}"
            f"/monthly/{start.strftime('%Y%m01')}/{end.strftime('%Y%m01')}"
        )

        try:
            resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 404:
                return 0
            resp.raise_for_status()
            items = resp.json().get("items", [])
            if not items:
                return 0
            return int(sum(i["views"] for i in items) / len(items))
        except Exception:
            return 0

    def _store_pageview(self, wikidata_id: str, lang: str, avg: int):
        # Pageview caching is off (see get_pageviews): AR drifts with real-world
        # attention, and a cached 0 from a failed fetch silently pins an answer
        # at AR=1. No-op until caching is designed deliberately.
        if not PAGEVIEW_CACHE_ENABLED or avg <= 0:
            return
        self._conn.execute(
            """INSERT OR REPLACE INTO pageviews (wikidata_id, lang, avg_monthly, cached_at)
               VALUES (?,?,?,?)""",
            (wikidata_id, lang, avg, datetime.utcnow().isoformat()),
        )
        self._conn.commit()

    # ── Label lookup ──────────────────────────────────────────────────────────

    def get_label(self, wikidata_id: str) -> str:
        """Return English label for a QID, or the QID itself if not found."""
        row = self._conn.execute(
            "SELECT label FROM entities WHERE wikidata_id = ?", (wikidata_id,)
        ).fetchone()
        if row and row["label"]:
            return row["label"]
        self._fetch_properties([wikidata_id])
        row = self._conn.execute(
            "SELECT label FROM entities WHERE wikidata_id = ?", (wikidata_id,)
        ).fetchone()
        return row["label"] if row and row["label"] else wikidata_id

    def close(self):
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# ── CLI smoke-test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    surface = sys.argv[1] if len(sys.argv) > 1 else "Lionel Messi"

    with KBCache() as kb:
        print(f"Linking: '{surface}'")
        qid = kb.link(surface)
        print(f"  QID: {qid}")

        if qid:
            props = kb.get_properties(qid)
            print(f"  Properties: {json.dumps(props, indent=2)}")

            views = kb.get_pageviews(qid)
            print(f"  Pageviews: {views}")
