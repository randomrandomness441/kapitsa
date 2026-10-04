"""
config.py — single source of truth for FROZEN, sacred values.

These are the values the §7 gate regression suite and the blind-guesser hit-rate
(the difficulty signal) are calibrated against. They must NOT change without
recalibration — see CLAUDE.md "Sacred Constraints". Centralizing them here makes
any drift grep-visible in one place.

Scope: frozen MODELS, endpoint URLS, gate THRESHOLDS, AR pageview buckets, and
storage PATHS. Module-local tuning knobs
(sample counts, temperatures, timeouts, batch sizes) stay where they are used —
they are neither frozen nor cross-cutting.
"""

from pathlib import Path

# ── Models (FROZEN — do not swap without recalibrating the gate) ───────────────
# Guesser router: Groq primary → Cerebras → z.ai last-resort. Closed-book.
GUESSER_GROQ_MODEL     = "llama-3.1-8b-instant"
GUESSER_CEREBRAS_MODEL = "zai-glm-4.7"
GUESSER_ZAI_MODEL      = "glm-4.5-air"

REDUCER_MODEL = "llama-3.3-70b-versatile"   # Groq — Q_direct factual spine
ENRICH_MODEL  = "glm-4.5-air"               # z.ai — clue-chain generation
TAG_MODEL     = "qwen3:8b"                  # local ollama — domain tagging

# Embedder: IDENTITY frozen. Points store two named vectors (question, concepts);
# the question-vs-concepts weight is a QUERY-TIME knob, NOT a gate signal.
EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM   = 384

# ── Endpoints ─────────────────────────────────────────────────────────────────
QDRANT_URL   = "http://localhost:6333"
OLLAMA_URL   = "http://localhost:11434"
# The CODING endpoint, not the general one. The GLM Coding Lite subscription
# covers /api/coding/paas/v4/; the general /api/paas/v4/ bills from a separate
# pay-as-you-go balance and returns 429 "Insufficient balance or no resource
# package" when that balance is empty — which reads as rate limiting and was
# misdiagnosed four times before anyone read the response body. Verified on this
# endpoint: glm-4.5-air, glm-4.7, glm-4.6, glm-4.5 and glm-4.5v (vision).
ZAI_CHAT_URL = "https://api.z.ai/api/coding/paas/v4/chat/completions"

ZAI_OCR_URL   = "https://api.z.ai/api/paas/v4/layout_parsing"   # GLM-OCR (retry fallback)
OCR_MODEL     = "glm-ocr"

# Slide reading for video ingest. NOT a gate model — it transcribes source
# material and touches no gate signal, so it is outside the frozen set above.
# GLM-OCR reads text but only marks pictures as ![](...); a VLM also describes
# them, which the answer side needs when the reveal is an image.
VLM_MODEL     = "glm-4.5v"

WIKIDATA_API  = "https://www.wikidata.org/w/api.php"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
PAGEVIEW_API  = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article"

# ── Qdrant collection + local storage paths (relative to repo root) ────────────
COLLECTION_NAME   = "fundaquiz"
KB_DB_PATH        = Path("data/fundaquiz_kb.sqlite")
MEASURE_DB_PATH   = Path("data/measurements.sqlite")
TAG_REGISTRY_PATH = Path("tag_registry.json")

# ── Gate thresholds (starting values; calibrate.py fits + freezes these) ───────
DEFAULT_RED_THR   = 0.7
DEFAULT_LIFT_THR  = 0.15
DEFAULT_PRIOR_THR = 0.15

DEFAULT_CALIBRATION = {
    "version":           "default_v0",
    "fitted_thresholds": {
        "reducibility": DEFAULT_RED_THR,
        "clue_lift":    DEFAULT_LIFT_THR,
        "prior_lift":   DEFAULT_PRIOR_THR,
    },
    "roc_auc": None,
}

# ── AR pageview buckets (Wikipedia monthly-avg views → recognizability 1..5) ──
AR_THRESHOLDS = [
    (500_000, 5),   # global icon
    (50_000,  4),   # widely known
    (10_000,  3),   # moderately known
    (1_000,   2),   # niche but findable
    # else → 1 (obscure)
]

# ── Content rating (tagger fills it; payload carries it; independently filterable)
CONTENT_RATINGS      = ("safe", "edgy", "nsfw")
DEFAULT_CONTENT_RATING = "safe"
