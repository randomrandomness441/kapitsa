"""
constants.py — the vocabulary of the system, in ONE place.

Why this exists: string literals like "trivia", "general", "easy" and "zai" were
duplicated across 4-9 modules each. That is the same class of bug that produced
the `thinking:disabled` miss (fixed in 3 of 4 call sites) and the `q.valid` alias
error — a value defined in many places drifts in one of them and fails silently,
usually far from where it was typed.

Rule: if a string is compared, stored, or returned across module boundaries, it
belongs here. Prompt text and log messages stay where they are used.

`config.py` keeps FROZEN model ids and calibrated thresholds — those carry
different change semantics (swapping one invalidates measurements), so they are
deliberately not merged into this file.
"""

# ── Question labels (questions.label) ─────────────────────────────────────────
LABEL_UNKNOWN = "unknown"      # extracted from a deck; funda/trivia not yet judged
LABEL_TRIVIA  = "trivia"       # OpenTDB negatives — the judge's negative class
LABEL_FUNDA   = "funda"        # reserved: set only by a verified classification

# ── Gate verdicts (classifications.verdict) ───────────────────────────────────
VERDICT_FUNDA  = "FUNDA"
VERDICT_TRIVIA = "TRIVIA"

# ── Difficulty buckets (measurements.difficulty) ──────────────────────────────
DIFF_EASY   = "easy"
DIFF_MEDIUM = "medium"
DIFF_HARD   = "hard"
DIFFICULTIES = (DIFF_EASY, DIFF_MEDIUM, DIFF_HARD)

# ── Search modes / intents (app/search.py → client) ───────────────────────────
INTENT_CHAT   = "chat"         # greeting or noise — reply, don't deal a round
INTENT_GENERAL = "general"     # whole bank, no topic filter
INTENT_IMAGES = "images"       # picture round: questions that carry a slide
INTENT_SEARCH = "search"       # an actual topic

# Round status returned to the client — the exhaustion contract.
STATUS_FRESH     = "fresh"     # strong matches remain
STATUS_EXHAUSTED = "exhausted" # played them all; ask before widening
STATUS_WIDENED   = "widened"   # user opted in; results are labelled "related"

# ── Providers (env GUESSER_PROVIDER / REDUCER_PROVIDER) ───────────────────────
PROVIDER_ZAI      = "zai"
PROVIDER_GROQ     = "groq"
PROVIDER_GEMINI   = "gemini"
PROVIDER_CEREBRAS = "cerebras"

ENV_GUESSER_PROVIDER = "GUESSER_PROVIDER"
ENV_REDUCER_PROVIDER = "REDUCER_PROVIDER"
ENV_GUESSER_MODEL    = "GUESSER_ZAI_MODEL_OVERRIDE"

# ── Storage ───────────────────────────────────────────────────────────────────
IMAGE_DIR_NAME = "data/images"     # rendered slides: data/images/<question_id>.png
IMAGE_URL_PREFIX = "/img"          # served by GET /img/<question_id>
