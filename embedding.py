"""
embedding.py — the question / concepts named vectors.

MiniLM (all-MiniLM-L6-v2, 384-d, cosine) is the FROZEN embedder identity (see
config.EMBED_MODEL). Each Qdrant point stores TWO named vectors instead of the
retired pre-blended one:

    "question" — unit-normed encoding of the question text (dedup runs on this)
    "concepts" — unit-normed encoding of the joined canonical tags (thematic
                 recall runs on this, or on a query-time weighted mix)

Separating the two keeps dedup a question-identity test (shared tags no longer
inflate pairwise cosine) and makes the question-vs-concepts weight a QUERY-TIME
knob — tuning it never requires a re-embed. See docs/design/embeddings.md.

Public API:
    get_embedder()                                # one cached SentenceTransformer
    unit_norm(vector)                             # L2-normalize (+1e-12 guard)
    named_vectors(question, concepts, embedder)   # {"question": [...], "concepts": [...]}
"""

import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBED_MODEL

# Bump when the vector semantics change (schema, encoder, or concept encoding) so
# points from different embedding regimes are never silently compared.
EMBED_VERSION = "named_v1"

_embedder: SentenceTransformer | None = None


def get_embedder() -> SentenceTransformer:
    """Load the frozen embedder once, cache it for the process."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def unit_norm(vector) -> np.ndarray:
    """L2-normalize a vector with a 1e-12 floor against zero-division."""
    vector = np.asarray(vector, dtype=float)
    return vector / (np.linalg.norm(vector) + 1e-12)


def named_vectors(question: str, concepts, embedder) -> dict[str, list[float]]:
    """
    Build the two named vectors for one question.

    When `concepts` is empty (unresolved row, tagger produced nothing) the
    question vector is stored under "concepts" too, so thematic search still
    reaches the point — same reachability the old blend's question-only
    fallback gave it.
    """
    vq = unit_norm(embedder.encode(question))
    concepts = concepts or []
    vc = unit_norm(embedder.encode(" ".join(concepts))) if concepts else vq
    return {"question": vq.tolist(), "concepts": vc.tolist()}
