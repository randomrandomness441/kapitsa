"""
rounds.py — Quiz round builder.

Queries Qdrant for FUNDA questions matching domain + FS range,
escalates difficulty (FS ascending), and drops near-duplicates by
question-vector similarity. Dedup deliberately uses the "question"
named vector only: candidates are already domain-filtered, so the
"concepts" vector is near-identical across the set and would inflate
every pairwise cosine (see docs/design/embeddings.md).

Usage:
    python rounds.py --domain cricket --n 6
    python rounds.py --domain bollywood --fs-min 2.5 --fs-max 5.0 --n 8
"""

import argparse

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, Range
from sentence_transformers import SentenceTransformer

QDRANT_URL      = "http://localhost:6333"
COLLECTION_NAME = "fundaquiz"
EMBED_MODEL     = "all-MiniLM-L6-v2"

# Similarity threshold: drop a question if it's too close to one already in the round
DEDUP_THRESHOLD = 0.85


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na  = sum(x * x for x in a) ** 0.5
    nb  = sum(x * x for x in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def build_round(
    domain: str,
    n: int = 6,
    fs_min: float = 0.0,
    fs_max: float = 10.0,
    exclude_flagged: bool = True,
    qdrant_url: str = QDRANT_URL,
) -> list[dict]:
    """
    Build a quiz round of `n` FUNDA questions from the given domain,
    escalating difficulty (sorted by FS ascending) and de-duplicating
    by concept-embedding similarity.

    Returns list of payload dicts, ordered easy → hard.
    """
    client   = QdrantClient(url=qdrant_url)
    embedder = SentenceTransformer(EMBED_MODEL)

    # ── Query: domain + FUNDA + FS range + not flagged ───────────────────────
    must_conditions = [
        FieldCondition(key="domain",  match=MatchValue(value=domain)),
        FieldCondition(key="verdict", match=MatchValue(value="FUNDA")),
        FieldCondition(key="FS",      range=Range(gte=fs_min, lte=fs_max)),
    ]
    if exclude_flagged:
        must_conditions.append(
            FieldCondition(key="review_flag", match=MatchValue(value=False))
        )

    results = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(must=must_conditions),
        limit=200,
        with_payload=True,
        with_vectors=["question"],   # dedup runs on the question vector only
    )

    candidates = results[0]  # list of ScoredPoint / Record

    if not candidates:
        print(f"No candidates found for domain='{domain}' FS=[{fs_min},{fs_max}]")
        return []

    # Sort by FS ascending (easy first)
    candidates.sort(key=lambda p: p.payload.get("FS") or 0)

    # ── Greedy de-dup: pick n questions with no near-duplicate ───────────────
    selected = []
    selected_vectors = []

    for point in candidates:
        if len(selected) >= n:
            break

        vec = point.vector["question"]

        # Check similarity against already-selected questions
        too_similar = any(
            _cosine_sim(vec, sv) >= DEDUP_THRESHOLD
            for sv in selected_vectors
        )
        if too_similar:
            continue

        selected.append(point.payload)
        selected_vectors.append(vec)

    print(f"Round built: {len(selected)}/{n} questions  domain={domain}  FS=[{fs_min:.1f},{fs_max:.1f}]")
    return selected


def print_round(questions: list[dict]):
    print()
    for i, q in enumerate(questions, 1):
        fs   = q.get("FS", "?")
        dom  = q.get("domain", "?")
        qt   = q.get("question_type", "?")
        qtext = q.get("question_text", "")[:120]
        ans  = q.get("answer", "?")
        print(f"Q{i}  FS={fs:.2f}  [{dom} / {qt}]")
        print(f"     {qtext}")
        print(f"     → {ans}")
        print()


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build a quiz round from the Qdrant bank.")
    parser.add_argument("--domain",  required=True,        help="Domain (e.g. cricket, bollywood)")
    parser.add_argument("--n",       type=int, default=6,  help="Number of questions (default 6)")
    parser.add_argument("--fs-min",  type=float, default=0.0)
    parser.add_argument("--fs-max",  type=float, default=10.0)
    parser.add_argument("--qdrant",  default=QDRANT_URL)
    parser.add_argument("--include-flagged", action="store_true")
    args = parser.parse_args()

    questions = build_round(
        domain=args.domain,
        n=args.n,
        fs_min=args.fs_min,
        fs_max=args.fs_max,
        exclude_flagged=not args.include_flagged,
        qdrant_url=args.qdrant,
    )

    if questions:
        print_round(questions)
    else:
        print("No round built — check domain name and ingest data first.")


if __name__ == "__main__":
    main()
