"""
qdrant_store.py — Qdrant I/O for ingest (collection lifecycle + batched upsert).

Split out of the ingest orchestrator so the only Qdrant-touching code lives here and
ingest stays pure pipeline logic. Uses the frozen COLLECTION_NAME / EMBED_DIM from
config. BATCH_UPSERT_SIZE is an operational knob (not frozen, not a gate signal) so
it lives here next to the upsert it governs.
"""

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from config import COLLECTION_NAME, EMBED_DIM

BATCH_UPSERT_SIZE = 64   # Qdrant upsert batch size — operational, not frozen


def get_or_create_collection(client: QdrantClient):
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "question": VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
                "concepts": VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
            },
        )
        print(f"Created Qdrant collection '{COLLECTION_NAME}' (named vectors: question, concepts)")
    else:
        print(f"Using existing Qdrant collection '{COLLECTION_NAME}'")


def upsert_points(client: QdrantClient, points: list[PointStruct]) -> None:
    """Batched upsert into the frozen collection. No-op on an empty list."""
    if not points:
        return
    for i in range(0, len(points), BATCH_UPSERT_SIZE):
        batch = points[i:i + BATCH_UPSERT_SIZE]
        client.upsert(collection_name=COLLECTION_NAME, points=batch)
