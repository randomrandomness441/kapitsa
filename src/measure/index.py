"""
index.py — Build the Qdrant search index from the SQLite question bank.

Each question becomes one Qdrant point:
    vector  = MiniLM embedding of (question_text + answer + its tags)  → semantic search
    payload = { question, answer, tags[], ok }                         → exact tag filter

So the UI can do HYBRID search: vector similarity ("GOT" → a Jon Snow question,
never tagged "game of thrones") fused with an exact tag filter ("tom cruise").
SQLite stays the staging/source-of-truth; Qdrant is the serving index.

Run (from repo root, Qdrant up on config.QDRANT_URL):
    python3 -m src.measure.index
"""

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from config import EMBED_DIM, QDRANT_URL
from embedding import get_embedder
from src.measure.db import get_conn

BANK_COLLECTION = "fundaquiz_bank"
_UPSERT = 128


def build_index(url: str = QDRANT_URL) -> int:
    conn = get_conn()
    rows = conn.execute(
        "SELECT q.id, q.question_text, q.answer, q.valid, "
        "       (SELECT GROUP_CONCAT(t.tag, '|') FROM question_tags t WHERE t.question_id = q.id) "
        "FROM questions q"
    ).fetchall()
    conn.close()
    if not rows:
        print("No questions to index.")
        return 0

    embedder = get_embedder()
    client = QdrantClient(url=url)
    if client.collection_exists(BANK_COLLECTION):
        client.delete_collection(BANK_COLLECTION)
    client.create_collection(
        BANK_COLLECTION,
        vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
    )

    print(f"Embedding + indexing {len(rows)} questions...")
    points: list[PointStruct] = []
    for qid, question, answer, valid, tags_str in rows:
        tags = tags_str.split("|") if tags_str else []
        # Embed question + ANSWER + tags: a funda's text hides its topic (a review
        # naming Cillian Murphy whose answer is a Bollywood film sits in Hollywood
        # vector-space), so the answer anchors the point to what it's actually about.
        text = question + " " + answer + " " + " ".join(tags)
        vec = embedder.encode(text, normalize_embeddings=True).tolist()
        points.append(PointStruct(
            id=qid, vector=vec,
            payload={"question": question, "answer": answer, "tags": tags,
                     "ok": valid is None or valid == 1},        # exclude flagged-bad
        ))
        if len(points) >= _UPSERT:
            client.upsert(BANK_COLLECTION, points); points = []
    if points:
        client.upsert(BANK_COLLECTION, points)

    print(f"Indexed {len(rows)} questions into Qdrant '{BANK_COLLECTION}'.")
    return len(rows)


if __name__ == "__main__":
    build_index()
