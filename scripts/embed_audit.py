"""
embed_audit.py — pairwise-cosine audit of the bank, to calibrate DEDUP_THRESHOLD.

For every domain (the population dedup actually runs on — rounds.py filters by
domain first), computes the pairwise cosine distribution two ways:

    question — the "question" named vector (what dedup uses now)
    blended  — unit(question)+unit(concepts), the retired pre-named scheme,
               recomputed here only to show how much shared tags inflate it

A sound DEDUP_THRESHOLD sits in the gap between the question-cosine bulk
(distinct same-domain questions) and its near-duplicate tail. Pairs at or above
--thr are printed with their text for eyeballing.

Usage (repo root):
    python3 -m scripts.embed_audit                        # audit the live bank
    python3 -m scripts.embed_audit --thr 0.80
    python3 -m scripts.embed_audit --csv seed_data/x.csv  # pre-ingest: question-only
"""

import argparse
from collections import defaultdict

import numpy as np

from config import COLLECTION_NAME, QDRANT_URL


def _pairwise_cos(mat: np.ndarray) -> np.ndarray:
    """Upper-triangle pairwise cosines of row-normalized matrix."""
    mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)
    sims = mat @ mat.T
    return sims[np.triu_indices(len(mat), k=1)]


def _report(name: str, texts: list[str], vq: np.ndarray, vc: np.ndarray | None, thr: float):
    n = len(texts)
    if n < 2:
        print(f"  [{name}] {n} question(s) — skipped (need ≥2)")
        return
    q_cos = _pairwise_cos(vq)
    line = f"  [{name}] {n} questions, {len(q_cos)} pairs | question cos: "
    line += f"p50={np.percentile(q_cos, 50):.3f} p90={np.percentile(q_cos, 90):.3f} max={q_cos.max():.3f}"
    if vc is not None:
        b_cos = _pairwise_cos(vq / (np.linalg.norm(vq, axis=1, keepdims=True) + 1e-12)
                              + vc / (np.linalg.norm(vc, axis=1, keepdims=True) + 1e-12))
        line += f" | blended: p50={np.percentile(b_cos, 50):.3f} max={b_cos.max():.3f}"
    print(line)

    iu, ju = np.triu_indices(n, k=1)
    for k in np.argsort(q_cos)[::-1]:
        if q_cos[k] < thr:
            break
        i, j = iu[k], ju[k]
        print(f"    ≥thr {q_cos[k]:.3f}  '{texts[i][:70]}'  ↔  '{texts[j][:70]}'")


def audit_bank(thr: float, qdrant_url: str):
    from qdrant_client import QdrantClient

    client = QdrantClient(url=qdrant_url)
    points, offset = [], None
    while True:
        batch, offset = client.scroll(
            collection_name=COLLECTION_NAME, limit=512, offset=offset,
            with_payload=True, with_vectors=True,
        )
        points.extend(batch)
        if offset is None:
            break
    if not points:
        print("Bank is empty — ingest first, or use --csv.")
        return
    print(f"{len(points)} points in '{COLLECTION_NAME}'")

    by_domain: dict[str, list] = defaultdict(list)
    for p in points:
        by_domain[p.payload.get("domain", "general")].append(p)

    for domain, pts in sorted(by_domain.items(), key=lambda kv: -len(kv[1])):
        texts = [p.payload.get("question_text", "") for p in pts]
        vq = np.array([p.vector["question"] for p in pts])
        vc = np.array([p.vector["concepts"] for p in pts])
        _report(domain, texts, vq, vc, thr)


def audit_csv(csv_path: str, thr: float):
    import pandas as pd

    from embedding import get_embedder

    df = pd.read_csv(csv_path)
    texts = [str(t).strip() for t in df["question_text"] if str(t).strip()]
    print(f"{len(texts)} questions from {csv_path} (question vectors only)")
    vq = get_embedder().encode(texts)
    _report(csv_path, texts, np.asarray(vq), None, thr)


def main():
    parser = argparse.ArgumentParser(description="Pairwise-cosine audit for dedup calibration.")
    parser.add_argument("--thr",    type=float, default=0.85, help="report pairs ≥ this question-cosine")
    parser.add_argument("--csv",    default=None, help="audit a CSV (question_text column) instead of the bank")
    parser.add_argument("--qdrant", default=QDRANT_URL)
    args = parser.parse_args()

    if args.csv:
        audit_csv(args.csv, args.thr)
    else:
        audit_bank(args.thr, args.qdrant)


if __name__ == "__main__":
    main()
