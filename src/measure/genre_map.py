"""
genre_map.py — Build the tag→genre translation table (local, free, no LLM).

Embeds every distinct open tag (MiniLM) and compares it against each genre's
name + aliases (tagging.GENRE_ALIASES). Best cosine >= THRESHOLD → the tag maps
to that genre; otherwise genre NULL (∅). Entity tags ('thoros of myr',
'bangalore') resemble no genre and fall through to ∅ automatically — that is
the proper-noun sieve for verify-call candidates.

Incremental: only tags missing from the table (or stamped with an older map
version) are re-mapped, so nightly runs after new ingests cost seconds.

Usage (repo root):
    python3 -m src.measure.genre_map            # build/refresh the map
    python3 -m src.measure.genre_map --sample   # also print mapped/unmapped samples
"""

import argparse

import numpy as np

from embedding import get_embedder
from src.llm.tagging import GENRE_ALIASES
from src.measure.db import get_conn

MAP_VERSION = "m2"
# Measured band scan: 0.70-0.80 maps are near-all correct ('food'→food-drink,
# 'democracy'→politics); below 0.70 noise appears ('star wars'→history). A
# leaked candidate only costs one wasted verify check, a missed one loses a
# genre — so the cut sits at the noise floor, recall-side.
THRESHOLD   = 0.70


def build_genre_map(sample: bool = False) -> None:
    conn = get_conn()
    todo = [r[0] for r in conn.execute(
        "SELECT DISTINCT t.tag FROM question_tags t "
        "LEFT JOIN tag_genre_map m ON m.tag = t.tag AND m.map_version >= ? "
        "WHERE m.tag IS NULL", (MAP_VERSION,)).fetchall()]
    if not todo:
        print(f"Map up to date ({MAP_VERSION}).")
    else:
        print(f"Mapping {len(todo)} tag(s) against {len(GENRE_ALIASES) - 1} genres...")
        embedder = get_embedder()
        # One reference matrix: every genre name + alias, remembering its genre.
        ref_texts, ref_genre = [], []
        for genre, aliases in GENRE_ALIASES.items():
            if genre == "general":               # fallback bucket, never a candidate
                continue
            for text in [genre.replace("-", " ")] + aliases:
                ref_texts.append(text)
                ref_genre.append(genre)
        ref = embedder.encode(ref_texts, normalize_embeddings=True)
        vec = embedder.encode(todo, normalize_embeddings=True)
        sims = np.asarray(vec) @ np.asarray(ref).T          # cosine (unit norm)
        rows = []
        for i, tag in enumerate(todo):
            j = int(sims[i].argmax())
            score = float(sims[i][j])
            genre = ref_genre[j] if score >= THRESHOLD else None
            rows.append((tag, genre, score, MAP_VERSION))
        conn.executemany(
            "INSERT OR REPLACE INTO tag_genre_map (tag, genre, score, map_version) "
            "VALUES (?, ?, ?, ?)", rows)
        conn.commit()

    mapped, total = conn.execute(
        "SELECT SUM(genre IS NOT NULL), COUNT(*) FROM tag_genre_map").fetchone()
    print(f"Map: {mapped}/{total} tags → a genre; {total - mapped} → ∅ (entity tail).")
    if sample:
        print("\nMapped sample:")
        for tag, genre, score in conn.execute(
                "SELECT tag, genre, ROUND(score,2) FROM tag_genre_map "
                "WHERE genre IS NOT NULL ORDER BY RANDOM() LIMIT 15"):
            print(f"  {tag!r:35} → {genre}  ({score})")
        print("Unmapped (∅) sample:")
        for (tag,) in conn.execute(
                "SELECT tag FROM tag_genre_map WHERE genre IS NULL "
                "ORDER BY RANDOM() LIMIT 10"):
            print(f"  {tag!r}")
    conn.close()


def main():
    parser = argparse.ArgumentParser(description="Build the tag→genre translation table.")
    parser.add_argument("--sample", action="store_true", help="print mapped/unmapped samples")
    args = parser.parse_args()
    build_genre_map(sample=args.sample)


if __name__ == "__main__":
    main()
