"""
ingest.py — Full pipeline orchestrator. Reads seed CSVs → runs all modules → writes Qdrant.

Pipeline per question:
    blind_guess  → P_full, P_direct, P_bare (requires Q_direct from reduce.py)
    reduce       → Q_direct
    kb_cache     → entity links, properties, pageviews (shared cache)
    tagging      → domain, tags, question_type
    knowness     → AR_en, AR_in, AR
    validate     → review_flag
    gate         → verdict, ES, FS
    qdrant       → upsert with full payload

Qdrant I/O (collection lifecycle + batched upsert) lives in src/pipeline/qdrant_store.py;
the question/concepts named vectors live in embedding.named_vectors(). ingest is now
orchestration only.

Usage (run from repo root — modules use absolute imports, so use `python -m`,
NOT `python src/pipeline/ingest.py`, which would put src/pipeline/ on sys.path
and break the from-config / from-src imports):
    python -m src.pipeline.ingest --input seed_data/*.csv --calibration calibration_v1.json
    python -m src.pipeline.ingest --input seed_data/bollywoodquiz2021.csv --dry-run
"""

import argparse
import json
import uuid
from pathlib import Path

import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sentence_transformers import SentenceTransformer

from config import COLLECTION_NAME, DEFAULT_CALIBRATION, QDRANT_URL
from embedding import EMBED_VERSION, get_embedder, named_vectors
from src.eval.calibrate import load_calibration
from src.eval.validate import validate_record
from src.llm.blind_guess import measure_three_signals
from src.llm.reduce import reduce_question
from src.llm.tagging import canonicalize_records, tag_batch
from src.pipeline.qdrant_store import get_or_create_collection, upsert_points
from src.signals.gate import full_classify
from src.signals.kb_cache import KBCache
from src.signals.knowness import get_ar_both


def process_question(
    row: pd.Series,
    kb: KBCache,
    calibration: dict,
    embedder: SentenceTransformer,
    tag_result: dict,
    dry_run: bool = False,
) -> dict | None:
    """
    Run the full pipeline for one question row.
    Returns the Qdrant payload dict, or None on hard failure.
    """
    question = str(row.get("question_text", "")).strip()
    answer   = str(row.get("answer", "")).strip()
    source   = str(row.get("source", "unknown"))

    if not question or not answer:
        return None

    # ── Step 1: Q_direct ─────────────────────────────────────────────────────
    q_direct = reduce_question(question)

    # ── Step 2: Measure signals ───────────────────────────────────────────────
    if not dry_run:
        signals = measure_three_signals(question, q_direct, answer)
    else:
        # Dry run: use placeholder signals
        signals = {
            "P_full": 0.0, "P_direct": 0.0, "P_bare": 0.0,
            "reducibility": 1.0, "clue_lift": 0.0, "prior_lift": 0.0,
        }

    # ── Step 3: Knowness (AR) ─────────────────────────────────────────────────
    answer_qid = kb.link(answer) or ""
    ar_en, ar_in, ar = get_ar_both(answer_qid, kb) if answer_qid else (1, 1, 1)

    # ── Step 4: Tagging (pre-computed batch result passed in) ─────────────────
    # tag_result is produced once for the whole file by tag_batch() in ingest_csv().

    # ── Step 5: Validate ──────────────────────────────────────────────────────
    record = {**tag_result, "answer_wikidata_id": answer_qid}
    record, flags = validate_record(record)

    # ── Step 6: Gate + score ──────────────────────────────────────────────────
    thr = calibration.get("fitted_thresholds", DEFAULT_CALIBRATION["fitted_thresholds"])
    classification = full_classify(
        P_full   = signals["P_full"],
        P_direct = signals["P_direct"],
        P_bare   = signals["P_bare"],
        AR_en    = ar_en,
        AR_in    = ar_in,
        red_thr  = thr.get("reducibility", 0.7),
        lift_thr = thr.get("clue_lift",    0.15),
        prior_thr= thr.get("prior_lift",   0.15),
    )

    # ── Step 7: Embed (named vectors: question for dedup, concepts for recall) ─
    vectors = named_vectors(question, record.get("concepts") or [], embedder)

    # ── Assemble payload ──────────────────────────────────────────────────────
    payload = {
        # Question
        "question_text":      question,
        "answer":             answer,
        "q_direct":           q_direct,
        # Measured signals
        "P_full":             signals["P_full"],
        "P_direct":           signals["P_direct"],
        "P_bare":             signals["P_bare"],
        "reducibility":       signals["reducibility"],
        "clue_lift":          signals["clue_lift"],
        "prior_lift":         signals["prior_lift"],
        "AR_en":              ar_en,
        "AR_in":              ar_in,
        "AR":                 ar,
        # Classification
        "verdict":            classification["verdict"],
        "ES":                 classification.get("ES"),
        "FS":                 classification.get("FS"),
        "in_funda_bank":      classification.get("in_funda_bank", False),
        "india_blindspot":    classification.get("india_blindspot", False),
        "audience_context":   classification.get("audience_context", []),
        # Concept / theme
        "domain":             record.get("domain", "general"),
        "subdomain":          record.get("subdomain", ""),
        "domains":            record.get("domains", []),
        "concepts":           record.get("concepts", []),
        "tags":               record.get("tags", []),
        "question_type":      record.get("question_type", "direct"),
        "answer_entity":      record.get("answer_entity", answer),
        "answer_wikidata_id": answer_qid,
        "vocab_version":      record.get("vocab_version", "v1"),
        "embed_version":      EMBED_VERSION,
        # Provenance
        "source_file":        source,
        "ingested_at":        pd.Timestamp.utcnow().isoformat(),
        "calibration_version":calibration.get("version", "default_v0"),
        "review_flag":        record.get("review_flag", False),
        "validation_notes":   record.get("validation_notes", []),
        # QM metadata (if available)
        "qm_name":            str(row.get("qm_name", "")),
        "confidence":         float(row.get("confidence", 1.0)),
    }

    return {"id": str(uuid.uuid4()), "vector": vectors, "payload": payload}


def ingest_csv(
    csv_path: Path,
    kb: KBCache,
    calibration: dict,
    embedder: SentenceTransformer,
    qdrant_client: QdrantClient,
    dry_run: bool = False,
):
    df = pd.read_csv(csv_path)
    print(f"\n[{csv_path.name}] {len(df)} rows")

    # Pre-pass: batched tag extraction for the whole file (1 LLM call per 10 rows).
    pairs = [
        (str(row.get("question_text", "")).strip(), str(row.get("answer", "")).strip())
        for _, row in df.iterrows()
    ]
    print(f"  Tagging {len(pairs)} questions (batched)...")
    tag_results = tag_batch(pairs)
    print(f"  Canonicalizing tags...")
    tag_results = canonicalize_records(tag_results, embedder)

    points = []
    n_ok = n_skip = n_flag = 0

    for pos, (idx, row) in enumerate(df.iterrows()):
        try:
            result = process_question(row, kb, calibration, embedder, tag_results[pos], dry_run)
            if result is None:
                n_skip += 1
                continue
            if result["payload"]["review_flag"]:
                n_flag += 1
            points.append(PointStruct(
                id=result["id"],
                vector=result["vector"],
                payload=result["payload"],
            ))
            print(f"  [{idx+1}/{len(df)}] {row.get('answer','?')[:30]:30s} → {result['payload']['verdict']}  FS={result['payload'].get('FS')}")
        except Exception as e:
            print(f"  [{idx+1}] ERROR: {e}")
            n_skip += 1

    if points and not dry_run:
        upsert_points(qdrant_client, points)
        print(f"  Upserted {len(points)} points ({n_flag} flagged, {n_skip} skipped)")
    elif dry_run:
        print(f"  DRY RUN: would upsert {len(points)} points ({n_flag} flagged, {n_skip} skipped)")

    return {"file": csv_path.name, "ingested": len(points), "flagged": n_flag, "skipped": n_skip}


def main():
    parser = argparse.ArgumentParser(description="Ingest quiz Q/A pairs into Qdrant.")
    parser.add_argument("--input",       nargs="+", required=True, help="CSV files to ingest")
    parser.add_argument("--calibration", default=None,             help="Calibration JSON from calibrate.py")
    parser.add_argument("--dry-run",     action="store_true",      help="Skip guesser + Qdrant write")
    parser.add_argument("--qdrant",      default=QDRANT_URL,       help=f"Qdrant URL (default {QDRANT_URL})")
    args = parser.parse_args()

    # Load calibration
    if args.calibration and Path(args.calibration).exists():
        calibration = load_calibration(Path(args.calibration))
        print(f"Calibration: {calibration['version']}  AUC={calibration.get('roc_auc')}")
    else:
        calibration = DEFAULT_CALIBRATION
        print("WARNING: Using default thresholds — run calibrate.py first for best results")

    # Init shared resources
    print("Loading embedder...")
    embedder = get_embedder()

    print("Connecting to Qdrant...")
    qdrant_client = QdrantClient(url=args.qdrant)
    if not args.dry_run:
        get_or_create_collection(qdrant_client)

    summary = []
    with KBCache() as kb:
        for csv_path_str in args.input:
            for csv_path in Path(".").glob(csv_path_str) if "*" in csv_path_str else [Path(csv_path_str)]:
                result = ingest_csv(csv_path, kb, calibration, embedder, qdrant_client, args.dry_run)
                summary.append(result)

    print("\n── INGEST SUMMARY ────────────────────────────────")
    total_in = total_flag = total_skip = 0
    for r in summary:
        print(f"  {r['file']:50s}  ingested={r['ingested']}  flagged={r['flagged']}  skipped={r['skipped']}")
        total_in   += r["ingested"]
        total_flag += r["flagged"]
        total_skip += r["skipped"]
    print(f"\n  TOTAL: {total_in} ingested, {total_flag} flagged for review, {total_skip} skipped")


if __name__ == "__main__":
    main()
