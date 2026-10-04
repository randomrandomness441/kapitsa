"""
calibrate.py — Supervised threshold fitting on labeled data.

Fits a shallow decision tree on [reducibility, clue_lift, prior_lift, AR] → label.
Freezes thresholds to calibration_vN.json. Must run BEFORE bulk ingest.

DO NOT auto-tune per-question. Fit once on labels, freeze, version, refit deliberately.

Usage (run from repo root — absolute imports; use `python -m`, not the script path):
    python -m src.eval.calibrate --funda seed_data/*.csv --trivia trivia_data/*.csv
    python -m src.eval.calibrate --funda seed_data/*.csv --trivia trivia_data/*.csv --out calibration_v1.json
"""

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text


CALIBRATION_DIR = Path(".")
LABEL_FUNDA  = 1
LABEL_TRIVIA = 0

FEATURES = ["reducibility", "clue_lift", "prior_lift", "AR"]


def load_labeled_data(funda_paths: list[Path], trivia_paths: list[Path]) -> pd.DataFrame:
    """
    Load measured-signal CSVs for funda and trivia sets.
    Expected columns: P_full, P_direct, P_bare, AR_en, AR_in
    (output of the full pipeline run on labeled questions).
    """
    dfs = []

    for path in funda_paths:
        df = pd.read_csv(path)
        df["label"] = LABEL_FUNDA
        dfs.append(df)

    for path in trivia_paths:
        df = pd.read_csv(path)
        df["label"] = LABEL_TRIVIA
        dfs.append(df)

    if not dfs:
        raise ValueError("No data files provided")

    combined = pd.concat(dfs, ignore_index=True)

    # Derive features from raw signals if not already present
    if "reducibility" not in combined.columns:
        combined["reducibility"] = combined["P_direct"] / combined["P_full"].clip(lower=1e-3)
    if "clue_lift" not in combined.columns:
        combined["clue_lift"] = combined["P_full"] - combined["P_direct"]
    if "prior_lift" not in combined.columns:
        combined["prior_lift"] = combined["P_full"] - combined["P_bare"]
    if "AR" not in combined.columns:
        combined["AR"] = combined[["AR_en", "AR_in"]].max(axis=1)

    return combined


def fit_calibration(df: pd.DataFrame, max_depth: int = 3) -> dict:
    """
    Fit a shallow decision tree and return calibration dict.
    """
    X = df[FEATURES].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    clf.fit(X_train, y_train)

    # ROC-AUC
    y_prob = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)

    # Feature importance
    importance = dict(zip(FEATURES, clf.feature_importances_.tolist()))

    # Tree text for inspection
    tree_text = export_text(clf, feature_names=FEATURES)

    # Extract thresholds from first split (dominant signal)
    # The tree encodes the fitted thresholds — use them for the gate
    fitted_thresholds = _extract_thresholds(clf)

    return {
        "auc":                 round(auc, 4),
        "feature_importance":  {k: round(v, 4) for k, v in importance.items()},
        "fitted_thresholds":   fitted_thresholds,
        "tree_text":           tree_text,
        "n_train":             len(X_train),
        "n_test":              len(X_test),
        "clf":                 clf,
    }


def _extract_thresholds(clf: DecisionTreeClassifier) -> dict:
    """Pull the first threshold for each feature from the tree."""
    tree = clf.tree_
    thresholds: dict[str, float] = {}
    for node_id in range(tree.node_count):
        if tree.children_left[node_id] != -1:   # not a leaf
            feat_idx = tree.feature[node_id]
            feat_name = FEATURES[feat_idx]
            thr = round(float(tree.threshold[node_id]), 4)
            if feat_name not in thresholds:
                thresholds[feat_name] = thr
    return thresholds


def data_hash(df: pd.DataFrame) -> str:
    return hashlib.md5(
        pd.util.hash_pandas_object(df).values.tobytes()
    ).hexdigest()[:12]


def save_calibration(result: dict, df: pd.DataFrame, out_path: Path):
    """Save calibration to JSON (excludes the sklearn clf object)."""
    payload = {
        "version":             out_path.stem,
        "fitted_at":           datetime.utcnow().isoformat(),
        "training_set_hash":   data_hash(df),
        "n_samples":           len(df),
        "n_funda":             int((df["label"] == LABEL_FUNDA).sum()),
        "n_trivia":            int((df["label"] == LABEL_TRIVIA).sum()),
        "roc_auc":             result["auc"],
        "feature_importance":  result["feature_importance"],
        "fitted_thresholds":   result["fitted_thresholds"],
        "tree_text":           result["tree_text"],
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved → {out_path}")
    return payload


def load_calibration(path: Path) -> dict:
    """Load a frozen calibration JSON."""
    return json.loads(path.read_text())


def next_version(calibration_dir: Path = CALIBRATION_DIR) -> str:
    existing = sorted(calibration_dir.glob("calibration_v*.json"))
    if not existing:
        return "calibration_v1"
    last = existing[-1].stem  # e.g. "calibration_v3"
    n = int(last.split("v")[-1]) + 1
    return f"calibration_v{n}"


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Fit and freeze gate thresholds.")
    parser.add_argument("--funda",  nargs="+", required=True, help="CSVs with measured signals for FUNDA questions")
    parser.add_argument("--trivia", nargs="+", required=True, help="CSVs with measured signals for TRIVIA questions")
    parser.add_argument("--out",    default=None,             help="Output JSON path (default: auto-versioned)")
    parser.add_argument("--depth",  type=int, default=3,      help="Decision tree max_depth (default 3)")
    args = parser.parse_args()

    funda_paths  = [Path(p) for p in args.funda]
    trivia_paths = [Path(p) for p in args.trivia]

    print("Loading labeled data...")
    df = load_labeled_data(funda_paths, trivia_paths)
    print(f"  {len(df)} samples  ({(df['label']==1).sum()} funda, {(df['label']==0).sum()} trivia)")

    print("\nFitting decision tree...")
    result = fit_calibration(df, max_depth=args.depth)

    print(f"\nROC-AUC : {result['auc']}")
    print(f"Feature importance:")
    for feat, imp in sorted(result["feature_importance"].items(), key=lambda x: -x[1]):
        print(f"  {feat:15s}: {imp:.4f}")
    print(f"\nFitted thresholds: {result['fitted_thresholds']}")
    print(f"\nTree structure:\n{result['tree_text']}")

    if result["auc"] < 0.90:
        print("\nWARNING: AUC < 0.90 — signals may be weak. Do NOT ingest until AUC >= 0.90.")
    else:
        print(f"\n✓ AUC >= 0.90 — calibration looks good.")

    out_path = Path(args.out) if args.out else Path(next_version())
    out_path = out_path.with_suffix(".json")
    save_calibration(result, df, out_path)

    print(f"\nNext: python -m src.pipeline.ingest --calibration {out_path}")


if __name__ == "__main__":
    main()
