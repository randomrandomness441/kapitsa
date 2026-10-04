"""
frame_g_test.py — Frame G pilot: is funda/trivia-ness visible in the GEOMETRY
of the answer embedding relative to the question's clause embeddings?

HYPOTHESES UNDER TEST (see the 2026-09-19 theory survey)
  trivia: the answer sits AT a vertex — one clause alone (usually the final
          ask) points at it            -> high `vertex` = max_i cos(eA, e_i)
  funda:  the answer lies BETWEEN clauses — only an affine combination of
          clause embeddings recovers it -> high `G` = joint_R2 - best_single_R2

DECOMPOSITION: sentence/bullet split. Deliberately crude and unbiased — no LLM
in the loop for Frame G; a canonical LLM decomposition belongs to Frame I.

LABELS: only human-adjudicated items (user calls, Sept 15-18):
  funda  = Major's text-only gold fundas + Kota Factory (bank version)
  trivia = 7 adjudicated bank SATISFIES + 14 adjudicated padded items
Anagram fundas (the predicted blind spot) do not exist in this key — noted.

    python3 -m scripts.frame_g_test
"""

import json
import re
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

_EMB = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# ── the adjudicated answer key ────────────────────────────────────────────────

def load_key():
    funda, trivia = [], []   # (label, question_text, answer)

    # funda: Major's text-only (marker pass validated against vision on the 7
    # SATISFIES; the text-only arm scored 15/15 and carries no image pivot)
    PAT = re.compile(r'image|follows|this gentleman|these objects|this '
                     r'institution|painting|poster|logo|jersey|kit|screenshot|'
                     r'photograph|this image|the picture|comic|cover', re.I)
    major = json.loads(Path("data_gold/major_questions.json").read_text())
    for x in major:
        if not PAT.search(x["question"]):
            funda.append((x["question"], x["answer"]))

    # bank pilot manifest: Kota Factory = funda (user call), the 7 = trivia
    man = json.loads(Path("data_gold/bank_pilot/funda_200_manifest.json")
                     .read_text())["items"]
    TRIVIA_BANK = {"MARGARET SMITH COURT", "Alan Walker", "Casterly Rock",
                   "Thoros of Myr", "Palio di Siena", "The Wedding Filmer"}
    for m in man:
        a = m["answer"]
        if "Kota Factory" in a:
            funda.append((m["question"], a))
        elif any(t.lower() in a.lower() for t in TRIVIA_BANK):
            # Patakha Guddi / Wedding Filmer answers carry movie+sequence text
            trivia.append((m["question"], a))

    # adjudicated padded trivia (both rounds; user: pure recall / not funda)
    WANTED = {"Wilson", "Newton and Leibnitz", "1980", "Victoria",
              "Human Transmutation", "1 4 6 4 1", "Taking his D'k tahg",
              "Episode III", "Television Remote", "Markup Language",
              "An improvement to the Fast Fourier", "The Joker", "Insects",
              "Disguiser"}
    seen = set()
    for line in open("data_gold/bank_trivia_padded_v2.jsonl"):
        r = json.loads(line)
        if r["qid"] in seen:
            continue
        if r["answer"] in WANTED:
            trivia.append((r["padded"], r["answer"]))
            seen.add(r["qid"])
    return funda, trivia


# ── the G quantities ──────────────────────────────────────────────────────────

def clauses(text: str) -> list[str]:
    parts = re.split(r"\s*[•*\-]\s+|\.\s+", text)
    return [p.strip(" .") for p in parts if len(p.strip(" .")) >= 15]


def g_scores(question: str, answer: str) -> dict:
    cs = clauses(question)
    if len(cs) < 2:
        return {"vertex": np.nan, "G": np.nan, "n": len(cs)}
    vecs = _EMB.encode(cs + [answer], normalize_embeddings=True)
    X, a = np.array(vecs[:-1]), vecs[-1]
    cos = X @ a
    vertex = float(cos.max())
    best_single = float(cos.max() ** 2)
    # ridge on clause weights: eA ≈ Σ w_i e(f_i)  ->  solve (X Xᵀ + λI) w = X a
    n = X.shape[0]
    w = np.linalg.solve(X @ X.T + np.eye(n) * 0.1, X @ a)
    resid = a - X.T @ w
    joint_r2 = float(1 - resid @ resid / (a @ a))
    return {"vertex": vertex, "G": joint_r2 - best_single,
            "joint_r2": joint_r2, "n": len(cs)}


def auc(scores_a, scores_b) -> float:
    """P(score_a > score_b), rank-based (Mann-Whitney AUC)."""
    allv = [(v, 1) for v in scores_a] + [(v, 0) for v in scores_b]
    allv.sort()
    ranks, i = [], 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2          # average rank, 1-based
        for k in range(i, j):
            ranks.append((r, allv[k][1]))
        i = j
    n1, n0 = len(scores_a), len(scores_b)
    sum1 = sum(r for r, g in ranks if g)
    return (sum1 - n1 * (n1 + 1) / 2) / (n1 * n0)


def main() -> None:
    funda, trivia = load_key()
    print(f"answer key: {len(funda)} funda, {len(trivia)} trivia")

    rows = []
    for label, pop in [("funda", funda), ("trivia", trivia)]:
        for q, a in pop:
            s = g_scores(q, a)
            if not np.isnan(s["G"]):
                rows.append((label, s["vertex"], s["G"], a[:34]))

    f = [r for r in rows if r[0] == "funda"]
    t = [r for r in rows if r[0] == "trivia"]
    print(f"scored: {len(f)} funda, {len(t)} trivia (n<2-clause items dropped)")
    print()
    print(f"  vertex   funda mean {np.mean([r[1] for r in f]):.3f}   "
          f"trivia mean {np.mean([r[1] for r in t]):.3f}")
    print(f"  AUC vertex(funda>trivia): {auc([r[1] for r in f], [r[1] for r in t]):.2f}"
          f"   [trivia should have HIGHER vertex -> want AUC ~0]")
    print(f"  AUC G(funda>trivia):      {auc([r[2] for r in f], [r[2] for r in t]):.2f}"
          f"   [funda should have HIGHER G -> want AUC ~1]")
    print()
    print("  per-item (sorted by G):")
    for label, v, g, a in sorted(rows, key=lambda r: -r[2]):
        print(f"    {label:6}  vertex {v:.2f}  G {g:+.2f}   {a}")


if __name__ == "__main__":
    main()
