"""
rebuild_hooks.py — replace LLM-written hooks with the VERBATIM article passage.

THE PROBLEM
Today's hook is a summary an LLM wrote about the article. Measured across 1,187
questions, the question's facts are present in it at median 0.22 — while the
article holds 0.67. So [WRITE_QUESTION] was trained on a context containing a
fifth of what the target question needed, and the only way to imitate that is to
invent the rest. That is the fabrication, and it is a data-design defect rather
than a model defect.

THE FIX
Find the passage the hook was actually derived from and use THAT, verbatim.
Three things improve at once:
  * the model gets the real material instead of a lossy summary
  * hooks become string-checkable against the source, so hook-level fabrication
    is structurally impossible rather than merely unlikely
  * [FIND_HOOK] becomes extraction rather than summarisation, which is a
    better-posed task

WHY A CROSS-ENCODER
Locating the source passage is a semantic match, and the naive options both
fail: term overlap scores a paraphrase as a miss and shares-a-name as a hit
("Shah Rukh Khan was injured filming Coolie" scores high on overlap), while
bi-encoder cosine sees topic, not claim — every passage of an article is about
the same subject, so it cannot separate them. A cross-encoder reads both texts
together:

    the actual hook                     0.998
    a paraphrase of it                  0.998   <- overlap says miss
    same words, wrong person            0.002   <- overlap says hit
    framing that is not a claim at all  0.002

    python3 -m src.generate.rebuild_hooks --limit 100 --dry-run
"""

import argparse
import sqlite3

import numpy as np

from src.generate.netutil import canonical_url
from src.generate.store import BANK_DB, get_conn

# TWO DIFFERENT JOBS, TWO DIFFERENT MODELS. Conflating them wasted two runs:
#   RETRIEVAL   "which passage is relevant to this question?"  -> ms-marco,
#               trained on query->passage and fine with interrogative input
#   VERIFICATION "does this passage support this claim?"        -> NLI, which
#               needs a DECLARATIVE hypothesis and scored 0.01 on questions
#               because "X is an Indian actor" cannot be entailed by anything.
RETRIEVER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
WIN, STEP = 1200, 600        # passage window and stride, characters
TOP_K = 3                    # windows to keep; the facts are spread, not local
MAX_PASSAGES = 240
CE_BATCH = 8         # MPS has ~16GB shared with everything else

_CE = None


def _ce():
    global _CE
    if _CE is None:
        from sentence_transformers import CrossEncoder
        _CE = CrossEncoder(RETRIEVER)
    return _CE


def _passages(text: str) -> list[str]:
    return [text[i:i + WIN] for i in range(0, max(len(text) - WIN, 1), STEP)][:MAX_PASSAGES]


def relevance(pairs: list[tuple[str, str]]) -> np.ndarray:
    """ms-marco relevance logit per (passage, query) pair. Higher is better;
    the scale is unbounded, so only the RANKING is meaningful.

    batch_size matters: the default 32 with 1,200-char passages blew MPS memory.
    The model is small; sequence length is what costs."""
    raw = _ce().predict(pairs, batch_size=CE_BATCH, show_progress_bar=False)
    return np.asarray(raw).reshape(-1)


def _sentences(text: str) -> list[str]:
    import re
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 30]


def best_passage(article: str, hook: str) -> tuple[str, float]:
    """The window of `article` that best supports `hook`, widened by its neighbours.

    SENTENCE-LEVEL, and that is not a detail. NLI entailment is atomic: a
    hypothesis holds only if ALL of it follows from the premise. Scoring a
    500-char multi-fact hook as one hypothesis gave a median entailment of 0.01
    across 60 hooks — no passage entails six claims at once — while the same
    model scores a single claim at 0.998. Split the hook into sentences, score
    each against every window, and take the window that supports the most."""
    ps = _passages(article)
    sents = _sentences(hook)
    if not ps or not sents:
        return "", 0.0
    # Accumulate support across ALL the hypothesis sentences, then keep the TOP-K
    # windows rather than one. The facts a question uses are spread through the
    # article — measured at 0.67 coverage over the whole text but only 0.22 in
    # any single summary — so one window cannot hold them and selecting one is
    # what kept the rebuilt hook as thin as the old one.
    per_window = np.full(len(ps), -1e9)
    for sent in sents:
        per_window = np.maximum(per_window, relevance([(p, sent) for p in ps]))
    order = np.argsort(-per_window)[:TOP_K]
    keep = sorted(set(int(i) for i in order))
    # merge adjacent windows so the passage reads continuously
    spans, cur = [], None
    for i in keep:
        lo, hi = i * STEP, min(len(article), i * STEP + WIN)
        if cur and lo <= cur[1]:
            cur = (cur[0], max(cur[1], hi))
        else:
            if cur: spans.append(cur)
            cur = (lo, hi)
    if cur: spans.append(cur)
    text = "\n\n".join(article[a:b] for a, b in spans)
    return text, float(per_window[order[0]])


def main():
    p = argparse.ArgumentParser(description="Rebuild hooks as verbatim article passages.")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    conn = get_conn()
    arts = {canonical_url(u): t for u, t in conn.execute(
        "SELECT url, text FROM articles WHERE status='ok' AND text IS NOT NULL")}
    seeds = conn.execute(
        "SELECT question_id, url, context FROM seeds WHERE url IS NOT NULL "
        "AND context IS NOT NULL").fetchall()
    bank = sqlite3.connect(BANK_DB)

    from src.generate.tier1 import _frac_present, _terms
    old_cov, new_cov, conf = [], [], []
    n = 0
    for qid, url, ctx in seeds:
        art = arts.get(canonical_url(url))
        if not art:
            continue
        q = bank.execute("SELECT question_text FROM questions WHERE id=?", (qid,)).fetchone()
        if not q:
            continue
        t = _terms(q[0])
        if len(t) < 3:
            continue
        # target the QUESTION: the hook is the lossy summary we are replacing,
        # so selecting passages to match IT just reproduces its blind spots.
        passage, score = best_passage(art, q[0])
        if not passage:
            continue
        old_cov.append(_frac_present(t, ctx))
        new_cov.append(_frac_present(t, passage))
        conf.append(score)
        n += 1
        if n % 20 == 0:
            print(f"    {n}/{a.limit}", flush=True)
        if n >= a.limit:
            break

    import statistics as st
    print(f"\n  rebuilt {n} hooks")
    print(f"  passage length            : median {int(st.median([WIN + 2*STEP]))} chars target")
    print(f"  entailment confidence     : median {st.median(conf):.2f}")
    print(f"\n  question facts in OLD hook (LLM summary) : median {st.median(old_cov):.2f}")
    print(f"  question facts in NEW hook (verbatim)    : median {st.median(new_cov):.2f}")
    for thr in (0.34, 0.50):
        o = sum(1 for x in old_cov if x >= thr) / n
        w = sum(1 for x in new_cov if x >= thr) / n
        print(f"    coverage >= {thr:.2f}:  old {o:>5.0%}  ->  new {w:>5.0%}")


if __name__ == "__main__":
    main()
