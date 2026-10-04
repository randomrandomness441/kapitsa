"""
semantic_match.py — does a generated hook state the SAME FACT as the known one?

The existing matcher (eval_stage_a.matches) is lexical: what fraction of the
known hook's distinctive terms literally appear in the proposal. It fails in both
directions, and neither failure is small:

  MISS   "Panaji's name derives from Ponnge Jalli, meaning land that does not flood"
     vs  "The city's name comes from a Konkani phrase for ground that never floods"
         -> same fact, almost no shared terms, scored a miss

  FALSE  "Jinnah defended Master Vithal's right to star in India's first talkie"
     vs  "Jinnah was a prominent Bombay lawyer who later founded Pakistan"
         -> shares Jinnah/Bombay, clears 0.40, completely different fact

So we add a semantic matcher on the project's FROZEN embedder (all-MiniLM-L6-v2,
384-d, cosine — embedding.py), and CALIBRATE its threshold against a z.ai judge
rather than picking a number that feels right. An uncalibrated 0.75 is not an
improvement on an uncalibrated 0.40.

    python3 -m src.generate.semantic_match --pilot hooks.jsonl
"""

import argparse
import json
from pathlib import Path

from src.llm.llm_client import call_zai, parse_json

# 5, not 10: verdicts proved unstable under batching (6/8 vs 4/8 on identical
# pairs at batch 10 vs 1). Smaller batches with longer excerpts trade a little
# cost for a verdict that does not depend on what else was in the call.
BATCH = 5

# CONTAINMENT, not equivalence. The first version asked "do these state the same
# fact?" and told the judge that statements about the same subject differ unless
# they assert the same thing. But a generated hook is usually LONGER than the
# known one and contains it plus extra detail — so under equivalence the honest
# answer is "different", and the matcher scored a near-verbatim pair as a miss.
# What the eval actually asks is: did the model FIND this fact? That is
# directional containment.
SYS = ("You are given a CANDIDATE passage and a TARGET fact.\n"
       "Decide whether the CANDIDATE contains the TARGET fact — whether someone "
       "reading the candidate would learn what the target states.\n"
       "The candidate may be longer and may add other information; that is fine. "
       "Wording may differ completely; judge the content, not the phrasing.\n"
       "Answer true only if the candidate actually conveys the target's claim, "
       "not merely the same subject.\n"
       "For each numbered pair output {\"i\":N,\"s\":true|false}. ONLY a JSON array.")


def same_fact(pairs: list[tuple[str, str]]) -> list[bool | None]:
    """z.ai verdict per pair. None = the call failed (never silently False)."""
    out: list[bool | None] = [None] * len(pairs)
    for s in range(0, len(pairs), BATCH):
        chunk = pairs[s:s + BATCH]
        user = "\n".join(
            f"--- {i} ---\nCANDIDATE: {a[:600]}\nTARGET: {b[:600]}"
            for i, (a, b) in enumerate(chunk, 1))
        try:
            for it in parse_json(call_zai(SYS, user, max_tokens=30 * len(chunk) + 80)):
                if isinstance(it, dict):
                    i = it.get("i")
                    if isinstance(i, int) and 1 <= i <= len(chunk):
                        out[s + i - 1] = bool(it.get("s"))
        except Exception:
            pass
    return out


_EMB = None


def cosines(pairs: list[tuple[str, str]]) -> list[float]:
    """Cosine similarity on the project's frozen embedder — one embedder identity
    across the codebase, not a second private notion of similarity."""
    global _EMB
    if _EMB is None:
        from embedding import get_embedder
        _EMB = get_embedder()
    import numpy as np
    a = _EMB.encode([p[0] for p in pairs], normalize_embeddings=True)
    b = _EMB.encode([p[1] for p in pairs], normalize_embeddings=True)
    return [float(np.dot(x, y)) for x, y in zip(a, b)]


def calibrate(pairs: list[tuple[str, str]], verbose: bool = True) -> dict:
    """Find the cosine threshold that best reproduces the z.ai verdict, and REPORT
    the accuracy there. A threshold without its error rate is just a guess with a
    decimal point."""
    cos = cosines(pairs)
    verdicts = same_fact(pairs)
    data = [(c, v) for c, v in zip(cos, verdicts) if v is not None]
    if not data:
        print("  no usable verdicts"); return {}

    pos = [c for c, v in data if v]
    neg = [c for c, v in data if not v]
    best = (0.0, 0.5)
    for t in [i / 100 for i in range(20, 96)]:
        tp = sum(1 for c in pos if c >= t)
        tn = sum(1 for c in neg if c < t)
        acc = (tp + tn) / len(data)
        if acc > best[0]:
            best = (acc, t)
    acc, tau = best

    if verbose:
        print(f"\n  pairs judged      : {len(data)}  "
              f"(same-fact {len(pos)}, different {len(neg)})")
        if pos:
            print(f"  cosine when SAME  : min {min(pos):.2f}  "
                  f"median {sorted(pos)[len(pos)//2]:.2f}  max {max(pos):.2f}")
        if neg:
            print(f"  cosine when DIFF  : min {min(neg):.2f}  "
                  f"median {sorted(neg)[len(neg)//2]:.2f}  max {max(neg):.2f}")
        print(f"\n  best threshold    : cosine >= {tau:.2f}")
        print(f"  accuracy there    : {acc:.1%}")
        if len(pos) < 5 or len(neg) < 5:
            print("  WARNING: one class has <5 examples — threshold is not "
                  "trustworthy, widen the pilot before using it")
        elif acc < 0.80:
            print("  WARNING: the embedder cannot separate these well; keep the "
                  "lexical matcher as primary and report both")
    return {"threshold": tau, "accuracy": acc, "n": len(data)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", required=True,
                   help="jsonl from gen_hooks.py — pairs each generated hook with its known hook")
    p.add_argument("--limit", type=int, default=60)
    a = p.parse_args()

    pairs = []
    for line in Path(a.pilot).open():
        r = json.loads(line)
        for h in r.get("hooks", []):
            pairs.append((h, r["known_hook"]))
    # stratify across the similarity range so the threshold is not fitted to one
    # end of it — an all-easy pilot yields a threshold that fails on hard pairs
    cos = cosines(pairs)
    order = sorted(range(len(pairs)), key=lambda i: cos[i])
    step = max(1, len(order) // a.limit)
    picked = [pairs[i] for i in order[::step]][: a.limit]
    print(f"  pilot: {len(picked)} pairs stratified across cosine "
          f"{min(cos):.2f}-{max(cos):.2f}")
    calibrate(picked)


if __name__ == "__main__":
    main()
