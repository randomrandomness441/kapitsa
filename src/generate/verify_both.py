"""
verify_both.py — check generated questions for fabrication with TWO independent
verifiers and compare them.

    LLM (z.ai glm-4.5-air)  extracts the claims AND judges support
    cross-encoder NLI       judges the SAME claims, locally and for free

Extracting claims once and feeding both verifiers the identical list is what
makes this a fair comparison: it isolates the VERIFICATION step. If they were
each allowed to decide what counts as a claim, a disagreement would tell us
nothing about which is the better checker.

WHY BOTH, RATHER THAN PICKING ONE
The LLM handles the awkward text form (placeholders like X and Y, misdirection,
"Name both") that an NLI model was never trained on. The cross-encoder is ~1000x
cheaper, deterministic, and immune to the batch-composition instability that made
the z.ai same-fact matcher unusable earlier (6/8 vs 4/8 on identical pairs).
Where they AGREE, the verdict is trustworthy. Where they disagree is exactly the
set worth reading by hand.

    python3 -m src.generate.verify_both --questions y2_ckpt300.jsonl \\
        --articles data/train/eval_articles.json --limit 40
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.llm.llm_client import call_zai, parse_json

CE_MODEL = "cross-encoder/nli-deberta-v3-base"
WIN, STEP = 800, 400
CE_THRESHOLD = 0.50        # provisional; calibrated against the LLM below
MAX_ARTICLE = 12000
CE_BATCH = 8

SYS = ("You check a quiz question against the source article it was written from.\n"
       "List every FACTUAL CLAIM the question makes — names, dates, numbers, events, "
       "relationships — and for each, say whether the ARTICLE supports it.\n"
       "A claim is supported if the article states it or clearly implies it. Wording "
       "will differ, and should: judge the FACT, not the phrasing.\n"
       "A claim the article never mentions is NOT supported, even if it sounds "
       "plausible or is true in the wider world.\n"
       "Ignore the question's framing, misdirection and instructions to the solver — "
       "those are not factual claims.\n"
       'Output ONLY JSON: {"claims":[{"c":"<claim as a standalone statement>","s":true|false}]}')

_CE = None


def _ce():
    global _CE
    if _CE is None:
        from sentence_transformers import CrossEncoder
        _CE = CrossEncoder(CE_MODEL)
    return _CE


def llm_claims(question: str, article: str):
    """-> [(claim, supported_by_llm)] or None if the call failed."""
    try:
        raw = call_zai(SYS, f"ARTICLE:\n{article[:MAX_ARTICLE]}\n\nQUESTION:\n{question}",
                       max_tokens=700, temperature=0.0)
        claims = parse_json(raw).get("claims", [])
    except Exception:
        return None
    out = [(str(c.get("c", "")).strip(), bool(c.get("s")))
           for c in claims if isinstance(c, dict) and c.get("c")]
    return out or None


def ce_supports(article: str, claims: list[str]) -> list[float]:
    """Max entailment of each claim over the article's passages."""
    ps = [article[i:i + WIN] for i in range(0, max(len(article) - WIN, 1), STEP)][:240]
    if not ps or not claims:
        return [0.0] * len(claims)
    out = []
    for c in claims:
        raw = _ce().predict([(p, c) for p in ps], batch_size=CE_BATCH,
                            show_progress_bar=False)
        e = np.exp(raw - raw.max(axis=1, keepdims=True))
        out.append(float((e / e.sum(axis=1, keepdims=True))[:, 1].max()))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--questions", required=True)
    p.add_argument("--articles", required=True)
    p.add_argument("--limit", type=int, default=40)
    a = p.parse_args()

    arts = {r["qid"]: r["article"] for r in json.loads(Path(a.articles).read_text())}
    rows = [json.loads(l) for l in Path(a.questions).open() if l.strip().startswith("{")]

    agree = both_ok = both_bad = llm_only = ce_only = 0
    q_clean_llm = q_clean_ce = 0
    n_q = n_claims = 0
    disagreements = []

    for r in rows:
        art = arts.get(r["qid"])
        if not art:
            continue
        for it in r.get("items", []):
            q = it.get("question")
            if not q:
                continue
            got = llm_claims(q, art)
            if not got:
                continue
            claims = [c for c, _ in got]
            llm_v = [s for _, s in got]
            ce_s = ce_supports(art, claims)
            ce_v = [s >= CE_THRESHOLD for s in ce_s]

            n_q += 1
            n_claims += len(claims)
            q_clean_llm += all(llm_v)
            q_clean_ce += all(ce_v)
            for c, lv, cv, cs in zip(claims, llm_v, ce_v, ce_s):
                if lv == cv:
                    agree += 1
                    both_ok += lv
                    both_bad += (not lv)
                elif lv and not cv:
                    llm_only += 1
                    disagreements.append(("LLM says OK, CE says NO ", cs, c))
                else:
                    ce_only += 1
                    disagreements.append(("CE says OK, LLM says NO ", cs, c))
            if n_q >= a.limit:
                break
        if n_q >= a.limit:
            break

    print(f"\n  questions checked : {n_q}    claims: {n_claims}")
    print(f"\n  QUESTION-level 'no fabrication'")
    print(f"    LLM verifier          : {q_clean_llm/max(n_q,1):6.1%}")
    print(f"    cross-encoder         : {q_clean_ce/max(n_q,1):6.1%}")
    print(f"\n  CLAIM-level agreement  : {agree/max(n_claims,1):6.1%}")
    print(f"    both say supported   : {both_ok}")
    print(f"    both say NOT         : {both_bad}")
    print(f"    LLM ok / CE no       : {llm_only}")
    print(f"    CE ok / LLM no       : {ce_only}")
    print(f"\n  sample disagreements (the set worth reading by hand):")
    for tag, s, c in disagreements[:8]:
        print(f"    {tag} ce={s:.2f}  {c[:78]}")


if __name__ == "__main__":
    main()
