"""
verify_claims.py — is every factual claim in a generated question supported by
the article it was generated from?

WHY THIS EXISTS
The fine-tuned generator writes well-formed fundas built on invented facts:

    "In 1932, astronomer Carl Sagan..."        Sagan was born in 1934
    "the assassination attempt on Modi in 2015" never happened
    "The author's sister had epilepsy"          Dostoevsky himself had it

Every one of those passes the construction judge, because that judge asks about
MECHANISM (constructed vs recall), not truth. Grounding-by-term-overlap cannot
see them either: a good funda deliberately avoids its source's vocabulary, so
low overlap is expected and indistinguishable from invention.

WHY IT WORKS IN PRODUCTION BUT NOT BACKWARDS
The historical bank was built by reverse-engineering a source from a question,
which is lossy — ~19% of pairs use knowledge no article we found contains. At
GENERATION time the direction reverses: we hand the model an article and ask for
a question from it, so the article is the ground truth by construction and the
check is exact.

WHAT IT DOES NOT DO
Checks claims against THE ARTICLE, not against reality. If the article is wrong,
a false question passes. That is the same standard a human quizmaster works to.

    python3 -m src.generate.verify_claims --questions y2_ckpt300.jsonl --articles eval_articles.json
"""

import argparse
import json
from pathlib import Path

from src.llm.llm_client import call_zai, parse_json

MAX_ARTICLE = 12000       # chars of article per call; p95 of the corpus fits

SYS = ("You check a quiz question against the source article it was written from.\n"
       "List every FACTUAL CLAIM the question makes — names, dates, numbers, events, "
       "relationships — and for each, say whether the ARTICLE supports it.\n"
       "A claim is supported if the article states it or clearly implies it. Wording "
       "will differ, and should: judge the FACT, not the phrasing.\n"
       "A claim the article never mentions is NOT supported, even if it sounds "
       "plausible or is true in the wider world.\n"
       "Ignore the question's framing, misdirection and instructions to the solver — "
       "those are not factual claims.\n"
       'Output ONLY JSON: {"claims":[{"c":"<claim>","s":true|false}]}')


def verify(question: str, article: str) -> dict | None:
    """-> {'claims': [...], 'unsupported': n, 'ok': bool} or None if the call failed.

    None is deliberately not False: a provider failure is not evidence of
    fabrication, and collapsing them would inflate the rejection rate."""
    user = (f"ARTICLE:\n{article[:MAX_ARTICLE]}\n\n"
            f"QUESTION:\n{question}")
    try:
        raw = call_zai(SYS, user, max_tokens=700, temperature=0.0)
        claims = parse_json(raw).get("claims", [])
    except Exception:
        return None
    if not isinstance(claims, list) or not claims:
        return None
    bad = [c for c in claims if isinstance(c, dict) and not c.get("s")]
    return {"claims": claims, "unsupported": len(bad), "ok": not bad,
            "bad": [c.get("c", "") for c in bad]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--questions", required=True, help="jsonl from gen_questions.py")
    p.add_argument("--articles", required=True, help="eval_articles.json")
    p.add_argument("--limit", type=int, default=40)
    a = p.parse_args()

    arts = {r["qid"]: r["article"] for r in json.loads(Path(a.articles).read_text())}
    rows = [json.loads(l) for l in Path(a.questions).open() if l.strip().startswith("{")]

    checked = clean = failed = 0
    total_claims = total_bad = 0
    for r in rows:
        art = arts.get(r["qid"])
        if not art:
            continue
        for it in r.get("items", []):
            q = it.get("question")
            if not q:
                continue
            res = verify(q, art)
            if res is None:
                failed += 1
                continue
            checked += 1
            clean += res["ok"]
            total_claims += len(res["claims"])
            total_bad += res["unsupported"]
            if checked >= a.limit:
                break
        if checked >= a.limit:
            break

    print(f"\n  {Path(a.questions).name}")
    print(f"  questions checked      : {checked}   (call failed {failed})")
    print(f"  fully supported        : {clean/max(checked,1):6.1%}")
    print(f"  claims per question    : {total_claims/max(checked,1):.1f}")
    print(f"  unsupported claim rate : {total_bad/max(total_claims,1):6.1%}")


if __name__ == "__main__":
    main()
