"""
score_hooks.py — STAGE A: did the model find the hook, given the article?

    article + type  ->  N candidate hooks  ->  is the known hook among them?

TWO MATCHERS, REPORTED SEPARATELY

  lexical   fraction of the known hook's distinctive terms present in the
            proposal (eval_stage_a.matches, threshold 0.40). Kept because it is
            the only metric with continuity to how anything was measured before.

  semantic  a z.ai judge asked plainly whether the two statements assert the same
            fact. This is the honest one.

An embedding matcher (all-MiniLM cosine) was piloted and DROPPED. On 60 real
pairs its same-fact and different-fact distributions overlapped almost entirely
(medians 0.82 vs 0.79) and the best threshold scored exactly the majority-class
base rate — a classifier that has learned nothing. The reason is structural:
every candidate hook comes from the SAME article, so they are all topically
near-identical, and cosine measures topic. Telling "the festival lasts 10 days"
from "the festival centres on Draupadi" needs the claim read, not the subject.

    python3 -m src.generate.score_hooks --hooks hooks_ckpt300.jsonl
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.generate.eval_stage_a import MATCH_THRESHOLD, matches
from src.generate.semantic_match import same_fact


def score(path: Path, semantic: bool = True) -> dict:
    rows = [json.loads(l) for l in path.open() if l.strip().startswith("{")]
    rows = [r for r in rows if r.get("hooks")]
    if not rows:
        print(f"  {path.name}: no hooks"); return {}

    # one flat list so the judge batches 10 at a time across articles
    flat, index = [], []
    for ai, r in enumerate(rows):
        for h in r["hooks"]:
            flat.append((h, r["known_hook"]))
            index.append(ai)
    sem = same_fact(flat) if semantic else [None] * len(flat)

    lex_hit1 = lex_hitk = sem_hit1 = sem_hitk = 0
    per_type = defaultdict(lambda: [0, 0, 0])
    disagree = 0
    for ai, r in enumerate(rows):
        mine = [i for i, a in enumerate(index) if a == ai]
        lex = [matches(flat[i][0], r["known_hook"]) >= MATCH_THRESHOLD for i in mine]
        se = [bool(sem[i]) for i in mine]
        lex_hit1 += lex[0]; lex_hitk += any(lex)
        sem_hit1 += se[0];  sem_hitk += any(se)
        disagree += sum(1 for a, b in zip(lex, se) if a != b)
        t = r["type"].split("+")[0]
        per_type[t][0] += any(lex); per_type[t][1] += any(se); per_type[t][2] += 1

    n = len(rows)
    k = max(len(r["hooks"]) for r in rows)
    print(f"\n  {path.name}   {n} articles, k={k}")
    print(f"  {'':10}{'recall@1':>11}{'recall@k':>11}")
    print(f"  {'lexical':10}{lex_hit1/n:11.1%}{lex_hitk/n:11.1%}")
    if semantic:
        print(f"  {'semantic':10}{sem_hit1/n:11.1%}{sem_hitk/n:11.1%}")
        print(f"  matcher disagreement: {disagree}/{len(flat)} hooks")

    print(f"\n  {'type':18}{'n':>4}{'lex@k':>8}{'sem@k':>8}")
    for t, (l, s, c) in sorted(per_type.items(), key=lambda kv: -kv[1][2]):
        print(f"  {t:18}{c:4}{l/c:8.0%}{s/c:8.0%}")
    return {"lex@1": lex_hit1/n, "lex@k": lex_hitk/n,
            "sem@1": sem_hit1/n, "sem@k": sem_hitk/n, "n": n}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hooks", nargs="+", required=True)
    p.add_argument("--no-semantic", action="store_true")
    a = p.parse_args()
    out = {}
    for h in a.hooks:
        out[h] = score(Path(h), semantic=not a.no_semantic)
    if len(out) > 1:
        print(f"\n  {'run':34}{'lex@1':>8}{'lex@k':>8}{'sem@1':>8}{'sem@k':>8}")
        for k, v in out.items():
            if v:
                print(f"  {Path(k).name:34}{v['lex@1']:8.0%}{v['lex@k']:8.0%}"
                      f"{v['sem@1']:8.0%}{v['sem@k']:8.0%}")


if __name__ == "__main__":
    main()
