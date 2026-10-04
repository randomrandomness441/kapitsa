"""
eval_stage_a.py — can the model find the hook a quizmaster actually used?

THE FAILURE THIS EXISTS TO CATCH
--------------------------------
Ask a model to mine an article and it will always return something. Run those
through the construction judge and several will pass — they are genuinely
funda-shaped. It is tempting to call that success.

It is not. The model can propose four viable-but-shallow hooks while
systematically missing the one good fact in the article, and a judge-pass-rate
metric reports that as 4/4. The judge only asks "is this hook viable", never
"did you find the BEST one".

So Stage A is scored by RECALL@K against the hook a human actually chose:

    of N hooks proposed, is the quizmaster's hook among them?

    recall@1  did its first choice match?
    recall@5  did any of five match?

Reading the result:
    recall@5 high, recall@1 low   finds it, ranks it badly -> sample more
    both low, judge passes lots   THE REAL FAILURE: plausible but shallow
    recall@1 high                 working

Term overlap is a valid matcher here. It is NOT valid for comparing a question
to its context (median 0.23 on genuine pairs, because a funda deliberately
avoids its source's vocabulary) — but a proposed hook and a known hook are both
descriptive prose about the same fact, so they share vocabulary normally.

Run the UNTRAINED baseline before fine-tuning. If training does not beat it,
Stage A is not earning its place.

Usage (repo root):
    python3 -m src.generate.eval_stage_a --baseline --limit 40
    python3 -m src.generate.eval_stage_a --baseline --limit 40 --n-hooks 5
"""

import argparse
import json
import statistics
import urllib.request
from collections import defaultdict

from src.generate.netutil import chunks_for_window, n_tokens
from src.generate.store import get_conn
from src.generate.tier1 import MODEL, OLLAMA, _frac_present, _terms
from src.llm.tagging import TYPE_VOCAB

MATCH_THRESHOLD = 0.40     # frac of the known hook's terms present in a proposal
DEFAULT_N = 5

_SYS = (
    "You are a quizmaster reading source material for a FUNDA question — one where "
    "the solver REASONS to the answer from clues rather than simply recalling a fact.\n"
    "Given the ARTICLE and a required question TYPE, list the {n} most promising hooks: "
    "specific, verifiable, non-obvious facts that could each anchor such a question.\n"
    "Each hook is 1-2 factual sentences drawn ONLY from the article.\n"
    'Output ONLY a JSON array of strings: ["hook one", "hook two", ...]'
)


def propose_hooks(article: str, qtype: str, n: int) -> list[str]:
    """Ask the model for n candidate hooks. Long articles are reduced to the
    chunk richest in that type's material rather than head-truncated."""
    if n_tokens(article) > 7000:
        chunks = chunks_for_window(article, budget_tokens=7000)
        article = chunks[0] if chunks else article
    body = json.dumps({
        "model": MODEL, "stream": False, "think": False,
        "options": {"temperature": 0.7, "num_ctx": 8192, "num_predict": 700},
        "messages": [
            {"role": "system", "content": _SYS.format(n=n)},
            {"role": "user", "content":
                f"TYPE: {qtype} — {TYPE_VOCAB.get(qtype.split('+')[0], '')}\n\n"
                f"ARTICLE:\n{article}"}],
    }).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        raw = json.load(r)["message"]["content"]
    try:
        from src.llm.llm_client import parse_json
        out = parse_json(raw)
        return [str(x) for x in out][:n] if isinstance(out, list) else []
    except Exception:
        # fall back to line-splitting when the model ignores the JSON contract
        return [l.strip(" -*\"") for l in raw.split("\n") if len(l.strip()) > 40][:n]


def matches(proposed: str, known: str) -> float:
    """Does this proposal cover the known hook? Both are prose about the same
    fact, so term overlap is a fair matcher (unlike question-vs-context)."""
    kt = _terms(known)
    return _frac_present(kt, proposed) if kt else -1.0


def run(limit: int, n_hooks: int) -> None:
    conn = get_conn()
    rows = conn.execute("""
        SELECT s.question_id, s.composite_key, s.context, a.text
        FROM seeds s JOIN articles a ON a.url = s.url AND a.status = 'ok'
        WHERE s.grounding >= 0.6 AND LENGTH(a.text) > 2000
        ORDER BY s.question_id
    """).fetchall()
    conn.close()

    # evaluate on the HELD-OUT records only, or the number is meaningless
    try:
        held = {json.loads(l)["qid"] for l in open("data/train/test.jsonl")}
        rows = [r for r in rows if r[0] in held]
        print(f"scoring on the held-out split ({len(rows)} records available)")
    except FileNotFoundError:
        print("WARNING: no data/train/test.jsonl — scoring on ALL records, which "
              "will be optimistic once a model is trained on them")

    rows = rows[:limit]
    if not rows:
        print("nothing to evaluate")
        return
    print(f"proposing {n_hooks} hooks per article with UNTRAINED {MODEL}\n", flush=True)

    at1 = atk = scored = 0
    best_scores, per_type = [], defaultdict(lambda: [0, 0])
    for i, (qid, ck, known, article) in enumerate(rows, 1):
        try:
            hooks = propose_hooks(article, ck or "clue-chain", n_hooks)
        except Exception as e:
            print(f"  #{qid} FAILED {type(e).__name__}", flush=True)
            continue
        if not hooks:
            continue
        scored += 1
        sims = [matches(h, known) for h in hooks]
        best = max(sims) if sims else 0.0
        best_scores.append(best)
        hit1 = sims[0] >= MATCH_THRESHOLD
        hitk = best >= MATCH_THRESHOLD
        at1 += hit1
        atk += hitk
        primary = (ck or "?").split("+")[0]
        per_type[primary][0] += hitk
        per_type[primary][1] += 1
        if i % 10 == 0:
            print(f"  {i}/{len(rows)}  recall@1 {at1/scored:.0%}  "
                  f"recall@{n_hooks} {atk/scored:.0%}", flush=True)

    if not scored:
        print("no records scored")
        return
    print(f"\n{'='*58}")
    print(f"  recall@1        {at1}/{scored} = {at1/scored:.0%}")
    print(f"  recall@{n_hooks}        {atk}/{scored} = {atk/scored:.0%}")
    print(f"  median best-match score {statistics.median(best_scores):.2f}")
    print(f"{'='*58}")
    print("\n  by type (recall@k):")
    for t, (h, n) in sorted(per_type.items(), key=lambda kv: -kv[1][1]):
        if n >= 3:
            print(f"    {t:18} {h}/{n}")
    print("\n  READING: recall@k high but recall@1 low -> ranks badly, sample more.")
    print("           BOTH low -> the model proposes plausible but shallow hooks;")
    print("           that is the failure a judge-pass-rate metric would hide.")


def main():
    p = argparse.ArgumentParser(description="Score Stage A by recall against known hooks.")
    p.add_argument("--baseline", action="store_true", help="score the untrained model")
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--n-hooks", type=int, default=DEFAULT_N)
    a = p.parse_args()
    if not a.baseline:
        p.error("only --baseline is implemented until a fine-tuned adapter exists")
    run(a.limit, a.n_hooks)


if __name__ == "__main__":
    main()
