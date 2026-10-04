"""chain_test.py — validate the 4-signal cascade chain on the test set.

Diagnostic only (no pipeline code changed). Measures all four signals on every test
question — P_full, P_direct, P_bare, P_clues — derives reducibility / knowness / AR,
and prints by-type bands so we can see whether the gates separate cleanly. Thresholds
are read OFF the data, not assumed.

direct-gen : Groq llama-3.1-8b, answer-aware (answer in prompt), thinking-free, batched.
guessing   : blind_guess_batch (Groq, N samples, batched across questions).
clue-gen   : enrich.generate_clues_batch (z.ai glm-4.5-air, thinking ON).

Usage: python chain_test.py [--n N]
"""
import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from src.llm import enrich as E
from src.llm.blind_guess import blind_guess_batch, BARE_PROMPTS

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
GROQ = Groq(api_key=os.environ["GROQ_API_KEY"])

DIRECT_SYSTEM = (
    "You rewrite quiz questions to be as directly answerable as possible. For each "
    "numbered item you are given a Question and its Answer. Rewrite the question as "
    "the MOST DIRECT, recognizable plain-recall question asking for that SAME answer — "
    "ADD the answer's well-known identifying details (names, titles, dates, places) so "
    "it can be recalled directly instead of inferred through clues. Do NOT state the "
    "answer itself or any word derived from it. If the question is already a plain "
    "direct fact, keep it nearly unchanged. Output exactly one rewritten question per "
    "line, each prefixed by its number (1 to N)."
)


def _parse_numbered(raw, m):
    out = [""] * m
    for line in raw.splitlines():
        mm = re.match(r"^\s*(\d+)\s*[\).:\-]?\s*(.+)$", line)
        if mm:
            i = int(mm.group(1)) - 1
            if 0 <= i < m:
                out[i] = mm.group(2).strip()
    if not any(out):
        lines = [l.strip() for l in raw.splitlines() if l.strip()]
        for i in range(min(m, len(lines))):
            out[i] = lines[i]
    return out


def direct_gen(items):
    blocks = [f"{i+1}. Question: {it['q']}\n   Answer: {it['answer']}"
              for i, it in enumerate(items)]
    user = "\n".join(blocks) + "\n\nOutput the numbered rewritten questions now."
    r = GROQ.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "system", "content": DIRECT_SYSTEM},
                  {"role": "user", "content": user}],
        temperature=0.2, max_tokens=max(400, len(items) * 60))
    return _parse_numbered(r.choices[0].message.content or "", len(items))


def by_type(rows, key):
    d = defaultdict(list)
    for r in rows:
        v = r.get(key)
        if v is not None:
            d[r["type"]].append(v)
    return {t: (sum(v) / len(v), min(v), max(v), len(v)) for t, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()
    N = args.n
    items = E.TEST_SET
    m = len(items)
    answers = [it["answer"] for it in items]

    print(f"chain_test  |  {m} questions  |  N={N}\n")

    # ── direct-gen (Groq, answer-aware, 1 batched call) ──
    t = time.perf_counter()
    direct_qs = direct_gen(items)
    t_dg = time.perf_counter() - t
    direct_leak = [bool(dq and E._leaks_answer(dq, it["answer"]))
                   for dq, it in zip(direct_qs, items)]

    # ── guessing arms (Groq, batched, N each) ──
    t = time.perf_counter()
    P_full = blind_guess_batch([it["q"] for it in items], answers, n=N)
    t_full = time.perf_counter() - t

    t = time.perf_counter()
    P_direct = blind_guess_batch(direct_qs, answers, n=N)
    t_dir = time.perf_counter() - t

    t = time.perf_counter()
    P_bare = blind_guess_batch([BARE_PROMPTS["default"]] * m, answers, n=N)
    t_bare = time.perf_counter() - t

    # ── clue-gen (z.ai, thinking ON) + clue-guess ──
    t = time.perf_counter()
    clues = E.generate_clues_batch(items)
    t_cg = time.perf_counter() - t
    idx = [i for i, c in enumerate(clues) if c]
    P_clues = [None] * m
    t = time.perf_counter()
    if idx:
        cp = [f"Context: {clues[i]}\n\n{items[i]['q']}" for i in idx]
        pc = blind_guess_batch(cp, [answers[i] for i in idx], n=N)
        for j, i in enumerate(idx):
            P_clues[i] = pc[j]
    t_clue = time.perf_counter() - t

    # ── assemble ──
    rows = []
    for i, it in enumerate(items):
        pf, pd, pb = P_full[i], P_direct[i], P_bare[i]
        rows.append({
            "n": i + 1, "type": it["type"], "answer": it["answer"],
            "P_full": pf, "P_direct": pd, "P_bare": pb, "P_clue": P_clues[i],
            "reduc": pd / max(pf, 1e-3),
            "known": pb,
            "AR": (P_clues[i] - pf) if P_clues[i] is not None else None,
            "dleak": direct_leak[i],
            "direct": direct_qs[i],
        })

    n_dleak = sum(direct_leak)

    # ── per-question trace ──
    print("=== per-question trace ===")
    print(f" {'#':>2} {'type':<20} {'full':>4} {'dir':>4} {'reduc':>6} {'bare':>4} {'known':>5} {'AR':>6}  answer")
    print("-" * 94)
    for r in rows:
        ar = f"{r['AR']:+.2f}" if r['AR'] is not None else "   -  "
        lk = "  LEAK(direct)" if r["dleak"] else ""
        print(f" {r['n']:>2} {r['type']:<20} {r['P_full']:.2f} {r['P_direct']:.2f} "
              f"{r['reduc']:>6.2f} {r['P_bare']:.2f} {r['known']:.2f} {ar:>6}  {r['answer']}{lk}")

    # ── generated direct questions (eyeball wrapper-strip quality) ──
    print("\n=== generated DIRECT questions (eyeball) ===")
    for r in rows:
        flag = "  ⚠ LEAK" if r["dleak"] else ""
        print(f"  Q{r['n']} [{r['type']}] -> {r['answer']}{flag}")
        print(f"     FULL  : {items[r['n']-1]['q'][:100]}")
        print(f"     DIRECT: {(r['direct'] or '(MISSING)')[:100]}")

    # ── by-type bands ──
    print("\n=== by-type bands (mean / min–max, n) ===")
    for key, label in [("reduc", "reducibility = P_direct/P_full"),
                       ("known", "knowness = P_bare"),
                       ("AR", "AR = P_clue - P_full")]:
        print(f"\n  {label}:")
        bands = by_type(rows, key)
        for t in sorted(bands):
            mean, lo, hi, k = bands[t]
            print(f"    {t:<20} mean={mean:+.2f}  [{lo:+.2f} … {hi:+.2f}]  (n={k})")

    # ── timing ──
    print("\n=== timing ===")
    print(f"  direct-gen : {t_dg:5.2f}s  (Groq, 1 call)")
    print(f"  P_full     : {t_full:5.2f}s  (Groq, {N} calls)")
    print(f"  P_direct   : {t_dir:5.2f}s  (Groq, {N} calls)")
    print(f"  P_bare     : {t_bare:5.2f}s  (Groq, {N} calls)")
    print(f"  clue-gen   : {t_cg:5.2f}s  (z.ai, 1 call)")
    print(f"  P_clue     : {t_clue:5.2f}s  (Groq, {N} calls on {len(idx)} non-leaked)")
    tot = t_dg + t_full + t_dir + t_bare + t_cg + t_clue
    print(f"  TOTAL      : {tot:5.2f}s   |  direct-gen leaked {n_dleak}/{m}")

    with open("chain_test_results.json", "w") as f:
        json.dump(rows, f, indent=2)
    print("\n  per-question rows -> chain_test_results.json")


if __name__ == "__main__":
    main()
