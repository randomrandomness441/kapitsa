"""ab_direct.py — A/B: does the answer-aware REDUCER strip a funda's clue scaffold
faithfully, so clue_lift = P_full - P_direct separates funda from trivia?

Two definitions of the "direct" form are possible:
  - ADD details  (recognizability/fame) — tested before, collapsed: it measures the
    WRONG axis (fame, the same dead axis knowness/P_bare occupies).
  - STRIP clues  (this run) — removes the indirect funda scaffold, leaves the bare ask.
With strip, clue_lift = P_full - P_direct IS the funda detector: a funda's embedded
clues carry it (lift > 0); a trivia question has no scaffold to carry (lift ~ 0).

Same prompt, same guessing model, SHARED P_full — only the direct-gen PROVIDER differs:
Groq (llama-8b, thinking-free) vs z.ai (glm-4.5-air, thinking ON). AR/clue-gen is NOT
re-run here (already validated).

Also runs a larger TRIVIA set sourced from the web, to measure the false-positive rate
of the strip-clues signal on genuine direct-recall trivia.

Diagnostic only. Usage: python ab_direct.py [--n N]
"""
import argparse
import json
import os
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from src.llm import enrich as E
from src.llm.blind_guess import blind_guess_batch

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
GROQ = Groq(api_key=os.environ["GROQ_API_KEY"])
ZAI_KEY = os.environ["ZAI_API_KEY"]

# Trivia controls sourced from the web — clean, unambiguous, direct-recall classics
# (single proper-noun answers). The guesser reliably knows these, so P_full ~ 1, which
# makes them clean negatives for the strip-clues false-positive test.
WEB_TRIVIA = [
    {"type": "trivia", "answer": "Russia",
     "q": "Which country is the largest in the world by area?"},
    {"type": "trivia", "answer": "Tokyo",
     "q": "What is the capital of Japan?"},
    {"type": "trivia", "answer": "Mars",
     "q": "Which planet in our solar system is known as the Red Planet?"},
    {"type": "trivia", "answer": "Venus",
     "q": "What is the only planet that rotates clockwise on its axis?"},
    {"type": "trivia", "answer": "Albert Einstein",
     "q": "Who is considered the father of the theory of relativity?"},
    {"type": "trivia", "answer": "George Washington",
     "q": "Who was the first President of the United States?"},
    {"type": "trivia", "answer": "Charles Darwin",
     "q": "Who wrote On the Origin of Species?"},
    {"type": "trivia", "answer": "Johannes Gutenberg",
     "q": "Who invented the printing press?"},
    {"type": "trivia", "answer": "Beethoven",
     "q": "Who composed the Moonlight Sonata?"},
    {"type": "trivia", "answer": "Leonardo da Vinci",
     "q": "Who painted the Mona Lisa?"},
]

DIRECT_SYSTEM = (
    "You rewrite quiz questions into their PLAIN DIRECT form by STRIPPING AWAY the "
    "indirect clues, story, and descriptive scaffold, leaving ONLY the bare factual "
    "ask. You are given each question AND its Answer so you know what the ask is for.\n"
    "Rules:\n"
    "- If the question has an indirect/descriptive 'funda' scaffold (a story, "
    "anecdote, or chain of clues that makes the answer inferable), REMOVE all of it "
    "and keep only the direct category + ask. Examples: a movie question becomes "
    "'Name the movie.'; a city question becomes 'Name the city.'; a person question "
    "becomes 'Who is the person?'.\n"
    "- If the question is ALREADY a plain direct fact (no scaffold), return it almost "
    "unchanged — do NOT remove anything.\n"
    "- Do NOT state the answer itself or any word derived from it.\n"
    "Output exactly one rewritten question per line, each prefixed by its number "
    "(1 to N)."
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


def direct_gen(items, provider):
    """One prompt, two providers. Groq = llama-8b (thinking-free); zai = glm-4.5-air
    with thinking ON (default — the capable reducer). Returns m parsed strips."""
    user = "\n".join(f"{i+1}. Question: {it['q']}\n   Answer: {it['answer']}"
                     for i, it in enumerate(items)) + \
        "\n\nOutput the numbered rewritten questions now."
    if provider == "groq":
        r = GROQ.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "system", "content": DIRECT_SYSTEM},
                      {"role": "user", "content": user}],
            temperature=0.2, max_tokens=max(400, len(items) * 60))
        raw = r.choices[0].message.content or ""
    else:  # zai, thinking ON (no "thinking":{"type":"disabled"})
        body = json.dumps({
            "model": "glm-4.5-air", "max_tokens": max(2000, len(items) * 400),
            "temperature": 0.3,
            "messages": [{"role": "system", "content": DIRECT_SYSTEM},
                         {"role": "user", "content": user}],
        }).encode()
        req = urllib.request.Request(
            "https://api.z.ai/api/paas/v4/chat/completions", data=body,
            headers={"Authorization": f"Bearer {ZAI_KEY}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=240) as resp:
            d = json.load(resp)
        raw = d["choices"][0]["message"]["content"] or ""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    return _parse_numbered(raw, len(items))


def is_funda(t):
    return bool(t) and t.startswith("funda")


def by_type(rows, key):
    d = defaultdict(list)
    for r in rows:
        v = r[key]
        if v is not None:
            d[r["type"]].append(v)
    return {t: (sum(v) / len(v), min(v), max(v), len(v)) for t, v in d.items()}


def detection(rows, key, thresh):
    """Flag funda = clue_lift(key) >= thresh. Funda = positive class. Rows whose lift
    is None (leaked or missing strip) are unscoreable and excluded."""
    tp = fp = fn = tn = unsc = 0
    for r in rows:
        v = r[key]
        if v is None:
            unsc += 1
            continue
        flagged = v >= thresh
        if is_funda(r["type"]):
            tp += flagged
            fn += (not flagged)
        else:
            fp += flagged
            tn += (not flagged)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return tp, fp, fn, tn, unsc, prec, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()
    N = args.n
    items = E.TEST_SET + WEB_TRIVIA
    m = len(items)
    answers = [it["answer"] for it in items]
    THRESH = 1.0 / N  # smallest nonzero clue_lift at this N -> "strip hurt at all"
    nf = sum(is_funda(it["type"]) for it in items)
    nt = m - nf

    print(f"ab_direct  |  {m} questions ({nf} funda / {nt} trivia)  |  "
          f"N={N}  |  flag funda if clue_lift >= {THRESH:.2f}\n")

    # ── direct-gen (strip-clues): both providers, 1 call each ──
    t = time.perf_counter(); dq_g = direct_gen(items, "groq"); t_ggen = time.perf_counter() - t
    t = time.perf_counter(); dq_z = direct_gen(items, "zai");   t_zgen = time.perf_counter() - t
    leak_g = [bool(d and E._leaks_answer(d, a)) for d, a in zip(dq_g, answers)]
    leak_z = [bool(d and E._leaks_answer(d, a)) for d, a in zip(dq_z, answers)]
    miss_g = [not (d and d.strip()) for d in dq_g]
    miss_z = [not (d and d.strip()) for d in dq_z]

    # ── shared P_full + two P_direct arms (Groq guesser, batched) ──
    t = time.perf_counter(); pf = blind_guess_batch([it["q"] for it in items], answers, n=N); t_full = time.perf_counter() - t
    t = time.perf_counter(); pdg = blind_guess_batch(dq_g, answers, n=N);        t_pg = time.perf_counter() - t
    t = time.perf_counter(); pdz = blind_guess_batch(dq_z, answers, n=N);        t_pz = time.perf_counter() - t

    # ── assemble (P_direct excluded where leaked OR strip missing) ──
    rows = []
    for i, it in enumerate(items):
        P = pf[i]
        Pg = None if (leak_g[i] or miss_g[i]) else pdg[i]
        Pz = None if (leak_z[i] or miss_z[i]) else pdz[i]
        rows.append({
            "n": i + 1, "type": it["type"], "answer": it["answer"], "P_full": P,
            "P_direct_g": Pg, "P_direct_z": Pz,
            "lift_g": (P - Pg) if Pg is not None else None,
            "lift_z": (P - Pz) if Pz is not None else None,
            "reduc_g": (Pg / max(P, 1e-3)) if Pg is not None else None,
            "reduc_z": (Pz / max(P, 1e-3)) if Pz is not None else None,
            "leak_g": leak_g[i], "leak_z": leak_z[i],
            "miss_g": miss_g[i], "miss_z": miss_z[i],
            "direct_g": dq_g[i], "direct_z": dq_z[i],
        })

    # ── per-question trace ──
    print("=== per-question trace (full / direct-P / clue_lift) ===")
    print(f" {'#':>2} {'type':<20} {'full':>4} {'Pdg':>4} {'lg':>6} {'Pdz':>4} {'lz':>6}  answer")
    print("-" * 88)
    for r in rows:
        dg = "LKD" if r["leak_g"] else ("MIS" if r["miss_g"] else f"{r['P_direct_g']:.2f}")
        dz = "LKD" if r["leak_z"] else ("MIS" if r["miss_z"] else f"{r['P_direct_z']:.2f}")
        lg = "   -  " if r["lift_g"] is None else f"{r['lift_g']:+6.2f}"
        lz = "   -  " if r["lift_z"] is None else f"{r['lift_z']:+6.2f}"
        print(f" {r['n']:>2} {r['type']:<20} {r['P_full']:.2f} {dg:>4} {lg} {dz:>4} {lz}  {r['answer']}")

    # ── STRIPPED forms (eyeball strip quality) ──
    print("\n=== STRIPPED forms (eyeball: did the scaffold come off?) ===")
    seen = set()
    show = [i for i in range(m) if is_funda(rows[i]["type"])] + [10, 11, 15, 16, 24]
    for i in ([x for x in show if not (x in seen or seen.add(x))]):
        r = rows[i]
        lg = "  ⚠LEAK" if r["leak_g"] else ("  ⚠MISS" if r["miss_g"] else "")
        lz = "  ⚠LEAK" if r["leak_z"] else ("  ⚠MISS" if r["miss_z"] else "")
        print(f"  Q{r['n']} [{r['type']}] -> {r['answer']}")
        print(f"     FULL    : {items[i]['q'][:96]}")
        print(f"     STRIP_g : {(r['direct_g'] or '(MISSING)')[:96]}{lg}")
        print(f"     STRIP_z : {(r['direct_z'] or '(MISSING)')[:96]}{lz}")

    # ── by-type mean clue_lift (leak/miss excluded) ──
    print("\n=== by-type mean clue_lift = P_full - P_direct  (mean / min-max, n) ===")
    print(f"  {'type':<22}{'GROQ strip':>16}{'Z.AI strip':>16}")
    tg, tz = by_type(rows, "lift_g"), by_type(rows, "lift_z")
    for t in ["funda-inferential", "funda-anecdotal", "trivia"]:
        g = tg.get(t); z = tz.get(t)
        gs = f"{g[0]:+.2f} [{g[1]:+.2f}..{g[2]:+.2f}] n={g[3]}" if g else "   -"
        zs = f"{z[0]:+.2f} [{z[1]:+.2f}..{z[2]:+.2f}] n={z[3]}" if z else "   -"
        print(f"  {t:<22}{gs:>16}{zs:>16}")

    # ── detection summary (TP/FP/FN/TN, precision/recall) ──
    print(f"\n=== detection: funda = positive class, flag if clue_lift >= {THRESH:.2f} ===")
    for label, key in [("GROQ", "lift_g"), ("Z.AI", "lift_z")]:
        tp, fp, fn, tn, unsc, prec, rec = detection(rows, key, THRESH)
        print(f"  {label:<5} TP(funda caught)={tp:<3} FN(funda missed)={fn:<3} | "
              f"FP(trivia flagged)={fp:<3} TN(trivia cleared)={tn:<3} | "
              f"unscoreable={unsc} | prec={prec:.2f} rec={rec:.2f}")

    # ── timing ──
    print("\n=== timing ===")
    print(f"  direct-gen groq : {t_ggen:5.2f}s  (1 call)")
    print(f"  direct-gen zai  : {t_zgen:5.2f}s  (1 call, thinking ON)")
    print(f"  P_full          : {t_full:5.2f}s  (shared, {N} calls)")
    print(f"  P_direct groq   : {t_pg:5.2f}s  ({N} calls)")
    print(f"  P_direct zai    : {t_pz:5.2f}s  ({N} calls)")

    with open("ab_direct_results.json", "w") as f:
        json.dump(rows, f, indent=2)
    print("\n  per-question rows -> ab_direct_results.json")


if __name__ == "__main__":
    main()
