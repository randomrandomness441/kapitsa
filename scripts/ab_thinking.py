"""ab_thinking.py — does disabling glm-4.5-air's hidden chain-of-thought keep the
enrichment-lift signal while cutting time/tokens?

A/B on the same TEST_SET:
  ON  = current pipeline (thinking enabled, hidden CoT)
  OFF = thinking disabled via {"thinking":{"type":"disabled"}}

Both clue sets feed the SAME real guessing pipeline (blind_guess_batch). The raw
arm is run once and shared, so the only variable between ON and OFF is clue quality.
Diagnostic only; no pipeline code is changed.
"""
import json
import os
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

from src.llm import enrich as E
from src.llm.blind_guess import blind_guess_batch

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
ZAI_KEY = os.environ["ZAI_API_KEY"]

CLUE_SYSTEM = (
    "You write clue chains for quiz answers. For each numbered item, write 2-4 "
    "sentences of contextual clues that let a solver INFER the answer by reasoning "
    "through the latent connections (events, causes, geography, associations). "
    "DO NOT name the answer or use any of its forbidden words. "
    "Return ONLY a JSON array of strings, one clue chain per item, in order."
)


def clue_user(items):
    blocks = []
    for i, it in enumerate(items, 1):
        toks = E._answer_tokens(it["answer"])
        blocks.append(f"{i}. Question: {it['q']}\n   Answer: {it['answer']}\n   Forbidden words: {', '.join(toks)}")
    return "\n\n".join(blocks) + "\n\nReturn ONLY the JSON array now."


def clue_gen(items, thinking: str):
    body = {
        "model": "glm-4.5-air",
        "max_tokens": max(2000, len(items) * (450 if thinking == "on" else 300)),
        "temperature": 0.3,
        "messages": [{"role": "system", "content": CLUE_SYSTEM},
                     {"role": "user", "content": clue_user(items)}],
    }
    if thinking == "off":
        body["thinking"] = {"type": "disabled"}
    req = urllib.request.Request(
        "https://api.z.ai/api/paas/v4/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {ZAI_KEY}", "Content-Type": "application/json"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.load(r)
    except Exception as ex:
        return {"error": f"{type(ex).__name__}: {ex}"}
    dt = time.perf_counter() - t
    u = d.get("usage", {})
    content = d["choices"][0]["message"]["content"] or ""
    chains = E._parse_json_list(content, len(items))
    n_parsed = sum(1 for c in chains if c)
    n_leaked = sum(1 for i, c in enumerate(chains)
                   if c and E._leaks_answer(c, items[i]["answer"]))
    return {"time": dt, "in": u.get("prompt_tokens", 0), "out": u.get("completion_tokens", 0),
            "has_think": "<think>" in content, "n_parsed": n_parsed, "n_leaked": n_leaked,
            "chains": chains}


def lifts(items, chains, raw_p, n=5):
    """Given a clue set + shared raw P, run the clue arm and compute per-question lift."""
    idx = [i for i, c in enumerate(chains)
           if c and not E._leaks_answer(c, items[i]["answer"])]
    P_clue = [None] * len(items)
    if idx:
        sub = [items[i] for i in idx]
        p = blind_guess_batch(
            [f"Context: {chains[i]}\n\n{items[i]['q']}" for i in idx],
            [items[i]["answer"] for i in idx], n=n)
        for j, i in enumerate(idx):
            P_clue[i] = p[j]
    out = []
    for i, it in enumerate(items):
        leaked = i not in idx
        pr = raw_p[i] if not leaked else None
        pc = P_clue[i]
        out.append({"type": it.get("type"), "answer": it["answer"],
                    "leaked": leaked, "P_raw": pr, "P_clue": pc,
                    "lift": (pc - pr) if (pr is not None and pc is not None) else None})
    return out


def by_type(rows):
    d = defaultdict(list)
    for r in rows:
        if r["lift"] is not None:
            d[r["type"]].append(r["lift"])
    return {t: sum(v) / len(v) for t, v in d.items()}


if __name__ == "__main__":
    items = E.TEST_SET
    N = 5

    print("=== generating clues: ON (thinking) ===")
    on = clue_gen(items, "on")
    print(f"  {on['time']:.1f}s  in={on['in']}  out={on['out']}  "
          f"think_block={on['has_think']}  parsed={on['n_parsed']}/{len(items)}  leaked={on['n_leaked']}")

    print("=== generating clues: OFF (thinking disabled) ===")
    off = clue_gen(items, "off")
    if "error" in off:
        print(f"  FAILED: {off['error']}\n  (the thinking-disabled param may not be accepted by this model)")
    else:
        print(f"  {off['time']:.1f}s  in={off['in']}  out={off['out']}  "
              f"think_block={off['has_think']}  parsed={off['n_parsed']}/{len(items)}  leaked={off['n_leaked']}")

    # show the oxygen + Lucknow chains both ways
    print("\n=== sample chains (oxygen / Lucknow) ===")
    for i in (0, 1):
        print(f"  Q{i+1} ({items[i]['answer']})")
        print(f"    ON : {on['chains'][i][:160]}")
        if "chains" in off:
            print(f"    OFF: {off['chains'][i][:160]}")

    # shared raw arm (constant across both)
    print(f"\n=== running shared raw-guess arm + clue arms (N={N}) ===")
    raw_p = blind_guess_batch([it["q"] for it in items], [it["answer"] for it in items], n=N)

    on_rows = lifts(items, on["chains"], raw_p, N)
    off_rows = lifts(items, off.get("chains", [""] * len(items)), raw_p, N) if "chains" in off else None

    print("\n=== per-question lift ===")
    print(f"  {'#':>2} {'type':<20} {'raw':>4} | {'ON_clue':>7} {'ON_lift':>7} | {'OFF_clue':>8} {'OFF_lift':>8}")
    for i in range(len(items)):
        a, b = on_rows[i], off_rows[i] if off_rows else None
        if a["leaked"]:
            print(f"  {i+1:>2} {a['type']:<20} {'LEAK':>4} | {'-':>7} {'-':>7} | {'-':>8} {'-':>8}")
            continue
        oc = f"{a['P_clue']:.2f}"; ol = f"{a['lift']:+.2f}"
        fc = f"{b['P_clue']:.2f}" if (b and not b['leaked']) else ("LEAK" if b and b['leaked'] else "-")
        fl = f"{b['lift']:+.2f}" if (b and b['lift'] is not None) else "-"
        print(f"  {i+1:>2} {a['type']:<20} {a['P_raw']:.2f} | {oc:>7} {ol:>7} | {fc:>8} {fl:>8}")

    print("\n=== mean lift by type ===")
    print(f"  {'type':<22}{'ON':>10}{'OFF':>10}")
    on_t = by_type(on_rows)
    off_t = by_type(off_rows) if off_rows else {}
    for t in ["funda-inferential", "funda-anecdotal", "trivia"]:
        print(f"  {t:<22}{on_t.get(t,0):>+9.2f}{off_t.get(t,0):>+10.2f}")

    print("\n=== verdict ===")
    print(f"  clue-gen time:   ON {on['time']:.1f}s  vs  OFF {off.get('time',0):.1f}s"
          if "time" in off else f"  clue-gen time:   ON {on['time']:.1f}s  (OFF failed)")
    if "out" in off:
        print(f"  clue-gen tokens: ON {on['out']}  vs  OFF {off['out']}  out")
    if off_rows:
        di = on_t.get("funda-inferential", 0) - off_t.get("funda-inferential", 0)
        print(f"  inferential lift: ON {on_t.get('funda-inferential',0):+.2f}  vs  OFF {off_t.get('funda-inferential',0):+.2f}  (delta {di:+.2f})")
