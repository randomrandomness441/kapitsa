"""analyze_calls.py — per-call time + token breakdown for the enrichment pipeline.

Diagnostic only. Replicates the three real call shapes with timing + usage capture,
at 1-question and 16-question sizes, so we can see exactly where time/tokens go.
Does NOT import or modify the pipeline; it rebuilds the same prompts the pipeline
sends (clue-gen system/user from enrich.generate_clues_batch, guess prompts from
blind_guess_batch) and calls the providers directly.

Total pipeline = 1 clue-gen call + N raw-guess + N clue-guess = 2N+1 calls,
INDEPENDENT of question count. So per-call cost is measured once and multiplied.
"""
import json
import os
import time
import urllib.request
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from src.llm import enrich as E

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
GROQ = Groq(api_key=os.environ["GROQ_API_KEY"])
ZAI_KEY = os.environ["ZAI_API_KEY"]


def zai(system, user, max_tokens, temperature=0.3):
    body = json.dumps({
        "model": "glm-4.5-air", "max_tokens": max_tokens, "temperature": temperature,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }).encode()
    req = urllib.request.Request(
        "https://api.z.ai/api/paas/v4/chat/completions", data=body,
        headers={"Authorization": f"Bearer {ZAI_KEY}", "Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.load(r)
    dt = time.perf_counter() - t
    u = d.get("usage", {})
    return dt, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), d["choices"][0]["message"]["content"]


def groq(system, user, max_tokens, temperature=0.8):
    t = time.perf_counter()
    r = GROQ.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature, max_tokens=max_tokens)
    dt = time.perf_counter() - t
    return dt, r.usage.prompt_tokens, r.usage.completion_tokens


# ── Rebuild the exact prompts the pipeline sends ──────────────────────────────
CLUE_SYSTEM = (
    "You write clue chains for quiz answers. For each numbered item, write 2-4 "
    "sentences of contextual clues that let a solver INFER the answer by reasoning "
    "through the latent connections (events, causes, geography, associations). "
    "DO NOT name the answer or use any of its forbidden words. "
    "Return ONLY a JSON array of strings, one clue chain per item, in order."
)
GUESS_SYSTEM = "Answer with only the name — 1 to 5 words, no explanation."


def clue_user(items):
    blocks = []
    for i, it in enumerate(items, 1):
        toks = E._answer_tokens(it["answer"])
        blocks.append(f"{i}. Question: {it['q']}\n   Answer: {it['answer']}\n   Forbidden words: {', '.join(toks)}")
    return "\n\n".join(blocks) + "\n\nReturn ONLY the JSON array now."


def guess_user(prompts):
    numbered = "\n".join(f"{i+1}. {p}" for i, p in enumerate(prompts))
    return (f"For EACH numbered question below, give ONE short answer (1-5 words). "
            f"Output exactly one answer per line, each prefixed by its number (1 to {len(prompts)}). "
            f"Do not explain.\n\n{numbered}\n\nAnswers:")


def show(label, dt, pt, ct):
    print(f"  {label:<28} {dt:6.2f}s   in={pt:>5}  out={ct:>5}  total={pt+ct:>6}")


def scenario(name, items):
    print(f"\n===== {name}  ({len(items)} question{'s' if len(items)!=1 else ''}) =====")
    # 1. clue-gen (z.ai) — ONE call regardless of question count
    cuser = clue_user(items)
    cmax = max(2000, len(items) * 450)
    cdt, cpt, cct, craw = zai(CLUE_SYSTEM, cuser, cmax)
    show("clue-gen  [z.ai]", cdt, cpt, cct)
    chains = E._parse_json_list(craw, len(items))
    valid = [(it, ch) for it, ch in zip(items, chains) if ch]
    # 2. raw-guess (Groq) — one representative call
    ruser = guess_user([it["q"] for it, _ in valid])
    rmax = max(150, len(valid) * 20)
    rdt, rpt, rct = groq(GUESS_SYSTEM, ruser, rmax)
    show("raw-guess [groq] (per call)", rdt, rpt, rct)
    # 3. clue-guess (Groq) — one representative call
    clue_prompts = [f"Context: {ch}\n\n{it['q']}" for it, ch in valid]
    guser = guess_user(clue_prompts)
    gdt, gpt, gct = groq(GUESS_SYSTEM, guser, rmax)
    show("clue-guess[groq] (per call)", gdt, gpt, gct)
    return dict(cdt=cdt, cpt=cpt, cct=cct, rdt=rdt, rpt=rpt, rct=rct,
                gdt=gdt, gpt=gpt, gct=gct, nq=len(valid))


def totals(s, n=5):
    """Total for a real pipeline run at N samples = 1 clue-gen + N raw + N clue."""
    t = s["cdt"] + n * s["rdt"] + n * s["gdt"]
    pin = s["cpt"] + n * s["rpt"] + n * s["gpt"]
    pout = s["cct"] + n * s["rct"] + n * s["gct"]
    zai_out = s["cct"]                      # the only paid (z.ai) spend
    print(f"  TOTAL @ N={n}: {t:6.1f}s   "
          f"in={pin}  out={pout}  |  z.ai out(paid)={zai_out}  groq calls={2*n} (free)")


if __name__ == "__main__":
    s1 = scenario("SINGLE QUESTION", E.TEST_SET[:1])
    s16 = scenario("FULL SMOKE SET", E.TEST_SET)
    print("\n===== PROJECTED FULL-RUN TOTALS (per-call cost x N samples) =====")
    print(" single question:")
    totals(s1, n=5)
    print(" full 16-question set:")
    totals(s16, n=5)
