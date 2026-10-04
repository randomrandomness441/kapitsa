"""
blind_guess.py — Blind guesser with Groq-primary, Cerebras/z.ai-fallback routing.

Groq (llama-3.1-8b-instant, up to 28/min free) is the primary provider. When Groq
hits its rate cap, calls overflow to Cerebras (zai-glm-4.7) and then z.ai
(glm-4.5-air) — z.ai is the LAST-resort fallback so the pay-as-you-go balance is
only touched when Groq is rate-limited. `blind_guess_batch` packs many questions
into one call (one guess per question per sample) to cut call count ~10x while
keeping statistical independence. Routing is thread-safe via a Lock.

No model has internet access during inference — training data only.
This is the sacred constraint: difficulty signal depends on the model being unable
to look up the answer.

Usage (library):
    from src.llm.blind_guess import blind_guess, measure_three_signals

Usage (CLI smoke-test):
    python blind_guess.py "What gas makes up ~21% of Earth's atmosphere?" "Oxygen"
"""

import argparse
import json
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cerebras.cloud.sdk import Cerebras
from dotenv import load_dotenv
from groq import Groq
from rapidfuzz import fuzz

load_dotenv()   # walk-up finds repo-root .env (robust to src/ relocation)

# ── Config ────────────────────────────────────────────────────────────────────
from config import (                                   # frozen — gate calibrated against these
    GUESSER_GROQ_MODEL,
    GUESSER_CEREBRAS_MODEL,
    GUESSER_ZAI_MODEL as ZAI_MODEL,
)
from src.llm.llm_client import LLMError, call_zai as zai_chat

N_SAMPLES      = 4
TEMPERATURE    = 0.8
FUZZY_THRESH   = 80
GROQ_RPM_LIMIT = 28   # stay safely under Groq's 30 RPM free tier

# Opt-in override: GUESSER_PROVIDER=zai routes every guess straight to z.ai
# (glm-4.5-air), bypassing the Groq-primary router to dodge Groq's rate cap.
# Unset → the frozen Groq-primary routing below is unchanged. Deliberate gate
# deviation: measurements must be labelled with the z.ai model, not Groq.
_FORCE_ZAI = os.environ.get("GUESSER_PROVIDER", "").lower() == "zai"

# Which z.ai model the guesser uses. Overridable because glm-4.5-air proved to
# have real blind spots: on 40 trivia it scored 0/40, while glm-4.7 solved 12/40
# (30%) and gemini 8/17 — so "unguessable" was often just 4.5-air not knowing the
# answer, which under-scores P_direct and mislabels trivia as funda.
_ZAI_GUESSER_MODEL = os.environ.get("GUESSER_ZAI_MODEL_OVERRIDE") or ZAI_MODEL

_SYSTEM = "Answer with only the name — 1 to 5 words, no explanation."

BARE_PROMPTS = {
    "default": "Name one well-known thing: a person, place, event, or object.",
}

# ── Rate-aware router ─────────────────────────────────────────────────────────

class _Router:
    """Routes calls to Groq (rate-limited) with Cerebras overflow."""

    def __init__(self):
        self._lock         = threading.Lock()
        self._groq_times: list[float] = []   # sliding window of Groq call timestamps
        self._groq_fn      = None
        self._cerebras_fn  = None
        self._zai_fn       = None
        self._init_clients()

    def _init_clients(self):
        groq_key = os.environ.get("GROQ_API_KEY")
        if groq_key:
            _g = Groq(api_key=groq_key)
            def _groq(prompt, temperature, max_tokens, system):
                r = _g.chat.completions.create(
                    model=GUESSER_GROQ_MODEL,
                    messages=[{"role": "system", "content": system},
                              {"role": "user",   "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return (r.choices[0].message.content or "").strip()
            self._groq_fn = _groq

        cerebras_key = os.environ.get("CEREBRAS_API_KEY")
        if cerebras_key:
            _cb = Cerebras(api_key=cerebras_key)
            def _cerebras(prompt, temperature, max_tokens, system):
                r = _cb.chat.completions.create(
                    model=GUESSER_CEREBRAS_MODEL,
                    messages=[{"role": "system", "content": system},
                              {"role": "user",   "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return (r.choices[0].message.content or "").strip()
            self._cerebras_fn = _cerebras

        zai_key = os.environ.get("ZAI_API_KEY")
        if zai_key:
            # Routed through the shared client so model/thinking/timeout defaults
            # live in ONE place (src/llm/zai_client.py). GLM-4.5 is a hybrid
            # reasoning model — without thinking disabled the whole max_tokens
            # budget goes to reasoning_content and content returns "" (auto-miss).
            def _zai(prompt, temperature, max_tokens, system):
                return zai_chat(system=system, user=prompt, max_tokens=max_tokens,
                                temperature=temperature, model=_ZAI_GUESSER_MODEL,
                                retries=4)   # z.ai DOES 429 under concurrency
            self._zai_fn = _zai

        if not (self._groq_fn or self._cerebras_fn or self._zai_fn):
            raise EnvironmentError(
                "Set ZAI_API_KEY, GROQ_API_KEY, or CEREBRAS_API_KEY in .env")

    def _groq_slot_available(self) -> bool:
        """Sliding-window check: returns True and records timestamp if under limit."""
        now = time.monotonic()
        self._groq_times = [t for t in self._groq_times if now - t < 60]
        if len(self._groq_times) < GROQ_RPM_LIMIT:
            self._groq_times.append(now)
            return True
        return False

    def call(self, prompt: str, temperature: float,
             max_tokens: int = 50, system: str = _SYSTEM) -> tuple[str, str]:
        """Returns (provider_name, response_text). Groq first; Cerebras then z.ai
        only when Groq's 28/min cap is exhausted (preserves the z.ai balance)."""
        if _FORCE_ZAI and self._zai_fn:
            return "zai", self._zai_fn(prompt, temperature, max_tokens, system)
        with self._lock:
            use_groq = self._groq_fn and self._groq_slot_available()
        if use_groq:
            return "groq", self._groq_fn(prompt, temperature, max_tokens, system)
        if self._cerebras_fn:
            return "cerebras", self._cerebras_fn(prompt, temperature, max_tokens, system)
        if self._zai_fn:
            return "zai", self._zai_fn(prompt, temperature, max_tokens, system)
        # Nothing free — wait for the oldest Groq call to age out, then retry.
        with self._lock:
            wait = max(0.5, 60 - (time.monotonic() - self._groq_times[0]) + 0.1)
        time.sleep(wait)
        return self.call(prompt, temperature, max_tokens, system)


_router: _Router | None = None
_router_lock = threading.Lock()

def _get_router() -> _Router:
    global _router
    if _router is None:
        with _router_lock:
            if _router is None:
                _router = _Router()
    return _router


# ── Core helpers ───────────────────────────────────────────────────────────────

def _extract_guess(raw: str) -> str:
    text = raw.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    for pat in (
        r"(?i)^(the answer is|answer:|i think|it('s| is)|my guess is|i believe)[:\s]*",
        r"(?i)^(based on|given that|this (sounds?|seems?|looks?) like)[^,\n]*[,\n]\s*",
        r"(?i)^i('m| am) not (aware|sure|certain)[^.!\n]*[.!\n]?\s*",
        r"(?i)^i don't have (information|knowledge)[^.!\n]*[.!\n]?\s*",
        r"(?i)^no information[^.!\n]*[.!\n]?\s*",
    ):
        text = re.sub(pat, "", text).strip()
    first_line = re.split(r"[\n.!?]", text)[0].strip()
    first_line = re.sub(r"\s*\(.*?\)", "", first_line).strip()
    first_line = re.sub(r"^(the|a|an)\s+", "", first_line, flags=re.IGNORECASE).strip()
    return first_line if first_line else text[:80]


def _fuzzy_match(guess: str, answer: str) -> bool:
    return fuzz.token_set_ratio(guess.lower(), answer.lower()) >= FUZZY_THRESH


# ── Public API ─────────────────────────────────────────────────────────────────

def blind_guess(
    prompt: str,
    answer: str,
    n: int = N_SAMPLES,
    temperature: float = TEMPERATURE,
    model: str = "",        # unused — routing handled by _Router
    verbose: bool = False,
    guess_log: list | None = None,
) -> float:
    """
    Ask the guesser `prompt` n times and return fraction matching `answer`.
    Routes Groq-first; overflows to Cerebras / z.ai only when Groq is capped.

    If `guess_log` is a list, every raw guess is appended as a dict
    {provider, raw, guess, matched} for auditability.
    """
    router = _get_router()
    hits = 0
    attempted = 0          # samples that actually reached the model
    for i in range(n):
        try:
            name, raw = router.call(prompt, temperature)
        except Exception as e:
            # A failed API call is NOT evidence the model got it wrong. Counting
            # it as a miss silently deflates P — z.ai 429s under concurrency once
            # dragged measured trivia P_direct from ~0.52 to ~0.31, which looks
            # exactly like "the model is weaker" but is pure infrastructure noise.
            # Excluded from the denominator instead.
            if verbose:
                print(f"  [{i+1:02d}] API error (not counted): {e}")
            if guess_log is not None:
                guess_log.append({"provider": "error", "raw": "", "guess": "",
                                  "matched": False, "api_error": True})
            continue
        attempted += 1
        guess = _extract_guess(raw)
        matched = _fuzzy_match(guess, answer)
        if matched:
            hits += 1
        if guess_log is not None:
            guess_log.append({"provider": name, "raw": raw, "guess": guess, "matched": matched})
        if verbose:
            mark = "✓" if matched else "✗"
            print(f"  [{i+1:02d}] {mark}  [{name}] guess='{guess}'")

    if attempted == 0:     # every sample failed — no evidence either way
        raise LLMError(f"all {n} guesser samples failed (API errors)")
    return hits / attempted


# ── Batched guessing (many questions packed into one call) ──────────────────────

def _parse_numbered(raw: str, m: int) -> list[str]:
    """Parse 'N. answer' lines into a length-m list ('' where an answer is missing)."""
    out = [""] * m
    for line in raw.splitlines():
        mm = re.match(r"^\s*(\d+)\s*[\).:\-]?\s*(.+)$", line)
        if mm:
            i = int(mm.group(1)) - 1
            if 0 <= i < m:
                out[i] = mm.group(2).strip()
    if not any(out):                       # fallback: assign non-empty lines in order
        lines = [l.strip() for l in raw.splitlines() if l.strip()]
        for i in range(min(m, len(lines))):
            out[i] = lines[i]
    return out


def blind_guess_batch(
    prompts: list[str],
    answers: list[str],
    n: int = N_SAMPLES,
    temperature: float = TEMPERATURE,
    verbose: bool = False,
    guess_log: list | None = None,
) -> list[float]:
    """
    Batched blind guessing. Each of `n` calls asks for ONE guess per prompt (every
    prompt in one request). Returns one P = hits/n per prompt, in input order.

    Independence is preserved: the n samples for a prompt come from n SEPARATE
    calls (one per sample), not from a single correlated response. Batching across
    questions (not samples) is what holds the call count down — N samples for Q
    questions costs N calls total per arm, regardless of Q.
    """
    router = _get_router()
    m = len(prompts)
    hits = [0] * m
    sys_batch = "Answer with only the name — 1 to 5 words, no explanation."
    numbered = "\n".join(f"{i+1}. {p}" for i, p in enumerate(prompts))
    user = (
        f"For EACH numbered question below, give ONE short answer (1-5 words). "
        f"Output exactly one answer per line, each prefixed by its number (1 to {m}). "
        f"Do not explain.\n\n{numbered}\n\nAnswers:"
    )
    max_tokens = max(150, m * 20)
    for s in range(n):
        name, raw = "error", ""                       # timeout/error → misses, never crash
        for attempt in range(3):
            try:
                name, raw = router.call(user, temperature, max_tokens=max_tokens, system=sys_batch)
                break
            except Exception:
                time.sleep(2 * (attempt + 1))
        guesses = _parse_numbered(raw, m)
        for i in range(m):
            g = _extract_guess(guesses[i]) if guesses[i] else ""
            matched = _fuzzy_match(g, answers[i]) if g else False
            if matched:
                hits[i] += 1
            if guess_log is not None:
                guess_log.append({"sample": s + 1, "provider": name, "i": i,
                                  "raw_line": guesses[i], "guess": g, "matched": matched})
            if verbose:
                mark = "✓" if matched else "✗"
                print(f"  [s{s+1}] Q{i+1}: {mark} [{name}] '{g}'")
    return [h / n for h in hits]


def measure_three_signals(
    question_full: str,
    question_direct: str,
    answer: str,
    bare_prompt: str | None = None,
    n: int = N_SAMPLES,
    temperature: float = TEMPERATURE,
    model: str = "",
    verbose: bool = False,
) -> dict:
    """
    Measure P_full, P_direct, P_bare in parallel (3 threads).
    Returns dict with P_full, P_direct, P_bare, reducibility, clue_lift, prior_lift.
    """
    if bare_prompt is None:
        bare_prompt = BARE_PROMPTS["default"]

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_full   = pool.submit(blind_guess, question_full,   answer, n, temperature, model, verbose)
        f_direct = pool.submit(blind_guess, question_direct, answer, n, temperature, model, verbose)
        f_bare   = pool.submit(blind_guess, bare_prompt,     answer, n, temperature, model, verbose)
        p_full   = f_full.result()
        p_direct = f_direct.result()
        p_bare   = f_bare.result()

    reducibility = p_direct / max(p_full, 1e-3)
    clue_lift    = p_full - p_direct
    prior_lift   = p_full - p_bare

    return {
        "P_full":       p_full,
        "P_direct":     p_direct,
        "P_bare":       p_bare,
        "reducibility": reducibility,
        "clue_lift":    clue_lift,
        "prior_lift":   prior_lift,
    }


# ── CLI smoke-test ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Smoke-test the blind guesser.")
    parser.add_argument("question", help="Full question text")
    parser.add_argument("answer",   help="Expected answer")
    parser.add_argument("--n",       type=int,   default=N_SAMPLES)
    parser.add_argument("--temp",    type=float, default=TEMPERATURE)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    router = _get_router()
    has_zai      = router._zai_fn is not None
    has_groq     = router._groq_fn is not None
    has_cerebras = router._cerebras_fn is not None
    print(f"Providers: zai={has_zai}  groq={has_groq}  cerebras={has_cerebras}  (Groq limit: {GROQ_RPM_LIMIT}/min)")
    print(f"Q      : {args.question}")
    print(f"Answer : {args.answer}")
    print(f"N      : {args.n}  |  temp={args.temp}")
    print()

    p = blind_guess(args.question, args.answer, args.n, args.temp, verbose=args.verbose)
    print(f"\nP = {p:.2f}  ({int(p * args.n)}/{args.n} hits)")


if __name__ == "__main__":
    main()
