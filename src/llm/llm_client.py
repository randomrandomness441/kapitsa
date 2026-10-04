"""
llm_client.py — THE provider layer. Every LLM HTTP call goes through here.

Why this exists (learned the hard way): the request body, retry policy, Groq
client setup and LLM-JSON parsing were each hand-rolled in 4-5 modules. When the
`thinking: disabled` fix landed it reached three z.ai call sites and silently
missed enrich.py — which then burned hidden reasoning tokens (billed at the full
output rate) on ~60% of questions. Same shape of bug for the stray-`]` JSON fix,
which was applied to one parser out of four.

One place to change → every caller inherits it.

    from src.llm.llm_client import call_zai, call_groq, parse_json, LLMError

Design:
  * `with_retry` is the SINGLE backoff policy (was 5 different formulas).
  * `LLMError` distinguishes provider failure from a genuine bug — callers can
    swallow the former without hiding the latter (bare `except Exception` used
    to swallow KeyErrors and typos as if they were rate limits).
  * `parse_json` is the one tolerant parser for LLM output (code fences, prose
    preamble, trailing junk after a balanced value).
"""

import json
import os
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, TypeVar

from dotenv import load_dotenv

load_dotenv()   # repo-root .env — provider keys resolved once, here

from config import GUESSER_ZAI_MODEL, ZAI_CHAT_URL

T = TypeVar("T")


class LLMError(RuntimeError):
    """A provider call failed (rate limit, timeout, bad response). Distinct from
    programming errors, so callers can degrade on THIS without masking real bugs."""


class ProviderExhausted(LLMError):
    """The account has no credit or its quota is spent. Retrying cannot help.

    Its own class because HTTP 429 means two different things and the code path
    for each is opposite. Throttling says slow down and try again; an empty
    account says stop. Treating both as throttling burned five retries per call
    against an account that returned, in the RESPONSE BODY:

        {"error":{"code":"1113","message":"Insufficient balance or no resource
                  package. Please recharge."}}

    Nothing read the body. The failure was diagnosed four times as a concurrency
    problem, and two experiments recorded results that were really "no call
    reached the model"."""


class Truncated(LLMError):
    """The model hit max_tokens. The output is INCOMPLETE, not wrong.

    Its own class because it needs different handling from every other failure:
    a rate limit should be retried unchanged, while a truncation retried
    unchanged just truncates again. The caller either raises the budget or
    records that the result is partial — silently accepting it is what this
    exception exists to prevent.

    Truncation is invisible in the response body: you get a shorter string, and
    nothing downstream can tell "the slide was short" from "the model was cut off
    mid-word". Three slide transcripts lost their closing question mark that way
    and were silently reclassified as not-questions.

    Carries `text` so a caller that genuinely wants the partial output can take
    it deliberately rather than by accident."""

    def __init__(self, label: str, text: str, max_tokens: int):
        super().__init__(f"{label}: hit max_tokens={max_tokens} after "
                         f"{len(text)} chars — output is incomplete")
        self.text = text
        self.max_tokens = max_tokens


# ── Concurrency control: never breach the provider's limit ───────────────────
# MEASURED, not guessed (z.ai publishes no limits — its docs say "refer to
# package benefits" and users report undocumented caps). Empirical probe:
#   glm-4.5-air  5 concurrent -> 10/10 ok
#   glm-4.7      2 concurrent -> ok | 3 -> 50% 429 | 5 -> 80% 429
# This matters because a 429 used to be recorded as "the model answered wrong",
# silently deflating measured P (trivia P_direct read 0.31 instead of ~0.52).
# A semaphore per model keeps in-flight requests under the cap so 429s don't
# happen in the first place; retry-with-backoff is the safety net, not the plan.
MODEL_CONCURRENCY = {
    "glm-4.7":     2,
    "glm-4.6":     2,
    "glm-4.5":     3,
    "glm-4.5-air": 4,
    "glm-5.3":       2,      # unmeasured — conservative until probed
    "glm-5.3-flash": 2,
}
DEFAULT_CONCURRENCY = 2          # unknown model → be conservative
_sems: dict[str, threading.Semaphore] = {}
_sems_lock = threading.Lock()


def _semaphore(model: str) -> threading.Semaphore:
    with _sems_lock:
        if model not in _sems:
            _sems[model] = threading.Semaphore(
                MODEL_CONCURRENCY.get(model, DEFAULT_CONCURRENCY))
        return _sems[model]


# ── Retry: one policy for every provider ──────────────────────────────────────
DEFAULT_RETRIES = 4      # 429s are transient; give them room
BACKOFF_BASE    = 3      # seconds; attempt N waits BACKOFF_BASE * 2**N (capped)
BACKOFF_MAX     = 30


# Provider phrasings for "your account cannot make this call", read from the
# response BODY. The HTTP status is 429 for both this and ordinary throttling.
_EXHAUSTED = ("insufficient balance", "no resource package", "quota exceeded",
              "billing", "recharge", "insufficient_quota", "1113")


def _exhausted_reason(e: Exception) -> str | None:
    """The provider's own words, if it is saying the account is spent."""
    body = ""
    read = getattr(e, "read", None)
    if callable(read):
        try:
            body = read().decode("utf-8", "replace")[:400]
        except Exception:
            body = ""
    haystack = f"{body} {e}".lower()
    return body.strip() or str(e) if any(m in haystack for m in _EXHAUSTED) else None


def _is_rate_limit(e: Exception) -> bool:
    return getattr(e, "code", None) == 429 or "429" in str(e) or "rate" in str(e).lower()


def with_retry(fn: Callable[[], T], retries: int = DEFAULT_RETRIES,
               base: int = BACKOFF_BASE, label: str = "llm") -> T:
    """Run fn with EXPONENTIAL backoff. Rate limits get longer waits than other
    errors — linear backoff on a 429 just re-hits the same wall."""
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return fn()
        except Truncated:
            # Deterministic: the same call truncates at the same place every
            # time. Retrying burns tokens to reproduce the failure, so surface
            # it immediately and let the caller raise the budget.
            raise
        except Exception as e:                      # provider/network failure
            # An empty account cannot be waited out, and 429 covers both cases —
            # so the provider's BODY decides, not the status code.
            reason = _exhausted_reason(e)
            if reason is not None:
                raise ProviderExhausted(f"{label}: {reason}") from e
            last = e
            if attempt < retries:
                wait = min(base * (2 ** attempt), BACKOFF_MAX)
                if _is_rate_limit(e):
                    wait = min(wait * 2, BACKOFF_MAX)
                time.sleep(wait)
    raise LLMError(f"{label} failed after {retries + 1} attempts: "
                   f"{type(last).__name__}: {last}") from last


# ── z.ai ──────────────────────────────────────────────────────────────────────
# Reasoning tokens bill at the full OUTPUT rate (z.ai docs) and none of our calls
# want a visible-answer-preceded-by-monologue, so thinking is disabled globally.
THINKING_DISABLED = {"type": "disabled"}
DEFAULT_TIMEOUT   = 90


def _content(data: dict, label: str, max_tokens: int) -> str:
    """Message content, but ONLY if the model finished on its own terms.

    `finish_reason == "length"` is the provider telling us the output was cut
    off. It is the only signal that distinguishes a short answer from a
    decapitated one, and reading `message.content` without checking it is how
    truncation gets into the data unnoticed."""
    choice = data["choices"][0]
    text = (choice["message"]["content"] or "").strip()
    if choice.get("finish_reason") == "length":
        raise Truncated(label, text, max_tokens)
    return text


def call_zai(system: str, user: str, max_tokens: int, temperature: float = 0.0,
             model: str | None = None, timeout: int = DEFAULT_TIMEOUT,
             retries: int = DEFAULT_RETRIES, thinking: bool = False) -> str:
    """One z.ai chat completion → message content (may be ""). Raises LLMError.

    `thinking` is OFF by default and should stay off for almost everything —
    reasoning tokens bill at the full output rate and are drawn from the same
    max_tokens budget, which is how three slide transcripts were silently
    truncated mid-sentence.

    Turn it on only when the reasoning IS the product. The explanation judge is
    the case that motivated the switch: it asks the model to derive a clue from an
    answer, and returned an empty derivation on 67-79% of clues with thinking
    suppressed — reasoning was being requested and the mechanism for it denied.
    Budget generously when enabling, since thinking consumes the same allowance."""
    key = os.environ.get("ZAI_API_KEY")
    if not key:
        raise LLMError("ZAI_API_KEY not set")
    body = json.dumps({
        "model": model or GUESSER_ZAI_MODEL,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "thinking": {"type": "enabled"} if thinking else THINKING_DISABLED,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
    }).encode()

    name = model or GUESSER_ZAI_MODEL

    def _once() -> str:
        # Hold the per-model slot for the whole request so in-flight count never
        # exceeds the measured cap — prevention, not just recovery.
        with _semaphore(name):
            req = urllib.request.Request(
                ZAI_CHAT_URL, data=body,
                headers={"Authorization": f"Bearer {key}",
                         "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.load(resp)
        return _content(data, f"zai/{name}", max_tokens)

    return with_retry(_once, retries=retries, label=f"zai/{name}")


def call_zai_vision(system: str, user: str, image_path, max_tokens: int,
                    temperature: float = 0.0, model: str | None = None,
                    timeout: int = 180, retries: int = DEFAULT_RETRIES) -> str:
    """One z.ai vision completion over a single image → message content.

    Same endpoint and retry path as call_zai; the only difference is that the
    user message carries an OpenAI-style content array with an inline base64
    image rather than a plain string."""
    import base64
    from config import VLM_MODEL

    key = os.environ.get("ZAI_API_KEY")
    if not key:
        raise LLMError("ZAI_API_KEY not set")
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
    name = model or VLM_MODEL
    body = json.dumps({
        "model": name,
        "max_tokens": max_tokens,
        "temperature": temperature,
        # NOT optional. glm-4.5v is a reasoning model and hidden reasoning tokens
        # are drawn from max_tokens, so without this the VISIBLE transcript is
        # truncated mid-sentence with no error — three slides lost their closing
        # question mark and were silently reclassified as non-questions.
        "thinking": THINKING_DISABLED,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "text", "text": user},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}],
    }).encode()

    def _once() -> str:
        with _semaphore(name):
            req = urllib.request.Request(
                ZAI_CHAT_URL, data=body,
                headers={"Authorization": f"Bearer {key}",
                         "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.load(resp)
        return _content(data, f"zai/{name}", max_tokens)

    return with_retry(_once, retries=retries, label=f"zai/{name}")


# ── Groq ──────────────────────────────────────────────────────────────────────
_groq_client = None


def groq_client():
    """Lazy singleton (was constructed separately in 4 modules)."""
    global _groq_client
    if _groq_client is None:
        from groq import Groq
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise LLMError("GROQ_API_KEY not set")
        _groq_client = Groq(api_key=key)
    return _groq_client


def call_groq(system: str, user: str, model: str, max_tokens: int,
              temperature: float = 0.0, retries: int = DEFAULT_RETRIES) -> str:
    """One Groq chat completion → message content. Raises LLMError."""
    def _once() -> str:
        r = groq_client().chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            temperature=temperature, max_tokens=max_tokens)
        return (r.choices[0].message.content or "").strip()

    return with_retry(_once, retries=retries, label=f"groq/{model}")


# ── LLM-JSON parsing: one tolerant parser ─────────────────────────────────────
_FENCE = re.compile(r"^```[a-z]*|```$", re.MULTILINE)


def parse_json(raw: str) -> Any:
    """Parse JSON out of an LLM response, tolerating the usual mess: code fences,
    prose preamble, and trailing junk after a balanced value (Gemini's stray `]`).
    Raises LLMError on unparseable output."""
    if not raw:
        raise LLMError("empty LLM response")
    text = _FENCE.sub("", raw).strip()
    start = min((i for i in (text.find("["), text.find("{")) if i != -1), default=-1)
    if start == -1:
        raise LLMError(f"no JSON found in response: {text[:80]!r}")
    try:
        # raw_decode stops at the first balanced value and ignores trailing junk
        return json.JSONDecoder().raw_decode(text[start:])[0]
    except json.JSONDecodeError as e:
        raise LLMError(f"malformed JSON: {e} | {text[start:start + 80]!r}") from e
