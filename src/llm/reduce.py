"""
reduce.py — Generate Q_direct: the bare factual spine of a question.

Uses llama-3.3-70b-versatile via Groq API (fast, instruction-following).
The ANSWER is never passed here — leaking the answer produces a Q_direct
that's too easy and misclassifies funda as trivia.

Rules enforced by the prompt (see docs/design/funda_classification.md §1):
    1. No answer leakage — reduce from question text ONLY
    2. Keep the factual spine, drop wordplay / atmosphere / flourish
    3. Most direct form — shortest standalone factual question with the same answer
    4. Don't invent constraints not in the text

Usage (library):
    from src.llm.reduce import reduce_question

Usage (CLI smoke-test):
    python reduce.py "Which monthly fashion publication has a name meaning something fashionable at any given point?"
"""

import argparse
import json
import os
import re
import time
import urllib.request
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

load_dotenv()   # walk-up finds repo-root .env (robust to src/ relocation)

# ── Config ─────────────────────────────────────────────────────────────────────
from config import REDUCER_MODEL   # frozen — gate calibrated against this reducer
from src.llm.llm_client import LLMError, call_groq, call_zai

# Deliberate gate deviation (user-approved 2026-07-26): GLM as PRIMARY reducer.
# REDUCER_MODEL is sacred; this override is env-gated so the frozen default holds
# unless explicitly enabled. Driven by throughput (z.ai has no rate cap) and the
# measured echo bug (Groq returned Q_direct = Q for 6/8 sample questions). The
# reducer is answer-BLIND either way, so answer-leakage risk is unchanged.
_FORCE_ZAI_REDUCER = os.environ.get("REDUCER_PROVIDER", "").lower() == "zai"

_SYSTEM = """\
You reduce quiz questions to their bare factual spine.

Rules — follow ALL of them:
1. Work from the question text ONLY. You do not know and must not guess the answer.
2. Output the shortest standalone factual question that has the same answer as the original.
3. Strip: wordplay, atmosphere, "aptly named", "fittingly called", historical narrative, \
   analogies, flourishes, and connective framing. Keep ONLY the core factual constraint(s) \
   that uniquely identify the answer.
4. Do NOT add constraints that are not in the original question text.
   Wrong: "what fashion magazine whose name means 'fashionable'" (smuggles the clue back)
   Right: "what fashion magazine" (bare spine from "monthly fashion publication")
5. NEVER echo the question. Your output must be substantially shorter and reworded. \
   If your draft is near-identical to the input, you have failed — rewrite it as a tight \
   factual question.
6. Output ONLY the reduced question — no explanation, no preamble, no answer."""

_USER_TEMPLATE = "Reduce this question to its bare factual spine (do NOT echo it — reword tightly):\n\n{question}"

_LABEL_PREFIX = re.compile(
    r"(?i)^(reduced(\s+question)?|q_?direct|bare spine|answer)[:\s]+")


def _clean_reduced(raw: str) -> str:
    """Shared post-processing for both provider paths: strip a leading label,
    then ensure the result is a question of reasonable length."""
    text = _LABEL_PREFIX.sub("", raw or "").strip()
    if not text:
        return ""
    if not text.endswith("?"):
        text = text.rstrip(".") + "?"
    return text if len(text.split()) >= 5 else ""


def _zai_reduce(prompt: str, retries: int = 2) -> str:
    """GLM reducer (z.ai, no rate cap) — env-gated override of the frozen Groq
    reducer. Answer-blind, same prompt + rules. thinking disabled so the budget
    lands in the visible output."""
    try:
        raw = call_zai(system=_SYSTEM, user=prompt, max_tokens=120,
                       temperature=0.1, retries=retries)
    except LLMError as e:
        print(f"  [_zai_reduce] {e}")              # degrade, don't crash the run
        return prompt
    return _clean_reduced(raw) or prompt


def reduce_question(
    question: str,
    model: str = REDUCER_MODEL,
    max_retries: int = 2,
) -> str:
    """
    Generate Q_direct for a question using Groq.

    Args:
        question:    Full original question text (answer NOT passed).
        model:       Groq model ID.
        max_retries: Retry attempts if output looks malformed.

    Returns:
        Q_direct string — the bare factual spine.
    """
    prompt = _USER_TEMPLATE.format(question=question)

    if _FORCE_ZAI_REDUCER:
        return _zai_reduce(prompt)

    try:
        raw = call_groq(system=_SYSTEM, user=prompt, model=model,
                        max_tokens=120, temperature=0.1, retries=max_retries)
    except LLMError:
        return question                            # give up → keep original as Q_direct
    return _clean_reduced(raw) or question


def reduce_batch(questions: list[str], model: str = REDUCER_MODEL) -> list[str]:
    """Reduce a list of questions. Returns Q_direct for each, in order."""
    return [reduce_question(q, model) for q in questions]


# ── CLI smoke-test ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Smoke-test Q_direct generation.")
    parser.add_argument("question", help="Full question text (do NOT pass the answer)")
    parser.add_argument("--model", default=REDUCER_MODEL)
    args = parser.parse_args()

    print(f"Model   : {args.model}")
    print(f"Q_full  : {args.question}")
    print()
    q_direct = reduce_question(args.question, args.model)
    print(f"Q_direct: {q_direct}")


if __name__ == "__main__":
    main()
