"""
zai_client.py — thin alias kept for import stability.

The provider layer now lives in src/llm/llm_client.py (z.ai + Groq + retry +
JSON parsing in one place). This module re-exports the z.ai entry point so
existing imports keep working.
"""

from src.llm.llm_client import LLMError, call_zai

# Back-compat name used by the LLM modules.
zai_chat = call_zai

__all__ = ["zai_chat", "call_zai", "LLMError"]
