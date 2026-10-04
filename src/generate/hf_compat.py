"""
hf_compat.py — one place for transformers API shape changes.

`tokenizer.apply_chat_template(..., return_tensors="pt")` used to return a plain
tensor. In transformers 5.x it returns a BatchEncoding — a dict-like holding
input_ids and attention_mask. Two consequences, both of which have already cost
time here:

  * len(out) is 2 (its KEYS), so a token-count check silently reported every
    7,000-token article as "2 tokens" and passed
  * out.shape raises AttributeError with an EMPTY message, so generation failed
    on every article with no usable error text

Both call sites now go through encode_chat().
"""

import re

import torch


def encode_chat(tok, messages: list[dict], device, add_generation_prompt: bool = True,
                enable_thinking: bool = False):
    """-> (input_ids, attention_mask) on `device`, whatever the version returns.

    enable_thinking defaults False: Qwen3's template turns reasoning on by
    default, and the fine-tuning data contained no <think> blocks at all. Leaving
    it on made every one of 60 pilot hooks arrive wrapped in an empty
    <think></think>, which both needs stripping and eats the generation budget
    that a long hook needs."""
    kw = {}
    try:                                   # only Qwen-style templates accept it
        out = tok.apply_chat_template(messages, add_generation_prompt=add_generation_prompt,
                                      return_tensors="pt", enable_thinking=enable_thinking)
    except TypeError:
        out = tok.apply_chat_template(messages, add_generation_prompt=add_generation_prompt,
                                      return_tensors="pt")
    if hasattr(out, "input_ids") or isinstance(out, dict):
        ids = out["input_ids"]
        attn = out.get("attention_mask") if hasattr(out, "get") else None
    else:
        ids = out
        attn = None
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    if attn is None:
        attn = torch.ones_like(ids)
    return ids.to(device), attn.to(device)


def n_prompt_tokens(tok, messages: list[dict]) -> int:
    """Token count of a templated conversation — never len() on a BatchEncoding."""
    out = tok.apply_chat_template(messages, tokenize=True)
    if hasattr(out, "input_ids"):
        out = out.input_ids
    elif isinstance(out, dict):
        out = out["input_ids"]
    if out and isinstance(out[0], (list, tuple)):
        out = out[0]
    return len(out)


_THINK = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text: str) -> str:
    """Belt and braces: even with enable_thinking=False some builds emit the tags."""
    return _THINK.sub("", text).strip()
