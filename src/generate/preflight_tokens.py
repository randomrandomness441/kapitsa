"""
preflight_tokens.py — refuse to train if any example would be silently truncated.

Runs ON the training box, because it needs the REAL tokenizer and the REAL chat
template. Everything else measures a proxy:

  * audit_pairs.py counts tokens with a generic tokenizer and no template
  * the chat template ADDS tokens per example (role markers, BOS/EOS), so the
    true length is always higher than the audit's figure

Truncation is silent — no error, no warning, and the loss curve looks normal —
and it is not random about WHICH examples it damages. Hook position is median
13% into the article, so anything that gets cut is a hook the quizmaster had to
read deep to find: the hardest and most valuable examples in the set. Cutting
them teaches the model to state facts that were not in its input.

cutoff_len is read from the YAML rather than hardcoded, so this check cannot
drift away from the config it is guarding.

    python3 preflight_tokens.py --config <yaml> --data <alpaca dir>
"""

import argparse
import json
import re
import sys
from pathlib import Path


def _ids(out):
    """apply_chat_template returns a bare list on some transformers versions and
    a BatchEncoding dict on others; len() of the dict is 2 (its keys), which is
    how this check once certified a 30k-character article as 2 tokens."""
    if hasattr(out, "input_ids"):
        out = out.input_ids
    elif isinstance(out, dict):
        out = out["input_ids"]
    if out and isinstance(out[0], (list, tuple)):
        out = out[0]
    return out


def read_cutoff(config: Path) -> tuple[str, int]:
    """Pull model + cutoff_len out of the YAML without needing a yaml package."""
    text = config.read_text()
    cut = re.search(r"^cutoff_len:\s*(\d+)", text, re.M)
    mdl = re.search(r"^model_name_or_path:\s*(\S+)", text, re.M)
    if not cut or not mdl:
        sys.exit(f"could not read cutoff_len / model_name_or_path from {config}")
    return mdl.group(1), int(cut.group(1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    a = p.parse_args()

    model, cutoff = read_cutoff(Path(a.config))
    print(f"model      : {model}")
    print(f"cutoff_len : {cutoff}   (read from the config, not hardcoded)")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)

    failed = False
    for split in ("train", "test"):
        f = Path(a.data) / f"fundaquiz_{split}.json"
        if not f.exists():
            continue
        rows = json.loads(f.read_text())
        lens = []
        for r in rows:
            # what the trainer actually tokenizes: the templated conversation,
            # prompt AND response, since loss is computed over the response too
            msgs = [{"role": "user", "content": r["instruction"]},
                    {"role": "assistant", "content": r["output"]}]
            try:
                ids = _ids(tok.apply_chat_template(msgs, tokenize=True))
            except Exception:
                ids = tok(r["instruction"] + r["output"])["input_ids"]
            lens.append(len(ids))

        lens.sort()
        # SELF-TEST. The first version of this check called len() on the dict
        # that apply_chat_template returns, counted its 2 keys, and reported
        # "max 2 tokens, 0 truncated" for every split — a guard that passed
        # while measuring nothing. A 30k-character article cannot tokenize to a
        # handful of tokens, so refuse to certify anything if it looks like that
        # happened again.
        biggest_chars = max(len(r["instruction"]) + len(r["output"]) for r in rows)
        if lens[-1] < biggest_chars / 20:
            sys.exit(f"PREFLIGHT BROKEN: longest example is {biggest_chars:,} chars "
                     f"but tokenized to only {lens[-1]:,} tokens — the token count "
                     f"is wrong, so this check proves nothing. Fix it before training.")
        over = [n for n in lens if n > cutoff]
        p50 = lens[len(lens) // 2]
        p95 = lens[int(len(lens) * 0.95)]
        print(f"\n{split}: {len(lens):,} examples")
        print(f"  p50 {p50:,}   p95 {p95:,}   max {lens[-1]:,}")
        print(f"  headroom under cutoff: {cutoff - lens[-1]:,} tokens")
        if over:
            failed = True
            print(f"  TRUNCATED: {len(over)} examples exceed cutoff_len "
                  f"(worst {max(over):,} = {max(over) - cutoff:,} over)")
        else:
            print(f"  ok — 0 examples truncated")

    print()
    if failed:
        print("PREFLIGHT FAILED — raise cutoff_len or the hooks in those examples "
              "will be cut away and the model will learn to fabricate.")
        sys.exit(1)
    print("PREFLIGHT PASSED — nothing will be truncated.")


if __name__ == "__main__":
    main()
