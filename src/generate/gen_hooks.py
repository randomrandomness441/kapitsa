"""
gen_hooks.py — generate candidate hooks from a fine-tuned adapter.

Runs ON the training box (needs the GPU and the adapter). It only GENERATES;
scoring happens on the Mac with the existing matcher in eval_stage_a.py, so the
match threshold and term logic exist in exactly one place.

    python3 gen_hooks.py --adapter out/keep/checkpoint-300 \
                         --data ~/fundaquiz/eval_articles.json \
                         --out hooks_ckpt300.jsonl --n 5

WHY 5 SAMPLES OF ONE PROMPT rather than one prompt asking for 5 hooks: the model
was fine-tuned on exactly one shape —

    [FIND_HOOK] type=<type>\\n\\nARTICLE:\\n<article>   ->   a single hook

It has never seen a numbered list as a target, so asking for five in one response
is off-distribution and tends to produce malformed output. Five draws at
temperature from the trained prompt stays on-distribution and samples the model's
actual hook distribution.

The TYPE IS HELD FIXED per article — we have no labels for what a different type
would have produced from the same article, so varying it would generate
candidates that cannot be scored against anything.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from hf_compat import encode_chat, strip_think

BASE = "Qwen/Qwen3-8B"
MAX_NEW = 220           # hooks in the training data are 1-2 sentences
TEMPERATURE = 0.8       # enough spread to get distinct candidates, not gibberish
TOP_P = 0.95


def load(adapter: str | None):
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    # Same 4-bit setup as training: a bf16-trained adapter on an fp32-compute
    # base gives subtly different activations than it was tuned against.
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=quant, dtype=torch.bfloat16,
        device_map="cuda:0", trust_remote_code=True)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
        print(f"  adapter: {adapter}")
    else:
        print("  adapter: NONE (base model)")
    model.eval()
    return tok, model


# The base model never saw the [FIND_HOOK] tag, so scoring it on that prompt
# measures "does it know our format", not "can it find hooks". Giving the base
# model its own best prompt is what makes the comparison system-vs-system rather
# than a formatting test. Both styles run through the SAME 4-bit stack, so
# quantization is no longer a confound the way it was when the old baseline came
# from ollama.
_JSON_SYS = (
    "You are a quizmaster reading source material for a FUNDA question — one where "
    "the solver REASONS to the answer from clues rather than simply recalling a fact.\n"
    "Given the ARTICLE and a required question TYPE, list the {n} most promising hooks: "
    "specific, verifiable, non-obvious facts that could each anchor such a question.\n"
    "Each hook is 1-2 factual sentences drawn ONLY from the article.\n"
    'Output ONLY a JSON array of strings: ["hook one", "hook two", ...]'
)


def propose_json(tok, model, article: str, qtype: str, n: int) -> list[str]:
    """Arm A: the base model's best shot — one call returning a JSON list."""
    msgs = [{"role": "system", "content": _JSON_SYS.format(n=n)},
            {"role": "user", "content": f"TYPE: {qtype}\n\nARTICLE:\n{article}"}]
    ids, attn = encode_chat(tok, msgs, model.device)
    with torch.no_grad():
        gen = model.generate(input_ids=ids, attention_mask=attn,
                             max_new_tokens=700, do_sample=True,
                             temperature=0.7, top_p=TOP_P,
                             pad_token_id=tok.eos_token_id)
    raw = strip_think(tok.decode(gen[0][ids.shape[-1]:], skip_special_tokens=True))
    try:
        s = raw[raw.index("["): raw.rindex("]") + 1]
        out = json.loads(s)
        if isinstance(out, list):
            return [str(x) for x in out][:n]
    except Exception:
        pass
    return [l.strip(" -*\"") for l in raw.split("\n") if len(l.strip()) > 40][:n]


def propose(tok, model, article: str, qtype: str, n: int) -> list[str]:
    prompt = f"[FIND_HOOK] type={qtype}\n\nARTICLE:\n{article}"
    msgs = [{"role": "user", "content": prompt}]
    ids, attn = encode_chat(tok, msgs, model.device)
    out = []
    # n SEPARATE calls, not num_return_sequences=n. The batched form duplicates
    # the KV cache n times, and at a 7,000-token prompt that OOMs: 15 of 50
    # articles produced NOTHING, and they were the long ones (median 6,813
    # tokens vs 2,014 for the ones that worked). Because the failures were
    # caught and stored as "no hooks", those articles were then dropped from
    # scoring — silently deleting the hardest cases and flattering the result
    # by ~27 points. Sequential is slower and cannot do that.
    for _ in range(n):
        try:
            with torch.no_grad():
                g = model.generate(
                    input_ids=ids, attention_mask=attn,
                    max_new_tokens=MAX_NEW, do_sample=True,
                    temperature=TEMPERATURE, top_p=TOP_P,
                    pad_token_id=tok.eos_token_id)
            text = strip_think(tok.decode(g[0][ids.shape[-1]:], skip_special_tokens=True))
            if text:
                out.append(text)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            break
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default=None, help="omit to measure the BASE model")
    p.add_argument("--data", required=True, help="json list of {qid,type,article,known_hook}")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--prompt-style", choices=["findhook", "json"], default="findhook",
                   help="findhook = the trained format (adapter run); "
                        "json = the base model's own best prompt (baseline run)")
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()

    rows = json.loads(Path(a.data).read_text())
    if a.limit:
        rows = rows[:a.limit]
    tok, model = load(a.adapter)
    print(f"  prompt style: {a.prompt_style}")

    t0 = time.time()
    with open(a.out, "w") as f:
        for i, r in enumerate(rows, 1):
            try:
                fn = propose_json if a.prompt_style == "json" else propose
                hooks = fn(tok, model, r["article"], r["type"], a.n)
            except Exception as e:
                import traceback
                print(f"  qid {r['qid']}: FAILED {type(e).__name__}: {e!r}", flush=True)
                traceback.print_exc()
                hooks = []
            f.write(json.dumps({"qid": r["qid"], "type": r["type"],
                                "known_hook": r["known_hook"],
                                "hooks": hooks}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(rows)}  {el/i:.1f}s/article  "
                      f"eta {(len(rows)-i)*el/i/60:.0f}m", flush=True)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
