"""
gen_questions.py — turn candidate hooks into questions with the adapter.

Runs ON the training box (stage 2 of the eval chain):

    gen_hooks.py     article + type            -> N candidate hooks
    gen_questions.py hook + answer + type      -> a question      <- HERE
    score_hooks.py   question -> judge -> score

Uses the SAME [WRITE_QUESTION] format the adapter was trained on. The answer
comes from the bank, exactly as it will at generation time — the model is never
asked to invent an answer, only to build a question that reaches it.

    python3 gen_questions.py --adapter out/keep/checkpoint-300 \\
        --hooks hooks_ckpt300.jsonl --out questions_ckpt300.jsonl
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
# 512, not a round 200: measured on the 1,402 real questions, p99 = 249 tokens
# and max = 456. At 200 we cut 4.3% of them off mid-sentence — and the ones cut
# are the long elaborate connects, exactly the hardest kind to write.
MAX_NEW = 512


def load(adapter: str | None):
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=quant, dtype=torch.bfloat16,
        device_map="cuda:0", trust_remote_code=True)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


def write_question(tok, model, hook: str, answer: str, qtype: str,
                   difficulty: str = "medium") -> str:
    prompt = (f"[WRITE_QUESTION] type={qtype} difficulty={difficulty}\n\n"
              f"CONTEXT:\n{hook}\n\nANSWER: {answer}")
    ids, attn = encode_chat(tok, [{"role": "user", "content": prompt}], model.device)
    with torch.no_grad():
        # greedy: we are measuring hook quality, so the question step should add
        # as little variance of its own as possible
        # Greedy keeps the question step deterministic so we are measuring the
        # HOOK, not sampling noise — but plain greedy degenerates: one smoke-test
        # question repeated "He was the first Indian to score 1000 runs in a Test
        # series" four times. The penalties kill the loop without reintroducing
        # randomness.
        gen = model.generate(input_ids=ids, attention_mask=attn,
                             max_new_tokens=MAX_NEW, do_sample=False,
                             repetition_penalty=1.15, no_repeat_ngram_size=6,
                             pad_token_id=tok.eos_token_id)
    return strip_think(tok.decode(gen[0][ids.shape[-1]:], skip_special_tokens=True))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default=None)
    p.add_argument("--hooks", required=True, help="jsonl from gen_hooks.py")
    p.add_argument("--answers", required=True, help="json map qid -> answer")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    rows = [json.loads(l) for l in open(a.hooks)]
    answers = json.loads(Path(a.answers).read_text())
    tok, model = load(a.adapter)

    t0, done = time.time(), 0
    with open(a.out, "w") as f:
        for r in rows:
            ans = answers.get(str(r["qid"])) or answers.get(r["qid"])
            if not ans:
                continue
            out = []
            for h in r["hooks"]:
                try:
                    out.append({"hook": h,
                                "question": write_question(tok, model, h, ans, r["type"])})
                except Exception as e:
                    out.append({"hook": h, "question": "", "error": str(e)})
                done += 1
            f.write(json.dumps({"qid": r["qid"], "type": r["type"], "answer": ans,
                                "known_hook": r["known_hook"], "items": out},
                               ensure_ascii=False) + "\n")
            f.flush()
            if done and done % 25 == 0:
                el = time.time() - t0
                print(f"  {done} questions  {el/done:.1f}s each", flush=True)
    print(f"wrote {a.out}  ({done} questions)")


if __name__ == "__main__":
    main()
