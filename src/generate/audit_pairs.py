"""
audit_pairs.py — prove the training set is clean BEFORE spending a night on it.

Every check here exists because the failure it catches is silent: training does
not crash on bad data, it just learns the wrong thing and you find out after the
run. Checks are ordered by how badly they would corrupt the model.

    python3 -m src.generate.audit_pairs

FATAL   the run must not start
WARN    look at it, decide deliberately
"""

import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

from src.generate.store import BANK_DB
from src.generate.tier1 import _frac_present, _terms

TRAIN = Path("data/train/train.jsonl")
TEST = Path("data/train/test.jsonl")
HOLDOUT = Path("data/train/holdout.json")

# A find_hook example whose target is not IN the article teaches the model to
# invent. build_pairs picks the best chunk of a long article, so a low score
# here means the chunker cut the hook away.
HOOK_PRESENT_MIN = 0.30
MAX_SEQ = 8192          # what we will actually train at; longer = target truncated

fatal, warn = [], []


def _load(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.open()]


def _fatal(msg):
    fatal.append(msg); print(f"  FATAL  {msg}")


def _warn(msg):
    warn.append(msg); print(f"  WARN   {msg}")


def _ok(msg):
    print(f"  ok     {msg}")


def check_shape(train, test):
    print("\n[1] shape and completeness")
    for name, rows in (("train", train), ("test", test)):
        c = Counter(r["task"] for r in rows)
        print(f"         {name}: {len(rows):,} examples  {dict(c)}")
        empty = [r for r in rows if not r["input"].strip() or not r["output"].strip()]
        if empty:
            _fatal(f"{name}: {len(empty)} examples with an empty input or output")
        bad = [r for r in rows if not r["input"].startswith(("[FIND_HOOK]", "[WRITE_QUESTION]"))]
        if bad:
            _fatal(f"{name}: {len(bad)} examples missing their task tag")
    if not fatal:
        _ok("all examples have a task tag, a non-empty input and a non-empty output")


def check_trivia(train, test):
    """The bank keeps ~1,817 OpenTDB rows as the classifier's negative class.
    One of them in here derails the generator: it would learn to write recall
    questions. This already happened once via judge false-positives."""
    print("\n[2] trivia contamination (the one that already bit us)")
    bank = sqlite3.connect(BANK_DB)
    trivia = {r[0] for r in bank.execute(
        "SELECT id FROM questions WHERE label = 'trivia'")}
    notfunda = {r[0] for r in bank.execute(
        "SELECT q.id FROM questions q WHERE NOT EXISTS (SELECT 1 FROM construction c "
        "WHERE c.question_id = q.id AND c.constructed = 1)")}
    bank.close()
    for name, rows in (("train", train), ("test", test)):
        qids = {r["qid"] for r in rows}
        hit = qids & trivia
        nf = qids & notfunda
        if hit:
            _fatal(f"{name}: {len(hit)} TRIVIA questions present: {sorted(hit)[:10]}")
        if nf:
            _fatal(f"{name}: {len(nf)} rows the judge did NOT call constructed: {sorted(nf)[:10]}")
    if not any("TRIVIA" in f or "constructed" in f for f in fatal):
        _ok(f"0 trivia rows, 0 non-constructed rows (checked against {len(trivia):,} known trivia)")


def check_leakage(train, test):
    print("\n[3] train/test leakage")
    tr_q, te_q = {r["qid"] for r in train}, {r["qid"] for r in test}
    both = tr_q & te_q
    if both:
        _fatal(f"{len(both)} question ids in BOTH train and test: {sorted(both)[:10]}")
    else:
        _ok(f"0 shared question ids ({len(tr_q):,} train / {len(te_q):,} test)")

    # identical prompts across the split defeat the eval even with distinct qids
    tr_in = {r["input"] for r in train}
    dup = [r for r in test if r["input"] in tr_in]
    if dup:
        _fatal(f"{len(dup)} test examples whose exact input also appears in train")
    else:
        _ok("0 test inputs appear verbatim in train")

    if HOLDOUT.exists():
        spec = json.loads(HOLDOUT.read_text())
        stray = te_q - set(spec["qids"])
        if stray:
            _fatal(f"{len(stray)} test qids are NOT in the frozen holdout: {sorted(stray)[:8]}")
        else:
            _ok(f"every test qid comes from the frozen holdout ({spec['n_records']} records)")


def check_duplicates(train):
    """Two very different things look alike here. Same input with DIFFERENT
    outputs is one article yielding several valid hooks — which is exactly what
    recall@k rewards, so it stays. Same input AND output is pure double
    weighting and should be gone."""
    print("\n[4] duplicates within train")
    exact = Counter((r["input"], r["output"]) for r in train)
    same_in = Counter(r["input"] for r in train)
    dup_exact = {k: v for k, v in exact.items() if v > 1}
    multi = {k: v for k, v in same_in.items() if v > 1}
    if dup_exact:
        _fatal(f"{len(dup_exact)} examples duplicated in BOTH input and output")
    else:
        _ok("no example is repeated in both input and output")
    if multi:
        print(f"         {len(multi)} inputs have several distinct outputs "
              f"(max {max(multi.values())}) — intentional: one article, many hooks")


def check_hook_recoverable(train, test):
    """THE critical Stage A check. For [FIND_HOOK] the target hook must actually
    be present in the article we feed, or the example teaches fabrication."""
    print("\n[5] is the hook actually IN the article we feed? (Stage A integrity)")
    for name, rows in (("train", train), ("test", test)):
        fh = [r for r in rows if r["task"] == "find_hook"]
        if not fh:
            continue
        scores = []
        for r in fh:
            article = r["input"].split("ARTICLE:\n", 1)[-1]
            terms = _terms(r["output"])
            scores.append(_frac_present(terms, article) if terms else None)
        scored = [s for s in scores if s is not None]
        unmeasurable = len(scores) - len(scored)
        bad = [s for s in scored if s < HOOK_PRESENT_MIN]
        med = sorted(scored)[len(scored) // 2] if scored else 0
        print(f"         {name}: median hook-in-article {med:.2f}  "
              f"({len(bad)} below {HOOK_PRESENT_MIN}, {unmeasurable} unmeasurable)")
        if scored and len(bad) / len(scored) > 0.10:
            _warn(f"{name}: {len(bad)}/{len(scored)} find_hook targets are barely present "
                  f"in their article — the chunker may be cutting the hook away")
        else:
            _ok(f"{name}: hooks are recoverable from their articles")


def check_lengths(train, test):
    print(f"\n[6] token lengths vs the {MAX_SEQ}-token training window")
    try:
        from src.generate.netutil import n_tokens
    except Exception as e:
        _warn(f"tokenizer unavailable ({e}); skipping exact token counts")
        return
    for name, rows in (("train", train), ("test", test)):
        over = 0
        lens = []
        for r in rows:
            n = n_tokens(r["input"]) + n_tokens(r["output"])
            lens.append(n)
            if n > MAX_SEQ:
                over += 1
        lens.sort()
        p50, p95, mx = lens[len(lens)//2], lens[int(len(lens)*0.95)], lens[-1]
        print(f"         {name}: p50 {p50:,}  p95 {p95:,}  max {mx:,}  "
              f"over {MAX_SEQ}: {over} ({over/len(lens):.1%})")
        if over / len(lens) > 0.05:
            _warn(f"{name}: {over} examples exceed {MAX_SEQ} tokens and will be TRUNCATED — "
                  f"for find_hook that can cut off the target entirely")


def check_write_question(train):
    """[WRITE_QUESTION] must carry its answer, or the model is asked to write a
    question for an answer it was never given."""
    print("\n[7] write_question inputs carry CONTEXT and ANSWER")
    wq = [r for r in train if r["task"] == "write_question"]
    missing = [r for r in wq if "ANSWER:" not in r["input"] or "CONTEXT:" not in r["input"]]
    if missing:
        _fatal(f"{len(missing)} write_question examples missing CONTEXT: or ANSWER:")
    else:
        _ok(f"all {len(wq):,} write_question examples have both fields")
    blank = [r for r in wq if not r["input"].split("ANSWER:")[-1].strip()]
    if blank:
        _fatal(f"{len(blank)} write_question examples have an EMPTY answer")


def check_encoding(train, test):
    print("\n[8] text health")
    moji = re.compile(r"[ÃÂâ][\x80-\xbf]|â€™|â€œ|Ã©")
    for name, rows in (("train", train), ("test", test)):
        bad = [r for r in rows if moji.search(r["input"]) or moji.search(r["output"])]
        if bad:
            _warn(f"{name}: {len(bad)} examples contain mojibake (double-encoded UTF-8)")
        else:
            _ok(f"{name}: no mojibake detected")
        htmlish = [r for r in rows if "<div" in r["input"] or "&nbsp;" in r["input"]]
        if htmlish:
            _warn(f"{name}: {len(htmlish)} examples still contain raw HTML")


def main():
    if not TRAIN.exists():
        sys.exit(f"missing {TRAIN} — run build_pairs first")
    train, test = _load(TRAIN), _load(TEST)

    print("=" * 68)
    print("TRAINING DATA AUDIT")
    print("=" * 68)
    check_shape(train, test)
    check_trivia(train, test)
    check_leakage(train, test)
    check_duplicates(train)
    check_hook_recoverable(train, test)
    check_lengths(train, test)
    check_write_question(train)
    check_encoding(train, test)

    print("\n" + "=" * 68)
    print(f"  {len(fatal)} FATAL   {len(warn)} WARN")
    print("=" * 68)
    if fatal:
        print("\nDO NOT TRAIN until the FATAL items are resolved:")
        for f in fatal:
            print(f"  - {f}")
        sys.exit(1)
    print("\nData is clean enough to train.")


if __name__ == "__main__":
    main()
