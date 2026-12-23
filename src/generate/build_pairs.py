"""
build_pairs.py — emit the generator's training set as JSONL.

ONE file, TWO kinds of example, learned in ONE training run. A tag at the front
of the input says which job the model is doing:

    [FIND_HOOK]       full article + type          -> the hook
    [WRITE_QUESTION]  hook + answer + type + diff  -> the question

At generation time they chain: article -> FIND_HOOK -> hook -> WRITE_QUESTION.

Why one adapter rather than two: there are only ~1,500 examples of each job,
which is thin for an 8B LoRA. Pooling gives ~3,000, and the tasks share the same
underlying sense of what makes a fact quiz-worthy, so they reinforce rather than
interfere.

THREE RULES THE SPLIT MUST OBEY
------------------------------
1. SPLIT BY SOURCE, NOT BY ROW. 29 articles produced more than one funda (one
   produced nine). If an article's hook lands in train and its question in
   hold-out, the model has already read that article and the eval is inflated.
   Both stages of the same article always go to the same side.

2. STRATIFY THE HOLD-OUT BY TYPE. A random 10% would give quote-excerpt about 3
   examples out of 37 — not enough to tell whether the model handles that type
   at all. Every primary type is represented proportionally.

3. FILTER ON GROUNDING. grounding < 0.6 means the context contains material not
   in its source — the model invented it, whether true or false. Training on
   that teaches inventing. Costs ~2.5% of rows.

Usage (repo root):
    python3 -m src.generate.build_pairs --out data/train
    python3 -m src.generate.build_pairs --out data/train --holdout 0.10
"""

import argparse
import json
import random
import re
import sqlite3
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from src.generate.hook_completeness import check_hook
from src.generate.netutil import canonical_url, n_tokens
from src.generate.store import BANK_DB, get_conn

MIN_GROUNDING = 0.60      # below this the context is not derived from its source
MAX_ARTICLE_TOKENS = 7000  # Stage A input cap; longer articles are chunked to the hook
HOLDOUT = 0.10
# Grounding only proves the hook is not invented; it never compares hook to question.
# hook_completeness does: drop rows whose question uses a fact the hook never states
# (strict: every checkable fact). Unmeasurable rows (no extractable fact) are kept and counted.
REQUIRE_COMPLETE_HOOK = True
# Hook text source: "seeds" = seeds.context (legacy), "v2" = hooks_v2.passage_text from
# rebuild_hooks. Seeds without a v2 hook are dropped (and counted) when "v2". Default
# stays "seeds" until the v2 training set has been reviewed.
HOOK_SOURCE = "seeds"

# The hold-out is FROZEN to a fixed list of question ids, written once and read
# forever after. Re-running the stratified split every build re-shuffles which
# rows are eval rows, so a score from today is not comparable with one from last
# week — and worse, a question that was eval yesterday can be train today, which
# quietly launders test material into the training set. Sourcing new fundas now
# only ever grows TRAIN; the eval deck cannot move. --refreeze is the deliberate
# escape hatch and invalidates every previous number.
HOLDOUT_FILE = "holdout.json"


def _difficulty_map() -> dict[int, str]:
    bank = sqlite3.connect(BANK_DB)
    rows = bank.execute(
        "SELECT question_id, MAX(difficulty) FROM measurements "
        "WHERE difficulty IS NOT NULL GROUP BY question_id").fetchall()
    bank.close()
    return {q: d for q, d in rows}


_MOJIBAKE = re.compile(r"(?:[ÃÂâ][\x80-\xbfª-ÿ]+)+")


def _repair(m: re.Match) -> str:
    try:
        return m.group(0).encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return m.group(0)               # leave anything that will not round-trip


def _demojibake(s: str) -> str:
    """Repair text that was decoded as latin-1 after being encoded as UTF-8.

    Articles reached the training set carrying "FranÃ§ois" for "François" and
    "â\\x88ª" for "∪". Training on that teaches the model to emit broken
    characters.

    Repair each damaged RUN separately rather than the whole string: a first
    version round-tripped the entire article through latin-1, which throws the
    moment the page contains any character above U+00FF — curly quotes and
    em-dashes are everywhere in Wikipedia — so every real article failed to
    repair and the check silently reported the damage unchanged."""
    return _MOJIBAKE.sub(_repair, s) if s else s


def load_records() -> list[dict]:
    conn = get_conn()
    rows = conn.execute("""
        SELECT s.question_id, s.answer, s.composite_key, s.context,
               s.question_text, s.url, NULL, s.urls
        FROM seeds s
        WHERE s.grounding IS NOT NULL AND s.grounding >= ?
    """, (MIN_GROUNDING,)).fetchall()
    # Join the article cache on the CANONICAL url instead of in SQL: the same
    # page is stored under several spellings, and an exact-string join dropped
    # the article for 4 records — costing them their find_hook example.
    articles = {canonical_url(u): t for u, t in
                conn.execute("SELECT url, text FROM articles WHERE status = 'ok'")}
    conn.close()
    diff = _difficulty_map()
    v2 = {}
    if HOOK_SOURCE == "v2":
        c = sqlite3.connect("file:data/sources.sqlite?mode=ro", uri=True)
        v2 = dict(c.execute("SELECT qid, passage_text FROM hooks_v2"))
        c.close()
    out = []
    n_no_v2 = 0
    for qid, ans, ck, ctx, qtext, url, _unused, urls_json in rows:
        if HOOK_SOURCE == "v2":
            if not v2.get(qid):
                n_no_v2 += 1
                continue
            ctx = v2[qid]
        if not (ctx and qtext and ans):
            continue
        # A re-sourced row keeps every source it ever used, and the leak test has
        # to consider ALL of them: a train row whose SECOND url is a hold-out
        # row's source has still read that article.
        try:
            alt = json.loads(urls_json) if urls_json else []
        except Exception:
            alt = []
        canon = canonical_url(url) if url else f"__nourl_{qid}"
        out.append({"qid": qid, "answer": ans, "type": (ck or "other"),
                    "primary": (ck or "other").split("+")[0],
                    "context": _demojibake(ctx),
                    "question": qtext, "url": canon,
                    "all_urls": {canonical_url(u) for u in ([url] + alt) if u},
                    "article": _demojibake(articles.get(canon, "")),
                    "difficulty": diff.get(qid, "unknown")})
    n_seeds = get_conn().execute("SELECT COUNT(*) FROM seeds").fetchone()[0]
    print(f"  funnel: {n_seeds} seeds; {n_seeds - len(rows)} dropped by grounding "
          f"(< {MIN_GROUNDING} or none); {len(out)} usable records"
          + (f"; hook source v2 ({n_no_v2} seeds had no hooks_v2 row)" if HOOK_SOURCE == "v2" else ""))
    return out


def apply_completeness_gate(train_r: list[dict], test_r: list[dict]) -> list[dict]:
    """Drop TRAIN rows whose hook lacks a fact the question needs. The frozen
    hold-out is never filtered — its status is printed for information only, so
    the eval set cannot shrink or drift because the gate changed."""
    def statuses(rs):
        return [check_hook(r["context"], r["question"], r["answer"]).status for r in rs]
    t = statuses(test_r)
    print(f"  hold-out kept untouched: {len(test_r)} rows; completeness (info only): "
          f"pass {t.count('pass')} fail {t.count('fail')} unmeasurable {t.count('unmeasurable')}")
    if not REQUIRE_COMPLETE_HOOK:
        print(f"  train candidates {len(train_r)}; hook-completeness gate OFF")
        return train_r
    s = statuses(train_r)
    kept = [r for r, st in zip(train_r, s) if st != "fail"]
    print(f"  train candidates {len(train_r)}; dropped by completeness {s.count('fail')} "
          f"({s.count('unmeasurable')} unmeasurable kept); final train rows {len(kept)}")
    return kept


def split_by_source(records: list[dict], holdout: float, seed: int = 17):
    """Group by URL first, then hold out whole groups — stratified by type so
    every type appears in the eval set."""
    by_url = defaultdict(list)
    for r in records:
        by_url[r["url"]].append(r)

    groups = list(by_url.values())
    by_type = defaultdict(list)
    for g in groups:
        by_type[g[0]["primary"]].append(g)      # a group's type = its first record's

    rng = random.Random(seed)
    train, test = [], []
    for t, gs in by_type.items():
        rng.shuffle(gs)
        n_test = max(1, round(len(gs) * holdout)) if len(gs) >= 4 else 0
        for g in gs[:n_test]:
            test += g
        for g in gs[n_test:]:
            train += g
    return train, test


def apply_frozen(records: list[dict], path: Path):
    """Split against the frozen hold-out. Test = exactly the recorded qids that
    still qualify; train = everything else that does not touch a hold-out source.

    Dropping a train row for sharing a source is the price of an honest eval: it
    is the same article the model would be tested on."""
    spec = json.loads(path.read_text())
    qids = set(spec["qids"])
    # Canonicalise on LOAD, not just on write: a hold-out frozen before URL
    # canonicalisation existed stores raw urls, and comparing those against
    # canonical record urls silently matches nothing — which reads as "no leak"
    # when it actually means "leak check disabled".
    urls = {canonical_url(u) for u in spec["urls"]}

    test = [r for r in records if r["qid"] in qids]
    train, dropped = [], []
    for r in records:
        if r["qid"] in qids:
            continue
        (dropped if r["all_urls"] & urls else train).append(r)

    missing = qids - {r["qid"] for r in test}
    if missing:
        # A frozen row can vanish if its grounding fell below MIN_GROUNDING on a
        # re-source, or the question was invalidated. Say so — a silently
        # shrinking eval set makes scores drift for reasons unrelated to the model.
        print(f"  WARNING {len(missing)} frozen hold-out rows no longer qualify: "
              f"{sorted(missing)[:8]}{'...' if len(missing) > 8 else ''}")
    if dropped:
        print(f"  {len(dropped)} train rows dropped (share a source with the hold-out)")
    return train, test


def freeze(records: list[dict], path: Path, holdout: float) -> None:
    _, test = split_by_source(records, holdout)
    urls = sorted({u for r in test for u in r["all_urls"]})
    path.write_text(json.dumps({
        "created": datetime.now().strftime("%Y-%m-%d"),
        "n_records": len(test), "seed": 17, "holdout": holdout,
        "qids": sorted(r["qid"] for r in test), "urls": urls,
    }, indent=1))
    print(f"  FROZE hold-out: {len(test)} records, {len(urls)} sources -> {path}")


def find_hook_example(r: dict) -> dict | None:
    """[FIND_HOOK]: article + type -> hook. Needs the article, so records whose
    source could not be cached are skipped for this task only."""
    if not r["article"]:
        return None
    art = r["article"]
    if n_tokens(art) > MAX_ARTICLE_TOKENS:
        from src.generate.netutil import chunks_for_window
        from src.generate.tier1 import _frac_present, _terms
        # keep the chunk that actually contains the hook, so the target is
        # reachable from the input rather than truncated away
        terms = _terms(r["context"])
        chunks = chunks_for_window(art, budget_tokens=MAX_ARTICLE_TOKENS)
        art = max(chunks, key=lambda c: _frac_present(terms, c)) if chunks else art
    return {"task": "find_hook", "qid": r["qid"],
            "input": f"[FIND_HOOK] type={r['type']}\n\nARTICLE:\n{art}",
            "output": r["context"]}


def write_question_example(r: dict) -> dict:
    """[WRITE_QUESTION]: hook + answer + type + difficulty -> question."""
    return {"task": "write_question", "qid": r["qid"],
            "input": (f"[WRITE_QUESTION] type={r['type']} difficulty={r['difficulty']}\n\n"
                      f"CONTEXT:\n{r['context']}\n\nANSWER: {r['answer']}"),
            "output": r["question"]}


def build(out_dir: str, holdout: float, refreeze: bool = False) -> None:
    records = load_records()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    frozen = out / HOLDOUT_FILE
    if refreeze or not frozen.exists():
        freeze(records, frozen, holdout)
    train_r, test_r = apply_frozen(records, frozen)
    train_r = apply_completeness_gate(train_r, test_r)

    counts = {}
    for name, rs in (("train", train_r), ("test", test_r)):
        rows = []
        for r in rs:
            fh = find_hook_example(r)
            if fh:
                rows.append(fh)
            rows.append(write_question_example(r))
        # Drop examples identical in BOTH input and output — they are pure
        # double-weighting. Same input with DIFFERENT outputs is kept on
        # purpose: one article legitimately yields several hooks, and the
        # metric is recall@k, so learning that spread is the point.
        seen, deduped = set(), []
        for row in rows:
            key = (row["input"], row["output"])
            if key in seen:
                continue
            seen.add(key)
            deduped.append(row)
        if len(deduped) != len(rows):
            print(f"  {name}: dropped {len(rows) - len(deduped)} exact-duplicate examples")
        rows = deduped
        path = out / f"{name}.jsonl"
        with path.open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[name] = (len(rs), sum(1 for x in rows if x["task"] == "find_hook"),
                        sum(1 for x in rows if x["task"] == "write_question"))
        print(f"  {path}  {len(rows):,} examples")

    print(f"\n  {'split':7}{'records':>9}{'find_hook':>11}{'write_question':>16}")
    for name, (nr, fh, wq) in counts.items():
        print(f"  {name:7}{nr:9,}{fh:11,}{wq:16,}")

    # every type must appear in the hold-out, or it cannot be evaluated
    tt = defaultdict(int)
    for r in test_r:
        tt[r["primary"]] += 1
    print("\n  hold-out by type:")
    for t, c in sorted(tt.items(), key=lambda kv: -kv[1]):
        print(f"    {t:18} {c}")
    # leakage check
    overlap = {r["url"] for r in train_r} & {r["url"] for r in test_r}
    print(f"\n  source overlap train/test: {len(overlap)}  "
          f"({'LEAK' if overlap else 'clean'})")


def main():
    global REQUIRE_COMPLETE_HOOK, HOOK_SOURCE
    p = argparse.ArgumentParser(description="Emit the generator training set.")
    p.add_argument("--out", default="data/train")
    p.add_argument("--holdout", type=float, default=HOLDOUT)
    p.add_argument("--refreeze", action="store_true",
                   help="regenerate the frozen hold-out — INVALIDATES every previous score")
    p.add_argument("--hook-source", choices=["seeds", "v2"], default=HOOK_SOURCE,
                   help="where the hook text comes from (v2 = hooks_v2 table)")
    p.add_argument("--allow-incomplete-hooks", action="store_true",
                   help="disable the hook-completeness filter (for comparison)")
    a = p.parse_args()
    HOOK_SOURCE = a.hook_source
    REQUIRE_COMPLETE_HOOK = not a.allow_incomplete_hooks
    build(a.out, a.holdout, a.refreeze)


if __name__ == "__main__":
    main()
