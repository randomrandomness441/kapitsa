"""
judge_prompt_eval.py — does judge prompt v3 meet the owner's rule, and did it break anything?

THE RULE (owner, 2026-10-13): a question whose answer comes from the meaning, origin,
translation, acronym, pun or structure of a NAME is always a funda; a plain lookup never is.

THE TEST. The prompt is tuned on nothing it is scored on:
  * `draw`   freezes 40 bank questions (20 name-derivation CANDIDATES from a keyword pass,
             20 lookup candidates), excluding every pilot row, every row in construction_v2
             and every row whose answer is one of the prompt's worked examples. The owner
             labels them BLIND (the verdicts are not shown):  N = name-derivation funda,
             F = other funda, L = lookup / not a funda.
  * `score`  runs the CURRENT prompt on those 40, on the gold set (42) and on 100 padded
             trivia, into per-prompt-hash cache files. --also-old runs the previous prompt
             (scripts/judge_prompt_v2_system.txt) on the 40 for a head-to-head.
  * `report` prints the acceptance table. Acceptance (all must hold):
             funda recall (N+F) EXPLAINS >= 85%  |  lookup (L) EXPLAINS <= 10%
             gold EXPLAINS >= 80% (previous prompt: 32/39 = 82%)
             padded-trivia EXPLAINS <= 7% (previous prompt on the same 100 items is reported)

Why the keyword pass and not question_types: the type label is noisy (Mary Kom's
"Unbreakable" is tagged name-wordplay and is a lookup), so it cannot be ground truth.
Rejected alternative: judging the prompt by the judge's own agreement with itself.

    python3 -m scripts.judge_prompt_eval draw
    python3 -m scripts.judge_prompt_eval score [--also-old]
    python3 -m scripts.judge_prompt_eval report
"""

import argparse
import json
import random
import re
import sqlite3
from pathlib import Path

from src.llm import explanation_judge as ej
from src.measure.text_integrity import check as integrity

SEED = 20261013
OUT = Path("data_gold/bank_pilot")
FROZEN = OUT / "prompt_eval_frozen.json"
LABELS = OUT / "prompt_eval_labels.json"
OLD_PROMPT = Path("scripts/judge_prompt_v2_system.txt")
EXAMPLE_ANSWERS = {"bhutan", "radar", "gold", "salman rushdie"}   # the prompt's worked examples
NAME_RE = re.compile(r"\b(means?|meaning|derive[sd]?|translat\w+|literally|acronym|stands? for|"
                     r"named after|renamed|name of|called|nicknam\w+|word)\b", re.I)
ASK_RE = re.compile(r"^\W*(which|who|what|name|where|when|identify)\b", re.I)


def _bank_rows():
    conn = sqlite3.connect("file:data/measurements.sqlite?mode=ro", uri=True)
    used = {m["id"] for m in json.loads((OUT / "funda_200_manifest.json").read_text())["items"]}
    try:
        used |= {r[0] for r in conn.execute("SELECT question_id FROM construction_v2")}
    except sqlite3.OperationalError:
        pass
    rows = conn.execute("SELECT id, question_text, answer FROM questions "
                        "WHERE label='unknown' AND has_image=0 AND answer != ''").fetchall()
    conn.close()
    return [r for r in rows if r[0] not in used
            and r[2].strip().lower() not in EXAMPLE_ANSWERS and integrity(r[1])]


def draw() -> None:
    pool = _bank_rows()
    names = [r for r in pool if NAME_RE.search(r[1])]
    looks = [r for r in pool if not NAME_RE.search(r[1]) and len(r[1]) <= 220 and ASK_RE.search(r[1])]
    rng = random.Random(SEED)
    pick = ([(r, "name_candidate") for r in rng.sample(names, 20)]
            + [(r, "lookup_candidate") for r in rng.sample(looks, 20)])
    rng.shuffle(pick)
    FROZEN.write_text(json.dumps({"seed": SEED, "pool": {"names": len(names), "lookups": len(looks)},
        "items": [{"id": r[0], "question": r[1], "answer": r[2], "candidate_group": g}
                  for r, g in pick]}, ensure_ascii=False, indent=1))
    print(f"pool: {len(names)} name candidates, {len(looks)} lookup candidates; froze 40 -> {FROZEN}")


def _items():
    fz = json.loads(FROZEN.read_text())["items"]
    frozen = [(x["question"], x["answer"]) for x in fz]
    gold = [(x["question"], x["answer"]) for x in json.loads(Path("data_gold/major_questions.json").read_text())]
    pads = [json.loads(l) for l in open("data_gold/bank_trivia_padded_v2.jsonl")]
    pads = [p for p in pads if p["sents"] > 0]
    random.Random(SEED).shuffle(pads)
    padded = [(p["padded"], p["answer"]) for p in pads[:100]]
    return fz, frozen, gold, padded


def _run(name, items):
    return ej.score_all(items, cache=OUT / f"prompt_eval_{ej.prompt_hash()}_{name}.json", label=name)


def score(also_old: bool) -> None:
    _, frozen, gold, padded = _items()
    print(f"prompt hash {ej.prompt_hash()}  (one API process at a time)", flush=True)
    _run("frozen40", frozen)
    _run("gold", gold)
    _run("padded100", padded)
    if also_old:
        new = ej.SYSTEM
        ej.SYSTEM = OLD_PROMPT.read_text()
        try:
            print(f"OLD prompt hash {ej.prompt_hash()}", flush=True)
            _run("frozen40", frozen)
        finally:
            ej.SYSTEM = new


def _verdicts(items, name, system=None):
    """-> list[bool|None] for the items, from the cache of the given prompt."""
    new = ej.SYSTEM
    if system:
        ej.SYSTEM = system
    try:
        f = OUT / f"prompt_eval_{ej.prompt_hash()}_{name}.json"
        store = json.loads(f.read_text()) if f.exists() else {}
        return [store.get(ej.cache_key(q, a), {}).get("explains") for q, a in items]
    finally:
        ej.SYSTEM = new


def _rate(vals):
    v = [x for x in vals if x is not None]
    return (sum(v) / len(v) if v else float("nan")), len(v), len(vals)


def report() -> None:
    fz, frozen, gold, padded = _items()
    labels = json.loads(LABELS.read_text()) if LABELS.exists() else {}
    old_sys = OLD_PROMPT.read_text() if OLD_PROMPT.exists() else None
    new_v, old_v = _verdicts(frozen, "frozen40"), (_verdicts(frozen, "frozen40", old_sys) if old_sys else [None] * 40)
    lab = [labels.get(str(x["id"])) for x in fz]
    print(f"labels present: {sum(1 for l in lab if l)}/40 (N = name derivation, F = other funda, L = lookup)")
    def sel(pred): return [i for i, l in enumerate(lab) if l and pred(l)]
    fund, name, look = sel(lambda l: l in "NF"), sel(lambda l: l == "N"), sel(lambda l: l == "L")
    rows = [("funda recall (N+F)", fund, ">= 85%", lambda r: r >= .85),
            ("  of which name derivations (N)", name, "(info)", lambda r: True),
            ("lookups called EXPLAINS (L)", look, "<= 10%", lambda r: r <= .10)]
    print(f"\n{'measure':34}{'new':>12}{'old':>12}   bar")
    ok = True
    for title, idx, bar, test in rows:
        rn, nn, _ = _rate([new_v[i] for i in idx]); ro, no, _ = _rate([old_v[i] for i in idx])
        good = test(rn) if nn else False
        ok &= good or title.startswith("  of")
        print(f"{title:34}{rn:>8.0%}({nn:>2}){ro:>8.0%}({no:>2})   {bar}  {'PASS' if good else 'FAIL'}")
    g_new = _rate(_verdicts(gold, "gold")); g_old = _rate([ (json.loads(Path('data_gold/judge_cache/funda.json').read_text()).get(ej.legacy_key(q, a)) or {}).get("explains") for q, a in gold])
    p_new = _rate(_verdicts(padded, "padded100"))
    legacy_pad = json.loads(Path("data_gold/bank_pilot/trivia_padded.json").read_text())
    p_old = _rate([(legacy_pad.get(ej.legacy_key(q, a)) or {}).get("explains") for q, a in padded])
    g_ok, p_ok = g_new[0] >= .80, p_new[0] <= .07
    print(f"{'gold EXPLAINS':34}{g_new[0]:>8.0%}({g_new[1]:>2}){g_old[0]:>8.0%}({g_old[1]:>2})   >= 80%  {'PASS' if g_ok else 'FAIL'}")
    print(f"{'padded trivia EXPLAINS (100)':34}{p_new[0]:>8.0%}({p_new[1]:>2}){p_old[0]:>8.0%}({p_old[1]:>2})   <= 7%   {'PASS' if p_ok else 'FAIL'}")
    print("\nALL ACCEPTANCE BARS MET" if ok and g_ok and p_ok else "\nNOT ACCEPTED: see FAIL rows")
    print("\nMISSES (new prompt vs your label), full text:")
    for i in fund + look:
        v = new_v[i]
        if v is None or (lab[i] in "NF" and not v) or (lab[i] == "L" and v):
            print(f"- [{lab[i]}] verdict={'EXPLAINS' if v else ('SATISFIES' if v is False else 'unscored')}  A: {fz[i]['answer'][:60]!r}\n    Q: {' '.join(fz[i]['question'].split())}")


def trivia(also_old: bool, n: int = 100) -> None:
    """Plain (UNPADDED) bank trivia: every question here is known recall, so the
    right verdict is SATISFIES. The integrity gate is bypassed for this arm ONLY: its
    60-char floor and interrogative rule refuse most real trivia (median 64 chars),
    and these questions are intact. The padded arm leaks derivations through its
    padding, so it measures the padding as much as the judge; this arm does not."""
    from src.measure.text_integrity import Integrity
    conn = sqlite3.connect("file:data/measurements.sqlite?mode=ro", uri=True)
    rows = conn.execute("SELECT id, question_text, answer FROM questions WHERE label='trivia' "
                        "AND has_image=0 AND answer != ''").fetchall()
    conn.close()
    pick = random.Random(SEED).sample(rows, n)
    items = [(r[1], r[2]) for r in pick]
    (OUT / "prompt_eval_trivia100_ids.json").write_text(json.dumps([r[0] for r in pick]))
    real_gate = ej.integrity
    ej.integrity = lambda q: Integrity(ok=True)
    try:
        for label, system in [("NEW", None)] + ([("OLD", OLD_PROMPT.read_text())] if also_old else []):
            keep = ej.SYSTEM
            if system:
                ej.SYSTEM = system
            try:
                print(f"{label} prompt {ej.prompt_hash()} on {n} plain trivia (gate bypassed)", flush=True)
                rows_out = ej.score_all(items, cache=OUT / f"prompt_eval_{ej.prompt_hash()}_trivia100.json",
                                        label=f"trivia100_{label}")
                r, k, _ = _rate([x["explains"] for x in rows_out])
                print(f"  {label}: {sum(x['explains'] for x in rows_out)}/{k} EXPLAINS = {r:.1%}   (bar: ~0%)", flush=True)
            finally:
                ej.SYSTEM = keep
    finally:
        ej.integrity = real_gate


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["draw", "score", "report", "trivia"])
    ap.add_argument("--also-old", action="store_true")
    a = ap.parse_args()
    {"draw": draw, "score": lambda: score(a.also_old), "report": report,
     "trivia": lambda: trivia(a.also_old)}[a.cmd]()
