"""
rebuild_hooks.py — replace LLM-written hooks with the VERBATIM article passage.

THE PROBLEM
Today's hook is a summary an LLM wrote about the article. Measured across 1,187
questions, the question's facts are present in it at median 0.22 — while the
article holds 0.67. So [WRITE_QUESTION] was trained on a context containing a
fifth of what the target question needed, and the only way to imitate that is to
invent the rest. That is the fabrication, and it is a data-design defect rather
than a model defect.

THE FIX
Find the passage the hook was actually derived from and use THAT, verbatim.
Three things improve at once:
  * the model gets the real material instead of a lossy summary
  * hooks become string-checkable against the source, so hook-level fabrication
    is structurally impossible rather than merely unlikely
  * [FIND_HOOK] becomes extraction rather than summarisation, which is a
    better-posed task

WHY A CROSS-ENCODER
Locating the source passage is a semantic match, and the naive options both
fail: term overlap scores a paraphrase as a miss and shares-a-name as a hit
("Shah Rukh Khan was injured filming Coolie" scores high on overlap), while
bi-encoder cosine sees topic, not claim — every passage of an article is about
the same subject, so it cannot separate them. A cross-encoder reads both texts
together:

    the actual hook                     0.998
    a paraphrase of it                  0.998   <- overlap says miss
    same words, wrong person            0.002   <- overlap says hit
    framing that is not a claim at all  0.002

HOW IT IS BUILT (hooks_v2 write path)
For each seed whose article is cached ('ok'): slide WIN/STEP character windows,
snap each window's start/end to sentence breaks within SNAP characters, score
every window against the QUESTION text with the cross-encoder, and take up to
TOP_K non-overlapping windows greedily by score. Spans are re-ordered as they
appear in the article, stored as [start, end] offsets, and passage_text is the
spans joined by a blank line. Before every write `article[start:end] == text`
is asserted for every span; a violation is a recorded failure, never a row.
A qid with several URLs uses the article that holds the most of the question's
facts. Output goes to the NEW table hooks_v2; seeds.context is not modified.

Alternatives rejected:
  * keep the LLM summary (seeds.context): holds a median 0.25 of the question's
    facts against 0.65 for the article, and can contain invented text.
  * NLI over the question: needs a declarative hypothesis, scored 0.01.
  * plain top-k by score: the runner-up windows repeat the first one's facts;
    selection therefore greedily adds the window with the most NEW question
    facts (--no-fact-aware restores plain top-k).
  * one best window: facts are spread through the article, one window dropped
    them (that is how the old rebuild stayed as thin as the summary).
  * answer-augmented query (--with-answer): off by default. The answer is the
    hidden target of the funda; retrieving on it would select passages BECAUSE
    they name the answer, a leak the generator then learns. Pilot numbers for
    both are in docs/EXPERIMENTS.md style notes of the task report.

    python3 -m src.generate.rebuild_hooks --limit 100 --dry-run
    python3 -m src.generate.rebuild_hooks --qids 1389,1707        # write
    python3 -m src.generate.rebuild_hooks                         # all, resumes
"""



import argparse
import json
import re
import sqlite3
import statistics as st
import time

import numpy as np

from src.generate.netutil import canonical_url
from src.generate.store import BANK_DB, built_hook_qids, get_conn, upsert_hook

# TWO DIFFERENT JOBS, TWO DIFFERENT MODELS. Conflating them wasted two runs:
#   RETRIEVAL   "which passage is relevant to this question?"  -> ms-marco,
#               trained on query->passage and fine with interrogative input
#   VERIFICATION "does this passage support this claim?"        -> NLI, which
#               needs a DECLARATIVE hypothesis and scored 0.01 on questions
#               because "X is an Indian actor" cannot be entailed by anything.
RETRIEVER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
WIN, STEP = 1200, 600        # passage window and stride, characters
SNAP = 150                   # max characters a boundary moves to hit a sentence break
TOP_K = 3                    # windows to keep; the facts are spread, not local
MAX_PASSAGES = 240
CE_BATCH = 8         # MPS has ~16GB shared with everything else
METHOD = "ce-topk-verbatim-v1"

_CE = None
_SENT_END = re.compile(r"[.!?][\"')\]]*\s+")


def _ce():
    global _CE
    if _CE is None:
        from sentence_transformers import CrossEncoder
        _CE = CrossEncoder(RETRIEVER)
    return _CE


def relevance(pairs: list[tuple[str, str]]) -> np.ndarray:
    """ms-marco relevance logit per (passage, query) pair. Higher is better;
    the scale is unbounded, so only the RANKING is meaningful.

    batch_size matters: the default 32 with 1,200-char passages blew MPS memory.
    The model is small; sequence length is what costs."""
    raw = _ce().predict(pairs, batch_size=CE_BATCH, show_progress_bar=False)
    return np.asarray(raw).reshape(-1)


def windows(article: str) -> list[tuple[int, int]]:
    """Character spans of sliding windows, boundaries snapped to sentence breaks.

    Start moves FORWARD to just after the next sentence end within SNAP chars
    (unless it is 0 or already follows a break); end moves BACK to a sentence end
    within SNAP chars (unless it is the article end). Offsets only: the text is
    always article[a:b], so snapping cannot break the verbatim invariant."""
    out = []
    for i in range(0, max(len(article) - WIN, 1), STEP):
        a, b = i, min(len(article), i + WIN)
        if a > 0:
            m = _SENT_END.search(article, max(a - 1, 0), min(a + SNAP, b))
            if m:
                a = m.end()
        if b < len(article):
            ends = [m.end() for m in _SENT_END.finditer(article, max(a, b - SNAP), b)]
            if ends:
                b = ends[-1]
        if b - a > 200:
            out.append((a, b))
        if len(out) >= MAX_PASSAGES:
            break
    return out


def select_spans(article: str, query: str, scorer=relevance, top_k: int = TOP_K,
                 facts: list[str] | None = None):
    """Up to top_k non-overlapping windows, in article order.
    Returns (spans, best_score); spans is [] when the article has no usable window.

    Without `facts` this is plain top-k by cross-encoder score. With them (the
    question's own names/numbers, never the answer) each pick maximises the
    number of facts NOT yet covered, ties broken by score: the facts are spread
    through the article, so the 2nd and 3rd best-scoring windows tend to repeat
    the first one's facts instead of adding new ones."""
    ws = windows(article)
    if not ws:
        return [], 0.0
    scores = np.asarray(scorer([(article[a:b], query) for a, b in ws]), dtype=float)
    chosen, covered = [], set()
    order = [int(i) for i in np.argsort(-scores)]
    while len(chosen) < top_k:
        cands = [i for i in order
                 if all(ws[i][1] <= ca or ws[i][0] >= cb for ca, cb, _ in chosen)]
        if not cands:
            break
        if facts:
            def gain(i):
                low = article[ws[i][0]:ws[i][1]].lower()
                return len({f for f in facts if f.lower() in low} - covered)
            best = max(cands, key=lambda i: (gain(i), scores[i]))
            low = article[ws[best][0]:ws[best][1]].lower()
            covered |= {f for f in facts if f.lower() in low}
        else:
            best = cands[0]
        chosen.append((ws[best][0], ws[best][1], float(scores[best])))
    chosen.sort()
    return [[a, b] for a, b, _ in chosen], max(c[2] for c in chosen)


def verify_verbatim(article: str, spans: list, texts: list[str]) -> None:
    """HARD INVARIANT: every stored span is exactly the article substring.
    Raises ValueError otherwise (checks ordering and overlap too)."""
    if not spans or len(spans) != len(texts):
        raise ValueError("no spans or span/text count mismatch")
    prev_end = -1
    for (a, b), t in zip(spans, texts):
        if not (0 <= a < b <= len(article)) or article[a:b] != t:
            raise ValueError(f"span [{a},{b}) is not verbatim article text")
        if a < prev_end:
            raise ValueError(f"span [{a},{b}) overlaps or is out of order")
        prev_end = b


def build_hook(article: str, query: str, scorer=relevance, facts=None):
    """(passage_text, spans, score) with the verbatim invariant already checked."""
    spans, score = select_spans(article, query, scorer, facts=facts)
    texts = [article[a:b] for a, b in spans]
    verify_verbatim(article, spans, texts)
    return "\n\n".join(texts), spans, score


# ---- measurement: the question's facts present in a text -------------------

_GENERIC = set("""what which give who whom whose name when where why how identify
    this that these those the a an in on at of for from with by it its he she
    they his her their there here is are was were do does did can could would
    one two three four five six seven eight nine ten first second third
    complete fill connect find guess answer question clue hint note x y""".split())


def question_facts(question: str, answer: str) -> list[str]:
    """Capitalised names, numbers/years and quoted terms in the question, minus
    generic openers and anything the answer itself contains."""
    facts = []
    for q in re.findall(r'"([^"]{3,80})"|\u201c([^\u201d]{3,80})\u201d', question):
        facts.append(next(x for x in q if x))
    facts += re.findall(r"\b\d[\d,.]*\d\b|\b\d\b", question)
    for ph in re.findall(r"\b[A-Z][\w'\u2019-]+(?:\s+[A-Z][\w'\u2019-]+)*", question):
        words = [w for w in ph.split() if w.lower() not in _GENERIC]
        if words:
            facts.append(" ".join(words))
    a = answer.lower()
    atoks = set(re.findall(r"\w+", a))
    out = []
    for f in dict.fromkeys(facts):
        ftoks = re.findall(r"\w+", f.lower())
        if f.lower() in a or (ftoks and all(t in atoks for t in ftoks)):
            continue
        out.append(f)
    return out


def fact_coverage(facts: list[str], text: str) -> float | None:
    if not facts:
        return None
    low = text.lower()
    return sum(1 for f in facts if f.lower() in low) / len(facts)


def _pick_article(urls, arts, facts):
    """Of a qid's cached articles, the one holding most of the question's facts."""
    best = None
    for u in urls:
        t = arts.get(canonical_url(u))
        if t:
            c = fact_coverage(facts, t) or 0.0
            if best is None or c > best[0]:
                best = (c, u, t)
    return best


def main():
    p = argparse.ArgumentParser(description="Rebuild hooks as verbatim article passages.")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--qids", help="comma-separated question ids (overrides --limit order)")
    p.add_argument("--dry-run", action="store_true", help="measure only, write nothing")
    p.add_argument("--no-resume", dest="resume", action="store_false",
                   help="rebuild qids already in hooks_v2 (default: skip them)")
    p.add_argument("--with-answer", action="store_true",
                   help="append the answer to the retrieval query (leaky; for comparison)")
    p.add_argument("--no-fact-aware", dest="fact_aware", action="store_false",
                   help="plain top-k by score instead of fact-gain selection")
    p.set_defaults(resume=True, fact_aware=True)
    a = p.parse_args()

    conn = get_conn()
    arts = {canonical_url(u): t for u, t in conn.execute(
        "SELECT url, text FROM articles WHERE status='ok' AND text IS NOT NULL")}
    seeds = conn.execute(
        "SELECT question_id, url, urls, context FROM seeds WHERE url IS NOT NULL "
        "AND context IS NOT NULL ORDER BY question_id").fetchall()
    if a.qids:
        want = [int(x) for x in a.qids.split(",")]
        seeds = [r for r in seeds if r[0] in set(want)]
    done = built_hook_qids(conn) if (a.resume and not a.dry_run) else set()
    bank = sqlite3.connect(BANK_DB)

    rows, fails, n, t0 = [], 0, 0, time.time()
    for qid, url, urls_json, ctx in seeds:
        if qid in done:
            continue
        q = bank.execute("SELECT question_text, answer FROM questions WHERE id=?", (qid,)).fetchone()
        if not q:
            continue
        try:
            urls = list(dict.fromkeys([url] + json.loads(urls_json or "[]")))
        except Exception:
            urls = [url]
        facts = question_facts(q[0], q[1] or "")
        pick = _pick_article(urls, arts, facts)
        if not pick:
            continue
        _, src, art = pick
        query = q[0] + (" " + q[1] if a.with_answer else "")
        try:
            passage, spans, score = build_hook(art, query, facts=facts if a.fact_aware else None)
        except ValueError as e:
            fails += 1
            print(f"  FAIL qid {qid}: {e}", flush=True)
            continue
        if not a.dry_run:
            upsert_hook(conn, qid, passage, spans, src, score,
                        METHOD + ("+facts" if a.fact_aware else "") + ("+answer" if a.with_answer else ""))
        n += 1
        rows.append((qid, len(passage), score, fact_coverage(facts, ctx),
                     fact_coverage(facts, passage), fact_coverage(facts, art), len(facts)))
        r = rows[-1]
        print(f"  {n:4} qid {qid:5} len {r[1]:5} score {score:6.2f} facts {r[6]:2} "
              f"old {r[3]} new {r[4]} art {r[5]}  ({time.time()-t0:.0f}s)", flush=True)
        if n >= a.limit and not a.qids:
            break

    if not rows:
        print("nothing built")
        return
    measured = [r for r in rows if r[4] is not None]
    print(f"\n  {'dry-run, wrote nothing' if a.dry_run else 'wrote'} {n} hooks, {fails} failed, "
          f"{(time.time()-t0)/n:.1f}s/item")
    print(f"  passage length (measured) : median {int(st.median(r[1] for r in rows))} chars")
    print(f"  retriever score           : median {st.median(r[2] for r in rows):.2f}")
    print(f"  rows with measurable facts: {len(measured)}/{n}")
    if measured:
        for name, i in (("OLD summary", 3), ("NEW verbatim", 4), ("full article", 5)):
            print(f"  fact coverage {name:13}: median {st.median(r[i] for r in measured):.2f}")
        print(f"  new >= 0.8 of facts       : {sum(1 for r in measured if r[4] >= 0.8)/len(measured):.0%}")


if __name__ == "__main__":
    main()
