"""Offline tests for rebuild_hooks / hooks_v2. pytest is not installed here, so
these are plain asserts:  python3 -m tests.test_rebuild_hooks
(pytest would also collect the test_* functions unchanged)."""
import json
import tempfile
from pathlib import Path

from src.generate import rebuild_hooks as rh
from src.generate import store

ART = " ".join(f"Sentence number {i} about topic {i % 7} and Person{i}." for i in range(400))


def stub_scorer(pairs):
    """Deterministic: score = how many digits of the window's first number match."""
    return [float(hash(p[:40]) % 1000) / 10 for p, _ in pairs]


def _temp_store():
    store.SOURCES_DB = Path(tempfile.mkdtemp()) / "s.sqlite"


def test_verbatim_invariant():
    passage, spans, _ = rh.build_hook(ART, "q", scorer=stub_scorer)
    assert spans and passage == "\n\n".join(ART[a:b] for a, b in spans)
    for a, b in spans:
        assert ART[a:b] and (a == 0 or ART[a - 1] == " ")      # starts at a sentence


def test_tampered_span_rejected():
    spans = [[0, 100]]
    for bad in (ART[0:99] + "X", ART[0:100].replace("Sentence", "Sentenxe"), ART[1:101]):
        try:
            rh.verify_verbatim(ART, spans, [bad])
        except ValueError:
            continue
        raise AssertionError("tampered span accepted")
    try:
        rh.verify_verbatim(ART, [[0, len(ART) + 5]], [ART])
        raise AssertionError("out-of-range span accepted")
    except ValueError:
        pass


def test_spans_ordered_non_overlapping():
    for facts in (None, ["Person10", "Person300"]):
        _, spans, _ = rh.build_hook(ART, "q", scorer=stub_scorer, facts=facts)
        assert 1 <= len(spans) <= rh.TOP_K
        for (a, b), (c, d) in zip(spans, spans[1:]):
            assert b <= c, (spans,)


def test_fact_aware_adds_new_facts():
    facts = ["Person10", "Person390"]
    _, spans, _ = rh.build_hook(ART, "q", scorer=lambda ps: [0.0] * len(ps), facts=facts)
    text = " ".join(ART[a:b] for a, b in spans)
    assert all(f in text for f in facts)


def test_resume_and_idempotent_table():
    _temp_store()
    c = store.get_conn()
    c.close()
    c = store.get_conn()                                         # created twice: no error
    assert store.built_hook_qids(c) == set()
    store.upsert_hook(c, 5, "p", [[0, 1]], "u", 1.0, "m")
    store.upsert_hook(c, 5, "p2", [[0, 2]], "u", 2.0, "m")       # upsert, not duplicate
    assert store.built_hook_qids(c) == {5}
    assert c.execute("SELECT passage_text FROM hooks_v2").fetchall() == [("p2",)]
    assert json.loads(c.execute("SELECT spans_json FROM hooks_v2").fetchone()[0]) == [[0, 2]]


def test_question_facts_exclude_answer_and_generic():
    f = rh.question_facts('What did Tata launch in 1998 called "Indica"? Give Ratan.', "Ratan Tata")
    assert "1998" in f and "Indica" in f and "What" not in f and "Give" not in f
    assert not any("Tata" in x or "Ratan" in x for x in f)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} passed")
