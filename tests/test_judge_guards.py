"""Offline tests for the explanation judge's guards (no network: call_zai is patched).
pytest is not installed here, so these are plain-assert functions:

    python3 -m tests.test_judge_guards
"""

import json
import os
import tempfile
from pathlib import Path

from src.llm import explanation_judge as ej

Q = "Groundlings paid a penny and the money was kept in a box. What term arose from this?"
A = "Box Office"


def _reply(monkeypatch_target, text):
    monkeypatch_target.call_zai = lambda *a, **k: text


def test_not_explains_is_not_explains():
    _reply(ej, json.dumps({"verdict": "NOT EXPLAINS", "derivation": "steps"}))
    v = ej.judge_full(Q, A)
    assert v.explains is None and v.status == "failed", v
    assert any("UNPARSEABLE" in p for p in v.problems)
    assert ej.judge(Q, A)[0] is None


def test_exact_verdicts_still_work():
    _reply(ej, json.dumps({"verdict": "explains", "derivation": "box -> box office"}))
    assert ej.judge_full(Q, A).status == "explains"
    _reply(ej, json.dumps({"verdict": "SATISFIES", "derivation": ""}))
    v = ej.judge_full(Q, A)
    assert v.explains is False and v.status == "satisfies"


def test_empty_derivation_is_downgraded_not_satisfies():
    _reply(ej, json.dumps({"verdict": "EXPLAINS", "derivation": "  "}))
    v = ej.judge_full(Q, A)
    assert v.explains is False and v.status == "downgraded_no_derivation", v
    assert ej.judge(Q, A) == (False, "")      # legacy signature unchanged


def test_non_object_json_is_failed():
    _reply(ej, "[1, 2]")
    assert ej.judge_full(Q, A).status == "failed"


def test_cache_key_changes_with_prompt_model_budget():
    base = ej.cache_key(Q, A)
    assert base != ej.legacy_key(Q, A)
    saved = (ej.SYSTEM, ej.MODEL, ej.BUDGET)
    try:
        ej.SYSTEM = saved[0] + " x"
        k_prompt = ej.cache_key(Q, A)
        ej.SYSTEM = saved[0]
        ej.MODEL = "other-model"
        k_model = ej.cache_key(Q, A)
        ej.MODEL = saved[1]
        ej.BUDGET = saved[2] + 1
        k_budget = ej.cache_key(Q, A)
    finally:
        ej.SYSTEM, ej.MODEL, ej.BUDGET = saved
    assert len({base, k_prompt, k_model, k_budget}) == 4
    assert ej.cache_key(Q, A) == base


def test_old_format_cache_is_not_served_for_new_key():
    with tempfile.TemporaryDirectory() as d:
        cache = Path(d) / "c.json"
        old = {ej.legacy_key(Q, A): {"explains": True, "derivation": "old"}}
        cache.write_text(json.dumps(old))
        calls = []
        ej.call_zai = lambda *a, **k: calls.append(1) or json.dumps(
            {"verdict": "SATISFIES", "derivation": ""})
        rows = ej.score_all([(Q, A)], cache=cache)
        assert calls, "old-key entry must not satisfy the new key"
        assert rows[0]["explains"] is False
        store = json.loads(cache.read_text())
        assert ej.legacy_key(Q, A) in store, "old entry must stay in the file"


def test_atomic_write_leaves_old_file_on_interrupt():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.json"
        p.write_text('{"keep": 1}')
        real = os.replace

        def boom(*a, **k):
            raise OSError("interrupted")
        os.replace = boom
        try:
            try:
                ej._atomic_write(p, '{"new": 2}')
                raise AssertionError("should have raised")
            except OSError:
                pass
        finally:
            os.replace = real
        assert json.loads(p.read_text()) == {"keep": 1}
        assert [f.name for f in Path(d).iterdir()] == ["c.json"], "temp file left behind"
        ej._atomic_write(p, '{"new": 2}')
        assert json.loads(p.read_text()) == {"new": 2}


def test_damaged_input_is_refused_with_problems():
    ej.call_zai = lambda *a, **k: (_ for _ in ()).throw(AssertionError("API called"))
    v = ej.judge_full("Short one", "x")
    assert v.status == "damaged" and v.explains is None
    assert any(p.startswith("too short") for p in v.problems), v.problems
    legacy = ej.judge("Short one", "x")
    assert legacy[0] is None and legacy[1].startswith("DAMAGED:")


def test_prompt_v3_rules_present():
    """Silent prompt regression guard: the name-derivation rule and the lookup test
    must stay in SYSTEM, and the prompt hash must change if the text does."""
    s = ej.SYSTEM
    assert "NAME DERIVATIONS" in s and "meaning" in s and "acronym" in s
    assert "LOOKUP" in s and "single retrievable fact" in s
    assert "Bhutan" in s and "Salman Rushdie" in s       # worked examples present
    assert "a solver either knows it or does not" not in s  # the sentence that caused the misses
    old = ej.prompt_hash()
    ej.SYSTEM = s + " "
    try:
        assert ej.prompt_hash() != old
    finally:
        ej.SYSTEM = s


def main() -> None:
    real = ej.call_zai
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok    {name}")
        except Exception as e:                      # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {e!r}")
        finally:
            ej.call_zai = real
    print(f"{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
