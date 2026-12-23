"""Offline tests for hook_completeness. pytest is not installed in this env, so
these are plain asserts: python3 -m tests.test_hook_completeness"""

from src.generate.hook_completeness import check_hook, needed_facts, hook_contains

NIRMA_Q = "What connects Karsanbhai Patel’s daughter Nirupama and music composer Ved Pal?"
NIRMA_HOOK = ("Nirma's advertising jingle became one of the most recognizable in India. "
              "The jingle, \"Washing powder Nirma,\" was central to the brand's marketing.")
NIRMA_A = "THE NIRMA JINGLE"


def names(facts):
    return {f.text for f in facts}


def test_nirma_fails_with_three_names_missing():
    r = check_hook(NIRMA_HOOK, NIRMA_Q, NIRMA_A)
    assert r.status == "fail" and not r.ok
    assert {f.text for f in r.missing} == {"Karsanbhai Patel", "Nirupama", "Ved Pal"}, r.missing


def test_complete_hook_passes():
    hook = "Karsanbhai Patel founded Nirma. His daughter Nirupama died young; Ved Pal composed the jingle."
    r = check_hook(hook, NIRMA_Q, NIRMA_A)
    assert r.ok and r.status == "pass" and r.coverage == 1.0, r


def test_interrogatives_not_facts():
    f = names(needed_facts("Give the name of the river. What is it? Which one? How old? Identify Ganga.", "x"))
    assert not ({"What", "Give", "Which", "How", "Identify"} & f), f
    assert "Ganga" in f


def test_answer_terms_not_required():
    r = check_hook("Mumbai is a port city.", "Which city, home to Dharavi, is meant?", "Dharavi")
    assert "Dharavi" not in names(r.facts)
    r = check_hook("A hook with Berlin.", "Where did Berlin Wall fall in 1989?", "Berlin Wall")
    assert names(r.facts) == {"1989"}, r.facts


def test_gap_marker_own_reason():
    r = check_hook("Ved Pal composed it. [GAP: the daughter's name]", "Who is Ved Pal?", "x")
    assert not r.ok and r.reasons == ["gap_marker"], r.reasons


def test_normalisation():
    f = needed_facts("Karsanbhai Patel’s firm", "x")[0]
    assert hook_contains("Karsanbhai Patel founded it", f)
    assert hook_contains("the company of Karsanbhai Patel's", f)
    assert hook_contains("Patel and Karsanbhai", f)           # first+last rule
    assert not hook_contains("Mr Patel founded it", f)          # last token alone is not enough
    zf = needed_facts("Zoë Müller wrote it", "x")[0]
    assert hook_contains("zoe muller wrote", zf)
    nf = needed_facts("In 1,500 years the 15th emperor", "x")
    assert hook_contains("1500 ago", [f for f in nf if f.tokens == ("1500",)][0])
    assert hook_contains("the 15 rulers", [f for f in nf if f.tokens == ("15",)][0])


def test_format_words_and_small_numbers_not_facts():
    f = names(needed_facts("ID the movie in 3 words. FITB: round 2", "x"))
    assert f == set(), f


def test_generic_sentence_initial_words_not_facts():
    f = names(needed_facts("Born in Pune, he later became Chief Officer. Located near Hampi. Logo shown. "
                           "Taking Tagore as muse.", "x"))
    assert not ({"Born", "Located", "Logo", "Taking", "Chief", "Officer"} & f), f
    assert {"Pune", "Hampi", "Tagore"} <= f, f
    assert "Nirma" in names(needed_facts("Nirma's jingle", "x"))        # possessive keeps it


def test_nested_names_keep_longest():
    f = names(needed_facts("The Global Commission on Drug Policy; Captain Robert Falcon Scott led it. "
                           "The Commission and Scott agreed.", "x"))
    assert "Commission" not in f and "Scott" not in f, f
    assert "Global Commission" in f and "Robert Falcon Scott" in f, f


def test_aliases():
    uk = needed_facts("a firm in the UK and the USA", "x")
    assert hook_contains("based in the United Kingdom and the United States of America", uk[0])
    assert all(hook_contains("U.K. and U.S.A. markets", f) for f in uk)
    assert not hook_contains("based in England", uk[0])                  # not an alias
    nov = needed_facts("On 3 Nov 2016 it fell", "x")
    assert all(hook_contains("It fell in November 2016, on the 3rd", f) for f in nov), nov


def test_month_only_with_date():
    assert not names(needed_facts("It rained in June.", "x"))
    f = needed_facts("Shot on January 25, 2017 and on 5th February.", "x")
    assert {"January", "February"} <= names(f), f


def test_quantity_matches_on_number_alone():
    f = needed_facts("He ruled for 18 years and walked 650 km.", "x")
    assert {x.tokens for x in f} == {("18",), ("650",)}, f
    assert check_hook("a reign of eighteen summers, 650 kilometres away", "He ruled for 18 years and walked 650 km.", "x").ok


def test_holdout_invariant_to_gate():
    """Frozen hold-out qids are identical with the gate on or off; only train shrinks."""
    import json, tempfile
    from pathlib import Path
    from src.generate import build_pairs as bp
    good = dict(answer="Nirma", context="Karsanbhai Patel founded Nirma.", question="Who is Karsanbhai Patel?")
    bad = dict(answer="Nirma", context="A detergent brand.", question="Who is Karsanbhai Patel?")
    recs = [dict(good, qid=1, url="u1", all_urls={"u1"}), dict(bad, qid=2, url="u2", all_urls={"u2"}),
            dict(bad, qid=3, url="u3", all_urls={"u3"}), dict(good, qid=4, url="u4", all_urls={"u4"})]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "holdout.json"
        path.write_text(json.dumps({"qids": [2, 4], "urls": ["u2", "u4"]}))
        out = {}
        for flag in (True, False):
            bp.REQUIRE_COMPLETE_HOOK = flag
            train, test = bp.apply_frozen(recs, path)
            train = bp.apply_completeness_gate(train, test)
            out[flag] = ({r["qid"] for r in train}, {r["qid"] for r in test})
    bp.REQUIRE_COMPLETE_HOOK = True
    assert out[True][1] == out[False][1] == {2, 4}          # hold-out identical, incl. the failing qid 2
    assert out[True][0] == {1} and out[False][0] == {1, 3}   # gate only removed the failing TRAIN row 3


def test_unmeasurable():
    r = check_hook("anything", "what is the capital of the place", "x")
    assert r.status == "unmeasurable" and not r.ok and not r.facts


if __name__ == "__main__":
    n = 0
    for k, v in sorted(globals().items()):
        if k.startswith("test_"):
            v()
            n += 1
            print("ok", k)
    print(f"{n} passed")
