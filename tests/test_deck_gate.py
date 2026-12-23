"""Offline tests for the DECK integrity gate (text_integrity.check_deck). No network.
Real examples: questions the strict video gate refused on 2026-10-15 although they are intact.

    python3 -m tests.test_deck_gate
"""

from src.measure.text_integrity import check, check_deck

INTACT = [
    # 66 refused for the "am" stub
    "What am I talking about? Cotton is made up of chains of cellulose and is spun into thread.",
    "Mirza Ismail was introduced by saying “I am a Tamil Kannadiga, a Muslim Kannadiga and an Indian”.",
    # 303 refused for "no interrogative": plot one-liners and imperatives
    "Wife cheats on and with her husband.",
    "Protagonist comes up with the most elaborate comeback for vandalism done to his wall by a kid.",
    "ID the film in which it was featured, a decade back",
    # 241 refused for no terminal punctuation: bracket, quote, list item
    "Fill in the blanks. (1st blank is operative and sufficient for points)",
    "Name two sportspersons from Bengal who are brand ambassadors of a TMT bar company",
    # 60 refused for "dangling letters": list markers, i.e., hyphenated forms
    "What is Operation Hindustan? a. It is a project b. Oh, it is a plan c. Neither of these",
    "a) How do we better know him? b) He is said to be an expert of what?",
    "The climax was shot first, i.e., in reverse, and then the rest of the film.",
    "X published e-books and a user can read the e-book offline",
    "The highest quality music (y-axis) came from composers with a high quantity of output",
    # a short but good question the 60-char floor refused
    "Who discovered the famous Amarnath Yatra?",
]
DAMAGED = [
    "the son of the director g of the Nigerian Broadcasting Corporation",
    "What was the away kit s d inspired by when it was launched",
    "The inve of the printing press changed how books were produced",
    "Which",
    "",
]
MEDIA = [
    "Identify the song inspired from the following audio:",
    "Identify the movie from the clip. Listen to the dialogue and guess",
    "What is shown in the image? Images follow on the next slide",
]


def test_intact_questions_pass():
    for q in INTACT:
        r = check_deck(q)
        assert r.ok, (q, r.problems)


def test_the_old_video_gate_still_refuses_them():
    """The strict gate is unchanged: gold numbers stay comparable."""
    refused = sum(1 for q in INTACT if not check(q).ok)
    assert refused >= 8, refused            # most of these are refused by the video gate


def test_real_damage_still_refused():
    for q in DAMAGED:
        r = check_deck(q)
        assert not r.ok and r.problems, (q, r)


def test_media_dependence_is_named():
    for q in MEDIA:
        r = check_deck(q)
        assert not r.ok and any(p.startswith("media-dependent") for p in r.problems), (q, r.problems)


def test_the_word_am_is_not_a_stub():
    assert check_deck("I am sure that the answer is a famous city in Europe").ok


def test_single_letter_tokens_with_punctuation_are_markers():
    assert check_deck("List the winners: a. Ravi b. Sita c. Arjun and explain why").ok
    assert not check_deck("the director g of the corporation").ok     # the damage case


def main() -> None:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok    {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
