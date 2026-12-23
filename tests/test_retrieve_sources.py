"""Offline tests for src/generate/retrieve_sources.py. Wikipedia is stubbed; no network, no LLM.

    python3 -m tests.test_retrieve_sources
"""

from src.generate import retrieve_sources as rs

PAD = " Filler sentence about nothing in particular, repeated to pad the page out." * 20


def page(lead: str, body: str = "") -> str:
    return lead + " " + body + PAD


def stub(monkey: dict, pages: dict[str, str], links: dict[str, list[str]] | None = None,
         search: dict[str, list[str]] | None = None, fail_search: bool = False):
    """Install stubs; returns a restore function."""
    orig = (rs._wiki_search, rs._wiki_page, rs._wiki_links, rs._seed_pages)

    def s(q, n):
        if fail_search:
            raise OSError("HTTP 429")
        return (search or {}).get(q, list(pages))[:n]
    rs._wiki_search = s
    rs._wiki_page = lambda t: (t, pages[t])
    rs._wiki_links = lambda t: (links or {}).get(t, [])
    rs._seed_pages = lambda qid: []
    return lambda: setattr_all(orig)


def setattr_all(orig):
    rs._wiki_search, rs._wiki_page, rs._wiki_links, rs._seed_pages = orig


Q = "Which sprinter, nicknamed the Flying Sikh, won gold at the 1958 Asian Games in Tokyo?"
A = "Milkha Singh"


def run(pages, **kw):
    restore = stub({}, pages, **kw)
    try:
        return rs.retrieve(Q, A)
    finally:
        restore()


def test_claims_exclude_the_answer():
    claims, reason = rs.extract_claims(Q, A)
    assert reason is None and claims, (claims, reason)
    assert not any("milkha" in c.lower() for c in claims), claims


def test_dialogue_is_unsourceable():
    q = "Who said this? \"I will go there.\" Who replied? \"I do not know, you tell me.\" What did we say?"
    claims, reason = rs.extract_claims(q, "Jurassic Park")
    assert reason == "dialogue" and claims == []
    assert rs.retrieve(q, "Jurassic Park").status == "UNSOURCEABLE"


def test_negated_name_is_not_a_claim():
    claims, _ = rs.extract_claims("Which empire (not the Mughals) ruled Delhi in 1206?", "Delhi Sultanate")
    assert not any("mughal" in c.lower() for c in claims), claims


def test_page_that_states_the_facts_is_sufficient_and_spans_are_verbatim():
    text = page("Milkha Singh, known as the Flying Sikh, is an Indian sprinter.",
                "He won gold at the 1958 Asian Games in Tokyo.")
    r = run({"Milkha Singh": text})
    assert r.status == "SUFFICIENT", (r.status, r.unsupported, r.notes)
    assert r.evidence and all(e.passage == text[e.start:e.end] for e in r.evidence)
    assert len(r.articles) <= rs.MAX_ARTICLES


def test_bare_mention_on_a_homonym_page_is_rejected():
    far = "x" * 3000
    text = page("Ved Pal is a politician from Haryana.", far + " Later he met the Flying Sikh once.")
    pg = rs.Page("Ved Pal", "u", text)
    got = rs.support(pg, ["Flying Sikh"], [])
    assert got == {}, got


def test_spelling_variant_is_accepted():
    pg = rs.Page("Mahatma", "u", page("Mohandas Karamchand Gandhi was an Indian lawyer."))
    assert 0 in rs.support(pg, ["Mohandas Karamchund Gandhi"], [])


def test_stub_page_is_followed_to_the_real_article():
    real = page("Milkha Singh, known as the Flying Sikh, is an Indian sprinter.",
                "He won gold at the 1958 Asian Games in Tokyo.")
    r = run({"Flying Sikh": "Flying Sikh may refer to Milkha Singh.", "Milkha Singh": real},
            links={"Flying Sikh": ["Milkha Singh"]}, search={q: ["Flying Sikh"] for q in
                   rs.extract_claims(Q, A)[0]})
    assert r.status == "SUFFICIENT" and "Milkha Singh" in r.articles, (r.status, r.articles, r.notes)


def test_at_most_three_articles():
    claims, _ = rs.extract_claims(Q, A)
    pages = {f"P{i}": page(f"{c} is a thing.") for i, c in enumerate(claims)}
    r = run(pages)
    assert len(r.articles) <= rs.MAX_ARTICLES


def test_unrelated_pages_give_unsourceable_not_sufficient():
    r = run({"Cheese": page("Cheese is a dairy product made from milk.")})
    assert r.status in ("UNSOURCEABLE", "PARTIAL") and r.unsupported, r.status


def test_failed_calls_make_the_verdict_incomplete():
    restore = stub({}, {}, fail_search=True)
    try:
        r = rs.retrieve(Q, A)
    finally:
        restore()
    assert r.status == "INCOMPLETE" and any("failed" in n for n in r.notes), (r.status, r.notes)


# ── v2: need filter + Google (web search and page fetch stubbed) ──────────────

QW = "Cosmos Redshift 7 is a galaxy in the constellation Sextans about 12.9 billion light years away. Whom is it named after?"
AW = "Cristiano Ronaldo (CR7)"
DERIV = "The name Cosmos Redshift 7 abbreviates to CR7, the nickname of Cristiano Ronaldo."


def stub_web(results: dict[str, list[dict]], pages: dict[str, tuple[str, str]], fail=False):
    orig = (rs._web_search, rs._fetch_url, rs._seed_pages)

    def srch(q, n):
        if fail:
            return [], False
        for key, hits in results.items():
            if key in q:
                return hits, True
        return [], True
    rs._web_search = srch
    rs._fetch_url = lambda url: pages[url]
    rs._seed_pages = lambda qid: []
    return lambda: (setattr(rs, "_web_search", orig[0]), setattr(rs, "_fetch_url", orig[1]),
                    setattr(rs, "_seed_pages", orig[2]))


def hit(url, title="t", body=""):
    return {"href": url, "title": title, "body": body}


def test_derivation_marks_needed_clues():
    assert rs.claim_in_derivation("Cosmos Redshift 7", DERIV)
    assert not rs.claim_in_derivation("12.9 billion", DERIV)
    assert not rs.claim_in_derivation("Sextans", None)


def test_answer_in_hits_needs_the_whole_phrase():
    ans = rs.answer_phrases(AW)
    assert rs.answer_in_hits(ans, [hit("u1", "CR7 galaxy", "named after Cristiano Ronaldo")])
    assert rs.answer_in_hits(ans, [hit("u2", "Ronaldo goals", "Cristiano scored")]) is None


def test_queries_are_short_quoted_and_site_restricted():
    q1, qa, q2, q3 = rs.build_queries("Sextans", QW, AW)
    assert len(q1.split()) <= 6 and "sextans" in q1 and "constellation" in q1.lower()
    assert "cristiano" in qa and "ronaldo" in qa                    # claim + the answer's words
    assert q2.startswith('"Sextans"') and q3.endswith("site:wikipedia.org")


def test_decorative_clue_is_skipped_and_needed_clue_is_sourced():
    lead = "Cosmos Redshift 7 (CR7) is a galaxy named after Cristiano Ronaldo, the footballer."
    page_txt = page(lead, "It lies in the constellation Sextans. Its light travel distance is 12.9 billion years.")
    url = "https://en.wikipedia.org/wiki/Cosmos_Redshift_7"
    restore = stub_web({"Cosmos Redshift": [hit(url, "Cosmos Redshift 7", "named after Cristiano Ronaldo")]},
                       {url: ("Cosmos Redshift 7", page_txt)})
    try:
        r = rs.retrieve_web(QW, AW, derivation=DERIV)
    finally:
        restore()
    skipped = [c for c, _ in r.not_needed]
    assert any("12.9" in c for c in skipped), (r.not_needed, r.claims)
    assert r.status == "SUFFICIENT", (r.status, r.unsupported, r.notes)
    assert all(e.passage == page_txt[e.start:e.end] for e in r.evidence)
    assert r.version == "retrieve_v2" and r.searches >= 1


def test_failed_google_search_is_incomplete_not_found_nothing():
    restore = stub_web({}, {}, fail=True)
    try:
        r = rs.retrieve_web(QW, AW, derivation=None)
    finally:
        restore()
    assert r.status in ("INCOMPLETE", "UNSOURCEABLE") and any("failed" in n for n in r.notes), (r.status, r.notes)


def test_search_cap_is_enforced():
    restore = stub_web({}, {})
    try:
        r = rs.retrieve_web(QW, AW, derivation=None, cap=2)
    finally:
        restore()
    assert r.searches <= 2 and any("cap" in n for n in r.notes)


def test_joined_spelling_and_reference_list_mentions():
    pg = rs.Page("Nirma", "u", page("Nirma is a detergent brand. The jingle music was composed by VedPal Verma."))
    assert 0 in rs.support(pg, ["Ved Pal"], [])                      # 'VedPal' accepted
    body = "x " * 900
    refs = page("Abdul Khaliq was a sprinter.", body + " References 1. Remembering Abdul Khaliq, The Flying Bird Of Asia. India Times.")
    pg2 = rs.Page("Abdul Khaliq", "u", refs)
    assert pg2.cut < len(refs)
    assert 0 not in rs.support(pg2, ["Flying Bird Of Asia"], [])    # only a citation title: not support


def test_identity_only_page_does_not_make_a_verdict_sufficient():
    q = "What links the daughter Nirupama and the music composer Vedpal?"
    url = "https://example.org/vedpal"
    about = page("Vedpal Verma was a film music composer from Rajasthan.", "He also wrote lyrics. " * 30)
    restore = stub_web({"vedpal": [hit(url, "Vedpal Verma", "Vedpal Verma music composer")]}, {url: ("Vedpal Verma", about)})
    try:
        r = rs.retrieve_web(q, "Nirma jingle", derivation="The composer Vedpal and the daughter Nirupama link to Nirma.")
    finally:
        restore()
    assert r.status != "SUFFICIENT", (r.status, r.unsupported)


def test_a_two_part_answer_needs_evidence_for_both_parts():
    ev = [rs.Evidence("Flying Bird Of Asia", "T", "u", 0, 10, "Abdul Khaliq was the Flying Bird of Asia.")]
    assert rs.answer_parts_missing("Abdul Khaliq, Jawaharlal Nehru", ev) == ["Jawaharlal Nehru"]
    assert rs.answer_parts_missing("Cristiano Ronaldo (CR7)", ev) == []        # alias, one part
    assert rs.answer_parts_missing("Abdul Khaliq", ev) == []


def test_snippet_cut_short_is_rescued_by_the_wikipedia_lead():
    q = "Who composed it? The author Pydimarri Venkata Subba Rao wrote it in 1962 as a district officer."
    url = "https://en.wikipedia.org/wiki/Pydimarri_Venkata_Subba_Rao"
    lead = "Pydimarri Venkata Subba Rao was an Indian author best remembered as the composer of the National Pledge."
    restore = stub_web({"pydimarri": [hit(url, "Pydimarri Venkata Subba Rao", "best remembered as the composer of the")]},
                       {url: ("Pydimarri Venkata Subba Rao", page(lead))})
    try:
        r = rs.retrieve_web(q, "National Pledge", derivation=None)
    finally:
        restore()
    assert any("lead of Wikipedia" in n for n in r.notes), r.notes
    assert r.status == "SUFFICIENT", (r.status, r.unsupported, r.notes)


def main() -> None:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok    {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__} {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
