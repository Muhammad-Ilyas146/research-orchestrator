from research_orchestrator.citations import check, cited_ids, normalize, render_sources, sentences


def test_citation_after_the_full_stop_stays_with_its_sentence():
    text = "The telescope launched in 2021. [S3] It orbits the Sun at L2. [S4][S5]"
    assert (
        normalize(text) == "The telescope launched in 2021 [S3]. It orbits the Sun at L2 [S4][S5]."
    )
    assert sentences(text) == [
        "The telescope launched in 2021 [S3].",
        "It orbits the Sun at L2 [S4][S5].",
    ]


def test_grouped_citations_are_parsed():
    assert cited_ids("A fact [S1, S4] and another [S2; 7].") == [1, 4, 2, 7]


def test_headings_tables_and_short_fragments_are_not_claims():
    md = (
        "# Title\n\n## Section\n\n| a | b |\n|---|---|\n**Key points:**\n"
        "- The mirror is 6.5 metres wide [S1].\n- Gold coated.\n"
    )
    assert sentences(md) == ["The mirror is 6.5 metres wide [S1]."]


def test_check_counts_coverage_and_invalid_ids():
    md = (
        "The mirror is 6.5 metres wide [S1]. It has eighteen hexagonal segments [S9]. "
        "Nobody cited this sentence at all."
    )
    rep = check(md, {1, 2})
    assert rep.sentences == 3
    assert rep.cited_sentences == 1  # S9 does not exist, so it does not count as cited
    assert rep.invalid_ids == [9]
    assert rep.validity == 0.5
    assert rep.uncited_examples[-1] == "Nobody cited this sentence at all."


def test_sources_section_lists_only_cited_sources():
    sources = [{"id": 1, "title": "A", "url": "u1"}, {"id": 2, "title": "B", "url": "u2"}]
    out = render_sources("Fact one [S2].", sources)
    assert out.endswith("## Sources\n\n- [S2] B — u2\n")
    assert "[S1]" not in out
