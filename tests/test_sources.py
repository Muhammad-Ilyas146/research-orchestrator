import httpx

from research_orchestrator.sources import LocalDocsSearch, WikipediaSearch, chunk, rank
from tests.conftest import DOCS


def test_chunks_respect_paragraphs_and_split_long_ones():
    text = "Short one.\n\nShort two.\n\n" + "A long sentence here. " * 80
    parts = chunk(text, max_chars=200)
    assert parts[0] == "Short one.\nShort two."
    assert all(len(p) <= 320 for p in parts)
    assert "".join(parts).count("A long sentence here.") == 80


def test_local_search_finds_the_right_section():
    hits = LocalDocsSearch(DOCS).search("express shipping fee", k=1)
    assert hits[0].title == "shipping.md — Delivery times"
    assert "12 dollars" in hits[0].text


def test_rank_drops_passages_with_no_matching_terms():
    search = LocalDocsSearch(DOCS)
    assert rank("quantum chromodynamics", search.passages, k=5) == []


def _wiki_transport(request: httpx.Request) -> httpx.Response:
    params = request.url.params
    assert "research-orchestrator" in request.headers["user-agent"]
    if params.get("list") == "search":
        return httpx.Response(200, json={"query": {"search": [{"title": "Tarbela Dam"}]}})
    extract = (
        "Tarbela Dam is an earth-filled dam on the Indus River in Pakistan.\n\n"
        "== Sedimentation ==\nSediment from the Indus reduces the reservoir's storage "
        "capacity every year.\n\n"
        "== References ==\nSediment sediment sediment.\n"
    )
    return httpx.Response(
        200, json={"query": {"pages": [{"title": "Tarbela Dam", "extract": extract}]}}
    )


def test_wikipedia_search_returns_ranked_passages_and_skips_references():
    client = httpx.Client(
        transport=httpx.MockTransport(_wiki_transport),
        headers={"User-Agent": "research-orchestrator/test"},
    )
    hits = WikipediaSearch(client).search("Tarbela sedimentation", k=3)
    assert hits[0].title == "Tarbela Dam — Sedimentation"
    assert hits[0].url == "https://en.wikipedia.org/wiki/Tarbela_Dam"
    assert all("References" not in h.title for h in hits)
