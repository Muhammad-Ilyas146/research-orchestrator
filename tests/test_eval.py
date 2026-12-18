"""The evaluation runs against a real model in GitHub Actions; this checks its plumbing offline."""

from eval.run import run_topic, summarize, table
from research_orchestrator.graph import Deps, build_graph
from research_orchestrator.sources import LocalDocsSearch
from tests.conftest import DOCS, default_llm

VERDICTS = {
    "verdicts": [
        {"index": 1, "verdict": "supported"},
        {"index": 2, "verdict": "unsupported"},
        {"index": 3, "verdict": "partial"},
        {"index": 4, "verdict": "SUPPORTED"},
    ]
}


def test_eval_compares_graph_and_single_call(settings):
    llm = default_llm(judge=VERDICTS)
    graph = build_graph(Deps(llm, LocalDocsSearch(DOCS), settings))
    row = run_topic(llm, graph, {"id": "t", "topic": "Northwind", "instructions": ""})

    for mode in ("graph", "single_call"):
        assert row[mode]["coverage"] == 1.0
        assert row[mode]["judge"] == {
            "judged": 4,
            "supported": 2,
            "partial": 1,
            "unsupported": 1,
            "examples": [row[mode]["judge"]["examples"][0]],
        }
    assert row["graph"]["llm_calls"] == 4  # planner, analyst, writer, critic
    assert row["single_call"]["llm_calls"] == 2
    assert "findings" not in llm.prompts["writer"][1].lower()  # baseline had no analyst

    s = summarize([row, row])
    assert s["graph"]["supported"] == 0.5 and s["graph"]["approved_by_critic"] == 2
    md = table(s, 2)
    assert "| Cited sentences supported by the source (judge) | 50% | 50% |" in md
