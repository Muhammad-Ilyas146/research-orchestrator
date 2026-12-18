import pytest

from research_orchestrator.llm import LLMError, extract_json
from research_orchestrator.schemas import ResearchPlan
from tests.conftest import FakeLLM


def test_json_inside_fences_and_chatter_is_extracted():
    reply = 'Sure! Here it is:\n```json\n{"a": [1, 2]}\n```\nHope that helps.'
    assert extract_json(reply) == '{"a": [1, 2]}'


def test_invalid_json_gets_one_repair_attempt():
    llm = FakeLLM(planner=["not json at all", '{"questions": ["q"], "search_queries": ["s"]}'])
    plan = llm.json("sys", "user", ResearchPlan, role="planner")
    assert plan.questions == ["q"]
    assert "was not valid" in llm.prompts["planner"][1]


def test_still_invalid_after_repair_raises():
    llm = FakeLLM(planner=["nope", '{"questions": []}'])
    with pytest.raises(LLMError):
        llm.json("sys", "user", ResearchPlan, role="planner")
