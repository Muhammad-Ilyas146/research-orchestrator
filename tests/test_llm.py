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


def test_temporary_provider_errors_are_retried(monkeypatch):
    from types import SimpleNamespace

    import httpx
    from openai import InternalServerError

    from research_orchestrator.config import Settings
    from research_orchestrator.llm import OpenAICompatibleLLM

    monkeypatch.setattr("research_orchestrator.llm.time.sleep", lambda s: None)
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    unavailable = InternalServerError(
        "unavailable", response=httpx.Response(503, request=request), body=None
    )
    ok = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2),
        choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))],
    )
    replies = [unavailable, unavailable, ok]

    def create(**kwargs):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    llm = OpenAICompatibleLLM(Settings(llm_api_key="x"))
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert llm.text("sys", "user", role="writer") == "hello"
    assert llm.usage.calls == 1 and llm.usage.prompt_tokens == 3
