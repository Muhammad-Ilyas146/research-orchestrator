import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest

from research_orchestrator.config import Settings
from research_orchestrator.graph import Deps
from research_orchestrator.llm import BaseLLM, Usage
from research_orchestrator.service import InlineExecutor, Orchestrator
from research_orchestrator.sources import LocalDocsSearch

DOCS = Path(__file__).parent / "fixtures" / "docs"

PLAN = {
    "questions": ["How long is the return window?", "How fast is shipping?"],
    "search_queries": ["return window", "shipping delivery times"],
}


def source_ids(prompt: str) -> list[int]:
    return [int(n) for n in re.findall(r"^\[S(\d+)\]", prompt, re.M)]


def good_draft(prompt: str) -> str:
    ids = source_ids(prompt)
    a, b = ids[0], ids[-1]
    return (
        "# Returns and shipping\n\n"
        f"Northwind accepts most returns within 30 days of delivery [S{a}]. "
        f"Items must be unused and in their original packaging [S{a}].\n\n"
        "## Shipping\n\n"
        f"Standard shipping takes three to five business days [S{b}]. "
        f"Express shipping takes one to two business days for a flat fee [S{b}].\n"
    )


def findings(prompt: str) -> str:
    ids = source_ids(prompt)
    return json.dumps(
        {
            "findings": [
                {"claim": "Returns are accepted within 30 days.", "source_ids": [ids[0]]},
                {"claim": "Made-up claim with a fake source.", "source_ids": [999]},
            ],
            "gaps": [],
        }
    )


class FakeLLM(BaseLLM):
    """Scripted replies per role. A list is consumed one reply per call; the last one repeats."""

    def __init__(self, **script):
        self.script: dict[str, list] = {
            k: (v if isinstance(v, list) else [v]) for k, v in script.items()
        }
        self.usage = Usage()
        self.prompts: dict[str, list[str]] = {}

    def _complete(self, system: str, user: str, role: str) -> str:
        self.usage.add(role, 0, 0)
        self.prompts.setdefault(role, []).append(user)
        replies = self.script[role]
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, Callable):
            reply = reply(user)
        return reply if isinstance(reply, str) else json.dumps(reply)

    def calls(self, role: str) -> int:
        return self.usage.by_role.get(role, 0)


APPROVE = {"approved": True, "feedback": "", "missing_topics": []}


def default_llm(**overrides) -> FakeLLM:
    script = {"planner": PLAN, "analyst": findings, "writer": good_draft, "critic": APPROVE}
    return FakeLLM(**(script | overrides))


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        search_provider="local",
        docs_dir=DOCS,
        data_dir=tmp_path,
        min_words=30,
        results_per_query=2,
        max_revisions=2,
    )


@pytest.fixture
def make_orch(settings):
    def make(llm: FakeLLM, **kwargs) -> Orchestrator:
        deps = Deps(llm, LocalDocsSearch(DOCS), settings)
        return Orchestrator(deps, settings.db_path, executor=InlineExecutor(), **kwargs)

    return make
