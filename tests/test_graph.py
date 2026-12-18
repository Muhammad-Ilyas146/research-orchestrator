from research_orchestrator.service import Orchestrator
from tests.conftest import APPROVE, PLAN, default_llm, good_draft


def test_happy_path_produces_cited_report(make_orch):
    llm = default_llm()
    orch = make_orch(llm)
    job = orch.start("Northwind returns and shipping")
    view = orch.view(job)

    assert view["status"] == "completed"
    assert view["report"].startswith("# Returns and shipping")
    assert "## Sources" in view["report"]
    q = view["quality"]
    assert q["approved"] and q["revisions"] == 0
    assert q["citations"]["coverage"] == 1.0 and q["citations"]["validity"] == 1.0
    assert {r: llm.calls(r) for r in ("planner", "analyst", "writer", "critic")} == {
        "planner": 1,
        "analyst": 1,
        "writer": 1,
        "critic": 1,
    }
    assert [line.split(":")[0] for line in view["progress"]] == [
        "plan",
        "research",
        "analyst",
        "writer",
        "critic",
        "finalize",
    ]


def test_sources_come_from_the_documents(make_orch):
    orch = make_orch(default_llm())
    view = orch.view(orch.start("Northwind returns and shipping"))
    titles = {s["title"] for s in view["sources"]}
    assert "returns-policy.md — Return window" in titles
    assert "shipping.md — Delivery times" in titles


def test_analyst_findings_without_a_real_source_are_dropped(make_orch):
    llm = default_llm()
    orch = make_orch(llm)
    view = orch.view(orch.start("topic"))
    assert "dropped 1 without a valid source" in " ".join(view["progress"])
    writer_prompt = llm.prompts["writer"][0]
    assert "Made-up claim" not in writer_prompt


def test_invalid_citation_is_caught_in_code_and_rewritten(make_orch):
    bad = "# Report\n\nReturns are accepted within 30 days [S99]. Shipping is quick and cheap [S1]."
    llm = default_llm(writer=[bad, good_draft])
    orch = make_orch(llm)
    view = orch.view(orch.start("topic"))

    assert view["status"] == "completed"
    assert llm.calls("writer") == 2
    assert llm.calls("critic") == 1  # the bad draft never reached the LLM critic
    assert "Cites sources that do not exist: [99]" in llm.prompts["writer"][1]
    assert view["quality"]["revisions"] == 1 and view["quality"]["approved"]


def test_missing_information_sends_the_run_back_to_research(make_orch):
    more = {
        "approved": False,
        "feedback": "Say where returns are processed.",
        "missing_topics": ["warehouse returns processing"],
    }
    llm = default_llm(critic=[more, APPROVE])
    orch = make_orch(llm)
    view = orch.view(orch.start("topic"))

    assert view["status"] == "completed"
    assert llm.calls("analyst") == 2 and llm.calls("writer") == 2
    assert any(s["title"].startswith("warehouse.md") for s in view["sources"])
    assert "critic: research_more" in view["progress"]


def test_writing_feedback_goes_to_the_writer_only(make_orch):
    style = {"approved": False, "feedback": "Add a conclusion.", "missing_topics": []}
    llm = default_llm(critic=[style, APPROVE])
    orch = make_orch(llm)
    orch.view(orch.start("topic"))
    assert llm.calls("analyst") == 1 and llm.calls("writer") == 2
    assert "Add a conclusion." in llm.prompts["writer"][1]


def test_revision_limit_finalizes_and_reports_the_open_issue(make_orch, settings):
    never = {"approved": False, "feedback": "Still not deep enough.", "missing_topics": []}
    llm = default_llm(critic=never)
    orch = make_orch(llm)
    view = orch.view(orch.start("topic"))

    assert view["status"] == "completed"
    assert llm.calls("writer") == settings.max_revisions + 1
    q = view["quality"]
    assert not q["approved"]
    assert q["unresolved_feedback"] == "Still not deep enough."


def test_plan_review_pauses_and_uses_the_edited_plan(make_orch):
    llm = default_llm()
    orch = make_orch(llm)
    job = orch.start("topic", review_plan=True)
    view = orch.view(job)
    assert view["status"] == "awaiting_approval"
    assert view["plan"] == PLAN
    assert llm.calls("analyst") == 0

    orch.decide_plan(job, {"approve": True, "search_queries": ["lost parcels"]})
    view = orch.view(job)
    assert view["status"] == "completed"
    assert view["plan"]["search_queries"] == ["lost parcels"]
    assert all(s["title"].startswith("shipping.md") for s in view["sources"])


def test_rejected_plan_stops_without_research(make_orch):
    llm = default_llm()
    orch = make_orch(llm)
    job = orch.start("topic", review_plan=True)
    orch.decide_plan(job, {"approve": False})
    view = orch.view(job)
    assert view["status"] == "rejected"
    assert view["sources"] == [] and llm.calls("writer") == 0


def test_failed_job_resumes_from_its_checkpoint(make_orch):
    llm = default_llm(writer=[RuntimeError("model timed out"), good_draft])
    orch = make_orch(llm)
    job = orch.start("topic")
    view = orch.view(job)
    assert view["status"] == "failed" and "model timed out" in view["error"]

    orch.retry(job)
    assert orch.view(job)["status"] == "completed"
    assert llm.calls("planner") == 1 and llm.calls("analyst") == 1  # earlier steps kept


def test_jobs_running_at_shutdown_resume_on_restart(make_orch):
    llm = default_llm(writer=[RuntimeError("process killed"), good_draft])
    orch = make_orch(llm)
    job = orch.start("topic")
    orch.jobs.update(job, "running")  # as if the process died mid-run

    restarted: Orchestrator = make_orch(llm)
    assert restarted.resume_incomplete() == [job]
    assert restarted.view(job)["status"] == "completed"
    assert llm.calls("planner") == 1
