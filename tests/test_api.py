from fastapi.testclient import TestClient

from research_orchestrator.api import create_app
from tests.conftest import default_llm


def client(make_orch):
    return TestClient(create_app(make_orch(default_llm())))


def test_start_returns_a_job_id_and_the_report_is_retrievable(make_orch):
    with client(make_orch) as c:
        r = c.post("/research", json={"topic": "Northwind returns and shipping"})
        assert r.status_code == 202
        job_id = r.json()["job_id"]

        body = c.get(f"/research/{job_id}").json()
        assert body["status"] == "completed"
        assert "## Sources" in body["report"]
        assert body["quality"]["citations"]["validity"] == 1.0
        assert c.get("/research").json()[0]["id"] == job_id


def test_plan_approval_flow(make_orch):
    with client(make_orch) as c:
        job_id = c.post("/research", json={"topic": "Northwind", "review_plan": True}).json()[
            "job_id"
        ]
        assert c.get(f"/research/{job_id}").json()["status"] == "awaiting_approval"

        assert c.post(f"/research/{job_id}/plan", json={"approve": True}).status_code == 202
        assert c.get(f"/research/{job_id}").json()["status"] == "completed"
        # deciding twice is a conflict, not a crash
        assert c.post(f"/research/{job_id}/plan", json={"approve": True}).status_code == 409


def test_unknown_job_and_bad_input(make_orch):
    with client(make_orch) as c:
        assert c.get("/research/nope").status_code == 404
        assert c.post("/research/nope/retry").status_code == 404
        assert c.post("/research", json={"topic": ""}).status_code == 422
        assert c.get("/health").json() == {"status": "ok"}
