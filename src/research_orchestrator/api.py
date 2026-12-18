from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .config import get_settings
from .graph import Deps
from .llm import OpenAICompatibleLLM
from .service import Orchestrator
from .sources import make_search


class ResearchRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=300)
    instructions: str = Field(default="", max_length=2000)
    review_plan: bool = Field(
        default=False, description="Pause after planning until a person approves the plan"
    )


class PlanDecision(BaseModel):
    approve: bool
    questions: list[str] | None = None
    search_queries: list[str] | None = None


def create_app(orchestrator: Orchestrator | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if orchestrator is None:
            settings = get_settings()
            deps = Deps(OpenAICompatibleLLM(settings), make_search(settings), settings)
            app.state.orch = Orchestrator(deps, settings.db_path)
        else:
            app.state.orch = orchestrator
        app.state.orch.resume_incomplete()
        yield

    app = FastAPI(
        title="Multi-Agent Research Orchestrator",
        description="LangGraph agents that research a topic and write a cited report.",
        version="0.2.0",
        lifespan=lifespan,
    )

    def orch(request: Request) -> Orchestrator:
        return request.app.state.orch

    def found(view: dict | None) -> dict:
        if view is None:
            raise HTTPException(404, "job not found")
        return view

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/research", status_code=202)
    def start(body: ResearchRequest, request: Request) -> dict:
        job_id = orch(request).start(body.topic, body.instructions, body.review_plan)
        return {"job_id": job_id, "status_url": f"/research/{job_id}"}

    @app.get("/research")
    def recent(request: Request) -> list[dict]:
        return [
            {k: j[k] for k in ("id", "topic", "status", "created_at")}
            for j in orch(request).jobs.recent()
        ]

    @app.get("/research/{job_id}")
    def status(job_id: str, request: Request) -> dict:
        return found(orch(request).view(job_id))

    @app.post("/research/{job_id}/plan", status_code=202)
    def decide(job_id: str, body: PlanDecision, request: Request) -> dict:
        found(orch(request).view(job_id))
        try:
            orch(request).decide_plan(job_id, body.model_dump(exclude_none=True))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"job_id": job_id, "status": "queued"}

    @app.post("/research/{job_id}/retry", status_code=202)
    def retry(job_id: str, request: Request) -> dict:
        found(orch(request).view(job_id))
        try:
            orch(request).retry(job_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"job_id": job_id, "status": "queued"}

    return app


app = create_app()
