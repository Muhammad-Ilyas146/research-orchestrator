from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import asyncio
from typing import Optional, Dict, Any

from graph.workflow import run_research_workflow

app = FastAPI(
    title="Multi-Agent Research Orchestrator",
    description="An autonomous multi-agent system using LangGraph that coordinates specialized AI agents to produce comprehensive research reports."
)

class ResearchRequest(BaseModel):
    topic: str
    instructions: Optional[str] = None

class ResearchResponse(BaseModel):
    topic: str
    status: str
    report: Optional[str] = None
    state: Optional[Dict[str, Any]] = None

# In-memory job store for simple tracking
jobs = {}

@app.post("/research", response_model=ResearchResponse)
async def start_research(request: ResearchRequest):
    import uuid
    job_id = str(uuid.uuid4())
    
    # Start the workflow in the background to not block the request
    # For a real application, you'd use Celery or similar background task runner
    jobs[job_id] = {
        "topic": request.topic,
        "status": "running",
        "report": None,
        "state": None
    }
    
    # We use a background task to simulate async execution
    asyncio.create_task(_run_workflow_background(job_id, request.topic, request.instructions))
    
    return ResearchResponse(topic=request.topic, status="started", report=None)

async def _run_workflow_background(job_id: str, topic: str, instructions: Optional[str]):
    try:
        # Here we will call our LangGraph workflow
        final_state = await run_research_workflow(topic, instructions)
        
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["report"] = final_state.get("final_report", "No report generated.")
        jobs[job_id]["state"] = final_state
    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["report"] = str(e)

@app.get("/research/{job_id}", response_model=ResearchResponse)
async def get_research_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
        
    job = jobs[job_id]
    return ResearchResponse(
        topic=job["topic"],
        status=job["status"],
        report=job.get("report"),
        state=job.get("state")
    )
