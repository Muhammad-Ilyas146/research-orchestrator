"""Runs research jobs in the background and keeps them in SQLite.

The graph's own checkpoints (SqliteSaver) hold the research state; the jobs table only holds
what the API needs to list jobs and report status. Jobs that were running when the process
stopped are resumed from their last checkpoint on the next start.
"""

import sqlite3
import threading
import uuid
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .graph import Deps, build_graph, initial_state

ACTIVE = ("queued", "running")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class InlineExecutor(Executor):
    """Runs work immediately; used by tests and the CLI."""

    def submit(self, fn, /, *args, **kwargs) -> Future:
        f: Future = Future()
        try:
            f.set_result(fn(*args, **kwargs))
        except BaseException as exc:
            f.set_exception(exc)
        return f


class JobStore:
    def __init__(self, path: Path):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock, self.conn:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, topic TEXT NOT NULL, "
                "instructions TEXT, review_plan INTEGER, status TEXT NOT NULL, error TEXT, "
                "created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )

    def create(self, topic: str, instructions: str, review_plan: bool) -> str:
        job_id = uuid.uuid4().hex[:12]
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO jobs VALUES (?, ?, ?, ?, 'queued', NULL, ?, ?)",
                (job_id, topic, instructions, int(review_plan), _now(), _now()),
            )
        return job_id

    def get(self, job_id: str) -> dict | None:
        with self.lock:
            row = self.conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    def update(self, job_id: str, status: str, error: str | None = None) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE jobs SET status = ?, error = ?, updated_at = ? WHERE id = ?",
                (status, error, _now(), job_id),
            )

    def by_status(self, *statuses: str) -> list[dict]:
        marks = ",".join("?" * len(statuses))
        with self.lock:
            rows = self.conn.execute(
                f"SELECT * FROM jobs WHERE status IN ({marks}) ORDER BY created_at", statuses
            ).fetchall()
        return [dict(r) for r in rows]

    def recent(self, limit: int = 20) -> list[dict]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]


class Orchestrator:
    def __init__(self, deps: Deps, db_path: Path, executor: Executor | None = None):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.saver = SqliteSaver(sqlite3.connect(db_path, check_same_thread=False))
        self.graph = build_graph(deps, checkpointer=self.saver)
        self.jobs = JobStore(db_path)
        self.executor = executor or ThreadPoolExecutor(max_workers=2)

    @staticmethod
    def _config(job_id: str) -> dict:
        return {"configurable": {"thread_id": job_id}, "recursion_limit": 40}

    # --- commands -------------------------------------------------------------------------

    def start(self, topic: str, instructions: str = "", review_plan: bool = False) -> str:
        job_id = self.jobs.create(topic, instructions, review_plan)
        self.executor.submit(self._run, job_id, initial_state(topic, instructions, review_plan))
        return job_id

    def decide_plan(self, job_id: str, decision: dict) -> None:
        job = self.jobs.get(job_id)
        if not job or job["status"] != "awaiting_approval":
            raise ValueError("this job is not waiting for plan approval")
        self.jobs.update(job_id, "queued")
        self.executor.submit(self._run, job_id, Command(resume=decision))

    def retry(self, job_id: str) -> None:
        job = self.jobs.get(job_id)
        if not job or job["status"] != "failed":
            raise ValueError("only failed jobs can be retried")
        self.jobs.update(job_id, "queued")
        self.executor.submit(self._run, job_id, self._resume_input(job))

    def resume_incomplete(self) -> list[str]:
        """Continue jobs interrupted by a restart, from their last saved step."""
        resumed = []
        for job in self.jobs.by_status(*ACTIVE):
            self.executor.submit(self._run, job["id"], self._resume_input(job))
            resumed.append(job["id"])
        return resumed

    def _resume_input(self, job: dict) -> Any:
        state = self.graph.get_state(self._config(job["id"]))
        if not state.values:  # never started: no checkpoint yet
            return initial_state(job["topic"], job["instructions"], bool(job["review_plan"]))
        return None  # None = continue from the checkpoint

    def _run(self, job_id: str, graph_input: Any) -> None:
        self.jobs.update(job_id, "running")
        cfg = self._config(job_id)
        try:
            for _ in self.graph.stream(graph_input, cfg, stream_mode="updates"):
                pass  # each step is checkpointed; progress is read from the state log
        except Exception as exc:
            self.jobs.update(job_id, "failed", f"{type(exc).__name__}: {exc}"[:500])
            return
        state = self.graph.get_state(cfg)
        if state.interrupts:
            self.jobs.update(job_id, "awaiting_approval")
        elif state.values.get("status") == "rejected":
            self.jobs.update(job_id, "rejected")
        elif not state.next:
            self.jobs.update(job_id, "completed")

    # --- queries --------------------------------------------------------------------------

    def view(self, job_id: str) -> dict | None:
        job = self.jobs.get(job_id)
        if not job:
            return None
        state = self.graph.get_state(self._config(job_id))
        v = state.values or {}
        return {
            "job_id": job_id,
            "topic": job["topic"],
            "status": job["status"],
            "error": job["error"],
            "plan": v.get("plan"),
            "progress": v.get("log", []),
            "report": v.get("report"),
            "quality": v.get("quality"),
            "sources": [{k: s[k] for k in ("id", "title", "url")} for s in v.get("sources", [])],
            "created_at": job["created_at"],
            "updated_at": job["updated_at"],
        }
