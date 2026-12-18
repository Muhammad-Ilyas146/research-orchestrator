# Multi-Agent Research Orchestrator

[![CI](https://github.com/Muhammad-Ilyas146/Multi-Agent-Research-Orchestrator-/actions/workflows/ci.yml/badge.svg)](https://github.com/Muhammad-Ilyas146/Multi-Agent-Research-Orchestrator-/actions/workflows/ci.yml)

A team of LangGraph agents that researches a topic and writes a report in which **every
sentence cites a real source**. A planner, researcher, analyst, writer and critic work in a
loop; citations are checked in code, a person can approve the research plan before anything
runs, and a crashed job resumes from its last step.

**Does the multi-agent loop beat a single LLM call?** The [evaluation](#evaluation) measures
it on 8 topics instead of assuming it.

## How it works

```mermaid
graph LR
    P[Planner] --> R{Plan review<br/>optional}
    R -- approved --> S[Researcher]
    R -- rejected --> X((stop))
    S --> A[Analyst] --> W[Writer] --> C{Critic}
    C -- approved --> F[Finalize]
    C -- citation or writing problems --> W
    C -- missing information --> S
```

| Step | What it does |
|---|---|
| **Planner** | Turns the topic into 3-5 research questions and short search queries. |
| **Plan review** | Optional. `interrupt()` pauses the graph until a person approves or edits the plan. |
| **Researcher** | Searches Wikipedia (no key needed) or a folder of your own `.md`/`.txt` documents, splits articles into passages and ranks them with BM25. Each passage becomes a numbered source. |
| **Analyst** | Extracts findings, each tied to source ids. Findings citing a source that doesn't exist are dropped in code. |
| **Writer** | Writes Markdown where every factual sentence ends with `[S3]`-style citations. |
| **Critic** | First, code checks: citations point to real sources, at least 85% of sentences are cited, the report is long enough. Only a draft that passes gets an LLM review. Missing information sends the job back to the Researcher with new queries; writing problems go back to the Writer only. After 2 revisions it stops and reports what is still open instead of silently approving. |
| **Finalize** | Appends the list of sources actually cited, plus a quality summary. |

**LangGraph features used:** typed state with reducers, conditional routing,
`interrupt()` / `Command(resume=...)` for human approval, and `SqliteSaver` checkpoints, so
a job that crashes (or a server that restarts) continues from the last completed step
instead of starting over.

## Run it

```bash
pip install -e .
cp .env.example .env        # set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
```

Works with any OpenAI-compatible endpoint: Gemini, OpenAI, Groq, or a local Ollama model
(`LLM_BASE_URL=http://localhost:11434/v1`, no key).

**Command line**

```bash
python -m research_orchestrator "Tarbela Dam" \
    --instructions "Cover construction, power and irrigation, and sedimentation" --out report.md

python -m research_orchestrator "Refund rules" --docs ./company-docs   # your own documents
python -m research_orchestrator "Tarbela Dam" --review-plan            # approve the plan first
```

**API**

```bash
uvicorn research_orchestrator.api:app      # or: docker build -t ro . && docker run -p 8000:8000 --env-file .env ro
```

| Method | Path | |
|---|---|---|
| `POST` | `/research` | `{"topic", "instructions"?, "review_plan"?}` → `{"job_id"}` |
| `GET` | `/research/{job_id}` | status, plan, step-by-step progress, report, sources, quality |
| `POST` | `/research/{job_id}/plan` | `{"approve": true, "questions"?, "search_queries"?}` resumes a paused job |
| `POST` | `/research/{job_id}/retry` | resumes a failed job from its last checkpoint |
| `GET` | `/research` | recent jobs |

Jobs run in the background. Status moves through `queued → running →
(awaiting_approval) → completed`, or `failed` / `rejected`.

## Evaluation

`python -m eval.run` (or the **Evaluation** workflow in GitHub Actions) runs 8 Wikipedia
topics. For each topic the full graph runs, then a **single-call baseline** writes a report
in one LLM call from the *same plan and the same first-round sources*, with no analyst and no
critic. Both are scored the same way:

- **Citation coverage and validity** are checked in code.
- **Support:** an LLM judge reads up to 12 cited sentences per report next to the text of the
  sources they cite, and labels each supported, partly supported or not supported.

Results are published here after each run.

## Tests

```bash
pip install -e ".[dev]" && pytest
```

The tests run offline with a scripted model and a small document folder. They cover the
critic's routing (bad citations, missing information, revision limit), plan approval and
rejection, resuming a failed job and resuming after a restart, the API, and the evaluation's
scoring.

## Limitations

- Wikipedia is the only web source; adding another search API means one class with a
  `search(query, k)` method.
- The judge is an LLM and can be wrong; it only sees the cited passages, not the whole
  article.
- Reports are as good as the passages retrieved: if a fact is not in the top passages, the
  writer is told to leave it out rather than guess.
