# Multi-Agent Research Orchestrator

An autonomous multi-agent system using LangGraph that coordinates specialized AI agents to produce comprehensive research reports on any topic. 

This project orchestrates four distinct AI personas (Researcher, Analyst, Writer, and Critic) in a cyclical workflow to iteratively research, draft, and refine a topic until a high-quality final report is generated.

## Features

- **Multi-Agent Coordination**: Built with LangGraph, managing state and context across multiple specialized agents.
- **Local LLM Integration**: Uses LLaMA 3 via Ollama for entirely local, private, and cost-free inference.
- **Memory Persistence**: Utilizes ChromaDB to store facts, research data, and past critiques across cycles.
- **Cyclical Refinement**: A built-in "Critic" agent reviews drafts and forces revisions if the quality isn't up to par.
- **FastAPI Backend**: Exposes the research workflow through asynchronous REST endpoints so it can be integrated into web clients or other services.

## The Agents

1. **Researcher**: Takes the input topic and desired instructions. Its sole job is to gather raw data, facts, and context. It does not write prose.
2. **Analyst**: Reads the raw data from the Researcher and structures it into logical points, identifying themes and outlines.
3. **Writer**: Takes the structured analysis and drafts a comprehensive, well-formatted Markdown report.
4. **Critic**: Evaluates the Writer's draft against professional standards. If it approves, the workflow finishes. If it rejects, it provides actionable feedback, and the workflow routes back to the Researcher/Writer to improve the draft.

```mermaid
graph TD
    A[Start: Research Request] --> B(Researcher Agent)
    B --> C(Analyst Agent)
    C --> D(Writer Agent)
    D --> E{Critic Agent}
    E -- Rejects (Provides Feedback) --> B
    E -- Approves --> F[End: Final Report]
```

## Tech Stack

- **Python** (3.10+)
- **LangGraph & LangChain**: For agent orchestration and LLM wrappers.
- **FastAPI**: For the API layer.
- **ChromaDB**: For vector and document memory storage.
- **Ollama**: To serve the LLaMA 3 model locally.

## Setup and Installation

### Prerequisites

1. Install [Python 3.10+](https://www.python.org/downloads/).
2. Install [Ollama](https://ollama.com/) and download the LLaMA 3 model:
   ```bash
   ollama run llama3
   ```

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Muhammad-Ilyas146/Multi-Agent-Research-Orchestrator-.git
   cd Multi-Agent-Research-Orchestrator-
   ```

2. Create and activate a virtual environment:
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate
   
   # Linux/macOS
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Run the FastAPI Server

Start the application backend:

```bash
uvicorn main:app --reload
```

The server will run on `http://127.0.0.1:8000`. You can visit `http://127.0.0.1:8000/docs` to see the automated Swagger UI.

### 2. Start a Research Job

Send a POST request to `/research` to kick off the autonomous agents:

```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/research' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "topic": "The history and impact of the James Webb Space Telescope",
  "instructions": "Focus on engineering challenges and atmospheric analysis of exoplanets."
}'
```

The API will return a `job_id`.

### 3. Check Status and Get Report

The agents run in the background. Use the `job_id` to poll for the result:

```bash
curl -X 'GET' \
  'http://127.0.0.1:8000/research/{YOUR_JOB_ID_HERE}' \
  -H 'accept: application/json'
```

When the `status` changes to `"completed"`, the `report` field will contain the fully generated Markdown document.

### 4. Running the Local Test Script

If you don't want to use the API, you can run the workflow directly via the provided test script:

```bash
python test.py
```
This will print the agent logs and the final report directly to your console.
