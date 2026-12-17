# Day 6: Multi-Agent Supervisor with A2A Researcher & Local Writer

A multi-agent system built with **LangGraph**, **FastAPI**, and the **Agent2Agent (A2A)** protocol:

- **`researcher_service/`**: Standalone FastAPI service running in its own terminal and port, exposing an A2A Agent Card (`/.well-known/agent.json`) and JSON-RPC 2.0 `message/send` endpoint. Ingests `.pdf`, `.md`, and `.txt` files from `researcher_service/knowledge_base/` (`load_document_text` + `RecursiveCharacterTextSplitter`), stores OpenRouter embeddings in a persisted **Chroma** vector store (`researcher_service/.chroma/`), retrieves via `as_retriever()`, and combines with DuckDuckGo web search (`ddgs`) to return bullet notes with sources.
- **`writer.py`**: Local writer subagent that converts research notes into a ~300-word Markdown report with headings.
- **`orchestrator.py`**: LangGraph supervisor graph holding `request`, `notes`, `report`, `next`, and `trace` in state. Uses structured output (`SupervisorDecision` with `NextStep` enum: `researcher`, `writer`, `finish`), enforces a hard maximum of 6 steps, discovers and calls the remote researcher strictly over HTTP (zero code imports from `researcher_service`), and prints the full execution trace.
- **`run_demo.py`**: End-to-end CLI runner that prints the trace, final report, or a clean failure message when the remote researcher service is stopped.

## System Diagram

```mermaid
flowchart LR
    User["User / run_demo.py"] --> Supervisor["orchestrator.py<br/>LangGraph Supervisor<br/>(Enum: researcher | writer | finish, max 6 steps)"]

    Supervisor -- "1. GET /.well-known/agent.json<br/>2. POST / (JSON-RPC 2.0 message/send)" --> A2A["researcher_service/<br/>FastAPI A2A Server (:8001)"]
    A2A --> Tools["Standalone Tools<br/>Web Search (ddgs) + Local RAG (KB)"]
    Tools --> A2A
    A2A -- "TaskResult (bullet notes + sources)" --> Supervisor

    Supervisor -- "3. Local Python call" --> Writer["writer.py<br/>Local Writer Subagent<br/>(~300-word report w/ headings)"]
    Writer -- "Markdown report" --> Supervisor

    Supervisor -- "4. finish -> print_trace()" --> Output["Trace + Final Report"]
```

## Setup

```bash
uv sync
```

Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY` (required for LLM synthesis, structured supervisor routing, and vector-embedding RAG; optional `OPENROUTER_MODEL` and `OPENROUTER_EMBEDDING_MODEL`).

## Running the System

### 1. Start the Researcher Service (Terminal 1)

```bash
uv run python -m researcher_service
```

It listens on `http://127.0.0.1:8001` by default (configurable via `RESEARCHER_HOST` and `RESEARCHER_PORT`).

### 2. Verify the A2A Agent Card

```bash
curl -s http://127.0.0.1:8001/.well-known/agent.json | python3 -m json.tool
```

### 3. Run the End-to-End Demo (Terminal 2)

```bash
uv run python run_demo.py
```

Or specify a custom topic:

```bash
uv run python run_demo.py --topic "Multi-agent supervisor architectures with A2A"
```

### 4. Verify Failure Handling (Researcher Stopped)

Stop the researcher service in Terminal 1 (`Ctrl+C`) and re-run:

```bash
uv run python run_demo.py
```

The demo fails fast with a clear, actionable message and exit code `1` (no crash or hang).

## Running Tests

```bash
uv run pytest -v
```
