# day4-langgraph

Three stateful LangGraph agents sharing OpenRouter model configuration (`graphs_common.py`) and ordered node-path logging.

## Files

- `graphs_common.py` — Shared OpenRouter `ChatOpenAI` setup (`get_llm`), Day 3 tool loader (`calculator`, `web_search`, `read_file` from `../day3-chat/tools.py`), and `run_graph_with_path()`.
- `react_agent.py` — **Agent 1 (ReAct tool agent)**: `MessagesState` with `agent` node + LangGraph `ToolNode` and `tools_condition` routing, reusing the three Day 3 tools.
- `rag_agent.py` — **Agent 2 (Agentic RAG)**: `RagState` (`question`, `documents`, `answer`, `rewrites`) with `retrieve`, `grade` (yes/no per chunk), `rewrite` (max 2 rewrites), and `generate` (outputs `"I don't know"` when no relevant docs remain after 2 rewrites), querying `../day2-chat/chroma_db`.
- `reflection_agent.py` — **Agent 3 (Self-critique)**: `ReflectionState` (`task`, `draft`, `critique`, `revisions`) with `generate` and `critique` (`APPROVED` or specific issues, capped at 3 revisions).

## Setup & Usage

1. Install dependencies:
   ```bash
   uv sync --python 3.12
   ```
2. Ensure `OPENROUTER_API_KEY` is set in `.env` (or `../.env`).
3. Ensure `../day2-chat/chroma_db` is populated (from Day 2 `ingest.py`) for `rag_agent.py`.
4. Run each agent:
   ```bash
   uv run python react_agent.py "Read metrics.txt and calculate the total monthly cost for all active worker nodes."
   uv run python rag_agent.py "How much does LoRA reduce trainable parameters and GPU memory for GPT-3 175B?"
   uv run python reflection_agent.py "Write a 3-sentence explanation of why vector databases use HNSW indexes, including latency and RAM trade-offs."
   ```

## Observed Runs

### 1. ReAct Agent

**Observed Run:**
```text
Node path: agent -> tools -> agent -> tools -> agent

Answer:
The total monthly cost for all active worker nodes is $1,750.
```

### 2. Agentic RAG

**Observed Runs:**
- In-domain:
  ```text
  Node path: retrieve -> grade -> generate
  Rewrites used: 0

  Answer:
  LoRA can reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times for GPT-3 175B. [Source: lora_paper.pdf | chunk 2]
  ```
- Out-of-domain (2-rewrite limit fallback):
  ```text
  Node path: retrieve -> grade -> rewrite -> retrieve -> grade -> rewrite -> retrieve -> grade -> generate
  Rewrites used: 2

  Answer:
  I don't know
  ```

### 3. Reflection Agent

**Observed Runs:**
- Approved on first pass:
  ```text
  Node path: generate -> critique
  Revisions: 0 | Critique status: APPROVED
  ```
- Tight constraint hitting 3-revision limit:
  ```text
  Node path: generate -> critique -> generate -> critique -> generate -> critique -> generate -> critique
  Revisions: 3
  ```
