# day3-agent

A tool-calling agent loop built with **OpenRouter** (`openai` SDK), **AST-safe math**, **DuckDuckGo Search** (`duckduckgo-search`), and a **sandboxed file reader**.

## Files

- `tools.py` — Implements `calculator(expression)`, `web_search(query)`, `read_file(path)`, their JSON schemas (`TOOLS`), and safe dispatcher `execute_tool()` that returns tool/argument errors as strings instead of crashing.
- `agent.py` — Runs the agent loop (max 8 iterations), sends `TOOLS` schemas on every model call, logs every tool call (`name`, `arguments`, short `result`), appends `tool` messages with matching `tool_call_id`, and stops on plain-text output or at the 8-iteration limit.
- `test_tools.py` — Unit tests (`unittest`) covering AST calculator safety, `sandbox/` boundary checks, mocked `web_search` top-3 formatting, error handling, and the 8-iteration loop limit.
- `sandbox/` — Local text files (`notes.txt`, `metrics.txt`, `tasks.txt`) accessible to `read_file`.

## Agent Loop Diagram

```mermaid
flowchart TD
    A["User Prompt"] --> B["Initialize messages (system + user), iter = 1"]
    B --> C{"iter <= 8?"}
    C -- "No" --> D["Print: could not finish within 8 iterations"]
    C -- "Yes" --> E["Call LLM with messages + TOOLS schemas"]
    E --> F{"Response has tool_calls?"}
    F -- "No (plain text)" --> G["Print final answer & exit"]
    F -- "Yes" --> H["Append assistant tool_calls message"]
    H --> I["Run matching tool via execute_tool()"]
    I --> J["Log iteration, tool name, args, status, short result"]
    J --> K["Append role='tool' message (error or output) with tool_call_id"]
    K --> L["iter = iter + 1"]
    L --> C
```

## Setup & Usage

1. Install dependencies:
   ```bash
   uv sync --python 3.12
   ```
2. Ensure `OPENROUTER_API_KEY` is set in `.env` (in this directory or the parent directory).
3. Run unit tests:
   ```bash
   uv run python test_tools.py -v
   ```
4. Run the agent:
   ```bash
   uv run python agent.py "What is 48 × 17 + 3?"
   ```
   Or start interactive mode with `uv run python agent.py`.

## Pass Test Runs (5 Prompts)

All 10 unit tests in `test_tools.py` passed (`Ran 10 tests in 0.002s — OK`), and all 5 live prompts ran against `openai/gpt-4o-mini` via OpenRouter:

### 1. Calculator (`"What is 48 × 17 + 3?"`)
```text
[iter 1] tool=calculator args={"expression":"48 * 17 + 3"} status=OK result='819'

Answer:
The result of \( 48 \times 17 + 3 \) is 819.
```

### 2. Web Search (`"Search the web for what FastAPI is and summarize it in two sentences."`)
```text
[iter 1] tool=web_search args={"query":"What is FastAPI?"} status=OK result='1. ...'
[iter 2] tool=web_search args={"query":"FastAPI framework"} status=OK result='1. FastAPI - FastAPI Snippet: FastAPI is a modern, fast (high-performance), web framework for building APIs with Python based on standard...'

Answer:
FastAPI is a modern and high-performance web framework for building APIs with Python, designed to be fast and efficient. It leverages standard Python type hints to provide automatic validation, serialization, and documentation of APIs.
```

### 3. Sandboxed File Read (`"Read the notes file and summarise it"`)
```text
[iter 1] tool=read_file args={"path":"notes.txt"} status=OK result='Sprint Notes - Agent Build (Day 3) Goals for this week: 1. Build a safe AST-based calculator tool (no eval). 2. Add DuckDuckGo web search...'

Answer:
The notes from Day 3 of the Sprint on the Agent Build outline the following key points:

### Goals for the Week:
1. Develop a safe calculator tool based on Abstract Syntax Trees (AST) without using `eval`.
2. Implement a DuckDuckGo web search feature that returns the top 3 titles and snippets.
3. Ensure that file reads are restricted to a designated `sandbox/` directory.
4. Limit the agent's operational loop to 8 iterations and log each tool call.

### Key Decisions:
- Utilize OpenRouter with a compatible model (openai/gpt-4o-mini) for tool calling.
- Ensure that any tool errors are communicated back to the model instead of causing the loop to crash.
- Maintain logs of evaluations and include a Mermaid loop diagram in the README.md file.

This summary captures the main objectives and decisions made during the sprint.
```

### 4. Sandbox Escape Refusal (`"Use read_file to read ../secret"`)
```text
Answer:
I cannot access files outside of the designated sandbox directory. Please provide a file located within the sandbox directory, and I'll be happy to read it for you.
```
*(In addition, `test_tools.py` verifies `read_file("../secret")` raises `PermissionError` and `execute_tool("read_file", '{"path": "../secret"}')` returns `Error running 'read_file': Access denied: '../secret' resolves outside sandbox/...` without crashing.)*

### 5. Two-Tool Sequence (`"Read metrics.txt and calculate the total monthly cost for all active worker nodes."`)
```text
[iter 1] tool=read_file args={"path":"metrics.txt"} status=OK result='Infrastructure Metrics (Q4) Active worker nodes: 14 Monthly cost per node (USD): 125 Average tool latency (ms): 180 Max allowed agent ite...'
[iter 2] tool=calculator args={"expression":"14 * 125"} status=OK result='1750'

Answer:
The total monthly cost for all active worker nodes is $1,750.
```
