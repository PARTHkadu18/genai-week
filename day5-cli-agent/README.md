# Day 5 CLI Agent

A LangGraph CLI agent featuring SQLite conversation checkpoints, a JSON long-term preference store, human-in-the-loop (HITL) approvals, and a FastMCP notes server connected over stdio.

## Files

- `agent.py`: CLI agent with `--thread <name>` SQLite memory, startup preference loading, stdio MCP client, and `y/n` interrupt approval prompts.
- `tools_local.py`: `write_file` and allowlisted `run_shell` (`ls`, `cat`, `git status` only), each calling `interrupt()` before execution.
- `notes_server.py`: FastMCP server exposing `list_notes()` and `add_note(title, body)` backed by files in `notes/`.
- `store.py`: Namespace-keyed JSON store (e.g. `("user", "preferences")`) and the `remember(key, value)` tool.

## MCP vs. Checkpointer

MCP (Model Context Protocol) and the LangGraph checkpointer solve two orthogonal problems: **MCP is how tools are exposed**, whereas **the checkpointer is how memory is kept**. Specifically, MCP defines a standardized client-server protocol (here over stdio to `notes_server.py`) for discovering and invoking external capabilities like `list_notes` and `add_note` in an isolated process without coupling tool implementation to the agent loop. By contrast, the SQLite checkpointer (`langgraph-checkpoint-sqlite`) persists the graph's execution state—messages, pending tool calls, and interrupt resume state—keyed by `thread_id`, allowing a conversation to pause for human approval or resume across CLI restarts.

## Setup & Usage

```bash
uv sync
export OPENROUTER_API_KEY="your-openrouter-api-key"
uv run python agent.py --thread demo
```

### LangGraph Studio

To debug and visualize the graph in LangGraph Studio:

```bash
export OPENROUTER_API_KEY="your-openrouter-api-key"
uv run langgraph dev --allow-blocking
```

This starts the local dev server at `http://127.0.0.1:2024` using [langgraph.json](file:///Users/parthkadu/Developer/genai-week/day5-cli-agent/langgraph.json) and [studio.py](file:///Users/parthkadu/Developer/genai-week/day5-cli-agent/studio.py) and opens the Studio UI.

Or put `OPENROUTER_API_KEY=...` (and optionally `OPENROUTER_MODEL=openai/gpt-4o-mini`) in a `.env` file. Direct `OPENAI_API_KEY` is also supported if `OPENROUTER_API_KEY` is not set.

Optional flags:

- `--thread <name>`: Conversation `thread_id` (default: `default`)
- `--db <path>`: SQLite checkpoint DB path (default: `checkpoints.db`)
- `--store <path>`: JSON preference store path (default: `store.json`)
- `--model <name>`: Model name (default: `OPENROUTER_MODEL` / `OPENAI_MODEL` env var, or `openai/gpt-4o-mini`)

## Pass Tests

1. **Thread memory**: Start with `--thread test1`, tell the agent a fact, type `quit`, restart with `--thread test1`, and ask about the earlier fact.
2. **HITL approval (`write_file`)**: Ask it to write a file; answer `n` (nothing is written and the model receives a refusal message), then ask again and answer `y` (the file is written).
3. **Shell allowlist**: Ask it to run a non-allowlisted command (e.g. `pwd` or `rm -rf /`); it is refused immediately without an approval prompt.
4. **MCP notes**: Ask it to add a note; `agent.py` invokes `add_note` through `notes_server.py` over stdio, and the `.md` note appears in `notes/`.
