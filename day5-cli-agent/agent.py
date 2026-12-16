"""CLI LangGraph agent with SQLite memory, JSON preference store, HITL approvals, and MCP notes tools."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, Send
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from store import (
    DEFAULT_STORE_PATH,
    PREFERENCES_NAMESPACE,
    JsonStore,
    format_preferences,
    make_remember_tool,
)
from tools_local import LOCAL_TOOLS

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "checkpoints.db"
NOTES_SERVER_PATH = BASE_DIR / "notes_server.py"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for thread ID, persistence paths, and model selection."""
    parser = argparse.ArgumentParser(description="Day 5 CLI Agent with memory, HITL approvals, and MCP tools.")
    parser.add_argument(
        "--thread",
        default="default",
        help="Conversation thread_id used by the SQLite checkpointer (default: default).",
    )
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help=f"Path to SQLite checkpoint database (default: {DEFAULT_DB_PATH}).",
    )
    parser.add_argument(
        "--store",
        default=str(DEFAULT_STORE_PATH),
        help=f"Path to long-term JSON store file (default: {DEFAULT_STORE_PATH}).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name (default: OPENROUTER_MODEL / OPENAI_MODEL env var, or openai/gpt-4o-mini / gpt-4o-mini).",
    )
    return parser.parse_args(argv)


def _extract_mcp_text(result: Any) -> str:
    """Convert an MCP CallToolResult into plain text."""
    parts: list[str] = []
    for item in getattr(result, "content", []) or []:
        text = getattr(item, "text", None)
        parts.append(text if text is not None else str(item))
    output = "\n".join(parts).strip() or "(no output)"
    if getattr(result, "isError", False):
        return f"MCP tool error: {output}"
    return output


async def load_mcp_tools(session: ClientSession) -> list[BaseTool]:
    """Discover tools from an initialized MCP ClientSession and wrap them for LangChain."""
    tools_result = await session.list_tools()
    wrapped: list[BaseTool] = []

    for mcp_tool in tools_result.tools:
        schema = mcp_tool.inputSchema or {"type": "object", "properties": {}}

        async def _call_mcp(_tool_name: str = mcp_tool.name, **kwargs: Any) -> str:
            result = await session.call_tool(_tool_name, arguments=kwargs)
            return _extract_mcp_text(result)

        wrapped.append(
            StructuredTool(
                name=mcp_tool.name,
                description=mcp_tool.description or f"MCP tool {mcp_tool.name}",
                args_schema=schema,
                coroutine=_call_mcp,
            )
        )

    return wrapped


def build_system_prompt(startup_preferences: dict[str, Any]) -> str:
    """Construct the agent system prompt including preferences loaded on startup."""
    prefs_text = format_preferences(startup_preferences)
    return (
        "You are a helpful CLI assistant with persistent conversation memory, long-term preference storage, "
        "local workspace tools, and an MCP notes server.\n"
        "- Call `remember(key, value)` proactively whenever the user shares their name, basic personal details "
        "(such as role, location, or language), or any enduring preference—or asks you to remember something—if it is "
        "not already listed in the saved preferences below.\n"
        "- Call `write_file(path, content)` to write files (requires user approval).\n"
        "- Call `run_shell(command)` for workspace inspection (only `ls`, `cat`, and `git status` are allowed; "
        "approved commands require user confirmation).\n"
        "- Call `list_notes()` and `add_note(title, body)` to view and store notes via the MCP server.\n"
        "- If an action is refused by the user or blocked by the allowlist, respect that outcome and report it clearly.\n\n"
        f"User preferences loaded on startup ({PREFERENCES_NAMESPACE}):\n{prefs_text}"
    )


def build_graph(
    llm: Any,
    tools: list[BaseTool],
    checkpointer: BaseCheckpointSaver | None,
    startup_preferences: dict[str, Any],
):
    """Build and compile the LangGraph agent with tool-calling and per-tool HITL support."""
    system_prompt = build_system_prompt(startup_preferences)
    llm_with_tools = llm.bind_tools(tools)
    tools_by_name = {tool_obj.name: tool_obj for tool_obj in tools}

    async def agent_node(state: MessagesState) -> dict[str, list[BaseMessage]]:
        prompt_messages: list[BaseMessage] = [SystemMessage(content=system_prompt), *state["messages"]]
        response = await llm_with_tools.ainvoke(prompt_messages)
        return {"messages": [response]}

    def route_tools(state: MessagesState) -> list[Send] | str:
        last_message = state["messages"][-1]
        tool_calls = getattr(last_message, "tool_calls", None)
        if tool_calls:
            return [Send("tools", {"tool_call": tc}) for tc in tool_calls]
        return END

    async def tool_node(payload: dict[str, Any]) -> dict[str, list[BaseMessage]]:
        tc = payload["tool_call"]
        name = tc["name"]
        call_id = tc["id"]
        args = tc.get("args", {})

        tool_obj = tools_by_name.get(name)
        if tool_obj is None:
            return {"messages": [ToolMessage(content=f"Unknown tool: {name}", tool_call_id=call_id, name=name)]}

        try:
            output = await tool_obj.ainvoke(args)
        except GraphBubbleUp:
            raise
        except Exception as exc:
            output = f"Tool '{name}' failed: {exc}"

        return {"messages": [ToolMessage(content=str(output), tool_call_id=call_id, name=name)]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_tools, ["tools", END])
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=checkpointer)


def format_interrupt_prompt(value: Any) -> str:
    """Format an interrupt payload into a clear human-readable approval prompt."""
    if isinstance(value, dict):
        action = value.get("action")
        if action == "write_file":
            return (
                "\n[Approval Required] write_file\n"
                f"Path: {value.get('path')}\n"
                "Content:\n"
                "---\n"
                f"{value.get('content', '')}\n"
                "---"
            )
        if action == "run_shell":
            return f"\n[Approval Required] run_shell\nCommand: {value.get('command')}"
    return f"\n[Approval Required] {value}"


async def prompt_user_approval(value: Any) -> bool:
    """Display the exact action requested and ask the user y/n via stdin."""
    print(format_interrupt_prompt(value), flush=True)
    answer = await asyncio.to_thread(input, "Approve action? [y/n]: ")
    return answer.strip().lower() in {"y", "yes"}


def _message_to_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                chunks.append(str(item["text"]))
            else:
                chunks.append(str(item))
        return "\n".join(chunks)
    return str(content)


async def run_turn(
    graph: Any,
    thread_id: str,
    user_text: str,
    approval_fn: Callable[[Any], Awaitable[bool]] = prompt_user_approval,
) -> str:
    """Run one user turn to completion, resolving any HITL interrupts interactively."""
    config = {"configurable": {"thread_id": thread_id}}
    result = await graph.ainvoke({"messages": [HumanMessage(content=user_text)]}, config)

    while result.get("__interrupt__"):
        resume_map: dict[str, bool] = {}
        for intr in result["__interrupt__"]:
            resume_map[intr.id] = await approval_fn(intr.value)
        result = await graph.ainvoke(Command(resume=resume_map), config)

    return _message_to_text(result["messages"][-1])


def create_llm(model_arg: str | None = None) -> ChatOpenAI:
    """Create a ChatOpenAI client configured for OpenRouter or OpenAI."""
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    api_key = openrouter_key or openai_key
    if not api_key:
        raise RuntimeError(
            "Missing API key: set OPENROUTER_API_KEY (or OPENAI_API_KEY) in your environment or .env file."
        )

    if openrouter_key:
        base_url = os.getenv("OPENROUTER_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://openrouter.ai/api/v1"
        model = model_arg or os.getenv("OPENROUTER_MODEL") or os.getenv("OPENAI_MODEL") or "openai/gpt-4o-mini"
    else:
        base_url = os.getenv("OPENAI_BASE_URL")
        model = model_arg or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"

    kwargs: dict[str, Any] = {"model": model, "api_key": api_key, "temperature": 0}
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


async def run_cli(args: argparse.Namespace) -> int:
    """Initialize store, MCP notes client, SQLite checkpointer, and interactive REPL."""
    load_dotenv()
    try:
        llm = create_llm(args.model)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    store = JsonStore(args.store)
    startup_preferences = store.get_namespace(PREFERENCES_NAMESPACE)
    remember_tool = make_remember_tool(store)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(NOTES_SERVER_PATH)],
        env=os.environ.copy(),
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            mcp_tools = await load_mcp_tools(session)
            all_tools = [*LOCAL_TOOLS, remember_tool, *mcp_tools]

            async with AsyncSqliteSaver.from_conn_string(args.db) as checkpointer:
                graph = build_graph(
                    llm=llm,
                    tools=all_tools,
                    checkpointer=checkpointer,
                    startup_preferences=startup_preferences,
                )

                mcp_names = ", ".join(t.name for t in mcp_tools) or "none"
                print(f"Thread: {args.thread} | Model: {llm.model_name}")
                print(f"Loaded preferences ({len(startup_preferences)}): {startup_preferences or '{}'}")
                print(f"MCP tools loaded: {mcp_names}")
                print("Type 'exit' or 'quit' to end the session.\n")

                while True:
                    try:
                        user_text = await asyncio.to_thread(input, "You> ")
                    except (EOFError, KeyboardInterrupt):
                        print("\nGoodbye.")
                        break

                    stripped = user_text.strip()
                    if not stripped:
                        continue
                    if stripped.lower() in {"exit", "quit", "/exit", "/quit"}:
                        print("Goodbye.")
                        break

                    reply = await run_turn(graph, args.thread, stripped)
                    print(f"Assistant> {reply}\n")

    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return asyncio.run(run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
