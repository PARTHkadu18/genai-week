"""LangGraph Studio entrypoint exporting a compiled graph without a custom checkpointer."""

from __future__ import annotations

import os
import sys
from typing import Any

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent import NOTES_SERVER_PATH, _extract_mcp_text, build_graph, create_llm
from store import PREFERENCES_NAMESPACE, JsonStore, make_remember_tool
from tools_local import LOCAL_TOOLS

load_dotenv()


async def _call_notes_mcp(tool_name: str, arguments: dict[str, Any]) -> str:
    """Invoke a tool on notes_server.py over stdio MCP."""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(NOTES_SERVER_PATH)],
        env=os.environ.copy(),
    )
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            return _extract_mcp_text(result)


@tool
async def list_notes() -> str:
    """List all notes saved in the notes folder via the MCP server."""
    return await _call_notes_mcp("list_notes", {})


@tool
async def add_note(title: str, body: str) -> str:
    """Create or update a note file in the notes folder via the MCP server."""
    return await _call_notes_mcp("add_note", {"title": title, "body": body})


def _studio_llm() -> ChatOpenAI:
    try:
        return create_llm()
    except RuntimeError:
        print(
            "Warning: OPENROUTER_API_KEY / OPENAI_API_KEY not set; "
            "graph will load in Studio, but model calls require an API key.",
            file=sys.stderr,
        )
        return ChatOpenAI(
            model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
            api_key="missing-api-key",
            base_url="https://openrouter.ai/api/v1",
            temperature=0,
        )


_store = JsonStore()
_startup_preferences = _store.get_namespace(PREFERENCES_NAMESPACE)
_tools = [*LOCAL_TOOLS, make_remember_tool(_store), list_notes, add_note]

# LangGraph Studio's dev server provides its own checkpointer, so compile with checkpointer=None.
graph = build_graph(
    llm=_studio_llm(),
    tools=_tools,
    checkpointer=None,
    startup_preferences=_startup_preferences,
)
