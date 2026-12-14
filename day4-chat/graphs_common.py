"""Shared LLM setup, Day 3 tool reuse, and node-path runner."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

BASE_DIR = Path(__file__).resolve().parent
DAY3_TOOLS_PATH = BASE_DIR.parent / "day3-chat" / "tools.py"
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"


def load_env() -> None:
    """Load environment variables from local .env or parent workspace .env."""
    load_dotenv(BASE_DIR.parent / ".env")


def get_llm(model_name: str | None = None, temperature: float = 0.0) -> ChatOpenAI:
    """Create an OpenRouter-backed ChatOpenAI instance."""
    load_env()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Add it to .env in this folder or parent folder."
        )
    chosen_model = model_name or os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)
    return ChatOpenAI(
        model=chosen_model,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=temperature,
    )


def load_day3_tools() -> list[Any]:
    """Import the three Day 3 tools and wrap them as LangChain @tool objects."""
    if not DAY3_TOOLS_PATH.exists():
        raise FileNotFoundError(f"Day 3 tools.py not found at {DAY3_TOOLS_PATH}")

    spec = importlib.util.spec_from_file_location("day3_tools", DAY3_TOOLS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load Day 3 tools module from {DAY3_TOOLS_PATH}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    raw_calculator = module.calculator
    raw_web_search = module.web_search
    raw_read_file = module.read_file

    @tool
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression using only numbers and +, -, *, /, **."""
        return raw_calculator(expression)

    @tool
    def web_search(query: str) -> str:
        """Search DuckDuckGo and return the top 3 results with title and snippet."""
        return raw_web_search(query)

    @tool
    def read_file(path: str) -> str:
        """Read the contents of a text file inside the Day 3 sandbox/ directory."""
        return raw_read_file(path)

    return [calculator, web_search, read_file]


def run_graph_with_path(graph: Any, initial_state: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Stream graph execution to record the ordered node path and final state."""
    node_path: list[str] = []
    final_state: dict[str, Any] = dict(initial_state)

    for mode, chunk in graph.stream(initial_state, stream_mode=["updates", "values"]):
        if mode == "updates" and isinstance(chunk, dict):
            for node_name in chunk:
                if node_name != "__interrupt__":
                    node_path.append(node_name)
        elif mode == "values" and isinstance(chunk, dict):
            final_state = chunk

    return final_state, node_path
