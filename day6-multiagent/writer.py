"""Local writer subagent: turns research notes into a ~300-word report with headings."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()

_WRITER_SYSTEM_PROMPT = """You are an expert technical writer.
Turn the provided research notes into a clear, well-structured Markdown report of approximately 300 words (aim for 270 to 330 words).
Requirements:
- Use Markdown headings: one top-level `#` title and 2 to 3 `##` section headings.
- Ground every claim in the provided research notes and preserve source citations.
- Keep the tone concise, informative, and readable."""


def _get_llm():
    """Return an OpenRouter-configured ChatOpenAI model, or raise if unconfigured."""
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not openrouter_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is required to run the writer agent."
        )


    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        api_key=openrouter_key,
        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        temperature=0.3,
    )


def run_writer(request: str, notes: str) -> str:
    """Turn researcher bullet notes into a ~300-word report with headings."""
    if not notes.strip():
        raise ValueError("Cannot write report without research notes.")

    llm = _get_llm()
    response = llm.invoke(
        [
            SystemMessage(content=_WRITER_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Original Request: {request}\n\n"
                    f"Research Notes:\n{notes}\n\n"
                    "Write the ~300-word report with Markdown headings now."
                )
            ),
        ]
    )
    content = response.content
    if isinstance(content, list):
        content = "\n".join(
            str(part.get("text", part)) if isinstance(part, dict) else str(part)
            for part in content
        )
    text = str(content).strip()
    if not text:
        raise RuntimeError("Writer LLM returned an empty response.")
    return text
