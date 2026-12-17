"""Researcher agent logic: runs search/RAG tools and formats bullet notes with sources."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from researcher_service.tools import gather_sources

load_dotenv()

_SYSTEM_PROMPT = """You are a precise research assistant.
Given a topic and retrieved evidence from web search and local RAG tools, produce 5 to 7 concise bullet notes.
Rules:
- Start every bullet with "- ".
- Include an inline source citation at the end of every bullet, e.g. [Source: <source>].
- Rely strictly on the provided evidence; do not invent URLs or facts.
- Include a final "Sources:" section listing each unique source used."""


def _get_llm():
    """Return an OpenRouter-configured ChatOpenAI model, or raise if unconfigured."""
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not openrouter_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is required to run the researcher agent."
        )

    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        api_key=openrouter_key,
        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        temperature=0.2,
    )


def run_researcher(topic: str, enable_web: bool = True) -> str:
    """Research a topic using search/RAG tools and return bullet notes with sources."""
    cleaned_topic = topic.strip()
    if not cleaned_topic:
        raise ValueError("Research topic cannot be empty.")

    evidence = gather_sources(cleaned_topic, enable_web=enable_web)
    if not evidence:
        raise RuntimeError(f"No research evidence found for topic: {cleaned_topic!r}")

    formatted_evidence = "\n\n".join(
        f"[{idx + 1}] ({item['tool']}) {item['title']}\nSource: {item['source']}\nExcerpt: {item['snippet']}"
        for idx, item in enumerate(evidence)
    )

    llm = _get_llm()
    response = llm.invoke(
        [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Topic: {cleaned_topic}\n\n"
                    f"Retrieved Evidence:\n{formatted_evidence}"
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
        raise RuntimeError("Researcher LLM returned an empty response.")
    return text
