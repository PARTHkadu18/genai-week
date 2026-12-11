"""Conversation history management, trimming, token estimation, and persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tiktoken

DEFAULT_MAX_TURNS = 10
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
DEFAULT_ENCODING_NAME = "cl100k_base"


def get_encoding(model: str | None = None) -> tiktoken.Encoding | None:
    """Return a tiktoken encoding for ``model``, falling back to cl100k_base.

    Returns ``None`` if tiktoken cannot load/download the vocabulary (e.g. offline
    with an empty cache).
    """
    try:
        if model:
            try:
                return tiktoken.encoding_for_model(model)
            except KeyError:
                pass
        return tiktoken.get_encoding(DEFAULT_ENCODING_NAME)
    except Exception:
        return None


def _encode_len(text: str, encoding: tiktoken.Encoding | None) -> int:
    if not text:
        return 0
    if encoding is not None:
        return len(encoding.encode(text))
    # Offline fallback (~4 chars per token) when tiktoken BPE files aren't cached.
    return max(1, (len(text) + 3) // 4)


def estimate_text_tokens(text: str, model: str | None = None) -> int:
    """Estimate the number of tokens in a plain text string."""
    if not text:
        return 0
    encoding = get_encoding(model)
    return _encode_len(text, encoding)


def estimate_messages_tokens(
    messages: list[dict[str, str]],
    model: str | None = None,
) -> int:
    """Estimate prompt token count for a list of OpenAI-format chat messages.

    Uses OpenAI's standard per-message framing overhead (3 tokens/message +
    3 priming tokens). Free OpenRouter models use different tokenizers, so
    this is an approximation.
    """
    encoding = get_encoding(model)
    tokens_per_message = 3
    total = 3  # Assistant reply priming tokens
    for message in messages:
        total += tokens_per_message
        total += _encode_len(message.get("role", ""), encoding)
        total += _encode_len(message.get("content", ""), encoding)
    return total


def trim_history(
    messages: list[dict[str, str]],
    max_turns: int = DEFAULT_MAX_TURNS,
) -> list[dict[str, str]]:
    """Trim conversation history to the most recent ``max_turns`` turns.

    System messages are always preserved at the front. A turn starts at each
    ``user`` message and includes its following ``assistant`` reply.
    """
    if max_turns < 0:
        raise ValueError("max_turns must be non-negative")

    system_messages = [dict(m) for m in messages if m.get("role") == "system"]
    non_system = [dict(m) for m in messages if m.get("role") != "system"]

    if max_turns == 0:
        return system_messages

    user_indices = [
        idx for idx, msg in enumerate(non_system) if msg.get("role") == "user"
    ]

    if len(user_indices) > max_turns:
        cutoff = user_indices[-max_turns]
        kept = non_system[cutoff:]
    elif not user_indices and len(non_system) > max_turns * 2:
        kept = non_system[-(max_turns * 2) :]
    else:
        kept = non_system

    return system_messages + kept


def set_system_prompt(
    messages: list[dict[str, str]],
    prompt: str,
) -> list[dict[str, str]]:
    """Return a message list with the system prompt set to ``prompt``."""
    non_system = [dict(m) for m in messages if m.get("role") != "system"]
    return [{"role": "system", "content": prompt}] + non_system

def reset_history(
    messages: list[dict[str, str]],
    default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Clear user/assistant history while keeping the system message."""
    system_messages = [dict(m) for m in messages if m.get("role") == "system"]
    if not system_messages:
        return [{"role": "system", "content": default_system_prompt}]
    return [system_messages[0]]


def save_transcript(
    messages: list[dict[str, str]],
    filepath: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write the conversation transcript to a JSON file and return its Path."""
    path = Path(filepath)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "message_count": len(messages),
        "messages": [dict(m) for m in messages],
    }
    if metadata:
        payload.update(metadata)

    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


class ConversationHistory:
    """Stateful wrapper managing chat messages, system prompt, and trimming."""

    def __init__(
        self,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_turns: int = DEFAULT_MAX_TURNS,
    ) -> None:
        if max_turns < 0:
            raise ValueError("max_turns must be non-negative")
        self.max_turns = max_turns
        self.messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt}
        ]

    @property
    def system_prompt(self) -> str:
        for msg in self.messages:
            if msg.get("role") == "system":
                return msg.get("content", "")
        return ""

    def set_system_prompt(self, prompt: str) -> None:
        self.messages = set_system_prompt(self.messages, prompt)

    def add_user_message(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})
        self.messages = trim_history(self.messages, max_turns=self.max_turns)

    def add_assistant_message(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})
        self.messages = trim_history(self.messages, max_turns=self.max_turns)

    def pop_last_user_message(self) -> None:
        """Remove an unanswered trailing user message (e.g. after failed API retries)."""
        if self.messages and self.messages[-1].get("role") == "user":
            self.messages.pop()

    def reset(self) -> None:
        self.messages = reset_history(self.messages)

    def get_messages(self) -> list[dict[str, str]]:
        return [dict(m) for m in self.messages]

    def save(self, filepath: str | Path, model: str | None = None) -> Path:
        metadata = {"model": model} if model else None
        return save_transcript(self.messages, filepath, metadata=metadata)
