"""Interactive CLI chatbot using an OpenRouter free model via the OpenAI SDK."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Callable

from dotenv import find_dotenv, load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from history import (
    DEFAULT_MAX_TURNS,
    DEFAULT_SYSTEM_PROMPT,
    ConversationHistory,
    estimate_messages_tokens,
    estimate_text_tokens,
)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/free"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class ChatRequestError(Exception):
    """Raised when a chat completion request fails and cannot recover."""


def load_env() -> None:
    """Load environment variables from workspace or project .env files."""
    cwd_env = find_dotenv(usecwd=True)
    if cwd_env:
        load_dotenv(cwd_env)

    parent_env = Path(__file__).resolve().parent.parent / ".env"
    if parent_env.is_file():
        load_dotenv(parent_env)


def create_client(api_key: str) -> OpenAI:
    """Create an OpenAI-compatible client pointed at OpenRouter."""
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        max_retries=0,  # Retries are handled explicitly with user feedback.
    )


def _extract_retry_after(exc: APIStatusError, default_delay: float) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return default_delay
    raw_value = headers.get("Retry-After") or headers.get("retry-after")
    if not raw_value:
        return default_delay
    try:
        parsed = float(raw_value)
        return max(0.5, parsed)
    except ValueError:
        return default_delay


def _describe_retryable_error(exc: Exception) -> str:
    if isinstance(exc, RateLimitError) or (
        isinstance(exc, APIStatusError) and exc.status_code == 429
    ):
        return f"Rate limit reached ({exc})"
    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        return f"Network error ({exc})"
    return f"Transient server error ({exc})"


def send_with_retry(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    max_retries: int = 3,
    base_delay: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    """Send chat messages to OpenRouter, retrying on network errors and rate limits."""
    attempt = 0
    while True:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
            )
            content = response.choices[0].message.content
            return content or ""
        except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as exc:
            is_retryable = True
            last_exc: Exception = exc
        except APIStatusError as exc:
            is_retryable = exc.status_code in RETRYABLE_STATUS_CODES
            last_exc = exc
        except APIError as exc:
            raise ChatRequestError(f"API error: {exc}") from exc

        if not is_retryable or attempt >= max_retries:
            raise ChatRequestError(
                f"Request failed after {attempt + 1} attempt(s): {last_exc}"
            ) from last_exc

        delay = base_delay * (2**attempt)
        if isinstance(last_exc, APIStatusError):
            delay = _extract_retry_after(last_exc, delay)

        attempt += 1
        print(
            f"[warn] {_describe_retryable_error(last_exc)}. "
            f"Retrying in {delay:.1f}s ({attempt}/{max_retries})..."
        )
        sleep_fn(delay)


def print_help() -> None:
    print(
        "\nCommands:\n"
        "  /system <text>  Update the system prompt\n"
        "  /reset          Clear conversation history (keeps system prompt)\n"
        "  /save <file>    Save conversation transcript to a JSON file\n"
        "  /help           Show this help message\n"
        "  /exit           Quit the chat\n"
    )


def handle_command(
    raw_input: str,
    history: ConversationHistory,
    model: str,
) -> bool:
    """Handle a slash command. Returns False if the chat loop should exit."""
    parts = raw_input.strip().split(maxsplit=1)
    command = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if command in {"/exit", "/quit"}:
        print("Goodbye!")
        return False

    if command == "/help":
        print_help()
        return True

    if command == "/system":
        if not arg:
            print(f"Current system prompt: {history.system_prompt}")
            print("Usage: /system <text>")
        else:
            history.set_system_prompt(arg)
            print(f"System prompt updated: {arg}")
        return True

    if command == "/reset":
        history.reset()
        print("History cleared. System prompt kept.")
        return True

    if command == "/save":
        if not arg:
            print("Usage: /save <file>")
            return True
        filepath = arg.strip('"').strip("'")
        try:
            saved_path = history.save(filepath, model=model)
            print(f"Transcript saved to {saved_path}")
        except OSError as exc:
            print(f"[error] Failed to save transcript: {exc}")
        return True

    print(f"Unknown command: {command}. Type /help for available commands.")
    return True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Terminal chat client for OpenRouter free models."
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL),
        help=f"OpenRouter model ID (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--system",
        default=DEFAULT_SYSTEM_PROMPT,
        help="Initial system prompt set at startup",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_MAX_TURNS,
        help=f"Max recent turns to keep in history (default: {DEFAULT_MAX_TURNS})",
    )
    return parser.parse_args(argv)


def run_chat(
    model: str,
    system_prompt: str,
    max_turns: int,
    api_key: str,
) -> int:
    client = create_client(api_key)
    history = ConversationHistory(system_prompt=system_prompt, max_turns=max_turns)

    print(f"OpenRouter Chat | model: {model} | max turns: {max_turns}")
    print(f"System prompt: {history.system_prompt}")
    print("Type /help for commands, or Ctrl+C / /exit to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0

        if not user_input:
            continue

        if user_input.startswith("/"):
            should_continue = handle_command(user_input, history, model)
            if not should_continue:
                return 0
            continue

        history.add_user_message(user_input)
        full_messages = history.get_messages()
        prompt_tokens = estimate_messages_tokens(full_messages, model=model)

        try:
            reply = send_with_retry(client, model, full_messages)
        except ChatRequestError as exc:
            print(f"[error] {exc}")
            history.pop_last_user_message()
            continue
        except Exception as exc:
            print(f"[error] Unexpected error: {exc}")
            history.pop_last_user_message()
            continue

        history.add_assistant_message(reply)
        reply_tokens = estimate_text_tokens(reply, model=model)
        turn_total = prompt_tokens + reply_tokens

        print(f"\nAssistant: {reply}")
        print(
            f"[tokens (tiktoken est.)] prompt: ~{prompt_tokens} | "
            f"reply: ~{reply_tokens} | total: ~{turn_total}\n"
        )


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = parse_args(argv)

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        print(
            "[error] OPENROUTER_API_KEY is not set. "
            "Add OPENROUTER_API_KEY=your_key to .env or your environment.",
            file=sys.stderr,
        )
        return 1

    if args.max_turns < 0:
        print("[error] --max-turns must be non-negative.", file=sys.stderr)
        return 1

    return run_chat(
        model=args.model,
        system_prompt=args.system,
        max_turns=args.max_turns,
        api_key=api_key,
    )


if __name__ == "__main__":
    raise SystemExit(main())
