"""Tool-calling agent loop capped at 8 iterations with OpenRouter."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

try:
    import readline  # noqa: F401 - enables arrow-key editing & history in input()
except ImportError:
    pass

from dotenv import load_dotenv
from openai import OpenAI

from tools import TOOLS, execute_tool

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"
MAX_ITERATIONS = 8
LOG_PREVIEW_LIMIT = 140

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to three tools: calculator, web_search, and read_file. "
    "Use the appropriate tools to answer the user's requests. "
    "If a tool returns an error, explain the error clearly to the user without making up results. "
    "When you have enough information, provide a clear and concise final answer."
)


def load_env() -> None:
    """Load environment variables from local .env or parent workspace .env."""
    load_dotenv(BASE_DIR.parent / ".env")


def _truncate_for_log(text: str, limit: int = LOG_PREVIEW_LIMIT) -> str:
    """Compact multi-line tool output into a short single-line log preview."""
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def run_agent(
    prompt: str,
    model_name: str | None = None,
    max_iterations: int = MAX_ITERATIONS,
    client: OpenAI | None = None,
) -> str:
    """Run the tool-calling agent loop and return the final text response."""
    if client is None:
        load_env()
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Add it to .env in this folder or parent folder."
            )
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

    chosen_model = model_name or os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    for iteration in range(1, max_iterations + 1):
        response = client.chat.completions.create(
            model=chosen_model,
            messages=messages,
            tools=TOOLS,
            temperature=0.0,
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            answer = (msg.content or "").strip()
            print(f"\nAnswer:\n{answer}")
            return answer

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ],
        }
        messages.append(assistant_msg)

        for tc in msg.tool_calls:
            tool_name = tc.function.name
            raw_args = tc.function.arguments
            result, is_error = execute_tool(tool_name, raw_args)
            status = "ERROR" if is_error else "OK"
            print(
                f"[iter {iteration}] tool={tool_name} args={raw_args} "
                f"status={status} result={_truncate_for_log(result)!r}"
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                }
            )

    limit_msg = (
        f"I could not finish within the maximum limit of {max_iterations} iterations."
    )
    print(f"\nAnswer:\n{limit_msg}")
    return limit_msg


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Day 3 tool-calling agent.")
    parser.add_argument("prompt", nargs="*", help="User prompt for the agent.")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    args = parser.parse_args()

    if args.prompt:
        run_agent(
            prompt=" ".join(args.prompt),
            model_name=args.model,
            max_iterations=args.max_iterations,
        )
        return

    print("Interactive Agent mode. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            print()
            user_prompt = input("Prompt: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_prompt or user_prompt.lower() in {"exit", "quit"}:
            break
        run_agent(
            prompt=user_prompt,
            model_name=args.model,
            max_iterations=args.max_iterations,
        )


if __name__ == "__main__":
    main()
