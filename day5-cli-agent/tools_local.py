"""Local tools with human-in-the-loop interrupts and strict shell allowlisting."""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import Any

from langchain_core.tools import tool
from langgraph.types import interrupt

# Reject shell chaining, piping, redirection, and subshell operators before parsing.
_FORBIDDEN_SHELL_TOKENS = (";", "&&", "||", "|", ">", "<", "`", "$(", "\n", "\r")


def _is_approved(decision: Any) -> bool:
    if isinstance(decision, bool):
        return decision
    if isinstance(decision, str):
        return decision.strip().lower() in {"y", "yes", "true", "1"}
    return False


def validate_shell_command(command: str) -> tuple[bool, list[str] | str]:
    """Check whether a shell command matches the strict allowlist: ls, cat, git status."""
    stripped = command.strip()
    if not stripped:
        return False, "Refused: empty command is not allowed. Only 'ls', 'cat', and 'git status' are permitted."

    for operator in _FORBIDDEN_SHELL_TOKENS:
        if operator in stripped:
            return (
                False,
                f"Refused: '{command}' is not allowed (shell operator {operator!r} is forbidden). "
                "Only 'ls', 'cat', and 'git status' are permitted.",
            )

    try:
        tokens = shlex.split(stripped)
    except ValueError as exc:
        return False, f"Refused: invalid command syntax ({exc}). Only 'ls', 'cat', and 'git status' are permitted."

    if not tokens:
        return False, "Refused: empty command is not allowed. Only 'ls', 'cat', and 'git status' are permitted."

    if tokens[0] in {"ls", "cat"}:
        return True, tokens

    if len(tokens) >= 2 and tokens[0] == "git" and tokens[1] == "status":
        return True, tokens

    return (
        False,
        f"Refused: '{command}' is not allowlisted. Only 'ls', 'cat', and 'git status' are permitted.",
    )


@tool
def write_file(path: str, content: str) -> str:
    """Write text content to a file path after obtaining explicit user approval."""
    approved = interrupt(
        {
            "action": "write_file",
            "path": path,
            "content": content,
        }
    )
    if not _is_approved(approved):
        return f"Action denied: the user refused to write_file to '{path}'."

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to '{path}'."


@tool
def run_shell(command: str) -> str:
    """Run an allowlisted shell command (ls, cat, or git status) after user approval."""
    allowed, parsed_or_error = validate_shell_command(command)
    if not allowed:
        return str(parsed_or_error)

    tokens = parsed_or_error
    assert isinstance(tokens, list)

    approved = interrupt(
        {
            "action": "run_shell",
            "command": command,
        }
    )
    if not _is_approved(approved):
        return f"Action denied: the user refused to run '{command}'."

    try:
        completed = subprocess.run(
            tokens,
            capture_output=True,
            text=True,
            timeout=15,
            stdin=subprocess.DEVNULL,
            shell=False,
        )
    except FileNotFoundError:
        return f"Command failed: executable '{tokens[0]}' was not found."
    except subprocess.TimeoutExpired:
        return f"Command timed out after 15 seconds: '{command}'."

    output_parts: list[str] = []
    if completed.stdout:
        output_parts.append(completed.stdout.rstrip())
    if completed.stderr:
        output_parts.append(f"stderr:\n{completed.stderr.rstrip()}")
    if not output_parts:
        output_parts.append("(no output)")
    if completed.returncode != 0:
        output_parts.append(f"exit code: {completed.returncode}")
    return "\n".join(output_parts)


LOCAL_TOOLS = [write_file, run_shell]
