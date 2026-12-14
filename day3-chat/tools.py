"""Three agent tools (calculator, web_search, read_file) and their JSON schemas."""

from __future__ import annotations

import ast
import json
import operator
import warnings
from pathlib import Path
from typing import Any, Callable

from duckduckgo_search import DDGS

BASE_DIR = Path(__file__).resolve().parent
SANDBOX_DIR = (BASE_DIR / "sandbox").resolve()

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

MAX_EXPONENT = 1000


def _eval_ast_node(node: ast.AST) -> int | float:
    """Recursively evaluate an AST node allowing only numbers and + - * / **."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Disallowed constant value: {node.value!r}")
        return node.value

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
        return op_fn(_eval_ast_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Disallowed operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError(f"Exponent {right} exceeds maximum allowed ({MAX_EXPONENT})")
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("Division by zero is not allowed")
        return op_fn(left, right)

    raise ValueError(f"Disallowed expression element: {type(node).__name__}")


def calculator(expression: str) -> str:
    """Safely evaluate a math expression with +, -, *, /, ** using AST only."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Expression must be a non-empty string")

    normalized = expression.replace("×", "*").replace("÷", "/").strip()
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid math syntax: {exc.msg}") from exc

    value = _eval_ast_node(tree)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def web_search(query: str) -> str:
    """Search DuckDuckGo and return the top 3 results as title and snippet."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query must be a non-empty string")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with DDGS() as ddgs:
            results = list(ddgs.text(query.strip(), max_results=3))

    if not results:
        return "No search results found."

    lines: list[str] = []
    for idx, item in enumerate(results[:3], start=1):
        title = (item.get("title") or "Untitled").strip()
        snippet = (item.get("body") or item.get("snippet") or "").strip()
        lines.append(f"{idx}. {title}\n   Snippet: {snippet}")
    return "\n".join(lines)


def read_file(path: str) -> str:
    """Read a text file strictly inside sandbox/, rejecting any path outside it."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Path must be a non-empty string")

    raw_path = Path(path.strip())
    if raw_path.is_absolute():
        resolved = raw_path.resolve()
    elif raw_path.parts and raw_path.parts[0] == "sandbox":
        resolved = (BASE_DIR / raw_path).resolve()
    else:
        resolved = (SANDBOX_DIR / raw_path).resolve()

    if not resolved.is_relative_to(SANDBOX_DIR):
        raise PermissionError(
            f"Access denied: '{path}' resolves outside sandbox/ ({SANDBOX_DIR})"
        )

    if not resolved.exists():
        raise FileNotFoundError(f"File not found inside sandbox/: '{path}'")
    if not resolved.is_file():
        raise IsADirectoryError(f"Path inside sandbox/ is not a file: '{path}'")

    return resolved.read_text(encoding="utf-8")


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluate an arithmetic expression using only numbers and the "
                "operators +, -, *, /, and **."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression to evaluate, e.g. '48 * 17 + 3'.",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web via DuckDuckGo and return the top 3 results "
                "with title and snippet."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query string.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read the contents of a text file inside the sandbox/ directory."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Filename inside sandbox/, e.g. 'notes.txt'.",
                    }
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_REGISTRY: dict[str, Callable[..., str]] = {
    "calculator": calculator,
    "web_search": web_search,
    "read_file": read_file,
}


def execute_tool(name: str, arguments: dict[str, Any] | str) -> tuple[str, bool]:
    """Execute a registered tool safely, returning (output, is_error)."""
    tool_fn = TOOL_REGISTRY.get(name)
    if tool_fn is None:
        return f"Error: unknown tool '{name}'", True

    if isinstance(arguments, str):
        try:
            parsed_args = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError as exc:
            return f"Error: invalid JSON arguments for '{name}': {exc}", True
    elif isinstance(arguments, dict):
        parsed_args = arguments
    else:
        return f"Error: arguments for '{name}' must be a JSON object", True

    if not isinstance(parsed_args, dict):
        return f"Error: arguments for '{name}' must decode to an object", True

    try:
        result = tool_fn(**parsed_args)
        return result, False
    except Exception as exc:
        return f"Error running '{name}': {exc}", True
