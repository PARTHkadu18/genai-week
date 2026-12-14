"""Unit tests for tools.py and agent loop error/limit handling."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agent import run_agent
from tools import SANDBOX_DIR, TOOLS, calculator, execute_tool, read_file, web_search


class TestCalculator(unittest.TestCase):
    def test_valid_expressions(self) -> None:
        self.assertEqual(calculator("48 * 17 + 3"), "819")
        self.assertEqual(calculator("48 × 17 + 3"), "819")
        self.assertEqual(calculator("2 ** 10 - 24"), "1000")
        self.assertEqual(calculator("15 / 4"), "3.75")
        self.assertEqual(calculator("-5 + 12"), "7")

    def test_rejects_disallowed_syntax_and_ops(self) -> None:
        for expr in (
            "__import__('os').system('echo hi')",
            "open('sandbox/notes.txt').read()",
            "x + 1",
            "10 // 3",
            "10 % 3",
            "True + 1",
            "",
        ):
            with self.subTest(expr=expr):
                with self.assertRaises(ValueError):
                    calculator(expr)

    def test_division_by_zero(self) -> None:
        with self.assertRaises(ZeroDivisionError):
            calculator("10 / 0")


class TestReadFile(unittest.TestCase):
    def test_reads_files_inside_sandbox(self) -> None:
        content = read_file("notes.txt")
        self.assertIn("Sprint Notes", content)
        content_prefixed = read_file("sandbox/notes.txt")
        self.assertEqual(content, content_prefixed)

    def test_rejects_paths_outside_sandbox(self) -> None:
        for bad_path in (
            "../secret",
            "../../.env",
            "sandbox/../.env",
            "/etc/passwd",
            str(SANDBOX_DIR.parent / "agent.py"),
        ):
            with self.subTest(bad_path=bad_path):
                with self.assertRaises(PermissionError):
                    read_file(bad_path)

    def test_missing_file_inside_sandbox(self) -> None:
        with self.assertRaises(FileNotFoundError):
            read_file("does_not_exist.txt")


class TestWebSearch(unittest.TestCase):
    def test_returns_top_3_title_and_snippet(self) -> None:
        fake_results = [
            {"title": "Result 1", "body": "Snippet 1"},
            {"title": "Result 2", "body": "Snippet 2"},
            {"title": "Result 3", "body": "Snippet 3"},
            {"title": "Result 4", "body": "Should not appear"},
        ]
        with patch("tools.DDGS") as mock_ddgs:
            mock_ddgs.return_value.__enter__.return_value.text.return_value = fake_results
            output = web_search("python 3.12 release")

        self.assertIn("1. Result 1", output)
        self.assertIn("Snippet: Snippet 1", output)
        self.assertIn("3. Result 3", output)
        self.assertNotIn("Result 4", output)


class TestExecuteToolAndSchemas(unittest.TestCase):
    def test_schemas_have_required_fields(self) -> None:
        names = [t["function"]["name"] for t in TOOLS]
        self.assertEqual(names, ["calculator", "web_search", "read_file"])
        for tool in TOOLS:
            fn = tool["function"]
            self.assertIn("description", fn)
            self.assertEqual(fn["parameters"]["type"], "object")
            self.assertTrue(fn["parameters"]["properties"])

    def test_unknown_tool_and_bad_args_return_error_not_crash(self) -> None:
        out, is_err = execute_tool("nonexistent_tool", {"a": 1})
        self.assertTrue(is_err)
        self.assertIn("unknown tool", out.lower())

        out_json, is_err_json = execute_tool("calculator", "{bad json")
        self.assertTrue(is_err_json)
        self.assertIn("invalid json", out_json.lower())

        out_sandbox, is_err_sandbox = execute_tool(
            "read_file", json.dumps({"path": "../secret"})
        )
        self.assertTrue(is_err_sandbox)
        self.assertIn("access denied", out_sandbox.lower())


class TestAgentLoop(unittest.TestCase):
    def test_max_iterations_limit(self) -> None:
        tool_call = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(name="calculator", arguments='{"expression": "1+1"}'),
        )
        fake_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tool_call]))]
        )

        class FakeClient:
            def __init__(self) -> None:
                self.calls = 0
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create)
                )

            def _create(self, **kwargs):  # type: ignore[no-untyped-def]
                self.calls += 1
                return fake_response

        fake_client = FakeClient()
        result = run_agent("loop forever", max_iterations=8, client=fake_client)  # type: ignore[arg-type]
        self.assertEqual(fake_client.calls, 8)
        self.assertIn("could not finish", result.lower())


if __name__ == "__main__":
    unittest.main()
