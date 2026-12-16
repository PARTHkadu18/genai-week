"""End-to-end verification tests for day5-cli-agent."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent import (
    NOTES_SERVER_PATH,
    build_graph,
    create_llm,
    format_interrupt_prompt,
    load_mcp_tools,
    parse_args,
    run_turn,
)
from store import PREFERENCES_NAMESPACE, JsonStore, make_remember_tool
from tools_local import LOCAL_TOOLS


class RecordingFakeLLM:
    """Minimal async chat model supporting bind_tools and recording received message histories."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[list[BaseMessage]] = []

    def bind_tools(self, tools: list[BaseTool]) -> RecordingFakeLLM:
        self.bound_tool_names = [t.name for t in tools]
        return self

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls.append(list(messages))
        if not self._responses:
            raise AssertionError("No more fake LLM responses configured.")
        return self._responses.pop(0)


class Day5CliAgentTests(unittest.IsolatedAsyncioTestCase):
    def test_parse_args_thread(self) -> None:
        args = parse_args(["--thread", "sprint-5"])
        self.assertEqual(args.thread, "sprint-5")

    def test_create_llm_openrouter(self) -> None:
        old_env = {k: os.environ.get(k) for k in ("OPENROUTER_API_KEY", "OPENROUTER_MODEL", "OPENAI_API_KEY", "OPENAI_BASE_URL")}
        try:
            os.environ["OPENROUTER_API_KEY"] = "sk-or-test"
            os.environ.pop("OPENAI_API_KEY", None)
            os.environ.pop("OPENAI_BASE_URL", None)
            os.environ.pop("OPENROUTER_MODEL", None)
            llm = create_llm()
            self.assertEqual(llm.model_name, "openai/gpt-4o-mini")
            self.assertEqual(llm.openai_api_base, "https://openrouter.ai/api/v1")
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    async def test_studio_graph_and_mcp_tools(self) -> None:
        import studio

        self.assertIsNone(studio.graph.checkpointer)
        with tempfile.TemporaryDirectory() as tmp:
            old_notes_dir = os.environ.get("NOTES_DIR")
            os.environ["NOTES_DIR"] = tmp
            try:
                add_res = await studio.add_note.ainvoke({"title": "Studio Note", "body": "Hello Studio"})
                self.assertIn("Saved note", add_res)
                list_res = await studio.list_notes.ainvoke({})
                self.assertIn("studio-note.md", list_res)
                self.assertIn("Hello Studio", list_res)
            finally:
                if old_notes_dir is None:
                    os.environ.pop("NOTES_DIR", None)
                else:
                    os.environ["NOTES_DIR"] = old_notes_dir

    async def test_sqlite_memory_persists_across_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "checkpoints.db")
            store = JsonStore(os.path.join(tmp, "store.json"))
            tools = [*LOCAL_TOOLS, make_remember_tool(store)]

            llm1 = RecordingFakeLLM([AIMessage(content="Got it, I will remember that.")])
            async with AsyncSqliteSaver.from_conn_string(db_path) as saver1:
                graph1 = build_graph(llm1, tools, saver1, store.get_namespace(PREFERENCES_NAMESPACE))
                reply1 = await run_turn(graph1, "alpha", "My secret code is 4242.")
                self.assertEqual(reply1, "Got it, I will remember that.")

            # Simulate restart with a brand new AsyncSqliteSaver and graph instance on same thread_id.
            llm2 = RecordingFakeLLM([AIMessage(content="Your secret code is 4242.")])
            async with AsyncSqliteSaver.from_conn_string(db_path) as saver2:
                graph2 = build_graph(llm2, tools, saver2, store.get_namespace(PREFERENCES_NAMESPACE))
                reply2 = await run_turn(graph2, "alpha", "What is my secret code?")
                self.assertEqual(reply2, "Your secret code is 4242.")

                # Confirm prior conversation messages were loaded into the model context.
                history_contents = [m.content for m in llm2.calls[0]]
                self.assertIn("My secret code is 4242.", history_contents)
                self.assertIn("What is my secret code?", history_contents)

                # Confirm a different thread_id has isolated memory.
                llm3 = RecordingFakeLLM([AIMessage(content="I don't know.")])
                graph3 = build_graph(llm3, tools, saver2, store.get_namespace(PREFERENCES_NAMESPACE))
                await run_turn(graph3, "beta", "What is my secret code?")
                beta_contents = [m.content for m in llm3.calls[0]]
                self.assertNotIn("My secret code is 4242.", beta_contents)

    async def test_long_term_store_remember_and_startup_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "checkpoints.db")
            store_path = Path(tmp) / "store.json"
            store = JsonStore(store_path)

            llm1 = RecordingFakeLLM(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "remember",
                                "args": {"key": "editor", "value": "neovim"},
                                "id": "call_rem_1",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content="Saved your editor preference."),
                ]
            )
            async with AsyncSqliteSaver.from_conn_string(db_path) as saver:
                graph1 = build_graph(
                    llm1,
                    [*LOCAL_TOOLS, make_remember_tool(store)],
                    saver,
                    store.get_namespace(PREFERENCES_NAMESPACE),
                )
                reply = await run_turn(graph1, "t1", "Remember my editor is neovim.")
                self.assertEqual(reply, "Saved your editor preference.")

            raw_json = json.loads(store_path.read_text(encoding="utf-8"))
            self.assertEqual(raw_json["user/preferences"]["editor"], "neovim")

            # Restart on a brand new thread and verify startup preferences are read into system prompt.
            restarted_store = JsonStore(store_path)
            startup_prefs = restarted_store.get_namespace(PREFERENCES_NAMESPACE)
            llm2 = RecordingFakeLLM([AIMessage(content="You prefer neovim.")])
            async with AsyncSqliteSaver.from_conn_string(db_path) as saver:
                graph2 = build_graph(
                    llm2,
                    [*LOCAL_TOOLS, make_remember_tool(restarted_store)],
                    saver,
                    startup_prefs,
                )
                await run_turn(graph2, "fresh-thread", "What editor do I prefer?")
                system_msg = llm2.calls[0][0].content
                self.assertIn("editor: neovim", system_msg)

    async def test_write_file_hitl_deny_and_approve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "checkpoints.db")
            target_file = Path(tmp) / "hello.txt"

            # 1. Deny -> writes nothing and sends refusal message to model.
            llm_deny = RecordingFakeLLM(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "write_file",
                                "args": {"path": str(target_file), "content": "hello world"},
                                "id": "call_w_1",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content="Understood, I did not write the file."),
                ]
            )
            prompts_seen: list[Any] = []

            async def deny_fn(val: Any) -> bool:
                prompts_seen.append(val)
                return False

            async with AsyncSqliteSaver.from_conn_string(db_path) as saver:
                graph = build_graph(llm_deny, LOCAL_TOOLS, saver, {})
                reply = await run_turn(graph, "t-write", "Write hello.txt", approval_fn=deny_fn)
                self.assertEqual(reply, "Understood, I did not write the file.")
                self.assertFalse(target_file.exists())
                self.assertEqual(len(prompts_seen), 1)
                self.assertIn("hello world", format_interrupt_prompt(prompts_seen[0]))
                tool_msg = llm_deny.calls[1][-1]
                self.assertIn("user refused", tool_msg.content.lower())

            # 2. Approve -> writes the file.
            llm_approve = RecordingFakeLLM(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "write_file",
                                "args": {"path": str(target_file), "content": "hello world"},
                                "id": "call_w_2",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content="File written."),
                ]
            )

            async def approve_fn(val: Any) -> bool:
                return True

            async with AsyncSqliteSaver.from_conn_string(db_path) as saver:
                graph = build_graph(llm_approve, LOCAL_TOOLS, saver, {})
                reply = await run_turn(graph, "t-write-2", "Write hello.txt", approval_fn=approve_fn)
                self.assertEqual(reply, "File written.")
                self.assertTrue(target_file.exists())
                self.assertEqual(target_file.read_text(encoding="utf-8"), "hello world")

    async def test_run_shell_allowlist_and_hitl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "checkpoints.db")
            prompted: list[Any] = []

            async def fail_if_prompted(val: Any) -> bool:
                prompted.append(val)
                return True

            # Non-allowlisted commands must be refused without prompting.
            for bad_cmd in ["pwd", "rm -rf /tmp/nope", "ls; echo hi", "git log", "ls && pwd"]:
                llm_bad = RecordingFakeLLM(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "run_shell",
                                    "args": {"command": bad_cmd},
                                    "id": "call_bad",
                                    "type": "tool_call",
                                }
                            ],
                        ),
                        AIMessage(content="Command refused."),
                    ]
                )
                async with AsyncSqliteSaver.from_conn_string(db_path) as saver:
                    graph = build_graph(llm_bad, LOCAL_TOOLS, saver, {})
                    await run_turn(graph, f"bad-{bad_cmd}", f"Run {bad_cmd}", approval_fn=fail_if_prompted)
                    self.assertEqual(prompted, [], f"Should not prompt for {bad_cmd}")
                    tool_msg = llm_bad.calls[1][-1]
                    self.assertIn("refused", tool_msg.content.lower())

            # Allowlisted command prompts y/n and runs when approved.
            llm_ls = RecordingFakeLLM(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "run_shell",
                                "args": {"command": f"ls {tmp}"},
                                "id": "call_ls",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content="Listed."),
                ]
            )
            (Path(tmp) / "sample.txt").write_text("abc", encoding="utf-8")

            async def approve_ls(val: Any) -> bool:
                prompted.append(val)
                return True

            async with AsyncSqliteSaver.from_conn_string(db_path) as saver:
                graph = build_graph(llm_ls, LOCAL_TOOLS, saver, {})
                await run_turn(graph, "good-ls", "List files", approval_fn=approve_ls)
                self.assertEqual(len(prompted), 1)
                self.assertEqual(prompted[0]["command"], f"ls {tmp}")
                tool_msg = llm_ls.calls[1][-1]
                self.assertIn("sample.txt", tool_msg.content)

            # Allowlisted command denied -> does not run and returns user refused message.
            llm_cat_deny = RecordingFakeLLM(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "run_shell",
                                "args": {"command": f"cat {Path(tmp) / 'sample.txt'}"},
                                "id": "call_cat_deny",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content="Okay, cancelled."),
                ]
            )

            async def deny_shell(val: Any) -> bool:
                return False

            async with AsyncSqliteSaver.from_conn_string(db_path) as saver:
                graph = build_graph(llm_cat_deny, LOCAL_TOOLS, saver, {})
                await run_turn(graph, "deny-cat", "Cat file", approval_fn=deny_shell)
                tool_msg = llm_cat_deny.calls[1][-1]
                self.assertIn("user refused", tool_msg.content.lower())

    async def test_mcp_notes_server_stdio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "checkpoints.db")
            notes_dir = Path(tmp) / "notes"
            env = os.environ.copy()
            env["NOTES_DIR"] = str(notes_dir)

            server_params = StdioServerParameters(
                command=sys.executable,
                args=[str(NOTES_SERVER_PATH)],
                env=env,
            )

            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    mcp_tools = await load_mcp_tools(session)
                    tool_names = {t.name for t in mcp_tools}
                    self.assertEqual(tool_names, {"list_notes", "add_note"})

                    llm = RecordingFakeLLM(
                        [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "add_note",
                                        "args": {"title": "Grocery List", "body": "Milk and eggs"},
                                        "id": "call_mcp_1",
                                        "type": "tool_call",
                                    }
                                ],
                            ),
                            AIMessage(content="Note added."),
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "list_notes",
                                        "args": {},
                                        "id": "call_mcp_2",
                                        "type": "tool_call",
                                    }
                                ],
                            ),
                            AIMessage(content="Here are your notes."),
                        ]
                    )

                    async with AsyncSqliteSaver.from_conn_string(db_path) as saver:
                        graph = build_graph(llm, [*LOCAL_TOOLS, *mcp_tools], saver, {})
                        r1 = await run_turn(graph, "mcp-t", "Add a grocery list note")
                        self.assertEqual(r1, "Note added.")

                        note_file = notes_dir / "grocery-list.md"
                        self.assertTrue(note_file.exists())
                        self.assertIn("Milk and eggs", note_file.read_text(encoding="utf-8"))

                        r2 = await run_turn(graph, "mcp-t", "List my notes")
                        self.assertEqual(r2, "Here are your notes.")
                        list_output = llm.calls[-1][-1].content
                        self.assertIn("grocery-list.md", list_output)
                        self.assertIn("Milk and eggs", list_output)


if __name__ == "__main__":
    unittest.main()
