"""Unit tests for conversation history management and chat retry/command helpers."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import history  # noqa: E402
from history import (  # noqa: E402
    DEFAULT_MAX_TURNS,
    ConversationHistory,
    estimate_messages_tokens,
    estimate_text_tokens,
    reset_history,
    save_transcript,
    set_system_prompt,
    trim_history,
)


def _make_turns(num_turns: int, system_prompt: str = "System rules") -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system_prompt}]
    for idx in range(1, num_turns + 1):
        messages.append({"role": "user", "content": f"user-{idx}"})
        messages.append({"role": "assistant", "content": f"assistant-{idx}"})
    return messages


class TestTrimHistory(unittest.TestCase):
    def test_default_max_turns_is_ten(self) -> None:
        self.assertEqual(DEFAULT_MAX_TURNS, 10)

    def test_keeps_all_messages_within_limit(self) -> None:
        msgs = _make_turns(5)
        trimmed = trim_history(msgs)
        self.assertEqual(trimmed, msgs)

    def test_trims_to_last_ten_turns_keeping_system(self) -> None:
        msgs = _make_turns(12, system_prompt="Always be concise.")
        original_len = len(msgs)

        trimmed = trim_history(msgs)

        self.assertEqual(len(msgs), original_len)  # Does not mutate input
        self.assertEqual(trimmed[0], {"role": "system", "content": "Always be concise."})
        # 1 system + 10 turns * 2 messages = 21 messages
        self.assertEqual(len(trimmed), 21)
        self.assertEqual(trimmed[1], {"role": "user", "content": "user-3"})
        self.assertEqual(trimmed[-1], {"role": "assistant", "content": "assistant-12"})

    def test_trims_pending_user_turn_to_max_turns(self) -> None:
        msgs = _make_turns(10)
        msgs.append({"role": "user", "content": "user-11"})

        trimmed = trim_history(msgs, max_turns=10)

        self.assertEqual(trimmed[0]["role"], "system")
        self.assertEqual(trimmed[1], {"role": "user", "content": "user-2"})
        self.assertEqual(trimmed[-1], {"role": "user", "content": "user-11"})
        user_count = sum(1 for m in trimmed if m["role"] == "user")
        self.assertEqual(user_count, 10)

    def test_zero_max_turns_keeps_only_system(self) -> None:
        msgs = _make_turns(3, system_prompt="Only system")
        trimmed = trim_history(msgs, max_turns=0)
        self.assertEqual(trimmed, [{"role": "system", "content": "Only system"}])

    def test_negative_max_turns_raises(self) -> None:
        with self.assertRaises(ValueError):
            trim_history([], max_turns=-1)


class TestSystemResetAndSave(unittest.TestCase):
    def test_set_system_prompt_replaces_existing_and_preserves_turns(self) -> None:
        msgs = _make_turns(2, system_prompt="Old prompt")
        updated = set_system_prompt(msgs, "New prompt")

        self.assertEqual(updated[0], {"role": "system", "content": "New prompt"})
        self.assertEqual(len(updated), len(msgs))
        self.assertEqual(updated[1:], msgs[1:])

    def test_reset_history_clears_turns_and_keeps_system(self) -> None:
        msgs = _make_turns(3, system_prompt="Stay focused")
        reset = reset_history(msgs)
        self.assertEqual(reset, [{"role": "system", "content": "Stay focused"}])

    def test_conversation_history_workflow(self) -> None:
        conv = ConversationHistory(system_prompt="Initial", max_turns=2)
        for i in range(1, 4):
            conv.add_user_message(f"q{i}")
            conv.add_assistant_message(f"a{i}")

        msgs = conv.get_messages()
        self.assertEqual(msgs[0], {"role": "system", "content": "Initial"})
        self.assertEqual([m["content"] for m in msgs[1:]], ["q2", "a2", "q3", "a3"])

        conv.set_system_prompt("Updated")
        self.assertEqual(conv.system_prompt, "Updated")
        self.assertEqual(len(conv.get_messages()), 5)

        conv.reset()
        self.assertEqual(conv.get_messages(), [{"role": "system", "content": "Updated"}])

    def test_save_transcript_writes_valid_json(self) -> None:
        msgs = _make_turns(2, system_prompt="Test system")
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "nested" / "transcript.json"
            written = save_transcript(msgs, out_path, metadata={"model": "openrouter/free"})

            self.assertEqual(written, out_path)
            self.assertTrue(out_path.is_file())
            data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(data["model"], "openrouter/free")
            self.assertEqual(data["message_count"], len(msgs))
            self.assertEqual(data["messages"], msgs)
            self.assertIn("saved_at", data)


class TestTokenEstimation(unittest.TestCase):
    def test_empty_text_returns_zero(self) -> None:
        self.assertEqual(estimate_text_tokens(""), 0)

    def test_estimates_use_tiktoken_encoding_with_cl100k_fallback(self) -> None:
        fake_encoding = MagicMock()
        fake_encoding.encode.side_effect = lambda s: list(range(len(s.split())))

        with patch.object(history.tiktoken, "encoding_for_model", side_effect=KeyError("unknown")):
            with patch.object(history.tiktoken, "get_encoding", return_value=fake_encoding) as get_enc:
                tokens = estimate_text_tokens("hello openrouter world", model="meta-llama/llama-3.3-70b-instruct:free")
                self.assertEqual(tokens, 3)
                get_enc.assert_called_once_with("cl100k_base")

    def test_estimate_messages_tokens_includes_all_messages(self) -> None:
        fake_encoding = MagicMock()
        fake_encoding.encode.side_effect = lambda s: [1] * len(s.split())

        msgs = [
            {"role": "system", "content": "Be brief"},
            {"role": "user", "content": "Hi there"},
        ]
        with patch.object(history, "get_encoding", return_value=fake_encoding):
            # 3 priming + 2 * (3 overhead + 1 role + 2 content) = 15
            self.assertEqual(estimate_messages_tokens(msgs, model="openrouter/free"), 15)


class TestChatRetryAndCommands(unittest.TestCase):
    def test_send_with_retry_recovers_after_rate_limit_and_connection_error(self) -> None:
        import httpx
        from openai import APIConnectionError, RateLimitError
        import chat

        req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
        rate_resp = httpx.Response(429, request=req)
        rate_err = RateLimitError("Too many requests", response=rate_resp, body=None)
        conn_err = APIConnectionError(request=req)

        ok_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Recovered reply"))]
        )

        client = MagicMock()
        client.chat.completions.create.side_effect = [rate_err, conn_err, ok_response]

        sleeps: list[float] = []
        reply = chat.send_with_retry(
            client,
            model="openrouter/free",
            messages=[{"role": "user", "content": "ping"}],
            max_retries=3,
            base_delay=1.0,
            sleep_fn=sleeps.append,
        )

        self.assertEqual(reply, "Recovered reply")
        self.assertEqual(sleeps, [1.0, 2.0])
        self.assertEqual(client.chat.completions.create.call_count, 3)

    def test_handle_commands_system_reset_and_save(self) -> None:
        import chat

        conv = ConversationHistory(system_prompt="Start", max_turns=10)
        conv.add_user_message("hello")
        conv.add_assistant_message("hi")

        self.assertTrue(chat.handle_command("/system Be a pirate", conv, "openrouter/free"))
        self.assertEqual(conv.system_prompt, "Be a pirate")

        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "out.json"
            self.assertTrue(chat.handle_command(f"/save {target}", conv, "openrouter/free"))
            self.assertTrue(target.is_file())

        self.assertTrue(chat.handle_command("/reset", conv, "openrouter/free"))
        self.assertEqual(conv.get_messages(), [{"role": "system", "content": "Be a pirate"}])


if __name__ == "__main__":
    unittest.main()
