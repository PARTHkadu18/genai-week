"""Long-term JSON key-value store keyed by namespace."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, tool

DEFAULT_STORE_PATH = Path(__file__).resolve().parent / "store.json"
PREFERENCES_NAMESPACE: tuple[str, ...] = ("user", "preferences")


class JsonStore:
    """Persistent JSON store partitioned by tuple namespaces such as ("user", "preferences")."""

    def __init__(self, path: str | Path = DEFAULT_STORE_PATH) -> None:
        self.path = Path(path)

    @staticmethod
    def _namespace_key(namespace: tuple[str, ...]) -> str:
        if not namespace:
            raise ValueError("Namespace must be a non-empty tuple of strings.")
        return "/".join(namespace)

    def _read_all(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        raw = self.path.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        data = json.loads(raw)
        if not isinstance(data, dict):
            return {}
        return data

    def _write_all(self, data: dict[str, dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def put(self, namespace: tuple[str, ...], key: str, value: Any) -> None:
        """Save a key/value entry under the given namespace."""
        data = self._read_all()
        ns_key = self._namespace_key(namespace)
        if ns_key not in data:
            data[ns_key] = {}
        data[ns_key][key] = value
        self._write_all(data)

    def get(self, namespace: tuple[str, ...], key: str, default: Any = None) -> Any:
        """Retrieve a value for a key in the given namespace."""
        return self.get_namespace(namespace).get(key, default)

    def get_namespace(self, namespace: tuple[str, ...]) -> dict[str, Any]:
        """Return all key/value entries stored under the given namespace."""
        data = self._read_all()
        ns_key = self._namespace_key(namespace)
        bucket = data.get(ns_key, {})
        return dict(bucket) if isinstance(bucket, dict) else {}


def format_preferences(preferences: dict[str, Any]) -> str:
    """Format stored preferences for inclusion in the agent system prompt."""
    if not preferences:
        return "None saved yet."
    return "\n".join(f"- {k}: {v}" for k, v in sorted(preferences.items()))


def make_remember_tool(store: JsonStore) -> BaseTool:
    """Create a remember(key, value) tool bound to the given JsonStore."""

    @tool
    def remember(key: str, value: str) -> str:
        """Save a user's name, basic personal detail, or enduring preference under ('user', 'preferences')."""
        store.put(PREFERENCES_NAMESPACE, key, value)
        return f"Remembered preference {key}={value!r} in namespace {PREFERENCES_NAMESPACE}."

    return remember


default_store = JsonStore()
remember = make_remember_tool(default_store)
