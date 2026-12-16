"""MCP server exposing note-taking tools over stdio using FastMCP."""

from __future__ import annotations

import os
import re
from pathlib import Path

from mcp.server.fastmcp import FastMCP

DEFAULT_NOTES_DIR = Path(__file__).resolve().parent / "notes"
mcp = FastMCP("notes", log_level="WARNING")


def _notes_dir() -> Path:
    path = Path(os.environ.get("NOTES_DIR", str(DEFAULT_NOTES_DIR)))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _slugify(title: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", title.strip().lower()).strip("-_")
    return slug or "note"


@mcp.tool()
def list_notes() -> str:
    """List all notes saved in the notes folder."""
    folder = _notes_dir()
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix in {".md", ".txt"})
    if not files:
        return "No notes found."

    entries: list[str] = []
    for path in files:
        content = path.read_text(encoding="utf-8").strip()
        entries.append(f"## {path.name}\n{content}")
    return "\n\n".join(entries)


@mcp.tool()
def add_note(title: str, body: str) -> str:
    """Create or update a note file in the notes folder with the given title and body."""
    folder = _notes_dir()
    filename = f"{_slugify(title)}.md"
    target = folder / filename
    target.write_text(f"# {title.strip()}\n\n{body.strip()}\n", encoding="utf-8")
    return f"Saved note '{title}' to {target}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
