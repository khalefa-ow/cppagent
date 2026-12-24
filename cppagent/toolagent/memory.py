"""Persistent memory: a directory of one-fact markdown files indexed by MEMORY.md.

The model reads and writes it with the ordinary Read / Write / Edit tools (which accept
paths under memory_dir as well as the project root); this module only locates it and
loads the index for the prompt.
"""

from __future__ import annotations

from pathlib import Path

INDEX = "MEMORY.md"
_MAX_INDEX_CHARS = 20_000


def root(memory_dir: str | None) -> Path | None:
    if not memory_dir:
        return None
    path = Path(memory_dir).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_index(memory_dir: str | None) -> str | None:
    """MEMORY.md's text (clipped), "(empty)" for a memory with no index yet, or None when off."""
    path = root(memory_dir)
    if path is None:
        return None
    index = path / INDEX
    text = index.read_text() if index.is_file() else ""
    return text[:_MAX_INDEX_CHARS] if text.strip() else "(empty — no memories saved yet)"
