"""CodeIntelligence — the seam between "understanding the C++ codebase" and everything else.

The agent needs four things from a code-understanding backend: look up a symbol, fetch a
symbol's source, enumerate symbols, and resolve what a symbol depends on. Two backends
provide them:

  - CpplibIntelligence         (intel/cpplib_backend.py)  — the original behaviour, in-process
                                                            tree-sitter parsing via cpplib.
  - CodebaseMemoryIntelligence (intel/codebase_memory.py) — a knowledge-graph index served by
                                                            the codebase-memory-mcp MCP server.

Everything above this seam (context collection, fix_code's diagnostic->symbol mapping, the
find_symbol/extract_* tools) talks only to these neutral dataclasses and never to cpplib
objects. Compilation, patching and reindex-after-patch stay in CPPProject either way — only
*reading* the codebase is pluggable.

All file paths on these types are project-root-relative.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

SymbolKindFilter = Literal["function", "class"]


@dataclass(slots=True)
class SymbolInfo:
    name: str
    """Fully-qualified name as the backend reports it (e.g. "geometry::Point")."""
    kind: str
    file_path: str | None = None
    line_start: int | None = None
    line_end: int | None = None
    scope: str | None = None
    handle: str | None = None
    """Opaque backend-specific identifier (e.g. a graph qualified name); only the backend
    that produced it should interpret it."""


@dataclass(slots=True)
class CodeSnippet:
    name: str
    kind: str
    source_text: str
    source_file: str | None = None
    line_start: int | None = None
    dependencies: list[str] = field(default_factory=list)
    """Raw dependency names — NOT guaranteed to resolve to project symbols (STL/external
    names may appear). Pass through CodeIntelligence.resolve_symbols() to filter."""


class CodeIntelligence(Protocol):
    backend_name: str

    def get_symbol(self, name: str) -> SymbolInfo | None: ...

    def get_code(self, name: str, kind: SymbolKindFilter | None = None) -> CodeSnippet | None:
        """Source for `name`. With kind=None, a class/struct match wins over a function match
        (see project/cpplib_adapter.py module docstring point 4 for why)."""
        ...

    def list_symbols(self) -> list[SymbolInfo]:
        """All project functions/methods and classes/structs."""
        ...

    def resolve_symbols(self, names: list[str]) -> list[SymbolInfo]:
        """Filters raw names down to those that are real project symbols, preserving order
        and dropping duplicates."""
        ...

    def refresh(self) -> None:
        """Called after source on disk changed (patch commit / rollback)."""
        ...

    def close(self) -> None: ...


def materialize(intel: CodeIntelligence, symbols: list[SymbolInfo], limit: int) -> list[CodeSnippet]:
    """Source for at most `limit` symbols, in the caller's priority order; symbols the
    backend can't produce source for are skipped without consuming budget."""
    out: list[CodeSnippet] = []
    for sym in symbols:
        if len(out) >= limit:
            break
        snippet = intel.get_code(sym.name)
        if snippet is not None:
            out.append(snippet)
    return out
