"""CodeIntelligence backed by the codebase-memory-mcp server
(https://github.com/DeusData/codebase-memory-mcp).

That server indexes a repository into a persistent knowledge graph (tree-sitter + a hybrid
LSP pass for C/C++) and serves it over MCP stdio. This backend spawns it, indexes the
project, and answers CodeIntelligence calls through its `search_graph`, `get_code_snippet`
and `trace_path` tools.

Two things differ from the cpplib backend and are worth knowing:
  - The index is re-run lazily (before the next query) after source changes, rather than
    eagerly re-parsing in-process.
  - Symbol line ranges are only as good as what `search_graph` returns; when a row carries
    no line info, fix_code's file:line -> symbol mapping finds nothing for it and falls back
    to its LLM failure analysis, exactly as it does when a diagnostic has no usable location.

The tool response shapes are parsed defensively (several plausible key spellings per field)
because they are only documented loosely upstream; the row-level parsing is confined to
`_first`/`_rows`/`_row_*`, `_to_symbol` and `get_code` so a shape change has few places to land.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Iterable

from cppagent.intel.base import CodeSnippet, SymbolInfo, SymbolKindFilter
from cppagent.intel.mcp_client import McpError, McpStdioClient

log = logging.getLogger(__name__)

DEFAULT_COMMAND = ["codebase-memory-mcp"]

_FUNCTION_LABELS = {"function", "method"}
_CLASS_LABELS = {"class", "struct"}
_PAGE_SIZE = 200
_MAX_SYMBOLS = 5000


def _first(row: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if row.get(key) is not None:
            return row[key]
    return None


def _as_int(value: Any) -> int | None:
    return value if isinstance(value, int) else None


def _rows(payload: Any, *keys: str) -> list[dict[str, Any]]:
    """The list of dict rows under the first present key of `keys` (or the payload itself
    when it is already a list)."""
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        for key in keys:
            value = payload.get(key)
            if isinstance(value, list):
                return [r for r in value if isinstance(r, dict)]
    return []


def _row_label(row: dict[str, Any]) -> str:
    return str(_first(row, "label", "type", "kind") or "").lower()


def _row_qualified_name(row: dict[str, Any]) -> str:
    return str(_first(row, "qualified_name", "qualifiedName", "name") or "")


def _short_name(name: str) -> str:
    return name.split("::")[-1]


def _project_name_candidates(root_dir: str) -> set[str]:
    root = os.path.realpath(root_dir).rstrip("/")
    slug = re.sub(r"[^A-Za-z0-9]+", "-", root).strip("-")
    return {slug, root.strip("/").replace("/", "-"), os.path.basename(root)}


class CodebaseMemoryIntelligence:
    backend_name = "codebase-memory"

    def __init__(
        self,
        root_dir: str,
        *,
        command: list[str] | None = None,
        project: str | None = None,
        client: McpStdioClient | None = None,
        timeout: float = 600.0,
    ):
        """`project` overrides the graph project name, which is otherwise discovered from
        `index_repository`'s response / `list_projects`. `timeout` bounds each MCP call and
        is generous because the first index of a large repo is the slow one. `client` lets
        a caller inject an already-connected client (used by tests)."""
        self.root_dir = os.path.realpath(root_dir)
        self._command = command or DEFAULT_COMMAND
        self._project = project
        self._client = client
        self._timeout = timeout
        self._dirty = True
        self._symbol_cache: dict[str, list[SymbolInfo]] = {}

    # --- connection / indexing ---------------------------------------------

    def _ensure_ready(self) -> McpStdioClient:
        if self._client is None:
            self._client = McpStdioClient(self._command, timeout=self._timeout)
        if self._dirty:
            self._index()
            self._dirty = False
            self._symbol_cache.clear()
        return self._client

    def _index(self) -> None:
        assert self._client is not None
        payload = self._client.call_tool("index_repository", {"repo_path": self.root_dir})
        if isinstance(payload, dict):
            if payload.get("status") == "degraded":
                log.warning("codebase-memory index of %s is degraded: %s", self.root_dir, payload)
            if self._project is None and isinstance(payload.get("project"), str):
                self._project = payload["project"]
        if self._project is None:
            self._project = self._discover_project()

    def _discover_project(self) -> str:
        assert self._client is not None
        names = [
            str(p["name"])
            for p in _rows(self._client.call_tool("list_projects", {}), "projects")
            if p.get("name")
        ]
        candidates = _project_name_candidates(self.root_dir)
        for name in names:
            if name in candidates:
                return name
        for name in names:  # e.g. the server prefixes/suffixes its own disambiguator
            if any(c and (name.endswith(c) or c.endswith(name)) for c in candidates):
                return name
        raise McpError(
            f"could not determine codebase-memory project name for {self.root_dir!r} "
            f"(list_projects returned {names}); pass project=... explicitly"
        )

    def refresh(self) -> None:
        self._dirty = True
        self._symbol_cache.clear()  # otherwise cached lookups would be served without re-indexing

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
            self._dirty = True

    # --- queries -------------------------------------------------------------

    def _search(self, *, name_pattern: str, label: str | None = None, offset: int = 0, limit: int = _PAGE_SIZE) -> Any:
        client = self._ensure_ready()
        args: dict[str, Any] = {
            "project": self._project,
            "name_pattern": name_pattern,
            "offset": offset,
            "limit": limit,
            "format": "json",
        }
        if label:
            args["label"] = label
        return client.call_tool("search_graph", args)

    def _to_symbol(self, row: dict[str, Any]) -> SymbolInfo | None:
        label = _row_label(row)
        if label not in _FUNCTION_LABELS | _CLASS_LABELS:
            return None
        qualified = _row_qualified_name(row)
        file_path = _first(row, "file", "file_path", "path")
        if isinstance(file_path, str) and os.path.isabs(file_path):
            file_path = os.path.relpath(file_path, self.root_dir)
        return SymbolInfo(
            name=str(row.get("name") or qualified),
            kind=label,
            file_path=file_path if isinstance(file_path, str) else None,
            line_start=_as_int(_first(row, "start_line", "line_start", "line")),
            line_end=_as_int(_first(row, "end_line", "line_end")),
            handle=qualified or None,
        )

    def _find(self, name: str) -> list[SymbolInfo]:
        """All matching project symbols for `name`, best first: classes before functions
        (a constructor shares its class's name), then scope-consistent matches."""
        if name in self._symbol_cache:
            return self._symbol_cache[name]
        payload = self._search(name_pattern=f"^{re.escape(_short_name(name))}$")
        symbols = [s for s in (self._to_symbol(r) for r in _rows(payload, "structural", "results", "nodes")) if s]
        scope_parts = name.split("::")[:-1]
        if scope_parts:
            dotted = ".".join(scope_parts)
            scoped = [s for s in symbols if s.handle and dotted in s.handle]
            symbols = scoped or symbols
        symbols.sort(key=lambda s: 0 if s.kind in _CLASS_LABELS else 1)
        self._symbol_cache[name] = symbols
        return symbols

    def get_symbol(self, name: str) -> SymbolInfo | None:
        found = self._find(name)
        return found[0] if found else None

    def get_code(self, name: str, kind: SymbolKindFilter | None = None) -> CodeSnippet | None:
        wanted = {"function": _FUNCTION_LABELS, "class": _CLASS_LABELS}.get(kind or "", _FUNCTION_LABELS | _CLASS_LABELS)
        symbol = next((s for s in self._find(name) if s.kind in wanted), None)
        if symbol is None or not symbol.handle:
            return None

        client = self._ensure_ready()
        payload = client.call_tool("get_code_snippet", {"qualified_name": symbol.handle})
        source = payload if isinstance(payload, str) else (_first(payload, "source", "code", "snippet") if isinstance(payload, dict) else None)
        if not isinstance(source, str) or not source.strip():
            return None
        line_start = _as_int(_first(payload, "start_line", "line_start")) if isinstance(payload, dict) else None
        file_path = _first(payload, "file", "file_path", "path") if isinstance(payload, dict) else None
        if isinstance(file_path, str) and os.path.isabs(file_path):
            file_path = os.path.relpath(file_path, self.root_dir)

        return CodeSnippet(
            name=symbol.name,
            kind=symbol.kind,
            source_text=source,
            source_file=file_path if isinstance(file_path, str) else symbol.file_path,
            line_start=line_start if line_start is not None else symbol.line_start,
            dependencies=self._callees(symbol) if symbol.kind in _FUNCTION_LABELS else [],
        )

    def _callees(self, symbol: SymbolInfo) -> list[str]:
        client = self._ensure_ready()
        try:
            payload = client.call_tool(
                "trace_path",
                {"project": self._project, "function_name": symbol.name, "direction": "outbound", "depth": 1},
            )
        except McpError:
            return []  # dependency hints are best-effort; the snippet itself is still useful
        names: list[str] = []
        for path in _rows(payload, "paths"):
            for node in _rows(path, "nodes"):
                node_name = node.get("name")
                if isinstance(node_name, str) and node_name != symbol.name and node_name not in names:
                    names.append(node_name)
        return names

    def list_symbols(self) -> list[SymbolInfo]:
        out: list[SymbolInfo] = []
        for label in ("Function", "Method", "Class", "Struct"):
            offset = 0
            while len(out) < _MAX_SYMBOLS:
                payload = self._search(name_pattern=".*", label=label, offset=offset, limit=_PAGE_SIZE)
                rows = _rows(payload, "structural", "results", "nodes")
                out.extend(s for s in (self._to_symbol(r) for r in rows) if s)
                if not rows or not (isinstance(payload, dict) and payload.get("has_more")):
                    break
                offset += len(rows)
        return out

    def resolve_symbols(self, names: Iterable[str]) -> list[SymbolInfo]:
        out: list[SymbolInfo] = []
        seen: set[str] = set()
        for name in names:
            if name in seen:
                continue
            seen.add(name)
            sym = self.get_symbol(name)
            if sym is not None:
                out.append(sym)
        return out
