"""The original code-understanding path, behind the CodeIntelligence interface.

A thin translation layer: all real logic (and the empirically-discovered cpplib quirks)
lives in project/cpplib_adapter.py. Reads `project.codebase` on every call rather than
caching it, because CPPProject.reindex() replaces the CPPCodebase object after patches.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cppagent.intel.base import CodeSnippet, SymbolInfo, SymbolKindFilter
from cppagent.project.cpplib_adapter import (
    code_piece_to_source,
    resolve_dependency_names,
    to_relative_path,
)

if TYPE_CHECKING:
    from cppagent.project.cpp_project import CPPProject


class CpplibIntelligence:
    backend_name = "cpplib"

    def __init__(self, project: "CPPProject"):
        self._project = project

    def _symbol_info(self, sym: Any) -> SymbolInfo:
        return SymbolInfo(
            name=sym.full_name,
            kind=sym.kind,
            file_path=to_relative_path(self._project.root_dir, sym.file_path),
            line_start=sym.line_start,
            line_end=sym.line_end,
            scope=sym.scope,
        )

    def get_symbol(self, name: str) -> SymbolInfo | None:
        sym = self._project.get_symbol(name)
        return None if sym is None else self._symbol_info(sym)

    def get_code(self, name: str, kind: SymbolKindFilter | None = None) -> CodeSnippet | None:
        piece = None
        if kind in (None, "class"):
            piece = self._project.extract_class(name)
        if piece is None and kind in (None, "function"):
            piece = self._project.extract_function(name)
        if piece is None:
            return None
        return CodeSnippet(
            name=piece.name,
            kind=piece.kind,
            source_text=code_piece_to_source(piece),
            source_file=to_relative_path(self._project.root_dir, piece.source_file),
            line_start=getattr(piece, "line_start", None),
            dependencies=sorted(piece.get_dependencies()),
        )

    def list_symbols(self) -> list[SymbolInfo]:
        return [self._symbol_info(s) for s in [*self._project.get_all_functions(), *self._project.get_all_classes()]]

    def resolve_symbols(self, names: list[str]) -> list[SymbolInfo]:
        return [self._symbol_info(s) for s in resolve_dependency_names(self._project.codebase, names)]

    def refresh(self) -> None:
        pass  # CPPProject.reindex() already rebuilt the codebase this reads from

    def close(self) -> None:
        pass
