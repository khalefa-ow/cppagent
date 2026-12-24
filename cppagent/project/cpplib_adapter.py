"""Adapter over cpplib's quirks, each confirmed by running cpplib on tests/fixtures/tiny_cpp_project:

1. CPPCodebase parses the whole codebase at construction; CPPProject builds it once and
   rebuilds it (reindex()) only after patches are committed.
2. CodePiece.__str__() is a label ("Function 'foo' at file.cpp:12"), not source; see
   code_piece_to_source. A function's body holds its braced block; a class's body is
   sometimes the whole self-contained "class Foo {...}" (and lacks the closing ";", which is
   left as cpplib writes it), sometimes only "{...}".
3. Dependencies are flat raw name strings; resolve_dependency_names keeps those that resolve
   (get_symbol("std::vector") is None, not an error).
4. get_all_classes()/get_symbol() are wrong for a class with out-of-line members: the scope
   resolver registers `Point::Point(...)` in a .cpp file as a global function "Point" that
   overwrites the class in the merged symbol table. extract_class/extract_function rescan
   the files by name and are reliable, so the cpplib backend tries extract_class first.
5. insert_function/insert_class are only staged; they reach disk on codebase.generate()
   (CPPProject.commit_patches).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from cpplib import CodePiece, CPPCodebase
    from cpplib.semantic.scope_resolver import Symbol

    from cppagent.project.patch import Patch


def code_piece_to_source(piece: "CodePiece") -> str:
    """Source text of a CodePiece (point 2)."""
    if piece.kind in ("function", "method") or piece.body.strip().startswith("{"):
        return f"{piece.signature} {piece.body}"
    return piece.body


def resolve_dependency_names(codebase: "CPPCodebase", names: Iterable[str]) -> list["Symbol"]:
    """The Symbols the names resolve to in this codebase; STL/external names drop out."""
    return [sym for name in dict.fromkeys(names) if (sym := codebase.get_symbol(name)) is not None]


def to_relative_path(root_dir: str, path: str | None) -> str | None:
    """cpplib returns paths prefixed with the root_dir it was given; the framework uses
    root-relative ones (a model echoing a prefixed path as Patch.file_path would double it)."""
    return None if path is None else os.path.relpath(path, root_dir)



def stage_insert(codebase: "CPPCodebase", file_path: str, patch: "Patch") -> bool:
    """Stages an insert_function/insert_class Patch; CPPProject.commit_patches generates (point 5)."""
    from cpplib.pieces.code_piece import CodePiece

    name = patch.symbol_name or ""
    if patch.strategy == "insert_function":
        # cpplib writes f"{signature} {body}", so split at the first brace
        brace = patch.diff.find("{")
        signature, body = (patch.diff.strip(), "") if brace == -1 else (patch.diff[:brace].strip(), patch.diff[brace:].strip())
        return codebase.insert_function(file_path, CodePiece(name=name, kind="function", signature=signature, body=body))
    if patch.strategy == "insert_class":
        # a body not starting with "{" is written alone: a whole class definition fits that
        return codebase.insert_class(file_path, CodePiece(name=name, kind="class", signature="", body=patch.diff))
    raise ValueError(f"stage_insert called with non-insert strategy: {patch.strategy!r}")
