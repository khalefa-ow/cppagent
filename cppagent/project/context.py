"""CollectedContext: the bounded project context handed to an LLM call (plain dataclasses,
built per task; to_cache_repr() gives the stable form cache keys hash)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cppagent.intel.base import materialize
from cppagent.project.build_sources import is_unbuilt, unbuilt_sources
from cppagent.project.excerpt import excerpt_around_line

if TYPE_CHECKING:
    from cppagent.intel.base import CodeSnippet, SymbolInfo
    from cppagent.project.cpp_project import CPPProject
    from cppagent.state import ExecutionState
    from cppagent.task import Task


@dataclass(slots=True)
class SymbolRef:
    """A project symbol's name, kind and location; no source."""

    name: str
    kind: str
    file_path: str | None = None
    line_start: int | None = None
    line_end: int | None = None

    @classmethod
    def from_symbol(cls, sym: "SymbolInfo") -> "SymbolRef":
        return cls(name=sym.name, kind=sym.kind, file_path=sym.file_path, line_start=sym.line_start, line_end=sym.line_end)


@dataclass(slots=True)
class CodePieceRef:
    """Materialized source for one symbol, or a whole file (kind "file")."""

    name: str
    kind: str
    source_text: str
    source_file: str | None = None

    @classmethod
    def from_snippet(cls, snippet: "CodeSnippet") -> "CodePieceRef":
        return cls(name=snippet.name, kind=snippet.kind, source_text=snippet.source_text, source_file=snippet.source_file)


@dataclass(slots=True)
class TaskResultSummary:
    """A sibling task's result, condensed."""

    task_id: str
    description: str
    success: bool
    summary: str


@dataclass(slots=True)
class CollectedContext:
    symbols: list[SymbolRef] = field(default_factory=list)
    code_pieces: list[CodePieceRef] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    """Dependency names resolved but not materialized into code_pieces (over budget)."""
    previous_results: list[TaskResultSummary] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)

    def to_cache_repr(self) -> dict[str, Any]:
        """Sorted, so cache keys do not churn on incidental ordering."""
        return {
            "symbols": sorted(s.name for s in self.symbols),
            "code_pieces": sorted((p.name, p.source_text) for p in self.code_pieces),
            "dependencies": sorted(self.dependencies),
            "previous_results": sorted((r.task_id, r.success, r.summary) for r in self.previous_results),
            "diagnostics": sorted(self.diagnostics),
        }


_QUALIFIED_NAME_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+\b")
_BACKTICK_NAME_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_:]*)`")
_EXPLICIT_INPUT_KEYS = ("symbol_name", "symbol", "target", "target_function", "target_class")
_MAX_SUMMARY_CHARS = 500
_LARGE_PIECE_EXCERPT_THRESHOLD = 2000
"""A bigger piece is cut down to an excerpt around its diagnostic line, when one is known."""
_SOURCE_SUFFIXES = {".cpp", ".cc", ".cxx", ".c++", ".c", ".h", ".hpp", ".hxx", ".hh"}

WHOLE_FILE_CONTEXT_CHARS = 24_000
"""When the files behind a task's code pieces (plus CMakeLists.txt) fit in this many chars,
they are shown whole instead of symbol fragments (see with_whole_files)."""


def _extract_explicit_names(task: "Task") -> list[str]:
    """Symbol names without an LLM: explicit input keys, inputs["symbols"], and qualified or
    backtick-quoted names in the description."""
    names = [v for k in _EXPLICIT_INPUT_KEYS if isinstance(v := task.inputs.get(k), str)]
    symbols = task.inputs.get("symbols")
    names += [n for n in symbols if isinstance(n, str)] if isinstance(symbols, list) else []
    names += _QUALIFIED_NAME_RE.findall(task.description) + _BACKTICK_NAME_RE.findall(task.description)
    return list(dict.fromkeys(names))


def summarize_output(output: Any) -> str:
    """A task output cut to _MAX_SUMMARY_CHARS."""
    text = "" if output is None else str(output)
    return text if len(text) <= _MAX_SUMMARY_CHARS else text[: _MAX_SUMMARY_CHARS - 3] + "..."


def project_files(root, unbuilt: set[str]) -> list[str]:
    """Root-relative paths of the project's own C++ files, without the build tree, hidden
    folders and sources CMake does not compile."""
    root = Path(root)
    found: list[str] = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.suffix.lower() not in _SOURCE_SUFFIXES or not path.is_file():
            continue
        if any(p.startswith((".", "cmake-build")) or p in ("build", "CMakeFiles", "_deps") for p in rel.parts[:-1]):
            continue
        if rel.as_posix() not in unbuilt:
            found.append(rel.as_posix())
    return found


def task_named_files(task, root) -> list[str]:
    """Project files the task's program and failure name: the words of inputs["command"] (e.g.
    setup.py) and traceback / file:line paths in its diagnostics. Code intelligence indexes
    only C++, so without these a script would be fixed by a model that never saw it."""
    names: list[str] = []
    try:
        root = Path(root).resolve()
        words = [str(w) for w in (task.inputs.get("command") or [])]
        diagnostics = str((task.metadata or {}).get("diagnostics", ""))
        words += re.findall(r'File "([^"]+)", line \d+', diagnostics)
        words += re.findall(r"([^\s:()\"']+\.(?:py|sh|cpp|cc|cxx|h|hpp|hxx)):\d+", diagnostics)
        for word in words:
            try:
                rel = (root / word).resolve().relative_to(root).as_posix()
            except ValueError:  # outside the project (an interpreter, a library)
                continue
            if rel not in names and (root / rel).is_file() and not rel.startswith((".", "build/")):
                names.append(rel)
    except (OSError, AttributeError, TypeError) as exc:  # a hint only: never fail the fix over it
        print(f"context: could not find the task's own files ({type(exc).__name__}: {exc})")
    return names


def with_whole_files(ctx: CollectedContext, project: "CPPProject", max_chars: int = WHOLE_FILE_CONTEXT_CHARS, extra_files: list[str] | None = None) -> CollectedContext:
    """`ctx` with its symbol fragments replaced by the complete files they come from (plus the
    root CMakeLists.txt) when that fits in `max_chars`, else `ctx` unchanged. A model editing
    code it saw only in fragments guesses diff context; a whole small file gives it exact
    text. `extra_files` (see task_named_files) come first and are kept over the others."""
    try:
        root = Path(project.root_dir).resolve()
        unbuilt = unbuilt_sources(root)

        def rel_of(piece: CodePieceRef) -> str | None:
            if piece.kind == "file" or not piece.source_file:
                return None
            path = Path(piece.source_file)
            return (path.resolve().relative_to(root) if path.is_absolute() else path).as_posix()

        files = [f for f in (extra_files or []) if (root / f).is_file()]
        for piece in ctx.code_pieces:
            rel = rel_of(piece)
            if rel and rel not in files and not is_unbuilt(rel, unbuilt, root) and (root / rel).is_file():
                files.append(rel)
        if not files and not ctx.code_pieces:  # nothing found for the task: show a small project whole
            files = project_files(root, unbuilt)
        if not files:
            return ctx
        texts = {rel: (root / rel).read_text(errors="replace") for rel in files}
        size = lambda: sum(len(t) for t in texts.values())  # noqa: E731
        if (root / "CMakeLists.txt").is_file() and "CMakeLists.txt" not in texts:
            texts["CMakeLists.txt"] = (root / "CMakeLists.txt").read_text(errors="replace")
        if size() > max_chars:
            texts.pop("CMakeLists.txt", None)
        extras = [f for f in (extra_files or []) if f in texts]
        if size() > max_chars and extras:
            texts = {f: texts[f] for f in extras}
        if size() > max_chars:
            return ctx
        # a fragment goes when its file is shown whole, or is not built at all
        kept = [p for p in ctx.code_pieces if not ((rel := rel_of(p)) and (rel in texts or is_unbuilt(rel, unbuilt, root)))]
    except (OSError, ValueError) as exc:  # unreadable or outside the project: keep the fragments
        print(f"context: could not show whole files ({type(exc).__name__}: {exc})")
        return ctx
    whole = [CodePieceRef(name=rel, kind="file", source_text=text, source_file=rel) for rel, text in texts.items()]
    covered = {p.name for p in ctx.code_pieces}
    return CollectedContext(
        symbols=ctx.symbols,
        code_pieces=kept + whole,
        dependencies=[d for d in ctx.dependencies if d not in covered],
        previous_results=ctx.previous_results,
        diagnostics=ctx.diagnostics,
    )


class ContextCollector:
    """Builds a bounded CollectedContext from direct symbol lookups (no LLM). Callers fall
    back to ContextSelector (modules/context.py), which sees names only, when it finds nothing."""

    def __init__(self, project: "CPPProject", max_materialized_pieces: int = 6, max_context_chars: int = 12_000):
        self.project = project
        self.max_materialized_pieces = max_materialized_pieces
        self.max_context_chars = max_context_chars

    def collect(self, task: "Task", state: "ExecutionState", *, implicated_lines: dict[str, int] | None = None) -> CollectedContext:
        intel, root = self.project.code_intel, self.project.root_dir
        implicated_lines = implicated_lines or {}
        unbuilt = unbuilt_sources(root)  # stale sources must not stand in for live code of the same name

        pieces: list[CodePieceRef] = []
        dep_names: list[str] = []
        for name in _extract_explicit_names(task):
            if len(pieces) >= self.max_materialized_pieces:
                break
            snippet = intel.get_code(name)
            if snippet is None or is_unbuilt(snippet.source_file, unbuilt, root):
                continue
            piece = CodePieceRef.from_snippet(snippet)
            full = snippet.source_text
            if len(full) > _LARGE_PIECE_EXCERPT_THRESHOLD and snippet.name in implicated_lines:
                # the diagnostic line is a file line; the piece starts at the symbol's first line
                excerpt = excerpt_around_line(full, implicated_lines[snippet.name] - (snippet.line_start or 1) + 1)
                piece.source_text = f"// [excerpt around the reported line; full symbol is {len(full)} chars]\n{excerpt}"
            pieces.append(piece)
            dep_names.extend(snippet.dependencies)

        deps = [d for d in (intel.resolve_symbols(dep_names) if dep_names else []) if not is_unbuilt(d.file_path, unbuilt, root)]
        budget = max(0, self.max_materialized_pieces - len(pieces))
        materialized = [CodePieceRef.from_snippet(sn) for sn in (materialize(intel, deps, budget) if budget else [])]
        done = {p.name for p in materialized}
        ctx = CollectedContext(
            symbols=[SymbolRef.from_symbol(s) for s in deps],
            code_pieces=pieces + materialized,
            dependencies=[s.name for s in deps if s.name not in done],
            previous_results=self._previous_results(task, state),
            diagnostics=self._diagnostics(task),
        )
        return self._enforce_char_budget(ctx)

    def collect_for_planning(self, task: "Task", state: "ExecutionState") -> CollectedContext:
        """Symbol references only: the planner rarely needs bodies to decide leaf vs decompose."""
        found = (self.project.code_intel.get_symbol(name) for name in _extract_explicit_names(task))
        return CollectedContext(
            symbols=[SymbolRef.from_symbol(sym) for sym in found if sym is not None],
            previous_results=self._previous_results(task, state),
            diagnostics=self._diagnostics(task),
        )

    def _previous_results(self, task: "Task", state: "ExecutionState") -> list[TaskResultSummary]:
        return [
            TaskResultSummary(task_id=tid, description=other.description, success=result.success, summary=summarize_output(result.output))
            for tid, result in state.completed_tasks.items()
            if (other := state.task_registry.get(tid)) is not None and other.id != task.id and other.parent_id == task.parent_id
        ]

    def _diagnostics(self, task: "Task") -> list[str]:
        diag = task.metadata.get("diagnostics")
        return [] if not diag else [str(d) for d in diag] if isinstance(diag, list) else [str(diag)]

    def _enforce_char_budget(self, ctx: CollectedContext) -> CollectedContext:
        """Pieces past max_context_chars (except the first) become dependency names."""
        kept: list[CodePieceRef] = []
        running = 0
        for piece in ctx.code_pieces:
            if kept and running + len(piece.source_text) > self.max_context_chars:
                ctx.dependencies.append(piece.name)
            else:
                kept.append(piece)
                running += len(piece.source_text)
        ctx.code_pieces = kept
        return ctx
