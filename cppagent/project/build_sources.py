"""Which C++ source files the CMake build does not compile.

A project can hold stale sources: a fix that rewrites the program into a new file and points
CMakeLists.txt at it leaves the old files behind. Their symbols (often with the same names as
the live ones) then look as relevant as the real code, so context selection and failure
analysis hand the model dead code, and a "fix" written there changes nothing yet passes
validation. unbuilt_sources finds them so callers can leave them out.

It is a heuristic over the CMakeLists.txt text, deliberately conservative: a source counts as
built when its path relative to some CMakeLists.txt's folder appears in that file, and when a
CMakeLists.txt uses file(GLOB...) or aux_source_directory (which this cannot evaluate), or there
is none, nothing is reported as unbuilt. Headers are never reported (they are included, not
listed).
"""

from __future__ import annotations

import re
from pathlib import Path

SOURCE_SUFFIXES = {".cpp", ".cc", ".cxx", ".c++", ".c"}
_SKIP_DIRS = {"build", "CMakeFiles", "_deps", "node_modules"}
_UNEVALUABLE = re.compile(r"\bfile\s*\(\s*GLOB|\baux_source_directory\b", re.IGNORECASE)


def _skipped(rel: Path) -> bool:
    return any(part in _SKIP_DIRS or part.startswith(".") or part.startswith("cmake-build") for part in rel.parts[:-1])


def unbuilt_sources(root_dir: str | Path) -> set[str]:
    """Root-relative POSIX paths of the C++ sources no CMakeLists.txt names; empty when unsure
    or on any error (a failure here must never hide real code)."""
    try:
        root = Path(root_dir)
        lists = [p for p in root.rglob("CMakeLists.txt") if not _skipped(p.relative_to(root))]
        if not lists:
            return set()
        texts = {p.parent: p.read_text(errors="replace") for p in lists}
        if any(_UNEVALUABLE.search(t) for t in texts.values()):
            return set()
        unbuilt: set[str] = set()
        for src in root.rglob("*"):
            if src.suffix.lower() not in SOURCE_SUFFIXES or not src.is_file():
                continue
            rel = src.relative_to(root)
            if _skipped(rel):
                continue
            if not any(_names(text, src.relative_to(folder).as_posix())
                       for folder, text in texts.items() if folder == src.parent or folder in src.parents):
                unbuilt.add(rel.as_posix())
        return unbuilt
    except Exception as exc:  # unreadable files, odd symlinks: report and assume everything is built
        print(f"build_sources: could not work out the unbuilt sources ({type(exc).__name__}: {exc})")
        return set()


def _names(text: str, rel: str) -> bool:
    """Whether CMake text names the path `rel` as a whole token (so "main.cpp" does not match
    inside "src/main.cpp", but does after ./). A path that starts with a variable counts when
    it ends in the file's name: the variable's value is unknown here (${PROJECT_SOURCE_DIR},
    ${SRC_DIR}, ...), and a live file must never be reported as unbuilt."""
    plain = r"(?<![\w.\-/])(?:\./)?" + re.escape(rel)
    through_variable = r"\$\{[^}\s]+\}/(?:[\w.\-]+/)*" + re.escape(rel.rsplit("/", 1)[-1])
    return re.search(f"(?:{plain}|{through_variable})" + r"(?![\w.\-])", text) is not None


def is_unbuilt(file_path: str | None, unbuilt: set[str], root_dir: str | Path) -> bool:
    """Whether a symbol's file (root-relative or absolute) is one of `unbuilt`."""
    if not file_path or not unbuilt:
        return False
    try:
        p = Path(file_path)
        rel = p.resolve().relative_to(Path(root_dir).resolve()).as_posix() if p.is_absolute() else p.as_posix()
    except (ValueError, OSError):
        return False
    return rel.removeprefix("./") in unbuilt
