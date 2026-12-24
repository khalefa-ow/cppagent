"""Structured compile results.

cpplib's CPPCodebase.validate() returns only (success: bool, message: str) — there is no
structured diagnostics list anywhere in cpplib. parse_compile_errors below is what turns
that raw text into CompileError entries ourselves.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field


class CompileError(BaseModel):
    file: str | None = None
    line: int | None = None
    column: int | None = None
    message: str
    raw: str
    """The original matched (or unmatched-but-captured) diagnostic line, for debugging."""


class CompileResult(BaseModel):
    success: bool
    stdout: str = ""
    stderr: str = ""
    errors: list[CompileError] = Field(default_factory=list)


# GCC/Clang both emit "file:line:col: error: message" — this is the strict, structured case.
_STRICT_ERROR_RE = re.compile(
    r"^(?P<file>[^\n:]+):(?P<line>\d+):(?P<col>\d+):\s*error:\s*(?P<message>.+)$",
    re.MULTILINE,
)
# Loose fallback: any line mentioning "error:" that the strict pattern didn't already claim
# (e.g. linker errors, CMake configuration errors) — captured rather than silently dropped.
_LOOSE_ERROR_RE = re.compile(r"^.*\berror:?\s.*$", re.MULTILINE | re.IGNORECASE)


def parse_compile_errors(stdout: str, stderr: str) -> list[CompileError]:
    text = f"{stdout}\n{stderr}" if stdout else stderr
    errors: list[CompileError] = []
    claimed_lines: set[str] = set()

    for m in _STRICT_ERROR_RE.finditer(text):
        raw_line = m.group(0)
        claimed_lines.add(raw_line)
        errors.append(
            CompileError(
                file=m.group("file"),
                line=int(m.group("line")),
                column=int(m.group("col")),
                message=m.group("message").strip(),
                raw=raw_line,
            )
        )

    for m in _LOOSE_ERROR_RE.finditer(text):
        raw_line = m.group(0).strip()
        if raw_line in claimed_lines or not raw_line:
            continue
        claimed_lines.add(raw_line)
        errors.append(CompileError(file=None, line=None, column=None, message=raw_line, raw=raw_line))

    return errors


def format_compile_errors(errors: list[CompileError], *, max_errors: int = 8) -> str:
    """Renders CompileError entries as human/LLM-readable "file:line:col: message" lines
    (falling back to the raw captured line when file/line is unknown), capped at
    max_errors so a codebase-wide error storm doesn't dominate a repair prompt. This is
    what ValidationResult.detail and repair-task diagnostics should be built from instead
    of a bare error count — see validation/harness.py::_dispatch."""
    if not errors:
        return ""
    lines = []
    for e in errors[:max_errors]:
        if e.file is not None and e.line is not None:
            location = f"{e.file}:{e.line}" + (f":{e.column}" if e.column is not None else "")
            lines.append(f"{location}: {e.message}")
        else:
            lines.append(e.raw)
    if len(errors) > max_errors:
        lines.append(f"... and {len(errors) - max_errors} more error(s)")
    return "\n".join(lines)


def build_compile_result(success: bool, message: str, validator) -> CompileResult:
    """Combines cpplib's raw (bool, message) validate() return with whatever
    stdout/stderr the underlying CMakeValidator captured, into a structured CompileResult.

    `validator` is the CPPCodebase's own `.validator` (a CMakeValidator) — its
    get_build_output()/get_build_errors() are used as best-effort supplementary stdout;
    `message` (cpplib's own formatted failure string) remains the primary diagnostic text,
    since some early-return failure paths in CMakeValidator (missing CMakeLists.txt, etc.)
    never populate last_output/last_error at all.
    """
    stdout = ""
    stderr = message
    try:
        stdout = validator.get_build_output() or ""
        captured_stderr = validator.get_build_errors() or ""
        if captured_stderr:
            stderr = captured_stderr
    except AttributeError:
        pass

    errors = [] if success else parse_compile_errors(stdout, stderr or message)
    return CompileResult(success=success, stdout=stdout, stderr=stderr, errors=errors)
