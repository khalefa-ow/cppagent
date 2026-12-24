"""Pure text-excerpting primitives — the "push down" mechanism: given a large piece of
source code or diagnostic/output text, extract a bounded, relevant slice instead of
sending it whole or truncating blindly from one end.

Kept dependency-free (stdlib only) and I/O-free (callers resolve file reads), matching
this codebase's existing pattern of pure, independently-testable comparison/evaluation
functions (validation/compare.py::compare, validation/performance.py::evaluate_performance).
"""

from __future__ import annotations


def excerpt_around_line(text: str, line: int, *, context_lines: int = 8) -> str:
    """Bounded window of `text` centered on 1-indexed `line`, clamped to the text's actual
    bounds, with each kept line prefixed by its (1-indexed) line number so the excerpt is
    unambiguous even without the surrounding file.

    Used when no whole enclosing symbol is available for a diagnostic (header-only errors,
    compare_output mismatches with no file/line) or when the enclosing symbol's full source
    is too large to include whole — see project/context.py::ContextCollector.collect.
    """
    lines = text.splitlines()
    if not lines:
        return text

    clamped_line = max(1, min(line, len(lines)))
    start = max(0, clamped_line - 1 - context_lines)
    end = min(len(lines), clamped_line + context_lines)

    return "\n".join(f"{i + 1}: {lines[i]}" for i in range(start, end))
