"""Composes the final LLM chat messages from a PromptSelection + Task + CollectedContext.

Budget allocation is priority-ordered rather than a blind tail-cut: when the assembled
user message would exceed max_chars, lower-priority sections (previous results, then
unmaterialized dependency names, then relevant code, then known symbols) are trimmed or
dropped first, so diagnostics and the task description — the most decision-relevant
content, especially for a fix_code call — survive intact whenever possible.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cppagent.project.context import CollectedContext
    from cppagent.prompts.selector import PromptSelection
    from cppagent.task import Task

# Lower number = protected more (trimmed/dropped last).
_PRIORITY_TASK = 0
_PRIORITY_DIAGNOSTICS = 1
_PRIORITY_SYMBOLS = 2
_PRIORITY_CODE = 3
_PRIORITY_DEPENDENCIES = 4
_PRIORITY_PREVIOUS_RESULTS = 5

_SEPARATOR = "\n\n"
_TRUNCATION_MARKER = "\n... [truncated]"

MAX_USER_CHARS = 40_000
"""Budget for the composed user message (about 10K tokens). It used to be 12_000, which a
multi-paragraph task spec plus one source file already overflowed, so the code the model
had to change was cut."""


def _allocate_budget(sections: list[tuple[int, str]], max_chars: int) -> str:
    """Joins (priority, rendered_text) sections within max_chars. If the naive join
    already fits, returns it unchanged (fast path). Otherwise walks sections in priority
    order, keeping each whole while budget remains; the first section that doesn't fully
    fit is truncated to what's left (with a marker) and everything after it (lower
    priority) is dropped entirely. Sections are re-joined in their original list order,
    not priority order — priority only decides what survives, not layout."""
    texts = [text for _, text in sections]
    naive = _SEPARATOR.join(texts)
    if len(naive) <= max_chars:
        return naive

    order = sorted(range(len(sections)), key=lambda i: sections[i][0])
    kept: dict[int, str] = {}
    remaining = max_chars

    for idx in order:
        text = sections[idx][1]
        sep_cost = len(_SEPARATOR) if kept else 0
        budget = remaining - sep_cost
        if budget <= 0:
            break
        if len(text) <= budget:
            kept[idx] = text
            remaining -= len(text) + sep_cost
        elif budget > len(_TRUNCATION_MARKER) + 50:
            kept[idx] = text[: budget - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER
            remaining = 0
            break
        else:
            break

    return _SEPARATOR.join(kept[i] for i in sorted(kept))


def compose(
    selection: "PromptSelection", context: "CollectedContext", task: "Task", *, max_chars: int = MAX_USER_CHARS
) -> list[dict[str, str]]:
    system = "\n\n".join([selection.main_prompt, *selection.additional_prompts])

    task_parts = [f"Task: {task.description}"]
    if task.expected_output:
        task_parts.append(f"Expected output: {task.expected_output}")
    if task.inputs:
        task_parts.append("Inputs: " + json.dumps(task.inputs, sort_keys=True, default=str))

    sections: list[tuple[int, str]] = [(_PRIORITY_TASK, "\n\n".join(task_parts))]

    if context.symbols:
        sections.append(
            (
                _PRIORITY_SYMBOLS,
                "Known symbols:\n" + "\n".join(f"- {s.kind} {s.name} ({s.file_path or '?'})" for s in context.symbols),
            )
        )
    if context.code_pieces:
        pieces_text = "\n\n".join(
            f"// ===== {p.source_file} (COMPLETE FILE, exactly as on disk) =====\n{p.source_text}"
            if p.kind == "file"
            else f"// {p.source_file or p.name}\n{p.source_text}"
            for p in context.code_pieces
        )
        sections.append((_PRIORITY_CODE, "Relevant existing code:\n" + pieces_text))
    if context.dependencies:
        sections.append(
            (_PRIORITY_DEPENDENCIES, "Other referenced (not materialized) symbols: " + ", ".join(context.dependencies))
        )
    if context.previous_results:
        prev_text = "\n".join(
            f"- [{r.task_id}] {r.description} -> {'OK' if r.success else 'FAILED'}: {r.summary}"
            for r in context.previous_results
        )
        sections.append((_PRIORITY_PREVIOUS_RESULTS, "Relevant previous results:\n" + prev_text))
    if context.diagnostics:
        sections.append((_PRIORITY_DIAGNOSTICS, "Diagnostics/feedback:\n" + "\n".join(context.diagnostics)))

    user = _allocate_budget(sections, max_chars)

    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
