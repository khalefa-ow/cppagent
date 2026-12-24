"""ContextSelector — the LLM-assisted fallback used only when ContextCollector's cheap,
non-LLM direct lookup (task.inputs / description keyword extraction) finds nothing.

It is only ever shown symbol NAMES (from CodeIntelligence.list_symbols), never source
bodies — this is what keeps "never send the whole repo" true even when an LLM is involved
in deciding what belongs in context. Lives in modules/ (above project/) rather than being
wired directly into ContextCollector.collect(), to avoid project/context.py depending
upward on an LLM module; callers opt into the fallback explicitly via
enrich_context_if_empty().
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from cppagent.llm.models import Role
from cppagent.llm.signatures import Module, Prediction

if TYPE_CHECKING:
    from cppagent.project.context import CollectedContext
    from cppagent.state import ExecutionState
    from cppagent.task import Task


class ContextSelection(BaseModel):
    symbol_names: list[str] = Field(default_factory=list)
    rationale: str = ""


class ContextSelector(Module):
    def forward(self, task: "Task", available_symbol_names: list[str], state: "ExecutionState") -> Prediction:
        messages = [
            {
                "role": "system",
                "content": "You select which project symbols (by name only) are relevant context for a "
                "task. You are shown names only, never source code. Pick the smallest useful set.",
            },
            {
                "role": "user",
                "content": f"Task: {task.description}\n\nAvailable symbol names:\n"
                + "\n".join(available_symbol_names),
            },
        ]
        return self._complete(messages, ContextSelection, task, state, role="context")


def select_context_via_llm(task: "Task", state: "ExecutionState", limit: int = 6) -> list:
    from cppagent.intel.base import materialize
    from cppagent.project.context import CodePieceRef

    from cppagent.project.build_sources import is_unbuilt, unbuilt_sources

    intel = state.project.code_intel
    root = state.project.root_dir
    unbuilt = unbuilt_sources(root)
    all_symbols = [s for s in intel.list_symbols() if not is_unbuilt(s.file_path, unbuilt, root)]
    available = sorted({s.name for s in all_symbols})
    if not available:
        return []

    selector = ContextSelector(lm=state.model_registry.get(Role.CONTEXT))
    prediction = selector.forward(task, available, state)
    chosen_names = set(prediction.output.symbol_names)
    symbols = [s for s in all_symbols if s.name in chosen_names]
    return [CodePieceRef.from_snippet(sn) for sn in materialize(intel, symbols, limit)]


def enrich_context_if_empty(task: "Task", state: "ExecutionState", context: "CollectedContext") -> "CollectedContext":
    """Opt-in enrichment: if direct lookup found no code, and a model is registered for the
    "context" role (or a default), ask the LLM to pick relevant symbols by name."""
    if context.code_pieces or state.model_registry is None:
        return context
    try:
        pieces = select_context_via_llm(task, state)
    except KeyError:
        return context  # no "context"/"default" model registered — direct-lookup result stands
    if pieces:
        context.code_pieces = pieces
    return context
