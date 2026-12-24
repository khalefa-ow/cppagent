"""Task-based prompt selection.

Deliberately NOT a flat task_type -> prompt_id lookup: RuleBasedPromptSelector branches on
a combination of task type, repair-origin, diagnostic kind, context shape, project C++
standard, and performance requirements. It implements the PromptSelector Protocol so a
future model-assisted selector is a drop-in replacement — callers only ever depend on the
Protocol (via ExecutionState.prompt_selector), never on this rule-based class directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from cppagent.prompts.registry import PromptRegistry
from cppagent.task import TaskType

if TYPE_CHECKING:
    from cppagent.project.context import CollectedContext
    from cppagent.state import ExecutionState
    from cppagent.task import Task

PromptPurpose = Literal["plan", "execute"]


class PromptSelection(BaseModel):
    main_prompt: str
    main_prompt_id: str
    additional_prompts: list[str] = Field(default_factory=list)
    additional_prompt_ids: list[str] = Field(default_factory=list)
    rationale: str | None = None


@runtime_checkable
class PromptSelector(Protocol):
    def select(
        self, task: "Task", state: "ExecutionState", context: "CollectedContext", purpose: PromptPurpose = "execute"
    ) -> PromptSelection: ...


class RuleBasedPromptSelector:
    def __init__(self, registry: PromptRegistry):
        self.registry = registry

    def select(
        self, task: "Task", state: "ExecutionState", context: "CollectedContext", purpose: PromptPurpose = "execute"
    ) -> PromptSelection:
        signals = self._extract_signals(task, state, context)
        main_id = self._pick_main(task, signals, purpose)
        additional_ids = self._pick_additional(task, signals, purpose, main_id)
        return PromptSelection(
            main_prompt=self.registry.get(main_id).prompt,
            main_prompt_id=main_id,
            additional_prompts=[self.registry.get(pid).prompt for pid in additional_ids],
            additional_prompt_ids=additional_ids,
            rationale=f"rule-based: purpose={purpose} signals={signals}",
        )

    def _extract_signals(self, task: "Task", state: "ExecutionState", context: "CollectedContext") -> dict[str, Any]:
        is_repair = str(task.metadata.get("origin", "")).startswith("repair_of")
        cpp_standard = None
        project = getattr(state, "project", None)
        if project is not None:
            try:
                cpp_standard = project.codebase.get_cpp_standard_display()
            except Exception:
                cpp_standard = None
        return {
            "is_repair": is_repair,
            "diagnostic_kind": task.metadata.get("diagnostic_kind"),
            "has_context": bool(context.code_pieces),
            "cpp_standard": cpp_standard,
            "has_performance_target": any(v.type.value == "performance" for v in task.validation),
        }

    def _pick_main(self, task: "Task", signals: dict[str, Any], purpose: PromptPurpose) -> str:
        if purpose == "plan":
            return "planning_decompose_or_direct"
        if task.type == TaskType.GENERATE_CODE:
            return "generate_with_context" if signals["has_context"] else "generate_new_function"
        if task.type == TaskType.FIX_CODE:
            if signals["diagnostic_kind"] == "compare_mismatch":
                return "fix_output_mismatch"
            return "compiler_guided_fix"
        if task.type == TaskType.OPTIMIZE_CODE:
            return "runtime_optimization"
        return "generic_task"

    def _pick_additional(
        self, task: "Task", signals: dict[str, Any], purpose: PromptPurpose, main_id: str
    ) -> list[str]:
        candidates: list[str] = []
        if purpose == "execute":
            if signals["has_context"]:
                candidates.append("follow_existing_patterns")
            if signals["has_context"] and task.type in (TaskType.FIX_CODE, TaskType.OPTIMIZE_CODE):
                candidates.append("preserve_interfaces")
            if signals["is_repair"] and task.type == TaskType.FIX_CODE:
                candidates.append("minimal_patch")
            if signals["cpp_standard"] == "C++17":
                candidates.append("cpp17_style_guide")
            if signals["has_performance_target"]:
                candidates.append("performance_target_reminder")

        seen = {main_id}
        selected: list[str] = []
        for prompt_id in candidates:
            if prompt_id in seen or not self.registry.has(prompt_id):
                continue
            seen.add(prompt_id)
            selected.append(prompt_id)
        return selected
