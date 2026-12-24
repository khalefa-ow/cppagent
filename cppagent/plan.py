"""Plan and SubtaskSpec — the planner's structured output.

A Plan either marks its task a leaf (executed directly, usually via a single tool call)
or decomposes it into subtasks. Subtasks are specified with a `local_key` (an id that is
only meaningful within this Plan, used for `depends_on` references) — the runtime, not the
planner, assigns real hierarchical Task ids to them (see runtime/runner.py::_instantiate_child).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from cppagent.task import TaskType
from cppagent.validation.harness import ValidationSpec


class SubtaskSpec(BaseModel):
    local_key: str
    type: TaskType = TaskType.GENERIC
    description: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    expected_output: str | None = None
    validation: list[ValidationSpec] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    """local_keys of subtasks in the same Plan that must complete first."""
    allowed_tools: list[str] | None = None
    """Must be a subset of the parent task's allowed_tools — enforced by validate_plan,
    never widened during decomposition."""


class Plan(BaseModel):
    task_id: str
    is_leaf: bool
    direct_tool: str | None = None
    """Set when is_leaf and the task resolves to a single tool call."""
    direct_tool_args: dict[str, Any] = Field(default_factory=dict)
    subtasks: list[SubtaskSpec] = Field(default_factory=list)
    """Empty when is_leaf is True."""
    skip_plan_check: bool = Field(
        default=False,
        description="Set true for a leaf plan with a direct_tool that is simple and certain enough to run as is, "
        "without the plan being checked first.",
    )
    """The planner's claim that planning and executing is enough: a leaf plan with a direct_tool
    skips validate_plan and its corrective retry (a bad tool name, permission or argument
    then fails the leaf when it runs — the registry still enforces them). Ignored for
    decomposed plans, whose allowed_tools narrowing and dependency graph only validate_plan checks."""
    rationale: str | None = None
    """The planner's stated reasoning. Kept for trace/debugging only — never parsed for control flow."""
