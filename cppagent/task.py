"""The recursive Task model — the central unit of work in cppagent.

A Task is given to the planner, which decides whether it can execute directly (a leaf,
usually a single tool call) or must be decomposed into subtasks. Task IDs are hierarchical
dotted strings ("1", "1.2", "1.2.1", ...) assigned exclusively by the runtime — planners
and callers never mint IDs themselves, which keeps the recursion tree well-formed even
when an LLM is involved in producing subtask specs.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from cppagent.validation.harness import ValidationSpec


class TaskType(str, Enum):
    """The task types the framework ships with. New types can be added freely — nothing
    in the recursive engine switches on a hardcoded, closed set of task types; TaskType is
    a hint used by prompt selection and the (small) repair-classification step, not a
    control-flow key the runner itself branches on."""

    GENERIC = "generic"
    GENERATE_CODE = "generate_code"
    FIX_CODE = "fix_code"
    OPTIMIZE_CODE = "optimize_code"
    APPLY_PATCH = "apply_patch"
    COMPILE = "compile"
    RUN = "run"
    TEST = "test"
    COMPARE_OUTPUT = "compare_output"
    MEASURE_PERFORMANCE = "measure_performance"


class Task(BaseModel):
    id: str = ""
    """Hierarchical dotted id, e.g. "1.2.1". Assigned by the runtime, not the caller."""
    parent_id: str | None = None
    type: TaskType = TaskType.GENERIC
    description: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    expected_output: str | None = None
    validation: list[ValidationSpec] = Field(default_factory=list)
    allowed_tools: list[str] | None = None
    """None = inherit parent's (or unrestricted, for the root task); [] = no tools;
    an explicit list = restricted to those tools. Fully resolved (already intersected
    with ancestors) by the time a task reaches execution — see runtime/planner.py."""
    max_attempts: int = 1
    attempt: int = 1
    metadata: dict[str, Any] = Field(default_factory=dict)
    """Free-form, e.g. {"origin": "repair_of:1.2", "diagnostics": "...", "num_candidates": 3}."""
    created_by: str | None = None
    """"planner" | "user" | the task_id of the task that spawned this one (for repair provenance)."""
