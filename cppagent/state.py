"""ExecutionState — explicit, threaded-through state for one agent run.

Never a global. Constructed once per `agent.run()` call and passed explicitly through
every `run_task(task, state)` call (see runtime/runner.py). Holds live, non-serializable
references (CPPProject, Tracer, registries) — a plain dataclass rather than a Pydantic
model, since none of that belongs in JSON and everything here is mutated in the hot loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Literal

from cppagent.trace.tracer import NullTracer, Tracer

if TYPE_CHECKING:
    from cppagent.validation.performance import PerformanceResult
    from cppagent.cache.base import Cache
    from cppagent.llm.models import ModelRegistry
    from cppagent.project.cpp_project import CPPProject
    from cppagent.prompts.selector import PromptSelector
    from cppagent.result import TaskResult
    from cppagent.runtime.programs import ProgramStore
    from cppagent.task import Task, TaskType
    from cppagent.tools.registry import ToolRegistry

CacheMode = bool | Literal["read_only"]


@dataclass(slots=True)
class ExecutionState:
    run_id: str
    root_task: "Task"
    project: "CPPProject"
    completed_tasks: dict[str, "TaskResult"] = field(default_factory=dict)
    task_registry: dict[str, "Task"] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    recursion_depth: int = 0
    max_recursion_depth: int = 8
    next_child_index: dict[str, int] = field(default_factory=dict)
    cache: "Cache | None" = None
    cache_mode: CacheMode = True
    tracer: Tracer = field(default_factory=NullTracer)
    tool_registry: "ToolRegistry | None" = None
    prompt_selector: "PromptSelector | None" = None
    model_registry: "ModelRegistry | None" = None
    naive_seconds: dict[str, float] = field(default_factory=dict)
    """Binary path -> wall-clock seconds of its first run in this run (the "naive" run that
    inputs.timeout_ratio is measured against); see validation/harness.py::note_naive_run."""
    first_measurements: dict[str, "PerformanceResult"] = field(default_factory=dict)
    """Binary path -> its first performance measurement in this run (before any optimization):
    the baseline later optimize tasks are shown, see modules/optimize_code.py."""
    programs: "ProgramStore | None" = None
    """Where every attempt's program is kept (runtime/programs.py); None when the agent keeps none."""
    task_handlers: dict["TaskType", Callable[["Task", "ExecutionState"], "TaskResult"]] = field(
        default_factory=dict
    )
    """Task-type -> multi-step handler (generate_code/fix_code/optimize_code), wired in
    explicitly by agent.py rather than via import-time global registration — keeps the
    "no global mutable state" property true for this extension point too."""

    def next_child_id(self, parent_id: str) -> str:
        """Assigns the next hierarchical dotted id under parent_id. The runtime is the sole
        authority for task ids — planners/LLMs never mint them (see runtime/runner.py)."""
        idx = self.next_child_index.get(parent_id, 0) + 1
        self.next_child_index[parent_id] = idx
        return f"{parent_id}.{idx}" if parent_id else str(idx)
