"""Central tool registry with allowed_tools enforcement and tracing.

Tools are the only way task execution touches the project (cpplib/CPPProject) or the
outside world (compilers, subprocesses). Every call is checked against the calling task's
allowed_tools and every denial is traced, satisfying "the runtime must enforce this" /
"trace denied tool attempts."
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

import jsonschema
from pydantic import BaseModel, Field

from cppagent.tools.policy import is_allowed
from cppagent.trace.events import ToolDeniedEvent, ToolRequestEvent, ToolResultEvent

if TYPE_CHECKING:
    from cppagent.state import ExecutionState
    from cppagent.task import Task

ToolFn = Callable[[dict[str, Any], "Task", "ExecutionState"], Any]


class ToolSpec(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any] = Field(default_factory=dict)
    """A JSON Schema object used both to validate call args and (optionally) as an LLM
    function-calling schema."""


class ToolNotFoundError(KeyError):
    def __init__(self, name: str):
        super().__init__(name)
        self.name = name


class ToolPermissionError(PermissionError):
    def __init__(self, name: str, task_id: str):
        super().__init__(f"tool '{name}' is not permitted for task '{task_id}'")
        self.name = name
        self.task_id = task_id


class ToolArgumentError(ValueError):
    def __init__(self, name: str, detail: str):
        super().__init__(f"invalid arguments for tool '{name}': {detail}")
        self.name = name
        self.detail = detail


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolSpec, ToolFn]] = {}

    def register(self, spec: ToolSpec, fn: ToolFn) -> None:
        self._tools[spec.name] = (spec, fn)

    def get_spec(self, name: str) -> ToolSpec:
        entry = self._tools.get(name)
        if entry is None:
            raise ToolNotFoundError(name)
        return entry[0]

    def has(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def call(self, name: str, args: dict[str, Any], task: "Task", state: "ExecutionState") -> Any:
        entry = self._tools.get(name)
        if entry is None:
            raise ToolNotFoundError(name)
        spec, fn = entry

        if not is_allowed(name, task):
            state.tracer.emit(ToolDeniedEvent(task_id=task.id, tool=name))
            raise ToolPermissionError(name, task.id)

        if spec.input_schema:
            try:
                jsonschema.validate(instance=args, schema=spec.input_schema)
            except jsonschema.ValidationError as exc:
                raise ToolArgumentError(name, exc.message) from exc

        state.tracer.emit(ToolRequestEvent(task_id=task.id, tool=name, args=args))
        success = True
        try:
            return fn(args, task, state)
        except Exception:
            success = False
            raise
        finally:
            state.tracer.emit(ToolResultEvent(task_id=task.id, tool=name, success=success))
