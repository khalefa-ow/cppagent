"""Leaf-task execution: given a Plan marked is_leaf for a task type with no registered
handler (run_task runs handlers directly, without planning), make its single tool call.

Purely mechanical — "what to do" decisions live in the Planner, never here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from cppagent.result import TaskResult

if TYPE_CHECKING:
    from cppagent.plan import Plan
    from cppagent.state import ExecutionState
    from cppagent.task import Task


def execute_leaf(task: "Task", plan: "Plan", state: "ExecutionState") -> TaskResult:
    if plan.direct_tool is None:
        return TaskResult(
            task_id=task.id,
            success=False,
            error="leaf plan has no direct_tool and no task-type handler is registered for this task type",
        )

    if state.tool_registry is None:
        return TaskResult(task_id=task.id, success=False, error="no tool registry configured on ExecutionState")

    try:
        output = state.tool_registry.call(plan.direct_tool, plan.direct_tool_args, task, state)
    except Exception as exc:  # registry errors (not found / permission / arguments) and arbitrary tool failures
        return TaskResult(task_id=task.id, success=False, error=str(exc))
    return TaskResult(task_id=task.id, success=True, output=output)
