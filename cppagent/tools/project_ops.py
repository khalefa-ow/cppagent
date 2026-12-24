"""Build / run / check for an agent that drives the project itself, one call at a time.

Shared by RLMCodeAgent's REPL functions (rlm/tools.py) and ToolAgent's C++ toolkit
(toolagent/cpp_toolkit.py). Every step goes through the ToolRegistry, so allowed_tools is
enforced and each call is traced as tool.* events on the task. Results are plain JSON
values with long output clipped to its tail.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cppagent.result import TaskResult
from cppagent.validation.harness import run_target_inputs, validate_task_result

if TYPE_CHECKING:
    from cppagent.state import ExecutionState
    from cppagent.task import Task

MAX_ERRORS = 30
MAX_TEXT = 8000


def tail(text: str, limit: int = MAX_TEXT) -> str:
    return text if len(text) <= limit else "…[truncated]\n" + text[-limit:]


def build(task: "Task", state: "ExecutionState") -> dict[str, Any]:
    """Configure and build with CMake: success, the parsed errors and the output's tail."""
    result = state.tool_registry.call("compile", {"clean": False}, task, state)
    return {
        "success": result["success"],
        "errors": [e["raw"] for e in result["errors"][:MAX_ERRORS]],
        "output": tail(f"{result['stdout']}\n{result['stderr']}".strip()),
    }


def run_program(task: "Task", state: "ExecutionState", args: list[str] | None = None) -> dict[str, Any]:
    """Run the task's program (inputs.target_name / binary_path, up the parent chain)."""
    inputs = run_target_inputs(task, state) or {}
    target = {k: inputs[k] for k in ("target_name", "binary_path", "command") if inputs.get(k)}
    if not target:
        raise ValueError("this task names no program to run (inputs.target_name / binary_path / command)")
    run_args = list(args if args is not None else inputs.get("args") or [])
    result = state.tool_registry.call("run", {**target, "args": run_args}, task, state)
    return {
        "exit_code": result["exit_code"],
        "stdout": tail(result["stdout"]),
        "stderr": tail(result["stderr"]),
        "timed_out": result["timed_out"],
    }


def check(task: "Task", state: "ExecutionState") -> dict[str, Any]:
    """The task's acceptance checks, exactly as they are judged afterwards."""
    results = validate_task_result(task, TaskResult(task_id=task.id, success=True), state)
    return {
        "passed": all(v.passed for v in results),
        "checks": [{"type": v.spec.type.value, "passed": v.passed, "detail": tail(v.detail or "")} for v in results],
    }
