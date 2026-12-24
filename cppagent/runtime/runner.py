"""run_task, the recursive engine: cache lookup -> plan -> (leaf | decompose, recurse,
synthesize) -> validate -> repair (agent_base.repair_loop, through run_task again, as
siblings 1.2, 1.3, ...) -> cache store. Code task types with a handler skip planning;
building, running and checking happen in validation, so plans hold code work only.
Recursion depth and each task's max_attempts bound it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from cppagent.cache.keys import build_task_cache_key
from cppagent.llm.lm import LMOutputError
from cppagent.llm.models import Role
from cppagent.plan import Plan, SubtaskSpec
from cppagent.project.context import ContextCollector
from cppagent.result import TaskResult
from cppagent.runtime.agent_base import emit_task_started, repair_loop
from cppagent.runtime.executor import execute_leaf
from cppagent.runtime.planner import VERIFICATION_TOOLS, Planner, dependency_order, validate_plan
from cppagent.runtime.synthesizer import synthesize
from cppagent.modules.optimize_code import with_baseline
from cppagent.task import Task, TaskType
from cppagent.trace.events import (
    CacheHitEvent,
    CacheMissEvent,
    CacheStoreEvent,
    PlanCreatedEvent,
    PlanValidatedEvent,
    TaskFinishEvent,
)
from cppagent.validation.harness import validate_and_trace

if TYPE_CHECKING:
    from cppagent.state import ExecutionState

_MAX_PLAN_ATTEMPTS = 2


def run_task(task: "Task", state: "ExecutionState") -> TaskResult:
    state.task_registry[task.id] = task
    state.recursion_depth += 1
    try:
        if state.recursion_depth > state.max_recursion_depth:
            return _fail(task, f"max_recursion_depth ({state.max_recursion_depth}) exceeded", state)

        emit_task_started(task, state)

        planning_context = ContextCollector(state.project).collect_for_planning(task, state)
        cache_key = build_task_cache_key(task, planning_context, state.project.source_hash())
        if state.cache_mode in (True, "read_only") and state.cache is not None:
            cached = state.cache.get(cache_key, TaskResult)
            if cached is not None:
                state.tracer.emit(CacheHitEvent(task_id=task.id, scope="task", key=cache_key))
                result = cached.model_copy(update={"from_cache": True})
                state.completed_tasks[task.id] = result
                state.tracer.emit(TaskFinishEvent(task_id=task.id, success=result.success, from_cache=True))
                return result
            state.tracer.emit(CacheMissEvent(task_id=task.id, scope="task", key=cache_key))

        if task.type != TaskType.OPTIMIZE_CODE:  # optimize_code measures its own baseline
            task = with_baseline(task, state)
            state.task_registry[task.id] = task
        handler = state.task_handlers.get(task.type)
        if handler is not None:
            try:
                result = handler(task, state)
            except LMOutputError as exc:  # one unusable reply fails this attempt, not the run
                result = TaskResult(task_id=task.id, success=False, error=f"the model's reply could not be used: {exc}")
        else:
            plan, problems = _plan_with_retry(task, planning_context, state)
            if plan is None:
                return _fail(task, "planner produced an invalid plan even after one corrective retry: " + "; ".join(problems), state)
            if plan.is_leaf:
                result = execute_leaf(task, plan, state)
            else:
                specs = {s.local_key: s for s in plan.subtasks}
                child_results = {
                    key: run_task(_instantiate_child(specs[key], task, state), state)  # RECURSION
                    for key in dependency_order(plan.subtasks)
                }
                result = synthesize(task, child_results, state)

        result.attempt = task.attempt
        validate_and_trace(task, result, state)
        latest, attempt, repairs = repair_loop(task, result, state, lambda repair: run_task(repair, state))  # RECURSION
        if repairs:
            result = latest.model_copy(update={"task_id": task.id, "attempt": attempt})

        state.completed_tasks[task.id] = result
        if state.cache_mode is True and result.success and state.cache is not None:
            state.cache.set(cache_key, result)
            state.tracer.emit(CacheStoreEvent(task_id=task.id, scope="task", key=cache_key))

        state.tracer.emit(TaskFinishEvent(task_id=task.id, success=result.success, from_cache=False))
        return result
    finally:
        state.recursion_depth -= 1


def _fail(task: "Task", message: str, state: "ExecutionState") -> TaskResult:
    result = TaskResult(task_id=task.id, success=False, error=message, attempt=task.attempt)
    state.completed_tasks[task.id] = result
    state.tracer.emit(TaskFinishEvent(task_id=task.id, success=False))
    return result


def _plan_with_retry(task: "Task", context, state: "ExecutionState") -> tuple["Plan | None", list[str]]:
    """A valid plan (asking once more with the problems), or (None, the last problems)."""
    planner = Planner(lm=state.model_registry.get(Role.PLANNER))
    problems: list[str] = []
    for _ in range(_MAX_PLAN_ATTEMPTS):
        plan = planner.forward(task, context, state, feedback=problems or None).output
        state.tracer.emit(PlanCreatedEvent(task_id=task.id, is_leaf=plan.is_leaf, direct_tool=plan.direct_tool, num_subtasks=len(plan.subtasks)))
        # skip_plan_check applies only to a leaf calling one tool that is not a verification step
        plain_tool_leaf = plan.is_leaf and plan.direct_tool is not None and plan.direct_tool not in VERIFICATION_TOOLS
        problems = [] if plan.skip_plan_check and plain_tool_leaf else validate_plan(plan, task, state)
        state.tracer.emit(PlanValidatedEvent(task_id=task.id, problems=problems))
        if not problems:
            return plan, []
    return None, problems


def _instantiate_child(spec: SubtaskSpec, parent: "Task", state: "ExecutionState") -> "Task":
    return Task(
        id=state.next_child_id(parent.id),
        parent_id=parent.id,
        type=spec.type,
        description=spec.description,
        inputs=spec.inputs,
        expected_output=spec.expected_output,
        validation=spec.validation,
        allowed_tools=spec.allowed_tools if spec.allowed_tools is not None else parent.allowed_tools,
        max_attempts=parent.max_attempts,
        created_by="planner",
    )
