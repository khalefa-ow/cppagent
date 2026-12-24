"""Planner: leaf vs decomposition (the LLM's call, Plan.is_leaf), plan validation, and repair
tasks for failures. The only fixed rule is failure kind -> repair type (performance ->
optimize_code, anything else -> fix_code); the repair then runs like any other task.
"""

from __future__ import annotations

import difflib
from typing import TYPE_CHECKING

from cppagent.llm.signatures import Module, Prediction
from cppagent.plan import Plan, SubtaskSpec
from cppagent.task import Task, TaskType
from cppagent.taskspec import clip_for_repair
from cppagent.tools.policy import is_allowed
from cppagent.trace.events import PlanRequestEvent
from cppagent.validation.harness import ValidationType

if TYPE_CHECKING:
    from cppagent.project.context import CollectedContext
    from cppagent.result import TaskResult
    from cppagent.state import ExecutionState


class PlanCycleError(ValueError):
    pass


VERIFICATION_TASK_TYPES = frozenset(
    {TaskType.COMPILE, TaskType.RUN, TaskType.TEST, TaskType.COMPARE_OUTPUT, TaskType.MEASURE_PERFORMANCE, TaskType.APPLY_PATCH}
)
"""Never planned: code tasks apply their own patches, and building, running and checking
output happen automatically in validation (validation/harness.py) after the code work."""

VERIFICATION_TOOLS = frozenset({"compile", "run", "compare_output", "measure_performance", "apply_patch"})
"""Hidden from the planner for the same reason; they stay registered for direct use."""

PLANNABLE_TASK_TYPES = [t for t in TaskType if t not in VERIFICATION_TASK_TYPES]

_PLAN_ONLY_THE_WORK = (
    "Plan only the code work. Subtask types you may use: "
    + ", ".join(t.value for t in PLANNABLE_TASK_TYPES)
    + ". generate_code writes new code, fix_code repairs code, optimize_code speeds it up; each one "
    "applies its own changes. Do NOT plan compile, run, compare_output, test or apply_patch steps and "
    "do not describe them in subtasks: after code is written or changed, the framework automatically "
    "builds the project, runs the program and checks it against this task's validation, and any "
    "failure automatically becomes a fix_code repair. If the whole task is one code change, make it a "
    "single generate_code subtask. Task types are not tool names: do not put generate_code, "
    "fix_code, optimize_code or inspect_code in direct_tool or allowed_tools unless listed "
    "as an available tool below. For code work, set is_leaf=false and declare a subtask "
    "with type=generate_code (or fix_code/optimize_code), a local_key and a description. "
    "Omit allowed_tools to inherit the parent permissions."
)


_VALIDATION_CONFIG_GUIDANCE = (
    "If a task or subtask needs a ValidationSpec, its `config` shape depends on `type`:\n"
    "- compile: config = {\"clean\": true|false} (both optional).\n"
    "- compare_output or test: config MUST be a full ComparisonSpec object: "
    '{"mode": ..., "actual": ..., "expected": ...} with optional "tolerance"/"key_columns". '
    '"mode" is one of: exact, numeric, float_tolerance, row_count, '
    'table, unordered_table, json, csv. "actual" and "expected" are each '
    'either a project-root-relative file path, or the literal marker "$run_output" for '
    '"actual" to mean "the program\'s stdout" — the framework builds and runs the target named by '
    'inputs.target_name (on this task or an ancestor) itself; never plan a run step for it. '
    "Prefer attaching this validation only once, on the task that best represents the "
    "overall goal, rather than duplicating it on every subtask.\n"
    "- performance: config = {\"min_speedup\": number} (the program must get that many times faster); the framework times it.\n"
    "Do not invent other keys for these configs."
)


def _describe_tools(state: "ExecutionState", names: list[str]) -> str:
    if state.tool_registry is None or not names:
        return "(no tools available)"
    lines: list[str] = []
    for name in names:
        try:
            spec = state.tool_registry.get_spec(name)
        except KeyError:
            continue
        schema = spec.input_schema or {}
        required = set(schema.get("required", []))
        args = [f"{k}{'*' if k in required else ''} ({p.get('type', 'any')})" for k, p in schema.get("properties", {}).items()]
        lines.append(f"- {name}: {spec.description} — args: {', '.join(args) or 'no arguments'} (* = required)")
    return "\n".join(lines)


class Planner(Module):
    def forward(self, task: "Task", context: "CollectedContext", state: "ExecutionState", feedback: list[str] | None = None) -> Prediction:
        from cppagent.prompts.composer import compose

        selection = state.prompt_selector.select(task, state, context, purpose="plan")
        available = state.tool_registry.names() if state.tool_registry else []
        allowed = task.allowed_tools if task.allowed_tools is not None else available
        usable = sorted((set(allowed) & set(available)) - VERIFICATION_TOOLS)
        instructions = (
            f"Set Plan.task_id to exactly {task.id!r}. {_PLAN_ONLY_THE_WORK}\n\n"
            "Tools you may use if you decide this task (or any subtask) is a leaf, with their exact "
            "argument names (use these keys verbatim in direct_tool_args — do not invent your own):\n"
            f"{_describe_tools(state, usable)}\nIf a subtask sets its own allowed_tools, it must be a subset of these.\n\n"
            + _VALIDATION_CONFIG_GUIDANCE
        )
        messages = [*compose(selection, context, task), {"role": "user", "content": instructions}]
        if feedback:
            fix = "Your previous plan was invalid for these reasons — produce a corrected plan:\n" + "\n".join(feedback)
            messages.append({"role": "user", "content": fix})
        state.tracer.emit(PlanRequestEvent(task_id=task.id))
        prediction = self._complete(messages, Plan, task, state, role="planner")
        prediction.output.task_id = task.id  # the runner, not the LLM, owns task identity
        return prediction


def dependency_order(specs: list[SubtaskSpec]) -> list[str]:
    """Kahn's-algorithm topological sort over local_key/depends_on. Deterministic: ties are
    broken by sorting the ready set each round. Raises PlanCycleError on a cycle."""
    remaining: dict[str, set[str]] = {s.local_key: set(s.depends_on) for s in specs}
    order: list[str] = []
    while remaining:
        ready = sorted(k for k, deps in remaining.items() if not deps)
        if not ready:
            raise PlanCycleError(f"dependency cycle among subtasks: {sorted(remaining)}")
        for key in ready:
            order.append(key)
            del remaining[key]
        for deps in remaining.values():
            deps.difference_update(ready)
    return order


def validate_plan(plan: Plan, task: "Task", state: "ExecutionState") -> list[str]:
    """The plan's problems (empty = valid): unknown or forbidden tools, verification steps, a
    broken dependency graph, or a single subtask that just restates the task."""
    registry = state.tool_registry
    exists = lambda name: registry is not None and registry.has(name)  # noqa: E731
    tool = plan.direct_tool
    if plan.is_leaf:
        if tool is None:
            return []
        if tool in VERIFICATION_TOOLS:
            return [f"direct_tool {tool!r} is a verification step; the framework builds, runs and checks automatically — plan code work instead"]
        if not exists(tool):
            return [
                f"direct_tool {tool!r} does not exist; use only listed tools. For code work, return is_leaf=false with a "
                "subtask whose type is generate_code, fix_code or optimize_code, rather than using the task type as a tool name."
            ]
        return [] if is_allowed(tool, task) else [f"direct_tool {tool!r} is not permitted by this task's allowed_tools"]
    if not plan.subtasks:
        return ["plan is not a leaf but declares no subtasks"]

    problems: list[str] = []
    only = plan.subtasks[0].description.strip().lower()
    if len(plan.subtasks) == 1 and difflib.SequenceMatcher(None, only, task.description.strip().lower()).ratio() >= 0.9:
        problems.append("plan decomposes into a single subtask whose description is nearly identical to the parent task")
    keys = [s.local_key for s in plan.subtasks]
    if len(set(keys)) != len(keys):
        problems.append("duplicate local_key values among subtasks")
    for spec in plan.subtasks:
        if spec.type in VERIFICATION_TASK_TYPES:
            problems.append(
                f"subtask {spec.local_key!r} has type {spec.type.value!r}: do not plan verification steps; the "
                "framework builds, runs and checks automatically after the code work"
            )
        for dep in spec.depends_on:
            if dep == spec.local_key:
                problems.append(f"subtask {spec.local_key!r} depends on itself")
            elif dep not in keys:
                problems.append(f"subtask {spec.local_key!r} depends_on unknown local_key {dep!r}")
    try:
        dependency_order(plan.subtasks)
    except PlanCycleError as exc:
        problems.append(str(exc))
    for spec in plan.subtasks:
        problems += [f"subtask {spec.local_key!r} references nonexistent tool {t!r}" for t in spec.allowed_tools or [] if not exists(t)]
        if spec.allowed_tools and task.allowed_tools is not None and (widened := set(spec.allowed_tools) - set(task.allowed_tools)):
            problems.append(f"subtask {spec.local_key!r} widens allowed_tools beyond its parent: {sorted(widened)}")
    return problems


_DIAGNOSTIC_KIND = {
    ValidationType.COMPILE: "compile_error",
    ValidationType.TEST: "test_failure",
    ValidationType.COMPARE_OUTPUT: "compare_mismatch",
    ValidationType.RUN: "run_failure",
    ValidationType.PERFORMANCE: "performance",
}


REPAIR_TASK_CHARS = 6000
"""How much of the original task a repair task carries. At 1500 a multi-paragraph spec lost
the very details (layouts, formats) the failed attempt got wrong. A task file split into
sections keeps every section but its hints whole (taskspec.clip_for_repair)."""


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 15] + "\n…[truncated]"


def failure_summary(result: "TaskResult") -> str:
    """One line describing why a result failed, for the repair history."""
    failing = [vr for vr in result.validation_results if not vr.passed]
    if failing:
        vr = failing[0]
        lines = (vr.detail or "").splitlines()
        # For an output diff, the first differing line pair says far more than "text differs:".
        removed = next((ln[1:] for ln in lines if ln.startswith("-") and not ln.startswith("---")), None)
        added = next((ln[1:] for ln in lines if ln.startswith("+") and not ln.startswith("+++")), None)
        if removed is not None or added is not None:
            return f"{vr.spec.type.value}: expected {removed!r}, got {added!r}"[:240]
        first = next((ln for ln in lines if ln.strip()), "failed")
        return f"{vr.spec.type.value}: {first[:200]}"
    return (result.error or "failed").splitlines()[0][:200]


# Settings of the program a task runs that a repair of it must keep (a stage's long timeout, say).
RUN_TARGET_KEYS = ("target_name", "binary_path", "command", "args", "timeout", "timeout_ratio", "iterations", "metric")


def _child_failures(result: "TaskResult") -> str:
    """What the failed descendants of `result` reported (their error or failed checks), for a
    task whose own validation passed but whose subtasks did not."""
    lines: list[str] = []
    for child in result.child_results:
        if not child.success:
            detail = child.error or "; ".join(f"{v.spec.type.value}: {v.detail}" for v in child.validation_results if not v.passed)
            lines += [_child_failures(child)] + ([f"[subtask {child.task_id}] {detail}"] if detail else [])
    return "\n".join(line for line in lines if line)


def maybe_create_repair_task(
    task: "Task",
    result: "TaskResult",
    state: "ExecutionState",
    *,
    attempt: int | None = None,
    history: list[str] | None = None,
    ruled_out: list[str] | None = None,
) -> "Task | None":
    """A repair Task for a failed `result` (None when it succeeded). `result` is the LATEST
    failure and `history` one line per earlier attempt (agent_base.repair_loop); the task,
    the latest diagnostics and the history are clipped separately, so the newest error is
    never cut away. `ruled_out`: symbols earlier repairs aimed at without changing the failure
    (fix_code ranks them last)."""
    if result.success:
        return None
    attempt = attempt if attempt is not None else task.attempt + 1

    failing = [vr for vr in result.validation_results if not vr.passed]
    kind = failing[0].spec.type if failing else None
    repair_type = TaskType.OPTIMIZE_CODE if kind == ValidationType.PERFORMANCE else TaskType.FIX_CODE
    if failing:
        diagnostics_text = "\n".join(f"[{vr.spec.type.value}] {vr.detail or ''}".strip() for vr in failing)
    else:
        diagnostics_text = result.error or _child_failures(result) or "task execution failed with no further detail"

    parts = [
        f"Repair task {task.id} (attempt {attempt} of {task.max_attempts}): change the code so the task below "
        "succeeds and its validation passes.",
        f"Task {task.id}: {clip_for_repair(task, REPAIR_TASK_CHARS)}",
        f"Latest failure:\n{_clip(diagnostics_text, 4000)}",
    ]
    if history:
        parts.append("Earlier attempts that did not solve it (do not repeat them):\n" + "\n".join(f"- {h}" for h in history[-6:]))

    repair_task = Task(
        id=state.next_child_id(task.id),
        parent_id=task.id,
        type=repair_type,
        description="\n\n".join(parts),
        inputs={k: v for k, v in task.inputs.items() if k in RUN_TARGET_KEYS},
        expected_output=task.expected_output,
        validation=task.validation,
        allowed_tools=task.allowed_tools,
        max_attempts=attempt,  # the parent's fix loop owns the retries; a repair never repairs itself
        attempt=attempt,
        metadata={
            "origin": f"repair_of:{task.id}",
            "diagnostics": diagnostics_text,
            "diagnostic_kind": _DIAGNOSTIC_KIND.get(kind),
            "previous_attempts": list(history or []),
            "ruled_out_symbols": list(ruled_out or []),
        },
        created_by=task.id,
    )
    state.task_registry[repair_task.id] = repair_task
    return repair_task
