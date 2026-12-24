"""BaseAgent — what every agent's run() shares, and the repair loop of the single-engine agents.

`_run` wraps one run: the tracer (a fresh JsonlTracer unless one was passed in), token
accounting, the ExecutionState, run.start / run.finish, and the HTML report. `repair_loop`
is the fix loop of every agent. `_solve` runs it for RLMCodeAgent, DSPyCodeAgent and
ToolAgent: the first attempt, then repairs traced as children 1.1, 1.2, ... of the root.
RecursiveCodeAgent runs it inside run_task instead (runtime/runner.py).
"""

from __future__ import annotations

import threading
from contextlib import nullcontext
import time
from typing import TYPE_CHECKING, Any, Callable

from cppagent.result import TaskResult
from cppagent.runtime.programs import BestAttempt, ProgramStore, choose_start, finish_run, record_attempt
from cppagent.runtime.planner import failure_summary, maybe_create_repair_task
from cppagent.state import CacheMode, ExecutionState
from cppagent.task import Task
from cppagent.tools.registry import ToolRegistry
from cppagent.tools.runtime import register_default_tools
from cppagent.trace.events import (
    RepairCreatedEvent,
    RunFinishEvent,
    RunStartEvent,
    TaskCreatedEvent,
    TaskFinishEvent,
    TaskStartEvent,
)
from cppagent.trace.tracer import JsonlTracer, Tracer
from cppagent.trace.usage import UsageTally

if TYPE_CHECKING:
    from cppagent.llm.models import ModelRegistry
    from cppagent.project.cpp_project import CPPProject


def emit_task_started(task: Task, state: ExecutionState) -> None:
    state.tracer.emit(
        TaskCreatedEvent(task_id=task.id, task_type=task.type.value, description=task.description, parent_id=task.parent_id)
    )
    state.tracer.emit(TaskStartEvent(task_id=task.id))


def _changes(result: TaskResult) -> list[str] | None:
    """The changed_symbols the code handlers record, over `result` and its descendants (a
    planned repair's edits live in its children); None when none of them records any."""
    out = result.output if isinstance(result.output, dict) else {}
    found = [out.get("changed_symbols") or []] if "changed_symbols" in out else []
    found += [c for c in map(_changes, result.child_results) if c is not None]
    return list(dict.fromkeys(n for names in found for n in names)) if found else None


def _targeted(result: TaskResult) -> list[str]:
    """The implicated_symbols fix_code aimed at, over `result` and its descendants."""
    out = result.output if isinstance(result.output, dict) else {}
    names = list(out.get("implicated_symbols") or []) + [n for c in result.child_results for n in _targeted(c)]
    return list(dict.fromkeys(names))


def _same_failure(before: TaskResult, after: TaskResult) -> bool:
    return bool(_failure_text(before)) and _failure_text(before) == _failure_text(after)


def _failure_text(result: TaskResult) -> str:
    failing = [vr.detail or "" for vr in result.validation_results if not vr.passed]
    return "\n".join(failing) if failing else (result.error or "")


def repair_outcome(attempt: int, before: TaskResult, after: TaskResult) -> str:
    """What failed repair `attempt` (of the failure `before`) changed and what that did, for
    the history. One whose edits left the failure exactly as it was says so outright: weak
    models otherwise keep editing the same innocent function."""
    try:
        changed = _changes(after)
        same = _same_failure(before, after)
        targeted = _targeted(after)
        if changed is None and targeted and same:  # its candidates were all rejected: name what they aimed at
            return f"attempt {attempt} aimed at {', '.join(targeted)} and the failure stayed EXACTLY the same: the defect is elsewhere, or the change made there was not the right one"
        if changed is None:  # the agent records no changes (EvolveAgent, the dspy agents)
            if same:
                return f"attempt {attempt} ended and the failure stayed EXACTLY the same: try a different approach"
            return f"attempt {attempt} changed the failure but did not fix it"
        where = f"changed {', '.join(changed)}" if changed else "changed no code that could be located"
        if same:
            return f"attempt {attempt} {where} and the failure stayed EXACTLY the same, so the defect is NOT there: look at the other functions on the failing path"
        return f"attempt {attempt} {where}"
    except Exception as exc:  # the history is a hint; it must never stop the repair loop
        return f"attempt {attempt} could not be summarized ({type(exc).__name__}: {exc})"


def repair_loop(
    task: Task, result: TaskResult, state: ExecutionState, run_repair: Callable[[Task], TaskResult]
) -> tuple[TaskResult, int, list[TaskResult]]:
    """The fix loop every agent shares: while the task fails and task.max_attempts allows, run
    (with `run_repair`) a repair task for the LATEST failure, carrying a one-line history of
    the earlier ones. Repairs never repair themselves, so this loop alone bounds attempts.
    The root task's program is stored after its first try and after every fix round
    (runtime/programs.py), so no attempt's code is lost. With a speed goal (a PERFORMANCE check)
    a correct but too slow attempt fails like any other, and each further attempt works on the
    fastest correct program so far (BestAttempt), until the goal is reached.
    Returns (latest result, attempt number reached, every repair result)."""
    latest, history, repairs = result, [], []
    ruled_out: list[str] = []  # symbols a repair aimed at or changed while the failure stayed the same
    attempt = task.attempt
    is_root = state.root_task is not None and task.id == state.root_task.id
    best = BestAttempt(task, state)
    if is_root:
        latest = best.after(result, record_attempt(result, state, attempt))
    while not latest.success and attempt < task.max_attempts:
        attempt += 1
        repair = maybe_create_repair_task(task, latest, state, attempt=attempt, history=history, ruled_out=ruled_out)
        if repair is None:
            break
        state.tracer.emit(RepairCreatedEvent(task_id=task.id, parent_task_id=task.id, repair_task_id=repair.id, repair_type=repair.type.value))
        # each try uses the next model of the ladder (ModelRegistry.register_ladder), if any
        with state.model_registry.at_least(attempt - 1) if state.model_registry else nullcontext():
            repair_result = run_repair(repair)
        repairs.append(repair_result)
        record = record_attempt(repair_result, state, attempt) if is_root else None
        if not repair_result.success:
            history.append(f"attempt {attempt - 1}: {failure_summary(latest)}; {repair_outcome(attempt, latest, repair_result)}")
            try:
                if _same_failure(latest, repair_result):
                    ruled_out = list(dict.fromkeys(ruled_out + _targeted(repair_result) + (_changes(repair_result) or [])))
            except Exception as exc:  # a hint only: never stop the repair loop over it
                print(f"repair_loop: could not record ruled-out symbols ({type(exc).__name__}: {exc})")
        latest = best.after(repair_result, record) if is_root else repair_result
        if best.note and history:
            history[-1] += "; " + best.note
    return latest, attempt, repairs


class _LockedTracer:
    """Tool calls may run on other threads (the RLM sandbox); trace writes must not interleave."""

    def __init__(self, inner: Tracer):
        self.inner = inner
        self._lock = threading.Lock()

    def emit(self, event) -> None:
        with self._lock:
            self.inner.emit(event)


class BaseAgent:
    keep_code_status = True
    """Keep every attempt's program in <project>/.cppagent/programs/, show the next run a summary and
    start a speed task from the fastest correct stored program (runtime/programs.py)."""
    revert_failed_runs = True
    """When a run fails and an earlier one passed, save the failed code aside and put the project
    back to the latest passed program (runtime/programs.py). Set False to keep failed files in place."""

    def __init__(self, project: "CPPProject", models: "ModelRegistry", tracer: Tracer | None = None, tool_registry: ToolRegistry | None = None):
        self.project = project
        self.models = models
        self._shared_tracer = tracer  # None means: construct a fresh JsonlTracer per run()

        self.tool_registry = tool_registry or ToolRegistry()
        if tool_registry is None:
            register_default_tools(self.tool_registry)
        self.last_usage: dict | None = None
        """Token usage of the latest run(): {"total": {...}, "by_role": {role: {...}}}, as run.finish records."""

    def _run(self, task: str | Task, cache_mode: CacheMode, solve: Callable[[Task, ExecutionState], TaskResult], **state_fields: Any) -> TaskResult:
        root_task = Task(description=task) if isinstance(task, str) else task
        root_task = root_task.model_copy(update={"id": root_task.id or "1"})
        programs = ProgramStore(self.project.root_dir) if self.keep_code_status else None
        summary = ""
        if programs is not None:
            try:
                summary = programs.summary_for_prompt()
            except Exception as exc:  # a hint only: the run goes on without it
                print(f"programs: could not read the store ({type(exc).__name__}: {exc})")
        if summary:
            note = "Code status (kept by the agent across runs in .cppagent/programs/, newest first):\n" + summary
            root_task = root_task.model_copy(update={"description": f"{root_task.description}\n\n{note}"})

        run_tracer = self._shared_tracer if self._shared_tracer is not None else JsonlTracer(self.project.root_dir)
        run_id = getattr(run_tracer, "run_id", "manual")
        tally = UsageTally(_LockedTracer(run_tracer))  # every event passes through; LLM token usage is added up

        state = ExecutionState(
            run_id=run_id,
            root_task=root_task,
            project=self.project,
            cache_mode=cache_mode,
            tracer=tally,
            tool_registry=self.tool_registry,
            model_registry=self.models,
            programs=programs,
            **state_fields,
        )

        state.tracer.emit(RunStartEvent(root_task_id=root_task.id, cache_mode=str(cache_mode)))
        start = time.perf_counter()
        result = TaskResult(task_id=root_task.id, success=False)
        try:
            choose_start(root_task, state)
            if any(v.config.get("min_speedup") is not None for v in root_task.validation):
                # a speed goal is judged against the program as it is now, whichever agent runs
                from cppagent.modules.optimize_code import with_baseline

                state.root_task = root_task = with_baseline(root_task, state)
            result = solve(root_task, state)
            if programs is not None:
                finish_run(programs, result, state, revert=self.revert_failed_runs)
        finally:
            duration_ms = (time.perf_counter() - start) * 1000
            state.tracer.emit(RunFinishEvent(success=result.success, duration_ms=duration_ms, usage=tally.total, usage_by_role=tally.by_role))
            self.last_usage = {"total": tally.total, "by_role": tally.by_role}
            if isinstance(run_tracer, JsonlTracer):
                run_tracer.finalize(close=self._shared_tracer is None)
        return result

    def _solve(self, task: Task, state: ExecutionState, attempt_fn: Callable[[Task], TaskResult]) -> TaskResult:
        """The root attempt, then repairs while its checks fail (repair_loop), each traced as
        a child task of the root and run with attempt_fn."""
        state.task_registry[task.id] = task
        emit_task_started(task, state)
        result = attempt_fn(task)

        def run_repair(repair: Task) -> TaskResult:
            emit_task_started(repair, state)
            repair_result = attempt_fn(repair)
            state.completed_tasks[repair.id] = repair_result
            state.tracer.emit(TaskFinishEvent(task_id=repair.id, success=repair_result.success))
            return repair_result

        latest, attempt, attempts = repair_loop(task, result, state, run_repair)
        final = latest.model_copy(update={"task_id": task.id, "attempt": attempt, "child_results": attempts})
        if attempts:
            final.artifacts = sorted({a for r in [result, *attempts] for a in r.artifacts})
        state.completed_tasks[task.id] = final
        state.tracer.emit(TaskFinishEvent(task_id=task.id, success=final.success))
        return final
