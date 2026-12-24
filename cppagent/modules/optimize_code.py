"""optimize_code handler: measure the baseline, generate candidates (best-of-N), keep the
candidates that build and pass the task's own correctness checks, time each of them and apply
the fastest. A faster-but-wrong patch is never chosen; the speed goal itself is judged
afterwards by the task's PERFORMANCE check.

with_baseline (called by runtime/runner.py::run_task for every other task) measures the
unchanged program of a task judged on speed once per run, before any work, and adds that
measurement to the task, so a planned rewrite never starts from an unmeasured program."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

from cppagent.llm.models import Role
from cppagent.modules.fix_code import fix_candidate_check
from cppagent.modules.generate_code import apply_candidates_and_select, candidates_with_retry
from cppagent.project.context import ContextCollector
from cppagent.result import TaskResult
from cppagent.project.exec_runner import binary_from, measure_performance, profile_hotspots
from cppagent.trace.events import OptimizationResultEvent, OptimizationStartEvent, PerformanceMeasurementEvent
from cppagent.validation.harness import note_naive_run, run_target_inputs, run_timeout

if TYPE_CHECKING:
    from cppagent.state import ExecutionState
    from cppagent.task import Task
    from cppagent.validation.performance import PerformanceResult


def _setting(task: "Task", run_inputs: dict, key: str, default=None):
    """The task's own value for `key`, else the one on the task that names the program."""
    return task.inputs.get(key, run_inputs.get(key, default))


def _timeout(task: "Task", run_inputs: dict, state: "ExecutionState") -> float:
    settings = {k: _setting(task, run_inputs, k) for k in ("timeout", "timeout_ratio")}
    return run_timeout(state, settings, binary_from(state.project.root_dir, run_inputs))


def _measure(task: "Task", state: "ExecutionState", run_inputs: dict, phase: str) -> "PerformanceResult":
    binary = binary_from(state.project.root_dir, run_inputs)
    iterations = int(_setting(task, run_inputs, "iterations", 5))
    timeout = _timeout(task, run_inputs, state)
    result = measure_performance(binary, _setting(task, run_inputs, "args"), iterations=iterations, timeout=timeout,
                                 cwd=state.project.root_dir, metric=_setting(task, run_inputs, "metric"))
    if phase == "baseline":
        note_naive_run(state, binary, result.runtime_ms / 1000)
        state.first_measurements.setdefault(binary, result)
    state.tracer.emit(PerformanceMeasurementEvent(task_id=task.id, phase=phase, runtime_ms=result.runtime_ms, iterations=result.iterations,
                                                  metric_value=result.metric_value))
    return result


def _describe(result: "PerformanceResult") -> str:
    text = f"wall time {result.runtime_ms:.1f} ms (fastest of {result.iterations} run(s) after a warm-up run"
    text += f"; mean {result.mean_ms:.1f} ms)" if result.mean_ms is not None else ")"
    if result.metric_value is not None:
        text += f"; the measured metric: {result.metric_value:g} ms"
    elif result.metric_error:
        text += f"; {result.metric_error}"
    if result.stderr.strip():
        text += " (whole process, including I/O); the program's own report on stderr:\n```\n" + result.stderr.strip() + "\n```"
    return text


def _profile(task: "Task", state: "ExecutionState", run_inputs: dict) -> str:
    """Where the time goes, from `perf` when it is installed and allowed; "" otherwise."""
    try:
        binary = binary_from(state.project.root_dir, run_inputs)
        hot = profile_hotspots(binary, _setting(task, run_inputs, "args"), cwd=state.project.root_dir, timeout=_timeout(task, run_inputs, state))
        return ("Profile of that run (perf, share of CPU samples per function; optimize the top entries first):\n```\n" + hot + "\n```") if hot else ""
    except Exception as exc:  # a hint only
        print(f"optimize_code: could not profile the program ({type(exc).__name__}: {exc})")
        return ""


def with_measurements(task: "Task", state: "ExecutionState", run_inputs: dict, baseline: "PerformanceResult") -> "Task":
    """`task` plus what was just measured, and the run's first measurement (the baseline before
    any optimization) when that was earlier: the model cannot run the program, and would
    otherwise guess where the time goes and what the baseline was."""
    try:
        parts = [f"Measured just now on the program as it is, before your change: {_describe(baseline)}"]
        if profile := _profile(task, state, run_inputs):
            parts.append(profile)
        first = state.first_measurements.get(binary_from(state.project.root_dir, run_inputs))
        if first is not None and first is not baseline:
            parts.append(f"The first measurement of this run, before any optimization (the baseline to compare against): {_describe(first)}")
        return task.model_copy(update={"description": task.description + "\n\n" + "\n\n".join(parts)})
    except Exception as exc:  # a hint only: the optimization runs without it
        print(f"optimize_code: could not describe the measurements ({type(exc).__name__}: {exc})")
        return task


BASELINE_NOTE = "Baseline, measured by the agent on the unchanged program before any change in this run"


def is_speed_task(task: "Task", state: "ExecutionState") -> bool:
    """A task judged on speed: a PERFORMANCE check, or `iterations` (runs per measurement) set
    on it or on the task that names its program (EvolveAgent's `auto` objective uses the same)."""
    from cppagent.task import TaskType
    from cppagent.validation.harness import ValidationType

    if task.type == TaskType.OPTIMIZE_CODE or any(v.type == ValidationType.PERFORMANCE for v in task.validation):
        return True
    run_inputs = run_target_inputs(task, state) or {}
    return any(task.inputs.get(k) or run_inputs.get(k) for k in ("metric", "iterations"))


def with_baseline(task: "Task", state: "ExecutionState") -> "Task":
    """For a speed task: builds and measures the program as it is, once per run and program,
    before any work changes it (state.first_measurements), and adds that measurement to the
    task. Without it a planner rewrites first and the model invents the baseline it must
    report. Tasks that already carry the note (a child of a measured task) are left as they
    are. Every failure is a skipped hint, never a failed task."""
    from cppagent.validation.harness import traced_build

    try:
        if BASELINE_NOTE in task.description or not is_speed_task(task, state):
            return task
        run_inputs = run_target_inputs(task, state)
        if not run_inputs or run_inputs.get("command"):
            return task
        binary = binary_from(state.project.root_dir, run_inputs)
        first = state.first_measurements.get(binary)
        if first is None:
            if not traced_build(task, state, clean=False).success or not Path(binary).is_file():
                return task  # nothing to measure yet (no program, or it does not build)
            first = _measure(task, state, run_inputs, phase="baseline")
        note = (
            f"{BASELINE_NOTE}: {_describe(first)}\nThe agent measures every attempt the same way and computes "
            "the speedup itself: never hard-code, invent or estimate a baseline in the code. If the task asks "
            "the program to print a number it does not print yet (e.g. per-phase times), first add only the "
            "timers, with no other change, so the unchanged program's number is measured."
        )
        return task.model_copy(update={"description": f"{task.description}\n\n{note}"})
    except Exception as exc:  # a hint only: the task runs without it
        print(f"baseline: could not measure the program before the change ({type(exc).__name__}: {exc})")
        return task


def handle_optimize_code(task: "Task", state: "ExecutionState") -> "TaskResult":
    from cppagent.modules.context import enrich_context_if_empty

    started = time.monotonic()
    run_inputs = run_target_inputs(task, state)
    if run_inputs is None:
        raise ValueError("optimize_code needs inputs.target_name or inputs.binary_path on the task, an ancestor or the root task")
    state.tracer.emit(OptimizationStartEvent(task_id=task.id))

    def finish(result: TaskResult, output: dict | None = None, **times) -> TaskResult:
        seconds = round(time.monotonic() - started, 3)  # wall-clock time of the whole optimization
        state.tracer.emit(OptimizationResultEvent(task_id=task.id, success=result.success, duration_s=seconds, **times))
        if output is not None:
            result.output = {**(result.output or {}), **output, "optimization_seconds": seconds}
        return result

    try:
        baseline = _measure(task, state, run_inputs, phase="baseline")
    except RuntimeError as exc:  # the program as it is cannot be measured: a failed task, not a crashed run
        return finish(TaskResult(task_id=task.id, success=False, error=f"baseline measurement failed: {exc}", attempt=task.attempt))

    task = with_measurements(task, state, run_inputs, baseline)
    context = enrich_context_if_empty(task, state, ContextCollector(state.project).collect(task, state))
    predictions = candidates_with_retry(task, context, state, Role.OPTIMIZER)
    metric = _setting(task, run_inputs, "metric")

    def timed(st: "ExecutionState"):
        measured = _measure(task, st, run_inputs, phase="candidate")
        value = measured.value(metric)
        return (value if value is not None else measured.runtime_ms, measured)

    result = apply_candidates_and_select(task, state, predictions, full_check=fix_candidate_check(task), score=timed)
    if result.success:
        current = (result.output or {}).pop("score_data", None)
        try:
            current = current or _measure(task, state, run_inputs, phase="current")
        except RuntimeError as exc:
            result.success, result.error = False, f"measurement after the change failed: {exc}"
            return finish(result, baseline_ms=baseline.runtime_ms)
        output = {"baseline": baseline.model_dump(), "performance": current.model_dump()}
        return finish(result, output, baseline_ms=baseline.runtime_ms, final_ms=current.runtime_ms)
    return finish(result, {"baseline": baseline.model_dump()}, baseline_ms=baseline.runtime_ms)
