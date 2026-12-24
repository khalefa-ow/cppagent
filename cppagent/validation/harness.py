"""Validation specs and the harness that evaluates them against a task result.

Verification is never planned: a task declares ValidationSpecs and, after its work, the
runner calls validate_task_result, which builds, runs and compares by itself. "$run_output"
means "build and run the task's target now"; the target comes from inputs.target_name /
binary_path / command on the task, its ancestors or the root. Build, run and comparison are
traced as compile.*, run.exec_* and comparison.* events on the task being validated.
"""

from __future__ import annotations

import os
import re
import time
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, ValidationError

from cppagent.project.exec_runner import binary_from, describe_exit, run_binary, timeout_from
from cppagent.trace.events import (
    EXEC_OUTPUT_TRACE_LIMIT,
    CompileResultEvent,
    CompileStartEvent,
    ComparisonResultEvent,
    ComparisonStartEvent,
    ExecResultEvent,
    ExecStartEvent,
    ValidationResultEvent,
    ValidationStartEvent,
)
from cppagent.validation.compare import ComparisonSpec, compare
from cppagent.validation.compile import format_compile_errors
from cppagent.validation.performance import PerformanceResult, clearly_faster, evaluate_performance, noise_margin

if TYPE_CHECKING:
    from cppagent.result import TaskResult, ValidationResult
    from cppagent.state import ExecutionState
    from cppagent.task import Task


class ValidationType(str, Enum):
    COMPILE = "compile"
    TEST = "test"
    COMPARE_OUTPUT = "compare_output"
    PERFORMANCE = "performance"
    RUN = "run"
    """Build and run the target; passes iff it finishes in time with config["exit_code"] (default 0)
    and every file in config["outputs"] (paths relative to the project root) exists afterwards."""


class ValidationSpec(BaseModel):
    """One validation requirement of a Task. `config` is a plain dict; for COMPARE_OUTPUT/TEST
    it is a ComparisonSpec.model_dump() (validation/compare.py)."""

    type: ValidationType
    config: dict[str, Any] = Field(default_factory=dict)


CORRECTNESS = (ValidationType.COMPILE, ValidationType.TEST, ValidationType.COMPARE_OUTPUT, ValidationType.RUN)
NO_TARGET = "set inputs.target_name (or binary_path) on the task or the root task"
RAISE_TIMEOUT = "raise inputs.timeout or inputs.timeout_ratio"


_FILE_SUFFIX = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,7}$")
_SKIP_DIRS = {".cppagent", ".git", "build", "__pycache__", "node_modules"}


def looks_like_path(value: Any) -> bool:
    """True for a value that names a file rather than being literal text: one word with no
    whitespace, holding a "/" or ending in a file extension (gold1.txt, data/out.csv; not 55,
    3.14 or "Q1: 7"). A comparison against such a name, when the file is missing, is a setup
    error, not a wrong output."""
    return (isinstance(value, str) and 0 < len(value) <= 255 and not any(c.isspace() for c in value)
            and value != "$run_output" and ("/" in value or bool(_FILE_SUFFIX.search(value))))


def find_named(root: Path, name: str, limit: int = 5) -> list[str]:
    """Up to `limit` paths (relative to `root`) of files called `name`, skipping build and
    cppagent folders: where a file that is missing at its expected place was written instead."""
    found: list[str] = []
    try:
        for folder, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
            if name in files:
                found.append(str((Path(folder) / name).relative_to(root)))
                if len(found) >= limit:
                    break
    except OSError as exc:
        print(f"harness: could not search {root} for {name} ({type(exc).__name__}: {exc})")
    return found


def missing_file_note(root: Path, value: str, what: str) -> str:
    """Why `value` (a path relative to `root`) is missing, with any file of the same name elsewhere."""
    note = f"{what} {value!r} does not exist (looked in {root})"
    elsewhere = [p for p in find_named(root, Path(value).name) if p != value]
    if elsewhere:
        note += "; a file of that name is at " + ", ".join(elsewhere) + ", so it was written to the wrong place"
    return note


def _result(spec: ValidationSpec, passed: bool, detail: str | None = None, data: dict | None = None) -> "ValidationResult":
    from cppagent.result import ValidationResult  # result.py imports this module

    return ValidationResult(spec=spec, passed=passed, detail=detail, data=data or {})


def validate_task_result(task: "Task", result: "TaskResult", state: "ExecutionState") -> list["ValidationResult"]:
    """Compile first, performance last and only when every correctness check passed, so an
    optimization never succeeds by breaking the program."""
    order = {ValidationType.COMPILE: 0, ValidationType.PERFORMANCE: 2}
    results: list[ValidationResult] = []
    run_cache: dict[str, Any] = {}  # this pass builds and runs the target at most once
    for spec in sorted(task.validation, key=lambda s: order.get(s.type, 1)):
        if spec.type == ValidationType.PERFORMANCE and not all(r.passed for r in results if r.spec.type in CORRECTNESS):
            results.append(_result(spec, False, "skipped: prior correctness validation failed"))
        else:
            results.append(_dispatch(spec, task, result, state, run_cache))
    if all(r.passed for r in results):  # a wrong program's quick exit must not set the time limit
        for label, seconds in run_cache.get("naive", []):
            note_naive_run(state, label, seconds)
    return results


def validate_and_trace(task: "Task", result: "TaskResult", state: "ExecutionState") -> "TaskResult":
    """validate_task_result between validation.start/result events, folded into result.success.
    Shared by every agent, so a task is checked the same way whichever agent did it."""
    state.tracer.emit(ValidationStartEvent(task_id=task.id, num_specs=len(task.validation)))
    result.validation_results = validate_task_result(task, result, state)
    result.success = result.success and all(v.passed for v in result.validation_results)
    verdicts = [{"type": v.spec.type.value, "passed": v.passed, "detail": v.detail} for v in result.validation_results]
    state.tracer.emit(ValidationResultEvent(task_id=task.id, passed=result.success, results=verdicts))
    return result


def _names_program(inputs: dict[str, Any]) -> bool:
    return bool(inputs.get("target_name") or inputs.get("binary_path") or inputs.get("command"))


def run_target_inputs(task: "Task", state: "ExecutionState") -> dict[str, Any] | None:
    """{"target_name"/"binary_path"/"command", optional "args"} of the program this task's
    checks run: the nearest task up the parent chain that names one, else the root task.
    A "command" (e.g. ["python3", "setup.py"]) runs as given in the project root, unbuilt."""
    seen: set[str] = set()
    current: "Task | None" = task
    while current is not None and current.id not in seen:
        seen.add(current.id)
        if _names_program(current.inputs):
            return current.inputs
        current = state.task_registry.get(current.parent_id) if current.parent_id else None
    root = state.root_task
    return root.inputs if root is not None and _names_program(root.inputs) else None


def names_command(task: "Task | None", state: "ExecutionState") -> bool:
    """Whether `task` (default: the root) runs a "command": nothing to build, so build gates
    must not reject the work."""
    task = task or state.root_task
    inputs = run_target_inputs(task, state) if task is not None else None
    return bool(inputs and inputs.get("command"))


def traced_build(task: "Task", state: "ExecutionState", *, clean: bool):
    """CPPProject.validate (configure + build) traced as compile.start / compile.result on `task`."""
    state.tracer.emit(CompileStartEvent(task_id=task.id))
    compiled = state.project.validate(clean=clean)
    state.tracer.emit(CompileResultEvent(task_id=task.id, success=compiled.success, num_errors=len(compiled.errors)))
    return compiled


def run_timeout(state: "ExecutionState", inputs: dict[str, Any], binary: str) -> float:
    """Seconds a run may take: timeout_ratio times its naive run once known, else inputs.timeout."""
    return timeout_from(inputs, state.naive_seconds.get(binary))


def note_naive_run(state: "ExecutionState", binary: str, seconds: float) -> None:
    """Remembers the first successful run time of `binary` as its naive run."""
    state.naive_seconds.setdefault(binary, seconds)


def traced_run(
    task: "Task",
    state: "ExecutionState",
    binary: str,
    args: list[str] | None,
    timeout: float = 30.0,
    label: str | None = None,
    naive_sink: list | None = None,
):
    """run_binary in the project root, traced as run.exec_start / run.exec_result on `task`.
    `label` (default `binary`) names the program in the trace and for its naive-run time; with
    `naive_sink` a successful run's (label, seconds) goes there instead of being recorded, for
    a caller that must first see whether the output was right."""
    label = label or binary
    state.tracer.emit(ExecStartEvent(task_id=task.id, binary=label))
    started = time.perf_counter()
    run = run_binary(binary, args or [], timeout=timeout, cwd=state.project.root_dir)
    if run.success:
        seconds = time.perf_counter() - started
        note_naive_run(state, label, seconds) if naive_sink is None else naive_sink.append((label, seconds))
    limit = EXEC_OUTPUT_TRACE_LIMIT
    state.tracer.emit(
        ExecResultEvent(
            task_id=task.id,
            success=run.success,
            exit_code=run.exit_code,
            stdout=run.stdout[:limit],
            stderr=run.stderr[:limit],
            timed_out=run.timed_out,
        )
    )
    return run


def case_inputs(inputs: dict[str, Any], spec: ValidationSpec | None) -> dict[str, Any]:
    """The program's inputs for one named case of a check (config "case"/"args"/"timeout"):
    the same program, the case's own arguments and time limit. Unchanged without a case."""
    config = (spec.config if spec is not None else None) or {}
    if "args" not in config:
        return inputs
    out = {**inputs, "args": list(config["args"]), "case": config.get("case")}
    if config.get("timeout"):
        out["timeout"] = config["timeout"]
    return out


def _case_key(inputs: dict[str, Any]) -> str:
    """The run cache's key of a case: "" for the program's own args, which "$run_output" means."""
    return "" if not inputs.get("case") else "case:" + str(inputs["case"]) + ":" + "\x00".join(map(str, inputs.get("args") or []))


def _run_now(task: "Task", state: "ExecutionState", inputs: dict[str, Any], run_cache: dict[str, Any]) -> tuple[str, str | None]:
    """Builds (once per pass, not for a command) and runs the target; returns (stdout, a note
    on why the program produced no output). The ExecResult goes to run_cache["exec"] (for a
    named case, run_cache["exec" + key]); each case runs once per pass."""
    key = _case_key(inputs)
    if "run" + key in run_cache:
        return run_cache["run" + key]
    if inputs.get("command"):
        command = [str(c) for c in inputs["command"]]
        label = " ".join(command)
        binary, args, who = command[0], [*command[1:], *(inputs.get("args") or [])], f"the program ({label})"
    else:
        if "compile" not in run_cache:
            run_cache["compile"] = traced_build(task, state, clean=False)
        if not run_cache["compile"].success:
            errors = format_compile_errors(run_cache["compile"].errors)
            run_cache["run" + key] = ("", "the program was not run because the build failed:\n" + errors)
            return run_cache["run" + key]
        binary = label = binary_from(state.project.root_dir, inputs)
        args, who = inputs.get("args"), "the program"
    if key:  # each case has its own naive run time: a small input must not set a big one's limit
        label = f"{label} [case {inputs['case']}]"
        who = f"the program (case {inputs['case']}: {' '.join(map(str, [Path(binary).name, *(args or [])]))})"
    timeout = run_timeout(state, inputs, label)
    run = traced_run(task, state, binary, args, timeout=timeout, label=label, naive_sink=run_cache.setdefault("naive", []))
    run_cache["exec" + key] = run
    note = None
    if not run.success:
        why = f"timed out after {timeout:g}s ({RAISE_TIMEOUT})" if run.timed_out else describe_exit(run.exit_code)
        note = f"{who} {why}" + (f"; stderr:\n{run.stderr[:2000]}" if run.stderr.strip() else "")
    run_cache["run" + key] = (run.stdout, note)
    return run_cache["run" + key]


def _stdout_of(output: Any) -> str | None:
    return output["stdout"] if isinstance(output, dict) and "stdout" in output else None


def _resolve_text(task: "Task", state: "ExecutionState", result: "TaskResult", value: str, run_cache: dict[str, Any],
                  spec: ValidationSpec | None = None) -> tuple[str, str | None]:
    """A ComparisonSpec value as (text, note). "$run_output" is the stdout this result captured,
    else the target built and run now (with the case's own args for a named case), else a
    rerun of the latest `run` tool call; any other value is a project file, or literal text
    when no such file exists."""
    if value != "$run_output":
        path = Path(state.project.root_dir) / value
        return (path.read_text() if path.exists() else value), None
    named_case = spec is not None and "args" in (spec.config or {})
    if not named_case and (stdout := _stdout_of(result.output)) is not None:
        return stdout, None
    if (inputs := run_target_inputs(task, state)) is not None:
        return _run_now(task, state, case_inputs(inputs, spec), run_cache)
    for done in [*reversed(result.child_results), *reversed(list(state.completed_tasks.values()))]:
        if _stdout_of(done.output) is not None and "binary_path" in done.output:
            rerun = run_binary(done.output["binary_path"], done.output.get("args") or [], cwd=state.project.root_dir)
            return rerun.stdout, None
    return "", f"no program was run: {NO_TARGET}"


ALIGNED_HINT_LINES = 12
"""At most this many differing output lines are paired with their input lines."""


def aligned_input_hint(task: "Task", state: "ExecutionState", actual_text: str, expected_text: str, args: list | None = None) -> str:
    """When the output has one line per line of an input file the program ran on (e.g. one
    answer per query; `args`, default the program's own), the first wrong lines next to the
    inputs that produced them; else "". A bare "line 2 differs" does not tell a model which
    query to trace."""
    try:
        actual, expected = actual_text.strip().splitlines(), expected_text.strip().splitlines()
        if not expected or len(actual) != len(expected):
            return ""
        root = Path(state.project.root_dir)
        for arg in (args if args is not None else (run_target_inputs(task, state) or {}).get("args")) or []:
            path = root / str(arg)  # an absolute arg replaces root
            if not path.is_file() or path.stat().st_size > 2_000_000:
                continue
            lines = [line for line in path.read_text(errors="replace").splitlines() if line.strip()]
            if len(lines) != len(expected):
                continue
            rows = [
                f"  line {i + 1}: input `{lines[i]}` -> expected `{e}`, got `{a}`"
                for i, (a, e) in enumerate(zip(actual, expected))
                if a.strip() != e.strip()
            ]
            if not rows:
                return ""
            more = f"\n  ... and {len(rows) - ALIGNED_HINT_LINES} more" if len(rows) > ALIGNED_HINT_LINES else ""
            head = f"Each output line answers the same line of the input {path.name}; the wrong ones (trace these inputs through the code):\n"
            return head + "\n".join(rows[:ALIGNED_HINT_LINES]) + more
    except Exception as exc:  # a hint must never break validation
        print(f"harness: could not pair wrong output lines with input lines ({type(exc).__name__}: {exc})")
    return ""


def _check_exit(spec: ValidationSpec, task: "Task", state: "ExecutionState", run_cache: dict[str, Any]) -> "ValidationResult":
    """RUN: builds and runs the target (shared with "$run_output") and passes iff it finished
    in time with the expected exit code."""
    inputs = run_target_inputs(task, state)
    if inputs is None:
        return _result(spec, False, f"no program to run: {NO_TARGET}")
    try:
        expected = int(spec.config.get("exit_code", 0))
    except (TypeError, ValueError):
        return _result(spec, False, f"malformed run config: exit_code {spec.config.get('exit_code')!r} is not an integer")
    inputs = case_inputs(inputs, spec)
    _, note = _run_now(task, state, inputs, run_cache)
    run = run_cache.get("exec" + _case_key(inputs))
    if run is None:  # the build failed, so nothing ran
        return _result(spec, False, note)
    passed = not run.timed_out and run.exit_code == expected
    detail = None
    if not passed:
        why = f"timed out ({RAISE_TIMEOUT})" if run.timed_out else describe_exit(run.exit_code)
        who = f"the program (case {inputs['case']})" if inputs.get("case") else "the program"
        detail = f"{who} {why}, expected exit code {expected}"
        detail += f"; stderr:\n{run.stderr[-2000:]}" if run.stderr.strip() else ""
    outputs = spec.config.get("outputs") or []
    root = Path(state.project.root_dir)
    missing = [str(p) for p in outputs if not (root / str(p)).exists()]
    if missing:  # a program that exits 0 but leaves its files elsewhere has not done its job
        notes = [missing_file_note(root, p, "output file") for p in missing]
        detail = "\n".join([*([detail] if detail else []), "the program must write these files, relative to the folder it runs in:", *notes])
        passed = False
    unmatched = stderr_unmatched(spec.config.get("stderr") or [], run.stderr)
    if unmatched and not run.timed_out:
        who = f"the program (case {inputs['case']})" if inputs.get("case") else "the program"
        tail = run.stderr.strip()[-1500:]
        detail = "\n".join([*([detail] if detail else []),
                            f"{who} must print on stderr a line matching each of: " + ", ".join(f"`{p}`" for p in unmatched)
                            + (f"; its stderr ended with:\n{tail}" if tail else "; its stderr was empty")])
        passed = False
    data = {"exit_code": run.exit_code, "timed_out": run.timed_out}
    if outputs:
        data["missing_outputs"] = missing
    if spec.config.get("stderr"):
        data["stderr_unmatched"] = unmatched
    return _result(spec, passed, detail, data)


def stderr_unmatched(patterns: list[str], stderr: str) -> list[str]:
    """The patterns no line of `stderr` matches (re.search per line, so `^`/`$` anchor a line)."""
    lines = stderr.splitlines()
    out = []
    for pattern in patterns:
        try:
            regex = re.compile(pattern)
        except re.error:  # resolve_stage rejects bad ones; a planner-written spec may still have one
            out.append(pattern)
            continue
        if not any(regex.search(line) for line in lines):
            out.append(pattern)
    return out


def _compare(spec: ValidationSpec, task: "Task", result: "TaskResult", state: "ExecutionState", run_cache) -> "ValidationResult":
    try:  # the config is as often model-written as hand-written: a bad one fails this check only
        comparison = ComparisonSpec.model_validate(spec.config)
    except ValidationError as exc:
        return _result(spec, False, f"malformed compare_output config: {exc}")
    root = Path(state.project.root_dir)
    if looks_like_path(comparison.expected) and not (root / comparison.expected).exists():
        # Comparing with the file's name as literal text would always fail, and tell the model
        # nothing: the expected file is missing (an earlier stage did not write it).
        detail = missing_file_note(root, comparison.expected, "the expected-output file")
        state.tracer.emit(ComparisonStartEvent(task_id=task.id, mode=comparison.mode.value))
        state.tracer.emit(ComparisonResultEvent(task_id=task.id, passed=False, detail=detail))
        return _result(spec, False, detail)
    actual, actual_note = _resolve_text(task, state, result, comparison.actual, run_cache, spec)
    expected, expected_note = _resolve_text(task, state, result, comparison.expected, run_cache, spec)
    state.tracer.emit(ComparisonStartEvent(task_id=task.id, mode=comparison.mode.value))
    outcome = compare(comparison, actual, expected)
    detail = outcome.detail
    if not outcome.passed:  # why there was no/wrong output (build failure, crash) comes first
        case_args = spec.config.get("args") if "args" in spec.config else None
        hint = "" if actual_note else aligned_input_hint(task, state, actual, expected, case_args)
        case = spec.config.get("case")
        head = f"case {case} (arguments: {' '.join(map(str, case_args or []))}):" if case else None
        detail = "\n".join(p for p in (head, actual_note, expected_note, outcome.detail, hint) if p) or None
    state.tracer.emit(ComparisonResultEvent(task_id=task.id, passed=outcome.passed, detail=detail))
    return _result(spec, outcome.passed, detail, {"compare": outcome.data} if outcome.data else {})


def _check_speedup(spec: ValidationSpec, task: "Task", result: "TaskResult", state: "ExecutionState") -> "ValidationResult":
    """A min_speedup goal, for any agent: the program as it is now (the measurement an
    optimize_code task just took, else timed here) against the run's first measurement, the
    program before the first attempt (state.first_measurements)."""
    from cppagent.modules.optimize_code import _measure  # imports this module

    inputs = run_target_inputs(task, state)
    if not inputs or inputs.get("command"):
        return _result(spec, False, "a speedup goal needs a CMake target to time (inputs.target_name)")
    output = result.output if isinstance(result.output, dict) else {}
    metric = spec.config.get("metric") or inputs.get("metric")
    if metric:
        inputs = {**inputs, "metric": metric}  # every measurement of this check reads the metric
    try:
        current = PerformanceResult.model_validate(output["performance"]) if output.get("performance") else None
        if current is None or (metric and current.metric_value is None and current.metric_error is None):
            current = _measure(task, state, inputs, phase="current")  # none yet, or one taken without the metric
    except RuntimeError as exc:
        return _result(spec, False, f"the program could not be timed: {exc}")
    binary = binary_from(state.project.root_dir, inputs)
    baseline = state.first_measurements.get(binary)
    notes: list[str] = []
    if metric and baseline is not None and baseline.metric_value is None and current.metric_value is not None:
        # The unchanged program did not print the metric. The first attempt that prints it and
        # is no faster in wall time (timers only) gives the baseline's number.
        if not clearly_faster(current.runtime_ms, baseline.runtime_ms, noise_margin(baseline)):
            baseline = baseline.model_copy(update={"metric_value": current.metric_value, "metric_samples": current.metric_samples,
                                                   "metric_error": None, "stderr": current.stderr})
            state.first_measurements[binary] = baseline
            notes.append(f"The baseline's metric ({current.metric_value:g} ms) was taken from this attempt, which prints it and is "
                         "no faster than the unchanged program; from now on every attempt is compared with that number.")
    outcome = evaluate_performance(spec, current, baseline)
    if not outcome.passed and baseline is not None and _just_short(spec, current, baseline, metric):
        try:  # within the noise of the goal: one more measurement, the better one counts
            again = _measure(task, state, inputs, phase="current")
            if (again.value(metric) or float("inf")) < (current.value(metric) or float("inf")):
                current = again
            outcome = evaluate_performance(spec, current, baseline)
            notes.append("Measured twice, as the first result was within the noise of the goal.")
        except RuntimeError as exc:
            notes.append(f"A second measurement failed: {exc}")
    detail = " ".join([outcome.detail, *notes])
    data = {"current": current.model_dump(), "baseline": baseline.model_dump() if baseline else None}
    return _result(spec, outcome.passed, detail, data)


def _just_short(spec: ValidationSpec, current: PerformanceResult, baseline: PerformanceResult, metric: dict | None) -> bool:
    """Whether `current` misses the speed goal by less than its measurement noise."""
    try:
        before = baseline.value(metric) if metric and baseline.metric_value is not None else baseline.runtime_ms
        now = current.value(metric) if metric and baseline.metric_value is not None else current.runtime_ms
        if not before or not now:
            return False
        goal = float(spec.config["min_speedup"])
        return goal / (1 + noise_margin(current, metric if baseline.metric_value is not None else None)) <= before / now < goal
    except Exception as exc:  # a hint for one more measurement only
        print(f"harness: could not compare the speedup with the goal ({type(exc).__name__}: {exc})")
        return False


def _dispatch(spec: ValidationSpec, task: "Task", result: "TaskResult", state: "ExecutionState", run_cache) -> "ValidationResult":
    if spec.type == ValidationType.COMPILE:
        if names_command(task, state) and not (Path(state.project.root_dir) / "CMakeLists.txt").exists():
            # a planner may attach a build check to work on a program that is not built (e.g. python3 setup.py)
            return _result(spec, True, "nothing to build: the task runs a command, not a CMake target")
        compiled = run_cache["compile"] = traced_build(task, state, clean=spec.config.get("clean", True))
        detail = None if compiled.success else format_compile_errors(compiled.errors)
        return _result(spec, compiled.success, detail, {"compile": compiled.model_dump()})
    if spec.type in (ValidationType.COMPARE_OUTPUT, ValidationType.TEST):
        return _compare(spec, task, result, state, run_cache)
    if spec.type == ValidationType.RUN:
        return _check_exit(spec, task, state, run_cache)
    if spec.type == ValidationType.PERFORMANCE:
        if spec.config.get("min_speedup") is None:
            return _result(spec, False, "malformed performance check: set min_speedup (the speed goal), e.g. {\"min_speedup\": 2}")
        return _check_speedup(spec, task, result, state)
    return _result(spec, False, f"unsupported validation type: {spec.type!r}")
