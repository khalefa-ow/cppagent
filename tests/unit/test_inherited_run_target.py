"""Tasks that run the program (optimize_code's measurements, the `run` tool) find the target
on an ancestor or the root when the planner-created task names none."""

import stat

import pytest

from cppagent.modules.optimize_code import _measure, handle_optimize_code
from cppagent.project.cpp_project import CPPProject
from cppagent.task import Task, TaskType

from tests.fakes import build_test_state


@pytest.fixture
def state(tmp_path):
    binary = tmp_path / "build" / "prog"
    binary.parent.mkdir()
    binary.write_text('#!/bin/sh\necho "args: $@"\n')
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    state = build_test_state(CPPProject(root_dir=str(tmp_path)))
    state.root_task = Task(id="1", description="root", inputs={"target_name": "prog", "args": ["a", "b"]})
    state.task_registry["1"] = state.root_task
    return state


def _child(state, type=TaskType.OPTIMIZE_CODE, inputs=None) -> Task:
    child = Task(id="1.1", parent_id="1", description="child", type=type, inputs=inputs or {})
    state.task_registry[child.id] = child
    return child


def test_optimize_measure_uses_target_from_root(state):
    from cppagent.validation.harness import run_target_inputs

    child = _child(state)
    result = _measure(child, state, run_target_inputs(child, state), phase="baseline")
    assert result.iterations == 5


def test_optimize_without_any_target_fails_clearly(tmp_path):
    state = build_test_state(CPPProject(root_dir=str(tmp_path)))
    task = Task(id="1", description="x", type=TaskType.OPTIMIZE_CODE)
    with pytest.raises(ValueError, match="needs inputs.target_name"):
        handle_optimize_code(task, state)


def test_run_tool_inherits_target_and_args(state):
    child = _child(state, type=TaskType.GENERATE_CODE)
    out = state.tool_registry.call("run", {}, child, state)
    assert out["success"] and out["stdout"].strip() == "args: a b"


def test_run_tool_explicit_args_win(state):
    child = _child(state, type=TaskType.GENERATE_CODE)
    out = state.tool_registry.call("run", {"args": ["z"]}, child, state)
    assert out["stdout"].strip() == "args: z"


def test_timeout_input_is_honoured_and_reported(state):
    from cppagent.project.exec_runner import measure_performance

    sleeper = state.project.root_dir + "/build/slow"
    with open(sleeper, "w") as f:
        f.write("#!/bin/sh\nsleep 5\n")
    import os

    os.chmod(sleeper, 0o755)
    with pytest.raises(RuntimeError, match=r"timed out after 0\.3s"):
        measure_performance(sleeper, iterations=1, timeout=0.3)


def test_optimize_baseline_failure_is_a_failed_task_not_a_crash(state):
    state.root_task.inputs["timeout"] = 0.3
    with open(state.project.root_dir + "/build/prog", "w") as f:
        f.write("#!/bin/sh\nsleep 5\n")
    child = _child(state)
    result = handle_optimize_code(child, state)
    assert not result.success and "timed out after 0.3s" in result.error


def test_run_tool_inherits_timeout(state):
    state.root_task.inputs["timeout"] = 0.3
    with open(state.project.root_dir + "/build/prog", "w") as f:
        f.write("#!/bin/sh\nsleep 5\n")
    out = state.tool_registry.call("run", {}, _child(state, type=TaskType.GENERATE_CODE), state)
    assert out["timed_out"]


def test_repair_task_keeps_run_settings_and_reports_failed_subtasks(state):
    from cppagent.result import TaskResult
    from cppagent.runtime.planner import maybe_create_repair_task

    root = state.root_task
    root.inputs.update({"timeout": 600, "iterations": 1})
    failed_child = TaskResult(task_id="1.1", success=False, error="the patches did not apply")
    result = TaskResult(task_id="1", success=False, child_results=[failed_child])
    repair = maybe_create_repair_task(root, result, state)
    assert repair.inputs["timeout"] == 600 and repair.inputs["iterations"] == 1
    assert "[subtask 1.1] the patches did not apply" in repair.metadata["diagnostics"]


def test_first_run_is_the_naive_run_and_ratio_limits_the_next(state):
    from cppagent.validation.harness import run_timeout, traced_run

    root = state.root_task
    root.inputs.update({"timeout": 600, "timeout_ratio": 2})
    binary = str(state.project.root_dir) + "/build/prog"
    assert run_timeout(state, root.inputs, binary) == 600
    assert traced_run(root, state, binary, []).success
    assert 0 < state.naive_seconds[binary] < 5
    assert run_timeout(state, root.inputs, binary) == 5.0  # floor: 2 x a few ms
