from pathlib import Path

import pytest

from cppagent.llm.signatures import Prediction
from cppagent.plan import Plan
from cppagent.project.cpp_project import CPPProject
from cppagent.runtime.runner import run_task
from cppagent.task import Task, TaskType
from cppagent.validation.harness import ValidationSpec, ValidationType

from tests.fakes import build_test_state, FakeLM


def _break_compile(tiny_cpp_project: str) -> None:
    math_utils = Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    content = math_utils.read_text()
    math_utils.write_text(content.replace("int total = 0;", "int total = 0 /* syntax error, no semicolon */"))


def _find_symbol_leaf(task_id: str) -> Plan:
    return Plan(task_id=task_id, is_leaf=True, direct_tool="find_symbol", direct_tool_args={"name": "sum_range"})


@pytest.mark.requires_cmake
def test_repair_task_created_with_correct_type_and_metadata_on_compile_failure(tiny_cpp_project):
    _break_compile(tiny_cpp_project)
    project = CPPProject(root_dir=tiny_cpp_project)
    planner_lm = FakeLM()
    state = build_test_state(project, planner_lm=planner_lm)

    task = Task(
        id="1",
        description="do something that won't fix the compile error",
        type=TaskType.GENERIC,
        allowed_tools=["find_symbol"],
        validation=[ValidationSpec(type=ValidationType.COMPILE)],
        max_attempts=2,
    )
    planner_lm.queue(Prediction(output=_find_symbol_leaf("1")))  # root: succeeds as a tool call, but compile still fails
    planner_lm.queue(Prediction(output=_find_symbol_leaf("1.1")))  # repair task: also doesn't fix anything

    result = run_task(task, state)

    assert result.success is False
    assert "1.1" in state.task_registry
    repair_task = state.task_registry["1.1"]
    assert repair_task.type == TaskType.FIX_CODE
    assert repair_task.attempt == 2
    assert repair_task.metadata["origin"] == "repair_of:1"
    assert repair_task.metadata["diagnostic_kind"] == "compile_error"
    # repair inherited the same allowed_tools — never widened
    assert repair_task.allowed_tools == ["find_symbol"]
    # repair's own attempt(2) >= its max_attempts(2), so no repair-of-repair was spawned
    assert "1.1.1" not in state.task_registry


@pytest.mark.requires_cmake
def test_repair_failing_again_leaves_original_failure_standing_no_infinite_loop(tiny_cpp_project):
    _break_compile(tiny_cpp_project)
    project = CPPProject(root_dir=tiny_cpp_project)
    planner_lm = FakeLM()
    state = build_test_state(project, planner_lm=planner_lm)

    task = Task(
        id="1",
        description="attempt a fix that won't work",
        type=TaskType.GENERIC,
        allowed_tools=["find_symbol"],
        validation=[ValidationSpec(type=ValidationType.COMPILE)],
        max_attempts=2,
    )
    planner_lm.queue(Prediction(output=_find_symbol_leaf("1")))
    # repair task's own plan explicitly declines to attempt anything
    planner_lm.queue(Prediction(output=Plan(task_id="1.1", is_leaf=True, direct_tool=None)))

    result = run_task(task, state)

    assert result.success is False
    assert result.task_id == "1"  # original result stands, not overwritten by the failed repair
    # exactly 2 planner calls total (root + repair) — no runaway recursion
    assert len(planner_lm.calls) == 2


def test_no_repair_attempted_once_max_attempts_exhausted(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    planner_lm = FakeLM()
    state = build_test_state(project, planner_lm=planner_lm)

    task = Task(
        id="1",
        description="a task whose tool call itself raises",
        type=TaskType.GENERIC,
        allowed_tools=["get_dependencies"],
        # default max_attempts=1 — attempt(1) is never < max_attempts(1), so no repair possible
    )
    # A call missing its required argument raises — a genuine leaf-execution failure (an
    # exception), not just a validation-spec failure.
    planner_lm.queue(Prediction(output=Plan(task_id="1", is_leaf=True, direct_tool="get_dependencies")))

    result = run_task(task, state)

    assert result.success is False
    assert set(state.task_registry.keys()) == {"1"}
    assert len(planner_lm.calls) == 1


def test_invalid_plan_retry_reports_final_tool_error(tiny_cpp_project):
    from cppagent.plan import SubtaskSpec

    planner_lm = FakeLM()
    state = build_test_state(CPPProject(root_dir=tiny_cpp_project), planner_lm=planner_lm)
    task = Task(id="1", description="Create a project")
    planner_lm.queue(Prediction(output=Plan(task_id="1", is_leaf=True, direct_tool="generate_code")))
    planner_lm.queue(Prediction(output=Plan(
        task_id="1", is_leaf=False,
        subtasks=[SubtaskSpec(local_key="implement", type=TaskType.GENERATE_CODE,
                              description="Write the C++ sources", allowed_tools=["inspect_code"])],
    )))

    result = run_task(task, state)

    assert not result.success
    assert "references nonexistent tool 'inspect_code'" in result.error
    assert len(planner_lm.calls) == 2
    correction = "\n".join(m["content"] for m in planner_lm.calls[1]["messages"])
    assert "rather than using the task type as a tool name" in correction
