import pytest

from cppagent.llm.signatures import Prediction
from cppagent.plan import Plan
from cppagent.project.cpp_project import CPPProject
from cppagent.runtime.runner import run_task
from cppagent.task import Task, TaskType
from cppagent.validation.harness import ValidationSpec, ValidationType

from tests.fakes import RecordingTracer, build_test_state, FakeLM


@pytest.mark.requires_cmake
def test_leaf_task_end_to_end_with_automatic_build_in_validation(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    planner_lm = FakeLM()
    tracer = RecordingTracer()
    state = build_test_state(project, planner_lm=planner_lm, tracer=tracer)

    task = Task(
        id="1",
        description="Find sum_range",
        type=TaskType.GENERIC,
        validation=[ValidationSpec(type=ValidationType.COMPILE)],
    )
    planner_lm.queue(
        Prediction(output=Plan(task_id="1", is_leaf=True, direct_tool="find_symbol", direct_tool_args={"name": "sum_range"}))
    )

    result = run_task(task, state)

    assert result.success is True
    event_types = [e.event for e in tracer.events]
    for expected in [
        "task.created",
        "task.start",
        "plan.request",
        "plan.created",
        "plan.validated",
        "tool.request",
        "tool.result",
        "validation.start",
        "compile.start",
        "compile.result",
        "validation.result",
        "task.finish",
    ]:
        assert expected in event_types, f"missing {expected} in {event_types}"

    # task.start must precede task.finish, and plan.request must precede plan.created
    assert event_types.index("task.start") < event_types.index("task.finish")
    assert event_types.index("plan.request") < event_types.index("plan.created")
    assert event_types.index("plan.created") < event_types.index("plan.validated")
    # the build is done by validation itself, not by a planned tool call
    assert event_types.index("validation.start") < event_types.index("compile.start") < event_types.index("validation.result")


def test_leaf_task_with_no_direct_tool_fails_cleanly(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    planner_lm = FakeLM()
    state = build_test_state(project, planner_lm=planner_lm)

    task = Task(id="1", description="Do something vague", type=TaskType.GENERIC)
    planner_lm.queue(Prediction(output=Plan(task_id="1", is_leaf=True, direct_tool=None)))

    result = run_task(task, state)
    assert result.success is False
    assert "no task-type handler" in result.error


def test_max_recursion_depth_is_enforced(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    planner_lm = FakeLM()
    state = build_test_state(project, planner_lm=planner_lm)
    state.max_recursion_depth = 8
    state.recursion_depth = 8  # already at the limit before this call

    task = Task(id="1", description="anything", type=TaskType.GENERIC)
    result = run_task(task, state)
    assert result.success is False
    assert "max_recursion_depth" in result.error
    # planner should never have been consulted once the depth cap was already hit
    assert planner_lm.calls == []
