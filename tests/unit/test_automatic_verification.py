"""Plans contain code work only; building, running and checking the output happen
automatically in validation, and code tasks run their handler without a planning call."""

from pathlib import Path

import pytest

from cppagent.llm.signatures import Prediction
from cppagent.plan import Plan, SubtaskSpec
from cppagent.project.context import CollectedContext
from cppagent.project.cpp_project import CPPProject
from cppagent.result import TaskResult
from cppagent.runtime.planner import Planner
from cppagent.runtime.runner import run_task
from cppagent.task import Task, TaskType
from cppagent.validation.compare import ComparisonMode, ComparisonSpec
from cppagent.validation.harness import ValidationSpec, ValidationType, validate_task_result

from tests.fakes import FakeLM, RecordingTracer, build_test_state

COMPILE = ValidationSpec(type=ValidationType.COMPILE)
COMPARE = ValidationSpec(
    type=ValidationType.COMPARE_OUTPUT,
    config=ComparisonSpec(mode=ComparisonMode.EXACT, actual="$run_output", expected="gold_output.txt").model_dump(),
)


def _fix_off_by_one(root: str) -> None:
    src = Path(root) / "src" / "math_utils.cpp"
    src.write_text(src.read_text().replace("i < b", "i <= b"))


@pytest.mark.requires_cmake
def test_run_output_builds_and_runs_the_root_target_automatically(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    tracer = RecordingTracer()
    state = build_test_state(project, tracer=tracer)
    state.root_task = Task(id="1", description="root", inputs={"target_name": "tiny_app"})
    state.task_registry["1"] = state.root_task
    # A repair task: no inputs of its own, finds the target through its parent.
    task = Task(id="1.1", parent_id="1", description="fix", validation=[COMPILE, COMPARE])
    result = TaskResult(task_id="1.1", success=True, output={"patch": {"file_path": "src/math_utils.cpp"}})

    compiled, compared = validate_task_result(task, result, state)
    assert compiled.passed and not compared.passed
    assert "-55" in compared.detail and "+45" in compared.detail  # the seeded off-by-one bug
    events = [e.event for e in tracer.events]
    assert events.count("compile.start") == 1  # "$run_output" reused the COMPILE spec's build
    assert "run.exec_result" in events and "comparison.result" in events

    _fix_off_by_one(tiny_cpp_project)
    assert all(v.passed for v in validate_task_result(task, result, state))


@pytest.mark.requires_cmake
def test_run_output_explains_a_failed_build(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    state = build_test_state(project)
    src = Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    src.write_text(src.read_text() + "\nthis is not C++;\n")
    task = Task(id="1", description="t", inputs={"target_name": "tiny_app"}, validation=[COMPARE])

    (vr,) = validate_task_result(task, TaskResult(task_id="1", success=True), state)
    assert not vr.passed
    assert vr.detail.startswith("the program was not run because the build failed")


def test_code_tasks_run_their_handler_without_a_planning_call(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    planner_lm = FakeLM()  # nothing queued: any planner call would fail the test
    state = build_test_state(project, planner_lm=planner_lm)
    ran = []
    state.task_handlers[TaskType.GENERATE_CODE] = lambda task, st: ran.append(task.id) or TaskResult(
        task_id=task.id, success=True
    )

    result = run_task(Task(id="1", description="write it", type=TaskType.GENERATE_CODE), state)
    assert result.success and ran == ["1"] and planner_lm.calls == []


@pytest.mark.requires_cmake
def test_plan_of_code_work_is_verified_and_repaired_automatically(tiny_cpp_project):
    """Root plans one generate_code subtask; the root's validation then builds, runs and
    compares by itself, and the mismatch becomes a fix_code repair — no compile/run/compare
    step is ever planned."""
    project = CPPProject(root_dir=tiny_cpp_project)
    planner_lm = FakeLM()
    tracer = RecordingTracer()
    state = build_test_state(project, planner_lm=planner_lm, tracer=tracer)
    root = Task(
        id="1", description="make it right", inputs={"target_name": "tiny_app"}, validation=[COMPILE, COMPARE], max_attempts=2
    )
    state.root_task = root
    planner_lm.queue(
        Prediction(
            output=Plan(
                task_id="1",
                is_leaf=False,
                subtasks=[SubtaskSpec(local_key="gen", type=TaskType.GENERATE_CODE, description="write the code")],
            )
        )
    )
    handled = []
    state.task_handlers[TaskType.GENERATE_CODE] = lambda t, st: handled.append(t.id) or TaskResult(task_id=t.id, success=True)

    def fix(t, st):
        handled.append(t.id)
        _fix_off_by_one(tiny_cpp_project)
        return TaskResult(task_id=t.id, success=True)

    state.task_handlers[TaskType.FIX_CODE] = fix

    result = run_task(root, state)

    assert result.success, result.error
    assert handled == ["1.1", "1.2"]  # generate_code, then the automatic fix_code repair
    assert len(planner_lm.calls) == 1  # only the root was planned
    by_task = {}
    for e in tracer.events:
        by_task.setdefault(e.task_id, []).append(e.event)
    assert "run.exec_result" in by_task["1"] and "run.exec_result" in by_task["1.2"]
    assert "tool.request" not in [e.event for e in tracer.events]


def test_planner_is_not_offered_verification_tools(tiny_cpp_project):
    planner_lm = FakeLM()
    state = build_test_state(CPPProject(root_dir=tiny_cpp_project), planner_lm=planner_lm)
    planner_lm.queue(Prediction(output=Plan(task_id="1", is_leaf=True)))
    Planner(lm=planner_lm).forward(Task(id="1", description="t"), CollectedContext(), state)
    prompt = "\n".join(m["content"] for m in planner_lm.calls[0]["messages"])
    tool_lines = [line for line in prompt.splitlines() if line.startswith("- ") and "— args:" in line]
    assert any(line.startswith("- find_symbol:") for line in tool_lines)
    assert not any(line.startswith(f"- {t}:") for line in tool_lines for t in ("compile", "run", "compare_output", "apply_patch"))
    assert "Do NOT plan compile, run, compare_output" in prompt
