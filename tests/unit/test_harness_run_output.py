from pathlib import Path

import pytest

from cppagent.project.cpp_project import CPPProject
from cppagent.result import TaskResult
from cppagent.state import ExecutionState
from cppagent.task import Task
from cppagent.tools.registry import ToolRegistry
from cppagent.tools.runtime import register_default_tools
from cppagent.validation.compare import ComparisonMode, ComparisonSpec
from cppagent.validation.harness import ValidationSpec, ValidationType, validate_task_result

COMPARE = ValidationSpec(
    type=ValidationType.COMPARE_OUTPUT,
    config=ComparisonSpec(mode=ComparisonMode.EXACT, actual="$run_output", expected="gold_output.txt").model_dump(),
)


@pytest.mark.requires_cmake
def test_run_output_reruns_latest_binary_after_a_fix(tiny_cpp_project):
    """A repair task's result carries no stdout; validating it must reflect the FIXED
    program, not the stale stdout of the run that happened before the fix."""
    project = CPPProject(root_dir=tiny_cpp_project)
    state = ExecutionState(run_id="r1", root_task=Task(id="1", description="root"), project=project)
    registry = ToolRegistry()
    register_default_tools(registry)
    state.tool_registry = registry

    assert project.validate().success
    run_out = registry.call("run", {"target_name": "tiny_app"}, Task(id="1.1", description="run"), state)
    assert run_out["stdout"] == "45\n"  # the seeded off-by-one bug
    state.completed_tasks["1.1"] = TaskResult(task_id="1.1", success=True, output=run_out)

    src = Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    src.write_text(src.read_text().replace("i < b", "i <= b"))
    assert project.validate().success

    repair_result = TaskResult(task_id="1.2", success=True, output={"patch": {"file_path": "src/math_utils.cpp"}})
    (vr,) = validate_task_result(Task(id="1.2", description="fix", validation=[COMPARE]), repair_result, state)
    assert vr.passed, vr.detail


def test_run_output_is_empty_not_the_result_payload_when_nothing_ran(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    state = ExecutionState(run_id="r1", root_task=Task(id="1", description="root"), project=project)
    result = TaskResult(task_id="1", success=True, output={"passed": False})
    (vr,) = validate_task_result(Task(id="1", description="x", validation=[COMPARE]), result, state)
    assert not vr.passed
    assert "passed" not in (vr.detail or "")
