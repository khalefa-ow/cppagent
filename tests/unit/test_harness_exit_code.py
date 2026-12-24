"""The RUN validation: the program must finish in time with the expected exit code."""

import sys
from pathlib import Path

import pytest

from cppagent.project.cpp_project import CPPProject
from cppagent.result import TaskResult
from cppagent.state import ExecutionState
from cppagent.task import Task
from cppagent.validation.compare import ComparisonMode, ComparisonSpec
from cppagent.validation.harness import ValidationSpec, ValidationType, validate_task_result

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "usecase"))
import run_task  # noqa: E402

COMPARE = ValidationSpec(
    type=ValidationType.COMPARE_OUTPUT,
    config=ComparisonSpec(mode=ComparisonMode.EXACT, actual="$run_output", expected="45\n").model_dump(),
)


def run_check(code: int = 0) -> ValidationSpec:
    return ValidationSpec(type=ValidationType.RUN, config={"exit_code": code})


def validate(root: str, specs: list[ValidationSpec], inputs: dict | None = None):
    inputs = {"target_name": "tiny_app"} if inputs is None else inputs
    task = Task(id="1", description="x", inputs=inputs, validation=specs)
    state = ExecutionState(run_id="r1", root_task=task, project=CPPProject(root_dir=root))
    return validate_task_result(task, TaskResult(task_id="1", success=True), state)


def set_exit(root: str, statement: str) -> None:
    main = Path(root) / "src" / "main.cpp"
    main.write_text(main.read_text().replace("return 0;", statement))


@pytest.mark.requires_cmake
def test_normal_exit_passes(tiny_cpp_project):
    results = validate(tiny_cpp_project, [run_check(0)])
    assert [r.passed for r in results] == [True]
    assert results[0].data == {"exit_code": 0, "timed_out": False}


@pytest.mark.requires_cmake
def test_nonzero_exit_fails_even_when_the_output_matches(tiny_cpp_project):
    set_exit(tiny_cpp_project, 'std::cerr << "boom" << std::endl; return 3;')
    compare, run = validate(tiny_cpp_project, [COMPARE, run_check(0)])
    assert compare.passed
    assert not run.passed
    assert "exited with code 3, expected exit code 0" in run.detail and "boom" in run.detail


@pytest.mark.requires_cmake
def test_other_expected_code(tiny_cpp_project):
    set_exit(tiny_cpp_project, "return 3;")
    (run,) = validate(tiny_cpp_project, [run_check(3)])
    assert run.passed


@pytest.mark.requires_cmake
def test_timeout_fails(tiny_cpp_project):
    set_exit(tiny_cpp_project, "while (true) {} return 0;")
    (run,) = validate(tiny_cpp_project, [run_check(0)], {"target_name": "tiny_app", "timeout": 1})
    assert not run.passed and "timed out" in run.detail


@pytest.mark.requires_cmake
def test_build_failure_fails(tiny_cpp_project):
    set_exit(tiny_cpp_project, "return 0 }")
    compile_, run = validate(tiny_cpp_project, [ValidationSpec(type=ValidationType.COMPILE), run_check(0)])
    assert not compile_.passed and not run.passed
    assert "build failed" in run.detail


def test_no_target_fails(tmp_path):
    (run,) = validate(str(tmp_path), [run_check(0)], inputs={})
    assert not run.passed and "no program to run" in run.detail


def stage(**overrides):
    s = {key: None for key in run_task.STAGE_KEYS} | {"args": [], "compare": "exact", "max_attempts": 3}
    return s | {"task": "t", "target": "app"} | overrides


def test_run_task_stage_with_exit_code_only():
    task = run_task.make_task(run_task.resolve_stage(stage(exit_code=0), 1))
    assert [v.type for v in task.validation] == [ValidationType.COMPILE, ValidationType.RUN]
    assert task.validation[1].config == {"exit_code": 0}


def test_run_task_without_exit_code_does_not_run():
    task = run_task.make_task(run_task.resolve_stage(stage(), 1))
    assert [v.type for v in task.validation] == [ValidationType.COMPILE]


@pytest.mark.parametrize("overrides", [{"exit_code": 0, "target": None}, {"exit_code": "0"}, {"exit_code": True}])
def test_run_task_rejects_bad_exit_code(overrides):
    with pytest.raises(SystemExit):
        run_task.resolve_stage(stage(**overrides), 1)
