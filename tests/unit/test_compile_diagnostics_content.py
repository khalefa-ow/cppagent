"""Regression tests for the diagnostics-content bug: a compile failure's
ValidationResult.detail (and the repair task built from it) must carry real compiler
error text (file/line/message), not just an error count."""

from pathlib import Path

import pytest

from cppagent.project.cpp_project import CPPProject
from cppagent.result import TaskResult, ValidationResult
from cppagent.runtime.planner import maybe_create_repair_task
from cppagent.task import Task, TaskType
from cppagent.validation.compile import CompileError, format_compile_errors
from cppagent.validation.harness import ValidationSpec, ValidationType, validate_task_result

from tests.fakes import build_test_state


def test_format_compile_errors_caps_and_summarizes():
    errors = [
        CompileError(file="src/foo.cpp", line=i, column=1, message=f"error number {i}", raw=f"raw {i}")
        for i in range(20)
    ]
    text = format_compile_errors(errors, max_errors=8)
    lines = text.splitlines()
    assert len(lines) == 9  # 8 errors + trailer
    assert lines[-1] == "... and 12 more error(s)"
    assert "src/foo.cpp:0" in lines[0]
    assert "error number 0" in lines[0]


def test_format_compile_errors_falls_back_to_raw_when_no_file_line():
    errors = [CompileError(file=None, line=None, column=None, message="ld error", raw="/usr/bin/ld: undefined ref")]
    text = format_compile_errors(errors)
    assert text == "/usr/bin/ld: undefined ref"


def test_format_compile_errors_empty_list():
    assert format_compile_errors([]) == ""


@pytest.mark.requires_cmake
def test_dispatch_compile_detail_contains_file_line_message(tiny_cpp_project):
    math_utils = Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    content = math_utils.read_text()
    math_utils.write_text(content.replace("int total = 0;", "int total = 0 /* missing semicolon */"))

    project = CPPProject(root_dir=tiny_cpp_project)
    state = build_test_state(project)
    task = Task(id="1", description="t", validation=[ValidationSpec(type=ValidationType.COMPILE)])
    result = TaskResult(task_id="1", success=True)

    validation_results = validate_task_result(task, result, state)

    assert len(validation_results) == 1
    vr = validation_results[0]
    assert vr.passed is False
    assert "math_utils.cpp" in vr.detail
    # a real compiler message survives (not just a bare count like "1 compile error(s)")
    assert "compile error(s)" not in vr.detail
    assert any(ch.isdigit() for ch in vr.detail)  # a line number is present


def test_maybe_create_repair_task_diagnostics_text_has_real_content(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    state = build_test_state(project)

    spec = ValidationSpec(type=ValidationType.COMPILE)
    vr = ValidationResult(
        spec=spec,
        passed=False,
        detail="src/math_utils.cpp:5:9: error: expected ';' before 'int'",
    )
    task = Task(id="1", description="generate something", type=TaskType.GENERATE_CODE, max_attempts=2)
    result = TaskResult(task_id="1", success=False, validation_results=[vr])

    repair_task = maybe_create_repair_task(task, result, state)

    assert repair_task is not None
    assert repair_task.type == TaskType.FIX_CODE
    assert "src/math_utils.cpp:5:9" in repair_task.metadata["diagnostics"]
    assert "expected ';'" in repair_task.metadata["diagnostics"]


@pytest.mark.requires_cmake
def test_implicated_symbols_resolves_after_real_repair_flow(tiny_cpp_project):
    """End-to-end proof the dead pipe is fixed: a real compile failure, run through
    validate_task_result -> maybe_create_repair_task -> implicated_symbols_from_diagnostics,
    now actually finds the implicated function."""
    from cppagent.modules.fix_code import implicated_symbols_from_diagnostics

    math_utils = Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    content = math_utils.read_text()
    math_utils.write_text(content.replace("int total = 0;", "int total = 0 /* missing semicolon */"))

    project = CPPProject(root_dir=tiny_cpp_project)
    state = build_test_state(project)
    task = Task(id="1", description="t", validation=[ValidationSpec(type=ValidationType.COMPILE)], max_attempts=2)
    result = TaskResult(task_id="1", success=True)
    result.validation_results = validate_task_result(task, result, state)
    result.success = all(v.passed for v in result.validation_results)
    assert result.success is False

    repair_task = maybe_create_repair_task(task, result, state)
    assert repair_task is not None

    implicated = implicated_symbols_from_diagnostics(state, repair_task.metadata["diagnostics"])
    assert any(i.name == "sum_range" for i in implicated)
