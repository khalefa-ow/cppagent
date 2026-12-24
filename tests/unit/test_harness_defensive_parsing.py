"""Regression test: a COMPARE_OUTPUT ValidationSpec.config is LLM-authored data (produced
by the planner) at least as often as it's hand-written, so a shape that doesn't conform to
ComparisonSpec must fail that one validation cleanly rather than crashing the whole run.
Found via a live run against a real model, where the planner emitted
config={"expected": "55"} (missing mode/actual)."""

from cppagent.project.cpp_project import CPPProject
from cppagent.result import TaskResult
from cppagent.task import Task, TaskType
from cppagent.validation.harness import ValidationSpec, ValidationType, validate_task_result

from tests.fakes import build_test_state


def test_malformed_compare_output_config_fails_cleanly_instead_of_crashing(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    state = build_test_state(project)

    task = Task(
        id="1",
        description="t",
        type=TaskType.GENERIC,
        validation=[ValidationSpec(type=ValidationType.COMPARE_OUTPUT, config={"expected": "55"})],
    )
    result = TaskResult(task_id="1", success=True)

    validation_results = validate_task_result(task, result, state)

    assert len(validation_results) == 1
    assert validation_results[0].passed is False
    assert "malformed compare_output config" in validation_results[0].detail
