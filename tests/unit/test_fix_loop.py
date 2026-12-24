"""The fix loop: while build/run/output checks fail, repairs are retried — each with the
latest failure and the earlier attempts — until one passes or max_attempts is used up."""

from pathlib import Path

import pytest

from cppagent.project.cpp_project import CPPProject
from cppagent.result import TaskResult
from cppagent.runtime.runner import run_task
from cppagent.task import Task, TaskType
from cppagent.validation.compare import ComparisonMode, ComparisonSpec
from cppagent.validation.harness import ValidationSpec, ValidationType

from tests.fakes import FakeLM, build_test_state

VALIDATION = [
    ValidationSpec(type=ValidationType.COMPILE),
    ValidationSpec(
        type=ValidationType.COMPARE_OUTPUT,
        config=ComparisonSpec(mode=ComparisonMode.EXACT, actual="$run_output", expected="gold_output.txt").model_dump(),
    ),
]


def _setup(tiny_cpp_project, fixes):
    """Root generate_code does nothing (so the seeded bug fails the check); the k-th fix_code
    call applies fixes[k] to src/math_utils.cpp (None = leave it)."""
    state = build_test_state(CPPProject(root_dir=tiny_cpp_project), planner_lm=FakeLM())
    src = Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    seen: list[Task] = []
    state.task_handlers[TaskType.GENERATE_CODE] = lambda t, st: TaskResult(task_id=t.id, success=True)

    def fix(t, st):
        seen.append(t)
        change = fixes[len(seen) - 1]
        if change is not None:
            src.write_text(src.read_text().replace(*change))
        return TaskResult(task_id=t.id, success=True)

    state.task_handlers[TaskType.FIX_CODE] = fix
    return state, seen


def _root(max_attempts):
    return Task(
        id="1", type=TaskType.GENERATE_CODE, description="make it print 55", inputs={"target_name": "tiny_app"},
        validation=VALIDATION, max_attempts=max_attempts,
    )


@pytest.mark.requires_cmake
def test_repairs_until_the_checks_pass(tiny_cpp_project):
    fixes = [None, ("return total;", "return total"), ("return total", "return total;")]  # no-op, break build, undo
    fixes.append(("i < b", "i <= b"))  # the real fix
    state, seen = _setup(tiny_cpp_project, fixes)

    result = run_task(_root(max_attempts=5), state)

    assert result.success and result.task_id == "1" and result.attempt == 5
    assert [t.id for t in seen] == ["1.1", "1.2", "1.3", "1.4"]  # siblings, not nested
    assert [t.attempt for t in seen] == [2, 3, 4, 5]
    assert all(t.max_attempts == t.attempt for t in seen)  # a repair never repairs itself
    # attempt 3 is told about the build failure caused by attempt 2, and the history so far
    assert "Latest failure:\n[compile]" in seen[2].description
    first, second = seen[2].metadata["previous_attempts"]
    assert first.startswith("attempt 1: compare_output: expected '55', got '45'; attempt 2 ")
    assert "stayed EXACTLY the same" in first  # the no-op repair is called out as one
    assert second.startswith("attempt 2: compare_output: expected '55', got '45'; attempt 3 changed ")
    assert "EXACTLY" not in second  # breaking the build did change the failure
    assert seen[3].metadata["previous_attempts"][-1].startswith("attempt 3: compile:")


@pytest.mark.requires_cmake
def test_stops_at_max_attempts_with_the_latest_failure(tiny_cpp_project):
    state, seen = _setup(tiny_cpp_project, [None, None, None])

    result = run_task(_root(max_attempts=3), state)

    assert not result.success and result.task_id == "1" and result.attempt == 3
    assert [t.id for t in seen] == ["1.1", "1.2"]
    assert any(not v.passed and v.spec.type == ValidationType.COMPARE_OUTPUT for v in result.validation_results)


@pytest.mark.requires_cmake
def test_max_attempts_one_means_no_repair(tiny_cpp_project):
    state, seen = _setup(tiny_cpp_project, [])
    assert not run_task(_root(max_attempts=1), state).success
    assert seen == []


def test_repair_loop_uses_the_next_model_of_the_ladder_each_try(tiny_cpp_project):
    from cppagent.llm.models import ModelRegistry
    from cppagent.project.cpp_project import CPPProject
    from cppagent.result import TaskResult
    from cppagent.runtime.agent_base import repair_loop
    from cppagent.task import Task
    from tests.fakes import build_test_state

    state = build_test_state(CPPProject(root_dir=tiny_cpp_project))
    state.model_registry = ModelRegistry()
    state.model_registry.register_ladder(["x", "y", "z"])
    task = Task(id="1", description="d", max_attempts=3)
    seen = []

    def run_repair(repair):
        seen.append(state.model_registry.get("coder"))
        return TaskResult(task_id=repair.id, success=False, error="no")

    repair_loop(task, TaskResult(task_id="1", success=False, error="no"), state, run_repair)
    assert seen == ["y", "z"] and state.model_registry.get("coder") == "x"
