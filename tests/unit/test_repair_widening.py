"""A repair whose fix left the failure exactly the same rules out what it aimed at, and the
failure analyzer reads the source instead of guessing from the symptoms alone."""

from pathlib import Path

import pytest

from cppagent import CPPProject, Task
from cppagent.modules.fix_code import project_source
from cppagent.result import TaskResult, ValidationResult
from cppagent.runtime.agent_base import repair_loop, repair_outcome
from cppagent.validation.harness import ValidationSpec, ValidationType

from tests.fakes import build_test_state


def _failed(detail: str, output=None) -> TaskResult:
    spec = ValidationSpec(type=ValidationType.COMPARE_OUTPUT)
    return TaskResult(task_id="1", success=False, output=output,
                      validation_results=[ValidationResult(spec=spec, passed=False, detail=detail)])


def test_outcome_names_what_a_rejected_repair_aimed_at():
    text = repair_outcome(2, _failed("Q2: 0"), _failed("Q2: 0", {"implicated_symbols": ["sumRange", "rangeForOp"]}))
    assert "sumRange, rangeForOp" in text and "EXACTLY the same" in text


def test_repair_loop_passes_ruled_out_symbols_to_the_next_repair(tiny_cpp_project):
    state = build_test_state(CPPProject(tiny_cpp_project))
    task = Task(id="1", description="t", max_attempts=3)
    seen = []

    def run_repair(repair: Task) -> TaskResult:
        seen.append(list(repair.metadata["ruled_out_symbols"]))
        return _failed("Q2: 0", {"implicated_symbols": ["sumRange"] if len(seen) == 1 else ["encode"]})

    repair_loop(task, _failed("Q2: 0"), state, run_repair)
    assert seen == [[], ["sumRange"]]


def test_repair_loop_rules_nothing_out_when_the_failure_changed(tiny_cpp_project):
    state = build_test_state(CPPProject(tiny_cpp_project))
    task = Task(id="1", description="t", max_attempts=3)
    seen, details = [], iter(["Q2: 5", "Q2: 7"])

    def run_repair(repair: Task) -> TaskResult:
        seen.append(list(repair.metadata["ruled_out_symbols"]))
        return _failed(next(details), {"implicated_symbols": ["sumRange"]})

    repair_loop(task, _failed("Q2: 0"), state, run_repair)
    assert seen == [[], []]


def test_project_source_shows_small_projects_whole(tiny_cpp_project):
    state = build_test_state(CPPProject(tiny_cpp_project))
    source = project_source(state)
    assert "// =====" in source and "(" in source
    assert project_source(state, max_chars=10) == ""


@pytest.mark.requires_cmake
def test_probe_runs_on_the_failing_input_and_restores_the_file(tiny_cpp_project):
    from cppagent.llm.models import Role
    from cppagent.llm.signatures import Prediction
    from cppagent.modules.fix_code import DebugProbe, run_probe

    from tests.fakes import FakeLM

    project = CPPProject(tiny_cpp_project)
    state = build_test_state(project)
    lm = FakeLM()
    state.model_registry.register(Role.REPAIR, lm)
    main = Path(tiny_cpp_project) / "src" / "main.cpp"
    before = main.read_text()
    probed = before.replace("int main() {", 'int main() {\n    std::cerr << "PROBE sum_range(1,1)=" << sum_range(1, 1) << std::endl;')
    lm.queue(Prediction(output=DebugProbe(hypothesis="b is excluded", file_path="src/main.cpp", code=probed)))
    task = Task(id="1.2", description="fix", inputs={"target_name": "tiny_app"})
    state.task_registry[task.id] = task

    out = run_probe(task, state, "expected 55, got 45", project_source(state), [])

    assert "Hypothesis: b is excluded" in out and "PROBE sum_range(1,1)=0" in out
    assert main.read_text() == before


# -- baseline measured before any work on a speed task ----------------------------------------


@pytest.mark.requires_cmake
def test_speed_task_gets_a_measured_baseline_once(tiny_cpp_project):
    from cppagent.modules.optimize_code import BASELINE_NOTE, with_baseline

    state = build_test_state(CPPProject(tiny_cpp_project))
    task = Task(id="1", description="make it fast", inputs={"target_name": "tiny_app", "iterations": 1})
    state.task_registry[task.id] = task

    measured = with_baseline(task, state)
    assert BASELINE_NOTE in measured.description and "fastest of" in measured.description
    assert len(state.first_measurements) == 1

    child = Task(id="1.1", parent_id="1", description="rewrite it")
    state.task_registry[child.id] = child
    first = next(iter(state.first_measurements.values()))
    assert BASELINE_NOTE in with_baseline(child, state).description  # inherits the run's baseline
    assert next(iter(state.first_measurements.values())) is first  # not measured again


def test_task_not_judged_on_speed_is_left_alone(tiny_cpp_project):
    from cppagent.modules.optimize_code import with_baseline

    state = build_test_state(CPPProject(tiny_cpp_project))
    task = Task(id="1", description="fix the output", inputs={"target_name": "tiny_app"})
    state.task_registry[task.id] = task
    assert with_baseline(task, state) is task and not state.first_measurements
