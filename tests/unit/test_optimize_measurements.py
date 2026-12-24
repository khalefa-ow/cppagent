"""The optimizer is shown what was measured: the program's own stderr report and the run's baseline."""

from cppagent.modules.optimize_code import with_measurements
from cppagent.project.cpp_project import CPPProject
from cppagent.project.exec_runner import binary_from
from cppagent.task import Task, TaskType
from cppagent.validation.performance import PerformanceResult

from tests.fakes import build_test_state

INPUTS = {"target_name": "tiny_app"}


def test_first_optimization_sees_the_measurement_and_its_stderr_report(tmp_path):
    state = build_test_state(CPPProject(root_dir=str(tmp_path)))
    now = PerformanceResult(runtime_ms=1500.0, iterations=1, stderr="encode 120 ms\ncompute total 900 ms\n")
    state.first_measurements[binary_from(str(tmp_path), INPUTS)] = now

    task = with_measurements(Task(id="1.2", type=TaskType.OPTIMIZE_CODE, description="make it fast"), state, INPUTS, now)

    assert task.description.startswith("make it fast\n\nMeasured just now")
    assert "1500.0 ms" in task.description and "compute total 900 ms" in task.description
    assert "first measurement of this run" not in task.description  # it IS the first one


def test_later_optimizations_also_see_the_baseline(tmp_path):
    state = build_test_state(CPPProject(root_dir=str(tmp_path)))
    first = PerformanceResult(runtime_ms=4000.0, iterations=1, stderr="compute total 3000 ms\n")
    state.first_measurements[binary_from(str(tmp_path), INPUTS)] = first
    now = PerformanceResult(runtime_ms=1000.0, iterations=1, stderr="compute total 600 ms\n")

    task = with_measurements(Task(id="1.4", type=TaskType.OPTIMIZE_CODE, description="faster"), state, INPUTS, now)

    assert "compute total 600 ms" in task.description
    assert "the baseline to compare against" in task.description and "compute total 3000 ms" in task.description
