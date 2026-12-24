"""Named cases: one program, several inputs, each compared on its own; and the speed metric."""

import sys
from pathlib import Path

from cppagent.project.cpp_project import CPPProject
from cppagent.project.exec_runner import measure_performance, metric_from
from cppagent.result import TaskResult
from cppagent.state import ExecutionState
from cppagent.taskspec import make_task, resolve_stage
from cppagent import taskspec
from cppagent.validation.harness import ValidationType, validate_task_result

PROGRAM = "import sys\nname = open(sys.argv[1]).read().strip()\nprint('wrong' if name == 'small' else 'ok ' + name)\n"


def stage(**overrides):
    base = {key: None for key in taskspec.STAGE_KEYS} | {"args": [], "compare": "exact", "max_attempts": 3, "workdir": "agent"}
    return base | {"task": "t", "command": [sys.executable, "prog.py"]} | overrides


def test_each_case_runs_with_its_own_args_and_fails_on_its_own(tmp_path: Path):
    (tmp_path / "prog.py").write_text(PROGRAM)
    for name in ("small", "big"):
        (tmp_path / f"{name}.in").write_text(name)
    (tmp_path / "big.gold").write_text("ok big\n")
    (tmp_path / "small.gold").write_text("ok small\n")
    cases = {"small": {"args": ["small.in"], "expected": "small.gold"}, "big": {"args": ["big.in"], "expected": "big.gold"}}
    task = make_task(resolve_stage(stage(cases=cases, check=["big", "small"]), 1))
    state = ExecutionState(run_id="r1", root_task=task, project=CPPProject(root_dir=str(tmp_path)))
    results = validate_task_result(task, TaskResult(task_id=task.id, success=True), state)
    by_case = {r.spec.config["case"]: r for r in results if r.spec.type == ValidationType.COMPARE_OUTPUT}
    assert by_case["big"].passed and not by_case["small"].passed
    assert by_case["small"].detail.startswith("case small (arguments: small.in):")
    assert "+wrong" in by_case["small"].detail


def test_a_case_exit_code_is_checked_with_its_own_args(tmp_path: Path):
    (tmp_path / "prog.py").write_text("import sys\nsys.exit(3 if sys.argv[1] == 'bad' else 0)\n")
    cases = {"good": {"args": ["good"], "exit_code": 0}, "bad": {"args": ["bad"], "exit_code": 0}}
    task = make_task(resolve_stage(stage(cases=cases, check=["good", "bad"]), 1))
    state = ExecutionState(run_id="r1", root_task=task, project=CPPProject(root_dir=str(tmp_path)))
    results = {r.spec.config["case"]: r for r in validate_task_result(task, TaskResult(task_id=task.id, success=True), state)}
    assert results["good"].passed and not results["bad"].passed and "case bad" in results["bad"].detail


def test_measure_performance_warms_up_keeps_the_fastest_and_reads_the_metric(tmp_path: Path):
    counter = tmp_path / "n"
    script = f"n=$(cat {counter} 2>/dev/null || echo 0); n=$((n+1)); echo $n > {counter}; echo \"compute total $((100 - n)) ms\" >&2"
    result = measure_performance("/bin/sh", ["-c", script], iterations=3, metric={"stderr": r"compute total ([\d.]+) ms"})
    assert counter.read_text().strip() == "4"  # one warm-up run plus three timed runs
    assert result.iterations == 3 and len(result.samples_ms) == 3 and abs(result.runtime_ms - min(result.samples_ms)) < 0.001
    assert result.metric_samples == [98.0, 97.0, 96.0] and result.metric_value == 96.0 and result.metric_error is None


def test_a_missing_metric_line_is_reported():
    result = measure_performance("/bin/echo", ["hi"], iterations=2, warmup=0, metric={"stderr": r"compute total ([\d.]+) ms"})
    assert result.metric_value is None and "did not print a number matching" in result.metric_error
    assert metric_from("load 3 ms\ncompute total 12.5 ms\ncompute total 11 ms\n", {"stderr": r"compute total ([\d.]+) ms"}) == 11.0


def _speed_check(tmp_path: Path, baseline, current):
    from cppagent.task import Task
    from cppagent.validation.harness import ValidationSpec
    from cppagent.project.exec_runner import binary_from

    metric = {"stderr": r"compute total ([\d.]+) ms"}
    task = Task(id="1", description="t", inputs={"target_name": "app", "metric": metric},
                validation=[ValidationSpec(type=ValidationType.PERFORMANCE, config={"min_speedup": 5, "metric": metric})])
    state = ExecutionState(run_id="r1", root_task=task, project=CPPProject(root_dir=str(tmp_path)))
    binary = binary_from(str(tmp_path), task.inputs)
    state.first_measurements[binary] = baseline
    (result,) = validate_task_result(task, TaskResult(task_id="1", success=True, output={"performance": current.model_dump()}), state)
    return result, state.first_measurements[binary]


def test_a_timers_only_attempt_gives_the_baseline_its_metric(tmp_path: Path):
    from cppagent.validation.performance import PerformanceResult

    before = PerformanceResult(runtime_ms=1000, iterations=3, samples_ms=[1000, 1005, 1010])
    timers = PerformanceResult(runtime_ms=1001, iterations=3, metric_value=800, metric_samples=[800, 801, 802])
    result, baseline = _speed_check(tmp_path, before, timers)
    assert baseline.metric_value == 800 and not result.passed and "taken from this attempt" in result.detail
    assert "speedup 1.00x" in result.detail


def test_an_already_faster_attempt_does_not_become_the_baseline(tmp_path: Path):
    from cppagent.validation.performance import PerformanceResult

    before = PerformanceResult(runtime_ms=1000, iterations=3)
    faster = PerformanceResult(runtime_ms=150, iterations=3, metric_value=100, metric_samples=[100])
    result, baseline = _speed_check(tmp_path, before, faster)
    assert baseline.metric_value is None and result.passed and "did not print the metric" in result.detail


def test_a_measurement_without_the_metric_is_taken_again_with_it(tmp_path: Path, monkeypatch):
    from cppagent.modules import optimize_code
    from cppagent.validation.performance import PerformanceResult

    seen = []

    def fake_measure(task, state, inputs, phase):
        seen.append(inputs.get("metric"))
        return PerformanceResult(runtime_ms=900, iterations=3, metric_value=100, metric_samples=[100])

    monkeypatch.setattr(optimize_code, "_measure", fake_measure)
    baseline = PerformanceResult(runtime_ms=1000, iterations=3, metric_value=1000, metric_samples=[1000])
    no_metric = PerformanceResult(runtime_ms=900, iterations=3)  # e.g. measured by a repair task that lost the setting
    result, _ = _speed_check(tmp_path, baseline, no_metric)
    assert result.passed and seen == [{"stderr": r"compute total ([\d.]+) ms"}]


def test_a_repair_task_keeps_the_metric():
    from cppagent.result import TaskResult
    from cppagent.runtime.planner import maybe_create_repair_task
    from cppagent.state import ExecutionState
    from cppagent.task import Task

    metric = {"stderr": r"compute total ([\d.]+) ms"}
    task = Task(id="1", description="t", inputs={"target_name": "app", "metric": metric, "iterations": 3})
    state = ExecutionState(run_id="r1", root_task=task, project=CPPProject(root_dir="."))
    repair = maybe_create_repair_task(task, TaskResult(task_id="1", success=False, error="slow"), state)
    assert repair.inputs["metric"] == metric and repair.inputs["iterations"] == 3


SELF_CHECK = "import sys\nprint('ok')\nif sys.argv[1] == 'checked':\n    print('index verified: 300 rows, max error 12', file=sys.stderr)\n"
VERIFIED = r"index verified: \d+ rows, max error (?:[0-9]|[1-5][0-9]|6[0-4])\b"


def test_a_required_stderr_line_is_checked_on_every_case(tmp_path: Path):
    (tmp_path / "prog.py").write_text(SELF_CHECK)
    (tmp_path / "ok.gold").write_text("ok\n")
    cases = {"good": {"args": ["checked"], "expected": "ok.gold"}, "bad": {"args": ["skipped"], "expected": "ok.gold"}}
    task = make_task(resolve_stage(stage(cases=cases, check=["good", "bad"], stderr=VERIFIED), 1))
    state = ExecutionState(run_id="r1", root_task=task, project=CPPProject(root_dir=str(tmp_path)))
    results = validate_task_result(task, TaskResult(task_id=task.id, success=True), state)
    runs = {r.spec.config["case"]: r for r in results if r.spec.type == ValidationType.RUN}
    compared = [r for r in results if r.spec.type == ValidationType.COMPARE_OUTPUT]
    assert all(r.passed for r in compared)  # the output is right either way
    assert runs["good"].passed and not runs["bad"].passed
    assert "must print on stderr a line matching" in runs["bad"].detail and "index verified" in runs["bad"].detail
    assert "stderr was empty" in runs["bad"].detail


def test_a_required_stderr_line_without_cases(tmp_path: Path):
    (tmp_path / "prog.py").write_text(SELF_CHECK)
    task = make_task(resolve_stage(stage(args=["skipped"], stderr=[VERIFIED]), 1))
    state = ExecutionState(run_id="r1", root_task=task, project=CPPProject(root_dir=str(tmp_path)))
    (result,) = [r for r in validate_task_result(task, TaskResult(task_id=task.id, success=True), state) if r.spec.type == ValidationType.RUN]
    assert not result.passed and result.data["stderr_unmatched"] == [VERIFIED]


def test_stderr_patterns_match_a_line_each():
    from cppagent.validation.harness import stderr_unmatched

    err = "load 5 ms\nindex verified: 20000000 rows, max error 64\n"
    assert stderr_unmatched([VERIFIED, r"^load \d+ ms$"], err) == []
    assert stderr_unmatched([VERIFIED], "index verified: 9 rows, max error 65\n") == [VERIFIED]
