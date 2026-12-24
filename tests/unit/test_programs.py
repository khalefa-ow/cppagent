"""The program store every agent keeps in <project>/.cppagent/programs/: every attempt's program,
the summary the next run is shown, the passed program a failed run is put back to, and the choice
of the program a speed task starts from."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from cppagent.project.cpp_project import CPPProject
from cppagent.result import TaskResult, ValidationResult
from cppagent.project.exec_runner import binary_from
from cppagent.runtime.agent_base import repair_loop
from cppagent.runtime.programs import ProgramStore, choose_start, eligible_programs, finish_run, program_hash, snapshot
from cppagent.runtime.runner import run_task
from cppagent.state import ExecutionState
from cppagent.task import Task, TaskType
from cppagent.validation.compare import ComparisonMode, ComparisonSpec
from cppagent.validation.harness import ValidationSpec, ValidationType, validate_task_result
from cppagent.validation.performance import PerformanceResult, evaluate_performance

from tests.fakes import FakeLM, build_test_state


def _project(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "build").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "main.cpp").write_text("good main")
    (tmp_path / "src" / "util.h").write_text("good util")
    (tmp_path / "CMakeLists.txt").write_text("cmake")
    (tmp_path / "build" / "main.o").write_text("object")
    (tmp_path / "data" / "big.csv").write_text("v\n1\n")
    return tmp_path


def _state(run_id, description="make fl_query fast"):
    return SimpleNamespace(run_id=run_id, root_task=Task(id="1", description=description), first_measurements={})


def _failed():
    spec = ValidationSpec(type=ValidationType.COMPARE_OUTPUT)
    return TaskResult(task_id="1", success=False, validation_results=[ValidationResult(spec=spec, passed=False, detail="text differs:\n-Q2: 5\n+Q2: 0")])


def test_only_code_files_are_tracked(tmp_path):
    assert sorted(snapshot(_project(tmp_path))) == ["CMakeLists.txt", "main.cpp", "src/util.h"]


def test_failed_run_after_a_good_one_is_kept_and_reverted(tmp_path):
    root = _project(tmp_path)
    store = ProgramStore(root)
    finish_run(store, TaskResult(task_id="1", success=True), _state("000001"), revert=True)

    (root / "main.cpp").write_text("broken main")
    (root / "src" / "extra.cpp").write_text("new file")
    finish_run(store, _failed(), _state("000002"), revert=True)

    assert (root / "main.cpp").read_text() == "good main"
    assert not (root / "src" / "extra.cpp").exists()
    assert (root / "build" / "main.o").exists() and (root / "data" / "big.csv").exists()
    latest = store.records()[0]
    assert latest["success"] is False and latest["reverted"] and "Q2" in latest["failures"]
    kept = store.program(latest["hash"])
    assert kept["main.cpp"] == "broken main" and "src/extra.cpp" in kept
    summary = store.summary_for_prompt()
    assert "last good version, from run 000001" in summary and "FAILED" in summary and "PASSED" in summary


def test_first_failed_run_keeps_its_files(tmp_path):
    root = _project(tmp_path)
    store = ProgramStore(root)
    (root / "main.cpp").write_text("first attempt")
    finish_run(store, _failed(), _state("000001"), revert=True)
    assert (root / "main.cpp").read_text() == "first attempt"
    assert "No run has passed yet" in store.summary_for_prompt()


def test_without_revert_the_failed_files_stay(tmp_path):
    root = _project(tmp_path)
    store = ProgramStore(root)
    finish_run(store, TaskResult(task_id="1", success=True), _state("000001"), revert=True)
    (root / "main.cpp").write_text("broken main")
    finish_run(store, _failed(), _state("000002"), revert=False)
    assert (root / "main.cpp").read_text() == "broken main"
    assert "latest failed attempt's" in store.summary_for_prompt()


def test_programs_md_has_no_timestamps_and_lists_newest_first(tmp_path):
    root = _project(tmp_path)
    store = ProgramStore(root)
    finish_run(store, TaskResult(task_id="1", success=True), _state("000001", "stage A"), revert=True)
    finish_run(store, TaskResult(task_id="1", success=True), _state("000002", "stage B"), revert=True)
    md = (root / ".cppagent" / "programs" / "programs.md").read_text()
    assert md.index("stage B") < md.index("stage A")
    assert len(list((root / ".cppagent" / "programs" / "files").iterdir())) == 1  # the same program, stored once


@pytest.mark.requires_cmake
def test_every_attempt_of_the_fix_loop_is_stored(tiny_cpp_project):
    """First try (the seeded bug), a fix round that changes nothing, a fix round that works: three
    records, the two identical failed programs sharing one folder."""
    state = build_test_state(CPPProject(root_dir=tiny_cpp_project), planner_lm=FakeLM())
    store = state.programs = ProgramStore(tiny_cpp_project)
    src = Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    fixes = [None, ("i < b", "i <= b")]
    state.task_handlers[TaskType.GENERATE_CODE] = lambda t, st: TaskResult(task_id=t.id, success=True)

    def fix(t, st):
        change = fixes.pop(0)
        if change is not None:
            src.write_text(src.read_text().replace(*change))
        return TaskResult(task_id=t.id, success=True)

    state.task_handlers[TaskType.FIX_CODE] = fix
    checks = [ValidationSpec(type=ValidationType.COMPILE),
              ValidationSpec(type=ValidationType.COMPARE_OUTPUT,
                             config=ComparisonSpec(mode=ComparisonMode.EXACT, actual="$run_output", expected="gold_output.txt").model_dump())]
    root = Task(id="1", type=TaskType.GENERATE_CODE, description="make sum_range inclusive", inputs={"target_name": "tiny_app"},
                validation=checks, max_attempts=3, metadata={"stage": 2})
    state.root_task = root
    assert run_task(root, state).success

    records = store.records()
    assert [(r["id"], r["success"], r["attempt"], r["stage"]) for r in records] == [("r1.3", True, 3, 2), ("r1.2", False, 2, 2), ("r1.1", False, 1, 2)]
    assert records[1]["hash"] == records[2]["hash"] != records[0]["hash"]
    assert records[0]["checks"] == "2/2" and "i < b" not in store.program(records[0]["hash"])["src/math_utils.cpp"]
    assert "i < b" in store.program(records[2]["hash"])["src/math_utils.cpp"]


# -- choosing the program a speed task starts from --------------------------------------------------

TIMES = {"slow": 900.0, "fast": 300.0, "fastest but old": 100.0, "wrong": 10.0}


def _speed_run(tmp_path, monkeypatch, saved):
    """A stage-4 speed task on a project whose store holds `saved`: (stage, main.cpp text) of
    passed programs, oldest first; the code on disk is "slow". Building always works, a
    program is correct unless it is "wrong", and its run time is TIMES[its text]."""
    (tmp_path / "main.cpp").write_text("slow")
    store = ProgramStore(tmp_path)
    for n, (stage, text) in enumerate(saved, 1):
        store.save(id=f"00000{n}.1", success=True, program={"main.cpp": text}, run_id=f"00000{n}", stage=stage, task=f"stage {stage}")
    task = Task(id="1", description="make it faster", inputs={"target_name": "app", "iterations": 1}, metadata={"stage": 4})
    project = SimpleNamespace(root_dir=str(tmp_path), reindex=lambda: None)
    state = ExecutionState(run_id="000009", root_task=task, project=project, programs=store)
    judged = []

    def build(task, state, clean):
        judged.append((tmp_path / "main.cpp").read_text())
        return SimpleNamespace(success=True)

    def checks(task, result, state):
        ok = (tmp_path / "main.cpp").read_text() != "wrong"
        return [ValidationResult(spec=ValidationSpec(type=ValidationType.COMPARE_OUTPUT), passed=ok)]

    def measure(task, state, run_inputs, phase):
        return PerformanceResult(runtime_ms=TIMES[(tmp_path / "main.cpp").read_text()], iterations=1)

    monkeypatch.setattr("cppagent.validation.harness.traced_build", build)
    monkeypatch.setattr("cppagent.validation.harness.validate_task_result", checks)
    monkeypatch.setattr("cppagent.modules.optimize_code._measure", measure)
    choose_start(task, state)
    return state, store, judged


def test_speed_task_starts_from_the_fastest_correct_eligible_program(tmp_path, monkeypatch):
    saved = [(2, "fastest but old"), (3, "slow"), (4, "wrong"), (4, "fast")]
    state, store, judged = _speed_run(tmp_path, monkeypatch, saved)
    assert (tmp_path / "main.cpp").read_text() == "fast"
    assert sorted(judged) == ["fast", "slow", "wrong"]  # stage 2's program is older than the stage before this one


def test_one_eligible_program_is_not_built_or_run(tmp_path, monkeypatch):
    state, store, judged = _speed_run(tmp_path, monkeypatch, [(2, "fastest but old"), (3, "slow")])
    assert judged == [] and (tmp_path / "main.cpp").read_text() == "slow" and state.first_measurements == {}


def test_no_correct_program_leaves_the_code_as_it_was(tmp_path, monkeypatch):
    monkeypatch.setitem(TIMES, "slow", None)
    monkeypatch.setattr("cppagent.project.exec_runner.binary_from", lambda root, inputs: "app")

    state, store, judged = _speed_run(tmp_path, monkeypatch, [(3, "wrong")])
    assert judged and (tmp_path / "main.cpp").read_text() == "slow"


def test_rerun_from_the_stages_own_program_keeps_the_stages_baseline(tmp_path, monkeypatch):
    store = ProgramStore(tmp_path)
    store.set_baseline(4, "/bin/app", PerformanceResult(runtime_ms=900.0, iterations=1).model_dump())
    state, store, judged = _speed_run(tmp_path, monkeypatch, [(3, "slow"), (4, "fast")])
    assert (tmp_path / "main.cpp").read_text() == "fast"
    assert state.first_measurements["/bin/app"].runtime_ms == 900.0  # not the 300 ms of the program it starts from


def test_a_speed_stage_stores_its_baseline(tmp_path):
    root = _project(tmp_path)
    store = ProgramStore(root)
    state = SimpleNamespace(run_id="000004", root_task=Task(id="1", description="faster", metadata={"stage": 4}),
                            first_measurements={"/bin/app": PerformanceResult(runtime_ms=900.0, iterations=1)})
    finish_run(store, TaskResult(task_id="1", success=True), state, revert=True)
    assert store.baseline(4)["measurement"]["runtime_ms"] == 900.0 and store.records()[0]["stage"] == 4
    assert program_hash(snapshot(root)) == store.records()[0]["hash"]


def test_every_agent_run_records_status_and_shows_it_to_the_next_run(tiny_cpp_project):
    from cppagent import ModelRegistry
    from cppagent.runtime.agent_base import BaseAgent

    agent = BaseAgent(CPPProject(tiny_cpp_project), ModelRegistry())
    seen = []

    def solve(task, state):
        seen.append(task.description)
        if len(seen) == 2:
            (Path(tiny_cpp_project) / "src" / "main.cpp").write_text("broken")
            return _failed()
        return TaskResult(task_id=task.id, success=True)

    agent._run("stage one", False, solve)
    agent._run("stage two", False, solve)
    agent._run("stage three", False, solve)

    assert "Code status" not in seen[0]
    assert "run " in seen[1] and "PASSED \"stage one\"" in seen[1]
    assert "FAILED \"stage two\"" in seen[2] and "last good version" in seen[2]
    assert (Path(tiny_cpp_project) / "src" / "main.cpp").read_text() != "broken"  # reverted after stage two


# -- a speed goal: keep optimizing the fastest correct program until it is reached ------------------

GOAL = ValidationSpec(type=ValidationType.PERFORMANCE, config={"min_speedup": 5})
OUTPUT = ValidationSpec(type=ValidationType.COMPARE_OUTPUT)
ATTEMPTS = {"v0": 900.0, "v1": 400.0, "broken": None, "v2": 500.0, "v3": 150.0}  # main.cpp text -> ms (None: wrong output)


def _attempt(tmp_path, text):
    """Writes `text` as the program and returns its checked result against a 900 ms baseline."""
    (tmp_path / "main.cpp").write_text(text)
    ms = ATTEMPTS[text]
    if ms is None:
        checks = [ValidationResult(spec=OUTPUT, passed=False, detail="text differs"), ValidationResult(spec=GOAL, passed=False, detail="skipped")]
    else:
        outcome = evaluate_performance(GOAL, PerformanceResult(runtime_ms=ms, iterations=1), PerformanceResult(runtime_ms=900.0, iterations=1))
        checks = [ValidationResult(spec=OUTPUT, passed=True),
                  ValidationResult(spec=GOAL, passed=outcome.passed, detail=outcome.detail, data={"current": {"runtime_ms": ms, "iterations": 1}})]
    return TaskResult(task_id="1", success=all(c.passed for c in checks), validation_results=checks)


def _optimize(tmp_path, max_attempts):
    task = Task(id="1", description="make it 5x faster", inputs={"target_name": "app"}, validation=[OUTPUT, GOAL],
                max_attempts=max_attempts, metadata={"stage": 4})
    project = SimpleNamespace(root_dir=str(tmp_path), reindex=lambda: None)
    state = ExecutionState(run_id="000007", root_task=task, project=project, programs=ProgramStore(tmp_path))
    plan = ["v1", "broken", "v2", "v3"]
    seen = []

    def run_repair(repair):
        seen.append((repair.type, (tmp_path / "main.cpp").read_text(), repair.description))
        return _attempt(tmp_path, plan[len(seen) - 1])

    latest, attempt, repairs = repair_loop(task, _attempt(tmp_path, "v0"), state, run_repair)
    return state, latest, attempt, seen


def test_speed_goal_keeps_optimizing_the_fastest_correct_program_until_reached(tmp_path):
    state, latest, attempt, seen = _optimize(tmp_path, max_attempts=5)
    assert latest.success and attempt == 5 and (tmp_path / "main.cpp").read_text() == "v3"
    assert [kind for kind, _, _ in seen] == [TaskType.OPTIMIZE_CODE] * 4  # a correct but slow program is optimized, never "fixed"
    assert [code for _, code, _ in seen] == ["v0", "v1", "v1", "v1"]  # the broken and the slower attempt were put back to v1
    assert "broke the program" in seen[2][2] and "not clearly faster (500 ms" in seen[3][2] and "speedup 2.25x is below the goal of 5x" in seen[3][2]
    records = state.programs.records()
    assert [(r["success"], r.get("correct", False)) for r in reversed(records)] == [(False, True), (False, True), (False, False), (False, True), (True, True)]


def test_speed_goal_not_reached_fails_and_leaves_the_fastest_correct_program(tmp_path):
    state, latest, attempt, seen = _optimize(tmp_path, max_attempts=4)
    assert not latest.success and attempt == 4 and (tmp_path / "main.cpp").read_text() == "v1"
    assert "speedup 2.25x is below the goal" in latest.validation_results[1].detail
    # a rerun of the stage may start from its correct programs, fastest first, though none passed
    labels = [label for label, _, _ in eligible_programs(state.programs, 4, "000008", {"main.cpp": "v0"})]
    assert labels == ["000007.1", "000007.2", "000007.4"]


def test_speedup_goal_is_timed_by_the_harness_against_the_first_measurement(tmp_path, monkeypatch):
    task = Task(id="1", description="faster", inputs={"target_name": "app"}, validation=[GOAL])
    state = ExecutionState(run_id="r1", root_task=task, project=SimpleNamespace(root_dir=str(tmp_path)))
    monkeypatch.setattr("cppagent.modules.optimize_code._measure", lambda *a, **k: PerformanceResult(runtime_ms=100.0, iterations=1))
    (verdict,) = validate_task_result(task, TaskResult(task_id="1", success=True), state)
    assert not verdict.passed and "no baseline" in verdict.detail
    state.first_measurements[binary_from(str(tmp_path), task.inputs)] = PerformanceResult(runtime_ms=600.0, iterations=1)
    (verdict,) = validate_task_result(task, TaskResult(task_id="1", success=True), state)
    assert verdict.passed and "speedup 6.00x reaches the goal of 5x" in verdict.detail
