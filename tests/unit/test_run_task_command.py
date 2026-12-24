"""run_task stages with `command` (a non-CMake program) and `workdir`."""

import json
import sys
from pathlib import Path

import pytest

from cppagent.modules.generate_code import quick_validate_compile
from cppagent.project.cpp_project import CPPProject
from cppagent.result import TaskResult
from cppagent.runtime.programs import ProgramStore
from cppagent.state import ExecutionState
from cppagent.task import Task
from cppagent.validation.harness import ValidationType, validate_task_result

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "usecase"))
import run_task  # noqa: E402


def stage(**overrides):
    s = {key: None for key in run_task.STAGE_KEYS} | {"args": [], "compare": "exact", "max_attempts": 3, "workdir": "agent"}
    return s | {"task": "t", "target": "fl_query"} | overrides


def validate(root: Path, task: Task):
    state = ExecutionState(run_id="r1", root_task=task, project=CPPProject(root_dir=str(root)))
    return state, validate_task_result(task, TaskResult(task_id=task.id, success=True), state)


def test_command_stage_has_no_build_check_and_ignores_the_target():
    task = run_task.make_task(run_task.resolve_stage(stage(command=["python3", "setup.py"], exit_code=0), 1))
    assert [v.type for v in task.validation] == [ValidationType.RUN]
    assert task.inputs["command"] == ["python3", "setup.py"] and "target_name" not in task.inputs


def test_command_runs_in_the_project_root_and_checks_the_exit_code(tmp_path):
    (tmp_path / "setup.py").write_text("open('made.txt', 'w').write('x')\nprint('ok')\n")
    s = run_task.resolve_stage(stage(command=["python3", "setup.py"], exit_code=0, expected="ok\n"), 1)
    _, results = validate(tmp_path, run_task.make_task(s))
    assert all(r.passed for r in results), [r.detail for r in results]
    assert (tmp_path / "made.txt").exists()


def test_command_failure_is_reported(tmp_path):
    (tmp_path / "setup.py").write_text("import sys\nsys.exit('bad gold')\n")
    _, (run,) = validate(tmp_path, run_task.make_task(run_task.resolve_stage(stage(command=["python3", "setup.py"], exit_code=0), 1)))
    assert not run.passed and "exited with code 1" in run.detail and "bad gold" in run.detail


def test_build_gate_passes_for_a_command_project(tmp_path):
    task = run_task.make_task(run_task.resolve_stage(stage(command=["python3", "setup.py"], exit_code=0), 1))
    state = ExecutionState(run_id="r1", root_task=task, project=CPPProject(root_dir=str(tmp_path)))
    assert quick_validate_compile(state)


def test_placeholders_and_shared_files_in_command(tmp_path):
    (tmp_path / "gen.py").write_text("")
    dirs = {"output_dir": str(tmp_path), "agent_dir": str(tmp_path / "tool"), "data_dir": None}
    s = run_task.resolve_stage(stage(command=["python3", "gen.py", "{agent_dir}/x"]), 1)
    task = run_task.make_task(s, [tmp_path], dirs)
    assert task.inputs["command"] == ["python3", str(tmp_path / "gen.py"), str(tmp_path / "tool" / "x")]


def test_setup_args_are_shown_only_when_the_task_mentions_them():
    args = {"small_rows": 3}
    shown = run_task.make_task(run_task.resolve_stage(stage(task="sizes are in setup_args"), 1), setup_args=args)
    hidden = run_task.make_task(run_task.resolve_stage(stage(), 1), setup_args=args)
    assert json.dumps(args) in shown.description and "small_rows" not in hidden.description


@pytest.mark.parametrize("overrides", [{"workdir": "elsewhere"}, {"command": []}, {"command": [1]},
                                       {"target": None, "expected": "x"}])
def test_bad_stage_settings_are_rejected(overrides):
    with pytest.raises(SystemExit):
        run_task.resolve_stage(stage(**overrides), 1)



# -- optional stages -----------------------------------------------------------------------------


class _ScriptedRunner:
    """Stands in for an agent: each run writes stage<n>.txt into the project and succeeds or not."""

    def __init__(self, root: Path, outcomes: dict[str, bool]):
        self.root, self.outcomes, self.ran, self.last_usage = root, outcomes, [], {}

    def run(self, task, cache=False):
        self.ran.append(task.description)
        (self.root / f"{task.description}.h").write_text("changed")
        (self.root / f"{task.description}.txt").write_text("not code")
        (self.root / "main.cpp").write_text(f"after {task.description}")
        return TaskResult(task_id="1", success=self.outcomes[task.description])


def _run(tmp_path, monkeypatch, outcomes, *, run_optional):
    root = tmp_path / "out" / "recursive"
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "main.cpp").exists():
        (root / "main.cpp").write_text("original")
    runner = _ScriptedRunner(root, outcomes)
    monkeypatch.setattr(run_task, "make_agent", lambda *a, **k: runner)
    stages = [stage(task="s1"), stage(task="s2", optional=True), stage(task="s3", optional=True)]
    s = {"output_dir": str(tmp_path / "out"), "models": ["fake/model"], "stages": stages}
    row = run_task.run_one("recursive", s, use_cache=False, run_optional=run_optional)
    return root, runner, row


def test_optional_stages_are_skipped_without_the_flag(tmp_path, monkeypatch):
    root, runner, row = _run(tmp_path, monkeypatch, {"s1": True}, run_optional=False)
    assert runner.ran == ["s1"] and row["outcome"] == "OK"


def test_passing_optional_stages_keep_their_changes(tmp_path, monkeypatch):
    root, runner, row = _run(tmp_path, monkeypatch, {"s1": True, "s2": True, "s3": True}, run_optional=True)
    assert runner.ran == ["s1", "s2", "s3"] and row["outcome"] == "OK"
    assert (root / "main.cpp").read_text() == "after s3"
    assert run_task.Progress(root).before_optional is None


def test_a_failed_optional_stage_rolls_back_every_optional_change(tmp_path, monkeypatch):
    root, runner, row = _run(tmp_path, monkeypatch, {"s1": True, "s2": True, "s3": False}, run_optional=True)
    assert row["outcome"] == "OK"  # the required stage passed
    assert (root / "main.cpp").read_text() == "after s1"
    assert (root / "s1.h").exists() and not (root / "s2.h").exists() and not (root / "s3.h").exists()
    assert (root / "s2.txt").exists()  # only code files are rolled back
    progress = run_task.Progress(root)
    assert progress.before_optional is None
    assert progress.status == {1: "passed"}  # a rerun with --optional tries the optional stages again
    assert ProgramStore(root).last_passed()["note"].startswith("optional stage 3 failed")


def test_stages_are_numbered_in_the_task_and_failures_are_kept_for_the_rerun(tmp_path, monkeypatch):
    root = tmp_path / "out" / "recursive"
    seen = []

    class Runner:
        last_usage = None

        def run(self, task, cache=False):
            seen.append((task.metadata.get("stage"), task.description))
            return TaskResult(task_id="1", success=len(seen) != 2, error="boom" if len(seen) == 2 else None)

    monkeypatch.setattr(run_task, "make_agent", lambda *a, **k: Runner())
    s = {"output_dir": str(tmp_path / "out"), "models": ["fake/model"], "stages": [stage(task="s1"), stage(task="s2")]}
    assert run_task.run_one("recursive", s, use_cache=False)["outcome"] == "FAILED"
    progress = run_task.Progress(root)
    assert progress.status == {1: "passed", 2: "failed"} and "boom" in progress.notes[2]
    assert run_task.run_one("recursive", s, use_cache=False)["outcome"] == "OK"
    assert [n for n, _ in seen] == [1, 2, 2] and "boom" in seen[2][1]
    assert run_task.Progress(root).notes == {}


def test_rerun_with_only_optional_stages_left_reports_the_required_outcome(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, {"s1": True}, run_optional=False)
    root, runner, row = _run(tmp_path, monkeypatch, {"s2": False}, run_optional=True)
    assert runner.ran == ["s2"] and row["outcome"] == "OK"
    assert (root / "main.cpp").read_text() == "after s1"


def test_outputs_pass_when_the_program_writes_them(tmp_path):
    (tmp_path / "setup.py").write_text("open('q1.txt', 'w').write('x')\nopen('gold1.txt', 'w').write('y')\n")
    s = run_task.resolve_stage(stage(command=["python3", "setup.py"], outputs=["q1.txt", "gold1.txt"]), 1)
    task = run_task.make_task(s)
    assert [v.type for v in task.validation] == [ValidationType.RUN]
    _, (run,) = validate(tmp_path, task)
    assert run.passed, run.detail


def test_misplaced_outputs_fail_and_name_where_they_went(tmp_path):
    (tmp_path / "setup.py").write_text(
        "import os\nos.makedirs('data', exist_ok=True)\nopen('data/q1.txt', 'w').write('x')\nopen('gold1.txt', 'w').write('y')\n")
    s = run_task.resolve_stage(stage(command=["python3", "setup.py"], exit_code=0, outputs=["q1.txt", "gold1.txt"]), 1)
    _, (run,) = validate(tmp_path, run_task.make_task(s))
    assert not run.passed
    assert "'q1.txt' does not exist" in run.detail and "data/q1.txt" in run.detail and "gold1.txt'" not in run.detail
    assert run.data["missing_outputs"] == ["q1.txt"]


def test_bad_outputs_config_is_rejected():
    with pytest.raises(SystemExit):
        run_task.resolve_stage(stage(command=["python3", "setup.py"], outputs="q1.txt"), 1)


def test_missing_expected_file_fails_instead_of_comparing_its_name(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "gold1.txt").write_text("Q1: 1\n")
    (tmp_path / "setup.py").write_text("print('gold1.txt')\n")  # would match the name as literal text
    s = run_task.resolve_stage(stage(command=["python3", "setup.py"], expected="gold1.txt"), 1)
    task = run_task.make_task(s, [tmp_path])
    _, (compare,) = validate(tmp_path, task)
    assert not compare.passed and "'gold1.txt' does not exist" in compare.detail and "data/gold1.txt" in compare.detail
    assert "does not exist" in run_task.missing_expected(task, tmp_path)


def test_literal_expected_text_is_still_compared(tmp_path):
    (tmp_path / "setup.py").write_text("print('55')\n")
    task = run_task.make_task(run_task.resolve_stage(stage(command=["python3", "setup.py"], expected="55\n"), 1))
    assert run_task.missing_expected(task, tmp_path) is None
    _, (compare,) = validate(tmp_path, task)
    assert compare.passed, compare.detail


@pytest.mark.parametrize("value,is_path", [
    ("gold1.txt", True), ("data/out", True), ("55", False), ("3.14", False), ("Q1: 7", False),
    ("$run_output", False), ("hello world.txt", False), ("", False), (None, False)])
def test_looks_like_path(value, is_path):
    from cppagent.validation.harness import looks_like_path
    assert looks_like_path(value) is is_path


def test_speedup_becomes_a_goal_the_agent_checks_and_is_told():
    task = run_task.make_task(stage(speedup=5, iterations=1), stage=4)
    assert task.validation[-1].type == ValidationType.PERFORMANCE and task.validation[-1].config == {"min_speedup": 5.0}
    assert "at least 5 times better than before the stage" in task.description and task.metadata == {"stage": 4}
    assert task.inputs["iterations"] == 1  # the stage's own value; a speed stage defaults to 3


@pytest.mark.parametrize("overrides", [{"speedup": 0}, {"speedup": "fast"}, {"speedup": 5, "command": ["python3", "x.py"]}, {"speedup": 5, "target": None}])
def test_bad_speedup_is_rejected(overrides):
    with pytest.raises(SystemExit):
        run_task.resolve_stage(stage(**overrides), 1)


def test_a_build_check_on_a_command_project_has_nothing_to_build(tmp_path):
    from cppagent.validation.harness import ValidationSpec

    task = run_task.make_task(run_task.resolve_stage(stage(command=["python3", "setup.py"], exit_code=0), 1))
    planned = Task(id="1.1", parent_id=task.id, description="write setup.py", validation=[ValidationSpec(type=ValidationType.COMPILE)])
    state = ExecutionState(run_id="r1", root_task=task.model_copy(update={"id": "1"}), project=CPPProject(root_dir=str(tmp_path)))
    state.task_registry["1"] = state.root_task
    (result,) = validate_task_result(planned, TaskResult(task_id="1.1", success=True), state)
    assert result.passed and "nothing to build" in result.detail
