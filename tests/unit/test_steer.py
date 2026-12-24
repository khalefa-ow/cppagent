"""SteerSession: a user direction per idea, judged by the session (build, checks, timing), kept or reverted."""

from pathlib import Path

import pytest

from cppagent.result import TaskResult
from cppagent.steer import AUTO_DIRECTION, UNCHANGED_NOTE, SteerSession
from cppagent.task import Task, TaskType
from cppagent.validation.compare import ComparisonMode, ComparisonSpec
from cppagent.validation.harness import ValidationSpec, ValidationType

GOLD = ValidationSpec(type=ValidationType.COMPARE_OUTPUT,
                      config=ComparisonSpec(mode=ComparisonMode.EXACT, actual="$run_output", expected="gold_output.txt").model_dump())
SPEED = ValidationSpec(type=ValidationType.PERFORMANCE, config={"min_speedup": 5})
UTILS = "src/math_utils.cpp"


def make_task() -> Task:
    return Task(id="1", description="Make tiny_app fast.", type=TaskType.OPTIMIZE_CODE,
                inputs={"target_name": "tiny_app", "iterations": 1}, validation=[GOLD, SPEED], metadata={"stage": 4})


def editing_agent(root: Path, old: str, new: str, seen: list):
    def run(task: Task) -> TaskResult:
        seen.append(task)
        path = root / UTILS
        path.write_text(path.read_text().replace(old, new))
        return TaskResult(task_id=task.id, success=True)
    return run


def test_idea_task_carries_direction_history_and_a_per_idea_goal(tmp_path):
    session = SteerSession(tmp_path, make_task(), lambda t: TaskResult(task_id=t.id, success=True), agent="tool", goal=1.0)
    task = session.idea_task("use a closed form", 1)
    assert "## Direction from the user (do this)\nuse a closed form" in task.description
    assert "Ideas tried so far" in task.description and "(none yet)" in task.description
    assert task.metadata["start_as_is"] and task.metadata["stage"].startswith("steer-")
    speed = [v for v in task.validation if v.type == ValidationType.PERFORMANCE]
    assert speed and speed[0].config["min_speedup"] == 1.0
    assert SteerSession(tmp_path, make_task(), None, goal=0).idea_task("x", 1).validation == [GOLD]


@pytest.mark.requires_cmake
def test_a_correct_idea_is_kept_a_wrong_one_reverted(tiny_cpp_project):
    root = Path(tiny_cpp_project)
    seen: list[Task] = []
    session = SteerSession(root, make_task(), lambda t: TaskResult(task_id=t.id, success=False), agent="tool")
    start = session.start()
    assert start.built and not start.correct and session.start_value is None  # the fixture prints 45, not 55

    fixed = session.try_idea("include b in the range", run_agent=editing_agent(root, "i < b", "i <= b", seen))
    assert fixed.after.correct and fixed.after.value is not None
    assert session.recommend(fixed)  # correct where the start was not
    assert session.decide(fixed) and session.current_program == fixed.program

    broken = session.try_idea("", run_agent=editing_agent(root, "total += i;", "total += 2 * i;", seen))
    assert AUTO_DIRECTION in seen[-1].description
    assert "#1 [tool] \"include b in the range\": correct" in seen[-1].description  # the first idea is in the history
    assert not broken.after.correct and not session.recommend(broken)
    assert not session.decide(broken)
    assert "i <= b" in (root / UTILS).read_text() and "2 * i" not in (root / UTILS).read_text()  # put back

    calls: list[Task] = []
    same = session.try_idea("do nothing", run_agent=lambda t: calls.append(t) or TaskResult(task_id=t.id, success=True))
    assert same.program == same.started_from and "unchanged" in same.note and not session.recommend(same)
    assert len(calls) == 2 and UNCHANGED_NOTE in calls[1].description  # asked once more

    md = (session.dir / f"{session.session_id}.md").read_text()
    assert "include b in the range" in md and (session.dir / f"{session.session_id}.json").exists()
    assert session.goto(0) and not session.current.correct  # back to the start
    assert session.goto(1) and session.current.correct
