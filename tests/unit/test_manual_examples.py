"""docs/task-markdown.md stays true: its key table is the code's, and every stage example loads."""

import re
from pathlib import Path

import pytest

from cppagent import taskspec

MANUAL = Path(__file__).resolve().parents[2] / "docs" / "task-markdown.md"


def stage_examples() -> list[str]:
    return re.findall(r"```md stage\n(.*?)```", MANUAL.read_text(), flags=re.S)


def test_the_manual_key_table_is_the_generated_one():
    text = MANUAL.read_text()
    table = text.split("<!-- keys:start -->\n", 1)[1].split("\n<!-- keys:end -->", 1)[0]
    assert table == taskspec.keys_table(), "regenerate the table with `run_task.py --keys`"


def test_the_manual_has_stage_examples():
    assert len(stage_examples()) >= 3


@pytest.mark.parametrize("index", range(3))
def test_each_stage_example_builds_a_task(index, tmp_path):
    path = tmp_path / "stage.md"
    path.write_text(stage_examples()[index])
    base = {key: None for key in taskspec.STAGE_KEYS} | {"args": [], "compare": "exact", "max_attempts": 3, "workdir": "agent"}
    stage = taskspec.resolve_stage(base | {"task_file": str(path)}, 1)
    task = taskspec.make_task(stage, stage=1)
    assert task.validation and "How this is checked" in task.description and "---" not in task.description
