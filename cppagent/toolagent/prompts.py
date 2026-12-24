"""Prompt assembly from the templates in templates/.

Templates use {{name}} placeholders, filled by plain replacement — the prompts contain
braces and dollar signs of their own, so neither str.format nor string.Template fits.
"""

from __future__ import annotations

import datetime
import platform
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from cppagent.toolagent import memory

if TYPE_CHECKING:
    from cppagent.task import Task
    from cppagent.toolagent.session import RunContext

_DIR = Path(__file__).parent / "templates"


@cache
def template(name: str) -> str:
    return (_DIR / f"{name}.md").read_text()


def fill(text: str, **values: str) -> str:
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def reminder(text: str) -> str:
    return f"<system-reminder>\n{text.strip()}\n</system-reminder>"


def system_prompt(run: "RunContext", model: str, preamble: str = "") -> str:
    memory_section = fill(template("memory"), memory_dir=run.config.memory_dir) if run.config.memory_dir else ""
    text = fill(
        template("system"),
        cwd=str(run.root),
        platform=platform.system().lower(),
        date=datetime.date.today().isoformat(),
        model=model,
        memory=memory_section,
    )
    return f"{preamble.strip()}\n\n{text}" if preamble else text


def instruction_reminder(run: "RunContext") -> str | None:
    """The project's instruction files (AGENT.md, CLAUDE.md, ...) as one reminder, or None."""
    parts = []
    for name in run.config.instruction_files:
        path = run.root / name
        if path.is_file():
            parts.append(f"Contents of {path} (project instructions, checked into the codebase):\n\n{path.read_text()}")
    if not parts:
        return None
    return fill(template("instructions"), files="\n\n".join(parts)).strip()


def memory_reminder(run: "RunContext") -> str | None:
    index = memory.read_index(run.config.memory_dir)
    if index is None:
        return None
    return reminder(f"Contents of MEMORY.md (your memory index, persists across runs):\n\n{index}")


def plan_mode_reminder(plan_file: Path, exists: bool) -> str:
    info = (
        f"A plan file already exists at {plan_file}. You can read it and make incremental edits using the Edit tool."
        if exists
        else f"No plan file exists yet. You should create your plan at {plan_file} using the Write tool."
    )
    return reminder(fill(template("plan_mode"), plan_file_info=info))


def task_prompt(task: "Task", can_check: bool) -> str:
    parts = [task.description.strip()]
    if task.expected_output:
        parts.append(f"Expected result: {task.expected_output.strip()}")
    if can_check:
        parts.append(
            "Your work is judged by the task's acceptance checks. Call Check to run them exactly as they will be "
            "judged; while they fail, read the failure, fix it and check again. Finish (reply without a tool call) "
            "once they pass, or once you are certain nothing more can be done."
        )
    return "\n\n".join(parts)


def repair_prompt(repair: "Task", can_check: bool) -> str:
    text = (
        "The acceptance checks failed after you finished. The project files still contain your attempt; "
        f"continue from them.\n\n{repair.description.strip()}"
    )
    return text + ("\n\nCall Check to confirm the fix before you finish." if can_check else "")


def compaction_prompt(extra: str) -> str:
    return fill(template("compaction"), extra=f"\nAdditional Instructions:\n{extra.strip()}\n" if extra.strip() else "")
