"""allowed_tools enforcement.

Narrowing (a decomposed task's children can only narrow, never widen, the parent's
permitted tool set) is enforced once, at plan-validation time (runtime/planner.py). By the
time is_allowed runs, a task's allowed_tools is already the fully-resolved, intersected-
with-ancestors set, so this check stays a trivial membership test.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cppagent.task import Task


def is_allowed(tool_name: str, task: "Task") -> bool:
    if task.allowed_tools is None:
        return True
    return tool_name in task.allowed_tools
