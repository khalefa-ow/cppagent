"""Whether a tool call may run, under AgentConfig.permission_mode.

This sits on top of the task's allowed_tools (which decides which tools are offered at all)
and plan mode (which narrows them further, see loop.offered_tools).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cppagent.toolagent.session import RunContext
    from cppagent.toolagent.tools import AgentTool


def denial(tool: "AgentTool", args: dict[str, Any], run: "RunContext") -> str | None:
    """None when the call may run, else why it may not."""
    mode = run.config.permission_mode
    if mode == "read_only" and not tool.read_only:
        return f"{tool.name} changes the project and the permission mode is read-only"
    if tool.name == "Bash":
        command = str(args.get("command", ""))
        for pattern in run.config.bash_deny:
            if re.search(pattern, command):
                return f"the command matches the deny rule {pattern!r}"
    if mode == "ask" and not tool.read_only and not run.hooks.confirm(tool.name, args):
        return "the user declined this call"
    return None
