"""The state of one ToolAgent run (RunContext) and of one conversation in it (Session).

ExecutionState stays the run-wide state every agent shares; RunContext adds what only
ToolAgent needs, and a Session is one message list — the main conversation or a subagent's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cppagent.llm.lm import LM
    from cppagent.llm.models import ModelRegistry
    from cppagent.state import ExecutionState
    from cppagent.task import Task
    from cppagent.toolagent.config import AgentConfig, AgentHooks
    from cppagent.toolagent.tools import AgentTool


@dataclass
class RunContext:
    state: "ExecutionState"
    config: "AgentConfig"
    hooks: "AgentHooks"
    toolkit: dict[str, "AgentTool"]
    """Every tool this agent knows, by name; each Session offers a subset."""
    models: "ModelRegistry"
    index_stale: bool = False
    """Set after a Bash call: the files may have changed behind CPPProject's symbol index."""

    @property
    def root(self) -> Path:
        return Path(self.state.project.root_dir).resolve()


@dataclass
class Session:
    task: "Task"
    """The task tool calls are traced on; a repair switches it to the repair task."""
    lm: "LM"
    role: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    head: int = 0
    """messages[:head] (system prompt, instruction reminders, the task) are never compacted."""
    allowed: set[str] | None = None
    """Tool names this conversation may use (subagent types narrow it); None: all of them."""
    depth: int = 0
    """0 for the main conversation, 1 for its subagents, ..."""
    plan_mode: bool = False
    plan_file: Path | None = None
    read_paths: set[Path] = field(default_factory=set)
    """Files read (or written) in this conversation — Edit and overwriting Write need one."""
    written: list[str] = field(default_factory=list)
    """Project-relative paths changed through Write/Edit."""
    reminders: list[str] = field(default_factory=list)
    """<system-reminder> texts to send after the current turn's tool results."""
    last_prompt_tokens: int = 0
    turns: int = 0
