"""AgentConfig — ToolAgent's settings — and AgentHooks, the callbacks that stand in for a user.

Without hooks the agent runs headless: AskUserQuestion answers "choose the recommended
option", ExitPlanMode is approved, and permission_mode "ask" is not available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

DEFAULT_BASH_DENY = [
    r"\brm\s+-\w*[rR]\w*\s+(/|~|\$HOME)(\s|$)",
    r"\bgit\s+push\b",
    r"\bgit\s+reset\s+--hard\b",
    r"\bgit\s+clean\s+-\w*f",
    r"\bsudo\b",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r"\bshutdown\b|\breboot\b",
]
"""Regexes (re.search) a Bash command must not match in the "auto" permission mode."""


class AgentConfig(BaseModel):
    max_turns: int = 40
    """Model calls per conversation (one attempt, or one subagent) before it is stopped."""
    max_tool_output_chars: int = 20_000
    """A tool result longer than this is clipped (head and tail kept) before the model sees it."""
    compact_at_tokens: int = 60_000
    """Summarize the older part of the conversation once a request would be this large."""
    keep_recent: int = 6
    """Messages kept verbatim after the summary when compacting."""
    compact_instructions: str = ""
    """Extra instructions appended to the compaction prompt (e.g. "focus on test output")."""
    permission_mode: Literal["auto", "ask", "read_only"] = "auto"
    """auto: everything except bash_deny; ask: AgentHooks.confirm decides each non-read-only
    call; read_only: only read-only tools."""
    bash_deny: list[str] = Field(default_factory=lambda: list(DEFAULT_BASH_DENY))
    bash_timeout: float = 120.0
    plan_mode: bool = False
    """Start every run in plan mode: read-only until ExitPlanMode is approved."""
    memory_dir: str | None = None
    """Enables persistent memory in this directory (the memory prompt section and MEMORY.md)."""
    instruction_files: list[str] = Field(default_factory=lambda: ["AGENT.md", "CLAUDE.md"])
    """Project-root files injected as a <system-reminder> before the task, when they exist."""
    subagent_depth: int = 1
    """How deep Agent calls may nest: 1 means the main conversation may spawn subagents,
    which may not spawn their own."""


@dataclass
class AgentHooks:
    ask_user: Callable[[str, list[dict[str, Any]]], str] | None = None
    """(question, options) -> answer text, for AskUserQuestion."""
    approve_plan: Callable[[str], bool | str] | None = None
    """plan text -> True (approve), False (reject) or feedback text (reject with reasons)."""
    confirm: Callable[[str, dict[str, Any]], bool] | None = None
    """(tool name, arguments) -> allow? Required for permission_mode="ask"."""
