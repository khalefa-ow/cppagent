"""The Agent tool: run a subagent on a brief and return its final report.

A subagent is a fresh conversation — system prompt with a role preamble, then the brief the
parent wrote —
that shares the run (project, tracer, task ids) but not the parent's messages. It is traced
as a child task <parent>.<n>, and files it writes count as the parent's artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cppagent.llm.gate import LLMAborted
from cppagent.llm.models import Role
from cppagent.result import TaskResult
from cppagent.task import Task
from cppagent.toolagent import prompts
from cppagent.toolagent.loop import run_conversation
from cppagent.toolagent.session import Session
from cppagent.toolagent.tools import AgentTool, ToolError, _object
from cppagent.runtime.agent_base import emit_task_started
from cppagent.runtime.planner import RUN_TARGET_KEYS
from cppagent.trace.events import TaskFinishEvent

if TYPE_CHECKING:
    from cppagent.toolagent.session import RunContext

_READ_ONLY = frozenset({"Read", "Glob", "Grep", "FindSymbol"})
_NEVER_IN_SUBAGENTS = frozenset({"EnterPlanMode", "ExitPlanMode", "AskUserQuestion"})
_REPORT = (
    "Your final message (a reply without a tool call) is returned to the agent that sent you, not shown to a "
    "user: make it a self-contained report of what you found or did, with file:line references."
)


@dataclass(frozen=True)
class SubagentType:
    description: str
    tools: frozenset[str] | None
    """None: every tool except the plan-mode and user-interaction ones."""
    preamble: str


SUBAGENT_TYPES = {
    "Explore": SubagentType(
        "Read-only search agent: finds code, patterns and facts across the project and reports them.",
        _READ_ONLY,
        f"You are a read-only search subagent. Answer the brief from the project's files; do not modify anything. {_REPORT}",
    ),
    "Plan": SubagentType(
        "Read-only software architect: designs an implementation plan from the context in the brief.",
        _READ_ONLY,
        "You are a software architect subagent. Read the code the brief points at and return a step-by-step "
        f"implementation plan: files to change, existing code to reuse, and how to verify it. Do not modify anything. {_REPORT}",
    ),
    "general-purpose": SubagentType(
        "General-purpose agent for multi-step research or delegated changes.",
        None,
        f"You are a subagent carrying out a delegated task. {_REPORT}",
    ),
}


def _run_subagent(args: dict[str, Any], run: "RunContext", session: "Session") -> str:
    kind = args.get("subagent_type") or "general-purpose"
    spec = SUBAGENT_TYPES.get(kind)
    if spec is None:
        raise ToolError(f"unknown subagent_type {kind!r}; use one of {', '.join(SUBAGENT_TYPES)}")
    if session.depth >= run.config.subagent_depth:
        raise ToolError("subagents may not start further subagents here")
    if session.plan_mode and spec.tools is None:
        raise ToolError("in plan mode only the read-only Explore and Plan subagents may run")

    state, parent = run.state, session.task
    task = Task(
        id=state.next_child_id(parent.id),
        parent_id=parent.id,
        description=f"[{kind} subagent] {args['description']}\n\n{args['prompt']}",
        inputs={k: v for k, v in parent.inputs.items() if k in RUN_TARGET_KEYS},
        allowed_tools=parent.allowed_tools,
        created_by=parent.id,
        metadata={"subagent_type": kind},
    )
    state.task_registry[task.id] = task
    emit_task_started(task, state)

    lm = run.models.get(Role.TOOL_SUB, fallback=Role.TOOL)
    allowed = spec.tools if spec.tools is not None else frozenset(run.toolkit) - _NEVER_IN_SUBAGENTS
    child = Session(task=task, lm=lm, role=Role.TOOL_SUB.value, allowed=set(allowed), depth=session.depth + 1)
    brief = args["prompt"]
    instructions = prompts.instruction_reminder(run)
    child.messages = [
        {"role": "system", "content": prompts.system_prompt(run, getattr(lm, "model", ""), spec.preamble)},
        {"role": "user", "content": f"{instructions}\n\n{brief}" if instructions else brief},
    ]
    child.head = len(child.messages)

    error = None
    text = ""
    try:
        text = run_conversation(run, child)
    except LLMAborted:
        raise
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        session.written.extend(child.written)
        result = TaskResult(
            task_id=task.id, success=error is None, output={"summary": text}, error=error, artifacts=sorted(set(child.written))
        )
        state.completed_tasks[task.id] = result
        state.tracer.emit(TaskFinishEvent(task_id=task.id, success=result.success))
    if error is not None:
        raise ToolError(f"the {kind} subagent failed: {error}")
    return f"{text}\n\n(This is the {kind} subagent's report; the user has not seen it.)"


def agent_tool() -> AgentTool:
    types = "\n".join(f"- {name}: {spec.description}" for name, spec in SUBAGENT_TYPES.items())
    return AgentTool(
        "Agent",
        "Start a subagent on a self-contained brief and get its final report back. It does not see this "
        "conversation, so the brief must carry all the context it needs: goal, relevant files, constraints and "
        f"what to report. Types:\n{types}",
        _object(
            {
                "description": {"type": "string", "description": "3-5 word summary of the task"},
                "prompt": {"type": "string", "description": "The full brief"},
                "subagent_type": {"type": "string", "enum": list(SUBAGENT_TYPES)},
            },
            ["description", "prompt"],
        ),
        _run_subagent,
    )
