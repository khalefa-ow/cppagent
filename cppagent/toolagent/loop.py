"""The conversation loop: the model calls tools until it answers without one.

    while turns < max_turns:
        compact if the context got too long
        turn = LM.chat(messages, tools=offered)       (cache, gate, llm.* events)
        no tool calls → return turn.text
        run each call in order, append its result; then any queued <system-reminder>

A failed call never ends the loop: a missing tool, invalid arguments, a denial or an
exception inside the tool becomes a tool result that says so, and the model adapts.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import jsonschema

from cppagent.llm.gate import LLMAborted
from cppagent.toolagent import compact, permissions
from cppagent.toolagent.tools import ToolError
from cppagent.tools.policy import is_allowed
from cppagent.trace.events import TOOL_OUTPUT_TRACE_LIMIT, ToolDeniedEvent, ToolRequestEvent, ToolResultEvent

if TYPE_CHECKING:
    from cppagent.llm.lm import ToolCall
    from cppagent.toolagent.session import RunContext, Session
    from cppagent.toolagent.tools import AgentTool

_PLAN_MODE_WRITERS = {"Write", "Edit", "ExitPlanMode", "Agent"}
"""Offered in plan mode although not read-only: Write/Edit reach only the plan file and Agent
only read-only subagents (both enforced by the tools themselves)."""


class TurnLimitError(RuntimeError):
    pass


def offered_tools(run: "RunContext", session: "Session") -> list["AgentTool"]:
    offered = []
    for name, tool in run.toolkit.items():
        if session.allowed is not None and name not in session.allowed:
            continue
        if not all(is_allowed(r, session.task) for r in tool.requires):
            continue
        if tool.available is not None and not tool.available(run, session):
            continue
        if run.config.permission_mode == "read_only" and not tool.read_only:
            continue
        if session.plan_mode:
            if name == "EnterPlanMode" or not (tool.read_only or name in _PLAN_MODE_WRITERS):
                continue
        elif name == "ExitPlanMode":
            continue
        if name == "Agent" and session.depth >= run.config.subagent_depth:
            continue
        offered.append(tool)
    return offered


TRUNCATED_NOTE = (
    "Your last reply was cut off at the model's output limit ({tokens} tokens), so it is "
    "incomplete and a tool call in it may have lost the end of its arguments. Keep each reply "
    "smaller: write a large file in parts (Write the first part, then add the rest with Edit), "
    "split big code into several files, and change existing code with Edit, not a whole-file Write."
)
"""Added after a turn with finish_reason "length" (see LM.chat)."""


def run_conversation(run: "RunContext", session: "Session") -> str:
    """Runs the loop on session.messages; returns the model's final text."""
    state = run.state
    while True:
        if session.turns >= run.config.max_turns:
            raise TurnLimitError(f"stopped after {run.config.max_turns} model calls without a final answer")
        compact.maybe_compact(run, session)
        tools = offered_tools(run, session)
        turn = session.lm.chat(
            session.messages,
            tools=[t.schema() for t in tools] or None,
            tracer=state.tracer,
            run_id=state.run_id,
            task_id=session.task.id,
            role=session.role,
        )
        session.turns += 1
        session.last_prompt_tokens = int(turn.usage.get("prompt_tokens") or 0)
        session.messages.append(turn.as_message())
        if turn.truncated:
            session.reminders.append(TRUNCATED_NOTE.format(tokens=turn.usage.get("completion_tokens") or "?"))
        if not turn.tool_calls:
            if not turn.truncated:
                return turn.text
            session.messages.append({"role": "user", "content": "\n\n".join(session.reminders)})
            session.reminders.clear()
            continue

        by_name = {t.name: t for t in tools}
        for call in turn.tool_calls:
            output = invoke(run, session, by_name, call)
            session.messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
        if session.reminders:
            session.messages.append({"role": "user", "content": "\n\n".join(session.reminders)})
            session.reminders.clear()


def invoke(run: "RunContext", session: "Session", tools: dict[str, "AgentTool"], call: "ToolCall") -> str:
    state, task = run.state, session.task
    tool = tools.get(call.name)
    if tool is None:
        state.tracer.emit(ToolDeniedEvent(task_id=task.id, tool=call.name))
        return f"Error: no tool named {call.name!r} is available here. Available tools: {', '.join(tools) or 'none'}."
    try:
        args = json.loads(call.arguments or "{}")
        if not isinstance(args, dict):
            raise ValueError("not a JSON object")
        jsonschema.validate(instance=args, schema=tool.parameters)
    except (ValueError, jsonschema.ValidationError) as exc:
        detail = exc.message if isinstance(exc, jsonschema.ValidationError) else str(exc)
        return f"Error: invalid arguments for {call.name}: {detail}. Call it again with a JSON object matching its schema."

    reason = permissions.denial(tool, args, run)
    if reason is not None:
        state.tracer.emit(ToolDeniedEvent(task_id=task.id, tool=call.name))
        return f"Permission denied: {reason}. Adjust your approach; don't retry the same call verbatim."

    state.tracer.emit(ToolRequestEvent(task_id=task.id, tool=call.name, args=args))
    success = True
    try:
        output = tool.fn(args, run, session)
    except LLMAborted:
        raise
    except ToolError as exc:
        success, output = False, f"Error: {exc}"
    except Exception as exc:  # a tool failure is something the model can react to
        success, output = False, f"Error: {type(exc).__name__}: {exc}"
    output = _clip(output, run.config.max_tool_output_chars)
    state.tracer.emit(ToolResultEvent(task_id=task.id, tool=call.name, success=success, output=output[:TOOL_OUTPUT_TRACE_LIMIT]))
    return output


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n…[{len(text) - limit} chars omitted]…\n{text[-half:]}"
