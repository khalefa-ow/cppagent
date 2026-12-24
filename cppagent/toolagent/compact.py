"""Compaction: when a conversation gets too long, its older part is replaced by a summary.

The messages after the head (system prompt + task) up to a split point are rendered as a
plain-text transcript and summarized with the compaction prompt in a separate call without
tools — a transcript rather than the raw tool messages, so the call works on every provider
whether or not tools are passed. The split never falls between an assistant message's tool
calls and their results.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from cppagent.toolagent import prompts
from cppagent.trace.events import AgentCompactEvent

if TYPE_CHECKING:
    from cppagent.toolagent.session import RunContext, Session

_CLIP_TOOL_RESULT = 4000
_CLIP_ARGUMENTS = 2000

CONTINUATION = (
    "This session is being continued from an earlier conversation that ran out of context. The summary below "
    "covers the earlier portion of the conversation.\n\n{summary}\n\nContinue the work from where it left off."
)


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    return len(json.dumps(messages, default=str)) // 4


def split_index(messages: list[dict[str, Any]], head: int, keep_recent: int) -> int:
    """First message kept verbatim: at least `keep_recent` from the end, moved earlier so it
    is not a tool result (its assistant message stays with it)."""
    i = max(head, len(messages) - max(keep_recent, 1))
    while i > head and messages[i]["role"] == "tool":
        i -= 1
    return i


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n…[{len(text) - limit} more chars]"


def transcript(messages: list[dict[str, Any]]) -> str:
    parts = []
    for m in messages:
        role = m["role"]
        if role == "tool":
            parts.append(f"[tool result]\n{_clip(str(m.get('content') or ''), _CLIP_TOOL_RESULT)}")
            continue
        text = str(m.get("content") or "")
        calls = [
            f"[tool call] {c['function']['name']} {_clip(c['function'].get('arguments') or '{}', _CLIP_ARGUMENTS)}"
            for c in m.get("tool_calls") or []
        ]
        parts.append("\n".join([f"[{role}]", *([text] if text else []), *calls]))
    return "\n\n".join(parts)


def extract_summary(text: str) -> str:
    match = re.search(r"<summary>(.*?)(</summary>|$)", text, re.DOTALL)
    return (match.group(1) if match else text).strip()


def maybe_compact(run: "RunContext", session: "Session") -> bool:
    tokens = max(session.last_prompt_tokens, estimate_tokens(session.messages))
    if tokens < run.config.compact_at_tokens:
        return False
    return compact(run, session, tokens)


def compact(run: "RunContext", session: "Session", tokens_before: int) -> bool:
    """Summarizes messages[1:split] into one user message; False when there is nothing to
    summarize (everything after the head is recent)."""
    messages, head = session.messages, session.head
    split = split_index(messages, head, run.config.keep_recent)
    if split <= head:
        return False
    request = [
        messages[0],
        {
            "role": "user",
            "content": "Here is the conversation so far, as a transcript:\n\n"
            + transcript(messages[1:split])
            + "\n\n"
            + prompts.compaction_prompt(run.config.compact_instructions),
        },
    ]
    state = run.state
    turn = session.lm.chat(request, tracer=state.tracer, run_id=state.run_id, task_id=session.task.id, role="compact")
    summary = CONTINUATION.format(summary=extract_summary(turn.text))
    if session.plan_mode and session.plan_file is not None:
        summary += "\n\n" + prompts.plan_mode_reminder(session.plan_file, session.plan_file.exists())
    session.messages = [*messages[:head], {"role": "user", "content": summary}, *messages[split:]]
    session.last_prompt_tokens = 0  # the previous request's size no longer applies
    state.tracer.emit(
        AgentCompactEvent(
            task_id=session.task.id,
            tokens_before=tokens_before,
            tokens_after=estimate_tokens(session.messages),
            messages_removed=split - head,
        )
    )
    return True
