"""Breakpoints on LLM calls: let a human inspect (and edit) each call and each response.

An LM built with gate=... stops twice per HTTP call:

- gate.review_request(messages, meta) before sending — gets the full message list (after
  the schema instructions are appended) and returns the messages to actually send;
- gate.review_response(messages, text, meta) once the model has answered, before the
  output is parsed and handed to the agent — returns the text to use.

Either may raise LLMAborted, which propagates out of the agent run like any other LLM
failure. Both the initial request and the schema-repair retry are gated; with n candidates
the request is reviewed once and each candidate's response separately.

InteractiveGate is the thread-safe implementation the web viewer drives (trace/web.py):
the agent thread blocks while the page shows the pending call or response, until a
decision arrives through decide().
"""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


class LLMAborted(RuntimeError):
    """The reviewer aborted an LLM call instead of letting it continue."""


class LLMGate(Protocol):
    def review_request(self, messages: list[dict[str, Any]], meta: dict[str, Any]) -> list[dict[str, Any]]: ...

    def review_response(self, messages: list[dict[str, Any]], text: str, meta: dict[str, Any]) -> str: ...


@dataclass
class _Pending:
    id: int
    kind: Literal["request", "response"]
    messages: list[dict[str, Any]]
    meta: dict[str, Any]
    response: str | None = None
    created: float = field(default_factory=time.time)
    decided: threading.Event = field(default_factory=threading.Event)
    messages_result: list[dict[str, Any]] | None = None
    response_result: str | None = None
    aborted: bool = False

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "messages": self.messages,
            "response": self.response,
            "meta": self.meta,
            "created": self.created,
        }


def _edited(original: list[dict[str, Any]], j: int, message: dict[str, Any]) -> dict[str, Any]:
    """An edited message: the page sends back role and content only, so any other keys of the
    message at the same position (tool_calls, tool_call_id, name) are kept. An assistant
    message that had no text (only tool calls) keeps None when its content comes back empty."""
    base = dict(original[j]) if j < len(original) else {}
    content = message["content"]
    if base.get("content") is None and content in (None, "", "null"):
        content = None
    else:
        content = str(content)
    return {**base, "role": str(message["role"]), "content": content}


class InteractiveGate:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        """While False, every call and response passes straight through without waiting."""
        self._lock = threading.Lock()
        self._pending: dict[int, _Pending] = {}
        self._ids = itertools.count(1)

    def review_request(self, messages: list[dict[str, Any]], meta: dict[str, Any]) -> list[dict[str, Any]]:
        item = self._wait("request", messages, meta)
        return messages if item is None or item.messages_result is None else item.messages_result

    def review_response(self, messages: list[dict[str, Any]], text: str, meta: dict[str, Any]) -> str:
        item = self._wait("response", messages, meta, response=text)
        return text if item is None or item.response_result is None else item.response_result

    def _wait(self, kind, messages, meta, response: str | None = None) -> _Pending | None:
        if not self.enabled:
            return None
        item = _Pending(
            id=next(self._ids), kind=kind, messages=[dict(m) for m in messages], meta=dict(meta), response=response
        )
        with self._lock:
            self._pending[item.id] = item
        try:
            # Polling wait so disabling the gate (set_enabled(False)) releases callers too.
            while not item.decided.wait(0.25):
                if not self.enabled:
                    return None
        finally:
            with self._lock:
                self._pending.pop(item.id, None)
        if item.aborted:
            raise LLMAborted(f"LLM {kind} aborted by reviewer (task {meta.get('task_id')}, role {meta.get('role')})")
        return item

    def pending(self) -> list[dict[str, Any]]:
        with self._lock:
            return [p.public() for p in sorted(self._pending.values(), key=lambda p: p.id)]

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled

    def decide(
        self,
        request_id: int,
        *,
        messages: list[dict[str, Any]] | None = None,
        response: str | None = None,
        abort: bool = False,
    ) -> bool:
        """Releases a waiting call (optionally with edited messages) or response (optionally
        with edited text); returns False if it is no longer pending."""
        with self._lock:
            item = self._pending.get(request_id)
        if item is None:
            return False
        if messages is not None and item.kind == "request":
            item.messages_result = [_edited(item.messages, j, m) for j, m in enumerate(messages)]
        if response is not None and item.kind == "response":
            item.response_result = str(response)
        item.aborted = abort
        item.decided.set()
        return True
