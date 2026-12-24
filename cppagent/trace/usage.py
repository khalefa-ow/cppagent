"""Token accounting for one agent run.

UsageTally wraps the run's tracer: every llm.response event passes through it on its way
to the real tracer, and it adds up that call's usage — per role and in total — separating
tokens spent on provider calls from tokens saved by answers replayed from the LM's cache.
RecursiveCodeAgent.run records the totals on run.finish, so every trace ends with them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from cppagent.trace.events import BaseEvent, LLMResponseEvent

if TYPE_CHECKING:
    from cppagent.trace.tracer import Tracer

_KEYS = ("calls", "prompt_tokens", "completion_tokens", "total_tokens", "cached_calls", "cached_tokens")


def empty_usage() -> dict[str, int]:
    return dict.fromkeys(_KEYS, 0)


class UsageTally:
    def __init__(self, inner: "Tracer"):
        self.inner = inner
        self.total = empty_usage()
        self.by_role: dict[str, dict[str, int]] = {}

    def emit(self, event: BaseEvent) -> None:
        if isinstance(event, LLMResponseEvent):
            role = self.by_role.setdefault(event.role or "unknown", empty_usage())
            for bucket in (self.total, role):
                self._add(bucket, event)
        self.inner.emit(event)

    @staticmethod
    def _add(bucket: dict[str, int], event: LLMResponseEvent) -> None:
        usage = event.usage or {}
        total = usage.get("total_tokens") or usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
        if event.cached:
            bucket["cached_calls"] += 1
            bucket["cached_tokens"] += total
            return
        bucket["calls"] += 1
        bucket["prompt_tokens"] += usage.get("prompt_tokens", 0)
        bucket["completion_tokens"] += usage.get("completion_tokens", 0)
        bucket["total_tokens"] += total
