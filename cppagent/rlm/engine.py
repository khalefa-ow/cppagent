"""A dspy engine backed by cppagent's own LM.

dspy.RLM talks to a dspy.LM. Wrapping our LM as that dspy.LM's engine sends every RLM call
(each REPL iteration, the final extract step and every llm_query() from the sandbox)
through LM.complete, so the answer cache, the step-through gate, llm.* trace events and
token usage work exactly as they do for RecursiveCodeAgent. dspy's own cache is turned off:
LM already caches, and a second cache would hide calls from the trace.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import dspy
from dspy.clients.engines.base import validate_request
from dspy.lm15 import Message, Response, TextPart, Usage

if TYPE_CHECKING:
    from cppagent.llm.lm import LM
    from cppagent.trace.tracer import Tracer


@dataclass(slots=True)
class CallContext:
    """Where the engine's calls are traced; RLMCodeAgent points it at the running task."""

    tracer: "Tracer | None" = None
    run_id: str = ""
    task_id: str | None = None


class LMEngine:
    """complete(Request) -> Response over LM.complete. Calls are serialized: llm_query_batched
    fans out on threads, but the tracer and the interactive gate expect one call at a time."""

    _lock = threading.Lock()  # shared by every engine: the main and sub LM share one tracer/gate

    def __init__(self, lm: "LM", role: str, context: CallContext):
        self.lm = lm
        self.role = role
        self.context = context

    def complete(self, request: Any) -> Response:
        validate_request(request)
        messages: list[dict[str, str]] = []
        if request.system is not None:
            system = request.system if isinstance(request.system, str) else "".join(p.text for p in request.system)
            messages.append({"role": "system", "content": system})
        messages.extend({"role": m.role, "content": m.text or ""} for m in request.messages)

        ctx = self.context
        with self._lock:
            prediction = self.lm.complete(
                messages, tracer=ctx.tracer, run_id=ctx.run_id, task_id=ctx.task_id, role=self.role
            )
        usage = prediction.usage or {}
        return Response(
            id=None,
            model=_model_name(self.lm),
            message=Message.assistant([TextPart(prediction.raw_response or "")]),
            finish_reason="stop",
            usage=Usage(
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
                total_tokens=usage.get("total_tokens"),
            ),
        )

    def stream(self, request: Any):
        raise NotImplementedError("LMEngine does not stream")

    def close(self) -> None:
        pass


def as_dspy_lm(lm: "LM", role: str, context: CallContext) -> dspy.LM:
    return dspy.LM(f"cppagent/{_model_name(lm)}", engine=LMEngine(lm, role, context), cache=False, num_retries=0)


def _model_name(lm: "LM") -> str:
    return getattr(lm, "model", None) or type(lm).__name__
