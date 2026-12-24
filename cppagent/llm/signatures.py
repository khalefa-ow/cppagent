"""Module / Prediction — lightweight, DSPy-inspired but independent abstractions for
structured LLM-backed steps.

A Module wraps an LM and exposes `forward(...) -> Prediction`; its structured-output type
is the `response_model` it passes to LM.complete. Every LLM-backed piece of the framework
(Planner, ContextSelector, CodeGenerator, FailureAnalyzer, ResultSynthesizer) is a Module.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

if TYPE_CHECKING:
    from cppagent.state import ExecutionState
    from cppagent.task import Task


class Prediction(BaseModel):
    """The result of one Module.forward() call."""

    output: Any
    raw_response: str = ""
    usage: dict[str, int] = {}
    finish_reason: str | None = None
    """"length" when the answer is still cut off at the model's output limit (after any
    continuations LM.complete made); see llm/lm.py."""


class Module(ABC):
    """Non-Pydantic on purpose — this is behavior (a callable strategy object), not data."""

    def __init__(self, lm: Any):
        self.lm = lm

    @abstractmethod
    def forward(self, **kwargs: Any) -> Prediction: ...

    def _complete(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
        task: "Task",
        state: "ExecutionState",
        role: str,
        n: int = 1,
    ) -> Prediction | list[Prediction]:
        """LM.complete, traced on `task` in the run's tracer."""
        return self.lm.complete(
            messages,
            response_model=response_model,
            n=n,
            tracer=state.tracer,
            run_id=state.run_id,
            task_id=task.id,
            role=role,
        )
