"""Shared test doubles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cppagent.llm.models import ModelRegistry, Role
from cppagent.llm.signatures import Prediction
from cppagent.prompts.registry import PromptRegistry
from cppagent.prompts.selector import RuleBasedPromptSelector
from cppagent.state import ExecutionState
from cppagent.task import Task
from cppagent.tools.registry import ToolRegistry
from cppagent.tools.runtime import register_default_tools
from cppagent.trace.events import BaseEvent
from cppagent.trace.tracer import NullTracer

SEED_PROMPTS_PATH = Path(__file__).parents[1] / "cppagent" / "prompts" / "prompts.json"


class RecordingTracer:
    def __init__(self):
        self.events: list[BaseEvent] = []

    def emit(self, event: BaseEvent) -> None:
        self.events.append(event)


def build_test_state(project, *, planner_lm=None, tracer=None, cache=None, cache_mode: bool | str = False) -> ExecutionState:
    """Assembles a minimal, real ExecutionState (real tool registry, real prompt registry/
    selector) with a FakeLM planner — used by every runner-level test so they exercise the
    real recursive engine while keeping the LLM itself scripted."""
    models = ModelRegistry()
    if planner_lm is not None:
        models.register(Role.PLANNER, planner_lm)
    tool_registry = ToolRegistry()
    register_default_tools(tool_registry)
    prompts = PromptRegistry(str(SEED_PROMPTS_PATH))
    return ExecutionState(
        run_id="r1",
        root_task=Task(id="1", description="root"),
        project=project,
        cache=cache,
        cache_mode=cache_mode,
        tracer=tracer if tracer is not None else NullTracer(),
        tool_registry=tool_registry,
        prompt_selector=RuleBasedPromptSelector(prompts),
        model_registry=models,
    )


class FakeLM:
    """A scriptable LM test double. Queue responses via `.queue(...)`; each call to
    complete() pops the next queued response (a single Prediction for n=1 calls, or a
    list[Prediction] for n>1 calls, or an exception to raise) rather than calling litellm at all — used by every
    module-level test (Planner, CodeGenerator, CodeFixer, CodeOptimizer, ...) so those
    tests never need live credentials or network access."""

    def __init__(self):
        self._queue: list[Any] = []
        self.calls: list[dict[str, Any]] = []

    def queue(self, response: Prediction | list[Prediction]) -> None:
        self._queue.append(response)

    def complete(
        self,
        messages,
        *,
        response_model=None,
        n: int = 1,
        tracer=None,
        run_id: str = "",
        task_id=None,
        role: str = "",
    ):
        self.calls.append({"messages": messages, "response_model": response_model, "n": n, "role": role})
        if not self._queue:
            raise AssertionError("FakeLM.complete() called with nothing queued")
        response = self._queue.pop(0)
        if isinstance(response, BaseException):  # a queued exception is raised, e.g. LMOutputTruncated
            raise response
        return response

    def chat(self, messages, *, tools=None, tracer=None, run_id: str = "", task_id=None, role: str = ""):
        """Pops the next queued ChatTurn (see cppagent.llm.lm.ChatTurn); records the messages
        as a copy, since the caller keeps appending to its list."""
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools, "role": role, "task_id": task_id})
        if not self._queue:
            raise AssertionError("FakeLM.chat() called with nothing queued")
        return self._queue.pop(0)
