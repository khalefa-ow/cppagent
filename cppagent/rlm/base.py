"""DSPyAgentBase — what the dspy-based agents (RLMCodeAgent, DSPyCodeAgent) share.

A subclass only says which dspy module works on one attempt (`_module`). The module gets
the task's description, expected output and file list as inputs, calls the project through
the tool functions of rlm/tools.py, and returns a `summary`. The framework then checks the
task's ValidationSpecs, and repairs get a fresh module run (BaseAgent._solve).

Every model call goes through cppagent's LM (see rlm/engine.py), so the answer cache, the
step-through gate, llm.* trace events and token usage behave as they do for the other agents.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import dspy

from cppagent.llm.gate import LLMAborted
from cppagent.result import TaskResult
from cppagent.rlm.engine import CallContext, as_dspy_lm
from cppagent.rlm.tools import build_tools, list_project_files
from cppagent.runtime.agent_base import BaseAgent
from cppagent.state import CacheMode, ExecutionState
from cppagent.task import Task
from cppagent.tools.registry import ToolRegistry
from cppagent.trace.tracer import Tracer
from cppagent.validation.harness import validate_and_trace

if TYPE_CHECKING:
    from cppagent.llm.models import ModelRegistry, Role
    from cppagent.project.cpp_project import CPPProject


class SolveTaskBase(dspy.Signature):
    """The inputs and output every attempt's module has; a subclass's docstring gives the
    instructions."""

    task: str = dspy.InputField(desc="What to do")
    expected_output: str = dspy.InputField(desc="What success looks like; may be empty")
    project_files: str = dspy.InputField(desc="The project's current files, one path per line")
    summary: str = dspy.OutputField(desc="What you changed and why, and the result of the last check")


class DSPyAgentBase(BaseAgent):
    role: "Role"
    """The model role that drives the module; its LM becomes the module's dspy.LM."""

    def __init__(
        self,
        project: "CPPProject",
        models: "ModelRegistry",
        tracer: Tracer | None = None,
        tool_registry: ToolRegistry | None = None,
    ):
        super().__init__(project, models, tracer, tool_registry)
        self._context = CallContext()
        self._dspy_lms: dict[tuple[int, str], dspy.LM] = {}

    def _dspy_lm(self, role: "Role", fallback: "Role | None" = None) -> dspy.LM:
        """`role`'s model as a dspy.LM: the registry's current one, so a model ladder's
        escalation (ModelRegistry.at_least) reaches the next attempt."""
        lm = self.models.get(role, fallback=fallback)
        key = (id(lm), role.value)
        if key not in self._dspy_lms:
            self._dspy_lms[key] = as_dspy_lm(lm, role.value, self._context)
        return self._dspy_lms[key]

    @property
    def _lm(self) -> dspy.LM:
        return self._dspy_lm(self.role)

    def _module(self, tools: list[Callable[..., Any]]) -> dspy.Module:
        """The dspy module for one attempt: inputs task, expected_output, project_files;
        output summary (and, when it has one, trajectory)."""
        raise NotImplementedError

    def run(self, task: str | Task, *, cache: CacheMode = True) -> TaskResult:
        """cache is recorded on run.start for parity with RecursiveCodeAgent; this agent keeps
        no task-result cache — model answers are cached by the LMs themselves."""
        return self._run(task, cache, self._start)

    def _start(self, task: Task, state: ExecutionState) -> TaskResult:
        self._context.tracer, self._context.run_id = state.tracer, state.run_id
        return self._solve(task, state, lambda t: self._attempt(t, state))

    def _attempt(self, task: Task, state: ExecutionState) -> TaskResult:
        """One module run on `task`, then its validation."""
        self._context.task_id = task.id
        written: list[str] = []
        tools = build_tools(task, state, written)
        files = list_project_files(Path(state.project.root_dir).resolve())
        module = self._module(tools)
        try:
            with dspy.context(lm=self._lm):
                prediction = module(
                    task=task.description,
                    expected_output=task.expected_output or "",
                    project_files="\n".join(files) or "(no files yet)",
                )
            result = TaskResult(
                task_id=task.id,
                success=True,
                attempt=task.attempt,
                output={"summary": prediction.summary, "trajectory": _jsonable(prediction.get("trajectory"))},
            )
        except Exception as exc:
            if aborted := _aborted(exc):
                raise aborted from None  # the reviewer stopped the run; never a failed attempt to repair
            result = TaskResult(task_id=task.id, success=False, attempt=task.attempt, error=f"{type(exc).__name__}: {exc}")
        result.artifacts = sorted(set(written))
        state.artifacts.extend(result.artifacts)
        return validate_and_trace(task, result, state)


def _aborted(exc: BaseException | None) -> LLMAborted | None:
    """The LLMAborted behind `exc`: dspy wraps errors from the engine (LMUnexpectedError)."""
    while exc is not None and not isinstance(exc, LLMAborted):
        exc = exc.__cause__ or exc.__context__
    return exc


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)
