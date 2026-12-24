"""DSPyCodeAgent — a dspy.ReAct agent, the non-RLM dspy alternative to RecursiveCodeAgent.

Same interface (agent.run(task) -> TaskResult) and the same acceptance rules. A dspy.ReAct
module works on the task one tool call at a time: each step the model gives a thought, the
name of one tool and its JSON arguments; the tool runs on the host (no sandbox), and its
result is added to the trajectory for the next step. When the model calls `finish`, a
ChainOfThought extract step writes the summary. The tools are the same plain functions the
RLM agent calls from its REPL (read_file, write_file, apply_diff, build, run_program,
check, ... — see rlm/tools.py), so allowed_tools is enforced and every call is traced.

Unlike ToolAgent, the model does not need native tool calling: dspy's adapter puts the
tools in the prompt and parses the reply. Verification and the repair loop are shared with
RLMCodeAgent (rlm/base.py). Requires the `rlm` extra (dspy); Deno is not needed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

import dspy

from cppagent.llm.models import Role
from cppagent.rlm.base import DSPyAgentBase, SolveTaskBase
from cppagent.tools.registry import ToolRegistry
from cppagent.trace.tracer import Tracer

if TYPE_CHECKING:
    from cppagent.llm.models import ModelRegistry
    from cppagent.project.cpp_project import CPPProject


class SolveWithTools(SolveTaskBase):
    """Complete a software task in the project by calling tools, one per step.

    The project is on disk; use the tools to inspect it (list_files, read_file,
    find_symbol, extract_function, extract_class), change it (write_file for new or wholly
    rewritten files, apply_diff for small edits) and try it (build, run_program). When
    `check` is available it runs the exact acceptance checks your work is judged by: call it,
    read what fails, fix and call it again. Call finish only once the checks pass (or you
    are certain nothing more can be done). A repair task describes why an earlier attempt
    failed; start from the current files, which contain that attempt."""


class DSPyCodeAgent(DSPyAgentBase):
    role = Role.DSPY

    def __init__(
        self,
        project: "CPPProject",
        models: "ModelRegistry",
        tracer: Tracer | None = None,
        tool_registry: ToolRegistry | None = None,
        *,
        max_iters: int = 30,
    ):
        """models: Role.DSPY drives every step (falls back to "default"). max_iters bounds the
        tool calls of one ReAct run (one attempt); task.max_attempts bounds the attempts."""
        super().__init__(project, models, tracer, tool_registry)
        self.max_iters = max_iters

    def _module(self, tools: list[Callable[..., Any]]) -> dspy.Module:
        return dspy.ReAct(SolveWithTools, tools=tools, max_iters=self.max_iters)
