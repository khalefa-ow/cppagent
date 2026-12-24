"""RLMCodeAgent — the dspy.RLM (Recursive Language Model) alternative to RecursiveCodeAgent.

Same interface (agent.run(task) -> TaskResult) and the same acceptance rules, different
engine. Instead of a planner decomposing the task into subtasks, one dspy.RLM works on it
in a sandboxed Python REPL: every iteration the model writes code that calls the project
tools (read_file, write_file, build, run_program, check, ... — see rlm/tools.py) and
llm_query() for sub-questions, sees the printed output, and continues until it SUBMITs a
summary of its change.

Verification and the repair loop are shared with DSPyCodeAgent (rlm/base.py). Requires the
`rlm` extra (dspy) and, for the default sandbox, Deno on PATH.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

import dspy

from cppagent.llm.models import Role
from cppagent.rlm.base import DSPyAgentBase, SolveTaskBase
from cppagent.tools.registry import ToolRegistry
from cppagent.trace.tracer import Tracer

if TYPE_CHECKING:
    from dspy.primitives.code_interpreter import CodeInterpreter

    from cppagent.llm.models import ModelRegistry
    from cppagent.project.cpp_project import CPPProject


class SolveCodeTask(SolveTaskBase):
    """Complete a software task in the project, working through the Python REPL.

    The project is on disk; use the tool functions to inspect it (list_files, read_file,
    find_symbol, extract_function, extract_class), change it (write_file for new or wholly
    rewritten files, apply_diff for small edits) and try it (build, run_program). When
    `check` is available it runs the exact acceptance checks your work is judged by: call it,
    read what fails, fix and call it again. SUBMIT only once the checks pass (or you are
    certain nothing more can be done). A repair task describes why an earlier attempt
    failed; start from the current files, which contain that attempt."""


class RLMCodeAgent(DSPyAgentBase):
    role = Role.RLM

    def __init__(
        self,
        project: "CPPProject",
        models: "ModelRegistry",
        tracer: Tracer | None = None,
        tool_registry: ToolRegistry | None = None,
        *,
        max_iters: int = 30,
        max_llm_calls: int = 30,
        max_output_chars: int = 10_000,
        interpreter_factory: "Callable[[], CodeInterpreter] | None" = None,
        verbose: bool = False,
    ):
        """models: Role.RLM writes the REPL code; Role.RLM_SUB answers llm_query() (falls
        back to the RLM model). max_iters / max_llm_calls bound one RLM run (one attempt);
        task.max_attempts bounds the attempts. interpreter_factory replaces dspy's default
        Deno/Pyodide sandbox."""
        super().__init__(project, models, tracer, tool_registry)
        self.max_iters = max_iters
        self.max_llm_calls = max_llm_calls
        self.max_output_chars = max_output_chars
        self.interpreter_factory = interpreter_factory
        self.verbose = verbose

    @property
    def _sub_lm(self) -> dspy.LM:
        return self._dspy_lm(Role.RLM_SUB, fallback=Role.RLM)

    def _module(self, tools: list[Callable[..., Any]]) -> dspy.Module:
        return dspy.RLM(
            SolveCodeTask,
            max_iters=self.max_iters,
            max_llm_calls=self.max_llm_calls,
            max_output_chars=self.max_output_chars,
            tools=tools,
            sub_lm=self._sub_lm,
            verbose=self.verbose,
            **({"interpreter_factory": self.interpreter_factory} if self.interpreter_factory else {}),
        )
