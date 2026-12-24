"""ToolAgent — a Claude-Code-style agent: one conversation in which the model works through
native tool calls (Read, Edit, Write, Bash, Glob, Grep, Agent, Build, Run, Check, ...) until
it answers without one. See cppagent/ToolAgentPlan.md.

Same interface (agent.run(task) -> TaskResult) and acceptance rules as RecursiveCodeAgent
and RLMCodeAgent: after the model finishes, the task's ValidationSpecs are checked by the
shared harness, and while they fail and task.max_attempts allows, a repair task (built by
maybe_create_repair_task) is added to the SAME conversation as a new user message — the
model continues with everything it already knows. Repairs are children 1.1, 1.2, ... of
the root task in the trace.

The core (loop, prompts, plan mode, subagents, compaction, memory, permissions) is
domain-neutral; C++ comes from the toolkit passed in (cpp_toolkit.py by default).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from cppagent.llm.gate import LLMAborted
from cppagent.llm.models import Role
from cppagent.result import TaskResult
from cppagent.runtime.agent_base import BaseAgent
from cppagent.state import CacheMode, ExecutionState
from cppagent.task import Task
from cppagent.toolagent import prompts
from cppagent.toolagent.config import AgentConfig, AgentHooks
from cppagent.toolagent.cpp_toolkit import cpp_tools
from cppagent.toolagent.loop import offered_tools, run_conversation
from cppagent.toolagent.session import RunContext, Session
from cppagent.toolagent.subagents import agent_tool
from cppagent.toolagent.tools import AgentTool, core_tools, enter_plan_mode
from cppagent.tools.registry import ToolRegistry
from cppagent.trace.tracer import Tracer
from cppagent.validation.harness import validate_and_trace

if TYPE_CHECKING:
    from cppagent.llm.models import ModelRegistry
    from cppagent.project.cpp_project import CPPProject


def default_toolkit() -> list[AgentTool]:
    return [*core_tools(), agent_tool(), *cpp_tools()]


class ToolAgent(BaseAgent):
    def __init__(
        self,
        project: "CPPProject",
        models: "ModelRegistry",
        tracer: Tracer | None = None,
        tool_registry: ToolRegistry | None = None,
        *,
        config: AgentConfig | None = None,
        hooks: AgentHooks | None = None,
        tools: list[AgentTool] | None = None,
    ):
        """models: Role.TOOL runs the conversation; Role.TOOL_SUB the subagents (falls back to
        TOOL). tools replaces the default toolkit (core tools + Agent + the C++ toolkit)."""
        super().__init__(project, models, tracer, tool_registry)
        self.config = config or AgentConfig()
        self.hooks = hooks or AgentHooks()
        if self.config.permission_mode == "ask" and self.hooks.confirm is None:
            raise ValueError('permission_mode="ask" needs AgentHooks.confirm')
        self.toolkit = {t.name: t for t in (tools if tools is not None else default_toolkit())}

    def run(self, task: str | Task, *, cache: CacheMode = True) -> TaskResult:
        """cache is recorded on run.start for parity with RecursiveCodeAgent; this agent keeps
        no task-result cache — model answers are cached by the LMs themselves."""
        return self._run(task, cache, self._start)

    def _start(self, task: Task, state: ExecutionState) -> TaskResult:
        """The first attempt, then repairs in the same conversation while the checks fail:
        each repair task arrives as a new user message (BaseAgent._solve)."""
        run = RunContext(state=state, config=self.config, hooks=self.hooks, toolkit=self.toolkit, models=self.models)
        session: Session | None = None

        def attempt(t: Task) -> TaskResult:
            nonlocal session
            if session is None:
                session = self._new_session(t, run)
            else:
                session.lm = self.models.get(Role.TOOL)  # the next model of a ladder, if there is one
                session.messages.append({"role": "user", "content": prompts.repair_prompt(t, self._can_check(run, session, t))})
            return self._attempt(t, run, session)

        return self._solve(task, state, attempt)

    def _new_session(self, task: Task, run: RunContext) -> Session:
        """System prompt, then one user message: instruction files, memory index, plan-mode
        reminder (if the run starts in plan mode) and the task."""
        lm = self.models.get(Role.TOOL)
        session = Session(task=task, lm=lm, role=Role.TOOL.value)
        if self.config.plan_mode:
            enter_plan_mode(run, session)
        parts = [p for p in (prompts.instruction_reminder(run), prompts.memory_reminder(run)) if p]
        parts += session.reminders
        session.reminders.clear()
        parts.append(prompts.task_prompt(task, self._can_check(run, session, task)))
        session.messages = [
            {"role": "system", "content": prompts.system_prompt(run, getattr(lm, "model", ""))},
            {"role": "user", "content": "\n\n".join(parts)},
        ]
        session.head = len(session.messages)
        return session

    @staticmethod
    def _can_check(run: RunContext, session: Session, task: Task) -> bool:
        """Whether Check will be offered for `task` once out of plan mode."""
        previous = session.task, session.plan_mode
        session.task, session.plan_mode = task, False
        try:
            return any(t.name == "Check" for t in offered_tools(run, session))
        finally:
            session.task, session.plan_mode = previous

    def _attempt(self, task: Task, run: RunContext, session: Session) -> TaskResult:
        """Runs the conversation until the model stops calling tools, then validates."""
        state = run.state
        session.task, session.turns = task, 0
        first_written = len(session.written)
        validate = True
        try:
            text = run_conversation(run, session)
            if session.plan_mode:
                validate = False  # no code was meant to change yet
                result = TaskResult(
                    task_id=task.id,
                    success=False,
                    attempt=task.attempt,
                    output={"summary": text, "plan_file": str(session.plan_file)},
                    error="the conversation ended in plan mode: the plan was not approved with ExitPlanMode",
                )
            else:
                result = TaskResult(task_id=task.id, success=True, attempt=task.attempt, output={"summary": text, "turns": session.turns})
        except LLMAborted:
            raise
        except Exception as exc:
            result = TaskResult(task_id=task.id, success=False, attempt=task.attempt, error=f"{type(exc).__name__}: {exc}")
        result.artifacts = sorted(set(session.written[first_written:]))
        state.artifacts.extend(result.artifacts)
        return validate_and_trace(task, result, state) if validate else result
