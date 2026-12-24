"""RecursiveCodeAgent — the high-level facade that assembles every piece (project, model
registry, prompt registry/selector, tool registry, cache, tracer, task-type handlers) into
a single `agent.run(task)` call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from cppagent.modules.fix_code import handle_fix_code
from cppagent.modules.generate_code import handle_generate_code
from cppagent.modules.optimize_code import handle_optimize_code
from cppagent.prompts.selector import RuleBasedPromptSelector
from cppagent.result import TaskResult
from cppagent.runtime.agent_base import BaseAgent
from cppagent.runtime.runner import run_task
from cppagent.state import CacheMode
from cppagent.task import Task, TaskType
from cppagent.tools.registry import ToolRegistry
from cppagent.trace.tracer import Tracer

if TYPE_CHECKING:
    from cppagent.cache.base import Cache
    from cppagent.llm.models import ModelRegistry
    from cppagent.project.cpp_project import CPPProject
    from cppagent.prompts.registry import PromptRegistry

_DEFAULT_TASK_HANDLERS = {
    TaskType.GENERATE_CODE: handle_generate_code,
    TaskType.FIX_CODE: handle_fix_code,
    TaskType.OPTIMIZE_CODE: handle_optimize_code,
}


class RecursiveCodeAgent(BaseAgent):
    def __init__(
        self,
        project: "CPPProject",
        models: "ModelRegistry",
        prompts: "PromptRegistry",
        cache: "Cache | None" = None,
        tracer: Tracer | None = None,
        tool_registry: ToolRegistry | None = None,
        max_recursion_depth: int = 8,
    ):
        super().__init__(project, models, tracer, tool_registry)
        self.prompts = prompts
        self.cache = cache
        self.max_recursion_depth = max_recursion_depth
        self.prompt_selector = RuleBasedPromptSelector(prompts)
        self.task_handlers = dict(_DEFAULT_TASK_HANDLERS)

    def run(
        self,
        task: str | Task,
        *,
        cache: CacheMode = True,
        max_recursion_depth: int | None = None,
    ) -> TaskResult:
        return self._run(
            task,
            cache,
            run_task,
            cache=self.cache,
            prompt_selector=self.prompt_selector,
            max_recursion_depth=max_recursion_depth if max_recursion_depth is not None else self.max_recursion_depth,
            task_handlers=self.task_handlers,
        )
