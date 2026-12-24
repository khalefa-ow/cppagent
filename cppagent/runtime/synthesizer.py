"""Bottom-up result synthesis for decomposed tasks.

Structural synthesis (success = all children succeeded, artifacts unioned, child_results
embedded) always happens. An LLM ResultSynthesizer additionally runs only when the task has
a non-trivial expected_output — producing a structured conclusion rather than concatenated
text — so pass-through container tasks don't spend an LLM call for nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from cppagent.llm.signatures import Module, Prediction
from cppagent.project.context import CollectedContext, TaskResultSummary, summarize_output
from cppagent.result import TaskResult

if TYPE_CHECKING:
    from cppagent.state import ExecutionState
    from cppagent.task import Task


class SynthesisOutput(BaseModel):
    summary: str


class ResultSynthesizer(Module):
    def forward(self, task: "Task", child_results: dict[str, TaskResult], state: "ExecutionState") -> Prediction:
        from cppagent.prompts.composer import compose

        summaries = [
            TaskResultSummary(task_id=key, description=key, success=r.success, summary=summarize_output(r.output))
            for key, r in child_results.items()
        ]
        context = CollectedContext(previous_results=summaries)
        selection = state.prompt_selector.select(task, state, context, purpose="execute")
        return self._complete(compose(selection, context, task), SynthesisOutput, task, state, role="planner")


def needs_llm_synthesis(task: "Task") -> bool:
    return bool(task.expected_output and task.expected_output.strip())


def synthesize(task: "Task", child_results: dict[str, TaskResult], state: "ExecutionState") -> TaskResult:
    ordered_results = list(child_results.values())
    success = all(r.success for r in ordered_results)
    artifacts = list(dict.fromkeys(a for r in ordered_results for a in r.artifacts))

    output: Any = None
    if success and needs_llm_synthesis(task) and state.model_registry is not None:
        from cppagent.llm.models import Role

        synthesizer = ResultSynthesizer(lm=state.model_registry.get(Role.PLANNER))
        output = synthesizer.forward(task, child_results, state).output.summary

    return TaskResult(task_id=task.id, success=success, output=output, artifacts=artifacts, child_results=ordered_results)
