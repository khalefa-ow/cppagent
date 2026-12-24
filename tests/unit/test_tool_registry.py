
import pytest

from cppagent.state import ExecutionState
from cppagent.task import Task
from cppagent.tools.registry import (
    ToolArgumentError,
    ToolNotFoundError,
    ToolPermissionError,
    ToolRegistry,
    ToolSpec,
)
from cppagent.trace.events import BaseEvent
from cppagent.trace.tracer import NullTracer


class RecordingTracer(NullTracer):
    def __init__(self):
        self.events: list[BaseEvent] = []

    def emit(self, event: BaseEvent) -> None:
        self.events.append(event)


def _state(tracer=None) -> ExecutionState:
    return ExecutionState(
        run_id="r1",
        root_task=Task(id="1", description="root"),
        project=object(),
        tracer=tracer or NullTracer(),
    )


def test_call_unregistered_tool_raises():
    registry = ToolRegistry()
    task = Task(id="1", description="t")
    with pytest.raises(ToolNotFoundError):
        registry.call("nonexistent", {}, task, _state())


def test_call_disallowed_tool_raises_and_traces_denial():
    registry = ToolRegistry()
    called = []
    registry.register(ToolSpec(name="compile", description="compile it"), lambda args, task, state: called.append(1))
    task = Task(id="1", description="t", allowed_tools=["extract_function"])
    tracer = RecordingTracer()
    with pytest.raises(ToolPermissionError):
        registry.call("compile", {}, task, _state(tracer))
    assert called == []
    assert any(e.event == "tool.denied" for e in tracer.events)


def test_call_allowed_tool_succeeds_and_traces_request_and_result():
    registry = ToolRegistry()
    registry.register(
        ToolSpec(name="compile", description="compile it"),
        lambda args, task, state: "compiled",
    )
    task = Task(id="1", description="t", allowed_tools=["compile"])
    tracer = RecordingTracer()
    result = registry.call("compile", {}, task, _state(tracer))
    assert result == "compiled"
    event_types = [e.event for e in tracer.events]
    assert event_types == ["tool.request", "tool.result"]
    assert tracer.events[1].success is True


def test_malformed_args_rejected_before_tool_runs():
    registry = ToolRegistry()
    spy = []
    registry.register(
        ToolSpec(
            name="extract_function",
            description="extract a function",
            input_schema={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        ),
        lambda args, task, state: spy.append(args),
    )
    task = Task(id="1", description="t", allowed_tools=["extract_function"])
    with pytest.raises(ToolArgumentError):
        registry.call("extract_function", {}, task, _state())
    assert spy == []
