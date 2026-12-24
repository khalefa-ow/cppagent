"""Regression test: the planner's prompt must expose each tool's exact argument names
(not just bare tool names), since the LLM otherwise guesses plausible-sounding but wrong
keys (observed live: it called the "run" tool with {"command": "./app"} instead of
{"target_name": "app"} when only given the tool's name)."""

from cppagent.runtime.planner import _describe_tools
from cppagent.state import ExecutionState
from cppagent.task import Task
from cppagent.tools.registry import ToolRegistry, ToolSpec


def _state() -> ExecutionState:
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="run",
            description="Run a compiled binary and capture its output.",
            input_schema={
                "type": "object",
                "properties": {
                    "binary_path": {"type": "string"},
                    "target_name": {"type": "string"},
                },
            },
        ),
        lambda args, task, state: None,
    )
    registry.register(
        ToolSpec(
            name="find_symbol",
            description="Look up a project symbol by name.",
            input_schema={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        ),
        lambda args, task, state: None,
    )
    return ExecutionState(run_id="r1", root_task=Task(id="1", description="root"), project=object(), tool_registry=registry)


def test_describe_tools_lists_exact_argument_names():
    state = _state()
    text = _describe_tools(state, ["run", "find_symbol"])
    assert "binary_path" in text
    assert "target_name" in text
    assert "name* (string)" in text  # required arg marked with *


def test_describe_tools_empty_list_returns_placeholder():
    state = _state()
    assert _describe_tools(state, []) == "(no tools available)"
