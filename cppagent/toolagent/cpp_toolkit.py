"""The C++ toolkit: Build, Run, Check and FindSymbol over the run's CPPProject.

The ToolAgent core knows nothing about C++; this is the plugin that ToolAgent loads by
default. Build / Run / Check share their implementation with RLMCodeAgent's REPL
functions (tools/project_ops.py).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from cppagent.toolagent.tools import AgentTool, _object
from cppagent.tools import project_ops
from cppagent.validation.harness import run_target_inputs

if TYPE_CHECKING:
    from cppagent.toolagent.session import RunContext, Session


def _json(value: Any) -> str:
    return json.dumps(value, indent=1, default=str)


def _build(args: dict[str, Any], run: "RunContext", session: "Session") -> str:
    return _json(project_ops.build(session.task, run.state))


def _run(args: dict[str, Any], run: "RunContext", session: "Session") -> str:
    return _json(project_ops.run_program(session.task, run.state, args.get("args")))


def _check(args: dict[str, Any], run: "RunContext", session: "Session") -> str:
    return _json(project_ops.check(session.task, run.state))


def _find_symbol(args: dict[str, Any], run: "RunContext", session: "Session") -> str:
    state, task = run.state, session.task
    if run.index_stale:  # a Bash command may have changed sources since the index was built
        state.project.reindex()
        run.index_stale = False
    symbol = state.tool_registry.call("find_symbol", {"name": args["name"]}, task, state)
    if symbol is None:
        return f"No symbol named {args['name']!r} is known. Try Grep."
    source = None
    extract = {"function": "extract_function", "method": "extract_function", "class": "extract_class", "struct": "extract_class"}
    tool = extract.get(str(symbol.get("kind", "")).lower())
    if tool and state.tool_registry.has(tool):
        try:
            source = state.tool_registry.call(tool, {"name": args["name"]}, task, state)
        except Exception:  # the location alone is still useful
            source = None
    return _json({"symbol": symbol, "source": source})


def cpp_tools() -> list[AgentTool]:
    return [
        AgentTool(
            "Build",
            "Configure and build the project with CMake. Returns success, the parsed compiler errors and the "
            "output's tail.",
            _object({}),
            _build,
            requires=("compile",),
        ),
        AgentTool(
            "Run",
            "Run the task's program (Build first). Returns exit_code, stdout, stderr and timed_out.",
            _object({"args": {"type": "array", "items": {"type": "string"}, "description": "Command-line arguments"}}),
            _run,
            requires=("run",),
            available=lambda run, session: run_target_inputs(session.task, run.state) is not None,
        ),
        AgentTool(
            "Check",
            "Run the task's acceptance checks (build, run, compare output, ...) exactly as your work is judged. "
            "Returns passed and one {type, passed, detail} entry per check.",
            _object({}),
            _check,
            available=lambda run, session: bool(session.task.validation),
        ),
        AgentTool(
            "FindSymbol",
            "Where a C++ symbol (function, class, ...) is declared — file, lines, kind, scope — and, for functions "
            "and classes, its source and dependency names.",
            _object({"name": {"type": "string", "description": "Plain or qualified name"}}, ["name"]),
            _find_symbol,
            read_only=True,
            requires=("find_symbol",),
        ),
    ]
