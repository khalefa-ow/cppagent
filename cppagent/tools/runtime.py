"""The default tools, registered into a ToolRegistry. Each is (args, task, state) -> Any and
reads the project from state.project, never from a reference captured at registration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cppagent.project.exec_runner import binary_from
from cppagent.project.patch import Patch
from cppagent.tools.registry import ToolFn, ToolRegistry, ToolSpec
from cppagent.validation.harness import run_target_inputs, run_timeout, traced_build, traced_run

if TYPE_CHECKING:
    from cppagent.intel.base import CodeSnippet, SymbolInfo
    from cppagent.state import ExecutionState
    from cppagent.task import Task


def _symbol_to_dict(sym: "SymbolInfo | None") -> dict[str, Any] | None:
    keys = ("name", "kind", "scope", "file_path", "line_start", "line_end")
    return None if sym is None else {k: getattr(sym, k) for k in keys}


def _snippet_to_dict(snippet: "CodeSnippet | None") -> dict[str, Any] | None:
    if snippet is None:
        return None
    keys = ("name", "kind", "source_text", "source_file")
    return {**{k: getattr(snippet, k) for k in keys}, "dependencies": sorted(snippet.dependencies)}


def _tool_find_symbol(args: dict, task: "Task", state: "ExecutionState") -> dict | None:
    return _symbol_to_dict(state.project.code_intel.get_symbol(args["name"]))


def _tool_extract_function(args: dict, task: "Task", state: "ExecutionState") -> dict | None:
    return _snippet_to_dict(state.project.code_intel.get_code(args["name"], kind="function"))


def _tool_extract_class(args: dict, task: "Task", state: "ExecutionState") -> dict | None:
    return _snippet_to_dict(state.project.code_intel.get_code(args["name"], kind="class"))


def _tool_get_dependencies(args: dict, task: "Task", state: "ExecutionState") -> dict[str, Any]:
    intel = state.project.code_intel
    snippet = intel.get_code(args["symbol_name"])
    names = snippet.dependencies if snippet is not None else []
    return {"dependencies": sorted(names), "resolved_symbols": [_symbol_to_dict(s) for s in intel.resolve_symbols(names)]}


def _tool_apply_patch(args: dict, task: "Task", state: "ExecutionState") -> list[str]:
    for p in args["patches"]:
        state.project.stage_patch(Patch(**p))
    return state.project.commit_patches()


def _tool_compile(args: dict, task: "Task", state: "ExecutionState") -> dict:
    return traced_build(task, state, clean=args.get("clean", True)).model_dump()


def _tool_run(args: dict, task: "Task", state: "ExecutionState") -> dict:
    if not (args.get("target_name") or args.get("binary_path") or args.get("command")):
        # a planned run step names no program: use the one on the task, an ancestor or the root
        inherited = run_target_inputs(task, state) or {}
        args = {**{k: inherited[k] for k in ("target_name", "binary_path", "command", "args", "timeout", "timeout_ratio") if k in inherited}, **args}
    if args.get("command"):  # a non-CMake program such as ["python3", "setup.py"], run as given
        command = [str(c) for c in args["command"]]
        binary_path = " ".join(command)
        binary, run_args = command[0], [*command[1:], *(args.get("args") or [])]
    else:
        binary_path = binary = binary_from(state.project.root_dir, args)
        run_args = args.get("args")
    result = traced_run(task, state, binary, run_args, timeout=run_timeout(state, args, binary_path), label=binary_path)
    outcome = {k: getattr(result, k) for k in ("success", "exit_code", "stdout", "stderr", "timed_out")}
    return {"binary_path": binary_path, "args": args.get("args") or [], **outcome}


def _schema(required: tuple[str, ...] = (), **properties: str) -> dict[str, Any]:
    """An object schema whose properties are given as name=JSON type."""
    schema: dict[str, Any] = {"type": "object", "properties": {k: {"type": t} for k, t in properties.items()}}
    if required:
        schema["required"] = list(required)
    return schema


_NAME = _schema(("name",), name="string")
_DEFAULT_TOOLS: list[tuple[str, str, dict[str, Any], ToolFn]] = [
    ("find_symbol", "Look up a project symbol by name.", _NAME, _tool_find_symbol),
    ("extract_function", "Extract a function/method's source and dependencies by qualified name.", _NAME, _tool_extract_function),
    ("extract_class", "Extract a class/struct's source and dependencies by name.", _NAME, _tool_extract_class),
    ("get_dependencies", "Resolve a symbol's dependency names to real project symbols.", _schema(("symbol_name",), symbol_name="string"), _tool_get_dependencies),
    ("apply_patch", "Stage and commit one or more patches to the project.", _schema(("patches",), patches="array"), _tool_apply_patch),
    ("compile", "Compile the current project state and report structured diagnostics.", _schema(clean="boolean"), _tool_compile),
    (
        "run",
        "Run a compiled binary (identified by binary_path or target_name) and capture its output.",
        _schema(binary_path="string", target_name="string", args="array", timeout="number"),
        _tool_run,
    ),
]


def register_default_tools(registry: ToolRegistry) -> None:
    for name, description, input_schema, fn in _DEFAULT_TOOLS:
        registry.register(ToolSpec(name=name, description=description, input_schema=input_schema), fn)
