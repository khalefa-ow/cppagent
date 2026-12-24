"""The functions an RLM can call from its REPL (and DSPyCodeAgent's ReAct calls as tools), for one task.

Each is a plain Python function (type hints and docstring become the tool docs dspy shows
the model) closed over the task and the run's ExecutionState. Anything that changes or
builds the project goes through the ToolRegistry, so allowed_tools is enforced and every
call is traced as tool.* events on the task, exactly as for RecursiveCodeAgent. Results are
plain JSON values, since they cross into the sandbox.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from cppagent.tools import project_ops
from cppagent.validation.harness import run_target_inputs

if TYPE_CHECKING:
    from cppagent.state import ExecutionState
    from cppagent.task import Task

_SKIP_DIRS = {"build", ".cppagent", ".git"}


def list_project_files(root: Path, pattern: str = "**/*") -> list[str]:
    """Project files matching a glob pattern (relative to `root`), excluding build output."""
    return sorted(
        str(p.relative_to(root))
        for p in root.glob(pattern)
        if p.is_file() and not _SKIP_DIRS & set(p.relative_to(root).parts)
    )


def build_tools(task: "Task", state: "ExecutionState", written: list[str]) -> list[Callable[..., Any]]:
    """`written` collects the path of every file the tools change."""
    root = Path(state.project.root_dir).resolve()

    def call(name: str, args: dict[str, Any]) -> Any:
        return state.tool_registry.call(name, args, task, state)

    def resolve(path: str) -> Path:
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"path escapes the project root: {path}")
        return target

    def list_files(pattern: str = "**/*") -> list[str]:
        """Project files matching a glob pattern (relative to the project root), excluding build output."""
        return list_project_files(root, pattern)

    def read_file(path: str) -> str:
        """The full text of a project file (path relative to the project root)."""
        return resolve(path).read_text()

    def write_file(path: str, content: str) -> str:
        """Create or replace a project file with `content` (path relative to the project root; directories are created)."""
        resolve(path)
        return patch({"file_path": path, "diff": content, "strategy": "write_file"})

    def apply_diff(path: str, diff: str) -> str:
        """Apply a unified diff to one project file (headers name `path` directly, no a/ b/ prefixes)."""
        return patch({"file_path": path, "diff": diff, "strategy": "raw_diff"})

    def patch(spec: dict[str, str]) -> str:
        touched = call("apply_patch", {"patches": [spec]})
        written.extend(touched)
        return touched[0]

    def find_symbol(name: str) -> dict | None:
        """Where a C++ symbol (function, class, ...) is declared: file, lines, kind, scope. None if unknown."""
        return call("find_symbol", {"name": name})

    def extract_function(name: str) -> dict | None:
        """A function's source text, file and dependency names, by (qualified) name. None if unknown."""
        return call("extract_function", {"name": name})

    def extract_class(name: str) -> dict | None:
        """A class/struct's source text, file and dependency names. None if unknown."""
        return call("extract_class", {"name": name})

    def build() -> dict:
        """Configure and build the project with CMake. Returns success, the parsed errors and the build output's tail."""
        return project_ops.build(task, state)

    def run_program(args: list[str] | None = None) -> dict:
        """Run the task's program (build it first). Returns exit_code, stdout, stderr and timed_out."""
        return project_ops.run_program(task, state, args)

    def check() -> dict:
        """Run the task's acceptance checks exactly as they are judged after you SUBMIT (build, run, compare output, ...).
        Returns passed and one {type, passed, detail} entry per check."""
        return project_ops.check(task, state)

    tools = [list_files, read_file, write_file, apply_diff, find_symbol, extract_function, extract_class, build]
    if run_target_inputs(task, state):
        tools.append(run_program)
    if task.validation:
        tools.append(check)
    return tools
