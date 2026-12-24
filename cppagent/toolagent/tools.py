"""The tools a ToolAgent conversation can call — the domain-neutral core set.

An AgentTool is a native function-calling schema plus a function (args, run, session) ->
str; what it returns (or the message of the ToolError it raises) is the tool result the
model reads. Tools that change or build the project go through the run's ToolRegistry
(apply_patch, compile, run, ...), so a task's allowed_tools is enforced and those steps are
traced exactly as for the other agents; `requires` names those registry tools, and a tool
is only offered to a task that allows all of them.

Domain toolkits (cpp_toolkit.py) add more AgentTools; the Agent tool lives in subagents.py.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from cppagent.toolagent import memory, prompts
from cppagent.trace.events import AgentPlanModeEvent

if TYPE_CHECKING:
    from cppagent.toolagent.session import RunContext, Session

ToolFn = Callable[[dict[str, Any], "RunContext", "Session"], str]

SKIP_DIRS = {"build", ".cppagent", ".git"}
_MAX_READ_LINES = 2000
_MAX_LINE_CHARS = 2000
_MAX_MATCHES = 200


class ToolError(Exception):
    """A tool call that could not be done; the message is what the model is told."""


@dataclass(frozen=True)
class AgentTool:
    name: str
    description: str
    parameters: dict[str, Any]
    """JSON Schema of the arguments — sent to the model and checked before the call."""
    fn: ToolFn
    read_only: bool = False
    """Changes nothing in the project: allowed in plan mode, read-only subagents and the
    read_only permission mode."""
    requires: tuple[str, ...] = ()
    available: Callable[["RunContext", "Session"], bool] | None = None
    """Offered only when this returns True (e.g. Run only for a task that names a program)."""

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


def _object(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required or [], "additionalProperties": False}


# --- paths ------------------------------------------------------------------


def resolve_path(run: "RunContext", path: str) -> Path:
    """An absolute path, or one relative to the project root; it must lie in the project
    root or the memory directory."""
    given = Path(path).expanduser()
    target = (given if given.is_absolute() else run.root / given).resolve()
    roots = [run.root]
    mem = memory.root(run.config.memory_dir)
    if mem is not None:
        roots.append(mem)
    if not any(target == r or target.is_relative_to(r) for r in roots):
        where = "the project root" + (" or the memory directory" if mem is not None else "")
        raise ToolError(f"{path} is outside {where} ({', '.join(map(str, roots))})")
    return target


def display(run: "RunContext", path: Path) -> str:
    return str(path.relative_to(run.root)) if path.is_relative_to(run.root) else str(path)


def _skipped(run: "RunContext", path: Path) -> bool:
    return path.is_relative_to(run.root) and bool(SKIP_DIRS & set(path.relative_to(run.root).parts))


def _plan_guard(session: "Session", target: Path) -> None:
    if session.plan_mode and target != session.plan_file:
        raise ToolError(f"plan mode is active: the only file you may change is the plan file {session.plan_file}")


def write_text(run: "RunContext", session: "Session", target: Path, content: str) -> None:
    """Writes a file for Write/Edit. Project files go through apply_patch (traced, counted as
    the task's artifacts, allowed_tools enforced); the plan file and memories are written
    directly. In plan mode only the plan file may be written."""
    _plan_guard(session, target)
    if target.is_relative_to(run.root) and not target.is_relative_to(run.root / ".cppagent"):
        patch = {"file_path": display(run, target), "diff": content, "strategy": "write_file"}
        session.written.extend(run.state.tool_registry.call("apply_patch", {"patches": [patch]}, session.task, run.state))
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    session.read_paths.add(target)


# --- files ------------------------------------------------------------------


def _read(args: dict[str, Any], run: "RunContext", session: "Session") -> str:
    target = resolve_path(run, args["file_path"])
    if target.is_dir():
        raise ToolError(f"{args['file_path']} is a directory; use Glob to list it")
    if not target.is_file():
        raise ToolError(f"file does not exist: {args['file_path']}")
    lines = target.read_text(errors="replace").splitlines()
    session.read_paths.add(target)
    if not lines:
        return "(empty file)"
    start = max(int(args.get("offset") or 1), 1)
    limit = max(int(args.get("limit") or _MAX_READ_LINES), 1)
    chunk = lines[start - 1 : start - 1 + limit]
    out = "\n".join(f"{i:6}\t{line[:_MAX_LINE_CHARS]}" for i, line in enumerate(chunk, start=start))
    rest = len(lines) - (start - 1 + len(chunk))
    if rest > 0:
        out += f"\n… {rest} more lines (read on with offset={start + len(chunk)})"
    return out or f"(the file has only {len(lines)} lines)"


def _write(args: dict[str, Any], run: "RunContext", session: "Session") -> str:
    target = resolve_path(run, args["file_path"])
    _plan_guard(session, target)
    if target.exists() and target not in session.read_paths:
        raise ToolError(f"{args['file_path']} already exists; Read it before overwriting it")
    content = args["content"]
    write_text(run, session, target, content)
    return f"Wrote {display(run, target)} ({len(content.splitlines())} lines)."


def _edit(args: dict[str, Any], run: "RunContext", session: "Session") -> str:
    target = resolve_path(run, args["file_path"])
    _plan_guard(session, target)
    if not target.is_file():
        raise ToolError(f"file does not exist: {args['file_path']} (use Write to create it)")
    if target not in session.read_paths:
        raise ToolError(f"Read {args['file_path']} before editing it")
    old, new = args["old_string"], args["new_string"]
    if old == new:
        raise ToolError("old_string and new_string are identical")
    text = target.read_text()
    count = text.count(old) if old else 0
    if count == 0:
        raise ToolError("old_string was not found in the file; Read it again and copy the exact text, indentation included")
    if count > 1 and not args.get("replace_all"):
        raise ToolError(f"old_string occurs {count} times; add surrounding lines to make it unique, or set replace_all")
    replaced = count if args.get("replace_all") else 1
    write_text(run, session, target, text.replace(old, new, replaced))
    return f"Edited {display(run, target)}: replaced {replaced} occurrence(s)."


# --- search -----------------------------------------------------------------


def _glob(args: dict[str, Any], run: "RunContext", session: "Session") -> str:
    base = resolve_path(run, args.get("path") or ".")
    matches = sorted(p for p in base.glob(args["pattern"]) if p.is_file() and not _skipped(run, p))
    if not matches:
        return "No files found."
    shown = [display(run, p) for p in matches[:_MAX_MATCHES]]
    more = len(matches) - len(shown)
    return "\n".join(shown) + (f"\n… {more} more (narrow the pattern)" if more > 0 else "")


def _grep(args: dict[str, Any], run: "RunContext", session: "Session") -> str:
    try:
        regex = re.compile(args["pattern"], re.IGNORECASE if args.get("ignore_case") else 0)
    except re.error as exc:
        raise ToolError(f"invalid regular expression: {exc}") from exc
    base = resolve_path(run, args.get("path") or ".")
    files = [base] if base.is_file() else sorted(p for p in base.glob(args.get("glob") or "**/*") if p.is_file())
    files_only = bool(args.get("files_only"))
    out: list[str] = []
    for path in files:
        if _skipped(run, path):
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if b"\0" in data[:1024]:
            continue  # binary
        for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), start=1):
            if regex.search(line):
                out.append(display(run, path) if files_only else f"{display(run, path)}:{number}:{line[:300]}")
                if files_only:
                    break
        if len(out) >= _MAX_MATCHES:
            out.append(f"… stopped at {_MAX_MATCHES} matches (narrow the pattern or path)")
            break
    return "\n".join(out) or "No matches."


# --- shell ------------------------------------------------------------------


def _bash(args: dict[str, Any], run: "RunContext", session: "Session") -> str:
    timeout = min(float(args.get("timeout") or run.config.bash_timeout), 600.0)
    run.index_stale = True  # the command may have changed files behind the symbol index
    try:
        proc = subprocess.run(
            args["command"],
            shell=True,
            cwd=run.root,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        partial = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode(errors="replace")
        return f"Command timed out after {timeout:g}s.\n{partial}".rstrip()
    parts = [f"exit code {proc.returncode}"]
    if proc.stdout:
        parts.append(proc.stdout.rstrip())
    if proc.stderr:
        parts.append("[stderr]\n" + proc.stderr.rstrip())
    return "\n".join(parts)


# --- interaction and plan mode ---------------------------------------------


def _ask_user(args: dict[str, Any], run: "RunContext", session: "Session") -> str:
    options = args.get("options") or []
    if run.hooks.ask_user is None:
        return (
            "No user is available to answer. Choose the option you recommend, say in your final message "
            "which one you chose and why, and continue."
        )
    return f"The user answered: {run.hooks.ask_user(args['question'], options)}"


def plan_file(run: "RunContext", session: "Session") -> Path:
    if session.plan_file is None:
        session.plan_file = run.root / ".cppagent" / "plans" / f"{run.state.run_id}-{session.task.id}.md"
    return session.plan_file


def enter_plan_mode(run: "RunContext", session: "Session") -> None:
    """Turns plan mode on and queues the plan-mode reminder for the next user message."""
    path = plan_file(run, session)
    session.plan_mode = True
    session.reminders.append(prompts.plan_mode_reminder(path, path.exists()))
    run.state.tracer.emit(AgentPlanModeEvent(task_id=session.task.id, active=True, plan_file=str(path)))


def _enter_plan_mode(args: dict[str, Any], run: "RunContext", session: "Session") -> str:
    if session.plan_mode:
        raise ToolError("plan mode is already active")
    enter_plan_mode(run, session)
    return f"Entered plan mode. Explore the code, write your plan to {session.plan_file}, then call ExitPlanMode."


def _exit_plan_mode(args: dict[str, Any], run: "RunContext", session: "Session") -> str:
    if not session.plan_mode:
        raise ToolError("plan mode is not active")
    path = plan_file(run, session)
    plan = path.read_text() if path.is_file() else ""
    if not plan.strip():
        raise ToolError(f"the plan file {path} is empty; write your plan there first")
    decision = run.hooks.approve_plan(plan) if run.hooks.approve_plan is not None else True
    approved = decision is True
    run.state.tracer.emit(
        AgentPlanModeEvent(task_id=session.task.id, active=not approved, approved=approved, plan_file=str(path))
    )
    if approved:
        session.plan_mode = False
        return f"The user approved your plan ({path}). Start implementing it now; the full tool set is available again."
    feedback = f" Their feedback: {decision}" if isinstance(decision, str) and decision.strip() else ""
    return f"The user rejected the plan. Stay in plan mode, revise {path} and call ExitPlanMode again.{feedback}"


def core_tools() -> list[AgentTool]:
    path_arg = {"type": "string", "description": "Absolute, or relative to the project root"}
    return [
        AgentTool(
            "Read",
            "Read a text file. Returns lines as `number<TAB>text`; use offset/limit for long files.",
            _object(
                {
                    "file_path": path_arg,
                    "offset": {"type": "integer", "description": "First line to read (1-based)"},
                    "limit": {"type": "integer", "description": f"Number of lines (default {_MAX_READ_LINES})"},
                },
                ["file_path"],
            ),
            _read,
            read_only=True,
        ),
        AgentTool(
            "Edit",
            "Replace an exact string in a file you have Read. old_string must match the file exactly (indentation "
            "included) and be unique unless replace_all is set.",
            _object(
                {
                    "file_path": path_arg,
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                ["file_path", "old_string", "new_string"],
            ),
            _edit,
            requires=("apply_patch",),
        ),
        AgentTool(
            "Write",
            "Create a file, or fully overwrite one you have Read. Parent directories are created. Prefer Edit for "
            "changes to an existing file.",
            _object({"file_path": path_arg, "content": {"type": "string"}}, ["file_path", "content"]),
            _write,
            requires=("apply_patch",),
        ),
        AgentTool(
            "Glob",
            "List project files matching a glob pattern such as `src/**/*.cpp` (build output excluded).",
            _object({"pattern": {"type": "string"}, "path": {"type": "string", "description": "Directory to search in"}}, ["pattern"]),
            _glob,
            read_only=True,
        ),
        AgentTool(
            "Grep",
            "Search file contents with a Python regular expression. Returns `path:line:text` lines, or only the "
            "matching paths with files_only.",
            _object(
                {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "description": "File or directory to search (default: the project root)"},
                    "glob": {"type": "string", "description": "Only files matching this glob, e.g. `**/*.h`"},
                    "ignore_case": {"type": "boolean"},
                    "files_only": {"type": "boolean"},
                },
                ["pattern"],
            ),
            _grep,
            read_only=True,
        ),
        AgentTool(
            "Bash",
            "Run a shell command in the project root and return its exit code and output. Prefer the dedicated "
            "tools for reading, editing and searching files.",
            _object(
                {"command": {"type": "string"}, "timeout": {"type": "number", "description": "Seconds (max 600)"}},
                ["command"],
            ),
            _bash,
            requires=("bash",),
        ),
        AgentTool(
            "AskUserQuestion",
            "Ask the user a decision you cannot make from the task, the code or sensible defaults. Put the "
            "recommended option first.",
            _object(
                {
                    "question": {"type": "string"},
                    "options": {
                        "type": "array",
                        "items": _object({"label": {"type": "string"}, "description": {"type": "string"}}, ["label"]),
                    },
                },
                ["question", "options"],
            ),
            _ask_user,
            read_only=True,
        ),
        AgentTool(
            "EnterPlanMode",
            "Switch into plan mode before a non-trivial change: read-only exploration, then a written plan "
            "submitted with ExitPlanMode.",
            _object({}),
            _enter_plan_mode,
            read_only=True,
        ),
        AgentTool(
            "ExitPlanMode",
            "Submit the plan you wrote to the plan file for approval; on approval plan mode ends.",
            _object({}),
            _exit_plan_mode,
            read_only=True,
        ),
    ]
