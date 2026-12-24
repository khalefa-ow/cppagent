"""Output in parts: a change too long for one model answer, written one file (or one group of
functions) at a time.

Used by generate_code, fix_code and optimize_code (through candidates_with_retry) when every
candidate was cut off at the model's output limit (LMOutputTruncated), or at once when the
task sets metadata["split_output"]. The answer is one candidate like any other: a
CodePatchPrediction that writes every planned file, applied and compiled as one unit by
apply_candidates_and_select, so verification stays where it was and is never planned here.

1. Skeleton: one small structured call (OutputSkeleton) lists the files to write, their
   purposes and dependencies, and every function's signature and one-line contract, plus
   the types, constants and rules the parts share. It holds no function bodies.
2. Parts: each file is a part, or several when its estimated size is over PART_LINES (its
   functions split into groups, each group appended to the file so far). Parts are written
   in dependency order, so the code a part calls is already written. Every part is told:
   - the shared interface (the skeleton, plus interface changes made by earlier parts),
   - its own job: the functions to write, and which files call into it,
   - the full text of the already-written files it depends on, and of its own file so far,
   - the file's current content on disk, and the project code collected for the task.
   Lower-priority context is cut first to stay within the context budget (composer.py).
3. A part answers with plain file text (no JSON, so LM.complete can continue it when cut
   off), followed by an optional INTERFACE_MARKER block of signatures it added or changed.
   Those changes are shown to every later part, and an already-written file that owns a
   changed function is written again (once) after the current part.
4. A part still cut off after LM's continuations is split in two and written again; a single
   function that does not fit is kept as it is and left to the build and repair.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from cppagent.llm.lm import TRUNCATED
from cppagent.llm.models import Role
from cppagent.llm.signatures import Prediction
from cppagent.prompts.composer import MAX_USER_CHARS, _allocate_budget, compose
from cppagent.trace.events import OutputPartEvent, OutputPlanEvent

if TYPE_CHECKING:
    from cppagent.project.context import CollectedContext
    from cppagent.state import ExecutionState
    from cppagent.task import Task

PART_LINES = 300
"""Estimated lines one part may write. About 10 tokens per C++ line, so ~3K tokens: well
inside deepseek-chat's 8K output limit, with room for the estimate being low."""

MAX_REWRITES = 1
"""Times a written file is written again because a later part changed its interface."""

MAX_PARTS = 40
"""Hard bound on part calls in one split answer (rewrites and re-splits included)."""

INTERFACE_MARKER = "=== INTERFACE CHANGES ==="


class PlannedFunction(BaseModel):
    name: str
    signature: str
    """The full declaration, e.g. `std::vector<int> parse_ints(const std::string& line);`."""
    contract: str = ""
    """One line: what it takes and returns, ownership, errors and edge cases."""


class PlannedFile(BaseModel):
    path: str
    purpose: str = ""
    depends_on: list[str] = Field(default_factory=list)
    """Other planned files whose functions or types this file uses (e.g. its header)."""
    functions: list[PlannedFunction] = Field(default_factory=list)
    estimated_lines: int = 0


class OutputSkeleton(BaseModel):
    overview: str = ""
    shared_declarations: str = ""
    """C++ text of the types, constants and macros more than one file uses."""
    rules: str = ""
    """Conventions every part follows: naming, error handling, ownership, includes."""
    files: list[PlannedFile]


SKELETON_GUIDANCE = (
    "The full change is too long to write in one answer, so it will be written in parts, one "
    "file (or one group of functions) at a time, by separate calls that each see only this "
    "plan and the parts written before them. Do NOT write any code bodies now. Reply with the "
    "plan:\n"
    "- `files`: every file to create or rewrite completely (sources, headers, CMakeLists.txt, "
    "scripts), headers and other files that are used by many before the files that use them. "
    "A file you leave out stays exactly as it is. For a file that already exists, list EVERY "
    "function it must contain, the unchanged ones too, since it is rewritten whole.\n"
    "- for each file: `purpose` (one line), `depends_on` (the other planned files it uses, e.g. "
    "its header), `functions` (each with `name`, its full declaration as `signature`, and a "
    "one-line `contract`: inputs, output, ownership, errors and edge cases), and "
    "`estimated_lines` of the finished file.\n"
    "- `shared_declarations`: the C++ text of the types, constants and macros more than one "
    "file uses, exactly as they will be written.\n"
    "- `rules`: the conventions every part must follow (naming, error handling, includes).\n"
    "Signatures and contracts are binding: the parts are written separately and must fit together."
)

PART_FORMAT = (
    "Reply with ONLY the text of the file (no JSON, no explanation, no code fence). If you "
    "had to add a function or type that is not in the plan, or change a planned signature, "
    f"end your reply with a line `{INTERFACE_MARKER}` followed by one line per change: the "
    "full declaration and a one-line contract. Leave that block out when nothing changed."
)


class SplitOutputError(RuntimeError):
    """The skeleton was empty or unusable."""


@dataclass
class _Part:
    file: PlannedFile
    functions: list[PlannedFunction]
    first: bool
    """Writes the file from the top (includes, declarations); a later part is appended."""
    last: bool


@dataclass
class _Progress:
    written: dict[str, str] = field(default_factory=dict)
    """Planned file path -> its text so far."""
    changes: list[str] = field(default_factory=list)
    rewrites: dict[str, int] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)
    calls: int = 0


def wants_split(task: "Task") -> bool:
    return bool(task.metadata.get("split_output"))


def generate_in_parts(task: "Task", context: "CollectedContext", state: "ExecutionState", role: Role = Role.CODER, *, reason: str = "") -> Prediction:
    """One candidate (a write_file CodePatchPrediction of every planned file), written in parts."""
    from cppagent.modules.generate_code import CodePatchPrediction, FileContent
    from cppagent.project.context import task_named_files, with_whole_files

    context = with_whole_files(context, state.project, extra_files=task_named_files(task, state.project.root_dir))
    selection = state.prompt_selector.select(task, state, context, purpose="execute")
    lm = state.model_registry.get(role)
    progress = _Progress()

    messages = [*compose(selection, context, task), {"role": "user", "content": SKELETON_GUIDANCE}]
    skeleton_pred = lm.complete(
        messages, response_model=OutputSkeleton, tracer=state.tracer, run_id=state.run_id, task_id=task.id, role=role.value
    )
    progress.usage = dict(skeleton_pred.usage)
    skeleton: OutputSkeleton = skeleton_pred.output
    files = order_files([f for f in skeleton.files if f.path.strip()])
    if not files:
        raise SplitOutputError("the output plan lists no files")
    queue = [p for f in files for p in split_file(f)]
    state.tracer.emit(
        OutputPlanEvent(task_id=task.id, reason=reason, files=[f.path for f in files], num_parts=len(queue))
    )
    print(f"[{task.id}] writing the answer in {len(queue)} parts over {len(files)} files ({reason or 'requested'})")

    system = "\n\n".join([selection.main_prompt, *selection.additional_prompts])
    while queue and progress.calls < MAX_PARTS:
        part = queue.pop(0)
        text, changes, finish = _write_part(task, context, state, lm, role, system, skeleton, files, part, progress)
        if finish == TRUNCATED and len(part.functions) > 1:  # still too long: write it in two halves
            half = len(part.functions) // 2
            queue[:0] = [
                _Part(part.file, part.functions[:half], part.first, False),
                _Part(part.file, part.functions[half:], False, part.last),
            ]
            _event(state, task, part, finish, [], resplit=True)
            continue
        before = progress.written.get(part.file.path, "")
        progress.written[part.file.path] = text if part.first else before.rstrip("\n") + "\n\n" + text
        progress.changes += changes
        _event(state, task, part, finish, changes)
        if part.last:
            queue += [p for p in _rewrites_for(changes, part.file, files, progress) if not _queued(queue, p.file)]

    if queue:
        print(f"[{task.id}] stopped after {MAX_PARTS} part calls; {len(queue)} parts were not written")
    written = [(path, text) for path, text in progress.written.items() if text.strip()]
    if not written:
        raise SplitOutputError("no part produced any text")
    (first_path, first_text), rest = written[0], written[1:]
    output = CodePatchPrediction(
        file_path=first_path,
        strategy="write_file",
        code=_ensure_newline(first_text),
        additional_files=[FileContent(file_path=p, content=_ensure_newline(t)) for p, t in rest],
    )
    return Prediction(output=output, raw_response="", usage=progress.usage)


def order_files(files: list[PlannedFile]) -> list[PlannedFile]:
    """Dependency order (a file after the planned files it depends on), else the plan's order;
    a cycle is broken by taking the earliest file left."""
    by_path = {f.path: f for f in files}
    done: set[str] = set()
    ordered: list[PlannedFile] = []
    left = list(files)
    while left:
        ready = next((f for f in left if all(d in done or d not in by_path or d == f.path for d in f.depends_on)), left[0])
        left.remove(ready)
        done.add(ready.path)
        ordered.append(ready)
    return ordered


def split_file(f: PlannedFile, part_lines: int = PART_LINES) -> list[_Part]:
    """One part, or ceil(estimated_lines / part_lines) parts each writing a run of its functions."""
    n = max(1, min(len(f.functions), math.ceil(max(f.estimated_lines, 1) / part_lines)))
    size = math.ceil(len(f.functions) / n) if f.functions else 0
    groups = [f.functions[i : i + size] for i in range(0, len(f.functions), size)] if size else [[]]
    return [_Part(f, g, i == 0, i == len(groups) - 1) for i, g in enumerate(groups)]


def parse_part(text: str) -> tuple[str, list[str]]:
    """(file text, interface-change lines) of a part's answer, code fences removed."""
    code, _, trailer = text.partition(INTERFACE_MARKER)
    changes = [l.strip().lstrip("-* ").strip() for l in trailer.splitlines()]
    return strip_fence(code), [c for c in changes if c and not c.startswith("```")]


def strip_fence(text: str) -> str:
    """The text inside a ``` fence when the answer is fenced (prose around it dropped)."""
    lines = text.strip("\n").splitlines()
    opens = [i for i, l in enumerate(lines) if l.lstrip().startswith("```")]
    if not opens:
        return "\n".join(lines)
    start = opens[0] + 1
    end = opens[-1] if len(opens) > 1 else len(lines)  # an unclosed fence runs to the end
    return "\n".join(lines[start:end])


def _write_part(task, context, state, lm, role: Role, system: str, skeleton: OutputSkeleton, files, part: _Part, progress: _Progress):
    user = _allocate_budget(_part_sections(task, context, state, skeleton, files, part, progress), MAX_USER_CHARS)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    progress.calls += 1
    pred = lm.complete(messages, tracer=state.tracer, run_id=state.run_id, task_id=task.id, role=role.value)
    for k, v in (pred.usage or {}).items():
        progress.usage[k] = progress.usage.get(k, 0) + v
    text, changes = parse_part(str(pred.output))
    return text, changes, pred.finish_reason


def _part_sections(task, context, state, skeleton: OutputSkeleton, files: list[PlannedFile], part: _Part, progress: _Progress) -> list[tuple[int, str]]:
    """(priority, text) sections of a part's prompt; lower priorities are cut first."""
    f = part.file
    task_text = f"Task: {task.description}"
    if task.expected_output:
        task_text += f"\n\nExpected output: {task.expected_output}"
    sections = [(0, task_text), (0, "Shared interface (binding for every part):\n" + render_interface(skeleton, progress.changes))]

    callers = [g.path for g in files if f.path in g.depends_on and g.path != f.path]
    job = [f"Your part: write `{f.path}` ({f.purpose or 'see the plan'})."]
    names = ", ".join(fn.name for fn in part.functions)
    if part.first and part.last:
        job.append("Write the COMPLETE file" + (f", with these functions: {names}." if names else "."))
    elif part.first:
        job.append(
            f"The file is written in several parts. Write its beginning (includes, declarations, file-local "
            f"helpers) and only these functions: {names}. The rest is appended by later parts."
        )
    else:
        job.append(
            f"The file so far is shown below; your text is appended to it. Write only these functions "
            f"(no includes or declarations already there): {names}."
        )
    job += [f"- {fn.signature}  // {fn.contract}" for fn in part.functions]
    if callers:
        job.append("Called from: " + ", ".join(callers) + " (keep the planned signatures exactly).")
    sections.append((0, "\n".join(job) + "\n\n" + PART_FORMAT))

    if not part.first:
        sections.append((1, f"// ===== {f.path} so far =====\n{progress.written.get(f.path, '')}"))
    deps = [d for d in f.depends_on if d in progress.written and d != f.path]
    if deps:
        sections.append((2, "Already-written files this part uses (exact text):\n" + "\n\n".join(
            f"// ===== {d} =====\n{progress.written[d]}" for d in deps
        )))
    if part.first and progress.written.get(f.path):  # a rewrite after an interface change
        sections.append((1, f"// ===== {f.path} as written before (write it again so it matches the changes) =====\n{progress.written[f.path]}"))
    current = _read(state.project.root_dir, f.path)
    if part.first and current:
        sections.append((3, f"// ===== {f.path} as it is on disk now (to be replaced by your version) =====\n{current}"))
    others = [p for p in context.code_pieces if (p.source_file or "") != f.path and (p.source_file or "") not in progress.written]
    if others:
        sections.append((4, "Other existing project code:\n" + "\n\n".join(f"// {p.source_file or p.name}\n{p.source_text}" for p in others)))
    if context.diagnostics:
        sections.append((1, "Diagnostics/feedback:\n" + "\n".join(context.diagnostics)))
    return sections


def render_interface(skeleton: OutputSkeleton, changes: list[str]) -> str:
    out = []
    if skeleton.overview:
        out.append(f"Overview: {skeleton.overview}")
    if skeleton.rules:
        out.append(f"Rules: {skeleton.rules}")
    if skeleton.shared_declarations.strip():
        out.append("Shared declarations:\n" + skeleton.shared_declarations.strip())
    for f in skeleton.files:
        head = f"File {f.path}: {f.purpose}" + (f" (uses {', '.join(f.depends_on)})" if f.depends_on else "")
        out.append("\n".join([head, *(f"  {fn.signature}  // {fn.contract}" for fn in f.functions)]))
    if changes:
        out.append("Changes made by parts already written (these override the plan above):\n" + "\n".join(f"- {c}" for c in changes))
    return "\n\n".join(out)


def _rewrites_for(changes: list[str], current: PlannedFile, files: list[PlannedFile], progress: _Progress) -> list[_Part]:
    """Parts that write again each already-written file owning a function a change names."""
    out: list[_Part] = []
    for f in files:
        if f.path == current.path or f.path not in progress.written or progress.rewrites.get(f.path, 0) >= MAX_REWRITES:
            continue
        names = [fn.name for fn in f.functions if fn.name]
        if any(re.search(rf"\b{re.escape(n)}\b", c) for n in names for c in changes):
            progress.rewrites[f.path] = progress.rewrites.get(f.path, 0) + 1
            out += split_file(f)
    return out


def _queued(queue: list[_Part], f: PlannedFile) -> bool:
    return any(p.file.path == f.path for p in queue)


def _event(state, task, part: _Part, finish, changes: list[str], *, resplit: bool = False) -> None:
    state.tracer.emit(
        OutputPartEvent(
            task_id=task.id,
            file_path=part.file.path,
            functions=[fn.name for fn in part.functions],
            first=part.first,
            truncated=finish == TRUNCATED,
            resplit=resplit,
            interface_changes=changes,
        )
    )


def _read(root: str, path: str) -> str | None:
    try:
        p = Path(root) / path
        return p.read_text() if p.is_file() else None
    except (OSError, UnicodeDecodeError) as exc:
        print(f"split_output: could not read {path} ({exc})")
        return None


def _ensure_newline(text: str) -> str:
    return text if text.endswith("\n") else text + "\n"
