"""generate_code handler: context -> prompts -> LLM (best-of-N) -> patch -> apply.

Validation is not this handler's job: the runner checks task.validation afterwards. The N
candidates of one call are tried in order and count as ONE attempt; when none passes, the
failed result is repaired like any other (runtime/planner.py).
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from cppagent.llm.models import Role
from cppagent.llm.signatures import Module, Prediction
from cppagent.project.context import ContextCollector, task_named_files, with_whole_files
from cppagent.project.patch import Patch, PatchApplyError
from cppagent.result import TaskResult
from cppagent.trace.events import PatchAppliedEvent, PatchGeneratedEvent
from cppagent.validation.compile import format_compile_errors

if TYPE_CHECKING:
    from cppagent.project.context import CollectedContext
    from cppagent.state import ExecutionState
    from cppagent.task import Task

DEFAULT_NUM_CANDIDATES = 3


class FileContent(BaseModel):
    file_path: str
    content: str


class CodePatchPrediction(BaseModel):
    file_path: str
    symbol_name: str | None = None
    strategy: Literal["insert_function", "insert_class", "raw_diff", "write_file"]
    code: str
    additional_files: list[FileContent] = Field(default_factory=list)
    """Further whole files of the SAME candidate, for a change that only compiles as a whole
    (e.g. a CMakeLists.txt plus its sources)."""


_PATCH_FORMAT_GUIDANCE = (
    "Choose exactly one strategy for `code`:\n"
    '- "raw_diff": `code` must be a standard unified diff with plain headers '
    '"--- <file_path>" and "+++ <file_path>" using the EXACT file_path value verbatim '
    '(do NOT prefix paths with "a/" or "b/" — this is applied with `patch -p0`, which does '
    "not strip any path prefix). Include a few lines of unchanged context around each "
    "change, exactly matching the existing file content shown above, so the patch applies "
    "cleanly. Do not include a diff --git line, index line, or any other git-specific "
    "header — only the --- / +++ / @@ hunk format.\n"
    '- "write_file": `code` is the COMPLETE content of file_path (not a diff). Use it to '
    "create a file that does not exist yet (source, header, CMakeLists.txt, ...) or to "
    "rewrite a small file wholesale.\n"
    '- "insert_function" / "insert_class": `code` must be the COMPLETE new function or '
    "class definition (signature and full body) to insert — not a diff — and `symbol_name` "
    "must be set to its name.\n"
    "Prefer raw_diff for a small change to existing code; prefer insert_function/insert_class "
    "only when adding a brand new function or class that doesn't exist yet; use write_file for "
    "new files. When a file is shown as a COMPLETE FILE above and the change touches several "
    "places in it (or you are unsure the diff context matches exactly), use write_file with the "
    "whole new content of that file instead of a diff: a diff that does not apply changes nothing.\n"
    "Copy every unchanged context line of a raw_diff verbatim from the code shown above; never "
    "write context lines (e.g. #include lines) you were not shown. Your change must implement "
    "the task: a patch that only adds or removes #include, blank or comment lines changes "
    "nothing the program does and is rejected unless the task is purely about a missing "
    "include. If the code you must change is not shown, rewrite the whole function or file it "
    "belongs to rather than emitting such a placeholder patch.\n"
    "If the change spans several files that only compile together (e.g. creating a project: "
    "CMakeLists.txt plus its sources), put one file in file_path/code and every other file, "
    "with its complete content, in `additional_files` — the whole candidate is applied and "
    "compiled as one unit. Otherwise leave `additional_files` empty."
)

NO_OP_FEEDBACK = (
    "\n\nIMPORTANT: your previous answer only added or removed #include, blank or comment "
    "lines, which cannot change what the program does, so it was rejected. Make the actual "
    "change the task asks for in the logic of the code shown above (for a failure, trace the "
    "failing input through it step by step). If the code is too broken or too unclear to "
    "patch, rewrite the affected functions, or the whole file with write_file."
)

_TRIVIAL_LINE = re.compile(r"^\s*(#\s*include\b.*|//.*|/\*.*|\*/.*|\*(?:\s+[^;=]*)?|)\s*$")
"""An #include, blank or comment line (a `*` line only with a space after it and no `;`/`=`,
so `*out = b;` is code)."""


class CodeGenerator(Module):
    def forward(self, task, context, selection, state, n: int = 1, role: str = "coder") -> Prediction | list[Prediction]:
        from cppagent.prompts.composer import compose

        messages = [*compose(selection, context, task), {"role": "user", "content": _PATCH_FORMAT_GUIDANCE}]
        return self._complete(messages, CodePatchPrediction, task, state, role=role, n=n)


def generate_candidates(task: "Task", context: "CollectedContext", state: "ExecutionState", role: Role = Role.CODER) -> list[Prediction]:
    """task.metadata["num_candidates"] patch candidates from `role`'s model, with the execute
    prompts: the generation step generate_code, fix_code and optimize_code share."""
    context = with_whole_files(context, state.project, extra_files=task_named_files(task, state.project.root_dir))
    selection = state.prompt_selector.select(task, state, context, purpose="execute")
    k = int(task.metadata.get("num_candidates", DEFAULT_NUM_CANDIDATES))
    predictions = CodeGenerator(lm=state.model_registry.get(role)).forward(task, context, selection, state, n=k, role=role.value)
    return predictions if isinstance(predictions, list) else [predictions]


def to_patches(output: CodePatchPrediction) -> list[Patch]:
    """The primary patch plus one write_file Patch per additional_files entry."""
    primary = Patch(file_path=output.file_path, diff=output.code, strategy=output.strategy, symbol_name=output.symbol_name)
    return [primary, *(Patch(file_path=f.file_path, diff=f.content, strategy="write_file") for f in output.additional_files)]


def is_no_op_patch(output) -> bool:
    """A raw_diff (writing no other files) whose changed lines are all #include, comment or
    blank lines: weak models emit this when they do not find the code to change."""
    try:
        if getattr(output, "strategy", None) != "raw_diff" or getattr(output, "additional_files", None):
            return False
        lines = str(output.code).splitlines()
        return all(_TRIVIAL_LINE.match(l[1:]) for l in lines if l[:1] in "+-" and not l.startswith(("+++", "---")))
    except Exception:  # an odd candidate shape: let the normal validation judge it
        return False


def candidates_with_retry(task, context, state: "ExecutionState", role: Role = Role.CODER, *, allow_no_op: bool = False) -> list[Prediction]:
    """generate_candidates, asked once more (saying why) when every candidate is a no-op patch;
    substantive candidates first. `allow_no_op` (a build error may be a missing #include)
    skips the retry, not the ordering. When every candidate was cut off at the model's output
    limit (or the task sets metadata["split_output"]), the one candidate is written in parts
    instead (modules/split_output.py)."""
    from cppagent.llm.lm import LMOutputTruncated
    from cppagent.modules.split_output import generate_in_parts, wants_split

    if wants_split(task):
        return [generate_in_parts(task, context, state, role, reason="the task asks for split output")]
    try:
        candidates = generate_candidates(task, context, state, role)
    except LMOutputTruncated as exc:
        print(f"[{task.id}] the answer did not fit the model's output limit; writing it in parts")
        return [generate_in_parts(task, context, state, role, reason=str(exc))]
    if not allow_no_op and candidates and all(is_no_op_patch(c.output) for c in candidates):
        print(f"[{task.id}] every candidate only changed #include/comment lines; asking again")
        retry = task.model_copy(update={"description": task.description + NO_OP_FEEDBACK})
        candidates = generate_candidates(retry, context, state, role) or candidates
    return sorted(candidates, key=lambda c: is_no_op_patch(c.output))


def quick_validate_compile(state: "ExecutionState") -> bool:
    """The cheap candidate gate: does it compile? (The task's own checks run afterwards.) A
    "command" task has nothing to build, so every candidate passes."""
    from cppagent.validation.harness import names_command

    return names_command(None, state) or state.project.validate(clean=True).success


def _read(root_dir: str, file_path: str) -> str | None:
    p = Path(root_dir) / file_path
    return p.read_text() if p.exists() else None


def _restore(root_dir: str, snapshots: dict[str, str | None]) -> None:
    """Puts a rejected candidate's files back as they were, so the next candidate's diff
    (written against the original) applies to the original."""
    for file_path, before in snapshots.items():
        p = Path(root_dir) / file_path
        if before is not None:
            p.write_text(before)
        elif p.exists():
            p.unlink()


def changed_symbols(state: "ExecutionState", snapshots: dict[str, str | None]) -> list[str]:
    """Innermost functions/classes whose lines differ between each snapshot and the file now,
    for the repair history: later attempts can see where earlier fixes went."""
    try:
        symbols = state.project.code_intel.list_symbols()
    except Exception as exc:  # a broken index must not fail an accepted patch
        print(f"changed_symbols: could not list symbols ({type(exc).__name__}: {exc})")
        return []
    names: list[str] = []
    for file_path, before in snapshots.items():
        try:
            after = _read(state.project.root_dir, file_path)
        except OSError as exc:
            print(f"changed_symbols: could not read {file_path} ({exc})")
            continue
        if after is None or after == before:
            continue
        matcher = difflib.SequenceMatcher(a=(before or "").splitlines(), b=after.splitlines(), autojunk=False)
        lines = {ln for tag, _, _, j1, j2 in matcher.get_opcodes() if tag != "equal" for ln in range(j1 + 1, max(j2, j1 + 1) + 1)}
        hits = [
            s
            for s in symbols
            if s.file_path
            and (s.file_path.endswith(file_path) or file_path.endswith(s.file_path))
            and s.line_start is not None
            and s.line_end is not None
            and any(s.line_start <= ln <= s.line_end for ln in lines)
        ]
        hits.sort(key=lambda s: s.line_end - s.line_start)
        names += [s.name for s in hits] or [f"{file_path} (outside any function)"]
    return list(dict.fromkeys(names))[:8]


def _apply(state: "ExecutionState", patches: list[Patch]) -> list[str]:
    for p in patches:
        state.project.stage_patch(p)
    return state.project.commit_patches()


def apply_candidates_and_select(task: "Task", state: "ExecutionState", predictions: list[Prediction], *, quick_validate=quick_validate_compile,
                                full_check=None, score=None) -> TaskResult:
    """Applies candidate i and quick-validates; the first pass wins. A failed candidate's files
    are restored before the next. With `full_check` (callable(state) -> bool, e.g.
    fix_candidate_check) a winner must pass it too, and when none does the first candidate
    that passed quick validation and really changed code is applied again: a candidate that
    merely compiles no longer beats a later one that fixes the output. With `score`
    (callable(state) -> (number, data) or None, lower is better, e.g. a timing) and more than
    one candidate, every winner is scored and the best one is applied; its data is in
    output["score_data"]."""
    root = state.project.root_dir
    errors: list[str] = []
    fallback: int | None = None
    ranked = score is not None and len(predictions) > 1
    scored: list[tuple[float, int, Any]] = []
    for i, prediction in enumerate(predictions):
        patches = to_patches(prediction.output)
        state.tracer.emit(PatchGeneratedEvent(task_id=task.id, file_path=patches[0].file_path, strategy=patches[0].strategy, candidate_index=i))
        snapshots = {p.file_path: _read(root, p.file_path) for p in patches}
        try:
            touched = _apply(state, patches)
            passed = quick_validate(state)
        except (PatchApplyError, ValueError) as exc:  # this candidate did not apply: try the next
            touched, passed = [], False
            errors.append(f"candidate {i + 1}: {str(exc)[:600]}")
        winner = passed and (full_check is None or _safe_check(full_check, state))
        if passed and not winner and fallback is None and _changes_code(root, prediction, snapshots):
            fallback = i
        if winner and ranked:
            measured = _safe_score(score, state)
            if measured is not None:
                scored.append((float(measured[0]), i, measured[1]))
            state.tracer.emit(PatchAppliedEvent(task_id=task.id, files=touched, candidate_index=i, selected=False))
            _restore(root, snapshots)
            state.project.reindex()
            continue
        state.tracer.emit(PatchAppliedEvent(task_id=task.id, files=touched, candidate_index=i, selected=winner))
        if winner:  # commit_patches reindexed, so changed_symbols sees the new line ranges
            return _selected(task, state, patches[0], i, i + 1, snapshots, touched)
        if i < len(predictions) - 1 or fallback is not None or scored:
            _restore(root, snapshots)
            state.project.reindex()

    if scored:  # the best scored candidate, applied again
        value, best, data = min(scored, key=lambda s: (s[0], s[1]))
        patches = to_patches(predictions[best].output)
        snapshots = {p.file_path: _read(root, p.file_path) for p in patches}
        try:
            touched = _apply(state, patches)
            if quick_validate(state):
                state.tracer.emit(PatchAppliedEvent(task_id=task.id, files=touched, candidate_index=best, selected=True))
                result = _selected(task, state, patches[0], best, len(predictions), snapshots, touched)
                result.output.update(score=value, score_data=data, scores={i: v for v, i, _ in scored})
                return result
            _restore(root, snapshots)
            state.project.reindex()
        except (PatchApplyError, ValueError) as exc:
            errors.append(f"candidate {best + 1} (re-applied): {str(exc)[:600]}")

    if fallback is not None:  # none passed the full check: keep the first real change that built
        patches = to_patches(predictions[fallback].output)
        snapshots = {p.file_path: _read(root, p.file_path) for p in patches}
        try:
            touched = _apply(state, patches)
            if quick_validate(state):
                state.tracer.emit(PatchAppliedEvent(task_id=task.id, files=touched, candidate_index=fallback, selected=True))
                return _selected(task, state, patches[0], fallback, len(predictions), snapshots, touched)
        except (PatchApplyError, ValueError) as exc:
            errors.append(f"candidate {fallback + 1} (re-applied): {str(exc)[:600]}")

    error = "no candidate passed quick validation"
    error += "; the patches did not apply:\n" + "\n".join(errors) if errors else ""
    return TaskResult(task_id=task.id, success=False, output={"candidates_tried": len(predictions)}, error=error + _build_errors(state))


def _changes_code(root: str, prediction: Prediction, snapshots: dict[str, str | None]) -> bool:
    """Whether an applied candidate changed any file by more than #includes or comments."""
    try:
        return not is_no_op_patch(prediction.output) and any(_read(root, f) != before for f, before in snapshots.items())
    except OSError:
        return True


def _safe_score(score, state: "ExecutionState"):
    try:
        return score(state)
    except Exception as exc:  # an unscorable candidate is simply not ranked
        print(f"apply_candidates_and_select: scoring failed ({type(exc).__name__}: {exc})")
        return None


def _safe_check(check, state: "ExecutionState") -> bool:
    try:
        return bool(check(state))
    except Exception as exc:  # a broken check only loses the ranking, never the candidate
        print(f"apply_candidates_and_select: full check failed ({type(exc).__name__}: {exc})")
        return False


def _selected(task, state, patch, index: int, tried: int, snapshots, touched) -> TaskResult:
    output = {
        "patch": {"file_path": patch.file_path, "strategy": patch.strategy},
        "selected_candidate": index,
        "candidates_tried": tried,
        "changed_symbols": changed_symbols(state, snapshots),
    }
    return TaskResult(task_id=task.id, success=True, output=output, artifacts=touched)


def _build_errors(state: "ExecutionState") -> str:
    """The last candidate stays applied: its build errors are what a repair needs to see."""
    try:
        compiled = state.project.validate(clean=False)
    except Exception:  # a broken build setup must not mask the candidate failure itself
        return ""
    return "" if compiled.success else "; the last candidate's build errors:\n" + format_compile_errors(compiled.errors)


def handle_generate_code(task: "Task", state: "ExecutionState") -> TaskResult:
    from cppagent.modules.context import enrich_context_if_empty

    context = enrich_context_if_empty(task, state, ContextCollector(state.project).collect(task, state))
    return apply_candidates_and_select(task, state, candidates_with_retry(task, context, state))
