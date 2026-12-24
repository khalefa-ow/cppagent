"""fix_code handler: find the implicated symbols -> collect context -> generate fixes
(best-of-N) -> apply. File:line diagnostics map to symbols by line range; only without them
(e.g. a wrong output) does the LLM FailureAnalyzer choose, after reading the whole source when
it fits and, for a wrong output, the stderr of a debug probe (run_probe: a temporary copy of one
file with PROBE prints, built and run on the failing input, then restored). Earlier attempts that
left the failure unchanged are passed in as task.metadata["ruled_out_symbols"], a hint only.
Diagnostics come from task.metadata["diagnostics"] (planner.maybe_create_repair_task)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from cppagent.llm.models import Role
from cppagent.llm.signatures import Module, Prediction
from cppagent.modules.generate_code import apply_candidates_and_select, candidates_with_retry
from cppagent.project.context import ContextCollector

if TYPE_CHECKING:
    from cppagent.result import TaskResult
    from cppagent.state import ExecutionState
    from cppagent.task import Task

_FILE_LINE_RE = re.compile(r"([^\s:()]+\.(?:cpp|cc|cxx|h|hpp|hxx)):(\d+):")


class FailureAnalysis(BaseModel):
    likely_symbols: list[str] = Field(default_factory=list)
    summary: str = ""


MAX_LIKELY_SYMBOLS = 5
"""The analyzer's ranked guesses kept: context holds only a few pieces, so more would push the culprit out."""
MAX_LISTED_SYMBOLS = 300


def project_symbol_listing(state: "ExecutionState") -> tuple[list[str], str]:
    """The project's symbol names and a `name  (file)` listing for a prompt, without unbuilt
    sources or CMake's own probes; empty when they cannot be listed."""
    from cppagent.project.build_sources import is_unbuilt, unbuilt_sources

    try:
        root = state.project.root_dir
        unbuilt = unbuilt_sources(root)
        symbols = [s for s in state.project.code_intel.list_symbols() if not is_unbuilt(s.file_path, unbuilt, root)]
    except Exception as exc:  # a broken index must not stop the repair
        print(f"fix_code: could not list project symbols ({type(exc).__name__}: {exc})")
        return [], ""
    first = {}
    for sym in symbols:
        if (sym.file_path or "").replace("\\", "/").split("/")[0] != "build":
            first.setdefault(sym.name, sym)
    lines = [f"{n}  ({s.file_path})" if s.file_path else n for n, s in list(first.items())[:MAX_LISTED_SYMBOLS]]
    return list(first), "\n".join(lines)


def project_source(state: "ExecutionState", max_chars: int | None = None) -> str:
    """The project's built C++ files, whole, when together they fit in `max_chars` (else ""), so
    the analyzer reads the code instead of guessing from the symptoms and the names alone."""
    from cppagent.project.build_sources import unbuilt_sources
    from cppagent.project.context import WHOLE_FILE_CONTEXT_CHARS, project_files

    try:
        root = Path(state.project.root_dir)
        texts = {rel: (root / rel).read_text(errors="replace") for rel in project_files(root, unbuilt_sources(root))}
    except Exception as exc:  # a hint only: the names alone still work
        print(f"fix_code: could not read the project source ({type(exc).__name__}: {exc})")
        return ""
    if not texts or sum(map(len, texts.values())) > (max_chars or WHOLE_FILE_CONTEXT_CHARS):
        return ""
    return "\n\n".join(f"// ===== {rel} =====\n{text}" for rel, text in texts.items())


class FailureAnalyzer(Module):
    def forward(self, task: "Task", diagnostics: str, state: "ExecutionState", symbol_listing: str = "", source: str = "", ruled_out: list[str] | None = None, probe: str = "") -> Prediction:
        probe = f"\n\nA debug probe (temporary stderr prints, already removed again) ran on the failing input:\n{probe}" if probe else ""
        listing = f"\n\nThe project's functions and classes (choose likely_symbols ONLY from these exact names):\n{symbol_listing}" if symbol_listing else ""
        code = f"\n\nThe project's source code, as it is now:\n{source}" if source else ""
        excluded = (
            f"\n\nEarlier repairs aimed at {', '.join(ruled_out)} and the failure stayed EXACTLY the same: "
            "either the defect is in other code, or it is in those but the change made there was not the "
            "right one. Decide from the code and the probe output, not from the earlier guesses."
            if ruled_out else ""
        )
        ranking = (
            f"\n\nReturn at most {MAX_LIKELY_SYMBOLS} likely_symbols, MOST LIKELY FIRST: only those first "
            "ones are shown to the fixer, so a long or unordered list hides the defect. Name the code that "
            "computes the wrong value, not the code that reports it: e.g. for a self-check message on "
            "stderr such as 'verification failed', name what the check verifies (the encoder/decoder it "
            "compares), not main or the printing code. A wrong value can come from ANY phase the data "
            "passes through: where it is loaded and parsed, where it is encoded or stored, where it is "
            "decoded or read back, where it is indexed, and where the query searches and sums it. Follow "
            "the data from where it is produced to where it is printed, not the task's headline feature, "
            "and check that every constant (a size, a width, a count) agrees with the loops, layouts and "
            "index formulas that depend on it: a value that reads back as 0 or a default often was never "
            "stored. In `summary`, name the exact line or constant you suspect and why."
        )
        messages = [
            {
                "role": "system",
                "content": "You are an expert C++ debugger. Given failure diagnostics with no clear "
                "file/line information, identify which function or class names are most likely "
                "implicated.",
            },
            {"role": "user", "content": f"Task: {task.description}\n\nDiagnostics:\n{diagnostics}{listing}{code}{probe}{excluded}{ranking}"},
        ]
        return self._complete(messages, FailureAnalysis, task, state, role="repair")


class DebugProbe(BaseModel):
    hypothesis: str = ""
    file_path: str = ""
    code: str = ""


PROBE_OUTPUT_CHARS = 3000
PROBE_MARK = "PROBE"


class ProbeWriter(Module):
    """Writes a temporary copy of one source file with stderr prints that test a hypothesis
    about a wrong output: reading the code alone, a weak model keeps guessing; the measured
    values (e.g. the first value that does not read back) point at the defect."""

    def forward(self, task: "Task", diagnostics: str, source: str, state: "ExecutionState", ruled_out: list[str] | None = None) -> Prediction:
        earlier = f"\n\nEarlier repairs changed {', '.join(ruled_out)} and the output stayed exactly the same." if ruled_out else ""
        messages = [
            {
                "role": "system",
                "content": "You are an expert C++ debugger. The program builds and runs but prints wrong "
                "values. Before anyone fixes it, you write a DEBUG PROBE: a temporary version of ONE source "
                "file, identical to the current one except for added lines that print measurements to "
                f"stderr, each starting with `{PROBE_MARK} `. The probe is built, run once on the failing "
                "input and then removed, and its output is shown to the fixer.",
            },
            {
                "role": "user",
                "content": f"Task: {task.description}\n\nDiagnostics:\n{diagnostics}{earlier}\n\n"
                f"The project's source code:\n{source}\n\n"
                "Write the probe. Return `hypothesis` (what you suspect and what the probe will show), "
                "`file_path` (the file, as listed above) and `code` (that file's COMPLETE new content). "
                "Do not change stdout, the computation or the control flow; only add stderr prints and "
                "the loops or checks they need. Check every stage the data passes through, not only the one "
                "you suspect, and print the FIRST mismatch of each check with its position and both values: "
                "e.g. that every stored value reads back unchanged after encoding/decoding (compare with "
                "the parsed input), the key constants and sizes, and for one failing query the row range "
                "found, the brute-force range and the values at its edges. Keep the output short (at most "
                "about 40 lines): never print inside per-value loops except for the first mismatch.",
            },
        ]
        return self._complete(messages, DebugProbe, task, state, role="repair")


def run_probe(task: "Task", state: "ExecutionState", diagnostics: str, source: str, ruled_out: list[str]) -> str:
    """Writes, builds and runs a ProbeWriter probe on the task's failing input and restores
    the file; returns its hypothesis and PROBE lines (or why it produced none), "" when it
    could not run at all. Every step is a hint: a failure here never stops the repair."""
    from cppagent.project.exec_runner import binary_from
    from cppagent.validation.harness import run_target_inputs, run_timeout, traced_build, traced_run

    inputs = run_target_inputs(task, state)
    if not inputs or inputs.get("command"):
        return ""
    root = Path(state.project.root_dir)
    try:
        probe = ProbeWriter(lm=state.model_registry.get(Role.REPAIR)).forward(task, diagnostics, source, state, ruled_out).output
    except Exception as exc:
        print(f"fix_code: no debug probe ({type(exc).__name__}: {exc})")
        return ""
    target = (root / probe.file_path).resolve() if probe.file_path else None
    if not probe.code.strip() or target is None or not target.is_file() or root.resolve() not in target.parents:
        return ""
    before = target.read_text()
    try:
        target.write_text(probe.code)
        compiled = traced_build(task, state, clean=False)
        if not compiled.success:
            out = "the probe did not build"
        else:
            binary = binary_from(state.project.root_dir, inputs)
            run = traced_run(task, state, binary, inputs.get("args"), timeout=run_timeout(state, inputs, binary), label=f"{binary} (debug probe)")
            lines = [ln for ln in run.stderr.splitlines() if PROBE_MARK in ln]
            out = "\n".join(lines)[:PROBE_OUTPUT_CHARS] or "the probe printed nothing"
            if not run.success:
                out += "\n(the probe run " + ("timed out" if run.timed_out else f"exited with code {run.exit_code}") + ")"
    except Exception as exc:
        out = f"the probe failed ({type(exc).__name__}: {exc})"
    finally:
        target.write_text(before)
    return f"Hypothesis: {probe.hypothesis}\nOutput:\n{out}"


@dataclass(slots=True)
class ImplicatedSymbol:
    name: str
    file: str
    line: int


def _same_file(symbol_path: str, diagnostic_path: str) -> bool:
    """Symbol paths are root-relative, diagnostics' usually absolute: either may be a suffix."""
    return diagnostic_path.endswith(symbol_path) or symbol_path.endswith(diagnostic_path)


def implicated_symbols_from_diagnostics(state: "ExecutionState", diagnostics_text: str) -> list["ImplicatedSymbol"]:
    """The symbols whose line ranges hold a diagnostic's file:line, with that line (so a large
    symbol can be excerpted around it, see ContextCollector.collect)."""
    implicated: dict[str, ImplicatedSymbol] = {}
    symbols = state.project.code_intel.list_symbols()
    for match in _FILE_LINE_RE.finditer(diagnostics_text):
        file_part, line_no = match.group(1), int(match.group(2))
        for sym in symbols:
            if sym.file_path and _same_file(sym.file_path, file_part) and sym.line_start is not None and sym.line_end is not None:
                if sym.line_start <= line_no <= sym.line_end and sym.name not in implicated:
                    implicated[sym.name] = ImplicatedSymbol(name=sym.name, file=file_part, line=line_no)
    return list(implicated.values())


def fix_candidate_check(task: "Task"):
    """A full_check for apply_candidates_and_select: the task's own output/run/test checks (not
    performance), so a candidate that makes the program right beats one that only compiles."""
    from cppagent.result import TaskResult
    from cppagent.validation.harness import ValidationType, validate_task_result

    kinds = (ValidationType.COMPARE_OUTPUT, ValidationType.RUN, ValidationType.TEST)
    specs = [v for v in task.validation if v.type in kinds]
    if not specs:
        return None
    checked = task.model_copy(update={"validation": specs})

    def check(state: "ExecutionState") -> bool:
        results = validate_task_result(checked, TaskResult(task_id=task.id, success=True), state)
        return bool(results) and all(r.passed for r in results)

    return check


def handle_fix_code(task: "Task", state: "ExecutionState") -> "TaskResult":
    diagnostics_text = str(task.metadata.get("diagnostics", ""))
    implicated = implicated_symbols_from_diagnostics(state, diagnostics_text)
    implicated_names = [i.name for i in implicated]

    if not implicated and diagnostics_text.strip():
        known, listing = project_symbol_listing(state)
        ruled_out = list(task.metadata.get("ruled_out_symbols") or [])
        source = project_source(state)
        # a wrong output has no file:line to follow: measure before guessing
        probe = run_probe(task, state, diagnostics_text, source, ruled_out) if source and task.metadata.get("diagnostic_kind") == "compare_mismatch" else ""
        analyzer = FailureAnalyzer(lm=state.model_registry.get(Role.REPAIR))
        prediction = analyzer.forward(task, diagnostics_text, state, symbol_listing=listing, source=source, ruled_out=ruled_out, probe=probe)
        implicated_names = prediction.output.likely_symbols
        # made-up names resolve to nothing, and the fix would be written against unrelated code
        implicated_names = ([n for n in implicated_names if n in known] or implicated_names)[:MAX_LIKELY_SYMBOLS]
        notes = [f"Debug probe (temporary stderr prints, already removed):\n{probe}" if probe else "",
                 f"Failure analysis: {prediction.output.summary}" if prediction.output.summary else ""]
        if any(notes):  # the fixer sees the measurements and the reasoning, not only the names
            task = task.model_copy(update={"description": "\n\n".join([task.description, *filter(None, notes)])})

    if implicated_names and "symbols" not in task.inputs:
        task = task.model_copy(update={"inputs": {**task.inputs, "symbols": implicated_names}})

    from cppagent.modules.context import enrich_context_if_empty

    context = ContextCollector(state.project).collect(task, state, implicated_lines={i.name: i.line for i in implicated})
    context = enrich_context_if_empty(task, state, context)  # nothing resolved: the model picks by name
    # a build error (file:line) may really be a missing #include; a wrong output cannot be
    candidates = candidates_with_retry(task, context, state, Role.REPAIR, allow_no_op=bool(implicated))
    result = apply_candidates_and_select(task, state, candidates, full_check=fix_candidate_check(task) if len(candidates) > 1 else None)
    result.output = {**(result.output or {}), "implicated_symbols": implicated_names}
    return result
