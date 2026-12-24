"""EvolveAgent: AlphaEvolve-style evolutionary search over versions of the project.

Each iteration samples a parent (mostly the best, else one of the top few), shows the model
its files, its verdict (failing checks, or measured time plus the program's stderr report)
and diffs of other good candidates, and asks for one candidate as complete files. It is
written into the project, judged by the task's own ValidationSpecs and, for the speed
objective, timed with measure_performance. Every candidate is kept.

Objective "correct" stops at the first passing candidate; "speed" searches for the fastest
correct one until `iterations` or `patience` runs out; "auto" picks speed for a PERFORMANCE
check, an optimize_code task or inputs.iterations. Speed is measured, never read from the
program: the seed (the project as it was) is the baseline. Candidates hold source files
only (population.py), so data and gold files are never touched. The best candidate is left
in the project and verified; repairs continue the SAME population (BaseAgent._solve).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from cppagent.llm.gate import LLMAborted
from cppagent.llm.models import Role
from cppagent.project.exec_runner import binary_from, measure_performance
from cppagent.project.patch import PatchApplyError
from cppagent.result import TaskResult
from cppagent.runtime.agent_base import BaseAgent
from cppagent.state import CacheMode, ExecutionState
from cppagent.task import Task, TaskType
from cppagent.trace.events import (
    OptimizationResultEvent,
    OptimizationStartEvent,
    PatchAppliedEvent,
    PatchGeneratedEvent,
    PerformanceMeasurementEvent,
)
from cppagent.tools.registry import ToolPermissionError, ToolRegistry
from cppagent.trace.tracer import Tracer
from cppagent.validation.harness import ValidationType, run_target_inputs, run_timeout, validate_and_trace, validate_task_result

from cppagent.evolveagent.population import Candidate, Population, is_source, program_diff, snapshot, write_program

if TYPE_CHECKING:
    from cppagent.llm.models import ModelRegistry
    from cppagent.project.cpp_project import CPPProject

Objective = Literal["auto", "correct", "speed"]

FEEDBACK_CHARS = 6000
PROGRAM_CHARS = 120_000
"""The parent's files are shown in full up to this many characters in total."""


class EditedFile(BaseModel):
    path: str
    """Path relative to the project root, e.g. "main.cpp" or "src/index.hpp"."""
    content: str
    """The COMPLETE new content of the file."""


class EvolveEdit(BaseModel):
    summary: str = ""
    """One or two sentences: what this candidate changes and why it should be better."""
    files: list[EditedFile] = Field(default_factory=list)
    """Every file this candidate creates or changes, each with its complete content. Files not listed stay as they are."""


SYSTEM_PROMPT = (
    "You are one step of an evolutionary search over versions of a C++ project. You are shown a "
    "parent version, how the framework judged it, and other good versions. Write ONE new candidate "
    "that is better than the parent: if the parent fails its checks, make it pass them; if it is "
    "correct, make it faster without changing its output. The framework builds, runs and checks "
    "your candidate itself, so never print or hard-code expected answers, never special-case the "
    "inputs, and never edit data, gold or query files (they are shared and cannot be changed). "
    "Answer with the complete content of every file you change; unchanged files may be left out."
)


class EvolveAgent(BaseAgent):
    def __init__(
        self,
        project: "CPPProject",
        models: "ModelRegistry",
        tracer: Tracer | None = None,
        tool_registry: ToolRegistry | None = None,
        *,
        iterations: int = 8,
        patience: int = 4,
        objective: Objective = "auto",
        measure_iterations: int = 3,
        top_k: int = 4,
        exploit: float = 0.7,
        seed: int = 0,
    ):
        """iterations: candidates per attempt; patience: (speed) stop after this many in a row
        that do not beat the best; measure_iterations: timed runs per candidate unless
        inputs.iterations says otherwise; top_k / exploit: parent sampling (Population.sample)."""
        super().__init__(project, models, tracer, tool_registry)
        if iterations < 1:
            raise ValueError("iterations must be at least 1")
        self.iterations = iterations
        self.patience = patience
        self.objective = objective
        self.measure_iterations = measure_iterations
        self.top_k = top_k
        self.exploit = exploit
        self.seed = seed
        self.last_population: Population | None = None
        """The population of the most recent run(), for inspection."""
        self._on_disk: dict[str, str] = {}

    def run(self, task: str | Task, *, cache: CacheMode = True) -> TaskResult:
        """`cache` is only recorded on run.start; the LMs cache model answers themselves."""
        return self._run(task, cache, self._start)

    # -- the run ---------------------------------------------------------------------------

    def _start(self, task: Task, state: ExecutionState) -> TaskResult:
        population = Population(seed=self.seed)
        self.last_population = population
        self._on_disk = snapshot(self.project.root_dir)
        return self._solve(task, state, lambda t: self._evolve(t, state, population))

    def _evolve(self, task: Task, state: ExecutionState, population: Population) -> TaskResult:
        """One attempt: seed the population (first attempt only), search, verify the best."""
        started = time.monotonic()
        state.task_registry.setdefault(task.id, task)
        speed = self._wants_speed(task, state)
        if not population.candidates:
            if speed:
                state.tracer.emit(OptimizationStartEvent(task_id=task.id))
            seed = Candidate(id=0, parent_id=None, files=dict(self._on_disk), iteration=0, summary="the project as it was")
            self._evaluate(seed, task, state, speed, phase="baseline")
            population.add(seed)
            self._report(task, seed)

        best = population.best()
        stale = 0
        try:
            for _ in range(self.iterations):
                if best is not None and best.correct and (not speed or stale >= self.patience):
                    break
                child = self._propose(task, state, population, stale)
                if child is None:
                    stale += 1
                    continue
                population.add(child)
                self._report(task, child)
                new_best = population.best()
                stale = 0 if new_best is not best and new_best.score() > best.score() else stale + 1
                best = new_best
        except BaseException as exc:
            self._keep_best(task, state, population, exc)
            raise

        self._save(population, state)
        return self._finish(task, state, population, speed, started)

    def _propose(self, task: Task, state: ExecutionState, population: Population, stale: int) -> Candidate | None:
        """One evaluated candidate from a sampled parent; None when the answer is unusable or changes nothing."""
        parent, context = population.sample(top_k=self.top_k, exploit=self.exploit)
        prompt = self._prompt(task, parent, context, population, stale)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        try:
            prediction = self.models.get(Role.EVOLVE).complete(
                messages, response_model=EvolveEdit, tracer=state.tracer, run_id=state.run_id, task_id=task.id, role=Role.EVOLVE.value
            )
        except LLMAborted:
            raise
        except Exception as exc:  # one bad call must not end the search and lose the best candidate
            print(f"[{task.id}] evolve: no usable answer ({type(exc).__name__}: {exc})")
            return None
        edit: EvolveEdit = prediction.output
        files = dict(parent.files)
        rejected = []
        for f in edit.files:
            rel = f.path.strip().removeprefix("./")
            if is_source(rel):
                files[rel] = f.content
            else:
                rejected.append(f.path)
        if rejected:
            print(f"[{task.id}] evolve: ignored files outside the project's source: {', '.join(rejected)}")
        if files == parent.files:
            print(f"[{task.id}] evolve: the answer changed nothing")
            return None

        child = Candidate(id=population.next_id(), parent_id=parent.id, files=files, iteration=len(population.candidates), summary=edit.summary.strip())
        twin = next((c for c in population.candidates if c.files == files), None)
        if twin is not None:  # already judged: reuse the verdict instead of building again
            child.correct, child.checks_passed, child.runtime_ms, child.feedback = twin.correct, twin.checks_passed, twin.runtime_ms, twin.feedback
            return child
        self._evaluate(child, task, state, self._wants_speed(task, state), phase="candidate")
        return child

    def _finish(self, task: Task, state: ExecutionState, population: Population, speed: bool, started: float) -> TaskResult:
        best = population.best()
        seed = population.candidates[0]
        touched = self._apply(best, task, state, selected=True)
        try:
            self.project.reindex()
        except Exception as exc:  # the index only serves symbol lookups; the files are what count
            print(f"[{task.id}] evolve: reindex failed ({type(exc).__name__}: {exc})")
        output = {"best_candidate": best.id, "candidates": len(population.candidates), "summary": best.summary, "lineage": self._lineage(best, population)}
        if speed:
            output |= {"baseline_ms": seed.runtime_ms, "best_ms": best.runtime_ms}
            if seed.runtime_ms and best.runtime_ms and best.correct:
                output["speedup"] = round(seed.runtime_ms / best.runtime_ms, 3)
            final_ms = best.runtime_ms if best.correct else None
            duration_s = round(time.monotonic() - started, 3)
            state.tracer.emit(OptimizationResultEvent(task_id=task.id, success=best.correct, baseline_ms=seed.runtime_ms, final_ms=final_ms, duration_s=duration_s))
        changed = sorted(k for k in best.files.keys() | seed.files.keys() if best.files.get(k) != seed.files.get(k))
        result = TaskResult(task_id=task.id, success=True, attempt=task.attempt, output=output, artifacts=changed or touched)
        state.artifacts.extend(result.artifacts)
        return validate_and_trace(task, result, state)

    # -- evaluation ------------------------------------------------------------------------

    def _apply(self, candidate: Candidate, task: Task, state: ExecutionState, *, selected: bool) -> list[str]:
        """Makes the project match `candidate` through the apply_patch tool (permissions, trace),
        called for a deletion too: removing a file also needs the permission."""
        root = Path(self.project.root_dir)
        patches = [
            {"file_path": rel, "diff": text, "strategy": "write_file"}
            for rel, text in candidate.files.items()
            if self._on_disk.get(rel) != text or not (root / rel).exists()
        ]
        dropped = {rel: self._on_disk[rel] for rel in self._on_disk.keys() - candidate.files.keys()}
        touched: list[str] = []
        if patches or dropped:
            touched = list(state.tool_registry.call("apply_patch", {"patches": patches}, task, state))
            touched = sorted(touched + write_program(self.project.root_dir, {}, dropped))
        self._on_disk = dict(candidate.files)
        state.tracer.emit(PatchAppliedEvent(task_id=task.id, files=touched, candidate_index=candidate.id, selected=selected))
        return touched

    def _evaluate(self, candidate: Candidate, task: Task, state: ExecutionState, speed: bool, *, phase: str) -> None:
        """Writes the candidate and judges it: the task's checks, then (speed, if correct) its time."""
        changed = [k for k in candidate.files if candidate.files.get(k) != self._on_disk.get(k)]
        state.tracer.emit(PatchGeneratedEvent(task_id=task.id, file_path=(changed or [""])[0], strategy="write_file", candidate_index=candidate.id))
        try:
            self._apply(candidate, task, state, selected=False)
        except ToolPermissionError:  # an OSError too, but it is the task's rule, not this candidate's fault
            raise
        except (PatchApplyError, OSError) as exc:  # e.g. a path outside the project
            print(f"[{task.id}] evolve: candidate {candidate.id} could not be written ({type(exc).__name__}: {exc})")
            self._on_disk = snapshot(self.project.root_dir)  # some of its files may have been written
            candidate.feedback = f"the candidate could not be written: {exc}"
            return
        verdicts = validate_task_result(task, TaskResult(task_id=task.id, success=True), state)
        candidate.checks_passed = sum(v.passed for v in verdicts)
        candidate.correct = all(v.passed for v in verdicts)
        if not candidate.correct:
            failing = [f"{v.spec.type.value}: {v.detail or 'failed'}" for v in verdicts if not v.passed]
            candidate.feedback = _cut("\n\n".join(failing), FEEDBACK_CHARS)
            return
        if not speed:
            return
        inputs = run_target_inputs(task, state) or {}
        try:
            binary = binary_from(self.project.root_dir, inputs)
            iterations = int(inputs.get("iterations") or self.measure_iterations)
            timeout = run_timeout(state, inputs, binary)
            perf = measure_performance(binary, inputs.get("args"), iterations=iterations, timeout=timeout, cwd=self.project.root_dir)
        except (RuntimeError, ValueError, OSError) as exc:
            candidate.correct = False
            candidate.feedback = f"the program passed its checks but could not be timed: {exc}"
            return
        candidate.runtime_ms = perf.runtime_ms
        state.first_measurements.setdefault(binary, perf)
        state.tracer.emit(PerformanceMeasurementEvent(task_id=task.id, phase=phase, runtime_ms=perf.runtime_ms, iterations=perf.iterations))
        report = perf.stderr.strip()
        candidate.feedback = f"mean wall time {perf.runtime_ms:.1f} ms over {perf.iterations} run(s)"
        candidate.feedback += f"; the program's own report on stderr:\n{report}" if report else ""

    def _wants_speed(self, task: Task, state: ExecutionState) -> bool:
        if self.objective != "auto":
            return self.objective == "speed"
        inputs = run_target_inputs(task, state) or {}
        measurable = bool(inputs.get("target_name") or inputs.get("binary_path"))
        asked = task.type == TaskType.OPTIMIZE_CODE or bool(inputs.get("iterations"))
        return measurable and (asked or any(s.type == ValidationType.PERFORMANCE for s in task.validation))

    # -- prompt ----------------------------------------------------------------------------

    def _prompt(self, task: Task, parent: Candidate, context: list[Candidate], population: Population, stale: int) -> str:
        parts = [f"# Task\n\n{task.description.strip()}"]
        if task.expected_output:
            parts.append(f"# What success looks like\n\n{task.expected_output.strip()}")

        files = "\n\n".join(f"## {rel}\n```\n{text}\n```" for rel, text in sorted(parent.files.items()))
        changed = lambda c: f"What it changed: {c.summary}\n\n" if c.summary else ""  # noqa: E731
        files = _cut(files, PROGRAM_CHARS) or "(the project has no source files yet: create them)"
        parts.append(f"# Parent: candidate {parent.id} ({parent.status()})\n\n{changed(parent)}{files}")
        if parent.feedback:
            parts.append(f"# How the framework judged the parent\n\n{parent.feedback}")

        for other in context:
            diff = program_diff(parent.files, other.files)
            parts.append(f"# Another candidate: {other.id} ({other.status()})\n\n{changed(other)}Its difference from the parent:\n```diff\n{diff}```")

        tried = [c for c in population.candidates if c.parent_id == parent.id][-4:]
        if tried:
            lines = "\n".join(f"- candidate {c.id}: {c.summary or '(no summary)'} -> {c.status()}" for c in tried)
            parts.append(f"# Already tried from this parent (do not repeat these)\n\n{lines}")

        best = population.best()
        if parent.correct:
            goal = (
                f"The parent is correct. Make it faster while keeping its output exactly the same. "
                f"The best so far is candidate {best.id} ({best.status()}). Work on what the timing report shows "
                "as the largest cost first."
            )
        else:
            goal = "The parent fails its checks. Fix the cause shown above; keep everything that already works."
        if stale >= 2:
            goal += (
                f"\n\nThe last {stale} candidates did not beat the best one. Do not make another small tweak: try a "
                "substantially different approach (another algorithm, data structure, memory layout or parsing strategy)."
            )
        parts.append(f"# Your candidate\n\n{goal}")
        return "\n\n".join(parts)

    # -- bookkeeping -----------------------------------------------------------------------

    @staticmethod
    def _lineage(candidate: Candidate, population: Population) -> list[int]:
        by_id = {c.id: c for c in population.candidates}
        chain, current = [], candidate
        while current is not None and current.id not in chain:
            chain.append(current.id)
            current = by_id.get(current.parent_id) if current.parent_id is not None else None
        return list(reversed(chain))

    @staticmethod
    def _report(task: Task, candidate: Candidate) -> None:
        origin = "seed" if candidate.parent_id is None else f"from {candidate.parent_id}"
        print(f"[{task.id}] evolve: candidate {candidate.id} ({origin}): {candidate.status()}", flush=True)

    def _keep_best(self, task: Task, state: ExecutionState, population: Population, cause: BaseException) -> None:
        """The search ends early with `cause`: leave the best candidate (not the last) and save."""
        print(f"[{task.id}] evolve: search stopped ({type(cause).__name__}: {cause}); keeping the best candidate", flush=True)
        try:
            if population.candidates:
                self._apply(population.best(), task, state, selected=True)
            self._save(population, state)
        except Exception as exc:  # the original failure is the one to report
            print(f"[{task.id}] evolve: could not restore the best candidate ({type(exc).__name__}: {exc})", flush=True)

    def _save(self, population: Population, state: ExecutionState) -> None:
        try:
            population.save(Path(self.project.root_dir) / ".cppagent" / "evolve" / f"population_{state.run_id}_{time.strftime('%Y%m%d_%H%M%S')}.json")
        except OSError as exc:
            print(f"evolve: could not save the population ({exc})")


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n... (cut at {limit} characters)"

