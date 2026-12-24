"""Steering: a human-in-the-loop optimize session on one speed task.

The user gives a direction (an idea, a constraint, "try X in phase Y"); an agent implements
it as one run of the task with that direction added; the session then judges the result
itself (build, the task's correctness checks, then a timed measurement) and keeps the change
when it is correct and faster than the program the idea started from, or puts the program
back. Every idea, its outcome and the measured numbers are kept in a session log and shown
to the next idea's agent, so it does not repeat what was tried.

    session = SteerSession(root, task, run_agent)       # run_agent(task) -> TaskResult
    session.start()                                     # judges the program as it is
    entry = session.try_idea("parse with mmap and from_chars")
    session.decide(entry, keep=None)                    # None: keep iff correct and clearly faster

The judging is the agent's own machinery (CPPProject.validate, validate_task_result,
measure_performance), so a session's numbers are the ones an agent's speed check sees.
usecase/steer.py is the terminal front end.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from cppagent.project.cpp_project import CPPProject
from cppagent.project.exec_runner import binary_from, measure_performance, profile_hotspots
from cppagent.result import TaskResult
from cppagent.runtime.programs import ProgramStore, program_hash, snapshot
from cppagent.state import ExecutionState
from cppagent.task import Task
from cppagent.validation.harness import ValidationType, run_timeout, validate_task_result
from cppagent.validation.performance import PerformanceResult, clearly_faster, noise_margin

STEER_DIR = Path(".cppagent") / "steer"
AUTO_DIRECTION = ("No direction from the user this time: choose the single most promising optimization yourself, from "
                  "the measurements and the ideas already tried, and implement it.")
UNCHANGED_NOTE = ("## The previous attempt at this direction changed nothing\nIts changes failed the checks (or none was "
                  "made), so the program is as it was. Implement the direction, and check the edge cases and limits the "
                  "change could break before you finish.")


def failure_summary(result: TaskResult, limit: int = 3000) -> str:
    """The errors and failed checks of a run, deepest (latest) last."""
    lines: list[str] = []

    def walk(r: TaskResult) -> None:
        if r.error:
            lines.append(r.error[:400])
        lines.extend(f"{v.spec.type.value}: {(v.detail or '')[:600]}" for v in r.validation_results if not v.passed)
        for c in r.child_results:
            walk(c)

    walk(result)
    return "\n".join(lines[-6:])[:limit]


@dataclass
class Verdict:
    """The program as it is now: does it build, pass the correctness checks, and how fast is it."""

    built: bool = False
    correct: bool = False
    failed: list[str] = field(default_factory=list)
    value: float | None = None
    """What the speed goal compares: the stderr metric when the task has one, else wall ms."""
    wall_ms: float | None = None
    report: str = ""
    """The program's own stderr report of the timed run (e.g. per-phase times)."""
    error: str | None = None


@dataclass
class Entry:
    """One idea of the session and what came of it."""

    number: int
    direction: str
    agent: str
    started_from: str
    """Program hash the idea started from."""
    program: str = ""
    """Program hash it left (equal to started_from when the agent changed nothing)."""
    agent_success: bool = False
    before: float | None = None
    after: Verdict | None = None
    kept: bool | None = None
    seconds: float = 0.0
    tokens: dict[str, int] = field(default_factory=dict)
    note: str = ""

    def speedup(self) -> float | None:
        if self.after and self.after.value and self.before:
            return self.before / self.after.value
        return None

    def line(self) -> str:
        """One line for the next idea's prompt and the history table."""
        a = self.after
        if a is None:
            outcome = "not judged"
        elif not a.built:
            outcome = "did not build"
        elif not a.correct:
            outcome = "WRONG output: " + "; ".join(a.failed)[:200]
        else:
            s = self.speedup()
            outcome = f"correct, {fmt(self.before)} -> {fmt(a.value)} ms" + (f" ({s:.2f}x)" if s else "")
        kept = {True: "kept", False: "reverted", None: "undecided"}[self.kept]
        return f"#{self.number} [{self.agent}] \"{self.direction[:160]}\": {outcome}; {kept}" + (f" ({self.note})" if self.note else "")


def fmt(x: float | None) -> str:
    return "-" if x is None else (f"{x:,.0f}" if x >= 100 else f"{x:.1f}")


def correctness_only(task: Task) -> Task:
    """`task` without its PERFORMANCE checks: what judges whether an attempt is right."""
    return task.model_copy(update={"validation": [v for v in task.validation if v.type != ValidationType.PERFORMANCE]})


class SteerSession:
    def __init__(self, root: str | Path, task: Task, run_agent: Callable[[Task], TaskResult], *, agent: str = "",
                 iterations: int | None = None, goal: float = 1.0, unchanged_retries: int = 1, log: Callable[[str], None] = print):
        """`task` is the stage's task (its checks, inputs and description); `run_agent` runs the
        current agent on a task in `root` and returns its result. `goal` is the speedup each idea's
        agent run must reach over the program it starts from (1.0: no slower), so a run that makes
        the program slower gets the agent's own repair round(s), up to task.max_attempts."""
        self.root = Path(root)
        self.task = task
        self.run_agent = run_agent
        self.agent = agent
        self.goal = goal
        self.unchanged_retries = unchanged_retries
        self.inputs = dict(task.inputs)
        if iterations:
            self.inputs["iterations"] = iterations
        self.metric = self.inputs.get("metric")
        self.store = ProgramStore(self.root)
        self.log = log
        self.entries: list[Entry] = []
        self.current: Verdict | None = None
        self.current_program = ""
        self.start_program = ""
        self.start_value: float | None = None
        self.start_correct = False
        self.session_id = time.strftime("%Y%m%d-%H%M%S")
        self.dir = self.root / STEER_DIR
        self.dir.mkdir(parents=True, exist_ok=True)

    # -- judging -------------------------------------------------------------------------------

    def judge(self) -> Verdict:
        """Builds the code on disk, runs the task's correctness checks and times it."""
        v = Verdict()
        project = CPPProject(root_dir=str(self.root))
        checks_task = correctness_only(self.task)
        state = ExecutionState(run_id=f"steer-{self.session_id}", root_task=checks_task, project=project)
        try:
            built = project.validate(clean=False)
            if not built.success:  # e.g. a build tree configured for another path (a moved folder): once from scratch
                built = project.validate(clean=True)
            v.built = bool(built.success)
            if not v.built:
                v.failed = [str(e)[:300] for e in (built.errors or [])[:3]] or ["the build failed"]
                return v
            checks = validate_task_result(checks_task, TaskResult(task_id=checks_task.id, success=True), state)
            v.failed = [f"{c.spec.type.value}: {(c.detail or '')[:300]}" for c in checks if not c.passed]
            v.correct = not v.failed
            if not v.correct:
                return v
            binary = binary_from(str(self.root), self.inputs)
            timeout = run_timeout(state, self.inputs, binary)
            perf = measure_performance(binary, self.inputs.get("args"), iterations=int(self.inputs.get("iterations", 3)),
                                       timeout=timeout, cwd=str(self.root), metric=self.metric)
            v.value, v.wall_ms, v.report = perf.value(self.metric), perf.runtime_ms, perf.stderr.strip()
            v._perf = perf  # type: ignore[attr-defined]  (for the noise margin; not logged)
        except Exception as exc:  # report it: the session goes on
            v.error = f"{type(exc).__name__}: {exc}"
            v.correct = False
            v.failed = v.failed or [v.error]
        return v

    def profile(self) -> str:
        """perf's hottest functions on the current program ("" without perf)."""
        try:
            binary = binary_from(str(self.root), self.inputs)
            return profile_hotspots(binary, self.inputs.get("args"), cwd=str(self.root), timeout=float(self.inputs.get("timeout") or 600))
        except Exception as exc:
            return f"(no profile: {type(exc).__name__}: {exc})"

    def start(self) -> Verdict:
        """Judges the program as it is: the session's starting point."""
        self.current = self.judge()
        self.current_program = self.store.keep()
        self.start_program = self.current_program
        self.start_value = self.current.value
        self.start_correct = self.current.correct
        self.store.save(id=f"steer.{self.session_id}.start", success=self.current.correct, program=None,
                        task="steer session start", runtime_ms=self.current.value, correct=self.current.correct)
        self._write()
        return self.current

    # -- ideas ---------------------------------------------------------------------------------

    def idea_task(self, direction: str, number: int) -> Task:
        """The stage's task with the user's direction, the session so far and the current numbers."""
        tried = "\n".join(f"- {e.line()}" for e in self.entries) or "- (none yet)"
        cur = self.current
        now = f"{fmt(cur.value)} ms" if cur and cur.value is not None else "not measured (the program is not correct yet)"
        parts = [
            self.task.description,
            "## Direction from the user (do this)\n" + direction.strip(),
            "Implement this direction, and only what it needs; keep the output, the command line and every "
            "required stderr line exactly as they are. If the direction cannot work, or would break correctness, "
            "say why and make the smallest change that tests it.",
            f"## This steering session\nNow: {now}"
            + (f" (session start: {fmt(self.start_value)} ms)" if self.start_value is not None else "")
            + f".\nIdeas tried so far (newest last):\n{tried}",
        ]
        if cur and cur.report:
            parts.append("The program's own report of the latest timed run (stderr):\n```\n" + cur.report[-3000:] + "\n```")
        validation = []
        for v in self.task.validation:
            if v.type == ValidationType.PERFORMANCE:
                if self.goal:
                    validation.append(v.model_copy(update={"config": {**v.config, "min_speedup": self.goal}}))
            else:
                validation.append(v)
        metadata = {**self.task.metadata, "stage": f"steer-{self.session_id}-{number}", "start_as_is": True}
        return self.task.model_copy(update={"description": "\n\n".join(parts), "validation": validation,
                                            "metadata": metadata, "inputs": self.inputs})

    def try_idea(self, direction: str, *, agent: str | None = None, run_agent: Callable[[Task], TaskResult] | None = None) -> Entry:
        """Runs the agent on `direction` from the current program and judges what it leaves."""
        number = len(self.entries) + 1
        entry = Entry(number=number, direction=direction.strip() or AUTO_DIRECTION, agent=agent or self.agent,
                      started_from=self.current_program, before=self.current.value if self.current else None)
        self.entries.append(entry)
        start = time.perf_counter()
        task = self.idea_task(entry.direction, number)
        for round_ in range(1 + self.unchanged_retries):
            why = ""
            try:
                result = (run_agent or self.run_agent)(task)
                entry.agent_success = bool(result.success)
                why = failure_summary(result) if not result.success else ""
            except Exception as exc:  # the agent crashed: judge whatever it left
                why = f"agent error: {type(exc).__name__}: {str(exc)[:200]}"
            entry.program = program_hash(snapshot(self.root))
            entry.note = ("its attempts failed their checks and its run put the program back" if why else
                          "the agent left the program unchanged") if entry.program == entry.started_from else ""
            if entry.program != entry.started_from or round_ == self.unchanged_retries:
                break
            # Nothing changed: every attempt failed (and the run put the program back), or none was
            # needed to meet a "no slower" goal. Once more, with what went wrong.
            self.log(f"idea #{number}: {entry.note}; asking once more")
            task = task.model_copy(update={"description": task.description + "\n\n" + UNCHANGED_NOTE
                                           + ("\nWhat failed:\n" + why if why else "")})
        entry.seconds = time.perf_counter() - start
        if entry.program == entry.started_from:
            entry.after = self.current
        else:
            entry.after = self.judge()
            self.store.keep()
        self._write()
        return entry

    def recommend(self, entry: Entry) -> bool:
        """Keep iff correct and clearly faster than the program the idea started from."""
        a = entry.after
        if a is None or not a.correct or a.value is None or entry.program == entry.started_from:
            return False
        if entry.before is None:
            return True  # the start was not correct: a correct program is progress
        perf = getattr(self.current, "_perf", None)
        margin = noise_margin(perf, self.metric) if perf is not None else 0.03
        return clearly_faster(a.value, entry.before, margin)

    def decide(self, entry: Entry, keep: bool | None = None) -> bool:
        """Keeps the idea's program (it becomes the current one) or puts the one it started from back."""
        keep = self.recommend(entry) if keep is None else keep
        entry.kept = keep
        if keep:
            self.current, self.current_program = entry.after, entry.program
        elif entry.program != entry.started_from:
            self.store.restore(entry.started_from)
        a = entry.after
        self.store.save(id=f"steer.{self.session_id}.{entry.number}", success=bool(keep), program=self.store.program(entry.program),
                        task=f"steer: {entry.direction[:120]}", runtime_ms=a.value if a else None,
                        correct=bool(a and a.correct), note="kept" if keep else "reverted")
        self._write()
        return keep

    def goto(self, number: int) -> bool:
        """Makes the program of entry `number` (0: the session start) the current one."""
        if number == 0:
            digest = self.start_program
        else:
            e = next((e for e in self.entries if e.number == number), None)
            if e is None or not (e.after and e.after.correct):
                return False
            digest = e.program
        if not self.store.restore(digest):
            return False
        self.current_program = digest
        self.current = self.judge()
        self._write()
        return True

    def best(self) -> Entry | None:
        correct = [e for e in self.entries if e.after and e.after.correct and e.after.value is not None]
        return min(correct, key=lambda e: e.after.value) if correct else None

    # -- the session log -----------------------------------------------------------------------

    def _write(self) -> None:
        """<root>/.cppagent/steer/<session>.json and .md: the start, every idea and the current program."""
        try:
            def verdict(v: Verdict | None):
                return None if v is None else {k: val for k, val in asdict(v).items() if k != "report"} | {"report": v.report[-2000:]}

            data = {
                "session": self.session_id, "task": self.task.description[:300], "metric": self.metric,
                "start": {"program": self.start_program, "value": self.start_value},
                "current": {"program": self.current_program, "verdict": verdict(self.current)},
                "entries": [{**{k: v for k, v in asdict(e).items() if k != "after"}, "after": verdict(e.after), "speedup": e.speedup()}
                            for e in self.entries],
            }
            (self.dir / f"{self.session_id}.json").write_text(json.dumps(data, indent=1, default=str))
            (self.dir / f"{self.session_id}.md").write_text(self.history_markdown())
        except Exception as exc:
            self.log(f"steer: could not write the session log ({type(exc).__name__}: {exc})")

    def history_markdown(self) -> str:
        unit = "metric ms" if self.metric else "wall ms"
        rows = [f"| # | agent | direction | correct | {unit} | vs before | vs start | kept | time s |", "|---|---|---|---|---|---|---|---|---|"]
        rows.append(f"| 0 | - | (session start) | {'yes' if self.start_correct else 'no'} | {fmt(self.start_value)} | | | | |")
        for e in self.entries:
            a = e.after
            s = e.speedup()
            total = (self.start_value / a.value) if (a and a.value and self.start_value) else None
            correct = "-" if a is None else ("build failed" if not a.built else ("yes" if a.correct else "no"))
            rows.append(f"| {e.number} | {e.agent} | {e.direction[:70].replace('|', '/')} | {correct} | {fmt(a.value if a else None)} | "
                        f"{f'{s:.2f}x' if s else '-'} | {f'{total:.2f}x' if total else '-'} | "
                        f"{ {True: 'yes', False: 'no', None: '?'}[e.kept]} | {e.seconds:.0f} |")
        return f"# Steering session {self.session_id}\n\n" + "\n".join(rows) + "\n"
