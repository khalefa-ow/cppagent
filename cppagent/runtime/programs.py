"""The program store: every program an agent produced, kept in <project>/.cppagent/programs/.

A *program* is the text of the project's own code files ({relative path: content}); data, gold
and query files, build trees and hidden folders are never part of one. One record is saved per
attempt (the first try and every fix round of a run, passed or failed), so no attempt's code is
lost:

    index.json      one record per attempt, newest first
    programs.md     the same as a readable list
    files/<hash>/   the code files of one distinct program (identical programs share a folder)
    baselines.json  the first measurement of each speed stage

On top of the records:

- the next run's task gets a short summary (summary_for_prompt), so a later stage knows what the
  earlier ones did and what state the code is in;
- a failed run is put back to the latest passed program (finish_run), so a failure never leaves
  broken code behind for the next stage (a first run has no passed program yet: its files stay);
- a speed task starts from the fastest correct program among the eligible ones (choose_start);
- a task with a speed goal (a PERFORMANCE check) keeps optimizing the fastest correct program so
  far: an attempt that breaks the program or makes it slower is put back to it (BestAttempt).

Everything here is bookkeeping around a run: a failure is printed and never fails the run.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cppagent.result import TaskResult
    from cppagent.state import ExecutionState
    from cppagent.task import Task

PROGRAMS_DIR = Path(".cppagent") / "programs"
"""Where code_status.py (replaced by this module) kept the last good version."""

SOURCE_SUFFIXES = frozenset({".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".ipp", ".inl", ".cmake", ".py"})
SOURCE_NAMES = frozenset({"CMakeLists.txt"})
SKIP_DIRS = frozenset({"build", "data", ".cppagent", ".git", "__pycache__", ".venv", "node_modules", "CMakeFiles", "_deps"})
MAX_FILE_BYTES = 256 * 1024
"""A larger file is not hand-written source (generated tables, amalgamations): never snapshotted."""
PROJECT_MARKERS = (".run_task.json",)
"""run_task's progress files: a sub-folder holding one is another agent's project."""

PROMPT_ENTRIES = 6
PROMPT_CHARS = 2500
MAX_START_CANDIDATES = 3
"""Programs choose_start builds, checks and times at most (the code on disk included)."""


# -- the project's code files ---------------------------------------------------------------------


def _skipped(part: str) -> bool:
    return part in SKIP_DIRS or part.startswith(".") or part.startswith("cmake-build")


def is_source(rel: str) -> bool:
    """Whether a relative path names a file a program may contain and write."""
    path = PurePosixPath(rel)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        return False
    if any(_skipped(part) for part in path.parts[:-1]):
        return False
    return path.name in SOURCE_NAMES or path.suffix in SOURCE_SUFFIXES


def _is_other_project(directory: Path, root: Path) -> bool:
    """A sub-folder that is a project of its own (another agent's folder under a shared
    output_dir: it has its own .cppagent/ or run_task progress file): never part of ours."""
    return directory != root and ((directory / ".cppagent").is_dir() or any((directory / m).exists() for m in PROJECT_MARKERS))


def snapshot(root_dir: str | Path) -> dict[str, str]:
    """The project's source files as {relative posix path: text}."""
    root = Path(root_dir)
    files: dict[str, str] = {}
    stack = [root]
    while stack:
        directory = stack.pop()
        for entry in sorted(directory.iterdir()):
            if entry.is_dir():
                if not _skipped(entry.name) and not _is_other_project(entry, root):
                    stack.append(entry)
                continue
            rel = entry.relative_to(root).as_posix()
            if not is_source(rel):
                continue
            try:
                if entry.is_symlink() or entry.stat().st_size > MAX_FILE_BYTES:
                    continue
                files[rel] = entry.read_text()
            except (OSError, UnicodeDecodeError):
                continue
    return files


def write_program(root_dir: str | Path, program: dict[str, str], previous: dict[str, str]) -> list[str]:
    """Makes the project's source match `program`: writes files that differ and deletes
    those `previous` (the program on disk now) had and `program` lacks. Files that already
    match are left alone, so a kept build tree rebuilds only what changed. Returns the paths
    written or deleted."""
    root = Path(root_dir)
    touched: list[str] = []
    for rel in previous.keys() - program.keys():
        target = root / rel
        if target.exists():
            target.unlink()
            touched.append(rel)
    for rel, text in program.items():
        if previous.get(rel) == text and (root / rel).exists():
            continue
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        touched.append(rel)
    return sorted(touched)


def program_hash(program: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for rel in sorted(program):
        digest.update(rel.encode() + b"\0" + program[rel].encode() + b"\0")
    return digest.hexdigest()[:16]


def _read_tree(directory: Path) -> dict[str, str]:
    return {p.relative_to(directory).as_posix(): p.read_text() for p in sorted(directory.rglob("*")) if p.is_file()}


def _headline(text: str, limit: int = 160) -> str:
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    return line if len(line) <= limit else line[: limit - 3] + "..."


def group_of(record: dict[str, Any]) -> str:
    """What a record belongs to: its stage when the task named one, else its run."""
    stage = record.get("stage")
    return f"stage {stage}" if stage is not None else f"run {record.get('run_id')}"


# -- the store ------------------------------------------------------------------------------------


class ProgramStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.dir = self.root / PROGRAMS_DIR

    # -- records ---------------------------------------------------------------------------------

    def records(self) -> list[dict[str, Any]]:
        """Every record, newest first."""
        try:
            return json.loads((self.dir / "index.json").read_text())
        except (OSError, ValueError):
            return []

    def _write(self, records: list[dict[str, Any]]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "index.json").write_text(json.dumps(records, indent=1))
        lines = [f"- `{r.get('id')}` ({group_of(r)}, attempt {r.get('attempt', 1)}, files/{r.get('hash')}): {self.describe(r)}" for r in records]
        (self.dir / "programs.md").write_text("# Programs\n\nEvery attempt's program, newest first.\n\n" + "\n".join(lines) + "\n")

    def keep(self, program: dict[str, str] | None = None) -> str:
        """Stores `program` (default: the code on disk) under its hash, without a record."""
        program = snapshot(self.root) if program is None else program
        digest = program_hash(program)
        dest = self.dir / "files" / digest
        if not dest.is_dir():
            for rel, text in program.items():
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                (dest / rel).write_text(text)
            dest.mkdir(parents=True, exist_ok=True)  # an empty program still gets its folder
        return digest

    def save(self, *, id: str, success: bool, program: dict[str, str] | None = None, **fields: Any) -> dict[str, Any]:
        """A new record for `program` (default: the code on disk). An id already in use gets a suffix."""
        records = self.records()
        used = {r.get("id") for r in records}
        unique, n = id, 1
        while unique in used:
            n += 1
            unique = f"{id}-{n}"
        record = {"id": unique, "success": bool(success), "hash": self.keep(program), **{k: v for k, v in fields.items() if v not in (None, "", [])}}
        self._write([record, *records])
        return record

    def update(self, record_id: str, **fields: Any) -> None:
        records = self.records()
        for record in records:
            if record.get("id") == record_id:
                record.update(fields)
        self._write(records)

    def program(self, digest: str) -> dict[str, str] | None:
        """The files of the program stored under `digest`, or None."""
        folder = self.dir / "files" / digest
        return _read_tree(folder) if folder.is_dir() else None

    def restore(self, digest: str) -> bool:
        """Makes the project's code the program stored under `digest`: differing files are
        rewritten (fresh modification times, so the kept build tree rebuilds them) and code
        files it lacks are removed."""
        program = self.program(digest)
        if program is None:
            return False
        write_program(self.root, program, snapshot(self.root))
        return True

    def last_passed(self) -> dict[str, Any] | None:
        return next((r for r in self.records() if r.get("success")), None)

    # -- baselines of the speed stages -------------------------------------------------------------

    def _baselines(self) -> dict[str, Any]:
        try:
            return json.loads((self.dir / "baselines.json").read_text())
        except (OSError, ValueError):
            return {}

    def baseline(self, stage: Any) -> dict[str, Any] | None:
        return self._baselines().get(str(stage))

    def set_baseline(self, stage: Any, binary: str, measurement: dict[str, Any]) -> None:
        baselines = {**self._baselines(), str(stage): {"binary": binary, "measurement": measurement}}
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "baselines.json").write_text(json.dumps(baselines, indent=1))

    # -- what the next run is told -----------------------------------------------------------------

    @staticmethod
    def describe(record: dict[str, Any]) -> str:
        """One record as a line, without timestamps (it goes into prompts, which the answer cache keys on)."""
        parts = [f"run {record.get('run_id')}: {'PASSED' if record.get('success') else 'FAILED'} \"{record.get('task', '')}\""]
        if record.get("changed"):
            parts.append("changed " + ", ".join(record["changed"][:12]))
        if record.get("measured"):
            parts.append(record["measured"])
        if record.get("failures"):
            parts.append("failed: " + record["failures"])
        if record.get("reverted"):
            parts.append(f"its code is kept as program {record.get('id')} and the project was put back to the last good version")
        elif record.get("note"):
            parts.append(record["note"])
        return "; ".join(parts)

    def runs(self) -> list[dict[str, Any]]:
        """The final record of every run, newest first, with the run's number of attempts."""
        final: dict[str, dict[str, Any]] = {}
        for record in self.records():
            run = str(record.get("run_id"))
            if run not in final:
                final[run] = {**record, "attempts": 0}
            final[run]["attempts"] += 1
        return list(final.values())

    def summary_for_prompt(self) -> str:
        runs = self.runs()
        if not runs:
            return ""
        good = self.last_passed()
        if good is None:
            head = "No run has passed yet in this project: the code is the latest attempt's."
        elif program_hash(snapshot(self.root)) == good.get("hash"):
            head = f"The code in the project is the last good version, from run {good.get('run_id')}."
        else:
            head = f"The code in the project is the latest failed attempt's; the last good version is from run {good.get('run_id')}."
        text = head + "\n" + "\n".join(f"- {self.describe(r)}" for r in runs[:PROMPT_ENTRIES])
        return text if len(text) <= PROMPT_CHARS else text[: PROMPT_CHARS - 3] + "..."


# -- recording a run ------------------------------------------------------------------------------


def _time_of(measurement: dict) -> float | None:
    """What a stored measurement says the program took: its stderr metric when it has one, else wall time."""
    value = measurement.get("metric_value")
    value = value if value is not None else measurement.get("runtime_ms")
    return float(value) if value is not None else None


def _runtime_ms(result: "TaskResult") -> float | None:
    """The latest measured run time in the result tree (the stderr metric when there is one), if any."""
    found: list[float] = []

    def walk(r: "TaskResult") -> None:
        out = r.output if isinstance(r.output, dict) else {}
        perf = out.get("performance")
        if isinstance(perf, dict) and _time_of(perf) is not None:
            found.append(_time_of(perf))
        elif out.get("best_ms") is not None:  # EvolveAgent
            found.append(float(out["best_ms"]))
        for c in r.child_results:
            walk(c)

    walk(result)
    for check in result.validation_results:  # a speed goal's own measurement is the latest one
        current = (check.data or {}).get("current")
        if isinstance(current, dict) and _time_of(current) is not None:
            found.append(_time_of(current))
    return found[-1] if found else None


def is_correct(result: "TaskResult") -> bool:
    """Whether the attempt's program does what it should, whatever its speed: no error, and
    every check passed except, at most, the speed goal."""
    from cppagent.validation.harness import ValidationType

    checks = result.validation_results
    return result.success or (not result.error and bool(checks) and all(v.passed for v in checks if v.spec.type != ValidationType.PERFORMANCE))


def _measured(result: "TaskResult", state: "ExecutionState") -> str:
    """'measured <before> ms before, <after> ms after' from the run's first measurement and the
    latest one in the result tree."""
    first = [m.runtime_ms for m in getattr(state, "first_measurements", {}).values()]
    if not first:
        return ""
    latest = _runtime_ms(result)
    return f"measured {first[0]:.0f} ms before" + (f", {latest:.0f} ms after" if latest is not None else "")


def _stage(state: "ExecutionState") -> Any:
    root_task = getattr(state, "root_task", None)
    return root_task.metadata.get("stage") if root_task is not None else None


def _save_result(store: ProgramStore, result: "TaskResult", state: "ExecutionState", attempt: int) -> dict[str, Any]:
    from cppagent.runtime.agent_base import _changes
    from cppagent.runtime.planner import failure_summary

    root_task = getattr(state, "root_task", None)
    checks = result.validation_results
    return store.save(
        id=f"{state.run_id}.{attempt}", success=result.success, correct=is_correct(result), run_id=state.run_id, stage=_stage(state), attempt=attempt,
        task=_headline(root_task.description if root_task else ""),
        checks=f"{sum(v.passed for v in checks)}/{len(checks)}" if checks else None,
        failures=None if result.success else failure_summary(result)[:400],
        changed=_changes(result) or [], measured=_measured(result, state), runtime_ms=_runtime_ms(result),
    )


def record_attempt(result: "TaskResult", state: "ExecutionState", attempt: int) -> dict[str, Any] | None:
    """Saves the code on disk as attempt `attempt` of the run (repair_loop calls this for the
    root task's first try and after every fix round). Returns the record, or None."""
    from cppagent.trace.events import ProgramSavedEvent

    store = getattr(state, "programs", None)
    if store is None:
        return None
    try:
        record = _save_result(store, result, state, attempt)
        state.tracer.emit(ProgramSavedEvent(task_id=state.root_task.id, program=record["id"], success=result.success,
                                            attempt=attempt, hash=record["hash"], runtime_ms=record.get("runtime_ms")))
        return record
    except Exception as exc:
        print(f"programs: could not save attempt {attempt} ({type(exc).__name__}: {exc})")
        return None


class BestAttempt:
    """For a task with a speed goal: the fastest correct attempt of the run so far. An attempt
    that is not correct, or correct but no faster, is not built on: the project is put back
    to the best attempt's program and the next attempt optimizes that one again. So the loop
    climbs until the goal is reached or the attempts run out, and then leaves the fastest
    correct program in the project."""

    def __init__(self, task: "Task", state: "ExecutionState"):
        from cppagent.validation.harness import ValidationType

        self.state = state
        self.active = getattr(state, "programs", None) is not None and any(v.type == ValidationType.PERFORMANCE for v in task.validation)
        self.result: "TaskResult | None" = None
        self.record: dict[str, Any] | None = None
        self.note = ""
        """Why the latest attempt was put back, for the next attempt's history; "" when it was kept."""
        from cppagent.validation.performance import NOISE_FLOOR

        self.margin = NOISE_FLOOR
        """Relative difference below which two attempts are equally fast."""

    def after(self, result: "TaskResult", record: dict[str, Any] | None) -> "TaskResult":
        """The result the next attempt should work from: `result`, or the best attempt's when
        this one is worse (its program is then back in the project)."""
        self.note = ""
        if not self.active or record is None or result.success:
            return result
        try:
            from cppagent.validation.performance import clearly_faster

            ms, best_ms = record.get("runtime_ms"), (self.record or {}).get("runtime_ms")
            if is_correct(result) and ms is not None and clearly_faster(ms, best_ms, self.margin):
                self.result, self.record = result, record
                return result
            if self.result is None or self.record is None:
                return result  # no correct attempt yet: the failure itself is repaired
            if not self.state.programs.restore(self.record["hash"]):
                return result
            try:
                self.state.project.reindex()
            except Exception as exc:  # the index only serves symbol lookups
                print(f"programs: reindex failed ({type(exc).__name__}: {exc})")
            changed = ", ".join(record.get("changed") or []) or "code that could not be located"
            if is_correct(result) and ms is not None:
                why = f"changed {changed} and was correct but not clearly faster ({ms:.0f} ms vs {best_ms:.0f} ms, within {self.margin:.0%} noise)"
            else:
                why = f"changed {changed} and broke the program"
            self.note = f"it {why}, so the code was put back to the fastest correct version so far ({best_ms:.0f} ms, program {self.record['id']}): do not repeat that change; optimize differently"
            return self.result
        except Exception as exc:
            print(f"programs: could not go back to the best attempt ({type(exc).__name__}: {exc})")
            return result


def finish_run(store: ProgramStore, result: "TaskResult", state: "ExecutionState", *, revert: bool) -> None:
    """Ends a run: makes sure its final program is recorded (a run that never reached the
    repair loop has no record yet), keeps a speed stage's baseline, and on a failure puts the
    project back to the latest passed program (when there is one and `revert`)."""
    try:
        latest = next((r for r in store.records() if r.get("run_id") == state.run_id), None)
        on_disk = program_hash(snapshot(store.root))
        if latest is None or latest.get("hash") != on_disk or bool(latest.get("success")) != result.success:
            latest = _save_result(store, result, state, max(result.attempt, 1))
        stage = _stage(state)
        if stage is not None:
            for binary, measurement in getattr(state, "first_measurements", {}).items():
                store.set_baseline(stage, binary, measurement.model_dump())
                break
        if result.success:
            return
        good = next((r for r in store.records() if r.get("success")), None)
        if revert and good is not None and store.restore(good["hash"]):
            store.update(latest["id"], reverted=True)
        else:
            store.update(latest["id"], note="its files were kept (no earlier run passed)")
    except Exception as exc:
        print(f"programs: could not record the run ({type(exc).__name__}: {exc})")


# -- choosing the program a speed task starts from --------------------------------------------------


def eligible_programs(store: ProgramStore, stage: Any, run_id: str, on_disk: dict[str, str]) -> list[tuple[str, dict[str, str], dict[str, Any] | None]]:
    """(label, files, record) of the programs a speed task may start from: the code on disk,
    then this stage's own correct programs (passed, or correct but short of the speed goal),
    fastest first, then the passed programs of the most recent passed stage (or run) before
    it, newest first; each distinct program once. Older stages are left out on purpose: the
    fastest correct program could otherwise be one from before a feature was added."""
    current = group_of({"stage": stage, "run_id": run_id})
    records = store.records()
    previous = next((group_of(r) for r in records if r.get("success") and group_of(r) != current), None)
    own = [r for r in records if group_of(r) == current and (r.get("success") or r.get("correct"))]
    own.sort(key=lambda r: (r.get("runtime_ms") is None, r.get("runtime_ms") or 0.0))
    passed = own + [r for r in records if r.get("success") and group_of(r) == previous]
    found: list[tuple[str, dict[str, str], dict[str, Any] | None]] = []
    seen: set[str] = set()
    disk_hash = program_hash(on_disk)
    disk_record = next((r for r in passed if r.get("hash") == disk_hash), None)
    if on_disk:
        found.append((disk_record["id"] if disk_record else "the code in the project", on_disk, disk_record))
        seen.add(disk_hash)
    for record in passed:
        if record.get("hash") in seen:
            continue
        program = store.program(record["hash"])
        if program:
            found.append((record["id"], program, record))
            seen.add(record["hash"])
    return found[:MAX_START_CANDIDATES]


def choose_start(task: "Task", state: "ExecutionState") -> None:
    """For a speed task, before any work: when more than one stored program is eligible
    (eligible_programs), each is put into the project, built, checked with the task's own
    correctness checks and timed, and the correct and fastest one is left in the project.
    With a single eligible program (the usual case) nothing is built or run. When the task
    then starts from a program this same stage produced earlier, the stage's stored baseline
    stays the one to compare against (state.first_measurements)."""
    from cppagent.modules.optimize_code import _measure, is_speed_task
    from cppagent.project.exec_runner import binary_from
    from cppagent.result import TaskResult
    from cppagent.trace.events import ProgramChosenEvent
    from cppagent.validation.harness import ValidationType, run_target_inputs, traced_build, validate_task_result
    from cppagent.validation.performance import PerformanceResult

    store = getattr(state, "programs", None)
    if store is None:
        return
    root = state.project.root_dir
    on_disk: dict[str, str] | None = None
    try:
        if task.metadata.get("start_as_is") or not is_speed_task(task, state):
            return  # start_as_is: the caller (a steering session) chose the program itself
        run_inputs = run_target_inputs(task, state)
        if not run_inputs or run_inputs.get("command"):
            return
        stage = task.metadata.get("stage")
        on_disk = snapshot(root)
        candidates = eligible_programs(store, stage, state.run_id, on_disk)
        chosen = candidates[0] if candidates else None
        if len(candidates) > 1:
            current, verdicts, timed = on_disk, [], []
            for label, program, _ in candidates:
                write_program(root, program, current)
                current = program
                row: dict[str, Any] = {"program": label, "correct": False, "runtime_ms": None}
                verdicts.append(row)
                try:
                    if not traced_build(task, state, clean=False).success:
                        continue
                    checks = validate_task_result(task, TaskResult(task_id=task.id, success=True), state)
                    if not all(v.passed for v in checks if v.spec.type != ValidationType.PERFORMANCE):
                        continue
                    measurement = _measure(task, state, run_inputs, phase="candidate")
                    ms = _time_of(measurement.model_dump())
                    row.update(correct=True, runtime_ms=ms)
                    timed.append((ms, len(timed), (label, program, measurement)))
                except Exception as exc:  # a program that cannot be judged is simply not chosen
                    print(f"programs: {label} could not be judged ({type(exc).__name__}: {exc})")
            if timed:
                label, program, measurement = min(timed)[2]
                chosen = next(c for c in candidates if c[0] == label)
                state.first_measurements.setdefault(binary_from(root, run_inputs), measurement)
            else:
                program = on_disk  # none is correct here: the task starts from the code as it was
            write_program(root, program, current)
            changed = program != on_disk
            if changed:
                try:
                    state.project.reindex()
                except Exception as exc:  # the index only serves symbol lookups
                    print(f"programs: reindex failed ({type(exc).__name__}: {exc})")
            state.tracer.emit(ProgramChosenEvent(task_id=task.id, program=chosen[0] if timed else "the code in the project",
                                                 changed=changed, candidates=verdicts))
        # Starting from this stage's own earlier program: the stage's baseline is still the
        # program it first started from, not this one.
        record = chosen[2] if chosen else None
        saved = store.baseline(stage) if stage is not None and record is not None and record.get("stage") == stage else None
        if saved:
            state.first_measurements[saved["binary"]] = PerformanceResult(**saved["measurement"])
    except Exception as exc:
        print(f"programs: could not choose the program to start from ({type(exc).__name__}: {exc})")
        try:
            if on_disk is not None:
                write_program(root, on_disk, snapshot(root))
        except Exception as inner:
            print(f"programs: could not put the code back ({type(inner).__name__}: {inner})")
