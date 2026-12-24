#!/usr/bin/env python3
"""Run any agent on YOUR C++ task, given in a JSON config file and/or flags. Each agent works in its own
<output_dir>/<agent>/ folder.

    uv run python usecase/run_task.py --config usecase/task.example.json
    uv run python usecase/run_task.py --output-dir ~/src/myproj --task "Fix the crash in parse()" \\
        --target my_app --expected expected.txt --agent tool
    uv run python usecase/run_task.py --config task.json --check     # what each stage's agent will be told, no model call
    uv run python usecase/run_task.py --keys                          # every config and stage key

Flags override the config file; paths in the file are relative to the file. A stage's markdown
file (task_file) may start with a --- YAML block of stage keys, which override the config. The
keys are described in cppagent/taskspec.py (STAGE_FIELDS, RUN_FIELDS), printed by --keys, and
explained with examples in docs/task-markdown.md.

<output_dir>/<agent>/ is created if missing; files already in it are kept, so you can put a
starting project there. The agent changes it in place, and its trace stays in
<output_dir>/<agent>/.cppagent/traces/. With `agent: all` every agent runs in its own folder.
The program of every attempt (the first try and each fix round of every stage, passed or failed)
is kept in <output_dir>/<agent>/.cppagent/programs/ (programs.md lists them). A stage judged on
speed starts from the fastest correct program among those this stage and the stage before it
produced, chosen by the agent. A rerun continues at the first stage that has not passed (each
stage's outcome is recorded in <folder>/.run_task.json).
Needs a real model (credentials from the environment or ./.env), cmake, patch and a compiler.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from common import (
    AGENT_HELP,
    AGENTS,
    ProgressTracer,
    REPO_ROOT,
    check_toolchain,
    load_dotenv,
    make_agent,
    print_tree,
    result_row,
    run_agents,
)

from cppagent import LM, CPPProject, DiskCache, ModelRegistry, Task
from cppagent.llm.lm import output_token_limit
from cppagent.runtime.programs import ProgramStore
from cppagent.result import TaskResult
from cppagent.taskspec import (  # noqa: F401  (STAGE_KEYS, fill, locate, merge_stage: used by tests and other scripts)
    DEFAULTS, KEYS, STAGE_KEYS, ConfigError, carried_cases, carried_stderr, fill, keys_table, locate, make_task, merge_stage, missing_expected,
)
from cppagent.taskspec import load_config as _load_config
from cppagent.taskspec import resolve_stage as _resolve_stage
from cppagent.validation.compare import ComparisonMode

STATE = ".run_task.json"
"""<agent folder>/.run_task.json: each stage's outcome and failure note, and the program to go back to
when an optional stage fails."""
"""What STATE replaced; still read when STATE does not exist."""
LLM_CACHE_DIR = REPO_ROOT / ".cppagent" / "demo" / "llm_cache"


def max_tokens_for(model: str, setting: Any) -> int | None:
    """The max_tokens to give `model`'s LM: "auto" is its largest allowed output."""
    if setting in (None, "", "none", "null"):
        return None
    if setting == "auto":
        return output_token_limit(model)
    try:
        return int(setting)
    except (TypeError, ValueError):
        raise SystemExit(f"max_tokens must be a number, \"auto\" or null, not {setting!r}")


def load_config(path: Path | None) -> dict[str, Any]:
    try:
        return _load_config(path)
    except ConfigError as exc:
        raise SystemExit(str(exc)) from exc


def resolve_stage(stage: dict[str, Any], number: int) -> dict[str, Any]:
    try:
        return _resolve_stage(stage, number)
    except ConfigError as exc:
        raise SystemExit(str(exc)) from exc


def settings(args: argparse.Namespace) -> dict[str, Any]:
    s = {**DEFAULTS, **load_config(args.config)}
    for key in KEYS:
        value = getattr(args, key, None)
        if value is not None and value is not False:
            s[key] = value
    if args.task:
        s.pop("task_file", None)  # a task on the command line beats a task_file in the config
    if not s.get("output_dir"):
        raise SystemExit("An output directory is required (--output-dir or \"output_dir\" in the config).")
    s["models"] = model_list(s["model"])
    if s["agent"] not in (*AGENTS, "all"):
        raise SystemExit(f"agent must be one of {', '.join((*AGENTS, 'all'))}")
    defaults = {key: s.get(key) for key in STAGE_KEYS}
    flags = {key: getattr(args, key) for key in STAGE_KEYS - {"task", "task_file"}
             if getattr(args, key, None) is not None and getattr(args, key) is not False}
    try:  # a flag also beats a stage file's front matter
        s["stages"] = [resolve_stage({**merge_stage(defaults, stage), **flags}, i) for i, stage in enumerate(s.get("stages") or [{}], 1)]
    except ConfigError as exc:
        raise SystemExit(str(exc)) from exc
    s["output_dir"] = str(Path(s["output_dir"]).resolve())
    if s.get("data_dir"):
        s["data_dir"] = str(Path(s["data_dir"]).resolve())
        if not Path(s["data_dir"]).is_dir():
            raise SystemExit(f"data_dir {s['data_dir']} is not a directory.")
    return s


def model_list(model: Any) -> list[str]:
    """The models to try in turn: a list, or one string (comma-separated for several)."""
    names = model.split(",") if isinstance(model, str) else list(model)
    names = [n.strip() for n in names if n and n.strip()]
    if not names:
        raise SystemExit("model must name at least one model.")
    return names


def load_setup(s: dict[str, Any]):
    """The config's setup(root, stage, **setup_args) function, or None. The file is loaded afresh
    before every stage, and skipped while it does not exist yet, so an early stage may write it."""
    if not s.get("setup"):
        return None
    path = Path(s["setup"])

    def call(root: Path, stage: int) -> None:
        if not path.exists():
            print(f"setup: {path} does not exist yet; skipped before stage {stage}")
            return
        spec = importlib.util.spec_from_file_location("run_task_setup", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module  # dataclasses looks its module up here
        spec.loader.exec_module(module)
        module.setup(root, stage, **(s.get("setup_args") or {}))

    return call


def copy_seed(seed: Path, root: Path) -> None:
    """Copies the seed's files into root, keeping any file that already exists there."""
    for source in seed.rglob("*"):
        target = root / source.relative_to(seed)
        if source.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


class Progress:
    """Where a multi-stage run stands in one agent folder, kept in STATE: each stage's outcome
    ("passed" or "failed"), the failure note a rerun of a failed stage is given, and the
    program (its hash in the program store) the code was before the first optional stage."""

    def __init__(self, root: Path):
        self.path = root / STATE
        self.status: dict[int, str] = {}
        self.notes: dict[int, str] = {}
        self.before_optional: str | None = None
        try:
            if self.path.exists():
                data = json.loads(self.path.read_text())
                for number, entry in data.get("stages", {}).items():
                    self.status[int(number)] = entry["status"]
                    if entry.get("note"):
                        self.notes[int(number)] = entry["note"]
                self.before_optional = data.get("before_optional")
        except (OSError, ValueError, KeyError, AttributeError, TypeError) as exc:
            print(f"{self.path}: could not be read ({type(exc).__name__}: {exc}); every stage runs again.")
            self.status, self.notes, self.before_optional = {}, {}, None

    def save(self) -> None:
        stages = {str(n): {"status": v, **({"note": self.notes[n]} if n in self.notes else {})} for n, v in sorted(self.status.items())}
        self.path.write_text(json.dumps({"stages": stages, "before_optional": self.before_optional}, indent=1))

    def set(self, number: int, status: str, note: str | None = None) -> None:
        self.status[number] = status
        if note:
            self.notes[number] = note
        else:
            self.notes.pop(number, None)
        self.save()

    def forget(self, numbers) -> None:
        """Those stages run again, without a failure note."""
        for number in list(numbers):
            self.status.pop(number, None)
            self.notes.pop(number, None)
        self.save()


def failure_note(result) -> str:
    """What went wrong in a failed run, from the deepest (latest) results: errors and failed checks."""
    lines: list[str] = []

    def walk(r) -> None:
        if r.error:
            lines.append(f"[{r.task_id}] {r.error}")
        for v in r.validation_results:
            if not v.passed:
                lines.append(f"[{r.task_id}] check {v.spec.type} failed: {(v.detail or '')[:1500]}")
        for c in r.child_results:
            walk(c)

    walk(result)
    return "\n".join(lines[-8:])[:6000]


def resume_task(task: Task, note: str) -> Task:
    """The task for a stage that failed before: it must continue from the files already in the folder."""
    head = ("An earlier attempt at this task failed. The project holds the code the agent kept after it (its "
            "code status, below the task, says whether that is the failed attempt or the last good version; "
            "every attempt's code is kept aside): inspect it and build on it; do not start over."
            "\n\nWhy it failed:\n" + note + "\n\nThe task:\n\n")
    return task.model_copy(update={"description": head + task.description})


class StageRunner:
    """Runs the stages of one agent: the models, and one agent object per folder a stage works in."""

    def __init__(self, agent: str, s: dict[str, Any], root: Path, progress: Progress, *, use_cache: bool):
        self.agent, self.s, self.root, self.progress, self.use_cache = agent, s, root, progress, use_cache
        self.stages = s["stages"]
        self.setup = load_setup(s)
        self.shared = [Path(d) for d in (s.get("data_dir"), s["output_dir"]) if d]
        self.dirs = {"output_dir": s["output_dir"], "agent_dir": str(root.resolve()), "data_dir": s.get("data_dir")}
        self.models = ModelRegistry()
        cache = DiskCache(str(LLM_CACHE_DIR)) if use_cache else None
        self.models.register_ladder([LM(model=m, temperature=0.0, cache=cache, max_tokens=max_tokens_for(m, s.get("max_tokens"))) for m in s["models"]])
        self.runners: dict[Path, tuple[Any, ProgressTracer]] = {}
        self.usage: dict[str, Any] = {}
        self.blocked = False
        """The latest stage could not be checked (a file it compares with is missing): its agent was not run."""

    def runner_for(self, folder: Path):
        """The agent working in `folder` (the stage's workdir), made on first use."""
        if folder not in self.runners:
            folder.mkdir(parents=True, exist_ok=True)
            tracer = ProgressTracer(str(folder))
            self.runners[folder] = (make_agent(self.agent, CPPProject(root_dir=str(folder)), self.models, tracer), tracer)
        return self.runners[folder]

    def traces(self) -> list[str]:
        return [str(tracer.html_path) for _, tracer in self.runners.values()]

    def run_stage(self, number: int) -> TaskResult:
        """Runs stage `number` with the agent and records its outcome in the progress file."""
        stage, progress = self.stages[number - 1], self.progress
        folder = Path(self.s["output_dir"]) if stage.get("workdir") == "output_dir" else self.root
        runner, _ = self.runner_for(folder)
        if self.setup:
            self.setup(folder, number)
        if len(self.stages) > 1:
            print(f"\n=== Stage {number} of {len(self.stages)} ===" + (f" (in {folder})" if folder != self.root else ""))
        note = progress.notes.get(number)
        progress.set(number, "failed", note)  # stays so if the run is interrupted or raises
        try:
            task = make_task(stage, self.shared, self.dirs, self.s.get("setup_args"), stage=number, carried=carried_cases(self.stages, number),
                             carried_stderr=carried_stderr(self.stages, number))
        except ConfigError as exc:
            raise SystemExit(str(exc)) from exc
        if problem := missing_expected(task, folder):
            # An earlier stage that writes shared files passed without writing this one: run it
            # again next time (its `outputs` check, if given, then catches the misplaced file).
            writers = [n for n in range(1, number) if self.stages[n - 1].get("workdir") == "output_dir" and progress.status.get(n) == "passed"]
            progress.forget(writers)
            again = f"stage(s) {', '.join(map(str, writers))} will run again on the next run" if writers else "no earlier stage writes into output_dir"
            print(f"Stage {number} cannot be checked: {problem}.\nIts agent was not run; {again}. "
                  "List the files later stages read in the writing stage's `outputs`, so a misplaced file fails that stage.")
            self.blocked = True
            return TaskResult(task_id=task.id, success=False, error=problem)
        if note:
            print(f"Stage {number} failed before; the agent continues from its files and the recorded failure.")
            task = resume_task(task, note)
        result = runner.run(task, cache=self.use_cache)
        for key, value in (runner.last_usage or {}).get("total", {}).items():
            self.usage[key] = self.usage.get(key, 0) + value
        print("\n=== Result tree ===")
        print_tree(result)
        progress.set(number, "passed" if result.success else "failed", None if result.success else failure_note(result))
        return result


def roll_back_optional(root: Path, progress: Progress, optional: set[int], failed: int) -> None:
    """Puts the agent's code back as it was before its first optional stage (the program
    remembered in the progress file) and makes the optional stages run again next time. Only
    code files are put back, like everything the program store does."""
    try:
        store = ProgramStore(root)
        if progress.before_optional and store.restore(progress.before_optional):
            store.save(id="run_task.rollback", success=True, run_id="run_task", task=f"optional stages from stage {min(optional)}",
                       note=f"optional stage {failed} failed, so every optional change was rolled back; this is the last good version")
            print(f"Optional stage {failed} failed; the code is back as it was before the optional stages.")
        else:
            print(f"Optional stage {failed} failed, and the code from before the optional stages was not found: the code stays as it is.")
    except Exception as exc:
        print(f"Optional stage {failed} failed, and its changes could not be rolled back ({type(exc).__name__}: {exc}).")
    progress.before_optional = None
    progress.forget(optional)


def run_one(agent: str, s: dict[str, Any], *, use_cache: bool, run_optional: bool = False) -> dict[str, Any]:
    root = Path(s["output_dir"]) / agent
    root.mkdir(parents=True, exist_ok=True)
    if s.get("seed"):
        copy_seed(Path(s["seed"]), root)
    progress = Progress(root)
    stages = s["stages"]
    numbers = range(1, len(stages) + 1)
    print(f"\n##### {agent} agent with {' -> '.join(s['models'])} on {root}")
    optional = {n for n in numbers if stages[n - 1].get("optional")}
    todo = [n for n in numbers if progress.status.get(n) != "passed" and (run_optional or n not in optional)]
    if optional and not run_optional:
        print(f"Optional stage(s) {', '.join(map(str, sorted(optional)))} skipped; run with --optional to include them.")
    if progress.status:
        print("Stages so far: " + ", ".join(f"{n}={progress.status.get(n, 'not run')}" for n in numbers))
    if not todo:
        print("Nothing to do: every stage already passed.")
        return {"agent": agent, "outcome": "OK", "note": "every stage already passed"}
    if progress.status:
        print(f"Continuing with stage {todo[0]} (failed or interrupted stages are run again).")

    run = StageRunner(agent, s, root, progress, use_cache=use_cache)
    result, required_result, rolled_back = None, None, False
    for number in todo:
        if number in optional:
            if required_result is not None and not required_result.success:
                break
            if progress.before_optional is None:  # else an earlier run's optional stages passed part-way: keep the older state
                progress.before_optional = ProgramStore(root).keep()
                progress.save()
        result = run.run_stage(number)
        if run.blocked:
            break
        if number not in optional:
            required_result = result
        elif not result.success:  # an optional stage either passes or leaves no code behind
            roll_back_optional(root, progress, optional, number)
            rolled_back = True
            break
        if not result.success:
            print(f"Stage {number} failed; stopping. A rerun starts again at this stage.")
            break
    if progress.before_optional and all(progress.status.get(n) == "passed" for n in optional):
        progress.before_optional = None  # every optional stage passed: their changes stay
        progress.save()
    if rolled_back:  # a rolled-back optional stage does not change the run's outcome
        result = required_result or result.model_copy(update={"success": True, "error": None})

    traces = run.traces()
    print(f"\nSuccess: {result.success}\nProject: {root}\nHTML trace: " + "\n            ".join(traces))
    return result_row(agent, result, run.usage, traces[-1] if traces else "")


def check_stages(s: dict[str, Any]) -> int:
    """--check: each stage's contract and the exact text its agent is given, without a model.
    Returns 1 when a stage cannot be built into a task (bad key, unknown placeholder)."""
    agent = "all-agents" if s["agent"] == "all" else s["agent"]
    root = Path(s["output_dir"]) / agent
    shared = [Path(d) for d in (s.get("data_dir"), s["output_dir"]) if d]
    dirs = {"output_dir": s["output_dir"], "agent_dir": str(root.resolve()), "data_dir": s.get("data_dir")}
    failed = 0
    for number, stage in enumerate(s["stages"], 1):
        print(f"\n=== Stage {number} of {len(s['stages'])}" + (" (optional)" if stage.get("optional") else "") + " ===")
        try:
            task = make_task(stage, shared, dirs, s.get("setup_args"), stage=number, carried=carried_cases(s["stages"], number),
                             carried_stderr=carried_stderr(s["stages"], number))
        except (ConfigError, ValueError) as exc:
            print(f"ERROR: {exc}")
            failed = 1
            continue
        print(f"program: {task.inputs or '(none: only the build is checked)'}")
        for spec in task.validation:
            config = {k: v for k, v in spec.config.items() if v not in (None, [], {})}
            print(f"check: {spec.type.value} {json.dumps(config) if config else ''}")
        if task.metadata.get("sections"):
            print("sections: " + ", ".join(task.metadata["sections"]))
        print("--- the agent is told ---\n" + task.description)
        if task.expected_output:
            print("--- expected_output ---\n" + task.expected_output)
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="JSON file with any of the keys above")
    parser.add_argument("--output-dir", dest="output_dir", help="where the agents work, one folder per agent")
    parser.add_argument("--data-dir", dest="data_dir", help="shared data, gold and query files, outside the agents' folders")
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--task", help="what to do, in plain English")
    task.add_argument("--task-file", dest="task_file", help="a file holding the task")
    parser.add_argument("--target", help="CMake executable target to build, run and check")
    parser.add_argument("--args", nargs="*", help="arguments for the target; {output_dir}, {agent_dir} and {data_dir} are replaced by those paths")
    parser.add_argument("--expected", help="expected stdout: a file in the project or the literal text")
    parser.add_argument("--exit-code", dest="exit_code", type=int, help="the exit code the target must finish with (0: it exits normally)")
    parser.add_argument("--compare", choices=[m.value for m in ComparisonMode])
    parser.add_argument("--tolerance", type=float)
    parser.add_argument("--agent", choices=(*AGENTS, "all"), help=AGENT_HELP)
    parser.add_argument("--model", help="LiteLLM model string for every role; comma-separated models are tried in turn: the first try uses the first, each fix round the next")
    parser.add_argument("--speedup", type=float, help="goal of an optimize task: run this many times faster than before (timed by the agent)")
    parser.add_argument("--max-attempts", dest="max_attempts", type=int, help="first try plus fix rounds")
    parser.add_argument("--no-cache", action="store_true", help="call the model for every request")
    parser.add_argument("--optional", action="store_true", help="also run the stages marked optional (a failed one is rolled back)")
    parser.add_argument("--debug", action="store_true", help="print full tracebacks and untruncated model errors (same as CPPAGENT_DEBUG=1)")
    parser.add_argument("--check", dest="check_only", action="store_true", help="print each stage's checks and the text its agent is given, then stop (no model call)")
    parser.add_argument("--keys", action="store_true", help="print every config and stage key, then stop")
    args = parser.parse_args()
    if args.debug:
        os.environ["CPPAGENT_DEBUG"] = "1"
    if args.keys:
        print(keys_table())
        return 0
    if args.check_only:
        return check_stages(settings(args))

    load_dotenv()
    check_toolchain()
    s = settings(args)
    print(f"The agent(s) will work in {s['output_dir']}/<agent>/.")
    return run_agents(s["agent"], lambda agent: run_one(agent, s, use_cache=not args.no_cache, run_optional=args.optional))


if __name__ == "__main__":
    raise SystemExit(main())
