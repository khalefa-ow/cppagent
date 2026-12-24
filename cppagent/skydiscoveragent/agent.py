"""SkyDiscoverAgent — SkyDiscover on a cppagent task, Synthesize or Optimize depending on
whether the project has code yet (`mode`, default "auto"):

- no source file yet: SkyDiscover-Synthesize (/skysynth run by a coding agent, see
  synthesize.py) writes the program from the task, whether it is a CMake target or a script
  run by a command (a use case's `python3 setup.py` stage that generates the data is a program
  of its own, in its own folder); its result is then judged like any candidate, and if it is
  not correct (or the task asks for speed) Optimize continues from it;
- source files present: SkyDiscover-Optimize, below.

Optimize runs SkyDiscover's own search (github.com/skydiscover-ai/skydiscover:
topk, adaevolve, evox, beam_search, best_of_n, openevolve_native, gepa_native) on a
cppagent task, mapping the task to SkyDiscover's inputs:

    cppagent                                SkyDiscover
    ------------------------------------    ------------------------------------------------
    the project's source files              initial program: one text, each file under a
      (population.snapshot: never data,       "==== FILE: path ====" header (bundle.py)
      gold or query files)
    task.description / expected_output      system prompt (config.context_builder.system_message)
    the task's ValidationSpecs + measured   evaluate(program_path) -> {"combined_score", ...,
      run time (same checks as every agent)   "artifacts": {"feedback": failing checks / timing}}
    the model of Role.SKYDISCOVER           every LLMPool model (init_client: calls go through
      (else EVOLVE, else "default")           cppagent's LM, so tracing, caching and providers
                                              are cppagent's)
    EvolveAgent's iterations                max_iterations

combined_score: a candidate that fails its checks scores below 1 (0.5 x the share of checks
it passes); a correct one scores 1, plus (speed objective) baseline_ms / runtime_ms, so
the seed scores 2 and a 3x faster candidate 4. With the correctness objective the search
stops at the first correct candidate; with the speed objective after `patience` candidates
in a row that do not beat the best one.

Everything else is EvolveAgent's: a candidate is judged by writing it into the project and
running the task's checks (EvolveAgent._evaluate), the best candidate is left in the
project and verified by validate_and_trace, and a repair attempt starts a new SkyDiscover
run from the best candidate so far. SkyDiscover's own files (database, checkpoints, logs)
go to <project>/.cppagent/skydiscover/<run>_<time>/.

SkyDiscover is not a dependency of cppagent: it is imported from the environment, else from
the checkout named by $SKYDISCOVER_PATH, else from a "skydiscover" checkout next to this
repository (its package says Python < 3.14, but its core imports and runs on 3.14).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cppagent.evolveagent.agent import EvolveAgent, Objective
from cppagent.evolveagent.population import Candidate, Population, is_source, snapshot
from cppagent.llm.gate import LLMAborted
from cppagent.llm.models import Role
from cppagent.result import TaskResult
from cppagent.state import ExecutionState
from cppagent.task import Task
from cppagent.trace.events import OptimizationStartEvent
from cppagent.validation.harness import run_target_inputs
from cppagent.tools.registry import ToolRegistry
from cppagent.trace.tracer import Tracer

from cppagent.skydiscoveragent.bundle import bundle, unbundle

if TYPE_CHECKING:
    from cppagent.llm.models import ModelRegistry
    from cppagent.project.cpp_project import CPPProject

SEARCHES = ("topk", "adaevolve", "evox", "beam_search", "best_of_n", "openevolve_native", "gepa_native")
"""SkyDiscover's built-in search algorithms (the external ones need packages of their own)."""

MODES = ("auto", "optimize", "synthesize")
"""auto: Synthesize when the project has no source file, else Optimize."""

SIBLING_CHECKOUT = Path(__file__).resolve().parents[3] / "skydiscover"

C_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".ipp", ".inl")


def import_skydiscover() -> None:
    """Makes `skydiscover` importable (see the module docstring) or raises ImportError."""
    try:
        import skydiscover  # noqa: F401
        return
    except ImportError:
        pass
    for root in (os.environ.get("SKYDISCOVER_PATH"), str(SIBLING_CHECKOUT)):
        if root and (Path(root) / "skydiscover" / "optimize").is_dir():
            if root not in sys.path:
                sys.path.insert(0, root)
            import skydiscover  # noqa: F401
            return
    raise ImportError(
        "skydiscover is not installed: install it, set SKYDISCOVER_PATH to a checkout of "
        f"github.com/skydiscover-ai/skydiscover, or clone it to {SIBLING_CHECKOUT}"
    )


def system_prompt(task: Task, speed: bool) -> str:
    parts = [
        "You are improving a C++ project with an evolutionary search. The project is shown as ONE text: "
        "every source file under a header line `==== FILE: <relative path> ====`, followed by its complete "
        "content. Keep that format exactly: a SEARCH/REPLACE edit must not break a header, a new file needs "
        "its own header, and a full rewrite must contain every file with its header. Only source files "
        "(C/C++, CMake, Python) can be written; data, gold and query files are shared, not part of the text, "
        "and cannot be changed.",
        "The framework builds the project, runs it and checks its output itself. Never print or hard-code "
        "expected answers and never special-case the inputs.",
        "Score: below 1 while the checks fail (more checks passed scores higher); 1 once all pass"
        + (", plus baseline time / your time, so a faster correct program scores higher. Keep the output "
           "exactly the same while making it faster." if speed else "."),
        "# Task\n\n" + task.description.strip(),
    ]
    if task.expected_output:
        parts.append("# What success looks like\n\n" + task.expected_output.strip())
    return "\n\n".join(parts)


class SkyDiscoverAgent(EvolveAgent):
    def __init__(
        self,
        project: "CPPProject",
        models: "ModelRegistry",
        tracer: Tracer | None = None,
        tool_registry: ToolRegistry | None = None,
        *,
        search: str = "topk",
        mode: str = "auto",
        synth_iterations: int = 5,
        synth_timeout_s: int = 7200,
        iterations: int = 8,
        patience: int = 4,
        objective: Objective = "auto",
        measure_iterations: int = 3,
        eval_timeout_s: int = 1800,
        seed: int = 0,
    ):
        """mode: MODES. synth_iterations / synth_timeout_s: the /skysynth budget and the coding
        agent's time limit. search: SkyDiscover's search algorithm (SEARCHES). iterations: SkyDiscover
        iterations per attempt. eval_timeout_s: SkyDiscover's limit on one evaluation (build,
        checks and timing). The rest as EvolveAgent; the model is Role.SKYDISCOVER's, else
        Role.EVOLVE's, else "default"."""
        super().__init__(
            project, models, tracer, tool_registry, iterations=iterations, patience=patience,
            objective=objective, measure_iterations=measure_iterations, seed=seed,
        )
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        self.search = search
        self.mode = mode
        self.synth_iterations = synth_iterations
        self.synth_timeout_s = synth_timeout_s
        self.used: list[str] = []
        """Which SkyDiscover parts the most recent run used, in order ("synthesize", "optimize")."""
        self.eval_timeout_s = eval_timeout_s
        self.last_output_dir: Path | None = None
        """SkyDiscover's output folder of the most recent attempt."""

    @staticmethod
    def _report(task: Task, candidate: Candidate) -> None:
        origin = "seed" if candidate.parent_id is None else f"from {candidate.parent_id}"
        print(f"[{task.id}] skydiscover: candidate {candidate.id} ({origin}): {candidate.status()}", flush=True)

    # -- one attempt -----------------------------------------------------------------------

    def _evolve(self, task: Task, state: ExecutionState, population: Population) -> TaskResult:
        started = time.monotonic()
        state.task_registry.setdefault(task.id, task)
        speed = self._wants_speed(task, state)
        if not population.candidates:
            self.used = []
            summary = "the project as it was"
            if self.mode == "synthesize" or (self.mode == "auto" and not self._on_disk):
                if self._synthesize(task, state):
                    summary = "written by SkyDiscover-Synthesize (/skysynth)"
            if speed:
                state.tracer.emit(OptimizationStartEvent(task_id=task.id))
            seed = Candidate(id=0, parent_id=None, files=dict(self._on_disk), iteration=0, summary=summary)
            self._evaluate(seed, task, state, speed, phase="baseline")
            population.add(seed)
            self._report(task, seed)

        best = population.best()
        if best.correct and not speed:
            print(f"[{task.id}] skydiscover: the project passes its checks; no Optimize search needed", flush=True)
        elif self.mode == "synthesize":
            print(f"[{task.id}] skydiscover: mode synthesize, so no Optimize search", flush=True)
        else:
            self.used.append("optimize")
            try:
                self._discover(task, state, population, speed, start=best)
            except BaseException as exc:
                self._keep_best(task, state, population, exc)
                raise
        self._save(population, state)
        return self._finish(task, state, population, speed, started)

    def _synthesize(self, task: Task, state: ExecutionState) -> bool:
        """SkyDiscover-Synthesize writes the program into the project; True when it delivered files."""
        import_skydiscover()
        from cppagent.skydiscoveragent.synthesize import synthesize, task_markdown

        self.used.append("synthesize")
        print(f"[{task.id}] skydiscover: the project has no source code yet: SkyDiscover-Synthesize (/skysynth) writes it", flush=True)
        md = task_markdown(task.description, task.expected_output, self.project.root_dir, run_target_inputs(task, state),
                           [s.type.value for s in task.validation], self.synth_iterations)
        written = synthesize(self.project.root_dir, md, run_id=state.run_id, iterations=self.synth_iterations,
                             timeout_s=self.synth_timeout_s, log=lambda m: print(f"[{task.id}] {m}", flush=True))
        self._on_disk = snapshot(self.project.root_dir)
        return bool(written)

    def _discover(self, task: Task, state: ExecutionState, population: Population, speed: bool, start: Candidate) -> None:
        """One SkyDiscover run seeded with `start`; every program it evaluates becomes a
        candidate of `population`."""
        import_skydiscover()
        import skydiscover.optimize.api  # noqa: F401  (prepare_evaluator registers the callable there)
        from skydiscover.optimize.config import Config, LLMModelConfig, apply_overrides
        from skydiscover.optimize.runner import Runner
        from skydiscover.optimize.utils.prepare import prepare_evaluator

        if self.search not in SEARCHES:
            raise ValueError(f"unknown SkyDiscover search {self.search!r}; one of {', '.join(SEARCHES)}")
        out = Path(self.project.root_dir) / ".cppagent" / "skydiscover" / f"{state.run_id}_{time.strftime('%Y%m%d_%H%M%S')}"
        out.mkdir(parents=True, exist_ok=True)
        self.last_output_dir = out
        seed_path = out / "initial_program.txt"
        seed_path.write_text(bundle(start.files))

        config = Config()
        apply_overrides(config, search=self.search, system_prompt=system_prompt(task, speed))
        client = _CppagentLLM(self, task, state)
        model = getattr(client.lm, "model", "cppagent")
        config.llm.models = [LLMModelConfig(name=model, init_client=lambda _cfg: client)]
        config.llm.evaluator_models = [LLMModelConfig(name=model, init_client=lambda _cfg: client)]
        config.llm.guide_models = [LLMModelConfig(name=model, init_client=lambda _cfg: client)]
        config.language = "cpp" if not start.files or any(p.endswith(C_SUFFIXES) for p in start.files) else "python"
        config.file_suffix = ".txt"
        config.diff_based_generation = bool(start.files)  # an empty project can only be written whole
        config.max_solution_length = 400_000
        config.max_parallel_iterations = 1  # candidates are judged in the one project folder, one at a time
        config.max_iterations = self.iterations
        config.log_level = "WARNING"
        config.evaluator.timeout = self.eval_timeout_s
        config.evaluator.inject_evaluator_context = False  # the evaluator is a wrapper; the task is in the system prompt
        config.evaluator.cascade_evaluation = False

        judge = _Judge(self, task, state, population, speed, start)
        evaluator_path = prepare_evaluator(judge, str(out), [])
        print(f"[{task.id}] skydiscover: {self.search} search, up to {self.iterations} iterations, from candidate {start.id} "
              f"(output in {out})", flush=True)
        handlers = _signal_handlers()
        try:
            with _contained_logging():
                runner = Runner(evaluation_file=evaluator_path, initial_program_path=str(seed_path), config=config, output_dir=str(out))
                judge.runner = runner
                client.runner = runner
                _run_coroutine(runner.run(iterations=self.iterations))
        finally:
            _restore_signal_handlers(handlers)
        if client.aborted is not None:
            raise client.aborted
        self._link_parents(runner, population, start)

    def _link_parents(self, runner: Any, population: Population, start: Candidate) -> None:
        """Candidates' parent ids from SkyDiscover's database (its parent_id of each program)."""
        by_files = {_key(c.files): c for c in population.candidates}
        programs = getattr(getattr(runner, "database", None), "programs", {}) or {}
        candidate_of: dict[str, Candidate] = {}
        for pid, program in programs.items():
            files = _program_files(start.files, program.solution)[0]
            if files is not None and (c := by_files.get(_key(files))) is not None:
                candidate_of[pid] = c
        for pid, program in programs.items():
            child, parent = candidate_of.get(pid), candidate_of.get(getattr(program, "parent_id", None) or "")
            if child is not None and parent is not None and child.parent_id is None and child is not parent and child.id != 0:
                child.parent_id = parent.id
        for c in population.candidates:
            if c.parent_id is None and c.id != 0:
                c.parent_id = start.id


class _Judge:
    """SkyDiscover's evaluate(program_path): unbundles the program, judges it as a
    candidate (EvolveAgent._evaluate) and returns its metrics. Runs in SkyDiscover's worker
    thread, one evaluation at a time (max_parallel_iterations = 1)."""

    def __init__(self, agent: SkyDiscoverAgent, task: Task, state: ExecutionState, population: Population, speed: bool, start: Candidate):
        self.agent, self.task, self.state, self.population, self.speed, self.start = agent, task, state, population, speed, start
        self.runner: Any = None
        self.stale = 0
        self.lock = threading.Lock()

    def __call__(self, program_path: str) -> dict[str, Any]:
        with self.lock:
            text = Path(program_path).read_text()
            files, ignored = _program_files(self.start.files, text)
            if files is None:
                return {"combined_score": 0.0, "correct": 0.0, "artifacts": {"feedback": (
                    "The program has no `==== FILE: <path> ====` header, so no file could be written. "
                    "Answer with the project in that format.")}}
            twin = next((c for c in self.population.candidates if c.files == files), None)
            if twin is not None:  # already judged (the seed, a repeated program, the final re-check)
                return self._metrics(twin, ignored)
            best_before = self.population.best()
            child = Candidate(id=self.population.next_id(), parent_id=None, files=files,
                              iteration=len(self.population.candidates), summary="SkyDiscover program")
            self.agent._evaluate(child, self.task, self.state, self.speed, phase="candidate")
            self.population.add(child)
            print(f"[{self.task.id}] skydiscover: candidate {child.id}: {child.status()}", flush=True)
            improved = child.score() > best_before.score()
            self.stale = 0 if improved else self.stale + 1
            if self._done(child):
                self._stop()
            return self._metrics(child, ignored)

    def _done(self, child: Candidate) -> bool:
        if not self.speed:
            return child.correct
        best = self.population.best()
        return best.correct and self.stale >= self.agent.patience

    def _stop(self) -> None:
        controller = getattr(self.runner, "discovery_controller", None)
        if controller is not None:
            controller.request_shutdown()

    def _metrics(self, c: Candidate, ignored: list[str]) -> dict[str, Any]:
        baseline = self.population.candidates[0].runtime_ms if self.population.candidates else None
        if c.correct:
            score = 1.0
            if self.speed and baseline and c.runtime_ms:
                score += baseline / c.runtime_ms
        else:
            total = max(len(self.task.validation), c.checks_passed + 1)
            score = 0.5 * c.checks_passed / total
        metrics: dict[str, Any] = {"combined_score": round(score, 6), "correct": float(c.correct),
                                   "checks_passed": float(c.checks_passed)}
        if c.runtime_ms is not None:
            metrics["runtime_ms"] = round(c.runtime_ms, 3)
        feedback = c.feedback or ("All checks pass." if c.correct else "")
        if ignored:
            feedback += "\n\nIgnored (not source files of the project, never written): " + ", ".join(ignored)
        if feedback:
            metrics["artifacts"] = {"feedback": feedback.strip()}
        return metrics


class _CppagentLLM:
    """A SkyDiscover LLM backend (LLMInterface's generate) that calls cppagent's LM, so the
    calls are traced, cached and routed like every other agent's."""

    def __init__(self, agent: SkyDiscoverAgent, task: Task, state: ExecutionState):
        self.lm = agent.models.get(Role.SKYDISCOVER, fallback=Role.EVOLVE)
        self.task, self.state = task, state
        self.runner: Any = None
        self.aborted: LLMAborted | None = None

    async def generate(self, system_message: str, messages: list[dict[str, Any]], **kwargs: Any):
        from skydiscover.optimize.llm.base import LLMResponse

        chat = [{"role": "system", "content": system_message}] if system_message else []
        chat += [{"role": m.get("role", "user"), "content": _text(m.get("content"))} for m in messages]
        try:
            prediction = await asyncio.to_thread(
                self.lm.complete, chat, tracer=self.state.tracer, run_id=self.state.run_id,
                task_id=self.task.id, role=Role.SKYDISCOVER.value,
            )
        except LLMAborted as exc:
            self.aborted = exc
            controller = getattr(self.runner, "discovery_controller", None)
            if controller is not None:
                controller.request_shutdown()
            raise
        return LLMResponse(text=str(prediction.output or ""))


def _program_files(base: dict[str, str], text: str) -> tuple[dict[str, str] | None, list[str]]:
    """The program `text` as project files: `base` with every bundled source file written
    over it (a file left out keeps its content). None when `text` has no file at all."""
    bundled = unbundle(text)
    if not bundled:
        return None, []
    files, ignored = dict(base), []
    for rel, content in bundled.items():
        if is_source(rel):
            # bundle() ends every file with a newline; a file without one is still that file
            files[rel] = base[rel] if rel in base and content == base[rel] + "\n" else content
        else:
            ignored.append(rel)
    return files, ignored


def _key(files: dict[str, str]) -> tuple:
    return tuple(sorted(files.items()))


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # OpenAI content parts
        return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    return str(content or "")


def _run_coroutine(coro) -> Any:
    """asyncio.run, also from a thread that already runs an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    result: dict[str, Any] = {}

    def target() -> None:
        try:
            result["value"] = asyncio.run(coro)
        except BaseException as exc:  # re-raised in the caller's thread
            result["error"] = exc

    worker = threading.Thread(target=target)
    worker.start()
    worker.join()
    if "error" in result:
        raise result["error"]
    return result.get("value")


QUIET_LOGGERS = ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "litellm", "httpx", "httpcore", "openai")


@contextlib.contextmanager
def _contained_logging():
    """SkyDiscover's Runner sets the root logger to DEBUG and adds a file and a console
    handler that it never removes: without this, litellm would print every request as a
    curl command, and each later run's log lines would land in every earlier run's log
    file. SkyDiscover's own log file is kept; the root logger is put back afterwards."""
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    quiet = {name: logging.getLogger(name).level for name in QUIET_LOGGERS}
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        yield
    finally:
        for h in [h for h in root.handlers if h not in handlers]:
            root.removeHandler(h)
            with contextlib.suppress(Exception):
                h.close()
        root.setLevel(level)
        for name, old in quiet.items():
            logging.getLogger(name).setLevel(old)


def _signal_handlers() -> dict[int, Any]:
    """SkyDiscover's Runner installs SIGINT/SIGTERM handlers of its own: keep ours to put
    them back afterwards."""
    if threading.current_thread() is not threading.main_thread():
        return {}
    return {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}


def _restore_signal_handlers(handlers: dict[int, Any]) -> None:
    for s, handler in handlers.items():
        try:
            signal.signal(s, handler)
        except (ValueError, TypeError):
            pass
