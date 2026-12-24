"""Shared by the use cases: building any of the agents, and the run helpers.

The use cases are run as scripts (`uv run python usecase/<name>.py`), so this module is
imported as a sibling: `from common import ...`.
"""

from __future__ import annotations

import os
import time
import traceback
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

from cppagent import CPPProject, DiskCache, ModelRegistry, PromptRegistry, RecursiveCodeAgent, ToolAgent
from cppagent.result import TaskResult
from cppagent.taskspec import output_checks  # noqa: F401  (the use cases import it from here)
from cppagent.trace.tracer import JsonlTracer

REPO_ROOT = Path(__file__).parents[1]
PROMPTS_PATH = REPO_ROOT / "cppagent" / "prompts" / "prompts.json"

AGENTS = ("recursive", "rlm", "dspy", "tool", "evolve", "skydiscover")
AGENT_HELP = (
    "recursive: RecursiveCodeAgent (planner + generate/fix modules); "
    "rlm: RLMCodeAgent (dspy.RLM writing Python in a sandboxed REPL; needs `uv sync --extra rlm` and Deno); "
    "dspy: DSPyCodeAgent (dspy.ReAct, one tool call per step; needs `uv sync --extra rlm`); "
    "tool: ToolAgent (native tool calls in one conversation; the model must support tool calling); "
    "evolve: EvolveAgent (evolutionary search over versions of the project, scored by the checks and measured run time); "
    "skydiscover: SkyDiscoverAgent (SkyDiscover-Synthesize, /skysynth via Claude Code, when the project has no code yet, "
    "else SkyDiscover-Optimize, $SKYDISCOVER_SEARCH or topk, on the project bundled as one program; $SKYDISCOVER_MODE=auto|optimize|synthesize; "
    "needs a skydiscover checkout: installed, $SKYDISCOVER_PATH, or ../skydiscover); "
    "all: each of them in turn, on its own copy of the project"
)


def unavailable(agent: str) -> str | None:
    """Why `agent` cannot run here, or None."""
    if agent in ("rlm", "dspy"):
        try:
            import dspy  # noqa: F401
        except ImportError:
            return "dspy is not installed (uv sync --extra rlm)"
    if agent == "rlm" and shutil.which("deno") is None:
        return "Deno is not on PATH (dspy.RLM's sandbox needs it)"
    if agent == "skydiscover":
        from cppagent.skydiscoveragent import import_skydiscover

        try:
            import_skydiscover()
        except ImportError as exc:
            return str(exc)
    return None


def _first_line(text: object, limit: int = 160) -> str:
    """The first non-empty line of `text`, cut to `limit` characters."""
    if os.environ.get("CPPAGENT_DEBUG"):  # debug: the whole message, on one line
        flat = " ".join(str(text or "").split())
        return flat if len(flat) <= 2000 else flat[:1999] + "…"
    for line in str(text or "").splitlines():
        if line.strip():
            line = line.strip()
            return line if len(line) <= limit else line[: limit - 1] + "…"
    return ""


def _progress_line(e) -> str | None:
    """One line for the trace events worth showing live, or None."""
    t = getattr(e, "event", "")
    tid = f"[{e.task_id}] " if e.task_id else ""
    if t == "task.created":
        return f"{tid}task: {e.task_type} — {e.description.strip().splitlines()[0][:100] if e.description.strip() else ''}"
    if t == "task.finish":
        return f"{tid}task {'done' if e.success else 'FAILED'}" + (f" ({e.duration_ms / 1000:.1f}s)" if e.duration_ms else "")
    if t == "llm.request" and e.attempt == "initial":
        return f"{tid}asking {e.role or 'model'}..."
    if t == "llm.response":
        return f"{tid}model replied"
    if t == "llm.error":
        note = "" if not e.recovered else " (recovered)"
        return f"{tid}model error{note}: {e.error_type}: {_first_line(e.error)}"
    if t == "tool.request":
        return f"{tid}tool {e.tool}"
    if t == "tool.denied":
        return f"{tid}tool denied: {e.tool}"
    if t == "patch.applied":
        return f"{tid}patch applied"
    if t == "compile.start":
        return f"{tid}compiling..."
    if t == "compile.result":
        return f"{tid}compile {'ok' if e.success else f'FAILED ({e.num_errors} errors)'}"
    if t == "run.exec_start":
        return f"{tid}running {e.binary}"
    if t == "run.exec_result":
        return f"{tid}run {'ok' if e.success else 'FAILED'}" + (" (timed out)" if e.timed_out else "")
    if t == "comparison.result":
        return f"{tid}output {'matches' if e.passed else 'DIFFERS'}"
    if t == "performance.measurement":
        return f"{tid}{e.phase}: {e.runtime_ms:.1f} ms over {e.iterations} runs"
    if t == "validation.result":
        if e.passed:
            return f"{tid}validation passed"
        failed = [r for r in e.results if not r.get("passed")]
        why = "; ".join(f"{r.get('type')}: {_first_line(r.get('detail'), 100)}" for r in failed)
        return f"{tid}validation FAILED" + (f" — {why}" if why else "")
    if t == "program.saved":
        return f"{tid}program {e.program} saved ({'passed' if e.success else 'failed'})"
    if t == "program.chosen":
        judged = ", ".join(f"{c.get('program')}: {str(round(c['runtime_ms'])) + ' ms' if c.get('correct') else 'fails'}" for c in e.candidates)
        return f"{tid}starting from {e.program}" + (f" ({judged})" if judged else "")
    if t == "repair.created":
        return f"{tid}repair task {e.repair_task_id} ({e.repair_type})"
    return None


class ProgressTracer(JsonlTracer):
    """A JsonlTracer that also prints a line per notable event as the run goes."""

    def emit(self, event) -> None:
        super().emit(event)
        try:
            if line := _progress_line(event):
                print(f"  {time.strftime('%H:%M:%S')} {line}", flush=True)
        except Exception as exc:  # a progress line must never abort the run
            print(f"  (could not print progress for {getattr(event, 'event', '?')}: {type(exc).__name__}: {exc})",
                  file=sys.stderr, flush=True)


def make_agent(agent: str, project: CPPProject, models: ModelRegistry, tracer: JsonlTracer):
    """One of AGENTS, with every role served by models' "default" LM."""
    if agent == "rlm":
        from cppagent.rlm import RLMCodeAgent  # needs the rlm extra (dspy)

        return RLMCodeAgent(project=project, models=models, tracer=tracer)
    if agent == "dspy":
        from cppagent.dspyagent import DSPyCodeAgent  # needs the rlm extra (dspy)

        return DSPyCodeAgent(project=project, models=models, tracer=tracer)
    if agent == "tool":
        return ToolAgent(project=project, models=models, tracer=tracer)
    if agent == "evolve":
        from cppagent.evolveagent import EvolveAgent

        return EvolveAgent(project=project, models=models, tracer=tracer)
    if agent == "skydiscover":
        from cppagent.skydiscoveragent import SkyDiscoverAgent

        return SkyDiscoverAgent(project=project, models=models, tracer=tracer,
                                search=os.environ.get("SKYDISCOVER_SEARCH", "topk"),
                                mode=os.environ.get("SKYDISCOVER_MODE", "auto"),
                                synth_iterations=int(os.environ.get("SKYSYNTH_ITERATIONS", "5")),
                                synth_timeout_s=int(os.environ.get("SKYSYNTH_TIMEOUT", "7200")))
    return RecursiveCodeAgent(
        project=project,
        models=models,
        prompts=PromptRegistry(str(PROMPTS_PATH)),
        cache=DiskCache(str(Path(project.root_dir) / ".cppagent" / "cache")),
        tracer=tracer,
    )


def result_row(agent: str, result: TaskResult, usage: dict[str, Any] | None, trace: str = "") -> dict[str, Any]:
    """An agent's line in print_comparison."""
    return {"agent": agent, "outcome": "OK" if result.success else "FAILED", "attempts": result.attempt,
            "usage": usage, "trace": trace}


def print_exception(title: str, exc: BaseException) -> None:
    """Prints `exc` on stderr as a short block: type and message, where it was raised and
    its cause. The full traceback is added when CPPAGENT_DEBUG is set."""
    try:
        lines = [f"\n!! {title}: {type(exc).__name__}: {_first_line(exc, 500) or '(no message)'}"]
        frames = traceback.extract_tb(exc.__traceback__)
        if frames:
            f = frames[-1]
            lines.append(f"   raised at {Path(f.filename).name}:{f.lineno} in {f.name}")
        if exc.__cause__ or exc.__context__:
            cause = exc.__cause__ or exc.__context__
            lines.append(f"   caused by {type(cause).__name__}: {_first_line(cause, 300)}")
        if os.environ.get("CPPAGENT_DEBUG"):
            lines.append("".join(traceback.format_exception(exc)).rstrip())
        else:
            lines.append("   (set CPPAGENT_DEBUG=1 for the full traceback)")
        print("\n".join(lines), file=sys.stderr, flush=True)
    except Exception:  # last resort: never fail while reporting a failure
        print(f"!! {title}: {exc!r}", file=sys.stderr, flush=True)


def run_agents(choice: str, run_one: Callable[[str], dict[str, Any]]) -> int:
    """Runs `run_one` for `choice` (one of AGENTS), or for each agent in turn with "all" —
    skipping those that cannot run here and going on after a crash — then prints the
    comparison table. Returns the exit code: 1 if any agent failed."""
    rows = []
    for agent in AGENTS if choice == "all" else (choice,):
        if reason := unavailable(agent):
            if choice != "all":
                raise SystemExit(f"The {agent} agent cannot run: {reason}")
            rows.append({"agent": agent, "outcome": "SKIPPED", "note": reason})
            continue
        try:
            rows.append(run_one(agent))
        except Exception as exc:  # one agent's crash (e.g. a provider error) must not stop the others
            print_exception(f"The {agent} agent crashed", exc)
            rows.append({"agent": agent, "outcome": "FAILED", "note": f"crashed: {type(exc).__name__}"})
    if choice == "all":
        print_comparison(rows)
    return 0 if all(r["outcome"] != "FAILED" for r in rows) else 1


def load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    """Minimal KEY=VALUE .env loader; variables already set in the environment win."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def check_toolchain() -> None:
    missing = [tool for tool in ("cmake", "patch") if shutil.which(tool) is None]
    if missing:
        sys.exit(f"Missing required tool(s) on PATH: {', '.join(missing)}")


def print_tree(result, indent: int = 0) -> None:
    status = "OK" if result.success else "FAILED"
    print("  " * indent + f"[{result.task_id}] {status}" + (f" — {_first_line(result.error, 300)}" if result.error else ""))
    for check in result.validation_results:
        try:
            if not check.passed:
                print("  " * (indent + 1) + f"check {check.spec.type} failed: {_first_line(check.detail, 300)}")
        except Exception as exc:  # reporting must not hide the rest of the tree
            print("  " * (indent + 1) + f"(could not print a check: {type(exc).__name__}: {exc})", file=sys.stderr)
    out = result.output if isinstance(result.output, dict) else {}
    if "optimization_seconds" in out:
        base, perf = out.get("baseline") or {}, out.get("performance") or {}
        speed = f"; program {base['runtime_ms']:.1f} ms -> {perf['runtime_ms']:.1f} ms" if base and perf else ""
        print("  " * (indent + 1) + f"optimization took {out['optimization_seconds']:.1f} s{speed}")
    for child in result.child_results:
        print_tree(child, indent + 1)


def print_comparison(rows: list[dict[str, Any]]) -> None:
    """One line per agent of an --agent all run: outcome, attempts, tokens, trace."""
    print("\n=== All agents ===")
    print(f"{'agent':<10} {'result':<10} {'attempts':>8} {'calls':>6} {'tokens':>9} {'cached':>9}   trace")
    for row in rows:
        u = row.get("usage") or {}
        print(
            f"{row['agent']:<10} {row['outcome']:<10} {row.get('attempts', ''):>8} {u.get('calls', ''):>6} "
            f"{u.get('total_tokens', ''):>9} {u.get('cached_tokens', ''):>9}   {row.get('trace', row.get('note', ''))}"
        )
