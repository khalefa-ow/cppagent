#!/usr/bin/env python3
"""Steer an optimization yourself: you give a direction, an agent implements it, the session
checks and times the result and keeps it or puts the program back. Then the next idea.

    uv run python usecase/steer.py --config ../.usecase3/task.json --stage 4 --agent tool
    uv run python usecase/steer.py --config task.json --stage 4 --folder evolve --agent evolve --iterations 3

It works on one agent folder of a run_task config (<output_dir>/<folder>/, default the agent's
name), on the program that is there, with the stage's checks and speed metric. At the prompt:

    <text>            a direction for the agent ("parse with mmap and std::from_chars", "drop the
                      learned index for a binary search over block minimums", ...)
    /auto [n]         let the agent choose the next optimization itself, n times
    /agent <name>     switch agent (recursive, rlm, dspy, tool, evolve, skydiscover); the program stays
    /measure          judge the current program again (build, checks, timing)
    /report           the program's own stderr report of the latest timed run
    /profile          perf's hottest functions in the current program
    /history          every idea, its numbers and whether it was kept
    /goto <n>         make idea n's program the current one (0: the session start)
    /keep, /revert    override the decision on the latest idea
    /diff [n]         what idea n changed (default the latest)
    /quit

After each idea the session shows the result and proposes keep (correct and clearly faster than
before the idea, beyond the measurement noise) or revert; Enter accepts, y/n overrides, or pass
--auto-decide. Every idea's program is in the program store (.cppagent/programs/), and the session
log in <folder>/.cppagent/steer/<session>.md and .json. The agent's own speed goal per idea is
--goal (default 1.0: no slower than before the idea); with --max-attempts it gets that many tries
(first try plus repair rounds) per idea.
"""

from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path

from common import AGENTS, ProgressTracer, check_toolchain, load_dotenv, make_agent
from run_task import LLM_CACHE_DIR, max_tokens_for, settings

from cppagent import LM, CPPProject, DiskCache, ModelRegistry
from cppagent.steer import Entry, SteerSession, Verdict, fmt
from cppagent.taskspec import ConfigError, carried_cases, carried_stderr, make_task


def show_verdict(v: Verdict, label: str, metric: bool) -> None:
    unit = "metric" if metric else "wall"
    if v.error and not v.built:
        print(f"{label}: error: {v.error}")
    elif not v.built:
        print(f"{label}: does not build:\n  " + "\n  ".join(v.failed))
    elif not v.correct:
        print(f"{label}: WRONG:\n  " + "\n  ".join(f[:400] for f in v.failed))
    else:
        print(f"{label}: correct, {unit} {fmt(v.value)} ms (wall {fmt(v.wall_ms)} ms)")


def show_entry(e: Entry, session: SteerSession) -> None:
    show_verdict(e.after or Verdict(), f"idea #{e.number}", bool(session.metric))
    s = e.speedup()
    if s:
        total = (session.start_value / e.after.value) if session.start_value and e.after and e.after.value else None
        print(f"  {fmt(e.before)} -> {fmt(e.after.value)} ms: {s:.2f}x vs before the idea" + (f", {total:.2f}x vs the session start" if total else ""))
    if e.after and e.after.report:
        print("  report:\n    " + "\n    ".join(e.after.report.splitlines()[-12:]))
    tokens = e.tokens.get("prompt_tokens", 0) + e.tokens.get("completion_tokens", 0)
    print(f"  agent {e.agent}: {'passed its checks' if e.agent_success else 'did not pass its checks'}, {e.seconds:.0f} s"
          + (f", {tokens:,} tokens" if tokens else "") + (f"; {e.note}" if e.note else ""))


def show_diff(session: SteerSession, e: Entry) -> None:
    old, new = session.store.program(e.started_from) or {}, session.store.program(e.program) or {}
    for path in sorted(set(old) | set(new)):
        if old.get(path) != new.get(path):
            sys.stdout.writelines(difflib.unified_diff((old.get(path) or "").splitlines(True), (new.get(path) or "").splitlines(True),
                                                       f"a/{path}", f"b/{path}", n=2))


def ask(prompt: str, default: bool) -> bool:
    answer = input(f"{prompt} [{'Y/n' if default else 'y/N'}] ").strip().lower()
    return default if not answer else answer.startswith("y")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="a run_task config (task.json)")
    p.add_argument("--stage", type=int, required=True, help="the speed stage whose checks and metric to use (1-based)")
    p.add_argument("--agent", choices=AGENTS, default="tool", help="the agent that implements the ideas (switch with /agent)")
    p.add_argument("--folder", help="agent folder under output_dir to work in (default: the agent's name)")
    p.add_argument("--model", help="model(s), as in run_task (default: the config's)")
    p.add_argument("--iterations", type=int, help="timed runs per measurement (default: the stage's)")
    p.add_argument("--goal", type=float, default=1.0, help="speedup each idea's agent run must reach over its start (0: none)")
    p.add_argument("--max-attempts", dest="max_attempts", type=int, default=2, help="agent tries per idea (first try + repairs)")
    p.add_argument("--auto-decide", action="store_true", help="keep or revert without asking")
    p.add_argument("--no-cache", action="store_true", help="call the model for every request")
    args = p.parse_args()

    load_dotenv()
    check_toolchain()
    s = settings(argparse.Namespace(config=args.config, task=None, model=args.model))
    if not 1 <= args.stage <= len(s["stages"]):
        raise SystemExit(f"--stage must be 1..{len(s['stages'])}")
    root = Path(s["output_dir"]) / (args.folder or args.agent)
    if not root.is_dir():
        raise SystemExit(f"{root} does not exist: run the earlier stages with run_task.py first")
    shared = [Path(d) for d in (s.get("data_dir"), s["output_dir"]) if d]
    dirs = {"output_dir": s["output_dir"], "agent_dir": str(root.resolve()), "data_dir": s.get("data_dir")}
    try:
        task = make_task(s["stages"][args.stage - 1], shared, dirs, s.get("setup_args"), stage=args.stage,
                         carried=carried_cases(s["stages"], args.stage), carried_stderr=carried_stderr(s["stages"], args.stage))
    except ConfigError as exc:
        raise SystemExit(str(exc)) from exc
    task = task.model_copy(update={"max_attempts": args.max_attempts})

    models = ModelRegistry()
    cache = None if args.no_cache else DiskCache(str(LLM_CACHE_DIR))
    models.register_ladder([LM(model=m, temperature=0.0, cache=cache, max_tokens=max_tokens_for(m, s.get("max_tokens"))) for m in s["models"]])
    tracer = ProgressTracer(str(root))
    agents: dict[str, object] = {}

    def runner(name: str):
        def run(t):
            if name not in agents:
                agents[name] = make_agent(name, CPPProject(root_dir=str(root)), models, tracer)
            agent = agents[name]
            result = agent.run(t, cache=not args.no_cache)
            usage = (getattr(agent, "last_usage", None) or {}).get("total", {})
            run.tokens = {k: int(v) for k, v in usage.items() if isinstance(v, (int, float))}
            return result
        run.tokens = {}
        return run

    current_agent = args.agent
    session = SteerSession(root, task, runner(current_agent), agent=current_agent, iterations=args.iterations, goal=args.goal)
    print(f"Steering {root} (stage {args.stage}, {'metric ' + str(session.metric['stderr']) if session.metric else 'wall time'}), "
          f"agent {current_agent}, model {' -> '.join(s['models'])}.\nJudging the program as it is ...")
    show_verdict(session.start(), "start", bool(session.metric))
    if session.current and session.current.report:
        print("  report:\n    " + "\n    ".join(session.current.report.splitlines()[-12:]))
    print("Type a direction, or /help.")

    def run_idea(direction: str) -> None:
        run = runner(current_agent)
        print(f"idea #{len(session.entries) + 1}: {current_agent} is working on it ...")
        entry = session.try_idea(direction, agent=current_agent, run_agent=run)
        entry.tokens = run.tokens
        show_entry(entry, session)
        keep = session.recommend(entry)
        if not args.auto_decide and entry.program != entry.started_from:
            keep = ask(f"keep idea #{entry.number}? (proposed: {'keep' if keep else 'revert'})", keep)
        session.decide(entry, keep)
        print(f"  -> {'kept' if keep else 'reverted'}; now {fmt(session.current.value if session.current else None)} ms")

    while True:
        try:
            line = input("\nsteer> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        cmd, _, rest = line.partition(" ")
        try:
            if cmd in ("/quit", "/exit", "/q"):
                break
            elif cmd == "/help":
                print(__doc__.split("At the prompt:")[1].split("After each idea")[0])
            elif cmd == "/auto":
                for _ in range(int(rest or 1)):
                    run_idea("")
            elif cmd == "/agent":
                if rest not in AGENTS:
                    print(f"agents: {', '.join(AGENTS)}")
                else:
                    current_agent = rest
                    print(f"agent: {current_agent}")
            elif cmd == "/measure":
                session.current = session.judge()
                show_verdict(session.current, "now", bool(session.metric))
            elif cmd == "/report":
                print((session.current.report if session.current else "") or "(no report)")
            elif cmd == "/profile":
                print(session.profile() or "(perf is not available)")
            elif cmd == "/history":
                print(session.history_markdown())
            elif cmd == "/goto":
                print("done" if session.goto(int(rest)) else "no such correct program")
                show_verdict(session.current, "now", bool(session.metric))
            elif cmd in ("/keep", "/revert"):
                if not session.entries:
                    print("no idea yet")
                else:
                    e = session.entries[-1]
                    if cmd == "/keep" and e.after and e.after.correct:
                        session.goto(e.number)
                        e.kept = True
                    elif cmd == "/revert":
                        session.goto(0 if e.number == 1 else max((x.number for x in session.entries if x.kept and x.number < e.number), default=0))
                        e.kept = False
                    session._write()
                    show_verdict(session.current, "now", bool(session.metric))
            elif cmd == "/diff":
                e = session.entries[int(rest) - 1] if rest else (session.entries[-1] if session.entries else None)
                show_diff(session, e) if e else print("no idea yet")
            elif cmd.startswith("/"):
                print("unknown command; /help lists them")
            else:
                run_idea(line)
        except Exception as exc:  # one bad command does not end the session
            print(f"error: {type(exc).__name__}: {exc}")
    print(session.history_markdown())
    print(f"Session log: {session.dir / (session.session_id + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
