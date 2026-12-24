"""SkyDiscover-Synthesize (/skysynth) for a project that has no source code yet.

Synthesize is not a library: it is a skill a coding agent runs (spec-builder, planner, coding
agent, evaluator, auditor and critic roles; skydiscover/synthesize/workflow/SKILL.md). So a
run here:

1. makes a work folder <project>/.cppagent/skysynth/<run>_<time>/ (a dot folder: never part
   of the project's source snapshot), wires the skill into it with SkyDiscover's own
   installer (scripts/install.sh --agent claude) and writes task.md there: the cppagent task
   text, how the framework will build, run and check the program, and where it must run;
2. runs the coding agent headless in that folder (default `claude -p "/skysynth ..."
   --permission-mode bypassPermissions`; $SKYSYNTH_AGENT_CMD replaces it, with {prompt} for
   the prompt), hands-off: no questions to the user, the "Quick"-style budget given here,
   ending with `run finish --export-to .`;
3. copies the source files of the delivered result (outputs/synthesize/<slug>_<time>/best/
   artifact/, else the run's synthesis/impl/) into the project root.

The caller then judges the project with the task's own checks, as for every agent.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from cppagent.evolveagent.population import is_source, snapshot

DEFAULT_COMMAND = "claude -p {prompt} --permission-mode bypassPermissions"


def checkout_root() -> Path:
    """The folder holding the `skydiscover` package (a source checkout or site-packages)."""
    import skydiscover

    return Path(skydiscover.__file__).resolve().parents[1]


def task_markdown(description: str, expected_output: str | None, root: str, inputs: dict[str, Any] | None,
                  checks: list[str], iterations: int) -> str:
    """task.md for /skysynth: what to build, and exactly how cppagent will judge it."""
    run = ""
    command = bool(inputs and inputs.get("command"))
    if inputs:
        program = inputs.get("command") or (f"the CMake target `{inputs['target_name']}`" if inputs.get("target_name") else None)
        if isinstance(program, list):
            program = "`" + " ".join(program) + "`"
        args = " ".join(str(a) for a in inputs.get("args") or [])
        if program:
            run = f"It runs {program}" + (f" with the arguments `{args}`" if args else "") + f", with the project folder `{root}` as the current directory."
    return "\n\n".join(filter(None, [
        "# Task\n\n" + description.strip(),
        ("# What success looks like\n\n" + expected_output.strip()) if expected_output else "",
        "# How the result is judged\n\n"
        f"The deliverable is copied into the project folder `{root}` (source files only: C/C++, CMake and Python, at the "
        "same relative paths as in your artifact, so put CMakeLists.txt and the sources at the artifact's top level), "
        "and an outside framework then builds it with CMake (when it is a CMake project) and runs its checks: "
        + (", ".join(checks) or "the task's checks") + ". " + run
        + (" The program's job may be to generate data, query or gold files: then it writes them when the framework "
           "runs it, and the artifact holds only the program (never the generated files, which are checked as written "
           "by that run)." if command else
           " Paths such as ../data/... are relative to that project folder, and the data, gold and query files there "
           "are shared and must never be written, copied into the artifact or hard-coded.")
        + " You may build and test your candidate inside that project folder while you work.",
        "# How to run\n\n"
        "Run hands-off: never ask the user anything. Answer every specification question from this file or with its "
        f"declared default (`decisions <run> answer`). Budget: {iterations} iterations (skip the knowledge-base build). "
        "When the budget is spent, or as soon as the result passes the checks above, write the report and finish with "
        "`python3 -m skydiscover.synthesize.spec.run finish <run> --export-to .`.",
    ])) + "\n"


def synthesize(root: str, task_md: str, *, run_id: str, iterations: int, timeout_s: int,
               log=print) -> list[str]:
    """Runs /skysynth for the project at `root` and copies its result in. Returns the files
    written into the project (empty when the run delivered nothing)."""
    work = Path(root) / ".cppagent" / "skysynth" / f"{run_id}_{time.strftime('%Y%m%d_%H%M%S')}"
    work.mkdir(parents=True, exist_ok=True)
    (work / "task.md").write_text(task_md)
    checkout = checkout_root()
    installer = checkout / "skydiscover" / "synthesize" / "scripts" / "install.sh"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(checkout), env.get("PYTHONPATH")]))
    if installer.is_file():
        done = subprocess.run(["bash", str(installer), "--agent", "claude", str(work)], env=env,
                              capture_output=True, text=True, timeout=300)
        if done.returncode != 0:
            raise RuntimeError(f"skysynth install failed ({done.returncode}): {done.stderr.strip()[-2000:]}")

    prompt = (f"/skysynth Build what task.md in this folder describes (read it first; it is the whole task). "
              f"Hands-off, budget {iterations} iterations, finish with run finish --export-to .")
    template = os.environ.get("SKYSYNTH_AGENT_CMD", DEFAULT_COMMAND)
    command = [part.replace("{prompt}", prompt) if part != "{prompt}" else prompt for part in shlex.split(template)]
    log(f"skysynth: running {shlex.split(template)[0]} in {work} (up to {timeout_s} s)")
    with open(work / "agent.log", "w") as out:
        try:
            done = subprocess.run(command, cwd=work, env=env, stdout=out, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, timeout=timeout_s)
            log(f"skysynth: the coding agent exited with {done.returncode} (log: {work / 'agent.log'})")
        except subprocess.TimeoutExpired:
            log(f"skysynth: the coding agent ran out of time after {timeout_s} s; taking what it delivered so far")
        except FileNotFoundError as exc:
            raise RuntimeError(f"skysynth: cannot start the coding agent ({exc}); set SKYSYNTH_AGENT_CMD") from exc

    artifact = delivered_artifact(work)
    if artifact is None:
        log(f"skysynth: no result found under {work}")
        return []
    files = snapshot(str(artifact))
    written = []
    for rel, text in files.items():
        if is_source(rel):
            target = Path(root) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
            written.append(rel)
    (work / "copied.json").write_text(json.dumps({"artifact": str(artifact), "files": sorted(written)}, indent=1))
    log(f"skysynth: copied {len(written)} file(s) from {artifact}")
    return sorted(written)


def delivered_artifact(work: Path) -> Path | None:
    """The published best artifact (newest), else the newest unfinished run's implementation."""
    published = sorted(work.glob("outputs/synthesize/*/best/artifact"), key=lambda p: p.stat().st_mtime)
    if published:
        return published[-1]
    unfinished = sorted(work.glob(".skydiscover/*/synthesis/impl"), key=lambda p: p.stat().st_mtime)
    return unfinished[-1] if unfinished else None
