"""Task files and configs: the contract between a use case's markdown and the code.

A use case is a JSON config (run-wide settings and the list of stages) and one markdown file
per stage. The markdown says what the program must do; everything that is run, compared or
measured is a key, and the text the agent is shown about it ("How this is checked") is
written here from those keys, so the prose never repeats a command line, a path or a number
the harness reads. docs/task-markdown.md is the manual; `run_task.py --keys` prints the key
table from STAGE_FIELDS below, which is the one place a key is described.

A stage file may start with a `---` YAML block holding any stage key (it overrides the same
key in the config) and may be split into the sections in SECTIONS. Its body may use the
placeholders {output_dir}, {agent_dir}, {data_dir}, {setup_args}, {setup_args.<key>} and
{case.<name>.command|args|expected}.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from cppagent.task import Task
from cppagent.validation.compare import ComparisonMode, ComparisonSpec
from cppagent.validation.harness import ValidationSpec, ValidationType, looks_like_path, missing_file_note


class ConfigError(ValueError):
    """A config or stage file that cannot be used; the message names the file and the key."""


STAGE_FIELDS: dict[str, str] = {
    "task": "what to do, in plain English (or task_file: a markdown file holding it)",
    "task_file": "a markdown file holding the task; may start with a --- YAML block of stage keys, which override the config",
    "target": "the CMake executable target to build, run and check; without it only the build is checked",
    "command": "a program that is not a CMake target, run instead of `target` with args appended, e.g. [\"python3\", \"setup.py\"]; nothing is built",
    "workdir": "where a stage works: \"agent\" (default, <output_dir>/<agent>/) or \"output_dir\" (shared by every agent)",
    "args": "command-line arguments of the program (list); a relative path naming a file in data_dir or output_dir is passed as an absolute path",
    "expected": "expected stdout: a file (looked up like args) or the literal text; without it the output is not compared",
    "compare": "comparison mode: exact (default), numeric, float_tolerance, json, csv, table, unordered_table, row_count",
    "tolerance": "for numeric / float_tolerance",
    "exit_code": "the exit code the program must finish with; the program is then run even without `expected`",
    "outputs": "files (relative to the stage's workdir) the program must leave behind; list every file a later stage reads",
    "stderr": "regexes (a list, or one) that must each match a line of the program's stderr on every run this stage checks, e.g. the summary line of a self-check; the program must also exit 0; they stay checked in later stages on the same target",
    "cases": "named runs of the program: {name: {args, expected, compare, tolerance, exit_code, stderr, timeout, carry}}; set at the top level, a stage may add or replace some",
    "check": "the cases this stage checks (list of names); each must print its expected output",
    "time": "the case the speed goal is measured on (default: the first of `check`)",
    "speedup": "the goal of an optimize stage: the measured metric must be at least this many times better than before the stage",
    "metric": "what is timed: \"wall\" (default: wall time of the whole program) or {\"stderr\": \"<regex with one group>\"}, a number in ms the program prints on stderr",
    "iterations": "timed runs per measurement, after one untimed warm-up run (default 3 for a speed stage); the fastest counts",
    "expected_output": "a sentence on what success looks like, shown to the agent as it is (optional: the checks are described from the keys)",
    "max_attempts": "first try plus fix rounds (default 3)",
    "allowed_tools": "restrict the registry tools the agent may use (list)",
    "timeout": "seconds one run of the program may take (default 30)",
    "timeout_ratio": "once the program has run, a run may take this many times as long as that first run (at least 5 s)",
    "optional": "true: the stage runs only with --optional; if it fails, its code changes are rolled back",
}
"""Every stage key and what it does: the source of --keys, the config error messages and the manual's table."""

RUN_FIELDS: dict[str, str] = {
    "output_dir": "where the agents work (required): each agent gets its own folder <output_dir>/<agent>/",
    "data_dir": "a directory holding data, gold and query files shared by every agent",
    "stages": "the list of stages, run one after another in the same folder",
    "seed": "a directory whose files are copied into each agent's folder first (files already there are kept)",
    "setup": "a Python file defining setup(root, stage, **setup_args), called before every stage",
    "setup_args": "keyword arguments for setup; shown to the agent through {setup_args} or {setup_args.<key>}",
    "agent": "recursive (default), rlm, dspy, tool, evolve, skydiscover, or all",
    "model": "LiteLLM model string, or a list tried in turn: the first try uses the first, each fix round the next",
    "max_tokens": "output-token cap of every model call: a number, \"auto\" (default) or null",
}
"""Keys that only the config's top level (or a flag) may set."""

DEFAULTS: dict[str, Any] = {
    "target": None, "args": [], "expected": None, "compare": "exact", "tolerance": None, "expected_output": None,
    "agent": "recursive", "model": "deepseek/deepseek-chat", "max_attempts": 3, "allowed_tools": None,
    "timeout": None, "timeout_ratio": None, "iterations": None, "exit_code": None,
    "command": None, "workdir": "agent", "max_tokens": "auto", "outputs": None, "speedup": None,
    "cases": None, "check": None, "time": None, "metric": None, "stderr": None,
}
STAGE_KEYS = set(STAGE_FIELDS)
KEYS = {*RUN_FIELDS, *STAGE_FIELDS, *DEFAULTS}
WORKDIRS = ("agent", "output_dir")
PLACEHOLDERS = ("output_dir", "agent_dir", "data_dir")
CASE_KEYS = {"args", "expected", "compare", "tolerance", "exit_code", "stderr", "timeout", "carry"}
SPEED_ITERATIONS = 3

SECTIONS = ("goal", "interface", "constraints", "hints", "done")
"""`## <Name>` headings a stage file may use. A repair keeps every section whole except hints,
which is clipped first when the task is too long. Text before the first heading is the goal."""

CHECKED_HEADING = "How this is checked (written by the agent from the task's settings)"


# -- reading stage files --------------------------------------------------------------------------


def split_front_matter(text: str, source: str = "") -> tuple[dict[str, Any], str]:
    """(the stage keys of a leading --- YAML block, the rest of the text)."""
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines(keepends=True)
    end = next((i for i, line in enumerate(lines[1:], 1) if line.strip() == "---"), None)
    if end is None or lines[0].strip() != "---":
        return {}, text
    try:
        import yaml

        data = yaml.safe_load("".join(lines[1:end])) or {}
    except Exception as exc:  # yaml.YAMLError, or yaml missing
        raise ConfigError(f"{source}: the --- block at the top is not valid YAML ({type(exc).__name__}: {exc})") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{source}: the --- block at the top must hold `key: value` lines")
    unknown = set(data) - (STAGE_KEYS - {"task", "task_file"})
    if unknown:
        raise ConfigError(f"{source}: unknown key(s) {', '.join(sorted(unknown))} in the --- block; known: {', '.join(sorted(STAGE_KEYS - {'task', 'task_file'}))}")
    return data, "".join(lines[end + 1:]).lstrip("\n")


_HEADING = re.compile(r"^##\s+(\w+)\s*$")


def split_sections(body: str) -> dict[str, str]:
    """The text of each SECTIONS heading (text before the first one is the goal). A file
    without those headings is all goal. Other headings stay part of the section they are in."""
    sections: dict[str, list[str]] = {}
    current = "goal"
    for line in body.splitlines(keepends=True):
        match = _HEADING.match(line.strip())
        if match and match.group(1).lower() in SECTIONS:
            current = match.group(1).lower()
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(line)
    return {name: "".join(text).strip() for name, text in sections.items() if "".join(text).strip()}


_PLACEHOLDER = re.compile(r"\{(output_dir|agent_dir|data_dir|setup_args(?:\.\w+)?|case\.[^{}\s]*)\}")


def placeholder_problems(text: str, setup_args: dict[str, Any] | None, cases: dict[str, Any] | None) -> list[str]:
    """The placeholders in `text` that cannot be filled (an unknown setup_args key or case)."""
    problems = []
    for match in _PLACEHOLDER.finditer(text):
        name = match.group(1)
        if name.startswith("setup_args."):
            key = name.split(".", 1)[1]
            if key not in (setup_args or {}):
                problems.append(f"{{{name}}}: setup_args has no key {key!r} (it has {', '.join(sorted(setup_args or {})) or 'none'})")
        elif name.startswith("case."):
            parts = name.split(".")
            if len(parts) != 3 or parts[2] not in ("command", "args", "expected"):
                problems.append(f"{{{name}}}: use {{case.<name>.command}}, {{case.<name>.args}} or {{case.<name>.expected}}")
            elif parts[1] not in (cases or {}):
                problems.append(f"{{{name}}}: no case named {parts[1]!r} (cases: {', '.join(sorted(cases or {})) or 'none'})")
    return problems


def fill_text(text: str, stage: dict[str, Any], dirs: dict[str, str | None] | None, setup_args: dict[str, Any] | None,
              shared: list[Path] | None) -> str:
    """`text` with its placeholders filled. A directory placeholder without a directory stays as it is."""
    def value(match: re.Match) -> str:
        name = match.group(1)
        if name in PLACEHOLDERS:
            return (dirs or {}).get(name) or match.group(0)
        if name == "setup_args":
            return json.dumps(setup_args or {})
        if name.startswith("setup_args."):
            return str((setup_args or {}).get(name.split(".", 1)[1], match.group(0)))
        _, case, part = name.split(".")
        spec = case_runs(stage, dirs, shared).get(case)
        if spec is None:
            return match.group(0)
        if part == "command":
            return " ".join([program_label(stage), *map(str, spec["args"])])
        return " ".join(map(str, spec["args"])) if part == "args" else str(spec.get("expected") or "")
    return _PLACEHOLDER.sub(value, text)


# -- reading the config ---------------------------------------------------------------------------


def load_config(path: Path | None) -> dict[str, Any]:
    """The config file's settings, with paths resolved against the file and every stage file's
    front matter merged into its stage."""
    if path is None:
        return {}
    try:
        config = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{path}: cannot be read ({type(exc).__name__}: {exc})") from exc
    if unknown := set(config) - KEYS:
        raise ConfigError(f"{path}: unknown key(s) {', '.join(sorted(unknown))}; known: {', '.join(sorted(KEYS))}")
    for key in ("output_dir", "data_dir", "task_file", "seed", "setup"):
        if config.get(key):
            config[key] = str((path.parent / config[key]).resolve())
    for i, stage in enumerate(config.get("stages", []), 1):
        if unknown := set(stage) - STAGE_KEYS:
            raise ConfigError(f"{path}: stage {i}: unknown key(s) {', '.join(sorted(unknown))}; known: {', '.join(sorted(STAGE_KEYS))}")
        if stage.get("task_file"):
            stage["task_file"] = str((path.parent / stage["task_file"]).resolve())
    return config


def read_task_file(stage: dict[str, Any]) -> dict[str, Any]:
    """`stage` with its task_file read: the text becomes `task`, and the file's front matter
    overrides the stage's keys (the file is the contract; the config only lists the stages)."""
    if not stage.get("task_file"):
        return stage
    path = Path(stage["task_file"])
    try:
        text = path.read_text()
    except OSError as exc:
        raise ConfigError(f"task_file {path} cannot be read ({type(exc).__name__}: {exc})") from exc
    front, body = split_front_matter(text, str(path))
    merged = {**stage, **front, "task": body}
    if "cases" in front:
        merged["cases"] = {**(stage.get("cases") or {}), **(front.get("cases") or {})}
    return merged


def merge_stage(defaults: dict[str, Any], stage: dict[str, Any]) -> dict[str, Any]:
    """A stage's own settings over the top-level ones; a stage's task replaces an inherited
    task_file, and a stage's cases add to (or replace some of) the top-level cases."""
    merged = {**defaults, **stage}
    if "task" in stage and "task_file" not in stage:
        merged["task_file"] = None
    if stage.get("cases") is not None:
        merged["cases"] = {**(defaults.get("cases") or {}), **stage["cases"]}
    return read_task_file(merged)


def resolve_stage(stage: dict[str, Any], number: int) -> dict[str, Any]:
    """One stage's settings with the task text read and the combinations checked."""
    stage = read_task_file(stage)
    where = f"Stage {number}"
    if not (stage.get("task") or "").strip():
        raise ConfigError(f"{where}: a task is required (--task, --task-file, or \"task\"/\"task_file\" in the config).")
    stage["workdir"] = stage.get("workdir") or "agent"
    if stage["workdir"] not in WORKDIRS:
        raise ConfigError(f"{where}: workdir must be one of {', '.join(WORKDIRS)}, not {stage.get('workdir')!r}.")
    if stage.get("command") is not None:
        if isinstance(stage["command"], str):
            stage["command"] = stage["command"].split()
        if not stage["command"] or not all(isinstance(c, str) for c in stage["command"]):
            raise ConfigError(f"{where}: command must be a non-empty list of strings, e.g. [\"python3\", \"setup.py\"].")
    runs = stage.get("target") or stage.get("command")
    _resolve_cases(stage, where, runs)
    if stage.get("expected") and not runs:
        raise ConfigError(f"{where}: expected output needs a target or command to run.")
    outputs = stage.get("outputs")
    if outputs is not None:
        if not isinstance(outputs, list) or not all(isinstance(o, str) and o.strip() for o in outputs):
            raise ConfigError(f"{where}: outputs must be a list of file paths, e.g. [\"q1.txt\", \"gold1.txt\"].")
        if outputs and not runs:
            raise ConfigError(f"{where}: outputs needs a target or command to run.")
    if stage.get("speedup") is not None:
        speedup = stage["speedup"]
        if isinstance(speedup, bool) or not isinstance(speedup, (int, float)) or speedup <= 0:
            raise ConfigError(f"{where}: speedup must be a positive number, e.g. 5, not {speedup!r}.")
        if not stage.get("target") or stage.get("command"):
            raise ConfigError(f"{where}: speedup needs a CMake target to time (not a command).")
    _resolve_metric(stage, where)
    stage["stderr"] = _patterns(stage.get("stderr"), where)
    if stage["stderr"] and not runs:
        raise ConfigError(f"{where}: stderr needs a target or command to run.")
    if stage.get("exit_code") is not None:
        if not runs:
            raise ConfigError(f"{where}: exit_code needs a target or command to run.")
        if isinstance(stage["exit_code"], bool) or not isinstance(stage["exit_code"], int):
            raise ConfigError(f"{where}: exit_code must be an integer, not {stage['exit_code']!r}.")
    return stage


def _resolve_cases(stage: dict[str, Any], where: str, runs: Any) -> None:
    cases = stage.get("cases") or {}
    if not isinstance(cases, dict):
        raise ConfigError(f"{where}: cases must be an object {{name: {{args, expected, ...}}}}.")
    for name, case in cases.items():
        if not isinstance(case, dict):
            raise ConfigError(f"{where}: case {name!r} must be an object with args, expected, ...")
        if unknown := set(case) - CASE_KEYS:
            raise ConfigError(f"{where}: case {name!r}: unknown key(s) {', '.join(sorted(unknown))}; known: {', '.join(sorted(CASE_KEYS))}")
        if not isinstance(case.get("args", []), list):
            raise ConfigError(f"{where}: case {name!r}: args must be a list.")
        if case.get("stderr") is not None:
            case["stderr"] = _patterns(case["stderr"], f"{where}: case {name!r}")
    check = stage.get("check")
    if isinstance(check, str):
        check = stage["check"] = [check]
    if check is not None:
        if not isinstance(check, list) or not all(isinstance(c, str) for c in check):
            raise ConfigError(f"{where}: check must be a list of case names.")
        if missing := [c for c in check if c not in cases]:
            raise ConfigError(f"{where}: check names unknown case(s) {', '.join(missing)}; cases: {', '.join(sorted(cases)) or 'none'}.")
        if check and not runs:
            raise ConfigError(f"{where}: check needs a target or command to run.")
        if check and (stage.get("expected") or stage.get("args")):
            raise ConfigError(f"{where}: give either check (named cases) or args/expected, not both.")
    if stage.get("time") is not None:
        if stage["time"] not in cases:
            raise ConfigError(f"{where}: time names unknown case {stage['time']!r}; cases: {', '.join(sorted(cases)) or 'none'}.")


def _patterns(value: Any, where: str) -> list[str] | None:
    """`stderr` as a list of valid regexes (one string is a list of one), None when unset."""
    if value is None:
        return None
    patterns = [value] if isinstance(value, str) else value
    if not isinstance(patterns, list) or not all(isinstance(p, str) and p.strip() for p in patterns):
        raise ConfigError(f"{where}: stderr must be a regex or a list of regexes, not {value!r}.")
    for pattern in patterns:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ConfigError(f"{where}: stderr regex {pattern!r} is invalid ({exc}).") from exc
    return patterns


def _resolve_metric(stage: dict[str, Any], where: str) -> None:
    metric = stage.get("metric")
    if metric in (None, "wall"):
        stage["metric"] = None
        return
    if not isinstance(metric, dict) or set(metric) != {"stderr"} or not isinstance(metric["stderr"], str):
        raise ConfigError(f"{where}: metric must be \"wall\" or {{\"stderr\": \"<regex with one group>\"}}, not {metric!r}.")
    try:
        groups = re.compile(metric["stderr"]).groups
    except re.error as exc:
        raise ConfigError(f"{where}: metric regex {metric['stderr']!r} is invalid ({exc}).") from exc
    if groups != 1:
        raise ConfigError(f"{where}: metric regex must have exactly one group (the number), it has {groups}.")
    if not stage.get("target") or stage.get("command"):
        raise ConfigError(f"{where}: metric needs a CMake target to time (not a command).")


# -- building the Task ----------------------------------------------------------------------------


def locate(value: Any, shared: list[Path]) -> Any:
    """`value` as an absolute path when it is a relative path to a file or folder in one of the
    `shared` directories (data_dir, then output_dir; the first match wins), else unchanged: an
    absolute path, a flag, literal text, or a file in the agent's own folder, where the harness
    and the program run. Shared files come first so that they stay independent of the agent."""
    if not isinstance(value, str) or not value.strip() or "\n" in value:
        return value
    try:
        if Path(value).is_absolute():
            return value
        for directory in shared:
            candidate = directory / value
            if candidate.exists():
                return str(candidate.resolve())
    except (OSError, ValueError):  # literal text that is no valid path
        pass
    return value


def fill(value: Any, dirs: dict[str, str | None]) -> Any:
    """`value` with {output_dir}, {agent_dir} and {data_dir} replaced by those paths. Other
    braces are left alone, so literal text with braces stays as it is."""
    if not isinstance(value, str):
        return value
    for name in PLACEHOLDERS:
        token = "{" + name + "}"
        if token in value:
            if not dirs.get(name):
                raise ConfigError(f"{token} is used in {value!r}, but no {name} is set.")
            value = value.replace(token, dirs[name])
    return value


def _paths(value: Any, dirs: dict[str, str | None] | None, shared: list[Path] | None) -> Any:
    value = fill(value, dirs) if dirs else value
    return locate(value, shared) if shared else value


def program_label(stage: dict[str, Any]) -> str:
    return " ".join(stage["command"]) if stage.get("command") else (stage.get("target") or "the program")


def case_runs(stage: dict[str, Any], dirs: dict[str, str | None] | None = None, shared: list[Path] | None = None,
              carried: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """The cases this stage checks, in order (its `check`, then the `carried` ones), each with
    its paths filled and settings defaulted from the stage."""
    cases = stage.get("cases") or {}
    names = list(dict.fromkeys([*(stage.get("check") or []), *(c for c in carried or [] if c in cases)]))
    runs = {}
    for name in names:
        case = cases[name]
        runs[name] = {
            "args": [_paths(a, dirs, shared) for a in case.get("args") or []],
            "expected": _paths(case.get("expected"), dirs, shared),
            "compare": case.get("compare") or stage.get("compare") or "exact",
            "tolerance": case.get("tolerance", stage.get("tolerance")),
            "exit_code": case.get("exit_code"),
            "stderr": list(dict.fromkeys([*(case.get("stderr") or []), *(stage.get("stderr") or [])])),
            "timeout": case.get("timeout"),
        }
    return runs


def carried_cases(stages: list[dict[str, Any]], number: int) -> list[str]:
    """The cases earlier stages checked (on the same program) that stay checked in stage
    `number`: every case not marked `carry: false`."""
    current = stages[number - 1]
    if current.get("command") or not current.get("target"):
        return []
    found: list[str] = []
    for earlier in stages[: number - 1]:
        if earlier.get("command") or earlier.get("target") != current.get("target"):
            continue
        cases = earlier.get("cases") or {}
        found += [c for c in earlier.get("check") or [] if (cases.get(c) or {}).get("carry", True) is not False]
    return list(dict.fromkeys(found))


def carried_stderr(stages: list[dict[str, Any]], number: int) -> list[str]:
    """The `stderr` patterns of earlier stages on the same program that stay checked in stage
    `number` (a self-check a stage asked for must survive the stages that optimize its code)."""
    current = stages[number - 1]
    if current.get("command") or not current.get("target"):
        return []
    found: list[str] = []
    for earlier in stages[: number - 1]:
        if not earlier.get("command") and earlier.get("target") == current.get("target"):
            found += _patterns(earlier.get("stderr"), "stderr") or []
    return list(dict.fromkeys(found))


def output_checks(
    expected: str | None, mode: ComparisonMode = ComparisonMode.EXACT, tolerance: float | None = None,
    exit_code: int | None = None, build: bool = True, outputs: list[str] | None = None, speedup: float | None = None,
    cases: dict[str, dict[str, Any]] | None = None, metric: dict[str, Any] | None = None, stderr: list[str] | None = None,
) -> list[ValidationSpec]:
    """The build check (unless not `build`: a program run as a command has nothing to build),
    plus (with `expected`: a project file or literal text) a comparison of the program's stdout
    with it, plus one comparison per named case (its own args), plus (with `exit_code`) a check
    that the program exits with that code and, with `outputs`, leaves those files behind;
    `outputs` or `stderr` (regexes its stderr must match; a case has its own) alone imply exit
    code 0. With `speedup`, the goal of an optimize stage: the
    program must be that many times better than before the stage (checked last, and only for a
    correct program), on `metric` (wall time when None)."""
    checks = [ValidationSpec(type=ValidationType.COMPILE)] if build else []
    if expected is not None:
        spec = ComparisonSpec(mode=mode, actual="$run_output", expected=expected, tolerance=tolerance)
        checks.append(ValidationSpec(type=ValidationType.COMPARE_OUTPUT, config=spec.model_dump()))
    for name, case in (cases or {}).items():
        config = {"case": name, "args": [str(a) for a in case["args"]]}
        if case.get("timeout"):
            config["timeout"] = case["timeout"]
        if case.get("expected") is not None:
            spec = ComparisonSpec(mode=ComparisonMode(case["compare"]), actual="$run_output", expected=case["expected"], tolerance=case.get("tolerance"))
            checks.append(ValidationSpec(type=ValidationType.COMPARE_OUTPUT, config={**spec.model_dump(), **config}))
        if case.get("exit_code") is not None or case.get("stderr"):
            run = {**config, "exit_code": int(case.get("exit_code") or 0)}
            if case.get("stderr"):
                run["stderr"] = list(case["stderr"])
            checks.append(ValidationSpec(type=ValidationType.RUN, config=run))
    if exit_code is not None or outputs or (stderr and not cases):
        config: dict = {"exit_code": int(exit_code or 0)}
        if outputs:
            config["outputs"] = [str(o) for o in outputs]
        if stderr and not cases:
            config["stderr"] = list(stderr)
        checks.append(ValidationSpec(type=ValidationType.RUN, config=config))
    if speedup is not None:
        config = {"min_speedup": float(speedup)}
        if metric:
            config["metric"] = metric
        checks.append(ValidationSpec(type=ValidationType.PERFORMANCE, config=config))
    return checks


def describe_checks(stage: dict[str, Any], inputs: dict[str, Any], runs: dict[str, dict[str, Any]], expected: Any,
                    timed_case: str | None) -> str:
    """The "How this is checked" text, from the settings alone."""
    label = program_label(stage)
    lines: list[str] = []
    if not stage.get("command"):
        lines.append(f"- The project is configured and built with CMake (target `{stage.get('target')}`)." if stage.get("target")
                     else "- The project is configured and built with CMake.")
    for name, case in runs.items():
        command = " ".join([label, *map(str, case["args"])])
        what = []
        if case.get("expected") is not None:
            what.append(f"its stdout must match {_expected_text(case['expected'])} ({case['compare']})")
        if case.get("exit_code") is not None or case.get("stderr"):
            what.append(f"it must exit with code {int(case.get('exit_code') or 0)}")
        if case.get("stderr"):
            what.append(_stderr_text(case["stderr"]))
        lines.append(f"- Case `{name}`: `{command}` is run in the project folder; " + ("; ".join(what) or "it must run") + ".")
    if not runs and (stage.get("target") or stage.get("command")) and (expected is not None or stage.get("exit_code") is not None or stage.get("outputs") or stage.get("stderr")):
        command = " ".join([label, *map(str, inputs.get("args") or [])])
        what = []
        if expected is not None:
            what.append(f"its stdout must match {_expected_text(expected)} ({stage.get('compare') or 'exact'})")
        if stage.get("exit_code") is not None or stage.get("outputs") or stage.get("stderr"):
            what.append(f"it must exit with code {int(stage.get('exit_code') or 0)}")
        if stage.get("outputs"):
            what.append("and leave " + ", ".join(f"`{o}`" for o in stage["outputs"]) + " behind")
        if stage.get("stderr"):
            what.append(_stderr_text(stage["stderr"]))
        lines.append(f"- `{command}` is run in the project folder; " + "; ".join(what) + ".")
    if stage.get("speedup") is not None:
        metric = stage.get("metric")
        what = (f"the number the program prints on stderr matching `{metric['stderr']}` (in ms; print it on every run)"
                if metric else "the wall time of the whole program")
        on = f" on case `{timed_case}`" if timed_case else ""
        lines.append(f"- Speed: the agent measures {what}{on} before the stage and after every attempt (one warm-up run, "
                     f"then the fastest of {inputs.get('iterations') or SPEED_ITERATIONS} runs). "
                     + (f"It must be at least {float(stage['speedup']):g} times better than before the stage"
                        if float(stage["speedup"]) > 1 else "It must be no slower than before the stage (within 3% noise)")
                     + "; it is measured for you, so never hard-code a baseline or print a speedup of your own.")
    if len(lines) <= 1 and not stage.get("command"):  # only "it is built": nothing worth saying
        return ""
    if not lines:
        return ""
    if inputs.get("timeout"):
        lines.append(f"- One run may take at most {inputs['timeout']:g} s" + (" (or a multiple of the first run's time once it has run)." if inputs.get("timeout_ratio") else "."))
    return CHECKED_HEADING + ":\n" + "\n".join(lines)


def _stderr_text(patterns: list[str]) -> str:
    return "its stderr must have a line matching " + " and one matching ".join(f"`{p}`" for p in patterns) + " (regex)"


def _expected_text(expected: Any) -> str:
    text = str(expected)
    if looks_like_path(text):
        return f"the file `{Path(text).name}`"
    return f"`{text}`" if "\n" not in text and len(text) < 120 else "the expected text"


def make_task(s: dict[str, Any], shared: list[Path] | None = None, dirs: dict[str, str | None] | None = None,
              setup_args: dict[str, Any] | None = None, stage: int | None = None, carried: list[str] | None = None,
              carried_stderr: list[str] | None = None) -> Task:
    """The stage's Task. Placeholders in `expected`, `args`, `command` and the task text are
    filled from `dirs` (see fill), then paths naming files in a `shared` directory are made
    absolute (see locate). `carried`: cases of earlier stages that stay checked. `stage` (its
    number) is kept in the task's metadata: the program store files every attempt under it.
    `carried_stderr`: stderr patterns of earlier stages that stay checked."""
    if carried_stderr:
        s = {**s, "stderr": list(dict.fromkeys([*(s.get("stderr") or []), *carried_stderr]))}
    command = list(s.get("command") or [])
    expected = _paths(s.get("expected"), dirs, shared)
    args = [_paths(a, dirs, shared) for a in s.get("args") or []]
    if command:
        command = [fill(c, dirs) if dirs else c for c in command]
        command = [command[0], *(locate(c, shared) if shared else c for c in command[1:])]
    runs = case_runs(s, dirs, shared, carried)
    timed_case = None
    if runs:  # the program's own args are those of the case it is timed on
        timed_case = s.get("time") if s.get("time") in runs else next(iter(runs))
        args = list(runs[timed_case]["args"])
    if s.get("time") and s["time"] not in runs:  # timed on a case that is not compared
        timed_case = s["time"]
        args = list(case_runs({**s, "check": [s["time"]]}, dirs, shared)[s["time"]]["args"])
    speed = s.get("speedup") is not None or s.get("metric") or s.get("time")
    checks = output_checks(expected, ComparisonMode(s.get("compare") or "exact"), s.get("tolerance"), s.get("exit_code"),
                           build=not command, outputs=s.get("outputs"), speedup=s.get("speedup"), cases=runs, metric=s.get("metric"),
                           stderr=s.get("stderr"))
    if command:
        inputs: dict[str, Any] = {"command": command, "args": args}
    else:
        inputs = {"target_name": s["target"], "args": args} if s.get("target") else {}
    inputs.update({k: s[k] for k in ("timeout", "timeout_ratio", "iterations") if s.get(k)})
    if runs and timed_case in runs and runs[timed_case].get("timeout"):
        inputs["timeout"] = runs[timed_case]["timeout"]
    if speed and inputs and not inputs.get("command"):
        inputs.setdefault("iterations", SPEED_ITERATIONS)
        if s.get("metric"):
            inputs["metric"] = s["metric"]
    text = s["task"]
    if problems := placeholder_problems(text, setup_args, s.get("cases")):
        raise ConfigError(f"Stage {stage or ''}: " + "; ".join(problems))
    text = fill_text(text, s, dirs, setup_args, shared).strip()
    if setup_args and "setup_args" in text and "{setup_args" not in s["task"]:
        # an older task file names setup_args without a placeholder: show the values
        text += "\n\nsetup_args (from the run's config, which you cannot read): " + json.dumps(setup_args)
    checked = describe_checks(s, inputs, runs, expected, timed_case)
    description = text + (f"\n\n{checked}" if checked else "")
    metadata: dict[str, Any] = {"stage": stage} if stage is not None else {}
    sections = split_sections(text)
    if set(sections) - {"goal"}:
        metadata["sections"] = sections
    return Task(description=description, inputs=inputs, expected_output=s.get("expected_output"), validation=checks,
                allowed_tools=s.get("allowed_tools"), max_attempts=int(s.get("max_attempts") or 3), metadata=metadata)


def missing_expected(task: Task, folder: Path) -> str | None:
    """Why one of the task's expected-output files cannot be read in `folder` (where its program
    runs), or None. A `expected` that names a file nowhere to be found would otherwise be
    compared as literal text: every attempt fails on a diff against the file's name, and the
    agent repairs code that may be right."""
    for spec in task.validation:
        expected = (spec.config or {}).get("expected")
        if spec.type == ValidationType.COMPARE_OUTPUT and looks_like_path(expected) and not (folder / expected).exists():
            return missing_file_note(folder, expected, "the expected-output file")
    return None


def keys_table() -> str:
    """The markdown table of every key (`run_task.py --keys`; the manual holds a copy)."""
    rows = ["| key | where | what it does |", "|-----|-------|--------------|"]
    rows += [f"| `{k}` | stage, file, config | {v} |" for k, v in STAGE_FIELDS.items()]
    rows += [f"| `{k}` | config | {v} |" for k, v in RUN_FIELDS.items()]
    return "\n".join(rows)


def clip_for_repair(task: Task, limit: int) -> str:
    """The task text a repair carries: whole when it fits; else, for a sectioned task, every
    section except the hints is kept whole and the hints are shortened first; else the start."""
    text = task.description
    if len(text) <= limit:
        return text
    hints = (task.metadata.get("sections") or {}).get("hints") if isinstance(task.metadata, dict) else None
    if hints and hints in text:
        keep = max(0, len(hints) - (len(text) - limit))
        short = hints[:keep].rstrip() + ("\n…[hints shortened]" if keep < len(hints) else "")
        return text.replace(hints, short, 1)
    return text[: limit - 15] + "\n…[truncated]"
