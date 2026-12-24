"""Stage files and configs (cppagent/taskspec.py): front matter, sections, placeholders, cases."""

import json
from pathlib import Path

import pytest

from cppagent import taskspec
from cppagent.task import Task
from cppagent.taskspec import ConfigError, carried_cases, clip_for_repair, load_config, make_task, merge_stage, resolve_stage
from cppagent.validation.harness import ValidationType


def stage(**overrides):
    base = {key: None for key in taskspec.STAGE_KEYS} | {"args": [], "compare": "exact", "max_attempts": 3, "workdir": "agent"}
    return base | {"task": "t", "target": "fl_query"} | overrides


def write_config(tmp_path: Path, config: dict, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    path = tmp_path / "task.json"
    path.write_text(json.dumps({"output_dir": "work", **config}))
    return path


def stages_of(path: Path) -> list[dict]:
    config = load_config(path)
    defaults = {key: config.get(key, taskspec.DEFAULTS.get(key)) for key in taskspec.STAGE_KEYS}
    return [resolve_stage(merge_stage(defaults, s), i) for i, s in enumerate(config["stages"], 1)]


def test_front_matter_overrides_the_config_and_is_not_shown_to_the_agent(tmp_path):
    md = "---\nspeedup: 4\nmax_attempts: 6\n---\nMake it fast.\n"
    path = write_config(tmp_path, {"target": "app", "stages": [{"task_file": "s1.md", "max_attempts": 2}]}, {"s1.md": md})
    (s,) = stages_of(path)
    assert s["speedup"] == 4 and s["max_attempts"] == 6 and s["task"] == "Make it fast.\n"
    task = make_task(s)
    assert "speedup" not in task.description.split("How this is checked")[0] and "---" not in task.description


def test_unknown_front_matter_key_is_an_error(tmp_path):
    path = write_config(tmp_path, {"target": "app", "stages": [{"task_file": "s1.md"}]}, {"s1.md": "---\nspeed: 4\n---\nx\n"})
    with pytest.raises(ConfigError, match="unknown key.*speed"):
        stages_of(path)


def test_a_file_without_front_matter_or_headings_gives_the_same_task_as_before(tmp_path):
    path = write_config(tmp_path, {"target": "app", "args": ["q.txt"], "expected": "55",
                                   "stages": [{"task_file": "s1.md"}]}, {"s1.md": "Fix sum_range.\n"})
    (s,) = stages_of(path)
    task = make_task(s)
    assert task.description.startswith("Fix sum_range.") and "sections" not in task.metadata
    assert [v.type for v in task.validation] == [ValidationType.COMPILE, ValidationType.COMPARE_OUTPUT]
    assert task.inputs == {"target_name": "app", "args": ["q.txt"]}
    assert "`app q.txt` is run in the project folder; its stdout must match `55` (exact)" in task.description


def test_sections_are_kept_and_hints_are_clipped_first():
    text = "## Goal\nDo X.\n## Constraints\nNever Y.\n## Hints\n" + "hint " * 400 + "\n## Done\nZ works.\n"
    task = make_task(stage(task=text))
    assert set(task.metadata["sections"]) == {"goal", "constraints", "hints", "done"}
    clipped = clip_for_repair(task, 600)
    assert "Never Y." in clipped and "Z works." in clipped and "[hints shortened]" in clipped
    assert len(clipped) < len(task.description)
    plain = Task(description="a" * 1000)
    assert clip_for_repair(plain, 100).endswith("[truncated]") and clip_for_repair(Task(description="short"), 100) == "short"


def test_placeholders_are_filled_and_unknown_ones_rejected(tmp_path):
    cases = {"small": {"args": ["data/column.csv", "q1.txt"], "expected": "gold1.txt"}}
    s = stage(task="Rows: {setup_args.rows}. Data in {data_dir}. Run `{case.small.command}`. All: {setup_args}. Code {0,4,2}.",
              cases=cases, check=["small"])
    dirs = {"output_dir": str(tmp_path), "agent_dir": str(tmp_path / "a"), "data_dir": "/data"}
    task = make_task(resolve_stage(s, 1), dirs=dirs, setup_args={"rows": 300})
    assert "Rows: 300. Data in /data. Run `fl_query data/column.csv q1.txt`." in task.description
    assert 'All: {"rows": 300}' in task.description and "Code {0,4,2}." in task.description
    with pytest.raises(ConfigError, match="setup_args has no key 'cols'"):
        make_task(resolve_stage(stage(task="{setup_args.cols}"), 1), setup_args={"rows": 1})
    with pytest.raises(ConfigError, match="no case named 'big'"):
        make_task(resolve_stage(stage(task="{case.big.command}", cases=cases, check=["small"]), 1))


def test_cases_become_one_check_each_and_the_timed_case_gives_the_program_args():
    cases = {"small": {"args": ["s.csv"], "expected": "g1.txt"},
             "big": {"args": ["b.csv"], "expected": "g2.txt", "timeout": 600}}
    s = resolve_stage(stage(cases=cases, check=["small", "big"], time="big", speedup=5,
                            metric={"stderr": r"compute total ([\d.]+) ms"}), 1)
    task = make_task(s)
    compares = [v.config for v in task.validation if v.type == ValidationType.COMPARE_OUTPUT]
    assert [(c["case"], c["args"], c["expected"]) for c in compares] == [("small", ["s.csv"], "g1.txt"), ("big", ["b.csv"], "g2.txt")]
    assert task.inputs["args"] == ["b.csv"] and task.inputs["timeout"] == 600 and task.inputs["iterations"] == 3
    assert task.inputs["metric"] == {"stderr": r"compute total ([\d.]+) ms"}
    perf = task.validation[-1]
    assert perf.type == ValidationType.PERFORMANCE and perf.config["min_speedup"] == 5.0 and "metric" in perf.config
    assert "Case `big`: `fl_query b.csv`" in task.description and "on case `big`" in task.description
    assert "never hard-code a baseline" in task.description


def test_cases_carry_to_later_stages_of_the_same_program():
    cases = {"small": {"args": ["s"], "expected": "g1"}, "tmp": {"args": ["t"], "expected": "g", "carry": False},
             "big": {"args": ["b"], "expected": "g2"}}
    stages = [stage(command=["python3", "setup.py"], target=None), stage(cases=cases, check=["small", "tmp"]),
              stage(cases=cases, check=["big"]), stage(cases=cases, check=["big"], target="other")]
    assert carried_cases(stages, 2) == [] and carried_cases(stages, 3) == ["small"] and carried_cases(stages, 4) == []
    task = make_task(resolve_stage(stages[2], 3), carried=carried_cases(stages, 3))
    assert [v.config["case"] for v in task.validation if v.type == ValidationType.COMPARE_OUTPUT] == ["big", "small"]


@pytest.mark.parametrize("overrides, message", [
    ({"check": ["nope"], "cases": {"a": {"args": []}}}, "unknown case"),
    ({"cases": {"a": {"argz": []}}, "check": ["a"]}, "unknown key"),
    ({"cases": {"a": {"args": []}}, "check": ["a"], "args": ["x"]}, "not both"),
    ({"time": "a"}, "unknown case"),
    ({"metric": {"stderr": "no group"}}, "exactly one group"),
    ({"metric": "cpu"}, "metric must be"),
])
def test_bad_case_and_metric_settings_are_rejected(overrides, message):
    with pytest.raises(ConfigError, match=message):
        resolve_stage(stage(**overrides), 1)


def test_keys_table_lists_every_key():
    table = taskspec.keys_table()
    assert all(f"`{k}`" in table for k in [*taskspec.STAGE_FIELDS, *taskspec.RUN_FIELDS])


def test_stderr_patterns_stay_checked_in_later_stages_of_the_same_target():
    from cppagent.taskspec import carried_stderr

    stages = [stage(command=["python3", "setup.py"], target=None, stderr="data ok"), stage(), stage(stderr="index verified"), stage(speedup=5)]
    stages = [resolve_stage(s, i) for i, s in enumerate(stages, 1)]
    assert stages[2]["stderr"] == ["index verified"]
    assert carried_stderr(stages, 2) == [] and carried_stderr(stages, 4) == ["index verified"]
    task = make_task(stages[3], carried_stderr=carried_stderr(stages, 4))
    (run,) = [v for v in task.validation if v.type == ValidationType.RUN]
    assert run.config == {"exit_code": 0, "stderr": ["index verified"]}
    assert "its stderr must have a line matching `index verified`" in task.description


def test_stage_stderr_applies_to_each_checked_case():
    cases = {"small": {"args": ["s.csv"], "expected": "g1.txt"}, "big": {"args": ["b.csv"], "expected": "g2.txt", "stderr": "rows=\\d+"}}
    task = make_task(resolve_stage(stage(cases=cases, check=["small", "big"], stderr="verified"), 1))
    runs = {v.config["case"]: v.config["stderr"] for v in task.validation if v.type == ValidationType.RUN}
    assert runs == {"small": ["verified"], "big": ["rows=\\d+", "verified"]}


@pytest.mark.parametrize("bad", [5, [""], ["(unclosed"], {"x": 1}])
def test_bad_stderr_patterns_are_rejected(bad):
    with pytest.raises(ConfigError):
        resolve_stage(stage(stderr=bad), 1)
