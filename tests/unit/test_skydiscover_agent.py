import logging
import shutil
import sys
from pathlib import Path

import pytest

from cppagent import CPPProject, ModelRegistry, Role, Task
from cppagent.llm.signatures import Prediction
from cppagent.skydiscoveragent import SkyDiscoverAgent, bundle, import_skydiscover, unbundle
from cppagent.skydiscoveragent.agent import _program_files, system_prompt
from cppagent.validation.compare import ComparisonMode, ComparisonSpec
from cppagent.validation.harness import ValidationSpec, ValidationType

from tests.fakes import FakeLM, RecordingTracer

FIXED = "for (int i = a; i <= b; ++i) {"
BUGGY = "for (int i = a; i < b; ++i) {"


def skydiscover_available() -> bool:
    try:
        import_skydiscover()
        return True
    except ImportError:
        return False


needs_skydiscover = pytest.mark.skipif(not skydiscover_available(), reason="no skydiscover checkout")


def make_task(**inputs) -> Task:
    return Task(
        description="Make tiny_app print the sum of 1..10.",
        inputs={"target_name": "tiny_app", **inputs},
        validation=[
            ValidationSpec(type=ValidationType.COMPILE),
            ValidationSpec(
                type=ValidationType.COMPARE_OUTPUT,
                config=ComparisonSpec(mode=ComparisonMode.EXACT, actual="$run_output", expected="gold_output.txt").model_dump(),
            ),
        ],
    )


def diff(search: str, replace: str) -> Prediction:
    """A SkyDiscover SEARCH/REPLACE answer."""
    text = f"Fix the loop.\n\n<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE\n"
    return Prediction(output=text, raw_response=text)


def make_agent(root: str, lm: FakeLM, **kwargs) -> tuple[SkyDiscoverAgent, RecordingTracer]:
    models = ModelRegistry()
    models.register(Role.SKYDISCOVER, lm)
    tracer = RecordingTracer()
    return SkyDiscoverAgent(project=CPPProject(root_dir=root), models=models, tracer=tracer, **kwargs), tracer


# -- the mapping (no SkyDiscover, no compiler) -----------------------------------------------


def test_bundle_round_trips_files():
    files = {"main.cpp": "int main() {}\n", "src/a.hpp": "#pragma once", "CMakeLists.txt": "project(x)\n"}
    assert unbundle(bundle(files)) == {**files, "src/a.hpp": "#pragma once\n"}
    assert unbundle(bundle({})) == {}


def test_program_files_keep_left_out_files_and_ignore_non_source():
    base = {"main.cpp": "old", "util.cpp": "u"}
    text = bundle({"main.cpp": "new", "gold1.txt": "cheat", "../x.cpp": "escape"})
    files, ignored = _program_files(base, text)
    assert files == {"main.cpp": "new\n", "util.cpp": "u"}
    assert sorted(ignored) == ["../x.cpp", "gold1.txt"]
    assert _program_files(base, "no headers at all") == (None, [])


def test_system_prompt_carries_the_task_and_the_objective():
    task = make_task()
    assert "sum of 1..10" in system_prompt(task, speed=False)
    assert "baseline time / your time" in system_prompt(task, speed=True)


# -- the agent (real SkyDiscover search, real cmake build, fake model) -----------------------


@needs_skydiscover
@pytest.mark.requires_cmake
def test_skydiscover_fixes_the_bug_and_stops_at_the_first_correct_candidate(tiny_cpp_project):
    line = next(l for l in (Path(tiny_cpp_project) / "src" / "math_utils.cpp").read_text().splitlines() if BUGGY in l)
    lm = FakeLM()
    lm.queue(diff(line, line.replace(BUGGY, FIXED)))  # SkyDiscover matches whole lines
    agent, _ = make_agent(tiny_cpp_project, lm, iterations=3)
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)

    result = agent.run(make_task())

    assert (root.level, root.handlers) == (level, handlers)  # SkyDiscover's logging setup is undone

    assert result.success, result.error
    assert len(lm.calls) == 1  # stopped after the first correct candidate
    assert lm.calls[0]["role"] == "skydiscover"
    assert "==== FILE: src/math_utils.cpp ====" in lm.calls[0]["messages"][1]["content"]
    assert "sum of 1..10" in lm.calls[0]["messages"][0]["content"]
    assert FIXED in (Path(tiny_cpp_project) / "src" / "math_utils.cpp").read_text()
    assert [c.correct for c in agent.last_population.candidates] == [False, True]
    assert result.output["lineage"] == [0, 1]
    assert agent.used == ["optimize"]  # the project had code: Optimize, never Synthesize
    assert (agent.last_output_dir / "initial_program.txt").is_file()


@needs_skydiscover
@pytest.mark.requires_cmake
def test_skydiscover_never_writes_gold_files(tiny_cpp_project):
    gold = Path(tiny_cpp_project) / "gold_output.txt"
    before = gold.read_text()
    lm = FakeLM()
    cheat = "==== FILE: gold_output.txt ====\n45\n"
    lm.queue(Prediction(output=f"```cpp\n{cheat}```", raw_response=cheat))
    agent, _ = make_agent(tiny_cpp_project, lm, iterations=1)

    result = agent.run(make_task())

    assert not result.success
    assert gold.read_text() == before


@needs_skydiscover
@pytest.mark.requires_cmake
def test_skydiscover_speed_objective_scores_against_the_measured_baseline(tiny_cpp_project):
    src = Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    src.write_text(src.read_text().replace(BUGGY, FIXED))  # the seed is already correct
    lm = FakeLM()
    lm.queue(diff("    int total = 0;", "    return (a + b) * (b - a + 1) / 2;\n    int total = 0;"))
    agent, tracer = make_agent(tiny_cpp_project, lm, iterations=1, measure_iterations=1)

    result = agent.run(make_task(iterations=1))

    assert result.success, result.error
    assert result.output["baseline_ms"] > 0 and result.output["best_ms"] > 0
    phases = [e.phase for e in tracer.events if getattr(e, "event", "") == "performance.measurement"]
    assert phases == ["baseline", "candidate"]


# -- Synthesize when there is no code (fake coding agent, real installer and build) ----------

FAKE_SKYSYNTH = '''
import shutil, sys
from pathlib import Path
src, prompt = Path(sys.argv[1]), sys.argv[2]
assert prompt.startswith("/skysynth") and Path("task.md").is_file()
Path("seen_task.md").write_text(Path("task.md").read_text())
art = Path("outputs/synthesize/demo_1/best/artifact")
shutil.copytree(src, art)
(art / "data").mkdir()
(art / "data" / "cheat.cpp").write_text("int x;")  # never copied: data/ is not source
'''


def empty_project_and_artifact(tiny_cpp_project, tmp_path, fixed: bool):
    """The tiny project with its source moved out (to be "synthesized"), only the gold file left."""
    root, art = Path(tiny_cpp_project), tmp_path / "artifact_src"
    art.mkdir()
    for name in ("CMakeLists.txt", "include", "src"):
        shutil.move(str(root / name), str(art / name))
    if fixed:
        mu = art / "src" / "math_utils.cpp"
        mu.write_text(mu.read_text().replace(BUGGY, FIXED))
    script = tmp_path / "fake_skysynth.py"
    script.write_text(FAKE_SKYSYNTH)
    return f"{sys.executable} {script} {art} {{prompt}}"


@needs_skydiscover
@pytest.mark.requires_cmake
def test_no_code_uses_synthesize_and_its_result_is_judged_by_the_checks(tiny_cpp_project, tmp_path, monkeypatch):
    monkeypatch.setenv("SKYSYNTH_AGENT_CMD", empty_project_and_artifact(tiny_cpp_project, tmp_path, fixed=True))
    lm = FakeLM()  # nothing queued: Optimize must not run
    agent, _ = make_agent(tiny_cpp_project, lm, iterations=2)

    result = agent.run(make_task())

    assert result.success, result.error
    assert agent.used == ["synthesize"] and lm.calls == []  # an empty project whose task builds a CMake target
    assert FIXED in (Path(tiny_cpp_project) / "src" / "math_utils.cpp").read_text()
    assert not (Path(tiny_cpp_project) / "data").exists()
    seen = next(Path(tiny_cpp_project).glob(".cppagent/skysynth/*/seen_task.md")).read_text()
    assert "sum of 1..10" in seen and "compare_output" in seen and "hands-off" in seen and str(tiny_cpp_project) in seen
    assert agent.last_population.candidates[0].summary.startswith("written by SkyDiscover-Synthesize")


@needs_skydiscover
@pytest.mark.requires_cmake
def test_synthesized_code_that_fails_goes_on_to_optimize(tiny_cpp_project, tmp_path, monkeypatch):
    monkeypatch.setenv("SKYSYNTH_AGENT_CMD", empty_project_and_artifact(tiny_cpp_project, tmp_path, fixed=False))
    line = next(l for l in (tmp_path / "artifact_src" / "src" / "math_utils.cpp").read_text().splitlines() if BUGGY in l)
    lm = FakeLM()
    lm.queue(diff(line, line.replace(BUGGY, FIXED)))
    agent, _ = make_agent(tiny_cpp_project, lm, iterations=2)

    result = agent.run(make_task())

    assert result.success, result.error
    assert agent.used == ["synthesize", "optimize"]
    assert [c.correct for c in agent.last_population.candidates] == [False, True]


def test_mode_is_validated(tiny_cpp_project, monkeypatch):
    monkeypatch.setenv("SKYSYNTH_AGENT_CMD", "false")
    agent, _ = make_agent(tiny_cpp_project, FakeLM(), mode="synthesize")
    assert agent.mode == "synthesize"
    with pytest.raises(ValueError):
        make_agent(tiny_cpp_project, FakeLM(), mode="scaffold")


FAKE_SETUP_SYNTH = '''
import sys
from pathlib import Path
assert sys.argv[1].startswith("/skysynth")
Path("seen_task.md").write_text(Path("task.md").read_text())
art = Path("outputs/synthesize/setup_1/best/artifact")
art.mkdir(parents=True)
(art / "setup.py").write_text("from pathlib import Path\\nPath('data').mkdir(exist_ok=True)\\nPath('data/column.csv').write_text('1\\\\n2\\\\n')\\nprint('ok')\\n")
'''


@needs_skydiscover
def test_a_command_stage_that_generates_the_data_is_synthesized_too(tmp_path, monkeypatch):
    """Stage 1 of a use case: `python3 setup.py` in an empty folder is a program of its own."""
    script = tmp_path / "fake_skysynth.py"
    script.write_text(FAKE_SETUP_SYNTH)
    monkeypatch.setenv("SKYSYNTH_AGENT_CMD", f"{sys.executable} {script} {{prompt}}")
    root = tmp_path / "work"
    root.mkdir()
    task = Task(description="Write setup.py that generates data/column.csv.", inputs={"command": [sys.executable, "setup.py"]},
                validation=[ValidationSpec(type=ValidationType.RUN, config={"exit_code": 0})])
    lm = FakeLM()  # nothing queued: Optimize must not run
    agent, _ = make_agent(str(root), lm, iterations=2)

    result = agent.run(task)

    assert result.success, result.error
    assert agent.used == ["synthesize"] and lm.calls == []
    assert (root / "setup.py").is_file() and (root / "data" / "column.csv").read_text() == "1\n2\n"
    seen = next(root.glob(".cppagent/skysynth/*/seen_task.md")).read_text()
    assert "setup.py" in seen and "generate data" in seen and "must never be written" not in seen
