from pathlib import Path

import pytest

from cppagent import CPPProject, ModelRegistry, Role, Task
from cppagent.evolveagent import EvolveAgent
from cppagent.evolveagent.agent import EditedFile, EvolveEdit
from cppagent.evolveagent.population import Candidate, Population, snapshot, write_program
from cppagent.llm.signatures import Prediction
from cppagent.validation.compare import ComparisonMode, ComparisonSpec
from cppagent.validation.harness import ValidationSpec, ValidationType

from tests.fakes import FakeLM, RecordingTracer

FIXED = "for (int i = a; i <= b; ++i) {"
BUGGY = "for (int i = a; i < b; ++i) {"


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


def answer(summary: str, files: dict[str, str]) -> Prediction:
    edit = EvolveEdit(summary=summary, files=[EditedFile(path=p, content=c) for p, c in files.items()])
    return Prediction(output=edit)


def make_agent(root: str, lm: FakeLM, **kwargs) -> tuple[EvolveAgent, RecordingTracer]:
    models = ModelRegistry()
    models.register(Role.EVOLVE, lm)
    tracer = RecordingTracer()
    return EvolveAgent(project=CPPProject(root_dir=root), models=models, tracer=tracer, **kwargs), tracer


def math_utils(root: str, loop: str) -> str:
    return (Path(root) / "src" / "math_utils.cpp").read_text().replace(BUGGY, loop)


# -- population (no compiler) ----------------------------------------------------------------


def test_snapshot_keeps_source_only_and_skips_data_and_other_agents(tmp_path):
    (tmp_path / "main.cpp").write_text("int main(){}")
    (tmp_path / "CMakeLists.txt").write_text("project(x)")
    (tmp_path / "gold1.txt").write_text("Q1: 1")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "column.csv").write_text("v\n1\n")
    (tmp_path / "data" / "gen.py").write_text("print(1)")
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "x.cpp").write_text("")
    other = tmp_path / "recursive"  # another agent's folder under a shared output_dir
    (other / ".cppagent").mkdir(parents=True)
    (other / "main.cpp").write_text("int main(){return 1;}")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.hpp").write_text("#pragma once")

    assert sorted(snapshot(str(tmp_path))) == ["CMakeLists.txt", "main.cpp", "src/a.hpp"]


def test_write_program_only_touches_source_and_removes_dropped_files(tmp_path):
    (tmp_path / "gold.txt").write_text("keep")
    write_program(str(tmp_path), {"a.cpp": "1", "b.cpp": "2"}, {})
    touched = write_program(str(tmp_path), {"a.cpp": "1"}, {"a.cpp": "1", "b.cpp": "2"})
    assert touched == ["b.cpp"]
    assert not (tmp_path / "b.cpp").exists()
    assert (tmp_path / "gold.txt").read_text() == "keep"


def test_sample_prefers_correct_and_faster():
    pop = Population(seed=1)
    pop.add(Candidate(id=0, parent_id=None, files={"a": "0"}, iteration=0, correct=False, checks_passed=1))
    pop.add(Candidate(id=1, parent_id=0, files={"a": "1"}, iteration=1, correct=True, runtime_ms=50.0))
    pop.add(Candidate(id=2, parent_id=1, files={"a": "2"}, iteration=2, correct=True, runtime_ms=20.0))
    assert pop.best().id == 2
    parent, context = pop.sample(exploit=1.0)
    assert parent.id == 2 and [c.id for c in context] == [1, 0]


# -- the agent (real cmake build, fake model) -------------------------------------------------


@pytest.mark.requires_cmake
def test_fixes_the_bug_and_stops_at_the_first_correct_candidate(tiny_cpp_project):
    lm = FakeLM()
    lm.queue(answer("make the range inclusive", {"src/math_utils.cpp": math_utils(tiny_cpp_project, FIXED)}))
    agent, _ = make_agent(tiny_cpp_project, lm, iterations=5)

    result = agent.run(make_task())

    assert result.success
    assert len(lm.calls) == 1  # correctness objective: no search past the first passing candidate
    assert FIXED in (Path(tiny_cpp_project) / "src" / "math_utils.cpp").read_text()
    assert result.output["lineage"] == [0, 1]
    assert [c.correct for c in agent.last_population.candidates] == [False, True]


@pytest.mark.requires_cmake
def test_a_failed_candidate_feeds_its_errors_into_the_next_prompt(tiny_cpp_project):
    lm = FakeLM()
    lm.queue(answer("broken", {"src/math_utils.cpp": "int sum_range(int a, int b) { return a + ; }"}))
    lm.queue(answer("fix", {"src/math_utils.cpp": math_utils(tiny_cpp_project, FIXED)}))
    agent, _ = make_agent(tiny_cpp_project, lm, iterations=5, exploit=1.0)

    result = agent.run(make_task())

    assert result.success
    second_prompt = lm.calls[1]["messages"][1]["content"]
    assert "compare_output" in second_prompt or "compile" in second_prompt
    assert "candidate 1: broken" in second_prompt  # what was tried from that parent


@pytest.mark.requires_cmake
def test_files_outside_the_source_are_never_written(tiny_cpp_project):
    gold = Path(tiny_cpp_project) / "gold_output.txt"
    before = gold.read_text()
    lm = FakeLM()
    lm.queue(answer("cheat", {"gold_output.txt": "45\n", "data/x.cpp": "int x;"}))
    lm.queue(Prediction(output=EvolveEdit(summary="escape", files=[EditedFile(path="../evil.cpp", content="")])))
    agent, _ = make_agent(tiny_cpp_project, lm, iterations=2)

    result = agent.run(make_task())

    assert not result.success
    assert gold.read_text() == before
    assert not (Path(tiny_cpp_project) / "data").exists()
    assert not (Path(tiny_cpp_project).parent / "evil.cpp").exists()
    assert len(agent.last_population.candidates) == 1  # neither answer became a candidate


@pytest.mark.requires_cmake
def test_speed_objective_measures_the_baseline_itself(tiny_cpp_project):
    src = Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    src.write_text(src.read_text().replace(BUGGY, FIXED))  # the seed is already correct
    lm = FakeLM()
    lm.queue(answer("closed form", {"src/math_utils.cpp": src.read_text().replace(
        "    int total = 0;", "    return (a + b) * (b - a + 1) / 2;\n    int total = 0;")}))
    agent, tracer = make_agent(tiny_cpp_project, lm, iterations=1, measure_iterations=1)

    result = agent.run(make_task(iterations=1))  # inputs.iterations: run_task's marker of a performance stage

    assert result.success
    assert result.output["baseline_ms"] > 0 and result.output["best_ms"] > 0
    phases = [e.phase for e in tracer.events if getattr(e, "event", "") == "performance.measurement"]
    assert phases == ["baseline", "candidate"]
