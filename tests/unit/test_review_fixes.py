"""Regression tests for defects found in code review."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

from cppagent import CPPProject, ModelRegistry, Role, Task
from cppagent.evolveagent import EvolveAgent
from cppagent.evolveagent.agent import EditedFile, EvolveEdit
from cppagent.llm.gate import LLMAborted
from cppagent.llm.signatures import Prediction
from cppagent.llm.structured import parse_structured
from cppagent.modules.generate_code import is_no_op_patch
from cppagent.project.build_sources import unbuilt_sources
from cppagent.project.context import CodePieceRef, CollectedContext, with_whole_files
from cppagent.project.patch import _find_block_fuzzy
from cppagent.result import TaskResult, ValidationResult
from cppagent.runtime.agent_base import repair_outcome
from cppagent.skydiscoveragent.agent import _program_files
from cppagent.skydiscoveragent.bundle import bundle
from cppagent.tools.registry import ToolPermissionError
from cppagent.validation.compare import ComparisonMode, ComparisonSpec
from cppagent.validation.harness import ValidationSpec, ValidationType, validate_task_result

from tests.fakes import RecordingTracer, build_test_state

BUGGY = "for (int i = a; i < b; ++i) {"
FIXED = "for (int i = a; i <= b; ++i) {"


class Answer(BaseModel):
    summary: str = ""
    items: list[str] = Field(default_factory=list)


class ScriptedLM:
    """Answers (or raises) from a list, in order, then aborts."""

    model = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)

    def complete(self, messages, **kwargs):
        if not self.replies:
            raise LLMAborted("no more replies")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def edit(files: dict[str, str]) -> Prediction:
    return Prediction(output=EvolveEdit(summary="x", files=[EditedFile(path=p, content=c) for p, c in files.items()]))


def checked_task(**fields) -> Task:
    return Task(
        description="Make tiny_app print the sum of 1..10.",
        inputs={"target_name": "tiny_app"},
        validation=[
            ValidationSpec(type=ValidationType.COMPILE),
            ValidationSpec(
                type=ValidationType.COMPARE_OUTPUT,
                config=ComparisonSpec(mode=ComparisonMode.EXACT, actual="$run_output", expected="gold_output.txt").model_dump(),
            ),
        ],
        **fields,
    )


def evolve_agent(root: str, lm) -> EvolveAgent:
    models = ModelRegistry()
    models.register(Role.EVOLVE, lm)
    return EvolveAgent(project=CPPProject(root_dir=root), models=models, tracer=RecordingTracer(), objective="correct")


# -- structured output -------------------------------------------------------------------------


def test_broken_outer_object_is_repaired_rather_than_replaced_by_a_nested_one():
    text = '{"summary": "std::vector<int> v{}; \\d", "items": ["a"]}'
    assert parse_structured(text, Answer) == Answer(summary="std::vector<int> v{}; \\d", items=["a"])


def test_unrepairable_answer_is_an_error_not_an_empty_object():
    with pytest.raises(ValueError):  # json.JSONDecodeError is a ValueError
        parse_structured('{"summary": "v{}" oops, "items": [', Answer)


def test_object_after_prose_with_a_brace_is_still_found():
    assert parse_structured('Use {x} like so: {"summary": "s"}', Answer).summary == "s"


# -- build_sources -----------------------------------------------------------------------------


@pytest.mark.parametrize("var", ["PROJECT_SOURCE_DIR", "CMAKE_SOURCE_DIR", "CMAKE_CURRENT_SOURCE_DIR"])
def test_sources_named_through_a_variable_are_built(tmp_path, var):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.cpp").write_text("int main(){}")
    (tmp_path / "src" / "old.cpp").write_text("")
    (tmp_path / "CMakeLists.txt").write_text(f"add_executable(app ${{{var}}}/src/main.cpp)")
    assert unbuilt_sources(tmp_path) == {"src/old.cpp"}


# -- whole-file context ------------------------------------------------------------------------


def test_over_budget_keeps_fragments_of_files_not_shown_whole(tmp_path):
    (tmp_path / "main.cpp").write_text("int main(){}\n")
    (tmp_path / "index.cpp").write_text("x" * 500)
    (tmp_path / "CMakeLists.txt").write_text("add_executable(app main.cpp index.cpp)")
    piece = CodePieceRef(name="lookup", kind="function", source_text="int lookup();", source_file="index.cpp")

    out = with_whole_files(CollectedContext(code_pieces=[piece]), SimpleNamespace(root_dir=str(tmp_path)), max_chars=100, extra_files=["main.cpp"])

    assert [p.name for p in out.code_pieces] == ["lookup", "main.cpp"]


# -- no-op patches and fuzzy hunks -------------------------------------------------------------


def _raw_diff(*lines: str):
    return SimpleNamespace(strategy="raw_diff", additional_files=[], code="\n".join(lines))


def test_pointer_assignment_is_a_real_change():
    assert not is_no_op_patch(_raw_diff("-*out = a;", "+*out = b;"))


def test_block_comment_lines_are_still_no_ops():
    assert is_no_op_patch(_raw_diff("+/* note", "+ * more words", "+ */", "+#include <map>"))


def test_insertion_does_not_anchor_on_an_unrelated_line():
    ops = [(" ", "}"), (" ", ""), (" ", "int foo() {"), ("+", "  log();")]
    assert _find_block_fuzzy(["}", "", "int bar() {", "  return 1;"], ops) is None


def test_insertion_tolerates_a_miscopied_context_line():
    ops = [(" ", "}"), (" ", ""), (" ", "int compute(int a) {"), ("+", "  log();")]
    assert _find_block_fuzzy(["}", "", "int compute(int a){", "  return 1;"], ops) == 0


# -- repair history ----------------------------------------------------------------------------


def _failed(output) -> TaskResult:
    spec = ValidationSpec(type=ValidationType.COMPILE)
    return TaskResult(task_id="1", success=False, output=output,
                      validation_results=[ValidationResult(spec=spec, passed=False, detail="boom")])


def test_agent_without_change_records_is_not_told_it_changed_nothing():
    text = repair_outcome(2, _failed(None), _failed({"best_candidate": 3}))
    assert "changed no code" not in text and "NOT there" not in text
    assert "stayed EXACTLY the same" in text


def test_handler_that_records_no_changes_still_says_so():
    assert "changed no code" in repair_outcome(2, _failed(None), _failed({"changed_symbols": []}))


# -- SkyDiscover bundle ------------------------------------------------------------------------


def test_seed_without_final_newline_round_trips():
    files = {"a.cpp": "int a;", "b.cpp": "int b;\n"}
    assert _program_files(files, bundle(files))[0] == files


# -- EvolveAgent -------------------------------------------------------------------------------


@pytest.mark.requires_cmake
def test_abort_leaves_the_best_candidate_not_the_last(tiny_cpp_project):
    source = Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    original = source.read_text()
    agent = evolve_agent(str(tiny_cpp_project), ScriptedLM([edit({"src/math_utils.cpp": "this does not compile"})]))

    with pytest.raises(LLMAborted):
        agent.run(checked_task())

    assert source.read_text() == original  # the seed compiles, so it beats the broken candidate


@pytest.mark.requires_cmake
def test_provider_error_costs_one_iteration_only(tiny_cpp_project):
    source = Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    fixed = source.read_text().replace(BUGGY, FIXED)
    agent = evolve_agent(str(tiny_cpp_project), ScriptedLM([RuntimeError("503"), edit({"src/math_utils.cpp": fixed})]))

    assert agent.run(checked_task()).success


@pytest.mark.requires_cmake
def test_candidates_need_the_apply_patch_permission(tiny_cpp_project):
    source = Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    original = source.read_text()
    agent = evolve_agent(str(tiny_cpp_project), ScriptedLM([edit({"src/math_utils.cpp": original.replace(BUGGY, FIXED)})]))

    with pytest.raises(ToolPermissionError):
        agent.run(checked_task(allowed_tools=["compile", "run"]))

    assert source.read_text() == original


# -- naive run time ----------------------------------------------------------------------------


@pytest.mark.requires_cmake
def test_only_a_correct_program_sets_the_naive_run_time(tiny_cpp_project):
    state = build_test_state(CPPProject(root_dir=str(tiny_cpp_project)))
    task = checked_task()
    state.task_registry.setdefault(task.id, task)

    assert not all(v.passed for v in validate_task_result(task, TaskResult(task_id=task.id, success=True), state))
    assert state.naive_seconds == {}

    source = Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    source.write_text(source.read_text().replace(BUGGY, FIXED))
    assert all(v.passed for v in validate_task_result(task, TaskResult(task_id=task.id, success=True), state))
    assert len(state.naive_seconds) == 1
