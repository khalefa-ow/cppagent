import pytest

from cppagent.llm.signatures import Prediction
from cppagent.modules.generate_code import CodePatchPrediction, handle_generate_code
from cppagent.project.cpp_project import CPPProject
from cppagent.task import Task, TaskType

from tests.fakes import build_test_state, FakeLM

BAD_DIFF = """--- src/math_utils.cpp
+++ src/math_utils.cpp
@@ -3,7 +3,7 @@

 int sum_range(int a, int b) {
     int total = 0;
-    for (int i = a; i < b; ++i) {  // bug: excludes b; should be i <= b for an inclusive range
+    for (int i = a; i < b; ++i) {  /* BROKEN: unterminated comment
         total += i;
     }
     return total;
"""

GOOD_DIFF = """--- src/math_utils.cpp
+++ src/math_utils.cpp
@@ -3,7 +3,7 @@

 int sum_range(int a, int b) {
     int total = 0;
-    for (int i = a; i < b; ++i) {  // bug: excludes b; should be i <= b for an inclusive range
+    for (int i = a; i <= b; ++i) {
         total += i;
     }
     return total;
"""


def _predictions(*diffs: str) -> list[Prediction]:
    return [
        Prediction(output=CodePatchPrediction(file_path="src/math_utils.cpp", strategy="raw_diff", code=d))
        for d in diffs
    ]


@pytest.mark.requires_cmake
def test_stops_at_first_passing_candidate_and_restores_failed_ones(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    coder_lm = FakeLM()
    state = build_test_state(project)
    state.model_registry.register("coder", coder_lm)
    coder_lm.queue(_predictions(BAD_DIFF, GOOD_DIFF))

    task = Task(id="1", description="fix the loop bound", type=TaskType.GENERATE_CODE, metadata={"num_candidates": 2})
    result = handle_generate_code(task, state)

    assert result.success is True
    assert result.output["selected_candidate"] == 1
    assert result.output["candidates_tried"] == 2
    assert "src/math_utils.cpp" in result.artifacts

    content = (
        __import__("pathlib").Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    ).read_text()
    assert "i <= b" in content
    assert "BROKEN" not in content  # the rejected candidate's edit was restored, not left in place


@pytest.mark.requires_cmake
def test_all_candidates_failing_reports_candidates_tried_and_error(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    coder_lm = FakeLM()
    state = build_test_state(project)
    state.model_registry.register("coder", coder_lm)
    coder_lm.queue(_predictions(BAD_DIFF, BAD_DIFF))

    task = Task(id="1", description="fix the loop bound", type=TaskType.GENERATE_CODE, metadata={"num_candidates": 2})
    result = handle_generate_code(task, state)

    assert result.success is False
    assert result.output["candidates_tried"] == 2
    assert "no candidate" in result.error


@pytest.mark.requires_cmake
def test_first_candidate_passing_does_not_try_the_second(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    coder_lm = FakeLM()
    state = build_test_state(project)
    state.model_registry.register("coder", coder_lm)
    coder_lm.queue(_predictions(GOOD_DIFF, BAD_DIFF))

    task = Task(id="1", description="fix the loop bound", type=TaskType.GENERATE_CODE, metadata={"num_candidates": 2})
    result = handle_generate_code(task, state)

    assert result.success is True
    assert result.output["selected_candidate"] == 0
    assert result.output["candidates_tried"] == 1


NEW_PROJECT_CMAKE = """cmake_minimum_required(VERSION 3.10)
project(fresh CXX)
set(CMAKE_CXX_STANDARD 17)
add_executable(fresh_app main.cpp)
"""


def _project_candidate(main_cpp: str) -> Prediction:
    from cppagent.modules.generate_code import FileContent

    return Prediction(
        output=CodePatchPrediction(
            file_path="CMakeLists.txt",
            strategy="write_file",
            code=NEW_PROJECT_CMAKE,
            additional_files=[FileContent(file_path="main.cpp", content=main_cpp)],
        )
    )


@pytest.mark.requires_cmake
def test_multi_file_candidate_creates_project_and_rejected_one_is_fully_removed(tmp_path):
    from pathlib import Path

    project = CPPProject(root_dir=str(tmp_path))
    coder_lm = FakeLM()
    state = build_test_state(project)
    state.model_registry.register("coder", coder_lm)
    coder_lm.queue(
        [
            _project_candidate("int main() { return undefined_symbol; }\n"),
            _project_candidate("int main() { return 0; }\n"),
        ]
    )

    task = Task(id="1", description="create a project", type=TaskType.GENERATE_CODE, metadata={"num_candidates": 2})
    result = handle_generate_code(task, state)

    assert result.success is True
    assert result.output["selected_candidate"] == 1
    assert set(result.artifacts) == {"CMakeLists.txt", "main.cpp"}
    assert "undefined_symbol" not in (Path(tmp_path) / "main.cpp").read_text()
    assert (Path(tmp_path) / "build" / "fresh_app").exists()


COMPILES_ONLY_DIFF = """--- src/math_utils.cpp
+++ src/math_utils.cpp
@@ -3,7 +3,7 @@

 int sum_range(int a, int b) {
     int total = 0;
-    for (int i = a; i < b; ++i) {  // bug: excludes b; should be i <= b for an inclusive range
+    for (int i = a; i < b; ++i) {  // still excludes b
         total += i;
     }
     return total;
"""


def _content(root) -> str:
    return (__import__("pathlib").Path(root) / "src" / "math_utils.cpp").read_text()


@pytest.mark.requires_cmake
def test_full_check_prefers_a_later_candidate_that_fixes_it_over_one_that_only_compiles(tiny_cpp_project):
    from cppagent.modules.generate_code import apply_candidates_and_select

    state = build_test_state(CPPProject(root_dir=tiny_cpp_project))
    task = Task(id="1", description="fix the loop bound", type=TaskType.FIX_CODE)
    check = lambda st: "i <= b" in _content(tiny_cpp_project)  # stands in for the output comparison

    result = apply_candidates_and_select(task, state, _predictions(COMPILES_ONLY_DIFF, GOOD_DIFF), full_check=check)

    assert result.success and result.output["selected_candidate"] == 1
    assert "i <= b" in _content(tiny_cpp_project) and "still excludes b" not in _content(tiny_cpp_project)
    assert result.output["changed_symbols"] == ["sum_range"]


@pytest.mark.requires_cmake
def test_full_check_failing_everywhere_keeps_the_first_candidate_that_compiled(tiny_cpp_project):
    from cppagent.modules.generate_code import apply_candidates_and_select

    state = build_test_state(CPPProject(root_dir=tiny_cpp_project))
    task = Task(id="1", description="fix the loop bound", type=TaskType.FIX_CODE)

    result = apply_candidates_and_select(
        task, state, _predictions(BAD_DIFF, COMPILES_ONLY_DIFF, BAD_DIFF), full_check=lambda st: False
    )

    assert result.success and result.output["selected_candidate"] == 1 and result.output["candidates_tried"] == 3
    assert "still excludes b" in _content(tiny_cpp_project) and "BROKEN" not in _content(tiny_cpp_project)


CONTEXT_ONLY_DIFF = """--- src/math_utils.cpp
+++ src/math_utils.cpp
@@ -3,7 +3,7 @@

 int sum_range(int a, int b) {
     int total = 0;
     for (int i = a; i < b; ++i) {  // bug: excludes b; should be i <= b for an inclusive range
         total += i;
     }
     return total;
"""


@pytest.mark.requires_cmake
def test_a_candidate_that_changes_nothing_is_never_the_fallback(tiny_cpp_project):
    from cppagent.modules.generate_code import apply_candidates_and_select

    state = build_test_state(CPPProject(root_dir=tiny_cpp_project))
    task = Task(id="1", description="fix the loop bound", type=TaskType.FIX_CODE)

    result = apply_candidates_and_select(
        task, state, _predictions(CONTEXT_ONLY_DIFF, COMPILES_ONLY_DIFF), full_check=lambda st: False
    )

    assert result.success and result.output["selected_candidate"] == 1  # the real (if wrong) change, not the empty one
