from pathlib import Path

import pytest

from cppagent.llm.signatures import Prediction
from cppagent.modules.fix_code import implicated_symbols_from_diagnostics
from cppagent.modules.generate_code import CodePatchPrediction
from cppagent.modules.fix_code import handle_fix_code
from cppagent.project.context import ContextCollector
from cppagent.project.cpp_project import CPPProject
from cppagent.task import Task, TaskType

from tests.fakes import build_test_state, FakeLM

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


def test_structured_file_line_mapping_finds_implicated_symbol(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    state = build_test_state(project)
    diagnostics = f"{tiny_cpp_project}/src/math_utils.cpp:5:5: error: something went wrong"
    implicated = implicated_symbols_from_diagnostics(state, diagnostics)
    assert [i.name for i in implicated] == ["sum_range"]
    assert implicated[0].line == 5


def test_structured_mapping_returns_empty_for_diagnostics_with_no_file_line(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    state = build_test_state(project)
    implicated = implicated_symbols_from_diagnostics(state, "output did not match expected value")
    assert implicated == []


@pytest.mark.requires_cmake
def test_handle_fix_code_uses_structured_mapping_before_llm_fallback(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    repair_lm = FakeLM()
    state = build_test_state(project)
    state.model_registry.register("repair", repair_lm)

    diagnostics = f"{tiny_cpp_project}/src/math_utils.cpp:6:9: error: comparison result unexpected"
    task = Task(
        id="1.1",
        description="Fix the off-by-one bug",
        type=TaskType.FIX_CODE,
        metadata={"diagnostics": diagnostics, "diagnostic_kind": "compare_mismatch", "num_candidates": 1},
    )
    # only ONE item queued: the code-generation call. If the module incorrectly fell back
    # to the LLM FailureAnalyzer first (since structured mapping succeeds, it shouldn't),
    # FakeLM would raise "called with nothing queued" for the analyzer call before ever
    # reaching this one.
    repair_lm.queue(
        [Prediction(output=CodePatchPrediction(file_path="src/math_utils.cpp", strategy="raw_diff", code=GOOD_DIFF))]
    )

    result = handle_fix_code(task, state)

    assert result.success is True
    assert result.output["implicated_symbols"] == ["sum_range"]
    content = (Path(tiny_cpp_project) / "src" / "math_utils.cpp").read_text()
    assert "i <= b" in content


@pytest.mark.requires_cmake
def test_handle_fix_code_falls_back_to_llm_analyzer_when_no_file_line_info(tiny_cpp_project):
    from cppagent.modules.fix_code import FailureAnalysis

    project = CPPProject(root_dir=tiny_cpp_project)
    repair_lm = FakeLM()
    state = build_test_state(project)
    state.model_registry.register("repair", repair_lm)

    task = Task(
        id="1.1",
        description="Fix the mismatch",
        type=TaskType.FIX_CODE,
        metadata={"diagnostics": "output was 45, expected 55", "diagnostic_kind": "compare_mismatch", "num_candidates": 1},
    )
    # analyzer call first, then the code-generation call
    repair_lm.queue(Prediction(output=FailureAnalysis(likely_symbols=["sum_range"], summary="off-by-one")))
    repair_lm.queue(
        [Prediction(output=CodePatchPrediction(file_path="src/math_utils.cpp", strategy="raw_diff", code=GOOD_DIFF))]
    )

    result = handle_fix_code(task, state)

    assert result.success is True
    assert result.output["implicated_symbols"] == ["sum_range"]


def test_implicated_symbol_line_used_for_excerpt_on_large_symbol(tiny_cpp_project):
    math_utils = Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    padding = "\n".join(f"    // padding line {i} to inflate this function's source size" for i in range(150))
    original = math_utils.read_text()
    inflated = original.replace("int total = 0;", f"int total = 0;\n{padding}")
    math_utils.write_text(inflated)

    project = CPPProject(root_dir=tiny_cpp_project)
    piece = project.extract_function("sum_range")
    assert len(piece.signature) + len(piece.body) > 2000  # sanity: padding actually pushed it over the threshold

    # The error is reported at the original bug line (now shifted down by the padding);
    # recompute its new absolute line by searching the inflated file.
    bug_line = next(i + 1 for i, line in enumerate(inflated.splitlines()) if "for (int i = a; i < b" in line)

    task = Task(id="1.1", description="fix", type=TaskType.FIX_CODE, inputs={"symbol_name": "sum_range"})
    state = build_test_state(project)
    context = ContextCollector(project).collect(task, state, implicated_lines={"sum_range": bug_line})

    assert len(context.code_pieces) == 1
    excerpted = context.code_pieces[0].source_text
    assert "excerpt around the reported line" in excerpted
    assert "for (int i = a; i < b" in excerpted
    assert len(excerpted) < len(piece.signature) + len(piece.body)
    assert "padding line 0 " not in excerpted  # far from the bug line, outside the excerpt window
