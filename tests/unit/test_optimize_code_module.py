from pathlib import Path

import pytest

from cppagent.llm.signatures import Prediction
from cppagent.modules.generate_code import CodePatchPrediction
from cppagent.modules.optimize_code import handle_optimize_code
from cppagent.project.cpp_project import CPPProject
from cppagent.task import Task, TaskType
from cppagent.result import TaskResult
from cppagent.validation.compare import ComparisonMode, ComparisonSpec
from cppagent.validation.harness import ValidationSpec, ValidationType, validate_task_result

from tests.fakes import RecordingTracer, build_test_state, FakeLM

GOLD = ValidationSpec(type=ValidationType.COMPARE_OUTPUT,
                      config=ComparisonSpec(mode=ComparisonMode.EXACT, actual="$run_output", expected="gold_output.txt").model_dump())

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


@pytest.mark.requires_cmake
def test_optimize_code_measures_baseline_and_current_and_reports_performance(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    project.validate(clean=True)  # ensure build/tiny_app exists before baseline measurement

    optimizer_lm = FakeLM()
    tracer = RecordingTracer()
    state = build_test_state(project, tracer=tracer)
    state.model_registry.register("optimizer", optimizer_lm)
    optimizer_lm.queue(
        [Prediction(output=CodePatchPrediction(file_path="src/math_utils.cpp", strategy="raw_diff", code=GOOD_DIFF))]
    )

    task = Task(
        id="1",
        description="Fix the bug and keep it fast",
        type=TaskType.OPTIMIZE_CODE,
        inputs={"target_name": "tiny_app"},
        validation=[GOLD],
        metadata={"num_candidates": 1},
    )
    result = handle_optimize_code(task, state)

    assert result.success is True
    assert "baseline" in result.output
    assert "performance" in result.output
    assert result.output["performance"]["iterations"] >= 1

    perf_events = [e for e in tracer.events if e.event == "performance.measurement"]
    assert [e.phase for e in perf_events] == ["baseline", "current"]

    content = (Path(tiny_cpp_project) / "src" / "math_utils.cpp").read_text()
    assert "i <= b" in content


@pytest.mark.requires_cmake
def test_optimize_code_selection_gated_by_correctness_not_speed(tiny_cpp_project):
    """A broken (uncompilable) candidate is never selected nor timed: only the correct
    candidate is measured, and that measurement is the result's (no extra run)."""
    project = CPPProject(root_dir=tiny_cpp_project)
    project.validate(clean=True)

    optimizer_lm = FakeLM()
    tracer = RecordingTracer()
    state = build_test_state(project, tracer=tracer)
    state.model_registry.register("optimizer", optimizer_lm)
    optimizer_lm.queue(
        [
            Prediction(output=CodePatchPrediction(file_path="src/math_utils.cpp", strategy="raw_diff", code=BAD_DIFF)),
            Prediction(output=CodePatchPrediction(file_path="src/math_utils.cpp", strategy="raw_diff", code=GOOD_DIFF)),
        ]
    )

    task = Task(
        id="1",
        description="Fix the bug and keep it fast",
        type=TaskType.OPTIMIZE_CODE,
        inputs={"target_name": "tiny_app"},
        validation=[GOLD],
        metadata={"num_candidates": 2},
    )
    result = handle_optimize_code(task, state)

    assert result.success is True
    assert result.output["selected_candidate"] == 1  # the broken candidate (0) was rejected on correctness

    perf_events = [e for e in tracer.events if e.event == "performance.measurement"]
    assert [e.phase for e in perf_events] == ["baseline", "candidate"]  # the broken one is never timed


WRONG_FAST_DIFF = GOOD_DIFF.replace("+    for (int i = a; i <= b; ++i) {", "+    for (int i = a; i < b; ++i) { // fast but still wrong")
VARIANT_DIFF = GOOD_DIFF.replace("+    for (int i = a; i <= b; ++i) {", "+    for (int i = a; i <= b; ++i) { // variant")


@pytest.mark.requires_cmake
def test_optimize_code_keeps_the_fastest_correct_candidate(tiny_cpp_project, monkeypatch):
    """Every correct candidate is timed and the fastest is applied; a candidate that is faster
    but prints the wrong output is never chosen."""
    from cppagent.modules import optimize_code
    from cppagent.validation.performance import PerformanceResult

    source = Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    real_measure = optimize_code._measure

    def fake_measure(task, state, run_inputs, phase):
        if phase == "baseline":
            return real_measure(task, state, run_inputs, phase)
        text = source.read_text()
        ms = 5.0 if "fast but still wrong" in text else 10.0 if "variant" in text else 30.0
        return PerformanceResult(runtime_ms=ms, iterations=1)

    monkeypatch.setattr(optimize_code, "_measure", fake_measure)
    project = CPPProject(root_dir=tiny_cpp_project)
    project.validate(clean=True)
    lm = FakeLM()
    state = build_test_state(project)
    state.model_registry.register("optimizer", lm)
    lm.queue([Prediction(output=CodePatchPrediction(file_path="src/math_utils.cpp", strategy="raw_diff", code=d))
              for d in (GOOD_DIFF, WRONG_FAST_DIFF, VARIANT_DIFF)])
    task = Task(id="1", description="make it fast", type=TaskType.OPTIMIZE_CODE, inputs={"target_name": "tiny_app"},
                validation=[GOLD], metadata={"num_candidates": 3})
    result = handle_optimize_code(task, state)

    assert result.success and result.output["selected_candidate"] == 2
    assert result.output["scores"] == {0: 30.0, 2: 10.0}  # the wrong candidate was not timed
    assert "variant" in source.read_text() and result.output["performance"]["runtime_ms"] == 10.0


def test_performance_validation_skipped_when_correctness_fails(tiny_cpp_project):
    """Regardless of which task produced it, validate_task_result must never evaluate a
    PERFORMANCE spec once a COMPARE_OUTPUT spec on the same task has already failed."""
    project = CPPProject(root_dir=tiny_cpp_project)
    state = build_test_state(project)

    task = Task(
        id="1",
        description="optimize",
        type=TaskType.OPTIMIZE_CODE,
        validation=[
            ValidationSpec(
                type=ValidationType.COMPARE_OUTPUT,
                config=ComparisonSpec(mode=ComparisonMode.EXACT, actual="wrong", expected="right").model_dump(),
            ),
            ValidationSpec(type=ValidationType.PERFORMANCE, config={"min_speedup": 2}),
        ],
    )
    result = TaskResult(
        task_id="1",
        success=True,
        output={"performance": {"runtime_ms": 10, "iterations": 5}},
    )

    validation_results = validate_task_result(task, result, state)
    by_type = {vr.spec.type: vr for vr in validation_results}

    assert by_type[ValidationType.COMPARE_OUTPUT].passed is False
    assert by_type[ValidationType.PERFORMANCE].passed is False
    assert "skipped" in by_type[ValidationType.PERFORMANCE].detail
