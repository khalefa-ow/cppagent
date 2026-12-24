from cppagent.validation.compare import ComparisonMode, ComparisonSpec, compare
from cppagent.validation.performance import PerformanceResult, clearly_faster, evaluate_performance, noise_margin
from cppagent.validation.harness import ValidationSpec, ValidationType


def _spec(mode: ComparisonMode, **kwargs) -> ComparisonSpec:
    return ComparisonSpec(mode=mode, actual="$run_output", expected="gold", **kwargs)


def test_exact_match_and_mismatch():
    assert compare(_spec(ComparisonMode.EXACT), "55\n", "55\n").passed
    assert not compare(_spec(ComparisonMode.EXACT), "45\n", "55\n").passed


def test_numeric_within_and_outside_tolerance():
    spec = _spec(ComparisonMode.FLOAT_TOLERANCE, tolerance=0.01)
    assert compare(spec, "3.14159", "3.14160").passed
    assert not compare(spec, "3.1", "3.2").passed


def test_numeric_exact_requires_zero_diff_by_default():
    spec = _spec(ComparisonMode.NUMERIC)
    assert compare(spec, "42", "42").passed
    assert not compare(spec, "42", "43").passed


def test_row_count():
    spec = _spec(ComparisonMode.ROW_COUNT)
    assert compare(spec, "a\nb\nc\n", "1\n2\n3\n").passed
    assert not compare(spec, "a\nb\n", "1\n2\n3\n").passed


def test_table_ordered_mismatch_on_order():
    spec = _spec(ComparisonMode.TABLE)
    actual = "1,alice\n2,bob\n"
    expected = "2,bob\n1,alice\n"
    assert not compare(spec, actual, expected).passed
    assert compare(spec, actual, actual).passed


def test_unordered_table_same_rows_different_order_passes():
    spec = _spec(ComparisonMode.UNORDERED_TABLE)
    actual = "1,alice\n2,bob\n"
    expected = "2,bob\n1,alice\n"
    assert compare(spec, actual, expected).passed


def test_json_key_order_insensitive():
    spec = _spec(ComparisonMode.JSON)
    actual = '{"a": 1, "b": 2}'
    expected = '{"b": 2, "a": 1}'
    assert compare(spec, actual, expected).passed
    assert not compare(spec, actual, '{"a": 1, "b": 3}').passed


def test_csv_mode():
    spec = _spec(ComparisonMode.CSV)
    assert compare(spec, "a,b\n1,2\n", "a,b\n1,2\n").passed
    assert not compare(spec, "a,b\n1,2\n", "a,b\n1,3\n").passed


def test_speed_goal_on_wall_time():
    spec = ValidationSpec(type=ValidationType.PERFORMANCE, config={"min_speedup": 2})
    baseline = PerformanceResult(runtime_ms=100, iterations=3)
    assert evaluate_performance(spec, PerformanceResult(runtime_ms=40, iterations=3), baseline).passed
    assert not evaluate_performance(spec, PerformanceResult(runtime_ms=80, iterations=3), baseline).passed
    assert not evaluate_performance(spec, PerformanceResult(runtime_ms=40, iterations=3), baseline=None).passed


def test_speed_goal_on_a_stderr_metric_ignores_wall_time():
    metric = {"stderr": r"compute total ([\d.]+) ms"}
    spec = ValidationSpec(type=ValidationType.PERFORMANCE, config={"min_speedup": 5, "metric": metric})
    baseline = PerformanceResult(runtime_ms=2000, iterations=3, metric_value=1000)
    fast_compute = PerformanceResult(runtime_ms=1900, iterations=3, metric_value=150)  # io dominates the wall time
    outcome = evaluate_performance(spec, fast_compute, baseline)
    assert outcome.passed and "6.67x" in outcome.detail


def test_speed_goal_fails_when_the_metric_line_is_missing():
    metric = {"stderr": r"compute total ([\d.]+) ms"}
    spec = ValidationSpec(type=ValidationType.PERFORMANCE, config={"min_speedup": 2, "metric": metric})
    missing = PerformanceResult(runtime_ms=10, iterations=3, metric_error="the program did not print a number matching ...")
    outcome = evaluate_performance(spec, missing, PerformanceResult(runtime_ms=100, iterations=3, metric_value=50))
    assert not outcome.passed and "did not print" in outcome.detail


def test_a_performance_check_without_a_goal_is_malformed():
    spec = ValidationSpec(type=ValidationType.PERFORMANCE, config={"target_ms": 100})
    assert not evaluate_performance(spec, PerformanceResult(runtime_ms=1, iterations=1)).passed


def test_noise_margin():
    steady = PerformanceResult(runtime_ms=100, iterations=3, samples_ms=[100, 101, 100.5])
    noisy = PerformanceResult(runtime_ms=100, iterations=3, samples_ms=[100, 120, 110])
    assert noise_margin(steady) == 0.03 and abs(noise_margin(noisy) - 0.4) < 1e-9
    assert clearly_faster(90, 100) and not clearly_faster(98, 100) and clearly_faster(50, None) and not clearly_faster(None, 100)


def test_a_no_slower_goal_tolerates_noise():
    spec = ValidationSpec(type=ValidationType.PERFORMANCE, config={"min_speedup": 1})
    baseline = PerformanceResult(runtime_ms=100, iterations=3)
    assert evaluate_performance(spec, PerformanceResult(runtime_ms=102, iterations=3), baseline).passed
    assert not evaluate_performance(spec, PerformanceResult(runtime_ms=110, iterations=3), baseline).passed
