"""Regression tests: compare_output failures must carry actual/expected content (a diff or
the first mismatch), not just a terse label like "text differs"."""

from cppagent.validation.compare import ComparisonMode, ComparisonSpec, compare


def _spec(mode: ComparisonMode, **kwargs) -> ComparisonSpec:
    return ComparisonSpec(mode=mode, actual="$run_output", expected="gold", **kwargs)


def test_exact_mismatch_detail_includes_diff():
    outcome = compare(_spec(ComparisonMode.EXACT), "45\n", "55\n")
    assert not outcome.passed
    assert "45" in outcome.detail
    assert "55" in outcome.detail
    assert "-" in outcome.detail and "+" in outcome.detail  # unified diff markers
    assert outcome.data["actual"] == "45\n"
    assert outcome.data["expected"] == "55\n"


def test_exact_match_has_no_diff_noise():
    outcome = compare(_spec(ComparisonMode.EXACT), "55", "55")
    assert outcome.passed
    assert outcome.detail == "exact match"
    assert outcome.data == {}


def test_table_mismatch_names_first_differing_row():
    outcome = compare(_spec(ComparisonMode.TABLE), "1,alice\n2,bob\n", "1,alice\n2,carol\n")
    assert not outcome.passed
    assert "row 1" in outcome.detail
    assert "carol" in outcome.detail
    assert "bob" in outcome.detail


def test_table_mismatch_row_count_difference_reported():
    outcome = compare(_spec(ComparisonMode.TABLE), "1,a\n", "1,a\n2,b\n")
    assert not outcome.passed
    assert "row count differs" in outcome.detail


def test_unordered_table_mismatch_reports_missing_and_extra():
    outcome = compare(_spec(ComparisonMode.UNORDERED_TABLE), "1,a\n3,c\n", "1,a\n2,b\n")
    assert not outcome.passed
    assert "missing" in outcome.detail
    assert "unexpected" in outcome.detail


def test_json_mismatch_names_first_differing_key():
    outcome = compare(_spec(ComparisonMode.JSON), '{"a": 1, "b": {"c": 3}}', '{"a": 1, "b": {"c": 4}}')
    assert not outcome.passed
    assert "$.b.c" in outcome.detail
    assert "3" in outcome.detail
    assert "4" in outcome.detail
