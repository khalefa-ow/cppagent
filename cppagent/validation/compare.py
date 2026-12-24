"""Comparison specs and modes for validating program output against an expected result."""

from __future__ import annotations

import csv
import difflib
import io
import itertools
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ComparisonMode(str, Enum):
    EXACT = "exact"
    NUMERIC = "numeric"
    FLOAT_TOLERANCE = "float_tolerance"
    ROW_COUNT = "row_count"
    TABLE = "table"
    UNORDERED_TABLE = "unordered_table"
    JSON = "json"
    CSV = "csv"


class ComparisonSpec(BaseModel):
    """Describes how to compare actual output against an expected/gold result."""

    mode: ComparisonMode
    actual: str
    """Path to the actual output, or a marker such as ``"$run_output"`` resolved at validation time."""
    expected: str
    """Path to the expected/gold output, or a literal value."""
    tolerance: float | None = None
    """Used by NUMERIC / FLOAT_TOLERANCE."""
    key_columns: list[str] = Field(default_factory=list)
    """Used by TABLE / UNORDERED_TABLE for row identification."""


@dataclass(slots=True)
class ComparisonOutcome:
    passed: bool
    detail: str
    data: dict[str, Any] = field(default_factory=dict)
    """The full actual/expected content on failure; `detail` is the short summary."""


_DIFF_LINES = 15

def _parse_rows(text: str) -> list[list[str]]:
    stripped = text.strip("\n")
    if not stripped:
        return []
    if "," in stripped:
        return [row for row in csv.reader(io.StringIO(stripped)) if row]
    return [line.split() for line in stripped.splitlines() if line.strip()]


def _row_key(row: list[str], header: list[str] | None, key_columns: list[str]) -> tuple:
    if key_columns and header:
        indices = [header.index(k) for k in key_columns if k in header]
        if indices:
            return tuple(row[i] for i in indices if i < len(row))
    return tuple(row)


def _first_row_mismatch_detail(actual_rows: list[list[str]], expected_rows: list[list[str]]) -> str:
    if len(actual_rows) != len(expected_rows):
        return f"row count differs: expected {len(expected_rows)} rows, got {len(actual_rows)}"
    i, a, e = next((i, a, e) for i, (a, e) in enumerate(zip(actual_rows, expected_rows)) if a != e)
    return f"row {i} differs: expected {e!r}, got {a!r}"


def _first_json_mismatch_detail(actual: Any, expected: Any, path: str = "$") -> str:
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual)):
            if key not in actual:
                return f"{path}.{key} missing in actual (expected {expected[key]!r})"
            if key not in expected:
                return f"{path}.{key} unexpected in actual ({actual[key]!r})"
            if actual[key] != expected[key]:
                return _first_json_mismatch_detail(actual[key], expected[key], f"{path}.{key}")
    return f"{path} differs: expected {expected!r}, got {actual!r}"


def compare(spec: ComparisonSpec, actual_text: str, expected_text: str) -> ComparisonOutcome:
    """Compares already-resolved text per spec.mode (the harness resolves "$run_output" and files)."""
    mode = spec.mode
    if mode == ComparisonMode.EXACT:
        if actual_text.strip() == expected_text.strip():
            return ComparisonOutcome(True, "exact match")
        diff = difflib.unified_diff(expected_text.strip().splitlines(), actual_text.strip().splitlines(), "expected", "actual", lineterm="")
        lines = list(itertools.islice(diff, _DIFF_LINES))
        detail = "text differs:\n" + "\n".join(lines) if lines else "text differs"
        return ComparisonOutcome(False, detail, data={"actual": actual_text, "expected": expected_text})

    if mode in (ComparisonMode.NUMERIC, ComparisonMode.FLOAT_TOLERANCE):
        try:
            actual, expected = float(actual_text.strip()), float(expected_text.strip())
        except ValueError as exc:
            return ComparisonOutcome(False, f"could not parse as numbers: {exc}")
        tol = spec.tolerance if spec.tolerance is not None else 0.0
        diff = abs(actual - expected)
        return ComparisonOutcome(diff <= tol, f"|{actual} - {expected}| = {diff} (tolerance {tol})")

    if mode == ComparisonMode.ROW_COUNT:
        actual, expected = (sum(1 for ln in t.splitlines() if ln.strip()) for t in (actual_text, expected_text))
        return ComparisonOutcome(actual == expected, f"{actual} rows vs expected {expected}")

    if mode in (ComparisonMode.TABLE, ComparisonMode.CSV, ComparisonMode.UNORDERED_TABLE):
        actual_rows, expected_rows = _parse_rows(actual_text), _parse_rows(expected_text)
        data = {"actual_rows": actual_rows, "expected_rows": expected_rows}
        if mode != ComparisonMode.UNORDERED_TABLE:
            if actual_rows == expected_rows:
                return ComparisonOutcome(True, "rows match in order")
            return ComparisonOutcome(False, _first_row_mismatch_detail(actual_rows, expected_rows), data=data)
        header = expected_rows[0] if spec.key_columns and expected_rows else None
        actual, expected = (sorted(_row_key(r, header, spec.key_columns) for r in rows) for rows in (actual_rows, expected_rows))
        if actual == expected:
            return ComparisonOutcome(True, "row sets match")
        missing = [r for r in expected if r not in actual][:5]
        extra = [r for r in actual if r not in expected][:5]
        return ComparisonOutcome(False, f"row sets differ: missing {missing}, unexpected {extra}", data=data)

    if mode == ComparisonMode.JSON:
        try:
            actual, expected = json.loads(actual_text), json.loads(expected_text)
        except json.JSONDecodeError as exc:
            return ComparisonOutcome(False, f"invalid JSON: {exc}")
        if actual == expected:
            return ComparisonOutcome(True, "JSON matches")
        return ComparisonOutcome(False, _first_json_mismatch_detail(actual, expected), data={"actual": actual, "expected": expected})


    return ComparisonOutcome(False, f"unsupported comparison mode: {mode!r}")
